import glob
import numpy as np
import onnxruntime as ort
from PIL import Image

CONF_THRESH = 0.25
IOU_THRESH = 0.50

def compute_iou(box1, box2):
    ix1 = max(box1[0], box2[0])
    iy1 = max(box1[1], box2[1])
    ix2 = min(box1[2], box2[2])
    iy2 = min(box1[3], box2[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    area1 = max(0.0, box1[2] - box1[0]) * max(0.0, box1[3] - box1[1])
    area2 = max(0.0, box2[2] - box2[0]) * max(0.0, box2[3] - box2[1])
    return inter / (area1 + area2 - inter + 1e-6)

def nms(boxes, scores, cls_ids, iou_thresh=0.45):
    order = np.argsort(scores)[::-1]
    keep = []
    while order.size > 0:
        i = order[0]
        keep.append(i)
        if order.size == 1:
            break
        rest = order[1:]
        ious = np.array([
            compute_iou(boxes[i], boxes[j]) if cls_ids[i] == cls_ids[j] else 0.0
            for j in rest
        ])
        order = rest[ious <= iou_thresh]
    return keep

def run_detector(sess, arr):
    out = sess.run(None, {"images": arr})[0][0]  # (14, 2100)
    scores_mat = out[4:, :]
    cls_ids = np.argmax(scores_mat, axis=0)
    scores = np.max(scores_mat, axis=0)

    mask = scores >= CONF_THRESH
    if not np.any(mask):
        return np.empty((0, 4)), np.empty((0,), dtype=int), np.empty((0,))

    cx, cy, w, h = out[0, mask], out[1, mask], out[2, mask], out[3, mask]
    boxes = np.stack([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2], axis=1)
    scores = scores[mask]
    cls_ids = cls_ids[mask]

    keep = nms(boxes, scores, cls_ids)
    return boxes[keep], cls_ids[keep], scores[keep]

sess_fp32 = ort.InferenceSession("yolov8n_visdrone.onnx", providers=["CPUExecutionProvider"])
sess_int8 = ort.InferenceSession("yolov8n_visdrone_320_static_int8.onnx", providers=["CPUExecutionProvider"])

image_paths = sorted(glob.glob("unseen_val/VisDrone2019-DET-val/images/*.jpg"))
if not image_paths:
    raise RuntimeError("No images found in unseen_val/VisDrone2019-DET-val/images/")

tp, fp, fn = 0, 0, 0
ious_matched = []

for p in image_paths:
    img = Image.open(p).convert("RGB").resize((320, 320))
    arr = np.asarray(img, dtype=np.float32) / 255.0
    arr = np.expand_dims(np.transpose(arr, (2, 0, 1)), axis=0)

    ref_boxes, ref_cls, _ = run_detector(sess_fp32, arr)
    q_boxes, q_cls, _ = run_detector(sess_int8, arr)

    matched_ref = set()
    for qb, qc in zip(q_boxes, q_cls):
        best_iou, best_r = 0.0, -1
        for r_idx, (rb, rc) in enumerate(zip(ref_boxes, ref_cls)):
            if r_idx in matched_ref or qc != rc:
                continue
            iou = compute_iou(qb, rb)
            if iou > best_iou:
                best_iou, best_r = iou, r_idx
        if best_iou >= IOU_THRESH:
            tp += 1
            matched_ref.add(best_r)
            ious_matched.append(best_iou)
        else:
            fp += 1
    fn += (len(ref_boxes) - len(matched_ref))

precision = tp / (tp + fp + 1e-6)
recall = tp / (tp + fn + 1e-6)
f1 = 2 * precision * recall / (precision + recall + 1e-6)
mean_iou = np.mean(ious_matched) if ious_matched else 0.0

print(f"Evaluated on {len(image_paths)} UNSEEN VisDrone aerial images (FP32 vs Static INT8):")
print(f"  Precision (INT8 vs FP32) : {precision*100:.2f}%")
print(f"  Recall    (INT8 vs FP32) : {recall*100:.2f}%")
print(f"  F1-Score  (INT8 vs FP32) : {f1*100:.2f}%")
print(f"  Mean Box IoU Overlap     : {mean_iou*100:.2f}%")
print(f"  Counts: TP={tp}, FP={fp}, FN={fn}")
