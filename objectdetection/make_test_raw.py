import numpy as np
import onnxruntime as ort
from PIL import Image

# 1. حفظ الصورة بصيغة الكاميرا الخام: HWC uint8 (320 x 320 x 3 = 307,200 bytes)
img = Image.open("calib_images/aerial_00.jpg").convert("RGB").resize((320, 320))
hwc_uint8 = np.asarray(img, dtype=np.uint8)
hwc_uint8.tofile("test_det.raw")
print(f"Saved camera-format test_det.raw (HWC uint8) -> {hwc_uint8.nbytes} bytes")

# 2. محاكاة نفس التحويل الذي سينفذه كود C: HWC uint8 -> NCHW float32 [0.0, 1.0]
nchw_float = np.expand_dims(np.transpose(hwc_uint8.astype(np.float32) / 255.0, (2, 0, 1)), axis=0)

sess = ort.InferenceSession("yolov8n_visdrone_320_static_int8.onnx", providers=["CPUExecutionProvider"])
out = sess.run(None, {"images": nchw_float})[0][0]  # Shape: (14, 2100)

names = ["pedestrian", "people", "bicycle", "car", "van",
         "truck", "tricycle", "awning-tricycle", "bus", "motor"]

scores = out[4:, :]
cls_ids = np.argmax(scores, axis=0)
max_scores = np.max(scores, axis=0)

keep = np.where(max_scores >= 0.45)[0]
print(f"Golden Reference candidate boxes (conf >= 0.45): {len(keep)}")
for idx in keep[:10]:
    cx, cy, w, h = out[0, idx], out[1, idx], out[2, idx], out[3, idx]
    x1, y1, x2, y2 = cx - w/2, cy - h/2, cx + w/2, cy + h/2
    print(f"  - {names[cls_ids[idx]]:<12} | conf={max_scores[idx]:.2f} | box=({x1:.1f}, {y1:.1f}, {x2:.1f}, {y2:.1f})")
