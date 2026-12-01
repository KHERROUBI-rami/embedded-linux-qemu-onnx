import glob
import numpy as np
import onnx
from PIL import Image
from onnxruntime.quantization import (
    CalibrationDataReader,
    CalibrationMethod,
    QuantFormat,
    QuantType,
    quantize_static,
)


class AerialCalibrationReader(CalibrationDataReader):

  def __init__(self, image_folder, input_name):
    self.image_paths = sorted(glob.glob(f"{image_folder}/*.jpg"))
    if not self.image_paths:
      raise RuntimeError(
          f"لم يتم العثور على صور داخل مجلد {image_folder}!"
      )
    self.input_name = input_name
    self.idx = 0

  def get_next(self):
    if self.idx >= len(self.image_paths):
      return None
    img = (
        Image.open(self.image_paths[self.idx])
        .convert("RGB")
        .resize((320, 320))
    )
    arr = np.asarray(img, dtype=np.float32) / 255.0
    arr = np.transpose(arr, (2, 0, 1))
    arr = np.expand_dims(arr, axis=0)
    self.idx += 1
    return {self.input_name: arr}


prep_onnx = "yolov8n_visdrone_320_prep.onnx"

# إبقاء أول طبقة (model.0) ورأس الكشف (model.22) بدقة FP32 لحماية تفاصيل الأجسام الصغيرة
model_proto = onnx.load(prep_onnx)
nodes_to_exclude = [
    node.name
    for node in model_proto.graph.node
    if any(
        tag in node.name for tag in ["model.0/", "model.22/", "model.22"]
    )
]
print(
    f"Excluding {len(nodes_to_exclude)} sensitive nodes (Input Stem + Detect"
    " Head)."
)

calib_reader = AerialCalibrationReader("calib_images", input_name="images")

quantize_static(
    model_input=prep_onnx,
    model_output="yolov8n_visdrone_320_static_int8.onnx",
    calibration_data_reader=calib_reader,
    quant_format=QuantFormat.QDQ,
    calibrate_method=CalibrationMethod.Percentile,
    extra_options={"CalibPercentile": 99.99},
    per_channel=True,
    weight_type=QuantType.QInt8,
    activation_type=QuantType.QUInt8,
    nodes_to_exclude=nodes_to_exclude,
)

print("High-Accuracy Mixed-Precision Static INT8 export complete.")
