from ultralytics import YOLO

# Load the FP32 model
model = YOLO("best_fp32.pt")

# Export to ONNX with FP16 quantization
model.export(
    format="onnx",
    imgsz=640,
    half=True,
    simplify=True
)

print("Conversion complete! best.onnx has been created.")