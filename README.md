# Drone Detection – Edge Quantization (ONNX + FP16)

## Performance Benchmark

| Model | Size (MB) | mAP50‑95 | FPS (local machine) |
|-------|-----------|----------|---------------------|
| FP32 (baseline) | [e.g., 12.5] | 0.6637 | [e.g., 25] |
| ONNX FP16 (quantized) | [e.g., 6.8] | 0.6642 | [e.g., 48] |

*Replace the size and FPS numbers with your actual values.*

## Quantization Choice

I chose **ONNX + FP16** because:
- It offers a good balance between inference speed and accuracy.
- Model size is roughly halved compared to FP32.
- Works on CPU (no GPU required for inference).
- No calibration dataset needed (unlike INT8).

## Model Weights (Google Drive)

- [FP32 model](https://drive.google.com/file/d/1zklDwUGl5lXS8Qi8IK-tWw9SRjbrB1MV/view?usp=sharing)
- [ONNX FP16 model](https://drive.google.com/file/d/1DyOgQJ-7fo2L3ydQ_cPeAojwUgLY_nVi/view?usp=sharing)
- [Additional model or dataset resource](https://drive.google.com/file/d/1ZVzvmoaLbTAAhpwVa4tyuMCVw-Cf_Mz2/view?usp=sharing)

## Video Demonstration

[Watch the live inference demo (2‑3 min)](https://drive.google.com/file/d/1ZVzvmoaLbTAAhpwVa4tyuMCVw-Cf_Mz2/view?usp=sharing)

## How to Run

1. Clone the repository:
   ```bash
   git clone https://github.com/Amitsurya2000/drone-detection-edge.git
   cd drone-detection-edge