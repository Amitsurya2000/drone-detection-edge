import cv2
import time
from ultralytics import YOLO

model = YOLO("best.onnx")   # or "best_fp32.onnx"

cap = cv2.VideoCapture(0)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 640)

frame_count = 0
fps = 0
prev_time = time.time()
pre_times = []
post_times = []

print("Press 'q' to quit")

while True:
    pre_start = time.perf_counter()
    ret, frame = cap.read()
    if not ret:
        break
    input_frame = cv2.resize(frame, (640, 640))
    pre_end = time.perf_counter()
    pre_latency = (pre_end - pre_start) * 1000
    pre_times.append(pre_latency)

    inf_start = time.perf_counter()
    results = model(input_frame, verbose=False)
    inf_end = time.perf_counter()
    inf_time = inf_end - inf_start

    post_start = time.perf_counter()
    annotated = frame.copy()
    orig_h, orig_w = frame.shape[:2]   # <-- added for scaling
    for r in results:
        if r.boxes is not None:
            boxes = r.boxes.xyxy.cpu().numpy()
            confs = r.boxes.conf.cpu().numpy()
            classes = r.boxes.cls.cpu().numpy()
            for box, conf, cls in zip(boxes, confs, classes):
                if conf > 0.5:
                    x1, y1, x2, y2 = box
                    x1 = int(x1 * orig_w / 640)
                    y1 = int(y1 * orig_h / 640)
                    x2 = int(x2 * orig_w / 640)
                    y2 = int(y2 * orig_h / 640)
                    label = f"{model.names[int(cls)]}: {conf:.2f}"
                    cv2.rectangle(annotated, (x1, y1), (x2, y2), (0, 255, 0), 2)
                    cv2.putText(annotated, label, (x1, y1 - 10),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
    post_end = time.perf_counter()
    post_latency = (post_end - post_start) * 1000
    post_times.append(post_latency)

    frame_count += 1
    curr_time = time.time()
    if curr_time - prev_time >= 1.0:
        fps = frame_count / (curr_time - prev_time)
        frame_count = 0
        prev_time = curr_time

    avg_pre = sum(pre_times[-30:]) / min(len(pre_times), 30)
    avg_post = sum(post_times[-30:]) / min(len(post_times), 30)

    cv2.putText(annotated, f"FPS: {fps:.1f}", (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
    cv2.putText(annotated, f"Preproc: {avg_pre:.1f} ms", (10, 60),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)
    cv2.putText(annotated, f"NMS: {avg_post:.1f} ms", (10, 90),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)
    cv2.putText(annotated, f"Inference: {inf_time*1000:.1f} ms", (10, 120),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)

    cv2.imshow("Drone Detection (Quantized)", annotated)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()