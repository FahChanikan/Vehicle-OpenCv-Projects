import cv2
from detector import VehicleDetector

VIDEO_PATH = "Traffic on Highway in City.mp4"

detector = VehicleDetector("yolov5s.onnx")

cap = cv2.VideoCapture(VIDEO_PATH)
if not cap.isOpened():
    print("Cannot open video")
    exit()

while True:
    ret, frame = cap.read()
    if not ret:
        print("Video ended.")
        break

    detections = detector.detect(frame)

    # วาดกล่องรอบรถ
    for (x1, y1, x2, y2, conf) in detections:
        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
        cv2.putText(frame, f"{conf:.2f}", (x1, y1 - 5),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)

    cv2.imshow("ONNX YOLO Detection", frame)
    key = cv2.waitKey(20)
    if key == ord('q') or key == 27:
        break

cap.release()
cv2.destroyAllWindows()
