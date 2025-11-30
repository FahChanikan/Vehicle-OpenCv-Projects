import cv2
from detector import VehicleDetector

VIDEO_PATH = "NUAA road 1080p.mp4"   
MODEL_PATH = "yolov5s.onnx"             

def main():
    cap = cv2.VideoCapture(VIDEO_PATH)
    if not cap.isOpened():
        print("Can't open video:", VIDEO_PATH)
        return

    detector = VehicleDetector(MODEL_PATH)

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        detections = detector.detect(frame)

        # วาดกรอบ
        for (x1, y1, x2, y2, conf) in detections:
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.putText(
                frame,
                f"{conf:.2f}",
                (x1, y1 - 5),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (0, 255, 0),
                1
            )

        cv2.imshow("YOLO Vehicle Test", frame)
        if cv2.waitKey(1) & 0xFF == 27:   # กด ESC เพื่อออก
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
