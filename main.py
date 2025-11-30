import cv2
from detector import VehicleDetector
from tracker import VehicleTracker
from lane_detection import LaneDetector
from sheets_client import SheetsClient
from rules import evaluate_speed
from config import (
    VIDEO_SOURCE,
    PIXEL_TO_METER,
    FPS,
    SPREADSHEET_ID,
    SHEET_NAME,
)

COUNT_LINE_RATIO = 0.68
DETECT_EVERY = 5           

def main():
    cap = cv2.VideoCapture(VIDEO_SOURCE)
    if not cap.isOpened():
        print("Cannot open video:", VIDEO_SOURCE)
        return

    detector = VehicleDetector("yolov5s.onnx", conf_threshold=0.4, nms_threshold=0.45)
    tracker = VehicleTracker(pixel_to_meter=PIXEL_TO_METER, fps=FPS)
    lane_detector = LaneDetector()

    # ถ้ายังไม่อยากใช้ Google Sheet ให้ comment 2 บรรทัดนี้
    sheets = SheetsClient(SPREADSHEET_ID, SHEET_NAME)

    frame_idx = 0
    count_line_y = None

    while True:
        ret, frame = cap.read()
        if not ret:
            print("Video ended!")
            break

        frame_idx += 1

        # คำนวณตำแหน่งเส้นนับจากสัดส่วนของความสูงเฟรม
        if count_line_y is None:
            h, w = frame.shape[:2]
            count_line_y = int(h * COUNT_LINE_RATIO)

        lanes = lane_detector.detect_lanes(frame)

        detections = []
        if frame_idx == 1 or frame_idx % DETECT_EVERY == 0:
            # ตรวจจับเฉพาะบางเฟรม เพื่อลดภาระ YOLO
            detections = detector.detect(frame)

        # >>> tracker จะทำนายตำแหน่งให้แม้ detections == [] <<<
        tracked_vehicles = tracker.update(detections, frame_idx)

        # วาด bounding boxes เฉพาะเฟรมที่มีการ detect
        for t in tracked_vehicles:
            if "bbox" in t and t["bbox"] is not None:
                (x1, y1, x2, y2) = t["bbox"]
                cv2.rectangle(frame, (x1, y1), (x2, y2), (0,255,0), 2)


        for t in tracked_vehicles:
            cx, cy = t["centroid"]
            speed_kmh = t["speed_kmh"]

            lane_id = lane_detector.get_lane_id(cx, cy, lanes)
            t["lane_id"] = lane_id

            is_overspeed, status_msg = evaluate_speed(speed_kmh, lane_id)

            # วาดข้อมูลบนภาพ
            cv2.circle(frame, (cx, cy), 4, (0, 255, 0), -1)
            info_text = f"ID {t['id']} | {speed_kmh:.1f} km/h | L{lane_id}"
            cv2.putText(frame, info_text, (cx - 40, cy - 15),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)

            if is_overspeed:
                cv2.putText(frame, "OVERSPEED",
                            (cx - 50, cy - 35),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                            (0, 0, 255), 2)

            # เช็คว่าข้ามเส้นนับแล้วหรือยัง
            if tracker.crossed_count_line(t, count_line_y):
                print(
                    f"Vehicle {t['id']} crossed line: "
                    f"speed={speed_kmh:.2f} km/h lane={lane_id} status={status_msg}"
                )

                # เขียนลง Google Sheet แค่ครั้งเดียว
                if not t["logged"] and speed_kmh > 0 and sheets is not None:
                    try:
                        sheets.append_row([
                            frame_idx,
                            t["id"],
                            round(speed_kmh, 2),
                            lane_id,
                            "YES" if is_overspeed else "NO",
                            status_msg,
                        ])
                        t["logged"] = True
                    except Exception as e:
                        print("Sheets error:", e)

        # วาดเส้นเลนและเส้นนับ
        lane_detector.draw_lanes(frame, lanes)
        h, w = frame.shape[:2]
        # เส้นนับสีแดง
        cv2.line(frame, (0, count_line_y), (w, count_line_y), (0, 0, 255), 2)

        cv2.imshow("Vehicle Speed & Lane Monitor", frame)
        # ลดดีเลย์ลงเหลือ 1 ms ให้ภาพวิ่งเร็วขึ้น
        key = cv2.waitKey(1)
        if key == ord("q") or key == 27:
            break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
