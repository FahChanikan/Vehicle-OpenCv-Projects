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
DETECT_EVERY = 5          # ตรวจทุก ๆ 5 เฟรม
MIN_BOX_AREA = 800        # กรอง box เล็ก ๆ (กันตรวจลายเส้นถนน/สิ่งรบกวน)

def main():
    cap = cv2.VideoCapture(VIDEO_SOURCE)
    if not cap.isOpened():
        print("Cannot open video:", VIDEO_SOURCE)
        return

    detector = VehicleDetector(
        "yolov5s.onnx",
        conf_threshold=0.55,   # เข้มขึ้นเพื่อลด false positive
        nms_threshold=0.45
    )
    tracker = VehicleTracker(pixel_to_meter=PIXEL_TO_METER, fps=FPS)
    lane_detector = LaneDetector()

    # ถ้ายังไม่อยากใช้ Google Sheet ให้ comment 2 บรรทัดนี้
    sheets = SheetsClient(SPREADSHEET_ID, SHEET_NAME)

    frame_idx = 0
    count_line_y = None

    last_detections = []   # จำผล detect ครั้งล่าสุดไว้ เพื่อใช้วาดทุกเฟรม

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

        # ----------- YOLO detect เฉพาะบางเฟรม ----------- #
        detections = []
        if frame_idx == 1 or frame_idx % DETECT_EVERY == 0:
            raw_dets = detector.detect(frame)

            # กรอง box เล็ก ๆ (กันตรวจลายเส้น / noise)
            filtered = []
            for (x1, y1, x2, y2, conf) in raw_dets:
                w_box = max(0, x2 - x1)
                h_box = max(0, y2 - y1)
                area = w_box * h_box
                if area < MIN_BOX_AREA:
                    continue
                filtered.append((x1, y1, x2, y2, conf))

            last_detections = filtered

        # ใช้ผล detect ล่าสุดทุกเฟรม (ทำให้ภาพไม่กระพริบ)
        detections = list(last_detections)
        # ------------------------------------------------- #

        tracked_vehicles = tracker.update(detections, frame_idx)

        # วาด bounding boxes เฉพาะเฟรมที่มีการ detect (ใช้ detections ปัจจุบัน)
        for (x1, y1, x2, y2, conf) in detections:
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)

        for t in tracked_vehicles:
            cx, cy = t["centroid"]
            speed_kmh = t["speed_kmh"]

            lane_id = lane_detector.get_lane_id(cx, cy, lanes)
            t["lane_id"] = lane_id

            # ถ้าอยู่นอกเลน (lane_id == -1) ไม่ต้องวาด speed / ไม่ต้อง log
            if lane_id == -1:
                continue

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
                    f"frame={frame_idx} "
                    f"speed={speed_kmh:.2f} km/h lane={lane_id} status={status_msg}"
                )

                # เขียนลง Google Sheet แค่ครั้งเดียว
                if not t["logged"] and speed_kmh > 0 and sheets is not None:
                    try:
                        sheets.append_row([
                            frame_idx,                 # ✅ เฟรมปัจจุบัน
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

        # ✅ โชว์เลขเฟรมบนภาพ (มุมซ้ายบน)
        cv2.putText(frame, f"Frame: {frame_idx}",
                    (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1.0, (0, 255, 0), 2)

        cv2.imshow("Vehicle Speed & Lane Monitor", frame)
        key = cv2.waitKey(1)
        if key == ord("q") or key == 27:
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
