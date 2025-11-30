import cv2
from config import LANE_LINES   # ใช้เส้นจาก config.py


class LaneDetector:
    def detect_lanes(self, frame):
        """
        ตอนนี้ไม่คำนวณเลนจากภาพแล้ว
        แต่ใช้เส้นที่ fix ไว้ใน config.py แทน
        """
        return LANE_LINES

    @staticmethod
    def _x_at_y(p1, p2, y):
        """
        หาค่า x ของเส้นตรงที่จุด y ที่กำหนด
        p1, p2 = (x, y) ของปลายเส้นทั้งสองด้าน
        """
        x1, y1 = p1
        x2, y2 = p2

        if y2 == y1:
            return x1  # เส้นแนวนอน (กรณีพิเศษ)

        t = (y - y1) / (y2 - y1)
        return x1 + t * (x2 - x1)

    def _normalize_lanes(self, lanes):
        """
        รับ lanes ที่อาจเป็น list หรือ dict
        แล้วแปลงให้เป็น dict แบบ {1: (p1, p2), 2: (p3, p4), ...}
        ใช้เฉพาะสำหรับการวาดเส้น
        """
        if isinstance(lanes, dict):
            return lanes

        lanes_dict = {}
        for i, line in enumerate(lanes):
            lanes_dict[i + 1] = line
        return lanes_dict

    def get_lane_id(self, cx, cy, lanes):
        """
        รับจุด centroid (cx, cy) ของรถ
        และเส้นขอบเลน 4 เส้นใน LANE_LINES
        คืนค่า lane_id = 1,2,3 หรือ -1 ถ้าอยู่นอกถนนหลัก
        """
        # แปลง lanes ให้เป็น list [(p1,p2), ...]
        if isinstance(lanes, dict):
            # เรียงตาม key เพื่อให้เป็นลำดับซ้าย→ขวา
            lines = [lanes[k] for k in sorted(lanes.keys())]
        else:
            lines = list(lanes)

        if len(lines) < 4:
            return -1  # ต้องมี 4 เส้นขอบ

        # หา x ของขอบแต่ละเส้นที่ y = cy
        boundary_x = []
        for p1, p2 in lines:
            boundary_x.append(self._x_at_y(p1, p2, cy))

        # เรียงจากซ้ายไปขวา
        boundary_x.sort()

        x = float(cx)

        # ถ้าอยู่นอกขอบซ้าย/ขวา → ถือว่าอยู่นอกเลน
        if x < boundary_x[0] or x > boundary_x[-1]:
            return -1

        # lane 1 อยู่ระหว่าง boundary_x[0] - boundary_x[1]
        # lane 2 อยู่ระหว่าง boundary_x[1] - boundary_x[2]
        # lane 3 อยู่ระหว่าง boundary_x[2] - boundary_x[3]
        for i in range(len(boundary_x) - 1):
            if boundary_x[i] <= x <= boundary_x[i + 1]:
                return i + 1  # lane_id = 1,2,3

        return -1

    def draw_lanes(self, frame, lanes):
        lanes = self._normalize_lanes(lanes)

        for lane_id, (p1, p2) in lanes.items():
            cv2.line(frame, p1, p2, (0, 255, 255), 3)
            cv2.putText(
                frame,
                f"L{lane_id}",
                (p2[0] + 10, p2[1] - 10),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (255, 0, 0),
                2,
            )
