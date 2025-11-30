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
    def _side_of_line(x, y, p1, p2):
        # ดูว่าจุด (x, y) อยู่ด้านไหนของเส้น p1 -> p2
        return (p2[0] - p1[0]) * (y - p1[1]) - (p2[1] - p1[1]) * (x - p1[0])

    def _normalize_lanes(self, lanes):
        """
        รับ lanes ที่อาจเป็น list หรือ dict
        แล้วแปลงให้เป็น dict แบบ {1: (p1, p2), 2: (p3, p4), 3: (p5, p6)}
        """
        if isinstance(lanes, dict):
            return lanes

        # ถ้าเป็น list เช่น [ (p1,p2), (p3,p4), (p5,p6) ]
        lanes_dict = {}
        for i, line in enumerate(lanes):
            lanes_dict[i + 1] = line
        return lanes_dict

    def get_lane_id(self, cx, cy, lanes):
        # ให้แน่ใจว่า lanes เป็น dict เสมอ
        lanes = self._normalize_lanes(lanes)

        # ต้องมีอย่างน้อย 3 เส้น (เลน 1, 2, 3)
        if len(lanes) < 3:
            return -1

        p1, p2 = lanes[1]
        p3, p4 = lanes[2]
        p5, p6 = lanes[3]

        s1 = self._side_of_line(cx, cy, p1, p2)
        s2 = self._side_of_line(cx, cy, p3, p4)
        s3 = self._side_of_line(cx, cy, p5, p6)

        # ถ้าเลนกลับด้าน (L1 / L3 สลับ) ให้สลับเครื่องหมาย > / < ได้
        if s1 <= 0 and s2 >= 0:
            return 1
        if s2 <= 0 and s3 >= 0:
            return 2
        if s3 <= 0:
            return 3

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
