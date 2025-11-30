import cv2
from config import LANE_LINES   # ดึงเส้นจาก config.py

class LaneDetector:

    def detect_lanes(self, frame):
        """
        ใช้เส้น lane ที่กำหนดเองใน config.py
        รูปแบบ: [ ((x1,y1),(x2,y2)), ... ]
        """
        lanes = []

        for i, (p1, p2) in enumerate(LANE_LINES):
            x_start = p1[0]
            x_end   = p2[0]
            lane_id = i + 1
            lanes.append((x_start, x_end, lane_id))

        return lanes


    def get_lane_id(self, cx, cy, lanes):
        """
        หาว่าจุด (cx,cy) อยู่ใน lane ใด
        """
        for x_start, x_end, lane_id in lanes:
            if x_start <= cx < x_end:
                return lane_id
        return -1


    def draw_lanes(self, frame, lanes):
        """
        วาดเส้น lane เท่าที่ผู้ใช้กำหนดใน config.py
        """
        for i, ((x1, y1), (x2, y2)) in enumerate(LANE_LINES):
            cv2.line(frame, (x1, y1), (x2, y2), (0, 255, 255), 2)
            cv2.putText(frame, f"L{i+1}", (x1 + 10, y1 - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255,0,0), 2)
