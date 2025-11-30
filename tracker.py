import math

class VehicleTracker:
    def __init__(self, pixel_to_meter: float, fps: int, max_match_distance: float = 80):
        self.pixel_to_meter = pixel_to_meter
        self.fps = fps
        self.max_match_distance = max_match_distance

        self.next_id = 1
        self.tracks = {}  # id -> track dict

    def _new_track(self, cx, cy, frame_idx):
        tid = self.next_id
        self.next_id += 1

        self.tracks[tid] = {
            "id": tid,
            "centroid": (cx, cy),
            "prev_centroid": None,
            "last_frame": frame_idx,
            "speed_kmh": 0.0,
            "lane_id": -1,
            "counted": False,  # ผ่านเส้นนับหรือยัง
            "logged": False,   # เขียนลง Google Sheet หรือยัง
        }

        return self.tracks[tid]

    def update(self, detections, frame_idx):
        """
        detections: list of (x1, y1, x2, y2, conf)
        frame_idx: เลขเฟรมปัจจุบัน
        return: list ของ track dict ที่อัปเดตแล้ว
        """

        # เตรียม list ไว้จับคู่
        unmatched_tracks = set(self.tracks.keys())
        updated_tracks = []

        for (x1, y1, x2, y2, conf) in detections:
            cx = int((x1 + x2) / 2)
            cy = int((y1 + y2) / 2)

            # หา track ที่ใกล้ที่สุด
            best_id = None
            best_dist = None

            for tid in unmatched_tracks:
                t = self.tracks[tid]
                tx, ty = t["centroid"]
                dist = math.hypot(cx - tx, cy - ty)

                if best_dist is None or dist < best_dist:
                    best_dist = dist
                    best_id = tid

            # ถ้าเจอ track เดิมที่ใกล้ และไม่ไกลเกิน max_match_distance => update track นั้น
            if best_id is not None and best_dist <= self.max_match_distance:
                t = self.tracks[best_id]
                t["prev_centroid"] = t["centroid"]
                t["centroid"] = (cx, cy)

                # คำนวณความเร็ว
                if t["prev_centroid"] is not None:
                    px_old, py_old = t["prev_centroid"]
                    dx = cx - px_old
                    dy = cy - py_old
                    pixel_dist = math.hypot(dx, dy)

                    frame_diff = frame_idx - t["last_frame"]
                    if frame_diff > 0:
                        time_sec = frame_diff / self.fps
                        meter_dist = pixel_dist * self.pixel_to_meter
                        speed_mps = meter_dist / time_sec
                        t["speed_kmh"] = speed_mps * 3.6

                t["last_frame"] = frame_idx
                unmatched_tracks.remove(best_id)
                updated_tracks.append(t)

            else:
                # สร้าง track ใหม่
                new_t = self._new_track(cx, cy, frame_idx)
                updated_tracks.append(new_t)

        # (ง่าย ๆ: ยังไม่ลบ track เก่าออก ปล่อยไว้เฉย ๆ)

        return updated_tracks

    def crossed_count_line(self, track, count_line_y: int):
        """
        คืน True เมื่อ track วิ่งผ่านเส้นนับครั้งแรก
        """
        if track["counted"]:
            return False

        prev_c = track["prev_centroid"]
        cur_c = track["centroid"]

        if prev_c is None:
            return False

        _, py = prev_c
        _, cy = cur_c

        # เคสง่าย ๆ: จากด้านบนลงล่าง
        if py < count_line_y <= cy:
            track["counted"] = True
            return True

        return False
