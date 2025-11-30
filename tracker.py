import math
import numpy as np


class VehicleTracker:
    """
    Simple centroid tracker + Kalman filter (constant velocity)
    - YOLO ตรวจจับไม่ทุกเฟรมได้
    - Tracker จะ 'predict' ตำแหน่งรถในเฟรมที่ไม่มี detection
    """

    def __init__(
        self,
        pixel_to_meter: float,
        fps: int,
        max_match_distance: float = 80,
        max_missed_frames: int = 20,
    ):
        self.pixel_to_meter = pixel_to_meter
        self.fps = fps
        self.max_match_distance = max_match_distance
        self.max_missed_frames = max_missed_frames

        self.next_id = 1
        self.tracks = {}  # id -> track dict

    # ---------- Kalman filter helper ---------- #
    def _init_kalman(self, cx, cy):
        """
        state x = [x, y, vx, vy]^T
        """
        state = np.array([[cx], [cy], [0.0], [0.0]], dtype=np.float32)
        P = np.eye(4, dtype=np.float32) * 100.0

        # H: วัดเฉพาะ x,y
        H = np.array(
            [
                [1, 0, 0, 0],
                [0, 1, 0, 0],
            ],
            dtype=np.float32,
        )

        R = np.eye(2, dtype=np.float32) * 10.0   # measurement noise
        Q = np.eye(4, dtype=np.float32) * 0.01   # process noise (เล็ก ๆ)

        return state, P, H, R, Q

    def _predict_kalman(self, track, dt):
        x = track["kf_state"]
        P = track["kf_P"]
        H = track["kf_H"]
        R = track["kf_R"]
        Q = track["kf_Q"]

        F = np.array(
            [
                [1, 0, dt, 0],
                [0, 1, 0, dt],
                [0, 0, 1, 0],
                [0, 0, 0, 1],
            ],
            dtype=np.float32,
        )

        # Predict
        x = F @ x
        P = F @ P @ F.T + Q

        track["kf_state"] = x
        track["kf_P"] = P

        # centroid ทำนาย
        cx = float(x[0, 0])
        cy = float(x[1, 0])
        track["centroid"] = (int(cx), int(cy))

    def _update_kalman(self, track, cx, cy):
        x = track["kf_state"]
        P = track["kf_P"]
        H = track["kf_H"]
        R = track["kf_R"]

        z = np.array([[cx], [cy]], dtype=np.float32)

        # Innovation
        y = z - H @ x
        S = H @ P @ H.T + R
        K = P @ H.T @ np.linalg.inv(S)

        # Update
        x = x + K @ y
        I = np.eye(P.shape[0], dtype=np.float32)
        P = (I - K @ H) @ P

        track["kf_state"] = x
        track["kf_P"] = P

        track["centroid"] = (int(x[0, 0]), int(x[1, 0]))

    # ---------- Track management ---------- #
    def _new_track(self, cx, cy, frame_idx):
        tid = self.next_id
        self.next_id += 1

        state, P, H, R, Q = self._init_kalman(cx, cy)

        self.tracks[tid] = {
            "id": tid,
            "centroid": (cx, cy),
            "prev_centroid": None,
            "last_frame": frame_idx,
            "speed_kmh": 0.0,
            "lane_id": -1,
            "counted": False,
            "logged": False,
            "missed": 0,         # กี่เฟรมแล้วที่ไม่ได้จับคู่กับ detection
            # Kalman filter
            "kf_state": state,
            "kf_P": P,
            "kf_H": H,
            "kf_R": R,
            "kf_Q": Q,
        }

        return self.tracks[tid]

    def update(self, detections, frame_idx):
        """
        detections: list of (x1, y1, x2, y2, conf)
        frame_idx: เฟรมปัจจุบัน
        return: list ของ track dict ที่อัปเดตแล้ว (ทั้งที่ใช้ detect จริง และที่ predict)
        """

        dt = 1.0 / self.fps if self.fps > 0 else 1.0

        # 1) Predict ทุก track ก่อน (ให้ตำแหน่งไหลต่อเนื่อง)
        for t in self.tracks.values():
            self._predict_kalman(t, dt)

        unmatched_tracks = set(self.tracks.keys())
        updated_tracks = []

        # 2) ถ้ามี detection → จับคู่กับ track
        for (x1, y1, x2, y2, conf) in detections:
            cx = int((x1 + x2) / 2)
            cy = int((y1 + y2) / 2)

            # หา track ที่ใกล้ที่สุด
            best_id = None
            best_dist = None
            for tid in unmatched_tracks:
                tx, ty = self.tracks[tid]["centroid"]
                dist = math.hypot(cx - tx, cy - ty)

                if best_dist is None or dist < best_dist:
                    best_dist = dist
                    best_id = tid

            if best_id is not None and best_dist <= self.max_match_distance:
                # ใช้ detection นี้อัปเดต Kalman ของ track เดิม
                t = self.tracks[best_id]

                # อัปเดต prev_centroid เฉพาะเมื่อรถยังไม่ถูกนับผ่านเส้น
                if not t["counted"]:
                    t["prev_centroid"] = t["centroid"]

                self._update_kalman(t, cx, cy)

                # คำนวณความเร็ว
                if t["prev_centroid"] is not None:
                    px_old, py_old = t["prev_centroid"]
                    cx_new, cy_new = t["centroid"]
                    dx = cx_new - px_old
                    dy = cy_new - py_old
                    pixel_dist = math.hypot(dx, dy)

                    frame_diff = frame_idx - t["last_frame"]
                    if frame_diff > 0:
                        time_sec = frame_diff / self.fps
                        meter_dist = pixel_dist * self.pixel_to_meter
                        speed_mps = meter_dist / time_sec
                        t["speed_kmh"] = speed_mps * 3.6

                t["last_frame"] = frame_idx
                t["missed"] = 0
                unmatched_tracks.remove(best_id)
                updated_tracks.append(t)
            else:
                # ตรวจจับแล้วแต่จับคู่ไม่ได้ → สร้าง track ใหม่
                new_t = self._new_track(cx, cy, frame_idx)
                updated_tracks.append(new_t)

        # 3) track ที่ไม่ได้จับคู่กับ detection ใด ๆ → ใช้ค่า predict ต่อ + นับ missed++
        for tid in list(unmatched_tracks):
            t = self.tracks[tid]
            t["missed"] += 1
            # ยังเพิ่มเข้า updated_tracks เพราะเรายังอยากให้มันโชว์ (แต่ใช้ตำแหน่ง predict)
            updated_tracks.append(t)

        # 4) ลบ track ที่หายไปนานเกิน max_missed_frames
        to_delete = [tid for tid, t in self.tracks.items() if t["missed"] > self.max_missed_frames]
        for tid in to_delete:
            del self.tracks[tid]

        return updated_tracks

    def crossed_count_line(self, track, count_line_y: int):
        """
        คืน True เมื่อ track วิ่งผ่านเส้นนับครั้งแรก (จากบนลงล่าง)
        """
        # ถ้าเคยนับไปแล้ว ไม่ต้องเช็คอีก
        if track["counted"]:
            return False

        prev_c = track["prev_centroid"]
        cur_c = track["centroid"]

        if prev_c is None:
            return False

        px, py = prev_c
        cx, cy = cur_c

        # จากด้านบน (py < line) ลงล่าง (cy >= line)
        crossed = (py < count_line_y <= cy)

        if crossed:
            track["counted"] = True
            return True

        return False