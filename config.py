VIDEO_SOURCE = "NUAA road 1080p.mp4"   
FPS = 30
# PIXEL_TO_METER = 0.025

SPREADSHEET_ID = "1amdvkApexTuIh8lY5hj1Z9UAn2lC9lz6Fzed9pmEyCw"
SHEET_NAME = "ชีต1"

LANE_LINES = [
    [(267, 1048), (815, 399)],   # เส้นซ้ายสุด
    [(736, 1048), (933, 403)],   # เลน 1 → 2
    [(1192, 1048), (1048, 404)],   # เลน 2 → 3
    [(1675, 1048), (1168, 405)],   # เส้นขวาสุด
]

# --- Speed limit per lane (km/h) ---
SPEED_LIMITS = {
    1: 70,   
    2: 80,   
    3: 100,   
}


REAL_DISTANCE_M = 12
PIXEL_DISTANCE = 480  # ไม่ใช่ 240 แล้ว
PIXEL_TO_METER = REAL_DISTANCE_M / PIXEL_DISTANCE
DEFAULT_SPEED_LIMIT = 80  # ถ้า lane -1 ใช้ค่านี้
