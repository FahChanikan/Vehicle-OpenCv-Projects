from config import SPEED_LIMITS, DEFAULT_SPEED_LIMIT

def evaluate_speed(speed_kmh: float, lane_id: int):
    """
    รับความเร็ว (km/h) และ lane_id
    คืนค่า: (is_overspeed: bool, message_en: str)
    """
    limit = SPEED_LIMITS.get(lane_id, DEFAULT_SPEED_LIMIT)

    if speed_kmh <= 0:
        return False, "Speed not available"

    if speed_kmh <= limit:
        return False, f"Within speed limit (limit {limit} km/h)."

    diff = speed_kmh - limit
    if diff < 10:
        level = "Minor overspeeding"
    elif diff < 20:
        level = "Moderate overspeeding"
    else:
        level = "Severe overspeeding"

    message = (
        f"{level}: Lane {lane_id} speed limit {limit} km/h, "
        f"detected {speed_kmh:.1f} km/h – subject to fine."
    )
    return True, message
