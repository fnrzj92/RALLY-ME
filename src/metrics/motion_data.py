import math
import time
from collections import deque


class MotionDataEngine:
    """프레임별 관절 좌표·각도·손목 상대 속도를 시계열로 기록하는 v1.2 분석 엔진"""
    def __init__(self, maxlen=450, min_vis=0.5):
        self.history = deque(maxlen=maxlen)
        self.min_vis = min_vis
        self.max_wrist_speed = 1e-6  # 세션 내 최고 손목 속도 (정규화 좌표/초)
        self.last_wrist = None       # (t, x, y)
        self.ema_speed = 0.0         # 노이즈 완화용 EMA 속도

    def reset(self):
        self.history.clear()
        self.max_wrist_speed = 1e-6
        self.last_wrist = None
        self.ema_speed = 0.0

    def _tilt_deg(self, p1, p2):
        """두 점의 화면상 기울기(도 단위, 2D 추정치)"""
        if p1["v"] < self.min_vis or p2["v"] < self.min_vis:
            return None
        return round(math.degrees(math.atan2(p2["y"] - p1["y"], p2["x"] - p1["x"])), 1)

    def update(self, metrics, track_side):
        now = time.monotonic()
        if not metrics or "landmarks" not in metrics:
            return None

        lms = metrics["landmarks"]
        wr_key = "r_wr" if track_side == "RIGHT" else "l_wr"
        wr = lms[wr_key]

        # 1. 손목 상대 속도 계산 (정규화 거리 / 실제 경과 시간)
        raw_speed = None
        if wr["v"] >= self.min_vis:
            if self.last_wrist is not None:
                prev_t, prev_x, prev_y = self.last_wrist
                dt = now - prev_t
                if dt > 0.001:
                    dist = math.hypot(wr["x"] - prev_x, wr["y"] - prev_y)
                    raw_speed = dist / dt
                    self.ema_speed = 0.35 * raw_speed + 0.65 * self.ema_speed
                    if self.ema_speed > self.max_wrist_speed:
                        self.max_wrist_speed = self.ema_speed
            self.last_wrist = (now, wr["x"], wr["y"])

        rel_speed_pct = None
        if raw_speed is not None and self.max_wrist_speed > 1e-4:
            rel_speed_pct = round(min(100.0, (self.ema_speed / self.max_wrist_speed) * 100.0), 1)

        # 2. 어깨·골반 화면상 기울기 (2D 추정치)
        sh_tilt = self._tilt_deg(lms["l_sh"], lms["r_sh"])
        hip_tilt = self._tilt_deg(lms["l_hip"], lms["r_hip"])

        entry = {
            "t": now,
            "elbow": metrics.get("elbow"),
            "knee": metrics.get("knee"),
            "sh_tilt": sh_tilt,
            "hip_tilt": hip_tilt,
            "wrist_speed_pct": rel_speed_pct,
        }
        self.history.append(entry)
        return entry