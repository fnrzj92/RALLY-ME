import math
import time
import cv2
import numpy as np


def _calc_elbow_angle(sh, el, wr):
    """2D 어깨-팔꿈치-손목 벡터 사이각(°) 계산 (0~180)"""
    v1 = (sh[0] - el[0], sh[1] - el[1])
    v2 = (wr[0] - el[0], wr[1] - el[1])
    mag1 = math.hypot(*v1)
    mag2 = math.hypot(*v2)
    if mag1 < 1e-6 or mag2 < 1e-6:
        return None
    cos_theta = max(-1.0, min(1.0, (v1[0] * v2[0] + v1[1] * v2[1]) / (mag1 * mag2)))
    return round(math.degrees(math.acos(cos_theta)), 1)


def compute_metrics(frame_id, timestamp, track_side, lms, frame_w, frame_h, prev_sample=None, min_vis=0.5):
    """
    단일 프레임의 관절 데이터와 2대 핵심 지표(팔꿈치 각도 °, 손목 이동 속도 px/s)를 산출.
    계산 불가(첫 프레임, dt<=0, 신뢰도 부족, 가림 등) 시 None 반환 (임의 대체 금지).
    """
    sample = {
        "frame_id": frame_id,
        "t": timestamp,
        "hand": track_side,
        "elbow_deg": None,
        "wrist_px_s": None,
        "wr_px": None,
        "valid": False,
    }
    if not lms:
        return sample

    sh_k, el_k, wr_k = ("r_sh", "r_el", "r_wr") if track_side == "RIGHT" else ("l_sh", "l_el", "l_wr")
    sh, el, wr = lms.get(sh_k), lms.get(el_k), lms.get(wr_k)
    if not sh or not el or not wr:
        return sample

    # 팔꿈치 각도 (어깨, 팔꿈치, 손목 모두 신뢰도 통과 시)
    if sh["v"] >= min_vis and el["v"] >= min_vis and wr["v"] >= min_vis:
        sh_px = (sh["x"] * frame_w, sh["y"] * frame_h)
        el_px = (el["x"] * frame_w, el["y"] * frame_h)
        wr_px = (wr["x"] * frame_w, wr["y"] * frame_h)
        sample["elbow_deg"] = _calc_elbow_angle(sh_px, el_px, wr_px)
        sample["valid"] = True

    # 손목 화면상 이동 속도 (px/s, 원본 해상도 기준)
    if wr["v"] >= min_vis:
        wr_px = (wr["x"] * frame_w, wr["y"] * frame_h)
        sample["wr_px"] = wr_px
        if prev_sample is not None and prev_sample.get("wr_px") is not None:
            dt = timestamp - prev_sample["t"]
            if dt > 0:
                px, py = prev_sample["wr_px"]
                dist_px = math.hypot(wr_px[0] - px, wr_px[1] - py)
                sample["wrist_px_s"] = round(dist_px / dt, 1)

    return sample


def render_two_panel_graph(samples, current_idx, width, height=180, window_sec=3.0, is_clip=False):
    """
    영상 하단에 부착할 소형 2단 그래프(Elbow Angle / Wrist Speed) 이미지를 생성.
    렌더링 실패 시에도 원본 영상은 유지되도록 None을 반환할 수 있음.
    """
    canvas = np.full((height, width, 3), 24, dtype=np.uint8)
    if not samples or current_idx < 0 or current_idx >= len(samples):
        cv2.putText(canvas, "NO GRAPH DATA", (15, height // 2), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (150, 150, 150), 1)
        return canvas

    curr = samples[current_idx]
    if is_clip:
        t0 = samples[0]["t"]
        t_end = max(t0 + 0.1, samples[-1]["t"])
        visible = samples
    else:
        # 실시간/3초 지연: 미래 데이터는 절대 표시하지 않고 현재 프레임까지만 출력
        visible = samples[: current_idx + 1]
        t_end = curr["t"]
        t0 = t_end - window_sec

    dur = max(1e-3, t_end - t0)
    pad_l, pad_r, pad_t, pad_b = 75, 20, 22, 20
    plot_w = max(10, width - pad_l - pad_r)
    half_h = height // 2

    def _draw_panel(y_top, y_bot, key, title, unit, y_min, y_max, color):
        ph = max(10, y_bot - y_top)
        cv2.rectangle(canvas, (pad_l, y_top), (width - pad_r, y_bot), (45, 45, 45), 1)

        # 현재 수치 텍스트 (없으면 '—')
        val = curr.get(key)
        val_txt = f"{val:.1f} {unit}" if val is not None else "--"
        cv2.putText(canvas, f"{title}: {val_txt}", (pad_l + 6, y_top - 6),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1)

        # 자동 스케일 (속도는 최대값 기반 여유 확보)
        vals = [s[key] for s in visible if s.get(key) is not None and s["t"] >= t0]
        if y_max is None:
            mx = max(vals) if vals else 100.0
            vmax = max(100.0, mx * 1.2)
            vmin = 0.0
        else:
            vmin, vmax = y_min, y_max

        # 결측치(None)에서 선을 끊어 공백 처리 (보간 금지)
        prev_pt = None
        for s in visible:
            if s["t"] < t0:
                continue
            v = s.get(key)
            if v is None:
                prev_pt = None
                continue
            x = int(pad_l + ((s["t"] - t0) / dur) * plot_w)
            ratio = max(0.0, min(1.0, (v - vmin) / max(1e-3, vmax - vmin)))
            y = int(y_bot - ratio * (ph - 4) - 2)
            pt = (x, y)
            if prev_pt is not None:
                cv2.line(canvas, prev_pt, pt, color, 2)
            else:
                cv2.circle(canvas, pt, 2, color, -1)
            prev_pt = pt

        # 재생 위치 세로 커서 (Playhead)
        cx = int(pad_l + ((curr["t"] - t0) / dur) * plot_w)
        cv2.line(canvas, (cx, y_top), (cx, y_bot), (0, 255, 255), 1)

        # Y축 라벨
        cv2.putText(canvas, f"{int(vmax)}", (12, y_top + 12), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (160, 160, 160), 1)
        cv2.putText(canvas, f"{int(vmin)}", (12, y_bot - 2), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (160, 160, 160), 1)

    _draw_panel(pad_t, half_h - 10, "elbow_deg", "Elbow Angle", "deg", 0.0, 180.0, (120, 255, 120))
    _draw_panel(half_h + pad_t - 4, height - pad_b, "wrist_px_s", "Wrist Speed", "px/s", 0.0, None, (80, 200, 255))

    # 시간축(초) 표시
    cv2.putText(canvas, f"0.0s", (pad_l, height - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (180, 180, 180), 1)
    cv2.putText(canvas, f"{dur:.1f}s (t={curr['t'] - t0:.2f}s)", (width - 170, height - 4),
                cv2.FONT_HERSHEY_SIMPLEX, 0.38, (180, 180, 180), 1)
    return canvas