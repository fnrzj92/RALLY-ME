import cv2
import numpy as np
from src.analysis import calculate_angle

POSE_CONNECTIONS = [
    (11, 12), (11, 13), (13, 15), (12, 14), (14, 16),  # 어깨, 팔꿈치, 손목
    (11, 23), (12, 24), (23, 24),                      # 몸통
    (23, 25), (25, 27), (24, 26), (26, 28)             # 골반, 무릎, 발목
]
# 관절 스무딩(EMA) 상태 저장용 (잔떨림 & 급격한 튐 방지)
_SMOOTH_LANDMARKS = {}
EMA_ALPHA = 0.45         # 값이 작을수록 부드럽고, 클수록 빠릿함 (0.35~0.55 권장)
MAX_JUMP_NORM = 0.18     # 한 프레임에 화면의 18% 이상 확 튀면 오인식으로 간주

def draw_landmarks_and_angles(
    frame,
    detection_result,
    wrist_trail,
    track_side,
    ref_data=None,
    view_mode="OVERLAY",
    show_compare=False
):
    """
    view_mode:
      - 'RAW': 원본 영상만 출력
      - 'SKELETON': 어두운 배경 위에 관절/기준선/궤적만 출력
      - 'OVERLAY': 원본 영상 위에 관절/기준선/궤적 겹쳐 출력
    """
    current_metrics = None
    h, w, _ = frame.shape

    if view_mode == "SKELETON":
        canvas = np.zeros_like(frame)
    else:
        canvas = frame

    if view_mode == "RAW" or not detection_result or not detection_result.pose_landmarks:
        return canvas, current_metrics

    if track_side == "RIGHT":
        sh_idx, el_idx, wr_idx = 12, 14, 16
        hip_idx, knee_idx, ankle_idx = 24, 26, 28
    else:
        sh_idx, el_idx, wr_idx = 11, 13, 15
        hip_idx, knee_idx, ankle_idx = 23, 25, 27

    for pose_idx, pose_landmarks in enumerate(detection_result.pose_landmarks):
        # 1. 머리·어깨·골반 기준선 그리기 (관찰용)
        nose = pose_landmarks[0]
        l_sh, r_sh = pose_landmarks[11], pose_landmarks[12]
        l_hip, r_hip = pose_landmarks[23], pose_landmarks[24]

        if l_sh.visibility > 0.5 and r_sh.visibility > 0.5:
            sh_y = int(((l_sh.y + r_sh.y) / 2) * h)
            cv2.line(canvas, (0, sh_y), (w, sh_y), (255, 200, 0), 1)
        if l_hip.visibility > 0.5 and r_hip.visibility > 0.5:
            hip_y = int(((l_hip.y + r_hip.y) / 2) * h)
            cv2.line(canvas, (0, hip_y), (w, hip_y), (255, 100, 0), 1)
        if nose.visibility > 0.5:
            nose_x = int(nose.x * w)
            cv2.line(canvas, (nose_x, 0), (nose_x, h), (200, 200, 200), 1)

        # 2. 관절 선 그리기
        for start_idx, end_idx in POSE_CONNECTIONS:
            start, end = pose_landmarks[start_idx], pose_landmarks[end_idx]
            if start.visibility > 0.5 and end.visibility > 0.5:
                cv2.line(
                    canvas,
                    (int(start.x * w), int(start.y * h)),
                    (int(end.x * w), int(end.y * h)),
                    (0, 255, 255), 3
                )

        # 3. 관절 점 그리기
        # 관절 점 그리기 (얼굴 0~10번 제외, 몸·팔·다리 11~28번만 표시)
        for lm_idx, lm in enumerate(pose_landmarks):
            if 11 <= lm_idx <= 28 and lm.visibility > 0.5:
                cv2.circle(frame, (int(lm.x * w), int(lm.y * h)), 5, (0, 0, 255), -1)

        elbow_angle = None
        knee_angle = None

        # 4. 팔꿈치 각도 (단순 관찰용) & 손목 궤적
        sh, el, wr = pose_landmarks[sh_idx], pose_landmarks[el_idx], pose_landmarks[wr_idx]
        if sh.visibility > 0.5 and el.visibility > 0.5 and wr.visibility > 0.5:
            elbow_angle = calculate_angle((sh.x, sh.y), (el.x, el.y), (wr.x, wr.y))
            cv2.putText(
                canvas, f"{int(elbow_angle)} deg", (int(el.x * w) + 10, int(el.y * h)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2
            )
            if pose_idx == 0:
                wrist_trail.append((int(wr.x * w), int(wr.y * h)))

        # 5. 무릎 각도 (단순 관찰용)
        hip, knee, ankle = pose_landmarks[hip_idx], pose_landmarks[knee_idx], pose_landmarks[ankle_idx]
        if hip.visibility > 0.5 and knee.visibility > 0.5 and ankle.visibility > 0.5:
            knee_angle = calculate_angle((hip.x, hip.y), (knee.x, knee.y), (ankle.x, ankle.y))
            cv2.putText(
                canvas, f"{int(knee_angle)} deg", (int(knee.x * w) + 10, int(knee.y * h)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2
            )

        if pose_idx == 0:
            def _lm(idx):
                p = pose_landmarks[idx]
                return {"x": float(p.x), "y": float(p.y), "v": float(p.visibility)}
            # 어깨 회전(수평 대비 각도), 골반 회전, 꼬임(X-Factor) 계산
        l_sh, r_sh = pose_landmarks[11], pose_landmarks[12]
        l_hip, r_hip = pose_landmarks[23], pose_landmarks[24]
        shoulder_rot, hip_rot, twist = None, None, None

        if l_sh.visibility > 0.5 and r_sh.visibility > 0.5:
            dx = r_sh.x - l_sh.x
            dy = r_sh.y - l_sh.y
            shoulder_rot = round(abs(np.degrees(np.arctan2(dy, dx))), 1)

        if l_hip.visibility > 0.5 and r_hip.visibility > 0.5:
            dx = r_hip.x - l_hip.x
            dy = r_hip.y - l_hip.y
            hip_rot = round(abs(np.degrees(np.arctan2(dy, dx))), 1)

        if shoulder_rot is not None and hip_rot is not None:
            twist = round(abs(shoulder_rot - hip_rot), 1)
            current_metrics = {
                "elbow": round(elbow_angle, 1) if elbow_angle is not None else None,
                "knee": round(knee_angle, 1) if knee_angle is not None else None,
                "shoulder_rot": shoulder_rot,
                "hip_rot": hip_rot,
                "twist": twist,
                "hand": track_side,
                "landmarks": {
                    "nose": _lm(0),
                    "l_sh": _lm(11), "r_sh": _lm(12),
                    "l_el": _lm(13), "r_el": _lm(14),
                    "l_wr": _lm(15), "r_wr": _lm(16),
                    "l_hip": _lm(23), "r_hip": _lm(24),
                    "l_knee": _lm(25), "r_knee": _lm(26),
                }
                
            }
            
            # 좌표 스무딩(EMA) 적용: 각 관절의 x, y, visibility를 부드럽게 보정
        smoothed_lms = []
        for lm_idx, lm in enumerate(pose_landmarks):
            key = (pose_idx, lm_idx)
            if lm.visibility > 0.5:
                if key in _SMOOTH_LANDMARKS:
                    px, py, pv = _SMOOTH_LANDMARKS[key]
                    dist = ((lm.x - px) ** 2 + (lm.y - py) ** 2) ** 0.5
                    if dist > MAX_JUMP_NORM:
                        # 비정상적으로 멀리 튄 경우 이전 안정 좌표 유지
                        sx, sy, sv = px, py, pv * 0.9
                    else:
                        sx = EMA_ALPHA * lm.x + (1.0 - EMA_ALPHA) * px
                        sy = EMA_ALPHA * lm.y + (1.0 - EMA_ALPHA) * py
                        sv = lm.visibility
                else:
                    sx, sy, sv = lm.x, lm.y, lm.visibility
                _SMOOTH_LANDMARKS[key] = (sx, sy, sv)
                smoothed_lms.append(type("LM", (), {"x": sx, "y": sy, "visibility": sv})())
            else:
                smoothed_lms.append(lm)
        pose_landmarks = smoothed_lms

    # 6. 손목 스윙 궤적 그리기
    for i in range(1, len(wrist_trail)):
        thickness = int(np.sqrt(i / len(wrist_trail)) * 5) + 1
        cv2.line(canvas, wrist_trail[i - 1], wrist_trail[i], (0, 165, 255), thickness)

    # 7. 비교 모드 ON & 기준 자세 존재 시 단순 수치 비교만 표시 (판정 색상 제거)
    if show_compare and ref_data and current_metrics:
        y_pos = h - 70
        cv2.rectangle(canvas, (15, y_pos - 30), (460, h - 10), (0, 0, 0), -1)

        if ref_data.get("elbow") is not None and current_metrics.get("elbow") is not None:
            diff_e = current_metrics["elbow"] - ref_data["elbow"]
            cv2.putText(
                canvas,
                f"ELBOW diff: {diff_e:+.1f} deg (Ref: {ref_data['elbow']})",
                (35, y_pos), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2
            )

        if ref_data.get("knee") is not None and current_metrics.get("knee") is not None:
            diff_k = current_metrics["knee"] - ref_data["knee"]
            cv2.putText(
                canvas,
                f"KNEE  diff: {diff_k:+.1f} deg (Ref: {ref_data['knee']})",
                (35, y_pos + 30), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2
            )

    return canvas, current_metrics