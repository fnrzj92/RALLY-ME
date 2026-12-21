import cv2
import time
import os
from collections import deque
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
import numpy as np

from src.analysis import load_reference, save_reference
from src.vision import draw_landmarks_and_angles
from src.shadow import ShadowRally
from src.compare import SwingCompare
from src.onething import OneThingGoal
from src.metrics.motion_data import MotionDataEngine
from src.metrics.swing_graph import compute_metrics, render_two_panel_graph

VIEW_MODES = ["OVERLAY", "SKELETON", "RAW"]

def main():
    model_path = "pose_landmarker_lite.task"
    pose_available = False
    landmarker = None

    try:
        if not os.path.exists(model_path):
            raise FileNotFoundError(f"{model_path} 파일이 없습니다.")
        base_options = python.BaseOptions(model_asset_path=model_path)
        options = vision.PoseLandmarkerOptions(
            base_options=base_options,
            running_mode=vision.RunningMode.VIDEO,
            num_poses=1
        )
        landmarker = vision.PoseLandmarker.create_from_options(options)
        pose_available = True
        print("✅ MediaPipe PoseLandmarker 로딩 성공!")
    except Exception as e:
        print(f"⚠️ MediaPipe Pose 초기화 실패 (스마트 거울 모드로만 실행): {e}")

    video_path = "test.mp4"
    use_video_file = os.path.exists(video_path)

    if use_video_file:
        cap = cv2.VideoCapture(video_path)
        track_side = "RIGHT"
        print(f"🎬 영상 파일 모드 실행: {video_path}")
    else:
        cap = cv2.VideoCapture(0)
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
        track_side = "LEFT"
        print("📷 웹캠(스마트 거울) 모드 실행")

    if not cap.isOpened():
        print("❌ 카메라 또는 영상을 열 수 없습니다.")
        return

    delay_seconds = 3
    estimated_fps = 30
    buffer_size = delay_seconds * estimated_fps
    frame_buffer = deque(maxlen=buffer_size)
    wrist_trail = deque(maxlen=30)

    ref_data = load_reference()
    shadow = ShadowRally(min_interval=2.0, max_interval=5.0)
    compare = SwingCompare()
    onething = OneThingGoal()
    motion = MotionDataEngine(maxlen=450)   # <-- 여기 추가!
    latest_motion = None
    show_graph = False          # 최초 실행 시 기존 화면 유지 (G 키 토글)
    frame_id_counter = 0
    metrics_buffer = deque(maxlen=buffer_size)   # 3초 버퍼용 시계열 데이터
    recorded_metrics = []                        # 최대 15초 녹화본용 시계열 데이터
    slow_metrics = []                            # 현재 슬로모션 재생 중인 클립 데이터
    prev_live_sample = None
    # 수동 구간 녹화 상태 (X 키 토글)
    is_recording = False
    recorded_clip = []
    max_record_frames = 450  # 최대 약 15초 (30fps 기준, RAM 보호)
    view_idx = 0
    show_compare = False
    paused = False
    last_frame = None
    last_metrics = None

    # 고정 길이 슬로모션 재생 상태 (웹캠/영상 공통, 완료 시 3초 지연 화면 자동 복귀)
    slow_clip = []
    slow_idx = 0.0
    slow_speed = 1.0  # 1.0(실시간/지연), 0.5, 0.25

    prev_time = time.time()
    start_time_ms = int(time.time() * 1000)
    last_timestamp_ms = -1

    print("💡 조작: [Space] 일시정지 | [2] 0.5x 리플레이 | [3] 0.25x 리플레이 | [R] 최근 3초 지연 복귀")
    print("         [V] 보기 모드(OVERLAY/SKELETON/RAW) | [C] 비교 토글 | [S] 기준 저장 | [H] 손 전환 | [ESC] 종료")

    try:
        WINDOW_NAME = "RALLY:ME v1.2 - Mirror & Ghost"
        cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)
        while True:
            view_mode = VIEW_MODES[view_idx]

            # 0. 나란히 비교(Side-by-Side) 모드인 경우
            if compare.active:
                display_frame = compare.get_frame(paused=paused)
                if display_frame is None:
                    continue
            # 1. 슬로모션 고정 구간 리플레이 중인 경우
            elif slow_speed < 1.0 and slow_clip and not paused:
                idx = int(slow_idx)
                if idx < len(slow_clip):
                    display_frame = slow_clip[idx].copy()
                    slow_idx += slow_speed
                else:
                    # 구간 재생 완료 -> 지연 누적 없이 현재 3초 지연 화면으로 자동 복귀
                    slow_speed = 1.0
                    slow_clip = []
                    slow_idx = 0.0
                    continue
            elif paused and slow_clip:
                    # 일시정지 상태에서 A/D로 이동한 정확한 프레임을 유지
                    idx = max(0, min(len(slow_clip) - 1, int(slow_idx)))
                    display_frame = slow_clip[idx].copy()
            # 2. 일반(실시간/3초 지연) 프레임 처리
            elif not paused:
                ret, frame = cap.read()
                if not ret:
                    if use_video_file:
                        cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                        wrist_trail.clear()
                        continue
                    else:
                        break

                if not use_video_file:
                    frame = cv2.flip(frame, 1)

                result = None
                if pose_available and view_mode != "RAW":
                    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
                    timestamp_ms = int(time.time() * 1000) - start_time_ms
                    if timestamp_ms <= last_timestamp_ms:
                        timestamp_ms = last_timestamp_ms + 1
                    last_timestamp_ms = timestamp_ms
                    result = landmarker.detect_for_video(mp_image, timestamp_ms)

                processed_frame, last_metrics = draw_landmarks_and_angles(
                    frame, result, wrist_trail, track_side,
                    ref_data=ref_data, view_mode=view_mode, show_compare=show_compare
                )
                now_t = time.monotonic()
                frame_id_counter += 1
                lms = last_metrics.get("landmarks") if last_metrics else None
                fh, fw = frame.shape[:2]
                curr_sample = compute_metrics(
                    frame_id_counter, now_t, track_side, lms, fw, fh, prev_sample=prev_live_sample
                )
                prev_live_sample = curr_sample
                metrics_buffer.append(curr_sample)
                latest_motion = motion.update(last_metrics, track_side)

                if use_video_file:
                    frame_buffer.append(processed_frame)
                    display_frame = processed_frame.copy()
                else:
                    frame_buffer.append(processed_frame)
                    display_frame = frame_buffer[0].copy() if len(frame_buffer) == buffer_size else processed_frame.copy()

                last_frame = display_frame.copy()
            else:
                display_frame = last_frame.copy() if last_frame is not None else None
                if display_frame is None:
                    continue

            curr_time = time.time()
            fps = 1 / (curr_time - prev_time) if (curr_time - prev_time) > 0 else 0
            prev_time = curr_time

            mode_text = "VIDEO" if use_video_file else f"DELAY {delay_seconds}s"
            state_text = "PAUSED" if paused else (f"REPLAY {slow_speed}x" if slow_speed < 1.0 else "1.0x")
            comp_text = "COMP:ON" if (show_compare and ref_data) else "COMP:OFF"
# 수동 녹화 중일 때 프레임 쌓기
            if is_recording and not paused and not compare.active:
                if len(recorded_clip) < max_record_frames:
                    recorded_clip.append(display_frame.copy())
                else:
                    is_recording = False
                    print("⚠️ 최대 녹화 길이(15초)에 도달하여 자동 종료되었습니다.")
            cv2.putText(
                display_frame,
                f"RALLY:ME v0.6 | {mode_text} | {state_text} | VIEW:{view_mode} | {comp_text} | HAND:{track_side} | FPS:{fps:.1f}",
                (15, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 0), 2
            )

            onething.draw_banner(display_frame)
            # 현재 재생 중인 프레임 위치 및 녹화본 여부 표시
            if slow_clip:
                clip_tag = "REC PLAY" if len(recorded_clip) > 0 and len(slow_clip) == len(recorded_clip) else "3s CLIP"
                info_text = f"[{clip_tag}] {int(slow_idx) + 1}/{len(slow_clip)} F"
                cv2.putText(
               display_frame,
               f"SPEED(est): {spd_txt} | SH_TILT: {sh_txt}",
               (15, 145),
               cv2.FONT_HERSHEY_SIMPLEX, 0.58, (180, 255, 100), 2
                )    
            
            shadow.update_and_draw(display_frame)
            shadow.update_and_draw(display_frame)
            if latest_motion:
                spd = latest_motion["wrist_speed_pct"]
                sh_t = latest_motion["sh_tilt"]
                spd_txt = f"{spd:.0f}%" if spd is not None else "--"
                sh_txt = f"{sh_t:+.1f} deg" if sh_t is not None else "--"
                cv2.putText(
                    display_frame,
                    f"SPEED(est): {spd_txt} | SH_TILT: {sh_txt}",
                    (15, display_frame.shape[0] - 20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.58, (180, 255, 100), 2
                )
            if is_recording:
                rec_sec = len(recorded_clip) / 30.0
                cv2.circle(display_frame, (display_frame.shape[1] - 130, 35), 8, (0, 0, 255), -1)
                cv2.putText(
                    display_frame, f"REC {rec_sec:.1f}s", (display_frame.shape[1] - 115, 42),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2
                )

            if show_graph and not compare.active:
                try:
                    # 현재 열려 있는 창의 실제 가로·세로 크기 읽기 (반응형)
                    _, _, win_w, win_h = cv2.getWindowImageRect(WINDOW_NAME)
                    if win_w < 320 or win_h < 240:
                        # 초기 창 생성 직후 값이 비정상일 때 기본값(원본 영상 크기) 사용
                        win_h, win_w = display_frame.shape[:2]

                    # 창 높이에 비례해 그래프 높이 자동 조절 (최소 110px ~ 최대 220px, 비율 약 22%)
                    graph_h = max(110, min(220, int(win_h * 0.22)))
                    vid_h = max(120, win_h - graph_h)

                    if slow_clip and slow_metrics:
                        g_img = render_two_panel_graph(
                            slow_metrics, int(slow_idx), win_w, height=graph_h, is_clip=True
                        )
                    elif metrics_buffer:
                        c_idx = len(metrics_buffer) - 1   # 버퍼의 모든 프레임(최근 3초 전체)을 그래프로 표시!
                        g_img = render_two_panel_graph(
                            list(metrics_buffer), c_idx, win_w, height=graph_h, is_clip=False
                        )
                    else:
                        g_img = None

                    if g_img is not None:
                        # 영상 비율이 찌그러지지 않게 letterbox(여백) 유지하며 창 폭에 맞추기
                        vh, vw = display_frame.shape[:2]
                        scale = min(win_w / vw, vid_h / vh)
                        nw, nh = int(vw * scale), int(vh * scale)
                        resized_vid = cv2.resize(display_frame, (nw, nh))

                        vid_canvas = np.zeros((vid_h, win_w, 3), dtype=np.uint8)
                        x_off = (win_w - nw) // 2
                        y_off = (vid_h - nh) // 2
                        vid_canvas[y_off:y_off + nh, x_off:x_off + nw] = resized_vid

                        display_frame = np.vstack((vid_canvas, g_img))
                except Exception as e:
                    print(f"⚠️ 그래프 렌더링 오류 (영상은 계속 재생): {e}")

            cv2.imshow(WINDOW_NAME, display_frame)
            cv2.imshow("RALLY:ME v1.2 - Mirror & Ghost", display_frame)
            if is_recording:
                rec_sec = len(recorded_clip) / 30.0
                cv2.circle(display_frame, (display_frame.shape[1] - 130, 35), 8, (0, 0, 255), -1)
                cv2.putText(
                    display_frame, f"REC {rec_sec:.1f}s", (display_frame.shape[1] - 115, 42),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2
                )
            cv2.imshow("RALLY:ME v0.6 - Mirror & Ghost", display_frame)

            wait_ms = 33 if (compare.active or slow_speed < 1.0) else 1
            key = cv2.waitKey(wait_ms) & 0xFF

            if key == 27:  # ESC: 즉시 중지 및 종료
                break
            elif key == ord(' '):  # Space: 일시정지/재생
                paused = not paused
            elif key in (ord('r'), ord('R')):  # R: 최근 3초 지연 화면 복귀
                slow_speed = 1.0
                slow_clip = []
                slow_idx = 0.0
                paused = False
                compare.active = False
            elif key in (ord('v'), ord('V')):  # V: 보기 모드 전환
                view_idx = (view_idx + 1) % len(VIEW_MODES)
            elif key in (ord('c'), ord('C')):  # C: 비교 모드 토글
                show_compare = not show_compare
            elif key in (ord('s'), ord('S')):  # S: 기준 자세 저장
                if last_metrics is not None:
                    save_reference(last_metrics)
                    ref_data = last_metrics
                else:
                    print("⚠️ 현재 화면에 인식된 관절 각도가 없어 저장하지 못했습니다.")
            elif key in (ord('h'), ord('H')):  # H: 추적 손 전환
                track_side = "RIGHT" if track_side == "LEFT" else "LEFT"
                wrist_trail.clear()
            elif key in (ord('t'), ord('T')):  # T: SHADOW 가상 랠리 ON/OFF
                shadow.toggle()
            elif key in (ord('b'), ord('B')):  # B: 현재 버퍼를 기준 스윙(Clip A)으로 저장
                compare.save_clip_a(list(frame_buffer))
            elif key in (ord('n'), ord('N')):  # N: Clip A vs Clip B 나란히 비교 토글
                compare.toggle_compare(list(frame_buffer))
            elif key in (ord('g'), ord('G')):  # G: v1.2 2단 그래프 표시/숨김 토글
                show_graph = not show_graph
            elif key in (ord('o'), ord('O')):  # O: ONE THING 연습 목표 순환 변경
                onething.cycle_goal()
            elif key in (ord('x'), ord('X')):  # X: 누른 만큼 수동 구간 기록 시작/종료
                if not is_recording:
                    is_recording = True
                    recorded_clip = []
                    recorded_metrics = []   # <-- 이 줄 추가!
                    compare.active = False
                    slow_speed = 1.0
                    print("🔴 수동 녹화 시작 (다시 [X]를 누르면 종료)")
                else:
                    is_recording = False
                    if len(recorded_clip) > 5:
                        slow_clip = [f.copy() for f in recorded_clip]
                        slow_idx = 0.0
                        slow_speed = 0.25  # 녹화 직후 0.25x 슬로모션으로 자동 재생
                        print(f"⏹ 녹화 종료 ({len(recorded_clip)}프레임, 약 {len(recorded_clip)/30:.1f}초) → 0.25x 재생")
                    else:
                        print("⚠️ 녹화 길이가 너무 짧습니다.")

            elif key == ord('1'):  # 1: 0.1x 초저속 슬로모션 (녹화본 우선, 없으면 3초 버퍼)
                target = recorded_clip if recorded_clip else list(frame_buffer)
                if len(target) > 5:
                    slow_clip = [f.copy() for f in target]
                    slow_idx = 0.0
                    slow_speed = 0.1
                    paused = False
                    compare.active = False

            elif key == ord('2'):  # 2: 0.5x 슬로모션
                target = recorded_clip if recorded_clip else list(frame_buffer)
                if len(target) > 5:
                    slow_clip = [f.copy() for f in target]
                    slow_idx = 0.0
                    slow_speed = 0.5
                    paused = False
                    compare.active = False

            elif key == ord('3'):  # 3: 0.25x 슬로모션
                target = recorded_clip if recorded_clip else list(frame_buffer)
                if len(target) > 5:
                    slow_clip = [f.copy() for f in target]
                    slow_idx = 0.0
                    slow_speed = 0.25
                    paused = False
                    compare.active = False

            elif key in (ord(','), ord('a'), ord('A')):  # , 또는 A: 이전 프레임 1장 이동
                if slow_clip:
                    paused = True
                    slow_idx = max(0, int(slow_idx) - 1)
                    display_frame = slow_clip[int(slow_idx)].copy()

            elif key in (ord('.'), ord('d'), ord('D')):  # . 또는 D: 다음 프레임 1장 이동
                if slow_clip:
                    paused = True
                    slow_idx = min(len(slow_clip) - 1, int(slow_idx) + 1)
                    display_frame = slow_clip[int(slow_idx)].copy()
    finally:
        if landmarker is not None:
            landmarker.close()
        cap.release()
        cv2.destroyAllWindows()

if __name__ == "__main__":
    main()