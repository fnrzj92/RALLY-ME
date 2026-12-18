import random
import time
import threading
import cv2

try:
    import winsound
except ImportError:
    winsound = None

class ShadowRally:
    """무작위 타격 신호(시각/청각)를 생성해 준비 동작을 연습하는 SHADOW 모듈"""
    def __init__(self, min_interval=2.0, max_interval=5.0, signal_duration=0.8):
        self.min_interval = min_interval
        self.max_interval = max_interval
        self.signal_duration = signal_duration

        self.active = False
        self.next_signal_time = 0.0
        self.signal_end_time = 0.0
        self.cue_count = 0

    def toggle(self):
        self.active = not self.active
        if self.active:
            self.cue_count = 0
            self._schedule_next(time.monotonic())
            print("🎾 SHADOW(가상 랠리) 모드 ON")
        else:
            print(f"🎾 SHADOW 모드 OFF (총 신호 횟수: {self.cue_count}회)")
        return self.active

    def _schedule_next(self, now):
        delay = random.uniform(self.min_interval, self.max_interval)
        self.next_signal_time = now + delay

    def _play_beep_async(self):
        if winsound is None:
            return
        def _beep():
            try:
                winsound.Beep(1000, 180)  # 1000Hz, 0.18초
            except RuntimeError:
                pass
        threading.Thread(target=_beep, daemon=True).start()

    def update_and_draw(self, frame):
        if not self.active:
            return

        now = time.monotonic()
        h, w, _ = frame.shape

        # 신호 발생 시점 체크 (단조 증가 시간 monotonic 사용)
        if now >= self.next_signal_time:
            self.cue_count += 1
            self.signal_end_time = now + self.signal_duration
            self._schedule_next(now)
            self._play_beep_async()

        # 신호 표시 구간이면 화면 상단 중앙에 시각적 플래시 출력
        if now < self.signal_end_time:
            box_w, box_h = 340, 80
            x1, y1 = (w - box_w) // 2, 60
            x2, y2 = x1 + box_w, y1 + box_h
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 0, 255), -1)
            cv2.putText(
                frame, "HIT! (READY)", (x1 + 45, y1 + 52),
                cv2.FONT_HERSHEY_SIMPLEX, 1.1, (255, 255, 255), 3
            )
        else:
            remaining = max(0.0, self.next_signal_time - now)
            cv2.putText(
                frame, f"SHADOW ON | Cues: {self.cue_count} | Wait...",
                (w - 310, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2
            )