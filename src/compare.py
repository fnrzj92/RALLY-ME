import cv2
import numpy as np

class SwingCompare:
    """메모리(RAM) 기반으로 두 개의 3초 스윙 클립을 나란히(Side-by-Side) 비교하는 모듈"""
    def __init__(self):
        self.clip_a = []
        self.clip_b = []
        self.active = False
        self.frame_idx = 0

    def save_clip_a(self, frames):
        """현재 버퍼(직전 3초)를 기준 클립 A로 임시 저장"""
        if not frames:
            print("⚠️ 저장할 프레임이 없습니다.")
            return False
        self.clip_a = [f.copy() for f in frames]
        print(f"📌 기준 스윙(Clip A) 저장 완료 ({len(self.clip_a)} 프레임, RAM 임시 보관)")
        return True

    def toggle_compare(self, current_frames):
        """나란히 비교(Side-by-Side) 모드 ON/OFF 전환"""
        if self.active:
            self.active = False
            self.clip_b = []
            self.frame_idx = 0
            print("🔁 비교 모드 OFF (거울 모드로 복귀)")
            return False

        if not self.clip_a:
            print("⚠️ 먼저 [B] 키로 기준 스윙(Clip A)을 저장해 주세요.")
            return False
        if not current_frames:
            print("⚠️ 비교할 현재 스윙(Clip B) 버퍼가 비어 있습니다.")
            return False

        self.clip_b = [f.copy() for f in current_frames]
        self.frame_idx = 0
        self.active = True
        print(f"⚖️ 나란히 비교 모드 ON (A: {len(self.clip_a)}프레임 vs B: {len(self.clip_b)}프레임)")
        return True

    def get_frame(self, paused=False):
        """두 클립을 좌우로 붙여 한 화면으로 반환"""
        if not self.active or not self.clip_a or not self.clip_b:
            return None

        len_a, len_b = len(self.clip_a), len(self.clip_b)
        max_len = max(len_a, len_b)

        # 길이가 다르면 짧은 클립은 마지막 프레임 유지
        idx_a = min(self.frame_idx, len_a - 1)
        idx_b = min(self.frame_idx, len_b - 1)

        frame_a = self.clip_a[idx_a].copy()
        frame_b = self.clip_b[idx_b].copy()

        # 같은 크기로 맞춘 뒤 좌우로 붙이기 (절반 폭씩)
        h, w, _ = frame_a.shape
        half_w = w // 2
        frame_a = cv2.resize(frame_a, (half_w, h))
        frame_b = cv2.resize(frame_b, (half_w, h))

        cv2.putText(frame_a, "CLIP A (REF)", (15, 70), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
        cv2.putText(frame_b, "CLIP B (NOW)", (15, 70), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)

        combined = np.hstack((frame_a, frame_b))

        # 중앙 구분선
        cv2.line(combined, (half_w, 0), (half_w, h), (255, 255, 255), 2)

        if not paused:
            self.frame_idx = (self.frame_idx + 1) % max_len

        return combined