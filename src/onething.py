import cv2

PRESET_GOALS = [
    ("1", "FREE RALLY (자유 랠리 연습)"),
    ("2", "LATE PREP (준비 동작 늦지 않기)"),
    ("3", "EARLY OPEN (몸이 빨리 열리지 않기)"),
    ("4", "EARLY BEND (팔이 너무 빨리 꺾이지 않기)"),
    ("5", "BALANCE (스윙 후 중심 유지)"),
]

class OneThingGoal:
    """오늘 집중할 단 하나의 연습 목표와 선택적 코치 메모를 관리하는 모듈"""
    def __init__(self):
        self.goal_idx = 0
        self.memo = ""

    def get_label(self):
        return PRESET_GOALS[self.goal_idx][1]

    def get_short_tag(self):
        # OpenCV 화면 표시용 (한글 깨짐 방지 영문 태그)
        full = PRESET_GOALS[self.goal_idx][1]
        return full.split(" (")[0]

    def cycle_goal(self):
        """G 키를 누를 때마다 다음 연습 목표로 순환"""
        self.goal_idx = (self.goal_idx + 1) % len(PRESET_GOALS)
        print(f"🎯 ONE THING 변경: {self.get_label()}")

    def draw_banner(self, frame):
        """화면 상단에 오늘의 연습 목표 배너 고정 표시"""
        h, w, _ = frame.shape
        text = f"ONE THING: {self.get_short_tag()}"
        cv2.rectangle(frame, (15, 50), (420, 82), (40, 40, 40), -1)
        cv2.putText(
            frame, text, (25, 72),
            cv2.FONT_HERSHEY_SIMPLEX, 0.58, (0, 220, 255), 2
        )