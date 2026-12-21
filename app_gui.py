import sys
import os
import time
from collections import deque

import cv2
import numpy as np
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision

from PySide6.QtCore import Qt, QTimer, Signal
from PySide6.QtGui import QImage, QPixmap
from PySide6.QtWidgets import (
    QApplication, QMainWindow, QWidget, QStackedWidget,
    QVBoxLayout, QHBoxLayout, QLabel, QPushButton,
    QFileDialog, QComboBox, QSlider, QFrame
)

from src.analysis import load_reference
from src.vision import draw_landmarks_and_angles
from src.shadow import ShadowRally
from src.compare import SwingCompare
from src.onething import OneThingGoal, PRESET_GOALS


# ---------------------------------------------------------
# 모던 다크 + 테니스 라임 스튜디오 테마
# ---------------------------------------------------------
APP_STYLE = """
QMainWindow, QWidget {
    background-color: #0B0D12;
    color: #F3F4F6;
    font-family: 'Malgun Gothic', 'Segoe UI', sans-serif;
}

/* 홈 화면 배경 래퍼 */
QWidget#HomeRoot {
    background: qlineargradient(
        x1:0, y1:0, x2:1, y2:1,
        stop:0 #0B0D12, stop:0.55 #10141C, stop:1 #111815
    );
}

/* 홈 카드 */
QFrame#HomeCard {
    background-color: #141821;
    border: 1px solid #232A38;
    border-radius: 20px;
}
QFrame#HomeCard:hover {
    background-color: #181D27;
    border: 1.5px solid #C8FF00;
}

/* 카드 상단 포인트 바 */
QFrame#CardAccentBar {
    background: qlineargradient(x1:0, y1:0, x2:1, y2:0, stop:0 #C8FF00, stop:1 #4ADE80);
    border-radius: 2px;
}
QFrame#CardAccentBarBlue {
    background: qlineargradient(x1:0, y1:0, x2:1, y2:0, stop:0 #38BDF8, stop:1 #818CF8);
    border-radius: 2px;
}

/* 아이콘 배지 */
QLabel#IconBadgeLime {
    background-color: #1F2A14;
    color: #C8FF00;
    border: 1px solid #3C521E;
    border-radius: 12px;
    font-size: 20px;
    font-weight: 800;
}
QLabel#IconBadgeBlue {
    background-color: #132234;
    color: #38BDF8;
    border: 1px solid #234266;
    border-radius: 12px;
    font-size: 20px;
    font-weight: 800;
}

/* 기능 칩 */
QLabel#FeatureChip {
    background-color: #1E2430;
    color: #D1D5DB;
    border: 1px solid #2B3342;
    border-radius: 8px;
    padding: 4px 10px;
    font-size: 11px;
    font-weight: 600;
}

/* 상단 바 & 하단 컨트롤 독 */
QFrame#TopBar, QFrame#ControlDock {
    background-color: #141821;
    border: 1px solid #232A38;
    border-radius: 14px;
}

/* 세로 구분선 */
QFrame#VDivider {
    background-color: #2A3242;
    max-width: 1px;
    min-width: 1px;
    margin-top: 6px;
    margin-bottom: 6px;
}

/* 일반 버튼 */
QPushButton {
    background-color: #1E2430;
    color: #E5E7EB;
    border: 1px solid #2D3546;
    border-radius: 10px;
    padding: 7px 12px;
    font-size: 12.5px;
    font-weight: 600;
}
QPushButton:hover {
    background-color: #283040;
    border-color: #4B5563;
}
QPushButton:pressed {
    background-color: #171B24;
}

/* 메인 액션 버튼 (라임) */
QPushButton#PrimaryBtn {
    background-color: #C8FF00;
    color: #0B0D12;
    border: none;
    border-radius: 12px;
    padding: 12px 18px;
    font-size: 14px;
    font-weight: 800;
}
QPushButton#PrimaryBtn:hover {
    background-color: #D6FF3D;
}

/* 서브 액션 버튼 (스카이 블루) */
QPushButton#SecondaryBtn {
    background-color: #38BDF8;
    color: #0B0D12;
    border: none;
    border-radius: 12px;
    padding: 12px 18px;
    font-size: 14px;
    font-weight: 800;
}
QPushButton#SecondaryBtn:hover {
    background-color: #60CCF9;
}

/* 활성 토글 / 녹화 버튼 */
QPushButton#ActiveBtn {
    background-color: #253312;
    color: #C8FF00;
    border: 1px solid #C8FF00;
}
QPushButton#RecActiveBtn {
    background-color: #42171A;
    color: #FF5C5C;
    border: 1px solid #FF5C5C;
}

/* 영상 영역 */
QLabel#VideoSurface {
    background-color: #07090C;
    border: 1px solid #232A38;
    border-radius: 16px;
}

/* 배지 */
QLabel#ModeBadge {
    background-color: #1F2A14;
    color: #C8FF00;
    border: 1px solid #3C521E;
    border-radius: 8px;
    padding: 4px 10px;
    font-size: 11.5px;
    font-weight: 800;
}
QLabel#ReplayBadge {
    background-color: #132234;
    color: #38BDF8;
    border: 1px solid #234266;
    border-radius: 8px;
    padding: 4px 10px;
    font-size: 11.5px;
    font-weight: 800;
}

/* 콤보박스 */
QComboBox {
    background-color: #1E2430;
    color: #F3F4F6;
    border: 1px solid #2D3546;
    border-radius: 10px;
    padding: 6px 12px;
    font-size: 12.5px;
    min-width: 170px;
}
QComboBox::drop-down {
    border: none;
    width: 24px;
}

/* 슬라이더 */
QSlider::groove:horizontal {
    height: 6px;
    background: #232A38;
    border-radius: 3px;
}
QSlider::sub-page:horizontal {
    background: #C8FF00;
    border-radius: 3px;
}
QSlider::handle:horizontal {
    background: #FFFFFF;
    border: 2px solid #C8FF00;
    width: 14px;
    height: 14px;
    margin: -5px 0;
    border-radius: 8px;
}
/* 오른쪽 사이드 수치 패널 */
QFrame#MetricsPanel {
    background-color: #141821;
    border: 1px solid #232A38;
    border-radius: 16px;
}
QFrame#MetricCard {
    background-color: #1B202C;
    border: 1px solid #2A3242;
    border-radius: 12px;
}
"""

VIEW_MODES = ["OVERLAY", "SKELETON", "RAW"]


# ---------------------------------------------------------
# 1. 시작 화면 (Launcher: 라이브 vs 저장 영상 선택)
# ---------------------------------------------------------
class HomePage(QWidget):
    start_live = Signal()
    start_video = Signal(str)

    def __init__(self):
        super().__init__()
        self.setObjectName("HomeRoot")
        root = QVBoxLayout(self)
        root.setContentsMargins(48, 44, 48, 36)
        root.setSpacing(20)
        root.addStretch()

        # 상단 미니 배지
        ver_pill = QLabel("●  OFFLINE TENNIS SWING STUDIO  •  v2.0")
        ver_pill.setAlignment(Qt.AlignCenter)
        ver_pill.setStyleSheet(
            "color: #C8FF00; font-size: 11.5px; font-weight: 800; letter-spacing: 1.5px;"
        )
        root.addWidget(ver_pill)

        # 브랜드 타이틀
        brand = QLabel("RALLY:ME")
        brand.setAlignment(Qt.AlignCenter)
        brand.setStyleSheet("font-size: 52px; font-weight: 900; color: #FFFFFF; letter-spacing: 4px;")
        subtitle = QLabel("혼자서도 정확하게. 방금 친 스윙을 3초 뒤 거울로 확인하고 프레임 단위로 비교하세요.")
        subtitle.setAlignment(Qt.AlignCenter)
        subtitle.setStyleSheet("font-size: 15px; color: #9CA3AF; margin-bottom: 18px;")

        root.addWidget(brand)
        root.addWidget(subtitle)

        # 선택 카드 2개
        cards_row = QHBoxLayout()
        cards_row.setSpacing(28)
        cards_row.addStretch()

        live_card = self._build_card(
            is_live=True,
            icon_txt="●",
            tag="REAL-TIME PRACTICE",
            title="라이브 연습",
            desc="웹캠을 켜고 3초 지연 거울로 방금 친 스윙을 즉시 확인합니다. 구간 녹화와 나란히 비교도 바로 할 수 있어요.",
            chips=["3초 지연 거울", "구간 녹화", "나란히 비교"],
            btn_text="웹캠으로 시작하기  →",
            on_click=self.start_live.emit,
        )
        video_card = self._build_card(
            is_live=False,
            icon_txt="▶",
            tag="OFFLINE VIDEO ANALYSIS",
            title="저장 영상 분석",
            desc="스마트폰이나 PC에 저장된 스윙 영상(.mp4, .mov)을 불러와 0.1x 슬로모션과 1프레임 이동으로 정밀 분석합니다.",
            chips=["0.1x 초저속", "1프레임 이동", "타임라인 탐색"],
            btn_text="영상 파일 불러오기  →",
            on_click=self._pick_video_file,
        )

        cards_row.addWidget(live_card)
        cards_row.addWidget(video_card)
        cards_row.addStretch()
        root.addLayout(cards_row)

        root.addStretch()

        footer = QLabel("로컬 RAM 전용 처리  •  기본 원본 영상 자동 저장 0개  •  외부 서버 전송 없음")
        footer.setAlignment(Qt.AlignCenter)
        footer.setStyleSheet("font-size: 12px; color: #6B7280;")
        root.addWidget(footer)

    def _build_card(self, is_live, icon_txt, tag, title, desc, chips, btn_text, on_click):
        card = QFrame()
        card.setObjectName("HomeCard")
        card.setFixedSize(390, 310)

        lay = QVBoxLayout(card)
        lay.setContentsMargins(28, 22, 28, 26)
        lay.setSpacing(12)

        accent = QFrame()
        accent.setFixedHeight(4)
        accent.setObjectName("CardAccentBar" if is_live else "CardAccentBarBlue")
        lay.addWidget(accent)

        top_row = QHBoxLayout()
        icon = QLabel(icon_txt)
        icon.setFixedSize(44, 44)
        icon.setAlignment(Qt.AlignCenter)
        icon.setObjectName("IconBadgeLime" if is_live else "IconBadgeBlue")

        tag_lbl = QLabel(tag)
        tag_color = "#C8FF00" if is_live else "#38BDF8"
        tag_lbl.setStyleSheet(f"color: {tag_color}; font-size: 11px; font-weight: 800; letter-spacing: 1px;")
        top_row.addWidget(icon)
        top_row.addSpacing(10)
        top_row.addWidget(tag_lbl)
        top_row.addStretch()
        lay.addLayout(top_row)

        title_lbl = QLabel(title)
        title_lbl.setStyleSheet("font-size: 25px; font-weight: 800; color: #FFFFFF;")
        desc_lbl = QLabel(desc)
        desc_lbl.setStyleSheet("font-size: 13px; color: #9CA3AF; line-height: 1.55;")
        desc_lbl.setWordWrap(True)

        chip_row = QHBoxLayout()
        chip_row.setSpacing(6)
        for c in chips:
            chip = QLabel(c)
            chip.setObjectName("FeatureChip")
            chip_row.addWidget(chip)
        chip_row.addStretch()

        btn = QPushButton(btn_text)
        btn.setObjectName("PrimaryBtn" if is_live else "SecondaryBtn")
        btn.setCursor(Qt.PointingHandCursor)
        btn.clicked.connect(on_click)

        lay.addWidget(title_lbl)
        lay.addWidget(desc_lbl)
        lay.addLayout(chip_row)
        lay.addStretch()
        lay.addWidget(btn)
        return card

    def _pick_video_file(self):
        path, _ = QFileDialog.getOpenFileName(
            self, "분석할 스윙 영상 선택", "", "Video Files (*.mp4 *.mov *.avi *.mkv)"
        )
        if path:
            self.start_video.emit(path)


# ---------------------------------------------------------
# 2. 워크스페이스 (라이브 / 저장 영상 / 녹화본 리플레이 / 비교)
# ---------------------------------------------------------
class MetricsPanel(QFrame):
    """필요할 때만 켜고 끄는 오른쪽 LIVE 수치 카드 패널"""
    def __init__(self):
        super().__init__()
        self.setObjectName("MetricsPanel")
        self.setFixedWidth(220)

        lay = QVBoxLayout(self)
        lay.setContentsMargins(14, 16, 14, 16)
        lay.setSpacing(10)

        title = QLabel("LIVE METRICS")
        title.setStyleSheet("color: #C8FF00; font-size: 11px; font-weight: 800; letter-spacing: 1.2px;")
        lay.addWidget(title)

        self.val_shoulder = self._add_card(lay, "어깨 회전", "°")
        self.val_hip = self._add_card(lay, "골반 회전", "°")
        self.val_twist = self._add_card(lay, "꼬임 (차이)", "°")
        self.val_elbow = self._add_card(lay, "팔꿈치 각도", "°")
        lay.addStretch()

        hint = QLabel("M 키 또는 하단 버튼으로\n숨기거나 펼칠 수 있습니다.")
        hint.setStyleSheet("color: #6B7280; font-size: 11px;")
        hint.setAlignment(Qt.AlignCenter)
        lay.addWidget(hint)

    def _add_card(self, parent_lay, label_text, unit):
        card = QFrame()
        card.setObjectName("MetricCard")
        c_lay = QVBoxLayout(card)
        c_lay.setContentsMargins(12, 10, 12, 10)
        c_lay.setSpacing(2)

        lbl = QLabel(label_text)
        lbl.setStyleSheet("color: #9CA3AF; font-size: 11.5px; font-weight: 700;")
        val = QLabel("--")
        val.setStyleSheet("color: #FFFFFF; font-size: 24px; font-weight: 900;")
        val.setProperty("unit", unit)

        c_lay.addWidget(lbl)
        c_lay.addWidget(val)
        parent_lay.addWidget(card)
        return val

    def update_metrics(self, metrics):
        if not metrics:
            for lbl in (self.val_shoulder, self.val_hip, self.val_twist, self.val_elbow):
                lbl.setText("--")
            return

        mapping = [
            (self.val_shoulder, metrics.get("shoulder_rot")),
            (self.val_hip, metrics.get("hip_rot")),
            (self.val_twist, metrics.get("twist")),
            (self.val_elbow, metrics.get("elbow")),
        ]
        for lbl, v in mapping:
            lbl.setText(f"{v:.1f}{lbl.property('unit')}" if v is not None else "--")

class WorkspacePage(QWidget):
    go_home = Signal()

    def __init__(self):
        super().__init__()
        self.mode = "live"  # "live" | "video"
        self.cap = None
        self.landmarker = None
        self.pose_available = False

        self.ref_data = load_reference()
        self.shadow = ShadowRally(min_interval=2.0, max_interval=5.0)
        self.compare = SwingCompare()
        self.onething = OneThingGoal()

        self.delay_seconds = 3
        self.buffer_size = self.delay_seconds * 30
        self.frame_buffer = deque(maxlen=self.buffer_size)
        self.wrist_trail = deque(maxlen=30)

        self.view_idx = 0
        self.track_side = "LEFT"
        self.paused = False
        self.playback_speed = 1.0

        # 라이브 수동 녹화 & 리플레이 상태
        self.is_recording = False
        self.recorded_clip = []
        self.recorded_metrics = []
        self.max_record_frames = 450
        self.replay_mode = False
        self.replay_idx = 0.0

        self.video_total_frames = 0
        self.video_fps = 30.0
        self.last_display_frame = None
        self.prev_time = time.time()
        self.start_time_ms = int(time.time() * 1000)
        self.last_ts_ms = -1

        self.timer = QTimer(self)
        self.timer.timeout.connect(self._on_tick)

        self._init_pose()
        self._build_ui()
        # 버튼/슬라이더가 키보드 포커스를 가로채지 않도록 설정 (단축키 항상 작동)
        for btn in self.findChildren(QPushButton):
            btn.setFocusPolicy(Qt.NoFocus)
        self.slider.setFocusPolicy(Qt.NoFocus)
        self.combo_goal.setFocusPolicy(Qt.NoFocus)

    def _init_pose(self):
        model_path = "pose_landmarker_full.task"
        try:
            if not os.path.exists(model_path):
                raise FileNotFoundError(f"{model_path} 파일이 없습니다.")
            base_options = mp_python.BaseOptions(model_asset_path=model_path)
            options = vision.PoseLandmarkerOptions(
                base_options=base_options,
                running_mode=vision.RunningMode.VIDEO,
                num_poses=1,
                min_pose_detection_confidence=0.6,
                min_pose_presence_confidence=0.6,
                min_tracking_confidence=0.6,
            )
            self.landmarker = vision.PoseLandmarker.create_from_options(options)
            self.pose_available = True
        except Exception as e:
            print(f"⚠️ MediaPipe 초기화 실패 (원본 영상만 출력): {e}")

    def _make_divider(self):
        d = QFrame()
        d.setObjectName("VDivider")
        return d

    def _build_ui(self):
        root = QVBoxLayout(self)
        root.setContentsMargins(16, 14, 16, 14)
        root.setSpacing(10)

        # [상단 헤더 바]
        top_bar = QFrame()
        top_bar.setObjectName("TopBar")
        top_lay = QHBoxLayout(top_bar)
        top_lay.setContentsMargins(12, 8, 12, 8)
        top_lay.setSpacing(10)

        self.btn_home = QPushButton("← 홈")
        self.btn_home.clicked.connect(self._handle_home)

        self.badge_mode = QLabel("LIVE MIRROR")
        self.badge_mode.setObjectName("ModeBadge")

        self.lbl_fps = QLabel("FPS: --")
        self.lbl_fps.setStyleSheet("color: #9CA3AF; font-size: 12px; font-weight: 700;")

        self.lbl_status = QLabel("")
        self.lbl_status.setStyleSheet("color: #F3F4F6; font-size: 12.5px; font-weight: 700;")

        goal_label = QLabel("ONE THING")
        goal_label.setStyleSheet("color: #C8FF00; font-size: 11px; font-weight: 800; letter-spacing: 0.8px;")
        self.combo_goal = QComboBox()
        for _, label in PRESET_GOALS:
            self.combo_goal.addItem(label)
        self.combo_goal.currentIndexChanged.connect(self._on_goal_changed)

        top_lay.addWidget(self.btn_home)
        top_lay.addWidget(self.badge_mode)
        top_lay.addWidget(self._make_divider())
        top_lay.addWidget(self.lbl_fps)
        top_lay.addWidget(self.lbl_status)
        top_lay.addStretch()
        top_lay.addWidget(goal_label)
        top_lay.addWidget(self.combo_goal)
        root.addWidget(top_bar)

        # [중앙 영상 뷰어]
        self.video_label = QLabel("카메라 또는 영상을 준비하는 중...")
        self.video_label.setObjectName("VideoSurface")
        self.video_label.setAlignment(Qt.AlignCenter)
        self.video_label.setMinimumSize(640, 360)
        # [중앙 영상 뷰어 + 오른쪽 LIVE 수치 패널(토글)]
        center_row = QHBoxLayout()
        center_row.setSpacing(12)
        center_row.addWidget(self.video_label, stretch=1)

        self.metrics_panel = MetricsPanel()
        self.metrics_panel.setVisible(False)  # 최초 실행 시 숨김
        center_row.addWidget(self.metrics_panel)
        root.addLayout(center_row, stretch=1)

        # [하단 컨트롤 독]
        dock = QFrame()
        dock.setObjectName("ControlDock")
        dock_v = QVBoxLayout(dock)
        dock_v.setContentsMargins(14, 10, 14, 12)
        dock_v.setSpacing(10)

        # 타임라인 슬라이더 (저장 영상 & 녹화본 리플레이 공통)
        self.timeline_row = QWidget()
        tl_lay = QHBoxLayout(self.timeline_row)
        tl_lay.setContentsMargins(0, 0, 0, 0)
        self.slider = QSlider(Qt.Horizontal)
        self.slider.sliderMoved.connect(self._on_seek)
        self.lbl_frame_info = QLabel("0 / 0 F")
        self.lbl_frame_info.setStyleSheet("color: #9CA3AF; font-size: 12px; font-weight: 600; min-width: 96px;")
        self.lbl_frame_info.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
        tl_lay.addWidget(self.slider, stretch=1)
        tl_lay.addWidget(self.lbl_frame_info)
        dock_v.addWidget(self.timeline_row)

        # 버튼 줄
        btn_row = QHBoxLayout()
        btn_row.setSpacing(6)

        self.btn_prev = QPushButton("◀ 1F")
        self.btn_prev.clicked.connect(lambda: self._step_frame(-1))
        self.btn_play = QPushButton("일시정지")
        self.btn_play.clicked.connect(self._toggle_pause)
        self.btn_next = QPushButton("1F ▶")
        self.btn_next.clicked.connect(lambda: self._step_frame(1))

        self.speed_btns = {}
        for spd in (0.1, 0.25, 0.5, 1.0):
            b = QPushButton(f"{spd}x")
            b.clicked.connect(lambda _, s=spd: self._set_speed(s))
            self.speed_btns[spd] = b

        self.btn_view = QPushButton("OVERLAY")
        self.btn_view.clicked.connect(self._cycle_view)

        self.btn_hand = QPushButton("LEFT")
        self.btn_hand.clicked.connect(self._toggle_hand)

        self.btn_metrics = QPushButton("수치 패널")
        self.btn_metrics.clicked.connect(self._toggle_metrics_panel)

        # 라이브 전용 버튼
        self.btn_rec = QPushButton("● 녹화")
        self.btn_rec.clicked.connect(self._toggle_record)
        self.btn_replay = QPushButton("녹화본 보기")
        self.btn_replay.clicked.connect(self._toggle_replay)
        self.btn_shadow = QPushButton("섀도우")
        self.btn_shadow.clicked.connect(self._toggle_shadow)
        self.btn_save_a = QPushButton("A 저장")
        self.btn_save_a.clicked.connect(self._save_clip_a)
        self.btn_compare = QPushButton("나란히 비교")
        self.btn_compare.clicked.connect(self._toggle_compare)

        # 저장 영상 전용 버튼
        self.btn_open_other = QPushButton("다른 영상 열기")
        self.btn_open_other.clicked.connect(self._open_another_video)

        btn_row.addWidget(self.btn_prev)
        btn_row.addWidget(self.btn_play)
        btn_row.addWidget(self.btn_next)
        btn_row.addWidget(self._make_divider())
        for spd in (0.1, 0.25, 0.5, 1.0):
            btn_row.addWidget(self.speed_btns[spd])
        btn_row.addStretch()
        btn_row.addWidget(self.btn_view)
        btn_row.addWidget(self.btn_hand)
        btn_row.addWidget(self.btn_metrics)
        btn_row.addWidget(self._make_divider())
        btn_row.addWidget(self.btn_rec)
        btn_row.addWidget(self.btn_replay)
        btn_row.addWidget(self.btn_shadow)
        btn_row.addWidget(self.btn_save_a)
        btn_row.addWidget(self.btn_compare)
        btn_row.addWidget(self.btn_open_other)
        dock_v.addLayout(btn_row)

        root.addWidget(dock)
        self._refresh_speed_styles()

    # ---------- 세션 시작/종료 ----------
    def start_session(self, mode, video_path=None):
        self.stop_session()
        self.mode = mode
        self.paused = False
        self.playback_speed = 1.0
        self.is_recording = False
        self.replay_mode = False
        self.replay_idx = 0.0
        self.recorded_clip.clear()
        self.recorded_metrics.clear()
        self.frame_buffer.clear()
        self.wrist_trail.clear()
        self.compare.active = False
        self.lbl_status.setText("")

        if mode == "live":
            self.cap = cv2.VideoCapture(0)
            self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
            self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
            self.track_side = "LEFT"
            self._set_badge("LIVE MIRROR  •  3s DELAY", is_replay=False)
            self.timeline_row.setVisible(False)
            for w in (self.btn_rec, self.btn_replay, self.btn_shadow, self.btn_save_a, self.btn_compare):
                w.setVisible(True)
            self.btn_open_other.setVisible(False)
            self._reset_toggle_styles()
        else:
            self.cap = cv2.VideoCapture(video_path)
            self.track_side = "RIGHT"
            self.video_total_frames = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT))
            self.video_fps = self.cap.get(cv2.CAP_PROP_FPS) or 30.0
            self.slider.setRange(0, max(0, self.video_total_frames - 1))
            self.slider.setValue(0)
            name = os.path.basename(video_path)
            self._set_badge(f"VIDEO STUDIO  •  {name}", is_replay=True)
            self.timeline_row.setVisible(True)
            for w in (self.btn_rec, self.btn_replay, self.btn_shadow, self.btn_save_a, self.btn_compare):
                w.setVisible(False)
            self.btn_open_other.setVisible(True)

        self.btn_hand.setText(self.track_side)
        self.btn_play.setText("일시정지")
        self._refresh_speed_styles()

        if not self.cap or not self.cap.isOpened():
            self.video_label.setText("카메라 또는 영상 파일을 열 수 없습니다.")
            return

        self.timer.start(self._calc_interval_ms())

    def stop_session(self):
        self.timer.stop()
        if self.cap is not None:
            self.cap.release()
            self.cap = None

    def _handle_home(self):
        self.stop_session()
        self.go_home.emit()

    def _set_badge(self, text, is_replay=False):
        self.badge_mode.setText(text)
        self.badge_mode.setObjectName("ReplayBadge" if is_replay else "ModeBadge")
        self._apply_repolish(self.badge_mode)

    def _reset_toggle_styles(self):
        for btn, txt in (
            (self.btn_rec, "● 녹화"),
            (self.btn_replay, "녹화본 보기"),
            (self.btn_shadow, "섀도우"),
            (self.btn_compare, "나란히 비교"),
        ):
            btn.setObjectName("")
            btn.setText(txt)
            self._apply_repolish(btn)

    # ---------- 타이머 루프 ----------
    def _calc_interval_ms(self):
        if self.mode == "video":
            base = 1000.0 / max(1.0, self.video_fps)
            return max(10, int(base / max(0.05, self.playback_speed)))
        return 30  # 라이브/비교/리플레이는 기본 30 FPS

    def _on_tick(self):
        if self.mode == "live" and self.compare.active:
            # ✅ 버그 수정: src/compare.py의 실제 메서드 get_frame(paused=...) 호출!
            display = self.compare.get_frame(paused=self.paused)
            if display is not None:
                self.last_display_frame = display
                self._render_pixmap(display)
            if self.metrics_panel.isVisible() and idx < len(self.recorded_metrics):
                self.metrics_panel.update_metrics(self.recorded_metrics[idx])
            self._update_fps()
            return

        if self.mode == "live" and self.replay_mode and self.recorded_clip:
            # ✅ 녹화본 리플레이 모드
            idx = int(self.replay_idx) % len(self.recorded_clip)
            frame = self.recorded_clip[idx].copy()
            self.slider.blockSignals(True)
            self.slider.setValue(idx)
            self.slider.blockSignals(False)
            self.lbl_frame_info.setText(f"{idx + 1} / {len(self.recorded_clip)} F")
            self.last_display_frame = frame
            self._render_pixmap(frame)
            if not self.paused:
                self.replay_idx = (self.replay_idx + self.playback_speed) % len(self.recorded_clip)
            self._update_fps()
            return

        if not self.cap or not self.cap.isOpened():
            return
        if self.paused:
            if self.last_display_frame is not None:
                self._render_pixmap(self.last_display_frame)
            return
        self._read_and_process_frame()

    def _read_and_process_frame(self):
        ret, frame = self.cap.read()
        if not ret:
            if self.mode == "video":
                self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                self.wrist_trail.clear()
            return

        if self.mode == "live":
            frame = cv2.flip(frame, 1)

        view_mode = VIEW_MODES[self.view_idx]
        processed = frame.copy()

        if self.pose_available and self.landmarker is not None:
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            ts_ms = int(time.time() * 1000) - self.start_time_ms
            if ts_ms <= self.last_ts_ms:
                ts_ms = self.last_ts_ms + 1
            self.last_ts_ms = ts_ms
            result = self.landmarker.detect_for_video(mp_img, ts_ms)
            processed, last_metrics = draw_landmarks_and_angles(
                frame, result, self.wrist_trail, self.track_side,
                ref_data=self.ref_data, view_mode=view_mode, show_compare=False
            )
            if self.metrics_panel.isVisible():
                self.metrics_panel.update_metrics(last_metrics)

        if self.mode == "live":
            self.frame_buffer.append(processed)
            display = self.frame_buffer[0].copy() if len(self.frame_buffer) == self.buffer_size else processed.copy()

            if self.is_recording:
                if len(self.recorded_clip) < self.max_record_frames:
                    self.recorded_clip.append(display.copy())
                    self.recorded_metrics.append(last_metrics)
                    self.lbl_status.setText(f"● REC {len(self.recorded_clip)/30.0:.1f}s")
                else:
                    # 15초 도달 시 자동 종료 후 리플레이 진입
                    self._finish_recording_and_replay()

            self.shadow.update_and_draw(display)
        else:
            display = processed
            cur_idx = max(0, int(self.cap.get(cv2.CAP_PROP_POS_FRAMES)) - 1)
            self.slider.blockSignals(True)
            self.slider.setValue(cur_idx)
            self.slider.blockSignals(False)
            self.lbl_frame_info.setText(f"{cur_idx + 1} / {self.video_total_frames} F")

        self._update_fps()
        self.last_display_frame = display
        self._render_pixmap(display)

    def _update_fps(self):
        now = time.time()
        fps = 1.0 / (now - self.prev_time) if (now - self.prev_time) > 0 else 0
        self.prev_time = now
        self.lbl_fps.setText(f"FPS {fps:.1f}")

    def _render_pixmap(self, bgr_frame):
        rgb = cv2.cvtColor(bgr_frame, cv2.COLOR_BGR2RGB)
        h, w, ch = rgb.shape
        qimg = QImage(rgb.data, w, h, ch * w, QImage.Format_RGB888)
        pix = QPixmap.fromImage(qimg).scaled(
            self.video_label.size(), Qt.KeepAspectRatio, Qt.SmoothTransformation
        )
        self.video_label.setPixmap(pix)

    # ---------- 컨트롤 액션 ----------
    def _toggle_pause(self):
        self.paused = not self.paused
        self.btn_play.setText("재생" if self.paused else "일시정지")

    def _set_speed(self, spd):
        self.playback_speed = spd
        self._refresh_speed_styles()
        self.timer.setInterval(self._calc_interval_ms())

    def _refresh_speed_styles(self):
        for s, btn in self.speed_btns.items():
            btn.setObjectName("ActiveBtn" if s == self.playback_speed else "")
            self._apply_repolish(btn)

    def _step_frame(self, delta):
        self.paused = True
        self.btn_play.setText("재생")
        if self.mode == "video" and self.cap:
            target = max(0, min(self.video_total_frames - 1, self.slider.value() + delta))
            self.cap.set(cv2.CAP_PROP_POS_FRAMES, target)
            self._read_and_process_frame()
        elif self.mode == "live" and self.replay_mode and self.recorded_clip:
            target = max(0, min(len(self.recorded_clip) - 1, int(self.replay_idx) + delta))
            self.replay_idx = float(target)
            self.slider.setValue(target)
            self.lbl_frame_info.setText(f"{target + 1} / {len(self.recorded_clip)} F")
            frame = self.recorded_clip[target].copy()
            self.last_display_frame = frame
            self._render_pixmap(frame)
            if self.metrics_panel.isVisible() and target < len(self.recorded_metrics):
                self.metrics_panel.update_metrics(self.recorded_metrics[target])
        elif self.mode == "live" and self.compare.active:
            max_len = max(len(self.compare.clip_a), len(self.compare.clip_b))
            if max_len > 0:
                self.compare.frame_idx = max(0, min(max_len - 1, self.compare.frame_idx + delta))
                display = self.compare.get_frame(paused=True)
                if display is not None:
                    self.last_display_frame = display
                    self._render_pixmap(display)

    def _on_seek(self, frame_idx):
        if self.mode == "video" and self.cap:
            self.cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
            self._read_and_process_frame()
        elif self.mode == "live" and self.replay_mode and self.recorded_clip:
            self.replay_idx = float(frame_idx)
            self.lbl_frame_info.setText(f"{frame_idx + 1} / {len(self.recorded_clip)} F")
            frame = self.recorded_clip[frame_idx].copy()
            self.last_display_frame = frame
            self._render_pixmap(frame)
            if self.metrics_panel.isVisible() and frame_idx < len(self.recorded_metrics):
                self.metrics_panel.update_metrics(self.recorded_metrics[frame_idx])

    def _cycle_view(self):
        self.view_idx = (self.view_idx + 1) % len(VIEW_MODES)
        self.btn_view.setText(VIEW_MODES[self.view_idx])

    def _toggle_hand(self):
        self.track_side = "RIGHT" if self.track_side == "LEFT" else "LEFT"
        self.wrist_trail.clear()
        self.btn_hand.setText(self.track_side)
    def _toggle_metrics_panel(self):
        show = not self.metrics_panel.isVisible()
        self.metrics_panel.setVisible(show)
        self.btn_metrics.setObjectName("ActiveBtn" if show else "")
        self.btn_metrics.setText("수치 패널 ON" if show else "수치 패널")
        self._apply_repolish(self.btn_metrics)
    def _toggle_record(self):
        if self.compare.active:
            self._toggle_compare()
        if not self.is_recording:
            self.replay_mode = False
            self.timeline_row.setVisible(False)
            self.btn_replay.setObjectName("")
            self.btn_replay.setText("녹화본 보기")
            self._apply_repolish(self.btn_replay)
            self._set_badge("LIVE MIRROR  •  RECORDING", is_replay=False)
            self.recorded_metrics.clear()
            self.recorded_clip.clear()
            self.is_recording = True
            self.paused = False
            self.btn_play.setText("일시정지")
            self.btn_rec.setObjectName("RecActiveBtn")
            self.btn_rec.setText("■ 녹화 중지")
            self._apply_repolish(self.btn_rec)
        else:
            self._finish_recording_and_replay()

    def _finish_recording_and_replay(self):
        self.is_recording = False
        self.btn_rec.setObjectName("")
        self.btn_rec.setText("● 녹화")
        self._apply_repolish(self.btn_rec)
        if self.recorded_clip:
            self._enter_replay()
        else:
            self.lbl_status.setText("저장된 프레임이 없습니다")
            self._set_badge("LIVE MIRROR  •  3s DELAY", is_replay=False)

    def _enter_replay(self):
        self.replay_mode = True
        self.replay_idx = 0.0
        self.paused = False
        self.playback_speed = 0.25
        self._refresh_speed_styles()
        self.btn_play.setText("일시정지")
        self.slider.setRange(0, max(0, len(self.recorded_clip) - 1))
        self.slider.setValue(0)
        self.timeline_row.setVisible(True)
        self.lbl_status.setText(f"녹화본 ({len(self.recorded_clip)}F)")
        self._set_badge("REC REPLAY  •  0.25x", is_replay=True)
        self.btn_replay.setObjectName("ActiveBtn")
        self.btn_replay.setText("거울 복귀")
        self._apply_repolish(self.btn_replay)

    def _toggle_replay(self):
        if not self.recorded_clip:
            self.lbl_status.setText("먼저 [● 녹화]로 스윙을 찍어주세요")
            return
        if self.compare.active:
            self._toggle_compare()
        if not self.replay_mode:
            self._enter_replay()
        else:
            self.replay_mode = False
            self.timeline_row.setVisible(False)
            self.playback_speed = 1.0
            self._refresh_speed_styles()
            self.lbl_status.setText("")
            self._set_badge("LIVE MIRROR  •  3s DELAY", is_replay=False)
            self.btn_replay.setObjectName("")
            self.btn_replay.setText("녹화본 보기")
            self._apply_repolish(self.btn_replay)

    def _toggle_shadow(self):
        self.shadow.toggle()
        on = self.shadow.active
        self.btn_shadow.setText("섀도우 ON" if on else "섀도우")
        self.btn_shadow.setObjectName("ActiveBtn" if on else "")
        self._apply_repolish(self.btn_shadow)

    def _save_clip_a(self):
        # 녹화본이 있으면 녹화본을, 없으면 최근 3초 버퍼를 기준 스윙 A로 저장
        src = self.recorded_clip if (self.replay_mode and self.recorded_clip) else list(self.frame_buffer)
        ok = self.compare.save_clip_a(src)
        self.lbl_status.setText(f"기준 A 저장됨 ({len(src)}F)" if ok else "저장할 영상 없음")

    def _toggle_compare(self):
        if not self.compare.active:
            src = self.recorded_clip if (self.replay_mode and self.recorded_clip) else list(self.frame_buffer)
            ok = self.compare.toggle_compare(src)
            if not ok:
                self.lbl_status.setText("먼저 [A 저장]을 눌러주세요")
                return
            self.lbl_status.setText("CLIP A vs CLIP B 비교 중")
            self._set_badge("COMPARE  •  SIDE BY SIDE", is_replay=True)
            self.btn_compare.setObjectName("ActiveBtn")
            self.btn_compare.setText("비교 종료")
        else:
            self.compare.toggle_compare([])
            self.lbl_status.setText("")
            self._set_badge("LIVE MIRROR  •  3s DELAY", is_replay=False)
            self.btn_compare.setObjectName("")
            self.btn_compare.setText("나란히 비교")
        self._apply_repolish(self.btn_compare)

    def _on_goal_changed(self, idx):
        self.onething.goal_idx = idx

    def _open_another_video(self):
        path, _ = QFileDialog.getOpenFileName(
            self, "분석할 스윙 영상 선택", "", "Video Files (*.mp4 *.mov *.avi *.mkv)"
        )
        if path:
            self.start_session("video", path)

    @staticmethod
    def _apply_repolish(widget):
        widget.style().unpolish(widget)
        widget.style().polish(widget)

    def closeEvent(self, event):
        self.stop_session()
        if self.landmarker is not None:
            self.landmarker.close()
        event.accept()


# ---------------------------------------------------------
# 메인 윈도우
# ---------------------------------------------------------
class RallyMeApp(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("RALLY:ME Studio v2.0")
        self.resize(1280, 780)
        self.setMinimumSize(980, 640)
        self.setStyleSheet(APP_STYLE)

        self.stack = QStackedWidget()
        self.setCentralWidget(self.stack)

        self.home = HomePage()
        self.workspace = WorkspacePage()

        self.stack.addWidget(self.home)
        self.stack.addWidget(self.workspace)

        self.home.start_live.connect(self._open_live)
        self.home.start_video.connect(self._open_video)
        self.workspace.go_home.connect(lambda: self.stack.setCurrentWidget(self.home))

    def _open_live(self):
        self.stack.setCurrentWidget(self.workspace)
        self.workspace.start_session("live")

    def _open_video(self, path):
        self.stack.setCurrentWidget(self.workspace)
        self.workspace.start_session("video", path)
    def keyPressEvent(self, event):
        if self.stack.currentWidget() != self.workspace:
            super().keyPressEvent(event)
            return

        key = event.key()
        ws = self.workspace

        if key in (Qt.Key_A, Qt.Key_Comma):
            ws._step_frame(-1)
        elif key in (Qt.Key_D, Qt.Key_Period):
            ws._step_frame(1)
        elif key == Qt.Key_Space:
            ws._toggle_pause()
        elif key == Qt.Key_1:
            ws._set_speed(0.1)
        elif key == Qt.Key_2:
            ws._set_speed(0.5)
        elif key == Qt.Key_3:
            ws._set_speed(0.25)
        elif key == Qt.Key_4:
            ws._set_speed(1.0)
        elif key == Qt.Key_V:
            ws._cycle_view()
        elif key == Qt.Key_H:
            ws._toggle_hand()
        elif key == Qt.Key_M:
            ws._toggle_metrics_panel()
        elif key == Qt.Key_X and ws.mode == "live":
            ws._toggle_record()
        elif key == Qt.Key_T and ws.mode == "live":
            ws._toggle_shadow()
        elif key == Qt.Key_B and ws.mode == "live":
            ws._save_clip_a()
        elif key == Qt.Key_N and ws.mode == "live":
            ws._toggle_compare()
        elif key == Qt.Key_R and ws.mode == "live":
            if ws.compare.active:
                ws._toggle_compare()
            elif ws.replay_mode:
                ws._toggle_replay()
        elif key == Qt.Key_Escape:
            ws._handle_home()
        else:
            super().keyPressEvent(event)
    def closeEvent(self, event):
        self.workspace.stop_session()
        event.accept()


if __name__ == "__main__":
    app = QApplication(sys.argv)
    win = RallyMeApp()
    win.show()
    sys.exit(app.exec())