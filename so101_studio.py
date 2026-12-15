#!/usr/bin/env python3
"""SO-101 Unified Robotics Studio (PyQt6) — Arm Calibration, 4-DoF IK, ChArUco Intrinsics, Extrinsics, ArUco Verify & Digital Twin."""

import json
import os
import subprocess
import sys
import threading
import time
from pathlib import Path

import cv2
import numpy as np
from PyQt6.QtCore import Qt, QTimer, pyqtSignal, QObject
from PyQt6.QtGui import QImage, QPixmap, QKeySequence, QShortcut
from PyQt6.QtWidgets import (
    QApplication,
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFormLayout,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMainWindow,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QSlider,
    QSpinBox,
    QTabWidget,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)

from lerobot.robots.so_follower import SO101Follower, SO101FollowerConfig
from so101_kinematics_safe import SO101Kinematics, JOINT_NAMES, WRIST_ROLL_LIMIT_DEG
from so101_pro_controller import ProIKSolver
from calibrate_pitch_offsets import solve_offsets, BACK_EDGE_X_MM, TABLE_Z_MM, PITCH_JOINTS
from calibrate_camera_charuco import (
    create_charuco,
    board_signature,
    is_novel_pose,
    solve_and_save,
    SQUARES_X,
    SQUARES_Y,
)
from calibrate_hand_eye_table import kabsch_rigid_transform, rvec_tvec_to_matrix
from reliability_boundary1 import Boundary1VisualGate
from reliability_boundary2 import (
    Boundary2ServoGate,
    collect_free_motion_sweep,
    train_residual_model,
    decode_sts3215_load,
    FREE_MOTION_DATA,
    RESIDUAL_MODEL_PATH,
)
from reliability_supervisor import DualBoundarySupervisor

BASE_DIR = Path(__file__).resolve().parent
CALIB_PATH = Path.home() / ".cache/huggingface/lerobot/calibration/robots/so_follower/so101_follower.json"
INTR_PATH = BASE_DIR / "camera_intrinsics.npz"
EXTR_PATH = BASE_DIR / "camera_extrinsics.npz"
ROBOT_ID = "so101_follower"
FRAME_W, FRAME_H = 1920, 1080
CONTROL_HZ = 50.0
LOAD_CUTOFF_PCT = 75.0
MARKER_SIZE_M = 0.077

DARK_QSS = """
QMainWindow, QWidget { background-color: #111827; color: #f3f4f6; font-size: 13px; }
QGroupBox { border: 1px solid #374151; border-radius: 8px; margin-top: 10px; padding: 10px; font-weight: bold; color: #93c5fd; }
QGroupBox::title { subcontrol-origin: margin; left: 12px; padding: 0 6px; }
QTabWidget::pane { border: 1px solid #374151; border-radius: 6px; background: #111827; }
QTabBar::tab { background: #1f2937; color: #9ca3af; padding: 8px 16px; border-top-left-radius: 6px; border-top-right-radius: 6px; margin-right: 2px; }
QTabBar::tab:selected { background: #2563eb; color: #ffffff; font-weight: bold; }
QPushButton { background-color: #1f2937; border: 1px solid #4b5563; border-radius: 6px; padding: 6px 12px; color: #f9fafb; }
QPushButton:hover { background-color: #374151; }
QPushButton:disabled { color: #6b7280; border-color: #374151; }
QPushButton#primary { background-color: #2563eb; border-color: #3b82f6; font-weight: bold; }
QPushButton#primary:hover { background-color: #1d4ed8; }
QPushButton#estop { background-color: #dc2626; border: 1px solid #f87171; color: white; font-weight: bold; padding: 8px 16px; }
QPushButton#estop:hover { background-color: #b91c1c; }
QLineEdit, QSpinBox, QDoubleSpinBox, QComboBox, QTextEdit { background-color: #1f2937; border: 1px solid #4b5563; border-radius: 5px; padding: 4px 8px; color: #f9fafb; }
QProgressBar { border: 1px solid #4b5563; border-radius: 5px; text-align: center; background: #1f2937; }
QProgressBar::chunk { background-color: #10b981; border-radius: 4px; }
"""


class SignalBus(QObject):
    log = pyqtSignal(str)
    status = pyqtSignal(str)
    refresh_pills = pyqtSignal()
    fm_progress = pyqtSignal(int)
    fm_done = pyqtSignal()
    b2_trained = pyqtSignal(str)


class SO101Studio(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("SO-101 Unified Robotics Studio (PyQt6)")
        self.resize(1340, 880)

        self.bus = SignalBus()
        self.bus.log.connect(self._append_log)
        self.bus.status.connect(lambda s: self.statusBar().showMessage(s))
        self.bus.refresh_pills.connect(self._refresh_status_pills)
        self.bus.fm_progress.connect(lambda pct: self.pb_fm.setValue(pct))
        self.bus.fm_done.connect(lambda: self.btn_fm_start.setText("1. Run Contact-Free Sweep"))
        self.bus.b2_trained.connect(lambda txt: self.lbl_b2_model.setText(txt))

        # Core robot & kinematics state
        self.kin = SO101Kinematics()
        self.ik = ProIKSolver(self.kin)
        self.robot: SO101Follower | None = None
        self.robot_lock = threading.Lock()
        self.connected = False
        self.torque_on = False
        self.moving = False
        self.estop = False
        self.current_deg = {j: 0.0 for j in JOINT_NAMES}

        # Camera state
        self.cap: cv2.VideoCapture | None = None
        self.cam_running = False
        self.board, self.charuco_detector = create_charuco()
        self.verify_detector = cv2.aruco.ArucoDetector(
            cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50),
            cv2.aruco.DetectorParameters(),
        )
        half = MARKER_SIZE_M / 2.0
        self.aruco_obj_pts = np.array(
            [[-half, half, 0], [half, half, 0], [half, -half, 0], [-half, -half, 0]],
            dtype=np.float64,
        )

        # Calibration state: Arm Hard-Stop & Pitch
        self.sweeping = False
        self.sweep_prev = {}
        self.sweep_unwrapped = {}
        self.sweep_min = {}
        self.sweep_max = {}
        self.pitch_samples = []

        # Calibration state: Intrinsics
        self.intr_active = False
        self.intr_obj_pts = []
        self.intr_img_pts = []
        self.intr_sigs = []
        self.intr_last_sig = None
        self.intr_steady_since = None
        self.intr_last_cap_t = 0.0
        self.intr_flash_until = 0.0

        # Calibration state: Extrinsics
        self.extr_rvecs = []
        self.extr_tvecs = []
        self.extr_locked = False
        self.extr_locked_rvec = None
        self.extr_locked_tvec = None
        self.extr_robot_pts = []
        all_c = self.board.getChessboardCorners()
        t_idx = [0, SQUARES_X - 2, (SQUARES_X - 1) * (SQUARES_Y - 1) - 1, (SQUARES_X - 1) * (SQUARES_Y - 2)]
        self.extr_board_pts = np.array([all_c[i] for i in t_idx], dtype=np.float64)

        # Verification state
        self.latest_aruco_base = None
        self.K = None
        self.dist = None
        self.T_base_cam = None
        self._load_camera_files()

        # Dual-Boundary Reliability Gate (Tier 1 & Tier 2)
        self.b1_gate = Boundary1VisualGate(self.kin, self.K, self.dist, self.T_base_cam)
        self.b2_gate = Boundary2ServoGate(RESIDUAL_MODEL_PATH)
        self.supervisor = DualBoundarySupervisor(self.b1_gate, self.b2_gate, enable_tier2_routing=True)
        self.gate_armed = False
        self.sim_fault_mode = "None"
        self.sim_freeze_frame = None
        self.current_loads = np.zeros(len(JOINT_NAMES), dtype=np.float32)
        self.last_goal_deg = {j: 0.0 for j in JOINT_NAMES}
        self.last_decision = None
        self.fm_stop_event = threading.Event()
        self.fm_running = False
        self.wizard_active = False
        self.wizard_step = 0
        self.wizard_hold = 0
        self.wizard_results = []
        self.wizard_steps = [
            ("clean", ("NOMINAL",), "Step 1/6 [CLEAN]: Keep hands & objects clear of arm and camera for 2 seconds..."),
            ("occlusion_smear", ("BLACKOUT_OR_COVERED", "LENS_SMEAR_BLUR"), "Step 2/6 [B1 OCCLUSION/SMEAR]: Cover the webcam lens with your hand or blur it!"),
            ("camera_freeze", ("CAMERA_FREEZE",), "Step 3/6 [B1 FREEZE]: Uncover lens, then select 'Inject Freeze' in dropdown (switch back to 'No Sim Fault' after)!"),
            ("tripod_bump", ("CAMERA_BUMP_SHIFT",), "Step 4/6 [B1 BUMP]: Lightly twist tripod ~5–10° so cyan skeleton shifts off the red arm!"),
            ("collision", ("COLLISION_OR_SNAG",), "Step 5/6 [B2 COLLISION]: Gently push/resist the red forearm with two fingers (Torque ON)!"),
            ("air_grasp", ("SILENT_AIR_GRASP",), "Step 6/6 [B2 AIR-GRASP]: Close gripper on EMPTY AIR (wizard auto-checks Expect Grasped)!"),
        ]

        self._build_ui()
        self._refresh_status_pills()

        # Global E-Stop shortcut
        QShortcut(QKeySequence("Space"), self).activated.connect(self._on_space_key)

        # Timers
        self.robot_timer = QTimer(self)
        self.robot_timer.timeout.connect(self._poll_robot)
        self.robot_timer.start(100)

        self.cam_timer = QTimer(self)
        self.cam_timer.timeout.connect(self._poll_camera)
        self.cam_timer.start(30)

    def _load_camera_files(self):
        if INTR_PATH.exists():
            d = np.load(INTR_PATH)
            self.K, self.dist = d["K"], d["dist"]
        if EXTR_PATH.exists():
            d = np.load(EXTR_PATH)
            self.T_base_cam = d["T_base_cam"]

    # ---------------- UI Construction ----------------
    def _build_ui(self):
        central = QWidget()
        self.setCentralWidget(central)
        root_lay = QVBoxLayout(central)
        root_lay.setSpacing(8)

        # Top Persistent Bar
        top = QHBoxLayout()
        top.addWidget(QLabel("Port:"))
        self.port_edit = QLineEdit("/dev/ttyACM0")
        self.port_edit.setFixedWidth(120)
        top.addWidget(self.port_edit)

        self.btn_connect = QPushButton("Connect Arm")
        self.btn_connect.setObjectName("primary")
        self.btn_connect.clicked.connect(self.toggle_connect)
        top.addWidget(self.btn_connect)

        self.btn_torque = QPushButton("Torque: OFF")
        self.btn_torque.setEnabled(False)
        self.btn_torque.clicked.connect(self.toggle_torque)
        top.addWidget(self.btn_torque)

        top.addSpacing(12)
        top.addWidget(QLabel("Cam:"))
        self.cam_spin = QSpinBox()
        self.cam_spin.setRange(0, 10)
        self.cam_spin.setValue(2)
        self.cam_spin.setFixedWidth(55)
        top.addWidget(self.cam_spin)

        self.btn_cam = QPushButton("Start Camera")
        self.btn_cam.clicked.connect(self.toggle_camera)
        top.addWidget(self.btn_cam)

        top.addSpacing(12)
        self.pill_arm = QLabel("Arm: --")
        self.pill_intr = QLabel("Intrinsics: --")
        self.pill_extr = QLabel("Extrinsics: --")
        for p in (self.pill_arm, self.pill_intr, self.pill_extr):
            p.setStyleSheet("padding: 4px 8px; border-radius: 5px; background: #1f2937; border: 1px solid #374151;")
            top.addWidget(p)

        top.addStretch()
        self.btn_estop = QPushButton("EMERGENCY STOP [SPACE]")
        self.btn_estop.setObjectName("estop")
        self.btn_estop.clicked.connect(self.emergency_stop)
        top.addWidget(self.btn_estop)
        root_lay.addLayout(top)

        # Main Tabs
        self.tabs = QTabWidget()
        self.tabs.addTab(self._build_tab_control(), "1. Control & 4-DoF IK")
        self.tabs.addTab(self._build_tab_arm_calib(), "2. Arm Calibration")
        self.tabs.addTab(self._build_tab_intrinsics(), "3. Camera Intrinsics")
        self.tabs.addTab(self._build_tab_extrinsics(), "4. Camera Extrinsics")
        self.tabs.addTab(self._build_tab_verify(), "5. ArUco Verify & Hover")
        self.tabs.addTab(self._build_tab_twin(), "6. MuJoCo Digital Twin")
        self.tabs.addTab(self._build_tab_gate(), "7. Dual-Boundary Gate")
        root_lay.addWidget(self.tabs, stretch=4)

        # Shared Event Console
        self.log_box = QTextEdit()
        self.log_box.setReadOnly(True)
        self.log_box.setMaximumHeight(115)
        root_lay.addWidget(self.log_box, stretch=1)

    def _build_tab_control(self) -> QWidget:
        w = QWidget()
        lay = QVBoxLayout(w)

        # Live FK Banner
        fk_grp = QGroupBox("Live Forward Kinematics (Base Frame)")
        fk_lay = QVBoxLayout(fk_grp)
        self.lbl_ee = QLabel("EE Tip (mm): X= ---.-   Y= ---.-   Z= ---.-   | Pitch= ---.-°")
        self.lbl_ee.setStyleSheet("font-family: monospace; font-size: 15px; font-weight: bold; color: #34d399;")
        self.lbl_wrist = QLabel("Wrist  (mm): X= ---.-   Y= ---.-   Z= ---.-")
        self.lbl_wrist.setStyleSheet("font-family: monospace; color: #9ca3af;")
        fk_lay.addWidget(self.lbl_ee)
        fk_lay.addWidget(self.lbl_wrist)
        lay.addWidget(fk_grp)

        # Quick Presets
        pre_grp = QGroupBox("Quick Presets (Minimum-Jerk 50 Hz)")
        pre_lay = QHBoxLayout(pre_grp)
        for text, fn in [
            ("Ready Pose", self.go_ready_pose),
            ("Zero (0°)", lambda: self.move_joints_smooth({j: 0.0 for j in JOINT_NAMES})),
            ("20 cm Hover", lambda: self.quick_xyz(177.6, 0.0, 35.0)),
            ("25 cm Hover", lambda: self.quick_xyz(227.6, 0.0, 35.0)),
            ("30 cm Hover", lambda: self.quick_xyz(277.6, 0.0, 35.0)),
            ("Gripper Close", lambda: self.set_gripper(0.0)),
            ("Gripper Half", lambda: self.set_gripper(50.0)),
            ("Gripper Open", lambda: self.set_gripper(95.0)),
        ]:
            b = QPushButton(text)
            b.clicked.connect(fn)
            pre_lay.addWidget(b)
        lay.addWidget(pre_grp)

        # 4-DoF Cartesian IK
        ik_grp = QGroupBox("4-DoF Cartesian IK (Base Frame, mm)")
        ik_lay = QHBoxLayout(ik_grp)
        self.spin_x = QDoubleSpinBox(); self.spin_x.setRange(-400, 450); self.spin_x.setValue(227.6); self.spin_x.setPrefix("X: ")
        self.spin_y = QDoubleSpinBox(); self.spin_y.setRange(-400, 400); self.spin_y.setValue(0.0); self.spin_y.setPrefix("Y: ")
        self.spin_z = QDoubleSpinBox(); self.spin_z.setRange(25, 350); self.spin_z.setValue(35.0); self.spin_z.setPrefix("Z: ")
        self.combo_pitch = QComboBox()
        self.combo_pitch.addItems(["Top-Down (90°)", "Angled (60°)", "Forward (0°)", "Free (3-DoF)"])
        self.chk_arc = QCheckBox("Safe Arc Lift"); self.chk_arc.setChecked(True)
        self.spin_dur = QDoubleSpinBox(); self.spin_dur.setRange(0.5, 5.0); self.spin_dur.setValue(1.5); self.spin_dur.setSuffix(" s")

        btn_prev = QPushButton("Preview IK")
        btn_prev.clicked.connect(lambda: self.run_ik(execute=False))
        btn_go = QPushButton("Solve & Move")
        btn_go.setObjectName("primary")
        btn_go.clicked.connect(lambda: self.run_ik(execute=True))

        for widget in (self.spin_x, self.spin_y, self.spin_z, self.combo_pitch, self.chk_arc, self.spin_dur, btn_prev, btn_go):
            ik_lay.addWidget(widget)
        lay.addWidget(ik_grp)

        # Direct Joint Sliders
        j_grp = QGroupBox("Direct Joint Control")
        grid = QGridLayout(j_grp)
        self.j_sliders = {}
        self.j_readouts = {}
        for row, name in enumerate(JOINT_NAMES):
            grid.addWidget(QLabel(name), row, 0)
            sl = QSlider(Qt.Orientation.Horizontal)
            if name == "gripper":
                sl.setRange(0, 100)
            elif name == "wrist_roll":
                sl.setRange(-int(WRIST_ROLL_LIMIT_DEG), int(WRIST_ROLL_LIMIT_DEG))
            else:
                sl.setRange(-115, 115)
            self.j_sliders[name] = sl
            grid.addWidget(sl, row, 1)
            lbl = QLabel("  0.0° | L: -- | --°C")
            lbl.setStyleSheet("font-family: monospace;")
            lbl.setFixedWidth(210)
            self.j_readouts[name] = lbl
            grid.addWidget(lbl, row, 2)

        btn_row = QHBoxLayout()
        b_sync = QPushButton("Sync Sliders to Arm")
        b_sync.clicked.connect(self.sync_sliders)
        b_send = QPushButton("Move to Sliders")
        b_send.setObjectName("primary")
        b_send.clicked.connect(self.send_sliders)
        btn_row.addWidget(b_sync)
        btn_row.addWidget(b_send)
        btn_row.addStretch()
        grid.addLayout(btn_row, len(JOINT_NAMES), 0, 1, 3)
        lay.addWidget(j_grp)
        return w

    def _build_tab_arm_calib(self) -> QWidget:
        w = QWidget()
        lay = QHBoxLayout(w)

        # Left: Hard-Stop Sweep
        hs_grp = QGroupBox("Step A: Exact Hard-Stop Sweep (All 6 Joints)")
        hs_lay = QVBoxLayout(hs_grp)
        hs_lay.addWidget(QLabel("Disables torque and tracks unwrapped mechanical stops (including wrist_roll ±165° & gripper closed/open)."))
        self.sweep_bars = {}
        for j in JOINT_NAMES:
            row = QHBoxLayout()
            row.addWidget(QLabel(f"{j:14s}"))
            pb = QProgressBar()
            pb.setRange(0, 360 if j == "wrist_roll" else 240)
            pb.setFormat("%v°")
            self.sweep_bars[j] = pb
            row.addWidget(pb)
            hs_lay.addLayout(row)

        hs_btns = QHBoxLayout()
        self.btn_sweep_start = QPushButton("Start Hard-Stop Sweep")
        self.btn_sweep_start.setObjectName("primary")
        self.btn_sweep_start.clicked.connect(self.start_sweep)
        self.btn_sweep_save = QPushButton("Finish & Write EEPROM")
        self.btn_sweep_save.setEnabled(False)
        self.btn_sweep_save.clicked.connect(self.finish_sweep)
        hs_btns.addWidget(self.btn_sweep_start)
        hs_btns.addWidget(self.btn_sweep_save)
        hs_lay.addLayout(hs_btns)
        hs_lay.addStretch()
        lay.addWidget(hs_grp)

        # Right: Ruler Pitch Offset Fine-Tuning
        pt_grp = QGroupBox("Step B: Ruler Pitch Zero-Offset Solver (< 2 mm RMSE)")
        pt_lay = QVBoxLayout(pt_grp)
        pt_lay.addWidget(QLabel("With Torque OFF, touch gripper tip to 2–3 ruler marks measured from the BACK edge of the baseplate (e.g. 20 cm, 30 cm)."))
        form = QFormLayout()
        self.spin_ruler_cm = QDoubleSpinBox(); self.spin_ruler_cm.setRange(10, 40); self.spin_ruler_cm.setValue(20.0); self.spin_ruler_cm.setSuffix(" cm")
        self.spin_ruler_y = QDoubleSpinBox(); self.spin_ruler_y.setRange(-30, 30); self.spin_ruler_y.setValue(0.0); self.spin_ruler_y.setSuffix(" cm")
        form.addRow("Distance from Back Edge:", self.spin_ruler_cm)
        form.addRow("Lateral Y (+Left / -Right):", self.spin_ruler_y)
        pt_lay.addLayout(form)

        pt_btns = QHBoxLayout()
        b_rec = QPushButton("Record Ruler Touch")
        b_rec.clicked.connect(self.record_pitch_touch)
        b_clr = QPushButton("Clear")
        b_clr.clicked.connect(self.clear_pitch_touches)
        b_apply = QPushButton("Solve & Apply Offsets")
        b_apply.setObjectName("primary")
        b_apply.clicked.connect(self.apply_pitch_offsets)
        pt_btns.addWidget(b_rec); pt_btns.addWidget(b_clr); pt_btns.addWidget(b_apply)
        pt_lay.addLayout(pt_btns)

        self.lbl_pitch_list = QLabel("Recorded touches: 0 (recommend 2–3)")
        self.lbl_pitch_list.setStyleSheet("font-family: monospace; color: #fcd34d;")
        pt_lay.addWidget(self.lbl_pitch_list)
        pt_lay.addStretch()
        lay.addWidget(pt_grp)
        return w

    def _build_tab_intrinsics(self) -> QWidget:
        w = QWidget()
        lay = QVBoxLayout(w)
        bar = QHBoxLayout()
        self.btn_intr_toggle = QPushButton("Start Hands-Free Auto-Capture (20 views)")
        self.btn_intr_toggle.setObjectName("primary")
        self.btn_intr_toggle.clicked.connect(self.toggle_intrinsics_capture)
        btn_solve = QPushButton("Solve & Save Now")
        btn_solve.clicked.connect(self.solve_intrinsics_now)
        btn_reset = QPushButton("Reset")
        btn_reset.clicked.connect(self.reset_intrinsics)
        self.intr_progress = QProgressBar()
        self.intr_progress.setRange(0, 20)
        self.intr_progress.setFormat("%v / 20 views")
        bar.addWidget(self.btn_intr_toggle)
        bar.addWidget(btn_solve)
        bar.addWidget(btn_reset)
        bar.addWidget(self.intr_progress)
        lay.addLayout(bar)

        self.lbl_intr_video = QLabel("Start Camera to begin hands-free 7×5 ChArUco intrinsics calibration.")
        self.lbl_intr_video.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.lbl_intr_video.setMinimumHeight(460)
        self.lbl_intr_video.setStyleSheet("background: #000; border-radius: 6px;")
        lay.addWidget(self.lbl_intr_video, stretch=1)
        return w

    def _build_tab_extrinsics(self) -> QWidget:
        w = QWidget()
        lay = QVBoxLayout(w)
        bar = QHBoxLayout()
        self.btn_extr_lock = QPushButton("1. Lock ChArUco Board Pose (20-frame avg)")
        self.btn_extr_lock.setObjectName("primary")
        self.btn_extr_lock.clicked.connect(self.lock_extrinsics_board)
        self.btn_extr_touch = QPushButton("2. Record Corner Touch (0/4)")
        self.btn_extr_touch.setEnabled(False)
        self.btn_extr_touch.clicked.connect(self.record_extrinsics_touch)
        btn_reset = QPushButton("Reset")
        btn_reset.clicked.connect(self.reset_extrinsics)
        bar.addWidget(self.btn_extr_lock)
        bar.addWidget(self.btn_extr_touch)
        bar.addWidget(btn_reset)
        bar.addStretch()
        lay.addLayout(bar)

        self.lbl_extr_video = QLabel("Start Camera + Connect Arm (Torque OFF), lay ChArUco flat on table.")
        self.lbl_extr_video.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.lbl_extr_video.setMinimumHeight(460)
        self.lbl_extr_video.setStyleSheet("background: #000; border-radius: 6px;")
        lay.addWidget(self.lbl_extr_video, stretch=1)
        return w

    def _build_tab_verify(self) -> QWidget:
        w = QWidget()
        lay = QVBoxLayout(w)
        bar = QHBoxLayout()
        self.spin_hover = QDoubleSpinBox()
        self.spin_hover.setRange(20.0, 120.0)
        self.spin_hover.setValue(45.0)
        self.spin_hover.setPrefix("Hover: ")
        self.spin_hover.setSuffix(" mm")
        btn_hover = QPushButton("Hover Above 80mm ArUco ID 0")
        btn_hover.setObjectName("primary")
        btn_hover.clicked.connect(self.hover_aruco)
        self.lbl_aruco_xyz = QLabel("ArUco ID 0: Not detected")
        self.lbl_aruco_xyz.setStyleSheet("font-family: monospace; font-weight: bold; color: #34d399;")
        bar.addWidget(self.spin_hover)
        bar.addWidget(btn_hover)
        bar.addSpacing(12)
        bar.addWidget(self.lbl_aruco_xyz)
        bar.addStretch()
        lay.addLayout(bar)

        self.lbl_verify_video = QLabel("Start Camera + Connect Arm (Torque ON), place 80 mm ArUco ID 0 on table.")
        self.lbl_verify_video.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.lbl_verify_video.setMinimumHeight(460)
        self.lbl_verify_video.setStyleSheet("background: #000; border-radius: 6px;")
        lay.addWidget(self.lbl_verify_video, stretch=1)
        return w

    def _build_tab_twin(self) -> QWidget:
        w = QWidget()
        lay = QVBoxLayout(w)
        grp = QGroupBox("3D MuJoCo Digital Twin & Visualizers")
        gl = QVBoxLayout(grp)
        gl.addWidget(QLabel(
            "Launching an external MuJoCo viewer automatically releases the studio's serial/camera handles so there are zero device-busy errors.\n"
            "Close the MuJoCo window and click 'Connect Arm' / 'Start Camera' in the top bar when you return."
        ))
        row = QHBoxLayout()
        b_twin = QPushButton("Launch Live MuJoCo Digital Twin (Arm + Table + Camera + ArUco)")
        b_twin.setObjectName("primary")
        b_twin.clicked.connect(lambda: self._launch_external("digital_twin_mujoco.py"))
        b_mj = QPushButton("Launch Live MuJoCo Arm Mirror")
        b_mj.clicked.connect(lambda: self._launch_external("visualize_so101_mujoco.py"))
        b_off = QPushButton("Launch MuJoCo Offline Zero-Pose Reference")
        b_off.clicked.connect(lambda: self._launch_external("visualize_so101_mujoco.py", ["--offline"], release=False))
        row.addWidget(b_twin)
        row.addWidget(b_mj)
        row.addWidget(b_off)
        gl.addLayout(row)
        lay.addWidget(grp)
        lay.addStretch()
        return w

    def _build_tab_gate(self) -> QWidget:
        w = QWidget()
        lay = QHBoxLayout(w)

        # Left: Live Boundary 1 Camera + FK Arm-Anchor Overlay
        left = QVBoxLayout()
        top_row = QHBoxLayout()
        self.btn_arm_gate = QPushButton("Gate: MONITOR ONLY (Click to ARM Safe-Stop)")
        self.btn_arm_gate.setObjectName("primary")
        self.btn_arm_gate.clicked.connect(self.toggle_arm_gate)
        btn_cal_b1 = QPushButton("Calibrate B1 Sharpness")
        btn_cal_b1.clicked.connect(self.calibrate_b1_sharpness)
        self.combo_sim_fault = QComboBox()
        self.combo_sim_fault.addItems(["No Sim Fault", "Inject Blur/Smear", "Inject Freeze", "Inject Blackout"])
        self.combo_sim_fault.currentTextChanged.connect(self._set_sim_fault)
        top_row.addWidget(self.btn_arm_gate)
        top_row.addWidget(btn_cal_b1)
        top_row.addWidget(self.combo_sim_fault)
        left.addLayout(top_row)

        self.lbl_gate_video = QLabel("Start Camera + Connect Arm to view live Boundary 1 FK Arm-Anchor overlay.")
        self.lbl_gate_video.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.lbl_gate_video.setMinimumHeight(440)
        self.lbl_gate_video.setStyleSheet("background: #000; border-radius: 6px;")
        left.addWidget(self.lbl_gate_video, stretch=1)
        lay.addLayout(left, stretch=3)

        # Right: Boundary 2 Free-Motion Calibration, Live Gauges & CSV Logger
        right = QVBoxLayout()

        status_grp = QGroupBox("Dual-Boundary Supervisor Status")
        sl = QVBoxLayout(status_grp)
        self.lbl_sup_mode = QLabel("MODE: NOMINAL")
        self.lbl_sup_mode.setStyleSheet("font-size: 14px; font-weight: bold; color: #34d399;")
        self.lbl_b1_info = QLabel("B1 Visual: --")
        self.lbl_b2_info = QLabel("B2 Servo Residual: --")
        self.pb_arm_res = QProgressBar(); self.pb_arm_res.setRange(0, 100); self.pb_arm_res.setFormat("Arm Residual Score: %v%")
        self.chk_expect_grasp = QCheckBox("Expect Object Grasped (Air-Grasp Check)")
        sl.addWidget(self.lbl_sup_mode)
        sl.addWidget(self.lbl_b1_info)
        sl.addWidget(self.lbl_b2_info)
        sl.addWidget(self.pb_arm_res)
        sl.addWidget(self.chk_expect_grasp)
        right.addWidget(status_grp)

        b2_grp = QGroupBox("Boundary 2: Sensorless STS3215 Model")
        b2l = QVBoxLayout(b2_grp)
        self.lbl_b2_model = QLabel("Model: Loaded ✓" if self.b2_gate.loaded else "Model: Not trained yet (using raw load fallback)")
        b2l.addWidget(self.lbl_b2_model)
        dur_row = QHBoxLayout()
        dur_row.addWidget(QLabel("Sweep Duration:"))
        self.spin_fm_sec = QSpinBox(); self.spin_fm_sec.setRange(30, 600); self.spin_fm_sec.setValue(120); self.spin_fm_sec.setSuffix(" s")
        dur_row.addWidget(self.spin_fm_sec)
        b2l.addLayout(dur_row)
        self.pb_fm = QProgressBar(); self.pb_fm.setRange(0, 100); self.pb_fm.setFormat("Free-Motion Sweep: %v%")
        b2l.addWidget(self.pb_fm)
        self.btn_fm_start = QPushButton("1. Run Contact-Free Sweep")
        self.btn_fm_start.clicked.connect(self.start_free_motion_sweep)
        self.btn_fm_train = QPushButton("2. Train Servo-Residual GRU (~15s)")
        self.btn_fm_train.setObjectName("primary")
        self.btn_fm_train.clicked.connect(self.train_b2_model)
        b2l.addWidget(self.btn_fm_start)
        b2l.addWidget(self.btn_fm_train)
        right.addWidget(b2_grp)

        eval_grp = QGroupBox("Guided Interactive Sabotage Wizard (Auto-Verify & CSV Log)")
        el = QVBoxLayout(eval_grp)
        self.lbl_wiz_prompt = QLabel("Click 'Start 6-Test Wizard' for step-by-step physical instructions & auto-logging.")
        self.lbl_wiz_prompt.setWordWrap(True)
        self.lbl_wiz_prompt.setStyleSheet("color: #fde047; font-weight: bold;")
        self.pb_wiz = QProgressBar(); self.pb_wiz.setRange(0, 6); self.pb_wiz.setFormat("Wizard: %v / 6 verified")
        wiz_row = QHBoxLayout()
        self.btn_wiz_start = QPushButton("Start 6-Test Wizard")
        self.btn_wiz_start.setObjectName("primary")
        self.btn_wiz_start.clicked.connect(self.toggle_wizard)
        self.btn_wiz_skip = QPushButton("Skip Step")
        self.btn_wiz_skip.setEnabled(False)
        self.btn_wiz_skip.clicked.connect(self.skip_wizard_step)
        wiz_row.addWidget(self.btn_wiz_start)
        wiz_row.addWidget(self.btn_wiz_skip)
        el.addWidget(self.lbl_wiz_prompt)
        el.addWidget(self.pb_wiz)
        el.addLayout(wiz_row)
        right.addWidget(eval_grp)

        right.addStretch()
        lay.addLayout(right, stretch=1)
        return w

    # ---------------- Shared Helpers ----------------
    def _append_log(self, msg: str):
        ts = time.strftime("%H:%M:%S")
        self.log_box.append(f"[{ts}] {msg}")

    def _refresh_status_pills(self):
        if CALIB_PATH.exists():
            self.pill_arm.setText("Arm Calib: OK ✓")
            self.pill_arm.setStyleSheet("padding: 4px 8px; border-radius: 5px; background: #064e3b; color: #a7f3d0;")
        else:
            self.pill_arm.setText("Arm Calib: Missing")

        if INTR_PATH.exists():
            d = np.load(INTR_PATH)
            self.K, self.dist = d["K"], d["dist"]
            self.pill_intr.setText(f"Intrinsics: {float(d['rms']):.2f}px ✓")
            self.pill_intr.setStyleSheet("padding: 4px 8px; border-radius: 5px; background: #064e3b; color: #a7f3d0;")
        else:
            self.pill_intr.setText("Intrinsics: Missing")

        if EXTR_PATH.exists():
            d = np.load(EXTR_PATH)
            self.T_base_cam = d["T_base_cam"]
            self.pill_extr.setText(f"Extrinsics: {float(d['fit_rmse_m'])*1000:.1f}mm ✓")
            self.pill_extr.setStyleSheet("padding: 4px 8px; border-radius: 5px; background: #064e3b; color: #a7f3d0;")
        else:
            self.pill_extr.setText("Extrinsics: Missing")

    def _on_space_key(self):
        # On Extrinsics tab while board is locked & Torque is OFF, SPACE records touch; otherwise E-STOP!
        if self.tabs.currentIndex() == 3 and self.extr_locked and not self.torque_on:
            self.record_extrinsics_touch()
        else:
            self.emergency_stop()

    def _launch_external(self, script_name: str, extra_args=None, release: bool = True):
        if release:
            if self.connected:
                self.toggle_connect()
            if self.cam_running:
                self.toggle_camera()
        cmd = [sys.executable, str(BASE_DIR / script_name)] + (extra_args or [])
        self.bus.log.emit(f"Launching {' '.join(cmd)}")
        subprocess.Popen(cmd, cwd=str(BASE_DIR))

    # ---------------- Arm Connection & Polling ----------------
    def toggle_connect(self):
        if not self.connected:
            try:
                cfg = SO101FollowerConfig(
                    port=self.port_edit.text().strip(),
                    id=ROBOT_ID,
                    use_degrees=True,
                    disable_torque_on_disconnect=False,
                )
                self.robot = SO101Follower(cfg)
                self.robot.connect(calibrate=False)
                self.robot.bus.disable_torque()
                self.connected = True
                self.torque_on = False
                self.estop = False
                self.btn_connect.setText("Disconnect Arm")
                self.btn_torque.setText("Torque: OFF")
                self.btn_torque.setEnabled(True)
                self._poll_robot()
                self.sync_sliders()
                self.bus.log.emit(f"Connected to {ROBOT_ID} on {cfg.port} (Torque OFF).")
            except Exception as e:
                QMessageBox.critical(self, "Connection Error", str(e))
        else:
            self.sweeping = False
            self.connected = False
            if self.robot is not None:
                try:
                    self.robot.disconnect()
                except Exception:
                    pass
                self.robot = None
            self.torque_on = False
            self.btn_connect.setText("Connect Arm")
            self.btn_torque.setText("Torque: OFF")
            self.btn_torque.setEnabled(False)
            self.bus.log.emit("Disconnected arm.")

    def toggle_torque(self):
        if not self.connected or self.robot is None:
            return
        with self.robot_lock:
            if self.torque_on:
                self.robot.bus.disable_torque()
                self.torque_on = False
                self.btn_torque.setText("Torque: OFF")
                self.bus.log.emit("Torque disabled.")
            else:
                self.estop = False
                self.sync_sliders()
                self.last_goal_deg = dict(self.current_deg)
                self.b2_gate.reset()
                self.robot.bus.enable_torque()
                self.torque_on = True
                self.btn_torque.setText("Torque: ON")
                self.bus.log.emit("Torque enabled.")

    def emergency_stop(self):
        self.estop = True
        if self.connected and self.robot is not None:
            try:
                self.robot.bus.disable_torque()
            except Exception:
                pass
        self.torque_on = False
        self.btn_torque.setText("Torque: OFF")
        self.bus.log.emit("EMERGENCY STOP TRIGGERED — Torque disabled!")

    def _poll_robot(self):
        if not self.connected or self.robot is None or self.moving:
            return
        with self.robot_lock:
            try:
                if self.sweeping:
                    for j in JOINT_NAMES:
                        raw = int(self.robot.bus.read("Present_Position", j, normalize=False))
                        delta = ((raw - self.sweep_prev[j] + 2048) % 4096) - 2048
                        self.sweep_unwrapped[j] += delta
                        self.sweep_prev[j] = raw
                        self.sweep_min[j] = min(self.sweep_min[j], self.sweep_unwrapped[j])
                        self.sweep_max[j] = max(self.sweep_max[j], self.sweep_unwrapped[j])
                        span_deg = int(round((self.sweep_max[j] - self.sweep_min[j]) * 360.0 / 4096.0))
                        self.sweep_bars[j].setValue(min(span_deg, self.sweep_bars[j].maximum()))
                    return

                obs = self.robot.get_observation()
                for idx, j in enumerate(JOINT_NAMES):
                    self.current_deg[j] = float(obs[f"{j}.pos"])
                    unit = "%" if j == "gripper" else "°"
                    try:
                        raw_l = self.robot.bus.read("Present_Load", j, normalize=False)
                        self.current_loads[idx] = decode_sts3215_load(raw_l)
                        self.j_readouts[j].setText(f"{self.current_deg[j]:6.1f}{unit} | L:{self.current_loads[idx]:+5.1f}%")
                    except Exception:
                        self.j_readouts[j].setText(f"{self.current_deg[j]:6.1f}{unit}")
                if not self.torque_on:
                    self.last_goal_deg = dict(self.current_deg)
                ee, wr = self.kin.fk(self.current_deg)
                pitch = self.current_deg["shoulder_lift"] + self.current_deg["elbow_flex"] + self.current_deg["wrist_flex"]
                self.lbl_ee.setText(
                    f"EE Tip (mm): X={ee[0]*1000:6.1f}   Y={ee[1]*1000:6.1f}   Z={ee[2]*1000:6.1f}   | Pitch={pitch:5.1f}°"
                )
                self.lbl_wrist.setText(f"Wrist  (mm): X={wr[0]*1000:6.1f}   Y={wr[1]*1000:6.1f}   Z={wr[2]*1000:6.1f}")
            except Exception:
                pass

    # ---------------- Tab 1: Control & 4-DoF IK ----------------
    def sync_sliders(self):
        for j in JOINT_NAMES:
            self.j_sliders[j].setValue(int(round(self.current_deg[j])))

    def send_sliders(self):
        tgt = {j: float(self.j_sliders[j].value()) for j in JOINT_NAMES}
        self.move_joints_smooth(tgt)

    def go_ready_pose(self):
        self.move_joints_smooth({
            "shoulder_pan": 0.0, "shoulder_lift": -20.0, "elbow_flex": 45.0,
            "wrist_flex": 65.0, "wrist_roll": 0.0, "gripper": self.current_deg.get("gripper", 0.0),
        })

    def set_gripper(self, pct: float):
        tgt = dict(self.current_deg)
        tgt["gripper"] = pct
        self.j_sliders["gripper"].setValue(int(pct))
        self.move_joints_smooth(tgt, dur=0.6)

    def quick_xyz(self, x: float, y: float, z: float):
        self.spin_x.setValue(x); self.spin_y.setValue(y); self.spin_z.setValue(z)
        self.run_ik(execute=True)

    def _selected_pitch(self):
        m = self.combo_pitch.currentText()
        if "90" in m: return 90.0
        if "60" in m: return 60.0
        if "0" in m and "3-DoF" not in m: return 0.0
        return None

    def run_ik(self, execute: bool):
        tgt = np.array([self.spin_x.value(), self.spin_y.value(), self.spin_z.value()]) / 1000.0
        pitch = self._selected_pitch()
        ok, q_sol, msg = self.ik.solve(tgt, self.current_deg, pitch_deg=pitch)
        if not ok:
            self.bus.log.emit(f"IK Blocked: {msg}")
            QMessageBox.warning(self, "IK Blocked", msg)
            return
        ee, _ = self.kin.fk(q_sol)
        self.bus.log.emit(f"IK {msg} -> FK ({ee[0]*1000:.1f}, {ee[1]*1000:.1f}, {ee[2]*1000:.1f}) mm")
        for j in JOINT_NAMES:
            self.j_sliders[j].setValue(int(round(q_sol[j])))
        if not execute:
            return
        wps = []
        curr_ee, _ = self.kin.fk(self.current_deg)
        if self.chk_arc.isChecked() and (curr_ee[2] < 0.06 or tgt[2] < 0.06):
            mid = 0.5 * (curr_ee + tgt); mid[2] = max(curr_ee[2], tgt[2], 0.09)
            ok_m, q_m, _ = self.ik.solve(mid, self.current_deg, pitch_deg=pitch)
            if ok_m:
                wps.append(q_m)
        wps.append(q_sol)
        self.move_waypoints_smooth(wps)

    def move_joints_smooth(self, goal: dict[str, float], dur: float | None = None):
        self.move_waypoints_smooth([goal], dur=dur)

    def move_waypoints_smooth(self, waypoints: list[dict[str, float]], dur: float | None = None):
        if not self.connected or not self.torque_on:
            QMessageBox.warning(self, "Arm Not Ready", "Connect Arm and enable Torque first.")
            return
        if self.moving:
            return
        total_dur = dur if dur is not None else self.spin_dur.value()

        def worker():
            self.moving = True
            try:
                seg_dur = max(0.4, total_dur / len(waypoints))
                steps = max(12, int(seg_dur * CONTROL_HZ))
                start = dict(self.current_deg)
                for goal in waypoints:
                    prev = dict(start)
                    for i in range(1, steps + 1):
                        if self.estop or not self.connected:
                            return
                        t = i / steps
                        s = 10 * t**3 - 15 * t**4 + 6 * t**5
                        cmd = {j: start[j] + s * (goal[j] - start[j]) for j in JOINT_NAMES}
                        ok, msg = self.kin.check_safety(cmd, prev)
                        if not ok:
                            self.bus.log.emit(f"Safety block: {msg}")
                            return
                        with self.robot_lock:
                            self.robot.send_action({f"{j}.pos": cmd[j] for j in JOINT_NAMES})
                        prev = cmd
                        self.current_deg = cmd
                        self.last_goal_deg = dict(cmd)
                        time.sleep(1.0 / CONTROL_HZ)
                    start = dict(goal)
                self.bus.log.emit("Move complete.")
            finally:
                self.moving = False

        threading.Thread(target=worker, daemon=True).start()

    # ---------------- Tab 2: Arm Calibration ----------------
    def start_sweep(self):
        if not self.connected or self.robot is None:
            QMessageBox.warning(self, "Not Connected", "Connect Arm first.")
            return
        with self.robot_lock:
            self.robot.bus.disable_torque()
            self.torque_on = False
            self.btn_torque.setText("Torque: OFF")
            self.sweep_prev = {j: int(self.robot.bus.read("Present_Position", j, normalize=False)) for j in JOINT_NAMES}
            self.sweep_unwrapped = dict(self.sweep_prev)
            self.sweep_min = dict(self.sweep_prev)
            self.sweep_max = dict(self.sweep_prev)
        self.sweeping = True
        self.btn_sweep_start.setEnabled(False)
        self.btn_sweep_save.setEnabled(True)
        self.bus.log.emit("Hard-stop sweep started — gently sweep all 6 joints from stop to stop, then click Finish.")

    def finish_sweep(self):
        self.sweeping = False
        calib = json.loads(CALIB_PATH.read_text())
        CALIB_PATH.with_suffix(".json.bak_studio").write_text(CALIB_PATH.read_text())
        for j in JOINT_NAMES[:5]:
            mid = (self.sweep_min[j] + self.sweep_max[j]) / 2.0
            shift = int(round(mid - 2048.0))
            old_off = int(calib[j]["homing_offset"])
            new_off = ((old_off + shift + 2048) % 4096) - 2048
            half = int(round((self.sweep_max[j] - self.sweep_min[j]) / 2.0))
            calib[j]["homing_offset"] = new_off
            if j == "wrist_roll":
                calib[j]["range_min"], calib[j]["range_max"] = 0, 4095
            else:
                calib[j]["range_min"] = max(0, 2048 - half)
                calib[j]["range_max"] = min(4095, 2048 + half)
        g_min, g_max = sorted([int(self.sweep_min["gripper"]) % 4096, int(self.sweep_max["gripper"]) % 4096])
        calib["gripper"]["range_min"], calib["gripper"]["range_max"] = g_min, g_max
        CALIB_PATH.write_text(json.dumps(calib, indent=4) + "\n")
        with self.robot_lock:
            for j in JOINT_NAMES:
                self.robot.calibration[j].homing_offset = calib[j]["homing_offset"]
                self.robot.calibration[j].range_min = calib[j]["range_min"]
                self.robot.calibration[j].range_max = calib[j]["range_max"]
            self.robot.bus.write_calibration(self.robot.calibration)
        self.kin = SO101Kinematics()
        self.ik = ProIKSolver(self.kin)
        self.btn_sweep_start.setEnabled(True)
        self.btn_sweep_save.setEnabled(False)
        self.bus.refresh_pills.emit()
        self.bus.log.emit("Saved hard-stop calibration & wrote to all 6 motors!")

    def record_pitch_touch(self):
        if not self.connected:
            QMessageBox.warning(self, "Not Connected", "Connect Arm first.")
            return
        d_cm = self.spin_ruler_cm.value()
        y_cm = self.spin_ruler_y.value()
        tgt = np.array([(BACK_EDGE_X_MM + d_cm * 10.0) / 1000.0, (y_cm * 10.0) / 1000.0, TABLE_Z_MM / 1000.0])
        self.pitch_samples.append((dict(self.current_deg), tgt))
        self.lbl_pitch_list.setText(f"Recorded touches: {len(self.pitch_samples)} (last: {d_cm:.1f} cm, Y={y_cm:.1f} cm)")
        self.bus.log.emit(f"Recorded ruler touch #{len(self.pitch_samples)} at {d_cm:.1f} cm.")

    def clear_pitch_touches(self):
        self.pitch_samples.clear()
        self.lbl_pitch_list.setText("Recorded touches: 0 (recommend 2–3)")

    def apply_pitch_offsets(self):
        if len(self.pitch_samples) < 2:
            QMessageBox.warning(self, "Need More Touches", "Record at least 2 distinct ruler touches first.")
            return
        delta, rmse_mm = solve_offsets(self.kin, self.pitch_samples)
        calib = json.loads(CALIB_PATH.read_text())
        CALIB_PATH.with_suffix(".json.bak_pitch_studio").write_text(CALIB_PATH.read_text())
        for j, d in zip(PITCH_JOINTS, delta):
            d_ticks = int(round(d * 4095.0 / 360.0))
            old_off = int(calib[j]["homing_offset"])
            new_off = ((old_off - d_ticks + 2048) % 4096) - 2048
            calib[j]["homing_offset"] = new_off
            self.robot.calibration[j].homing_offset = new_off
        CALIB_PATH.write_text(json.dumps(calib, indent=4) + "\n")
        with self.robot_lock:
            self.robot.bus.write_calibration(self.robot.calibration)
        self.bus.log.emit(f"Applied pitch offsets {np.round(delta, 2)}° (RMSE = {rmse_mm:.2f} mm)!")

    # ---------------- Camera & Tabs 3/4/5 ----------------
    def toggle_camera(self):
        if not self.cam_running:
            idx = self.cam_spin.value()
            self.cap = cv2.VideoCapture(idx, cv2.CAP_V4L2)
            self.cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
            self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, FRAME_W)
            self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_H)
            self.cap.set(cv2.CAP_PROP_FPS, 30)
            if not self.cap.isOpened():
                QMessageBox.critical(self, "Camera Error", f"Could not open /dev/video{idx}")
                return
            self.cam_running = True
            self.btn_cam.setText("Stop Camera")
            self.bus.log.emit(f"Camera /dev/video{idx} started at 1920×1080.")
        else:
            self.cam_running = False
            self.intr_active = False
            if self.cap is not None:
                self.cap.release()
                self.cap = None
            self.btn_cam.setText("Start Camera")
            self.bus.log.emit("Camera stopped.")

    def _show_frame_on(self, label: QLabel, bgr: np.ndarray):
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        h, w, ch = rgb.shape
        qimg = QImage(rgb.data, w, h, ch * w, QImage.Format.Format_RGB888)
        pix = QPixmap.fromImage(qimg).scaled(
            label.size(), Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.FastTransformation
        )
        label.setPixmap(pix)

    def _poll_camera(self):
        if not self.cam_running or self.cap is None:
            return
        ret, frame = self.cap.read()
        if not ret:
            return

        tab = self.tabs.currentIndex()
        now = time.time()

        # Tab 3: Intrinsics
        if tab == 2:
            vis = frame.copy()
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            c_corners, c_ids, m_corners, m_ids = self.charuco_detector.detectBoard(gray)
            n_c = 0 if c_ids is None else len(c_ids)
            if m_ids is not None and len(m_ids) > 0:
                cv2.aruco.drawDetectedMarkers(vis, m_corners, m_ids)
            if c_ids is not None and n_c > 0:
                cv2.aruco.drawDetectedCornersCharuco(vis, c_corners, c_ids, (0, 255, 0))

            if self.intr_active and c_ids is not None and n_c >= 10:
                sig = board_signature(c_corners)
                if is_novel_pose(sig, self.intr_sigs):
                    if self.intr_last_sig is not None and np.linalg.norm(sig - self.intr_last_sig) < 14.0:
                        if self.intr_steady_since is None:
                            self.intr_steady_since = now
                        if (now - self.intr_steady_since) >= 0.55 and (now - self.intr_last_cap_t) >= 1.2:
                            obj_p, img_p = self.board.matchImagePoints(c_corners, c_ids)
                            if len(obj_p) >= 10:
                                self.intr_obj_pts.append(obj_p)
                                self.intr_img_pts.append(img_p)
                                self.intr_sigs.append(sig)
                                self.intr_last_cap_t = now
                                self.intr_flash_until = now + 0.25
                                self.intr_steady_since = None
                                self.intr_progress.setValue(len(self.intr_obj_pts))
                                self.bus.log.emit(f"Auto-captured ChArUco view {len(self.intr_obj_pts)}/20 ({len(obj_p)} corners)")
                                if len(self.intr_obj_pts) >= 20:
                                    self.solve_intrinsics_now()
                    else:
                        self.intr_steady_since = None
                else:
                    self.intr_steady_since = None
                self.intr_last_sig = sig

            if now < self.intr_flash_until:
                cv2.rectangle(vis, (8, 8), (FRAME_W - 8, FRAME_H - 8), (0, 255, 0), 18)
            self._show_frame_on(self.lbl_intr_video, vis)

        # Tab 4: Extrinsics
        elif tab == 3:
            vis = frame.copy()
            if self.K is not None:
                if not self.extr_locked:
                    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                    c_corners, c_ids, _, _ = self.charuco_detector.detectBoard(gray)
                    if c_ids is not None and len(c_ids) >= 8:
                        obj_p, img_p = self.board.matchImagePoints(c_corners, c_ids)
                        if len(obj_p) >= 8:
                            ok, rvec, tvec = cv2.solvePnP(obj_p, img_p, self.K, self.dist)
                            if ok:
                                cv2.drawFrameAxes(vis, self.K, self.dist, rvec, tvec, 0.05)
                                self.extr_rvecs.append(rvec); self.extr_tvecs.append(tvec)
                                if len(self.extr_rvecs) > 20:
                                    self.extr_rvecs.pop(0); self.extr_tvecs.pop(0)
                else:
                    cv2.drawFrameAxes(vis, self.K, self.dist, self.extr_locked_rvec, self.extr_locked_tvec, 0.05)
                    proj, _ = cv2.projectPoints(self.extr_board_pts, self.extr_locked_rvec, self.extr_locked_tvec, self.K, self.dist)
                    for idx, pt in enumerate(proj.reshape(-1, 2)):
                        u, v = int(round(pt[0])), int(round(pt[1]))
                        if idx < len(self.extr_robot_pts):
                            c, lbl = (0, 220, 0), f"#{idx+1} OK"
                        elif idx == len(self.extr_robot_pts):
                            c, lbl = (0, 255, 255), f"TOUCH #{idx+1}"
                        else:
                            c, lbl = (180, 180, 180), f"#{idx+1}"
                        cv2.circle(vis, (u, v), 14 if idx == len(self.extr_robot_pts) else 9, c, 3)
                        cv2.putText(vis, lbl, (u + 16, v - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.9, c, 2)
            self._show_frame_on(self.lbl_extr_video, vis)

        # Tab 5: ArUco Verify
        elif tab == 4:
            vis = frame.copy()
            self.latest_aruco_base = None
            if self.K is not None and self.T_base_cam is not None:
                gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                corners, ids, _ = self.verify_detector.detectMarkers(gray)
                if ids is not None and 0 in ids.ravel():
                    idx = int(np.where(ids.ravel() == 0)[0][0])
                    cv2.aruco.drawDetectedMarkers(vis, [corners[idx]], np.array([[0]]))
                    ok, rvec, tvec = cv2.solvePnP(self.aruco_obj_pts, corners[idx].reshape(4, 2), self.K, self.dist)
                    if ok:
                        cv2.drawFrameAxes(vis, self.K, self.dist, rvec, tvec, 0.05)
                        p_cam = np.array([tvec[0, 0], tvec[1, 0], tvec[2, 0], 1.0])
                        self.latest_aruco_base = (self.T_base_cam @ p_cam)[:3]
                        self.lbl_aruco_xyz.setText(
                            f"ArUco ID 0 (Base mm): X={self.latest_aruco_base[0]*1000:.1f}  Y={self.latest_aruco_base[1]*1000:.1f}  Z={self.latest_aruco_base[2]*1000:.1f}"
                        )
                else:
                    self.lbl_aruco_xyz.setText("ArUco ID 0: Not detected")
            self._show_frame_on(self.lbl_verify_video, vis)

        # Tab 7: Dual-Boundary Reliability Gate
        elif tab == 6:
            test_frame = frame.copy()
            if self.sim_fault_mode == "Inject Blur/Smear":
                test_frame = cv2.GaussianBlur(test_frame, (41, 41), 15)
            elif self.sim_fault_mode == "Inject Blackout":
                test_frame = np.zeros_like(test_frame)
            elif self.sim_fault_mode == "Inject Freeze":
                if self.sim_freeze_frame is None:
                    self.sim_freeze_frame = frame.copy()
                test_frame = self.sim_freeze_frame

            if self.K is not None and self.T_base_cam is not None and self.b1_gate.T_cam_base is None:
                self.b1_gate.update_calibration(self.K, self.dist, self.T_base_cam)

            dec = self.supervisor.step(
                {"tripod": test_frame},
                self.current_deg,
                self.last_goal_deg,
                self.current_loads,
                expect_grasped=self.chk_expect_grasp.isChecked(),
                primary_cam="tripod",
            )
            self.last_decision = dec
            vrep = dec.visual_reports["tripod"]
            srep = dec.servo_report

            vis = self.b1_gate.draw_overlay(test_frame, vrep)
            self._show_frame_on(self.lbl_gate_video, vis)

            self.lbl_b1_info.setText(f"B1: {vrep.fault_type} | Anchor {vrep.anchor_hit_ratio*100:.0f}% (drift {vrep.anchor_drift_px:.0f}px)")
            self.lbl_b2_info.setText(f"B2: {srep.fault_type} | Arm={srep.arm_score:.2f}/{self.b2_gate.arm_thresh:.1f} | GripL={srep.grip_load_pct:+.1f}%")
            pct_bar = min(100, int(srep.arm_score / max(self.b2_gate.arm_thresh, 1.0) * 100))
            self.pb_arm_res.setValue(pct_bar)

            if dec.allow_action:
                self.lbl_sup_mode.setText(f"MODE: {dec.tier_mode} ({dec.total_latency_ms:.1f} ms)")
                self.lbl_sup_mode.setStyleSheet("font-size: 14px; font-weight: bold; color: #34d399;")
            else:
                self.lbl_sup_mode.setText(f"FAULT: {dec.fault_summary}")
                self.lbl_sup_mode.setStyleSheet("font-size: 13px; font-weight: bold; color: #f87171;")
                if self.gate_armed and self.torque_on:
                    self.bus.log.emit(f"GATE SAFE-STOP TRIGGERED: {dec.fault_summary}")
                    self.emergency_stop()

            # Interactive Guided Wizard auto-verification & CSV logging
            if self.wizard_active and self.wizard_step < len(self.wizard_steps):
                sab_name, expected_set, _ = self.wizard_steps[self.wizard_step]
                matched = False
                if "NOMINAL" in expected_set:
                    matched = dec.allow_action and dec.tier_mode == "NOMINAL"
                elif any(x in expected_set for x in ("BLACKOUT_OR_COVERED", "LENS_SMEAR_BLUR", "CAMERA_FREEZE", "CAMERA_BUMP_SHIFT")):
                    matched = (not vrep.healthy) and (vrep.fault_type in expected_set)
                elif any(x in expected_set for x in ("COLLISION_OR_SNAG", "SILENT_AIR_GRASP")):
                    matched = (not srep.healthy) and (srep.fault_type in expected_set)

                req_frames = 18 if "NOMINAL" in expected_set else 3
                self.wizard_hold = (self.wizard_hold + 1) if matched else 0
                if self.wizard_hold >= req_frames:
                    self._complete_wizard_step("PASS", dec)

    # ---------------- Intrinsics Actions ----------------
    def toggle_intrinsics_capture(self):
        if not self.cam_running:
            self.toggle_camera()
        self.intr_active = not self.intr_active
        self.btn_intr_toggle.setText("Pause Auto-Capture" if self.intr_active else "Start Hands-Free Auto-Capture (20 views)")
        self.bus.log.emit("Hands-free ChArUco auto-capture " + ("STARTED." if self.intr_active else "PAUSED."))

    def reset_intrinsics(self):
        self.intr_obj_pts.clear(); self.intr_img_pts.clear(); self.intr_sigs.clear()
        self.intr_progress.setValue(0)
        self.bus.log.emit("Reset ChArUco captures.")

    def solve_intrinsics_now(self):
        if len(self.intr_obj_pts) < 8:
            QMessageBox.warning(self, "Not Enough Views", f"Need >= 8 views (have {len(self.intr_obj_pts)}).")
            return
        self.intr_active = False
        self.btn_intr_toggle.setText("Start Hands-Free Auto-Capture (20 views)")
        rms = solve_and_save(self.intr_obj_pts, self.intr_img_pts, (FRAME_W, FRAME_H), str(INTR_PATH))
        self.bus.refresh_pills.emit()
        self.bus.log.emit(f"Saved {INTR_PATH.name} | RMS = {rms:.4f} px!")

    # ---------------- Extrinsics Actions ----------------
    def lock_extrinsics_board(self):
        if len(self.extr_rvecs) < 5:
            QMessageBox.warning(self, "Board Not Visible", "Keep arm clear so ChArUco board is detected.")
            return
        self.extr_locked_rvec = np.mean(self.extr_rvecs, axis=0)
        self.extr_locked_tvec = np.mean(self.extr_tvecs, axis=0)
        self.extr_locked = True
        self.btn_extr_lock.setText("Board Pose LOCKED ✓")
        self.btn_extr_lock.setEnabled(False)
        self.btn_extr_touch.setEnabled(True)
        self.bus.log.emit("Locked ChArUco board pose. Touch yellow corners #1–#4 and press SPACE.")

    def record_extrinsics_touch(self):
        if not self.extr_locked or not self.connected or len(self.extr_robot_pts) >= 4:
            return
        ee, _ = self.kin.fk(self.current_deg)
        self.extr_robot_pts.append(ee.copy())
        n = len(self.extr_robot_pts)
        self.btn_extr_touch.setText(f"2. Record Corner Touch ({n}/4)")
        self.bus.log.emit(f"Recorded Touch #{n}/4: EE={np.round(ee*1000, 1)} mm")
        if n == 4:
            T_cb = rvec_tvec_to_matrix(self.extr_locked_rvec, self.extr_locked_tvec)
            T_bb, rmse = kabsch_rigid_transform(self.extr_board_pts, np.array(self.extr_robot_pts))
            T_bc = T_bb @ np.linalg.inv(T_cb)
            np.savez(
                EXTR_PATH, T_base_cam=T_bc, T_cam_base=np.linalg.inv(T_bc),
                T_base_board=T_bb, T_cam_board=T_cb, fit_rmse_m=rmse,
                board_points=self.extr_board_pts, robot_points=np.array(self.extr_robot_pts),
            )
            self.bus.refresh_pills.emit()
            self.bus.log.emit(f"Saved {EXTR_PATH.name} | 4-Corner RMSE = {rmse*1000:.2f} mm | Cam={np.round(T_bc[:3,3]*1000,1)} mm")

    def reset_extrinsics(self):
        self.extr_rvecs.clear(); self.extr_tvecs.clear(); self.extr_robot_pts.clear()
        self.extr_locked = False
        self.btn_extr_lock.setText("1. Lock ChArUco Board Pose (20-frame avg)")
        self.btn_extr_lock.setEnabled(True)
        self.btn_extr_touch.setText("2. Record Corner Touch (0/4)")
        self.btn_extr_touch.setEnabled(False)

    # ---------------- Verify Hover Action ----------------
    def hover_aruco(self):
        if self.latest_aruco_base is None:
            QMessageBox.warning(self, "No Marker", "Place 80 mm ArUco ID 0 in view of camera first.")
            return
        tgt = self.latest_aruco_base.copy()
        tgt[2] = max(0.035, tgt[2] + self.spin_hover.value() / 1000.0)
        ok, q_sol, msg = self.ik.solve(tgt, self.current_deg, pitch_deg=90.0)
        if not ok:
            self.bus.log.emit(f"ArUco Hover IK Blocked: {msg}")
            return
        q_sol["gripper"] = 0.0
        curr_ee, _ = self.kin.fk(self.current_deg)
        mid = 0.5 * (curr_ee + tgt); mid[2] = max(curr_ee[2], tgt[2], 0.095)
        ok_m, q_m, _ = self.ik.solve(mid, self.current_deg, pitch_deg=90.0)
        wps = ([dict(q_m, gripper=0.0)] if ok_m else []) + [q_sol]
        self.bus.log.emit(f"Hovering over ArUco ID 0 at {np.round(tgt*1000, 1)} mm ({msg})")
        self.move_waypoints_smooth(wps)

    # ---------------- Tab 7: Dual-Boundary Gate Actions ----------------
    def toggle_arm_gate(self):
        self.gate_armed = not self.gate_armed
        self.btn_arm_gate.setText(
            "Gate: ARMED (Auto Safe-Stop ON)" if self.gate_armed else "Gate: MONITOR ONLY (Click to ARM Safe-Stop)"
        )
        self.bus.log.emit("Dual-Boundary Gate " + ("ARMED (Auto Safe-Stop active)." if self.gate_armed else "set to MONITOR ONLY."))

    def _set_sim_fault(self, text: str):
        self.sim_fault_mode = text
        self.sim_freeze_frame = None

    def calibrate_b1_sharpness(self):
        if not self.cam_running or self.cap is None:
            QMessageBox.warning(self, "Camera Off", "Start Camera first.")
            return
        ret, frame = self.cap.read()
        if ret:
            if self.K is not None and self.T_base_cam is not None:
                self.b1_gate.update_calibration(self.K, self.dist, self.T_base_cam)
            val = self.b1_gate.calibrate_baseline("tripod", frame)
            self.bus.log.emit(f"Boundary 1 baseline sharpness calibrated: {val:.1f}")

    def start_free_motion_sweep(self):
        if not self.connected or self.robot is None:
            QMessageBox.warning(self, "Arm Not Connected", "Connect Arm first.")
            return
        if self.fm_running:
            self.fm_stop_event.set()
            return
        dur = float(self.spin_fm_sec.value())
        self.fm_stop_event.clear()
        self.fm_running = True
        self.moving = True
        self.btn_fm_start.setText("Stop Sweep Early")

        def worker():
            try:
                collect_free_motion_sweep(
                    self.robot,
                    self.kin,
                    duration_s=dur,
                    out_path=FREE_MOTION_DATA,
                    stop_event=self.fm_stop_event,
                    progress_cb=lambda pct, n: self.bus.fm_progress.emit(pct),
                    log_cb=lambda m: self.bus.log.emit(m),
                )
            finally:
                self.fm_running = False
                self.moving = False
                self.torque_on = True
                self.bus.fm_done.emit()

        threading.Thread(target=worker, daemon=True).start()

    def train_b2_model(self):
        if not FREE_MOTION_DATA.exists():
            QMessageBox.warning(self, "No Data", "Run '1. Run Contact-Free Sweep' first.")
            return
        self.bus.log.emit("Training Boundary 2 ServoResidualGRU...")

        def worker():
            try:
                ckpt = train_residual_model(FREE_MOTION_DATA, RESIDUAL_MODEL_PATH, log_cb=lambda m: self.bus.log.emit(m))
                self.b2_gate.load(RESIDUAL_MODEL_PATH)
                self.bus.b2_trained.emit(f"Model: Loaded ✓ (MAE {ckpt['val_mae_pct']:.2f}%)")
            except Exception as e:
                self.bus.log.emit(f"B2 training error: {e}")

        threading.Thread(target=worker, daemon=True).start()

    def toggle_wizard(self):
        if not self.wizard_active:
            if not self.cam_running or not self.connected:
                QMessageBox.warning(self, "Not Ready", "Connect Arm (Torque ON) and Start Camera first.")
                return
            self.wizard_active = True
            self.wizard_step = 0
            self.wizard_hold = 0
            self.wizard_results = []
            self.gate_armed = False
            self.btn_arm_gate.setText("Gate: MONITOR ONLY (Click to ARM Safe-Stop)")
            self.chk_expect_grasp.setChecked(False)
            self.pb_wiz.setValue(0)
            self.btn_wiz_start.setText("Stop Wizard")
            self.btn_wiz_skip.setEnabled(True)
            self.lbl_wiz_prompt.setText(self.wizard_steps[0][2])
            self.bus.log.emit("Guided 6-Test Sabotage Wizard STARTED — follow the yellow instructions!")
        else:
            self.wizard_active = False
            self.btn_wiz_start.setText("Start 6-Test Wizard")
            self.btn_wiz_skip.setEnabled(False)
            self.lbl_wiz_prompt.setText("Wizard stopped.")

    def skip_wizard_step(self):
        if self.wizard_active and self.wizard_step < len(self.wizard_steps):
            self._complete_wizard_step("SKIPPED", self.last_decision)

    def _complete_wizard_step(self, outcome: str, dec):
        sab_name, expected, _ = self.wizard_steps[self.wizard_step]
        if dec is not None:
            self.supervisor.log_trial_csv(
                f"wizard_{self.wizard_step + 1}_{sab_name}",
                sab_name,
                self.gate_armed,
                dec,
                outcome,
            )
            lat = dec.total_latency_ms
        else:
            lat = 0.0
        self.wizard_results.append((sab_name, outcome, lat))
        self.bus.log.emit(f"[WIZARD {self.wizard_step+1}/6] {sab_name.upper()} -> {outcome} ({lat:.1f} ms) [Logged to CSV]")

        self.wizard_step += 1
        self.wizard_hold = 0
        self.pb_wiz.setValue(self.wizard_step)

        if self.wizard_step >= len(self.wizard_steps):
            self.wizard_active = False
            self.chk_expect_grasp.setChecked(False)
            self.btn_wiz_start.setText("Start 6-Test Wizard")
            self.btn_wiz_skip.setEnabled(False)
            passed = sum(1 for _, o, _ in self.wizard_results if o == "PASS")
            avg_lat = float(np.mean([l for _, _, l in self.wizard_results])) if self.wizard_results else 0.0
            summary = f"DONE! {passed}/{len(self.wizard_steps)} VERIFIED | Avg Latency: {avg_lat:.1f} ms | Saved to sabotage_eval_log.csv"
            self.lbl_wiz_prompt.setText(summary)
            self.bus.log.emit(summary)
        else:
            next_sab, _, prompt = self.wizard_steps[self.wizard_step]
            self.chk_expect_grasp.setChecked(next_sab == "air_grasp")
            if next_sab == "air_grasp" and self.connected and self.torque_on:
                self.set_gripper(0.0)
            self.lbl_wiz_prompt.setText(prompt)

    def closeEvent(self, event):
        if self.cam_running and self.cap is not None:
            self.cap.release()
        if self.connected and self.robot is not None:
            try:
                self.robot.disconnect()
            except Exception:
                pass
        event.accept()


def main():
    app = QApplication(sys.argv)
    app.setStyleSheet(DARK_QSS)
    win = SO101Studio()
    win.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
