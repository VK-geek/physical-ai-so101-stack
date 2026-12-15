#!/usr/bin/env python3
"""Click-to-Pick LeRobot Dataset Recorder for SO-101 (Follower-Only + Calibrated Tripod Camera).
   Left-click object on table -> Right-click drop zone -> Click 'Record Episode'
   Saves native LeRobot v3.0 dataset ready for `lerobot-train --policy.type=act`!
"""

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
    QDoubleSpinBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMainWindow,
    QMessageBox,
    QPushButton,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)

from lerobot.datasets.lerobot_dataset import LeRobotDataset
from lerobot.robots.so_follower import SO101Follower, SO101FollowerConfig
from so101_kinematics_safe import SO101Kinematics, JOINT_NAMES
from so101_pro_controller import ProIKSolver

BASE_DIR = Path(__file__).resolve().parent
INTR_PATH = BASE_DIR / "camera_intrinsics.npz"
EXTR_PATH = BASE_DIR / "camera_extrinsics.npz"
DATASET_ROOT = BASE_DIR / "datasets" / "so101_kitting_act"
REPO_ID = "local/so101_kitting_act"

PORT = "/dev/ttyACM0"
ROBOT_ID = "so101_follower"
CAM_INDEX = 2
FRAME_W, FRAME_H = 1920, 1080
REC_W, REC_H = 640, 480
FPS = 20


def pixel_to_base_on_plane(
    u: float, v: float, K: np.ndarray, dist: np.ndarray, T_base_cam: np.ndarray, plane_z_m: float
) -> np.ndarray | None:
    """Intersects undistorted camera ray at pixel (u, v) with horizontal plane Z = plane_z_m in base frame."""
    pt = np.array([[[u, v]]], dtype=np.float64)
    undist = cv2.undistortPoints(pt, K, dist)  # normalized camera coords (x, y)
    ray_cam = np.array([undist[0, 0, 0], undist[0, 0, 1], 1.0], dtype=np.float64)
    ray_cam /= np.linalg.norm(ray_cam)

    cam_origin_base = T_base_cam[:3, 3]
    ray_dir_base = T_base_cam[:3, :3] @ ray_cam
    if abs(ray_dir_base[2]) < 1e-5:
        return None
    t = (plane_z_m - cam_origin_base[2]) / ray_dir_base[2]
    if t <= 0.05 or t > 2.5:
        return None
    return cam_origin_base + t * ray_dir_base


class ClickableVideoLabel(QLabel):
    left_clicked = pyqtSignal(float, float)   # normalized (0..1, 0..1)
    right_clicked = pyqtSignal(float, float)

    def mousePressEvent(self, event):
        pm = self.pixmap()
        if pm is None or pm.isNull():
            return
        lw, lh = self.width(), self.height()
        pw, ph = pm.width(), pm.height()
        ox = (lw - pw) / 2.0
        oy = (lh - ph) / 2.0
        x = (event.position().x() - ox) / max(pw, 1)
        y = (event.position().y() - oy) / max(ph, 1)
        if 0.0 <= x <= 1.0 and 0.0 <= y <= 1.0:
            if event.button() == Qt.MouseButton.LeftButton:
                self.left_clicked.emit(x, y)
            elif event.button() == Qt.MouseButton.RightButton:
                self.right_clicked.emit(x, y)


class Signals(QObject):
    log = pyqtSignal(str)
    ep_count = pyqtSignal(int)
    done_episode = pyqtSignal(bool)


class ClickToPickRecorder(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("SO-101 Click-to-Pick LeRobot ACT Episode Recorder")
        self.resize(1220, 820)

        self.sig = Signals()
        self.sig.log.connect(lambda m: self.log_box.append(f"[{time.strftime('%H:%M:%S')}] {m}"))
        self.sig.ep_count.connect(lambda n: self.lbl_eps.setText(f"Saved Episodes: {n}"))
        self.sig.done_episode.connect(self._on_episode_finished)

        intr = np.load(INTR_PATH)
        self.K, self.dist = intr["K"], intr["dist"]
        extr = np.load(EXTR_PATH)
        self.T_base_cam = extr["T_base_cam"]

        self.kin = SO101Kinematics()
        self.ik = ProIKSolver(self.kin)

        self.robot = SO101Follower(
            SO101FollowerConfig(port=PORT, id=ROBOT_ID, use_degrees=True, disable_torque_on_disconnect=False)
        )
        self.robot.connect(calibrate=False)
        self.robot.bus.enable_torque()

        self.cap = cv2.VideoCapture(CAM_INDEX, cv2.CAP_V4L2)
        self.cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, FRAME_W)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_H)
        self.cap.set(cv2.CAP_PROP_FPS, 30)
        if not self.cap.isOpened():
            self.robot.disconnect()
            raise RuntimeError(f"Could not open /dev/video{CAM_INDEX}")

        # Open or create native LeRobot dataset
        features = {
            "observation.images.tripod": {
                "dtype": "video",
                "shape": (REC_H, REC_W, 3),
                "names": ["height", "width", "channels"],
            },
            "observation.state": {
                "dtype": "float32",
                "shape": (len(JOINT_NAMES),),
                "names": JOINT_NAMES,
            },
            "action": {
                "dtype": "float32",
                "shape": (len(JOINT_NAMES),),
                "names": JOINT_NAMES,
            },
        }
        if DATASET_ROOT.exists() and (DATASET_ROOT / "meta" / "info.json").exists():
            self.dataset = LeRobotDataset(REPO_ID, root=DATASET_ROOT)
            self.dataset_mode = "resumed"
        else:
            DATASET_ROOT.parent.mkdir(parents=True, exist_ok=True)
            self.dataset = LeRobotDataset.create(
                repo_id=REPO_ID,
                fps=FPS,
                features=features,
                root=DATASET_ROOT,
                robot_type="so101_follower",
                use_videos=True,
            )
            self.dataset_mode = "created"

        self.latest_frame = None
        self.frame_lock = threading.Lock()
        self.pick_xyz: np.ndarray | None = None
        self.pick_uv: tuple[int, int] | None = None
        self.drop_xyz = np.array([0.230, -0.105, 0.032], dtype=np.float64)
        self.drop_uv: tuple[int, int] | None = None
        self.recording = False
        self.estop = False
        self.episodes_saved = self.dataset.num_episodes

        self._build_ui()
        QShortcut(QKeySequence("Space"), self).activated.connect(self.emergency_stop)
        self.sig.log.emit(f"Dataset {self.dataset_mode} at {DATASET_ROOT} (episodes={self.episodes_saved})")
        self.sig.log.emit("LEFT-CLICK object on table to set PICK point | RIGHT-CLICK to set DROP zone.")

        self.timer = QTimer(self)
        self.timer.timeout.connect(self._update_camera)
        self.timer.start(30)

    def _build_ui(self):
        central = QWidget()
        self.setCentralWidget(central)
        lay = QVBoxLayout(central)

        top = QHBoxLayout()
        self.lbl_eps = QLabel(f"Saved Episodes: {self.episodes_saved}")
        self.lbl_eps.setStyleSheet("font-size: 14px; font-weight: bold; color: #10b981;")
        self.spin_grasp_z = QDoubleSpinBox()
        self.spin_grasp_z.setRange(25.0, 80.0); self.spin_grasp_z.setValue(27.0); self.spin_grasp_z.setPrefix("Grasp Z: "); self.spin_grasp_z.setSuffix(" mm")
        self.edit_task = QLineEdit("pick the object and place it in the target zone")
        self.chk_autosave = QCheckBox("Auto-Save Episodes"); self.chk_autosave.setChecked(True)

        self.btn_ready = QPushButton("Go Ready Pose")
        self.btn_ready.clicked.connect(self.go_ready)
        self.btn_rec = QPushButton("Record Pick & Place Episode")
        self.btn_rec.setStyleSheet("background: #2563eb; color: white; font-weight: bold; padding: 8px 14px;")
        self.btn_rec.clicked.connect(self.start_episode)
        btn_estop = QPushButton("E-STOP [SPACE]")
        btn_estop.setStyleSheet("background: #dc2626; color: white; font-weight: bold; padding: 8px 14px;")
        btn_estop.clicked.connect(self.emergency_stop)

        for w in (self.lbl_eps, self.spin_grasp_z, self.edit_task, self.chk_autosave, self.btn_ready, self.btn_rec, btn_estop):
            top.addWidget(w)
        lay.addLayout(top)

        self.video = ClickableVideoLabel("Starting camera...")
        self.video.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.video.setMinimumHeight(540)
        self.video.setStyleSheet("background: #000;")
        self.video.left_clicked.connect(self.on_left_click)
        self.video.right_clicked.connect(self.on_right_click)
        lay.addWidget(self.video, stretch=4)

        self.log_box = QTextEdit()
        self.log_box.setReadOnly(True)
        self.log_box.setMaximumHeight(110)
        lay.addWidget(self.log_box, stretch=1)

    def emergency_stop(self):
        self.estop = True
        try:
            self.robot.bus.disable_torque()
        except Exception:
            pass
        self.sig.log.emit("EMERGENCY STOP — Torque Disabled!")

    def on_left_click(self, nx: float, ny: float):
        u, v = nx * FRAME_W, ny * FRAME_H
        z_m = self.spin_grasp_z.value() / 1000.0
        xyz = pixel_to_base_on_plane(u, v, self.K, self.dist, self.T_base_cam, z_m)
        if xyz is None:
            self.sig.log.emit("Click did not intersect table plane.")
            return
        self.pick_xyz = xyz
        self.pick_uv = (int(u), int(v))
        self.sig.log.emit(f"PICK target set -> X={xyz[0]*1000:.1f}, Y={xyz[1]*1000:.1f}, Z={xyz[2]*1000:.1f} mm")

    def on_right_click(self, nx: float, ny: float):
        u, v = nx * FRAME_W, ny * FRAME_H
        z_m = (self.spin_grasp_z.value() + 8.0) / 1000.0
        xyz = pixel_to_base_on_plane(u, v, self.K, self.dist, self.T_base_cam, z_m)
        if xyz is not None:
            self.drop_xyz = xyz
            self.drop_uv = (int(u), int(v))
            self.sig.log.emit(f"DROP zone set -> X={xyz[0]*1000:.1f}, Y={xyz[1]*1000:.1f}, Z={xyz[2]*1000:.1f} mm")

    def _update_camera(self):
        ret, frame = self.cap.read()
        if not ret:
            return
        with self.frame_lock:
            self.latest_frame = frame.copy()

        vis = frame.copy()
        if self.pick_uv is not None:
            cv2.circle(vis, self.pick_uv, 16, (0, 255, 0), 3)
            cv2.putText(vis, "PICK", (self.pick_uv[0] + 18, self.pick_uv[1] - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)
        if self.drop_uv is not None:
            cv2.circle(vis, self.drop_uv, 16, (255, 165, 0), 3)
            cv2.putText(vis, "DROP", (self.drop_uv[0] + 18, self.drop_uv[1] - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 165, 0), 2)
        if self.recording:
            cv2.circle(vis, (42, 42), 16, (0, 0, 255), -1)
            cv2.putText(vis, "REC", (68, 52), cv2.FONT_HERSHEY_SIMPLEX, 1.1, (0, 0, 255), 3)

        rgb = cv2.cvtColor(vis, cv2.COLOR_BGR2RGB)
        h, w, ch = rgb.shape
        qimg = QImage(rgb.data, w, h, ch * w, QImage.Format.Format_RGB888)
        self.video.setPixmap(QPixmap.fromImage(qimg).scaled(self.video.size(), Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.FastTransformation))

    def _read_q_dict(self) -> dict[str, float]:
        obs = self.robot.get_observation()
        return {j: float(obs[f"{j}.pos"]) for j in JOINT_NAMES}

    def _move_and_record(self, goal: dict[str, float], dur: float, record: bool, task_str: str) -> bool:
        start = self._read_q_dict()
        steps = max(8, int(dur * FPS))
        prev = dict(start)
        dt_target = 1.0 / FPS
        for i in range(1, steps + 1):
            if self.estop:
                return False
            t0 = time.perf_counter()
            u = i / steps
            s = 10 * u**3 - 15 * u**4 + 6 * u**5
            cmd = {j: start[j] + s * (goal[j] - start[j]) for j in JOINT_NAMES}
            ok, msg = self.kin.check_safety(cmd, prev)
            if not ok:
                self.sig.log.emit(f"Safety block: {msg}")
                return False

            if record:
                q_obs = self._read_q_dict()
                with self.frame_lock:
                    fr = self.latest_frame.copy() if self.latest_frame is not None else None
                if fr is not None:
                    img_rgb = cv2.cvtColor(cv2.resize(fr, (REC_W, REC_H)), cv2.COLOR_BGR2RGB)
                    self.dataset.add_frame({
                        "observation.images.tripod": img_rgb,
                        "observation.state": np.array([q_obs[j] for j in JOINT_NAMES], dtype=np.float32),
                        "action": np.array([cmd[j] for j in JOINT_NAMES], dtype=np.float32),
                        "task": task_str,
                    })

            self.robot.send_action({f"{j}.pos": cmd[j] for j in JOINT_NAMES})
            prev = cmd
            rem = dt_target - (time.perf_counter() - t0)
            if rem > 0:
                time.sleep(rem)
        return True

    def go_ready(self):
        if self.recording:
            return
        self.estop = False
        self.robot.bus.enable_torque()
        ready = {"shoulder_pan": 0.0, "shoulder_lift": -20.0, "elbow_flex": 45.0, "wrist_flex": 65.0, "wrist_roll": 0.0, "gripper": 85.0}
        threading.Thread(target=lambda: self._move_and_record(ready, 1.4, False, ""), daemon=True).start()

    def start_episode(self):
        if self.recording:
            return
        if self.pick_xyz is None:
            QMessageBox.warning(self, "No Pick Target", "Left-click the object on the table first.")
            return
        self.estop = False
        self.robot.bus.enable_torque()
        self.recording = True
        self.btn_rec.setEnabled(False)
        task_str = self.edit_task.text().strip() or "pick and place"
        pick = self.pick_xyz.copy()
        drop = self.drop_xyz.copy()

        def worker():
            ok_all = False
            try:
                ready = {"shoulder_pan": 0.0, "shoulder_lift": -20.0, "elbow_flex": 45.0, "wrist_flex": 65.0, "wrist_roll": 0.0, "gripper": 85.0}
                if not self._move_and_record(ready, 1.2, False, task_str):
                    return

                # Pre-solve all 4-DoF top-down IK waypoints cleanly before recording
                p_hover = pick.copy(); p_hover[2] = max(pick[2] + 0.065, 0.095)
                d_hover = drop.copy(); d_hover[2] = max(drop[2] + 0.070, 0.105)
                d_place = drop.copy(); d_place[2] = max(drop[2], 0.030)

                ok1, q_ph, m1 = self.ik.solve(p_hover, ready, pitch_deg=90.0)
                ok2, q_pk, m2 = self.ik.solve(pick, q_ph if ok1 else ready, pitch_deg=90.0)
                ok3, q_dh, m3 = self.ik.solve(d_hover, q_ph if ok1 else ready, pitch_deg=90.0)
                ok4, q_dp, m4 = self.ik.solve(d_place, q_dh if ok3 else ready, pitch_deg=90.0)
                if not (ok1 and ok2 and ok3 and ok4):
                    self.sig.log.emit(f"IK unreachable: ph={m1}, pk={m2}, dh={m3}, dp={m4}")
                    return

                seq = [
                    (dict(q_ph, gripper=85.0), 1.3),
                    (dict(q_pk, gripper=85.0), 1.0),
                    (dict(q_pk, gripper=0.0), 0.7),   # Grasp!
                    (dict(q_ph, gripper=0.0), 1.0),   # Lift!
                    (dict(q_dh, gripper=0.0), 1.4),   # Carry!
                    (dict(q_dp, gripper=0.0), 0.9),   # Lower!
                    (dict(q_dp, gripper=85.0), 0.6),  # Release!
                    (dict(q_dh, gripper=85.0), 0.8),  # Clear!
                    (ready, 1.2),
                ]
                for goal, dur in seq:
                    if not self._move_and_record(goal, dur, True, task_str):
                        return
                ok_all = True
            finally:
                self.recording = False
                self.sig.done_episode.emit(ok_all)

        threading.Thread(target=worker, daemon=True).start()

    def _on_episode_finished(self, ok_all: bool):
        self.btn_rec.setEnabled(True)
        if not ok_all:
            self.dataset.clear_episode_buffer()
            self.sig.log.emit("Episode aborted & discarded.")
            return
        save_it = self.chk_autosave.isChecked()
        if not save_it:
            ans = QMessageBox.question(self, "Save Episode?", "Did the pick & place succeed? Save to LeRobot dataset?")
            save_it = (ans == QMessageBox.StandardButton.Yes)
        if save_it:
            self.dataset.save_episode()
            self.episodes_saved = self.dataset.num_episodes
            self.sig.ep_count.emit(self.episodes_saved)
            self.sig.log.emit(f"SAVED Episode #{self.episodes_saved} cleanly!")
        else:
            self.dataset.clear_episode_buffer()
            self.sig.log.emit("Episode discarded.")

    def closeEvent(self, event):
        try:
            if hasattr(self.dataset, "finalize"):
                self.dataset.finalize()
        except Exception:
            pass
        if self.cap.isOpened():
            self.cap.release()
        try:
            self.robot.disconnect()
        except Exception:
            pass
        event.accept()


def main():
    app = QApplication(sys.argv)
    win = ClickToPickRecorder()
    win.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
