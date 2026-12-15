#!/usr/bin/env python3
"""Exact 6D Pose Estimation (X, Y, Z, Roll, Pitch, Yaw) in Camera & SO-101 Base Frame
   using IPPE-Square PnP on DICT_4X4_50 ArUco markers, with 3D wireframe cube & live PyQt6 display.
"""

import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
from PyQt6.QtCore import Qt, QTimer
from PyQt6.QtGui import QImage, QPixmap
from PyQt6.QtWidgets import (
    QApplication,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

BASE_DIR = Path(__file__).resolve().parent


def rot_to_euler_xyz_deg(R: np.ndarray) -> tuple[float, float, float]:
    """Converts 3x3 rotation matrix to (roll, pitch, yaw) in degrees (ZYX convention)."""
    sy = np.sqrt(R[0, 0] ** 2 + R[1, 0] ** 2)
    singular = sy < 1e-6
    if not singular:
        roll = np.arctan2(R[2, 1], R[2, 2])
        pitch = np.arctan2(-R[2, 0], sy)
        yaw = np.arctan2(R[1, 0], R[0, 0])
    else:
        roll = np.arctan2(-R[1, 2], R[1, 1])
        pitch = np.arctan2(-R[2, 0], sy)
        yaw = 0.0
    return float(np.rad2deg(roll)), float(np.rad2deg(pitch)), float(np.rad2deg(yaw))


def draw_3d_cube(img: np.ndarray, K: np.ndarray, dist: np.ndarray, rvec, tvec, size_m: float, height_m: float):
    h = size_m / 2.0
    pts_3d = np.array(
        [
            [-h, -h, 0], [h, -h, 0], [h, h, 0], [-h, h, 0],
            [-h, -h, height_m], [h, -h, height_m], [h, h, height_m], [-h, h, height_m],
        ],
        dtype=np.float64,
    )
    proj, _ = cv2.projectPoints(pts_3d, rvec, tvec, K, dist)
    p = proj.reshape(-1, 2).astype(int)
    for i in range(4):
        cv2.line(img, tuple(p[i]), tuple(p[(i + 1) % 4]), (0, 255, 255), 2)
        cv2.line(img, tuple(p[i + 4]), tuple(p[(i + 1) % 4 + 4]), (0, 255, 0), 2)
        cv2.line(img, tuple(p[i]), tuple(p[i + 4]), (255, 200, 0), 2)


class Pose6DApp(QMainWindow):
    def __init__(self, args):
        super().__init__()
        self.args = args
        self.setWindowTitle(f"SO-101 6D Pose Estimator (ArUco {args.marker_mm:.1f} mm, IPPE-Square)")
        self.resize(1180, 760)

        intr = np.load(args.intrinsics)
        self.K, self.dist = intr["K"], intr["dist"]
        extr = np.load(args.extrinsics)
        self.T_base_cam = extr["T_base_cam"]

        self.detector = cv2.aruco.ArucoDetector(
            cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50),
            cv2.aruco.DetectorParameters(),
        )
        half = (args.marker_mm / 1000.0) / 2.0
        self.obj_pts = np.array(
            [[-half, half, 0], [half, half, 0], [half, -half, 0], [-half, -half, 0]],
            dtype=np.float64,
        )

        self.cap = cv2.VideoCapture(args.cam, cv2.CAP_V4L2)
        self.cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1920)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 1080)
        if not self.cap.isOpened():
            raise RuntimeError(f"Could not open /dev/video{args.cam}")

        self.latest_poses = {}

        central = QWidget()
        self.setCentralWidget(central)
        lay = QVBoxLayout(central)

        bar = QHBoxLayout()
        self.lbl_info = QLabel("Place any DICT_4X4_50 ArUco marker in view...")
        self.lbl_info.setStyleSheet("font-family: monospace; font-size: 13px; font-weight: bold;")
        btn_save = QPushButton("Export 6D Poses JSON")
        btn_save.clicked.connect(self.save_json)
        bar.addWidget(self.lbl_info, stretch=1)
        bar.addWidget(btn_save)
        lay.addLayout(bar)

        self.video = QLabel()
        self.video.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.video.setStyleSheet("background: #000;")
        lay.addWidget(self.video, stretch=1)

        self.timer = QTimer(self)
        self.timer.timeout.connect(self._tick)
        self.timer.start(30)

    def save_json(self):
        out = BASE_DIR / "detected_6d_poses.json"
        out.write_text(json.dumps({"timestamp": time.strftime("%Y-%m-%d %H:%M:%S"), "poses": self.latest_poses}, indent=2))
        self.lbl_info.setText(f"Exported {len(self.latest_poses)} 6D poses -> {out.name}")

    def _tick(self):
        ret, frame = self.cap.read()
        if not ret:
            return
        vis = frame.copy()
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        corners, ids, _ = self.detector.detectMarkers(gray)
        self.latest_poses = {}

        summary_parts = []
        if ids is not None and len(ids) > 0:
            cv2.aruco.drawDetectedMarkers(vis, corners, ids)
            for idx, mid_arr in enumerate(ids):
                mid = int(mid_arr[0])
                ok, rvec, tvec = cv2.solvePnP(
                    self.obj_pts, corners[idx].reshape(4, 2), self.K, self.dist, flags=cv2.SOLVEPNP_IPPE_SQUARE
                )
                if not ok:
                    continue
                R_cm, _ = cv2.Rodrigues(rvec)
                T_cm = np.eye(4)
                T_cm[:3, :3] = R_cm
                T_cm[:3, 3] = tvec.ravel()
                T_bm = self.T_base_cam @ T_cm

                xyz_mm = T_bm[:3, 3] * 1000.0
                r_deg, p_deg, y_deg = rot_to_euler_xyz_deg(T_bm[:3, :3])
                self.latest_poses[str(mid)] = {
                    "base_xyz_mm": [round(float(v), 2) for v in xyz_mm],
                    "base_rpy_deg": [round(r_deg, 2), round(p_deg, 2), round(y_deg, 2)],
                    "T_base_obj": np.round(T_bm, 5).tolist(),
                }

                cv2.drawFrameAxes(vis, self.K, self.dist, rvec, tvec, 0.05)
                draw_3d_cube(vis, self.K, self.dist, rvec, tvec, self.args.marker_mm / 1000.0, 0.04)
                txt = f"ID {mid}: ({xyz_mm[0]:.1f}, {xyz_mm[1]:.1f}, {xyz_mm[2]:.1f}) mm | RPY=({r_deg:.0f}, {p_deg:.0f}, {y_deg:.0f}) deg"
                pt0 = corners[idx].reshape(4, 2)[0].astype(int)
                cv2.putText(vis, txt, (max(10, pt0[0] - 40), max(35, pt0[1] - 15)), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (0, 255, 0), 2)
                summary_parts.append(txt)

        if summary_parts:
            self.lbl_info.setText("  |  ".join(summary_parts))
        else:
            self.lbl_info.setText("No DICT_4X4_50 markers detected...")

        rgb = cv2.cvtColor(vis, cv2.COLOR_BGR2RGB)
        h, w, ch = rgb.shape
        qimg = QImage(rgb.data, w, h, ch * w, QImage.Format.Format_RGB888)
        self.video.setPixmap(QPixmap.fromImage(qimg).scaled(self.video.size(), Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.FastTransformation))

    def closeEvent(self, event):
        if self.cap.isOpened():
            self.cap.release()
        event.accept()


def main():
    parser = argparse.ArgumentParser(description="6D ArUco Pose Estimator in SO-101 Base Frame")
    parser.add_argument("--intrinsics", default=str(BASE_DIR / "camera_intrinsics.npz"))
    parser.add_argument("--extrinsics", default=str(BASE_DIR / "camera_extrinsics.npz"))
    parser.add_argument("--cam", type=int, default=2)
    parser.add_argument("--marker-mm", type=float, default=77.0)
    args = parser.parse_args()

    app = QApplication(sys.argv)
    win = Pose6DApp(args)
    win.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
