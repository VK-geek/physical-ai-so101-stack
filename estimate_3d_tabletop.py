#!/usr/bin/env python3
"""Markerless 3D Tabletop Object Estimator (Position X,Y,Z + Metric Size WxL + Planar Grasp Yaw + 3D OBB)
   Uses calibrated K, dist, T_base_cam to warp the table workspace into a metric 0.5 mm/px bird's-eye view!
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
    QDoubleSpinBox,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

BASE_DIR = Path(__file__).resolve().parent
TABLE_Z_M = -0.0024

# Metric bird's-eye workspace on table: X in [130, 350] mm, Y in [-170, +170] mm @ 0.5 mm/px
X_MIN_MM, X_MAX_MM = 130.0, 350.0
Y_MIN_MM, Y_MAX_MM = -170.0, 170.0
MM_PER_PX = 0.5
BEV_H = int((X_MAX_MM - X_MIN_MM) / MM_PER_PX)  # 440 px
BEV_W = int((Y_MAX_MM - Y_MIN_MM) / MM_PER_PX)  # 680 px


def compute_table_homography(K: np.ndarray, dist: np.ndarray, T_base_cam: np.ndarray, plane_z_m: float = TABLE_Z_M) -> np.ndarray:
    """Computes homography H mapping camera pixels -> metric BEV pixels on horizontal plane Z = plane_z_m."""
    T_cb = np.linalg.inv(T_base_cam)
    rvec, _ = cv2.Rodrigues(T_cb[:3, :3])
    tvec = T_cb[:3, 3]

    # 4 workspace corners in base_link on horizontal plane Z = plane_z_m
    base_corners = np.array(
        [
            [X_MAX_MM / 1000.0, Y_MAX_MM / 1000.0, plane_z_m],
            [X_MAX_MM / 1000.0, Y_MIN_MM / 1000.0, plane_z_m],
            [X_MIN_MM / 1000.0, Y_MIN_MM / 1000.0, plane_z_m],
            [X_MIN_MM / 1000.0, Y_MAX_MM / 1000.0, plane_z_m],
        ],
        dtype=np.float64,
    )
    cam_pts, _ = cv2.projectPoints(base_corners, rvec, tvec, K, dist)
    src = cam_pts.reshape(4, 2).astype(np.float32)
    dst = np.array([[0, 0], [BEV_W - 1, 0], [BEV_W - 1, BEV_H - 1], [0, BEV_H - 1]], dtype=np.float32)
    return cv2.getPerspectiveTransform(src, dst)


def bev_px_to_base_xy_mm(u_bev: float, v_bev: float) -> tuple[float, float]:
    x_mm = X_MAX_MM - v_bev * MM_PER_PX
    y_mm = Y_MAX_MM - u_bev * MM_PER_PX
    return float(x_mm), float(y_mm)


def project_3d_obb(
    img: np.ndarray,
    K: np.ndarray,
    dist: np.ndarray,
    T_base_cam: np.ndarray,
    corners_xy_mm: np.ndarray,
    height_mm: float,
):
    T_cb = np.linalg.inv(T_base_cam)
    rvec, _ = cv2.Rodrigues(T_cb[:3, :3])
    tvec = T_cb[:3, 3]
    z0 = TABLE_Z_M
    z1 = TABLE_Z_M + height_mm / 1000.0

    pts_3d = np.vstack([
        np.column_stack([corners_xy_mm / 1000.0, np.full(4, z0)]),
        np.column_stack([corners_xy_mm / 1000.0, np.full(4, z1)]),
    ]).astype(np.float64)

    proj, _ = cv2.projectPoints(pts_3d, rvec, tvec, K, dist)
    p = proj.reshape(-1, 2).astype(int)
    for i in range(4):
        cv2.line(img, tuple(p[i]), tuple(p[(i + 1) % 4]), (0, 255, 255), 2)
        cv2.line(img, tuple(p[i + 4]), tuple(p[(i + 1) % 4 + 4]), (0, 255, 0), 2)
        cv2.line(img, tuple(p[i]), tuple(p[i + 4]), (255, 180, 0), 2)


class Tabletop3DApp(QMainWindow):
    def __init__(self, args):
        super().__init__()
        self.args = args
        self.setWindowTitle("SO-101 Markerless 3D Tabletop Object Estimator (Metric Bird's-Eye + 3D OBB)")
        self.resize(1280, 760)

        intr = np.load(args.intrinsics)
        self.K, self.dist = intr["K"], intr["dist"]
        extr = np.load(args.extrinsics)
        self.T_base_cam = extr["T_base_cam"]
        self.H_bev = compute_table_homography(self.K, self.dist, self.T_base_cam)

        self.cap = cv2.VideoCapture(args.cam, cv2.CAP_V4L2)
        self.cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1920)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 1080)
        if not self.cap.isOpened():
            raise RuntimeError(f"Could not open /dev/video{args.cam}")

        self.bg_bev = None
        self.bg_frame = None
        self.latest_objects = []

        central = QWidget()
        self.setCentralWidget(central)
        lay = QVBoxLayout(central)

        bar = QHBoxLayout()
        btn_bg = QPushButton("1. Capture Empty Table Background")
        btn_bg.setStyleSheet("background: #2563eb; color: white; font-weight: bold; padding: 6px 12px;")
        btn_bg.clicked.connect(self.capture_bg)
        self.spin_h = QDoubleSpinBox()
        self.spin_h.setRange(5.0, 120.0); self.spin_h.setValue(32.0); self.spin_h.setPrefix("Obj Height: "); self.spin_h.setSuffix(" mm")
        btn_save = QPushButton("Export 3D Objects JSON")
        btn_save.clicked.connect(self.export_json)
        self.lbl_info = QLabel("Clear the table & click '1. Capture Empty Table Background', then place any object!")
        self.lbl_info.setStyleSheet("font-family: monospace; font-weight: bold;")
        for w in (btn_bg, self.spin_h, btn_save, self.lbl_info):
            bar.addWidget(w)
        lay.addLayout(bar)

        views = QHBoxLayout()
        self.lbl_persp = QLabel()
        self.lbl_persp.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.lbl_persp.setStyleSheet("background: #000;")
        self.lbl_bev = QLabel()
        self.lbl_bev.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.lbl_bev.setStyleSheet("background: #000;")
        views.addWidget(self.lbl_persp, stretch=3)
        views.addWidget(self.lbl_bev, stretch=2)
        lay.addLayout(views, stretch=1)

        self.timer = QTimer(self)
        self.timer.timeout.connect(self._tick)
        self.timer.start(35)

    def capture_bg(self):
        ret, frame = self.cap.read()
        if ret:
            self.bg_frame = frame.copy()
            self.bg_bev = cv2.warpPerspective(frame, self.H_bev, (BEV_W, BEV_H))
            self.lbl_info.setText("Empty table captured! Now place your Feetech box or any object on the table.")

    def export_json(self):
        out = BASE_DIR / "detected_3d_objects.json"
        out.write_text(json.dumps({"timestamp": time.strftime("%Y-%m-%d %H:%M:%S"), "objects": self.latest_objects}, indent=2))
        self.lbl_info.setText(f"Exported {len(self.latest_objects)} objects -> {out.name}")

    def _tick(self):
        ret, frame = self.cap.read()
        if not ret:
            return
        vis = frame.copy()
        bev = cv2.warpPerspective(frame, self.H_bev, (BEV_W, BEV_H))
        bev_vis = bev.copy()
        self.latest_objects = []

        if self.bg_bev is not None:
            # Warp on mid-height plane (Z = table + height/2) to cut oblique 3D parallax in half
            h_mm = float(self.spin_h.value())
            H_mid = compute_table_homography(self.K, self.dist, self.T_base_cam, TABLE_Z_M + (h_mm / 2000.0))
            bev_mid = cv2.warpPerspective(frame, H_mid, (BEV_W, BEV_H))
            bg_mid = cv2.warpPerspective(self.bg_frame, H_mid, (BEV_W, BEV_H))
            bev_vis = bev_mid.copy()

            diff = cv2.absdiff(cv2.GaussianBlur(bev_mid, (5, 5), 0), cv2.GaussianBlur(bg_mid, (5, 5), 0))
            gray_d = cv2.cvtColor(diff, cv2.COLOR_BGR2GRAY)
            # Suppress faint cast shadows (only strong intensity/color changes >= 46)
            _, fg = cv2.threshold(gray_d, 46, 255, cv2.THRESH_BINARY)

            # Exclude red SO-101 arm pixels from foreground
            hsv = cv2.cvtColor(bev_mid, cv2.COLOR_BGR2HSV)
            red1 = cv2.inRange(hsv, np.array([0, 95, 55]), np.array([12, 255, 255]))
            red2 = cv2.inRange(hsv, np.array([165, 95, 55]), np.array([180, 255, 255]))
            red_mask = cv2.dilate(cv2.bitwise_or(red1, red2), np.ones((9, 9), np.uint8), iterations=2)
            fg = cv2.bitwise_and(fg, cv2.bitwise_not(red_mask))

            fg = cv2.morphologyEx(fg, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
            fg = cv2.morphologyEx(fg, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))

            cnts, _ = cv2.findContours(fg, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            parts = []
            for idx, c in enumerate(cnts):
                if cv2.contourArea(c) < 600:  # ignore < ~15x10 mm specks
                    continue
                rect = cv2.minAreaRect(c)
                (cu, cv_y), (rw, rh), ang = rect
                box_bev = cv2.boxPoints(rect)
                cv2.drawContours(bev_vis, [box_bev.astype(int)], 0, (0, 255, 0), 2)

                # Convert 4 corners & center to metric base_link (mm)
                cx_mm, cy_mm = bev_px_to_base_xy_mm(cu, cv_y)
                cz_mm = TABLE_Z_M * 1000.0 + h_mm / 2.0
                w_mm, l_mm = rw * MM_PER_PX, rh * MM_PER_PX
                # Grasp yaw aligned along narrow side
                yaw_deg = float(ang if rw < rh else ang + 90.0)
                if yaw_deg > 90.0:
                    yaw_deg -= 180.0

                corners_xy_mm = np.array([bev_px_to_base_xy_mm(p[0], p[1]) for p in box_bev], dtype=np.float64)
                project_3d_obb(vis, self.K, self.dist, self.T_base_cam, corners_xy_mm, h_mm)

                self.latest_objects.append({
                    "id": idx,
                    "center_xyz_mm": [round(cx_mm, 1), round(cy_mm, 1), round(cz_mm, 1)],
                    "size_wl_mm": [round(min(w_mm, l_mm), 1), round(max(w_mm, l_mm), 1)],
                    "grasp_yaw_deg": round(yaw_deg, 1),
                })
                txt = f"Obj{idx}: ({cx_mm:.0f},{cy_mm:.0f},{cz_mm:.0f})mm {min(w_mm,l_mm):.0f}x{max(w_mm,l_mm):.0f}mm yaw={yaw_deg:.0f}°"
                cv2.putText(bev_vis, f"Obj{idx}", (int(cu) - 18, int(cv_y)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
                parts.append(txt)

            self.lbl_info.setText(" | ".join(parts) if parts else "No objects detected on table.")

        for lbl, img in ((self.lbl_persp, vis), (self.lbl_bev, bev_vis)):
            rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            h, w, ch = rgb.shape
            qimg = QImage(rgb.data, w, h, ch * w, QImage.Format.Format_RGB888)
            lbl.setPixmap(QPixmap.fromImage(qimg).scaled(lbl.size(), Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.FastTransformation))

    def closeEvent(self, event):
        if self.cap.isOpened():
            self.cap.release()
        event.accept()


def main():
    parser = argparse.ArgumentParser(description="Markerless 3D Tabletop Object Estimator")
    parser.add_argument("--intrinsics", default=str(BASE_DIR / "camera_intrinsics.npz"))
    parser.add_argument("--extrinsics", default=str(BASE_DIR / "camera_extrinsics.npz"))
    parser.add_argument("--cam", type=int, default=2)
    args = parser.parse_args()

    app = QApplication(sys.argv)
    win = Tabletop3DApp(args)
    win.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
