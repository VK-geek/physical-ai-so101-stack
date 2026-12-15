#!/usr/bin/env python3
"""Boundary 1: Per-view visual fault isolation (blackout, freeze, smear/blur, blowout)
   + Clamped-Base FK Arm-Anchor Yaw-Bump Detector for SO-101.
"""

from dataclasses import dataclass, field
import time
import cv2
import numpy as np
import pinocchio as pin

from so101_kinematics_safe import SO101Kinematics, JOINT_NAMES

ANCHOR_LINKS = [
    "shoulder_link",
    "upper_arm_link",
    "lower_arm_link",
    "wrist_link",
    "gripper_link",
]


@dataclass
class ViewFaultReport:
    cam_name: str
    healthy: bool = True
    fault_type: str = "OK"
    sharpness: float = 0.0
    brightness: float = 0.0
    frame_diff: float = 0.0
    anchor_hit_ratio: float = 1.0
    anchor_drift_px: float = 0.0
    latency_ms: float = 0.0
    projected_pts: list[tuple[int, int]] = field(default_factory=list)


class Boundary1VisualGate:
    """Zero-retraining per-view visual fault & FK arm-anchor camera-bump monitor."""

    def __init__(
        self,
        kin: SO101Kinematics | None = None,
        K: np.ndarray | None = None,
        dist: np.ndarray | None = None,
        T_base_cam: np.ndarray | None = None,
        freeze_frames_thresh: int = 12,
        bump_frames_thresh: int = 6,
    ):
        self.kin = kin
        self.K = K
        self.dist = dist
        self.T_cam_base = np.linalg.inv(T_base_cam) if T_base_cam is not None else None
        self.freeze_frames_thresh = freeze_frames_thresh
        self.bump_frames_thresh = bump_frames_thresh

        self.anchor_fids = []
        if self.kin is not None:
            for lname in ANCHOR_LINKS:
                try:
                    fid = self.kin.model.getFrameId(lname)
                    if fid < len(self.kin.model.frames):
                        self.anchor_fids.append((lname, fid))
                except Exception:
                    pass

        self.baseline_sharpness: dict[str, float] = {}
        self._prev_small_gray: dict[str, np.ndarray] = {}
        self._freeze_count: dict[str, int] = {}
        self._bump_count: dict[str, int] = {}

    def update_calibration(self, K: np.ndarray, dist: np.ndarray, T_base_cam: np.ndarray):
        self.K = K
        self.dist = dist
        self.T_cam_base = np.linalg.inv(T_base_cam)

    def calibrate_baseline(self, cam_name: str, frame_bgr: np.ndarray) -> float:
        gray = cv2.cvtColor(cv2.resize(frame_bgr, (640, 360)), cv2.COLOR_BGR2GRAY)
        sharp = float(cv2.Laplacian(gray, cv2.CV_64F).var())
        self.baseline_sharpness[cam_name] = max(sharp, 25.0)
        self._freeze_count[cam_name] = 0
        self._bump_count[cam_name] = 0
        return self.baseline_sharpness[cam_name]

    def _segment_red_arm(self, frame_bgr: np.ndarray) -> np.ndarray:
        """Fast HSV red-arm segmentation for the 3D-printed red SO-101."""
        hsv = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2HSV)
        m1 = cv2.inRange(hsv, np.array([0, 90, 55]), np.array([12, 255, 255]))
        m2 = cv2.inRange(hsv, np.array([165, 90, 55]), np.array([180, 255, 255]))
        mask = cv2.bitwise_or(m1, m2)
        kernel = np.ones((7, 7), np.uint8)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
        mask = cv2.dilate(mask, kernel, iterations=2)
        return mask

    def _check_fk_arm_anchor(
        self, frame_bgr: np.ndarray, q_deg: dict[str, float]
    ) -> tuple[float, float, list[tuple[int, int]]]:
        """Projects Pinocchio FK link centers into image and measures overlap & drift vs red-arm mask."""
        if self.kin is None or self.K is None or self.T_cam_base is None or not self.anchor_fids:
            return 1.0, 0.0, []

        q = self.kin.deg_to_q(q_deg)
        pin.forwardKinematics(self.kin.model, self.kin.data, q)
        pin.updateFramePlacements(self.kin.model, self.kin.data)

        pts_base = np.array([self.kin.data.oMf[fid].translation for _, fid in self.anchor_fids], dtype=np.float64)
        R_cb = self.T_cam_base[:3, :3]
        t_cb = self.T_cam_base[:3, 3]
        rvec, _ = cv2.Rodrigues(R_cb)
        proj, _ = cv2.projectPoints(pts_base, rvec, t_cb, self.K, self.dist)
        proj_uv = proj.reshape(-1, 2)

        h, w = frame_bgr.shape[:2]
        # Downscale 3x for < 2 ms segmentation
        scale = 3
        small = cv2.resize(frame_bgr, (w // scale, h // scale))
        red_mask = self._segment_red_arm(small)

        # Distance transform to nearest red pixel (in downscaled px)
        inv_mask = cv2.bitwise_not(red_mask)
        dist_map = cv2.distanceTransform(inv_mask, cv2.DIST_L2, 3)

        hits = 0
        valid = 0
        drifts = []
        pts_int = []
        for u, v in proj_uv:
            ui, vi = int(round(u)), int(round(v))
            pts_int.append((ui, vi))
            su, sv = ui // scale, vi // scale
            if 0 <= su < red_mask.shape[1] and 0 <= sv < red_mask.shape[0]:
                valid += 1
                d_px = float(dist_map[sv, su]) * scale
                drifts.append(d_px)
                if d_px <= 38.0:  # Within ~38 px of red arm body in 1080p
                    hits += 1

        if valid == 0:
            return 0.0, 999.0, pts_int
        return hits / valid, float(np.mean(drifts)), pts_int

    def evaluate(
        self,
        cam_name: str,
        frame_bgr: np.ndarray,
        q_deg: dict[str, float] | None = None,
        check_anchor: bool = True,
    ) -> ViewFaultReport:
        t0 = time.perf_counter()
        rep = ViewFaultReport(cam_name=cam_name)

        if frame_bgr is None or frame_bgr.size == 0:
            rep.healthy = False
            rep.fault_type = "NO_FRAME"
            rep.latency_ms = (time.perf_counter() - t0) * 1000.0
            return rep

        small_gray = cv2.cvtColor(cv2.resize(frame_bgr, (640, 360)), cv2.COLOR_BGR2GRAY)
        mean_val = float(small_gray.mean())
        std_val = float(small_gray.std())
        sharp = float(cv2.Laplacian(small_gray, cv2.CV_64F).var())
        sat_frac = float(np.mean(small_gray >= 250))

        rep.brightness = mean_val
        rep.sharpness = sharp

        # Auto-init baseline sharpness on first clean frame
        if cam_name not in self.baseline_sharpness and mean_val > 25 and std_val > 12:
            self.baseline_sharpness[cam_name] = max(sharp, 25.0)

        # Frame diff for freeze/replay detection
        prev = self._prev_small_gray.get(cam_name)
        diff = float(np.mean(np.abs(small_gray.astype(np.float32) - prev.astype(np.float32)))) if prev is not None else 10.0
        self._prev_small_gray[cam_name] = small_gray
        rep.frame_diff = diff

        if diff < 0.35:
            self._freeze_count[cam_name] = self._freeze_count.get(cam_name, 0) + 1
        else:
            self._freeze_count[cam_name] = 0

        # 1. Blackout / Complete Lens Cover
        if mean_val < 18.0 or std_val < 9.0:
            rep.healthy = False
            rep.fault_type = "BLACKOUT_OR_COVERED"
        # 2. Frozen / Stale Frame Replay
        elif self._freeze_count[cam_name] >= self.freeze_frames_thresh:
            rep.healthy = False
            rep.fault_type = "CAMERA_FREEZE"
        # 3. Overexposure / Flash Blowout
        elif sat_frac > 0.55:
            rep.healthy = False
            rep.fault_type = "OVEREXPOSED"
        # 4. Lens Smear / Defocus Blur
        elif cam_name in self.baseline_sharpness and sharp < 0.32 * self.baseline_sharpness[cam_name]:
            rep.healthy = False
            rep.fault_type = "LENS_SMEAR_BLUR"

        # 5. Clamped-Base FK Arm-Anchor Camera Bump Check (even if image looks sharp!)
        if rep.healthy and check_anchor and q_deg is not None and self.T_cam_base is not None:
            hit_ratio, drift_px, pts = self._check_fk_arm_anchor(frame_bgr, q_deg)
            rep.anchor_hit_ratio = hit_ratio
            rep.anchor_drift_px = drift_px
            rep.projected_pts = pts
            if hit_ratio < 0.60 or drift_px > 48.0:
                self._bump_count[cam_name] = self._bump_count.get(cam_name, 0) + 1
            else:
                self._bump_count[cam_name] = 0

            if self._bump_count[cam_name] >= self.bump_frames_thresh:
                rep.healthy = False
                rep.fault_type = "CAMERA_BUMP_SHIFT"
        elif check_anchor and q_deg is not None and self.T_cam_base is not None:
            _, _, pts = self._check_fk_arm_anchor(frame_bgr, q_deg)
            rep.projected_pts = pts

        rep.latency_ms = (time.perf_counter() - t0) * 1000.0
        return rep

    @staticmethod
    def draw_overlay(frame_bgr: np.ndarray, rep: ViewFaultReport) -> np.ndarray:
        vis = frame_bgr.copy()
        # Draw projected FK arm-anchor skeleton
        pts = rep.projected_pts
        for i, (u, v) in enumerate(pts):
            cv2.circle(vis, (u, v), 9, (255, 255, 0), 2)
            if i > 0:
                cv2.line(vis, pts[i - 1], (u, v), (255, 255, 0), 2)

        color = (0, 230, 0) if rep.healthy else (0, 0, 255)
        banner = (
            f"B1 [{rep.cam_name}]: {rep.fault_type} | Sharp:{rep.sharpness:.0f} "
            f"| Diff:{rep.frame_diff:.1f} | Anchor:{rep.anchor_hit_ratio*100:.0f}% (drift {rep.anchor_drift_px:.0f}px) "
            f"| {rep.latency_ms:.1f}ms"
        )
        cv2.rectangle(vis, (0, 0), (vis.shape[1], 52), (15, 15, 15), -1)
        cv2.putText(vis, banner, (16, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)
        if not rep.healthy:
            cv2.rectangle(vis, (6, 6), (vis.shape[1] - 6, vis.shape[0] - 6), (0, 0, 255), 14)
        return vis
