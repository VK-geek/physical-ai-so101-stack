#!/usr/bin/env python3
"""Hands-free auto-capture 7x5 ChArUco intrinsics calibration (Tkinter + PIL display)."""

import argparse
import sys
import time
import tkinter as tk
from tkinter import ttk
import cv2
import numpy as np
from PIL import Image, ImageTk

CAM_INDEX = 2
FRAME_W = 1920
FRAME_H = 1080
DISP_W = 1120
DISP_H = 630
OUTPUT_PATH = "camera_intrinsics.npz"

# Printed 7x5 ChArUco board (measured 168 mm x 120 mm -> 24.0 mm squares, 17.28 mm markers, DICT_6X6_250)
SQUARES_X = 7
SQUARES_Y = 5
SQUARE_LEN_M = 0.0240
MARKER_LEN_M = 0.01728


def create_charuco():
    aruco_dict = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_6X6_250)
    board = cv2.aruco.CharucoBoard(
        (SQUARES_X, SQUARES_Y), SQUARE_LEN_M, MARKER_LEN_M, aruco_dict
    )
    detector = cv2.aruco.CharucoDetector(board)
    return board, detector


def board_signature(c_corners: np.ndarray) -> np.ndarray:
    pts = c_corners.reshape(-1, 2)
    mn = pts.min(axis=0)
    mx = pts.max(axis=0)
    center = pts.mean(axis=0)
    span = mx - mn
    return np.array([center[0], center[1], span[0], span[1]], dtype=np.float64)


def is_novel_pose(sig: np.ndarray, prev_sigs: list[np.ndarray], min_dist_px: float = 95.0) -> bool:
    return all(np.linalg.norm(sig - ps) >= min_dist_px for ps in prev_sigs)


def solve_and_save(all_obj_pts, all_img_pts, img_size, out_path: str) -> float:
    print(f"\nCalibrating camera from {len(all_obj_pts)} views...")
    rms, K, dist, _, _ = cv2.calibrateCamera(all_obj_pts, all_img_pts, img_size, None, None)
    print(f"Calibration complete! RMS reprojection error: {rms:.4f} px")
    print("Camera Matrix K:\n", np.round(K, 2))
    print("Distortion Coeffs:\n", np.round(dist.ravel(), 5))
    np.savez(
        out_path,
        K=K,
        dist=dist,
        image_size=np.array(img_size),
        rms=float(rms),
        squares_x=SQUARES_X,
        squares_y=SQUARES_Y,
        square_len_m=SQUARE_LEN_M,
        marker_len_m=MARKER_LEN_M,
    )
    print(f"Saved intrinsics to {out_path}")
    return float(rms)


class CharucoCalibApp:
    def __init__(self, root: tk.Tk, cam_idx: int, out_path: str, target_frames: int):
        self.root = root
        self.root.title("FINGERS 1080p — Hands-Free ChArUco Calibration")
        self.out_path = out_path
        self.target_frames = target_frames

        self.cap = cv2.VideoCapture(cam_idx, cv2.CAP_V4L2)
        self.cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, FRAME_W)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_H)
        self.cap.set(cv2.CAP_PROP_FPS, 30)
        if not self.cap.isOpened():
            raise RuntimeError(f"Could not open /dev/video{cam_idx}")

        self.board, self.detector = create_charuco()
        self.all_obj_pts = []
        self.all_img_pts = []
        self.prev_sigs = []
        self.img_size = (FRAME_W, FRAME_H)

        self.last_sig = None
        self.steady_since = None
        self.last_capture_t = 0.0
        self.flash_until = 0.0
        self.done = False
        self._photo = None

        # Top control bar
        bar = ttk.Frame(root, padding=8)
        bar.pack(fill="x")
        self.status_var = tk.StringVar(value=f"Captured: 0 / {target_frames} — Show 7x5 ChArUco board stiffly")
        ttk.Label(bar, textvariable=self.status_var, font=("Monospace", 11, "bold")).pack(side="left")
        ttk.Button(bar, text="Quit", command=self.close).pack(side="right", padx=4)
        ttk.Button(bar, text="Reset", command=self.reset).pack(side="right", padx=4)
        ttk.Button(bar, text="Solve Now", command=self.solve_now).pack(side="right", padx=4)

        self.video_label = tk.Label(root, bg="black")
        self.video_label.pack(padx=6, pady=(0, 6))

        root.bind("<q>", lambda _e: self.close())
        root.bind("<r>", lambda _e: self.reset())
        root.bind("<s>", lambda _e: self.solve_now())
        root.protocol("WM_DELETE_WINDOW", self.close)

        self.update_frame()

    def reset(self):
        self.all_obj_pts.clear()
        self.all_img_pts.clear()
        self.prev_sigs.clear()
        self.status_var.set(f"Reset! Captured: 0 / {self.target_frames}")
        print("Reset all captures.")

    def solve_now(self):
        if len(self.all_obj_pts) < 8:
            self.status_var.set(f"Need at least 8 captures (currently {len(self.all_obj_pts)})")
            return
        self.done = True
        rms = solve_and_save(self.all_obj_pts, self.all_img_pts, self.img_size, self.out_path)
        self.status_var.set(f"DONE! Saved {self.out_path} | RMS = {rms:.4f} px")
        self.root.after(1800, self.close)

    def update_frame(self):
        if self.done:
            return
        ret, frame = self.cap.read()
        if ret:
            now = time.time()
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            self.img_size = gray.shape[::-1]
            vis = frame.copy()

            c_corners, c_ids, m_corners, m_ids = self.detector.detectBoard(gray)
            n_corners = 0 if c_ids is None else len(c_ids)

            if m_ids is not None and len(m_ids) > 0:
                cv2.aruco.drawDetectedMarkers(vis, m_corners, m_ids)
            if c_ids is not None and n_corners > 0:
                cv2.aruco.drawDetectedCornersCharuco(vis, c_corners, c_ids, (0, 255, 0))

            prompt = "Show 7x5 ChArUco board clearly to camera..."
            prompt_color = (0, 165, 255)

            if c_ids is not None and n_corners >= 10:
                sig = board_signature(c_corners)
                if not is_novel_pose(sig, self.prev_sigs):
                    self.steady_since = None
                    prompt = "Move / tilt board to a NEW position or angle"
                    prompt_color = (0, 200, 255)
                else:
                    if self.last_sig is not None and np.linalg.norm(sig - self.last_sig) < 14.0:
                        if self.steady_since is None:
                            self.steady_since = now
                        held = now - self.steady_since
                        prompt = f"Hold steady... {min(100, int(held / 0.55 * 100))}%"
                        prompt_color = (0, 255, 0)

                        if held >= 0.55 and (now - self.last_capture_t) >= 1.2:
                            obj_pts, img_pts = self.board.matchImagePoints(c_corners, c_ids)
                            if len(obj_pts) >= 10:
                                self.all_obj_pts.append(obj_pts)
                                self.all_img_pts.append(img_pts)
                                self.prev_sigs.append(sig)
                                self.last_capture_t = now
                                self.flash_until = now + 0.25
                                self.steady_since = None
                                print(
                                    f"[{len(self.all_obj_pts):2d}/{self.target_frames}] Auto-captured ({len(obj_pts)} corners)\a",
                                    flush=True,
                                )
                    else:
                        self.steady_since = None
                        prompt = "New pose detected — hold still for 0.5s"
                        prompt_color = (0, 255, 255)
                self.last_sig = sig
            else:
                self.last_sig = None
                self.steady_since = None

            if now < self.flash_until:
                cv2.rectangle(vis, (8, 8), (FRAME_W - 8, FRAME_H - 8), (0, 255, 0), 18)

            cv2.putText(vis, prompt, (24, 58), cv2.FONT_HERSHEY_SIMPLEX, 1.2, prompt_color, 3)
            self.status_var.set(f"Captured: {len(self.all_obj_pts)} / {self.target_frames} | Corners: {n_corners} | {prompt}")

            disp = cv2.resize(vis, (DISP_W, DISP_H))
            rgb = cv2.cvtColor(disp, cv2.COLOR_BGR2RGB)
            self._photo = ImageTk.PhotoImage(Image.fromarray(rgb))
            self.video_label.configure(image=self._photo)

            if len(self.all_obj_pts) >= self.target_frames:
                self.solve_now()
                return

        self.root.after(20, self.update_frame)

    def close(self):
        self.done = True
        if self.cap.isOpened():
            self.cap.release()
        self.root.destroy()


def main():
    parser = argparse.ArgumentParser(description="Hands-free ChArUco camera calibration")
    parser.add_argument("--cam", type=int, default=CAM_INDEX)
    parser.add_argument("--out", type=str, default=OUTPUT_PATH)
    parser.add_argument("--target-frames", type=int, default=20)
    args = parser.parse_args()

    root = tk.Tk()
    CharucoCalibApp(root, args.cam, args.out, args.target_frames)
    root.mainloop()


if __name__ == "__main__":
    main()
