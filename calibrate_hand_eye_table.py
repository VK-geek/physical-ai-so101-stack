#!/usr/bin/env python3
"""Table-plane camera-to-robot extrinsic calibration (T_base_cam) using Tkinter + PIL."""

import argparse
import tkinter as tk
from tkinter import ttk
import cv2
import numpy as np
from PIL import Image, ImageTk

from lerobot.robots.so_follower import SO101Follower, SO101FollowerConfig
from so101_kinematics_safe import SO101Kinematics, JOINT_NAMES

CAM_INDEX = 2
FRAME_W = 1920
FRAME_H = 1080
DISP_W = 1120
DISP_H = 630
PORT = "/dev/ttyACM0"
ROBOT_ID = "so101_follower"


def kabsch_rigid_transform(src_pts: np.ndarray, dst_pts: np.ndarray) -> tuple[np.ndarray, float]:
    src_mean = src_pts.mean(axis=0)
    dst_mean = dst_pts.mean(axis=0)
    H = (src_pts - src_mean).T @ (dst_pts - dst_mean)
    U, _, Vt = np.linalg.svd(H)
    R = Vt.T @ U.T
    if np.linalg.det(R) < 0:
        Vt[-1, :] *= -1
        R = Vt.T @ U.T
    t = dst_mean - R @ src_mean
    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = R
    T[:3, 3] = t
    pred = (R @ src_pts.T).T + t
    rmse = float(np.sqrt(np.mean(np.sum((pred - dst_pts) ** 2, axis=1))))
    return T, rmse


def rvec_tvec_to_matrix(rvec: np.ndarray, tvec: np.ndarray) -> np.ndarray:
    R, _ = cv2.Rodrigues(rvec)
    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = R
    T[:3, 3] = tvec.ravel()
    return T


class HandEyeTableApp:
    def __init__(self, root: tk.Tk, args):
        self.root = root
        self.args = args
        self.root.title("SO-101 Camera-to-Robot Extrinsic Calibration (4-Corner Table Touch)")

        intr = np.load(args.intrinsics)
        self.K = intr["K"]
        self.dist = intr["dist"]
        sx, sy = int(intr["squares_x"]), int(intr["squares_y"])
        sq_len, mk_len = float(intr["square_len_m"]), float(intr["marker_len_m"])

        aruco_dict = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_6X6_250)
        self.board = cv2.aruco.CharucoBoard((sx, sy), sq_len, mk_len, aruco_dict)
        self.detector = cv2.aruco.CharucoDetector(self.board)

        all_corners_3d = self.board.getChessboardCorners()
        target_indices = [0, sx - 2, (sx - 1) * (sy - 1) - 1, (sx - 1) * (sy - 2)]
        self.target_board_pts = np.array([all_corners_3d[i] for i in target_indices], dtype=np.float64)

        self.kin = SO101Kinematics()
        self.robot = SO101Follower(SO101FollowerConfig(port=args.port, id=ROBOT_ID, use_degrees=True))
        self.robot.connect(calibrate=False)
        self.robot.bus.disable_torque()

        self.cap = cv2.VideoCapture(args.cam, cv2.CAP_V4L2)
        self.cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, FRAME_W)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_H)
        if not self.cap.isOpened():
            self.robot.disconnect()
            raise RuntimeError(f"Could not open /dev/video{args.cam}")

        self.robot_pts = []
        self.board_rvecs = []
        self.board_tvecs = []
        self.latest_ee = np.zeros(3)
        self.board_locked = False
        self.locked_rvec = None
        self.locked_tvec = None
        self.done = False
        self._photo = None

        bar = ttk.Frame(root, padding=8)
        bar.pack(fill="x")
        self.status_var = tk.StringVar(value="Lay ChArUco flat on table -> click 'Lock Board Pose', then touch #1..#4")
        ttk.Label(bar, textvariable=self.status_var, font=("Monospace", 10, "bold")).pack(side="left")

        btn_bar = ttk.Frame(root, padding=(8, 0, 8, 6))
        btn_bar.pack(fill="x")
        self.btn_lock = ttk.Button(btn_bar, text="1. Lock Board Pose (when arm is clear)", command=self.lock_board)
        self.btn_lock.pack(side="left", padx=4)
        self.btn_touch = ttk.Button(btn_bar, text="2. Record Touch [SPACE]", command=self.record_touch, state="disabled")
        self.btn_touch.pack(side="left", padx=4)
        ttk.Button(btn_bar, text="Reset", command=self.reset).pack(side="right", padx=4)
        ttk.Button(btn_bar, text="Quit", command=self.close).pack(side="right", padx=4)

        self.video_label = tk.Label(root, bg="black")
        self.video_label.pack(padx=6, pady=(0, 6))

        root.bind("<space>", lambda _e: self.record_touch())
        root.bind("<l>", lambda _e: self.lock_board())
        root.bind("<r>", lambda _e: self.reset())
        root.bind("<q>", lambda _e: self.close())
        root.protocol("WM_DELETE_WINDOW", self.close)

        self.update_frame()

    def lock_board(self):
        if len(self.board_rvecs) < 5:
            self.status_var.set("Board not detected cleanly yet — keep arm out of the way!")
            return
        self.locked_rvec = np.mean(self.board_rvecs, axis=0)
        self.locked_tvec = np.mean(self.board_tvecs, axis=0)
        self.board_locked = True
        self.btn_lock.config(text="Board Pose LOCKED ✓", state="disabled")
        self.btn_touch.config(state="normal")
        print("Locked ChArUco board pose (averaged over", len(self.board_rvecs), "frames). Do NOT move the board!")

    def record_touch(self):
        if not self.board_locked or len(self.robot_pts) >= 4:
            return
        self.robot_pts.append(self.latest_ee.copy())
        print(f"Recorded Touch #{len(self.robot_pts)}/4: EE = {np.round(self.latest_ee*1000, 1)} mm")

        if len(self.robot_pts) == 4:
            T_cam_board = rvec_tvec_to_matrix(self.locked_rvec, self.locked_tvec)
            robot_arr = np.array(self.robot_pts, dtype=np.float64)
            T_base_board, fit_rmse = kabsch_rigid_transform(self.target_board_pts, robot_arr)
            T_base_cam = T_base_board @ np.linalg.inv(T_cam_board)
            T_cam_base = np.linalg.inv(T_base_cam)

            print(f"\n4-Corner Rigid Fit RMSE: {fit_rmse * 1000:.2f} mm")
            print("Camera position in Base frame (mm):", np.round(T_base_cam[:3, 3] * 1000, 1))
            print("T_base_cam:\n", np.round(T_base_cam, 4))
            np.savez(
                self.args.out,
                T_base_cam=T_base_cam,
                T_cam_base=T_cam_base,
                T_base_board=T_base_board,
                T_cam_board=T_cam_board,
                fit_rmse_m=fit_rmse,
                board_points=self.target_board_pts,
                robot_points=robot_arr,
            )
            print(f"Saved extrinsics to {self.args.out}")
            self.status_var.set(f"DONE! Saved {self.args.out} | 4-Corner RMSE = {fit_rmse*1000:.2f} mm")
            self.done = True
            self.root.after(2000, self.close)

    def reset(self):
        self.robot_pts.clear()
        self.board_rvecs.clear()
        self.board_tvecs.clear()
        self.board_locked = False
        self.locked_rvec = None
        self.locked_tvec = None
        self.btn_lock.config(text="1. Lock Board Pose (when arm is clear)", state="normal")
        self.btn_touch.config(state="disabled")
        print("Reset.")

    def update_frame(self):
        if self.done:
            return
        ret, frame = self.cap.read()
        if ret:
            vis = frame.copy()
            if not self.board_locked:
                gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                c_corners, c_ids, _, _ = self.detector.detectBoard(gray)
                if c_ids is not None and len(c_ids) >= 8:
                    obj_pts, img_pts = self.board.matchImagePoints(c_corners, c_ids)
                    if len(obj_pts) >= 8:
                        ok, rvec, tvec = cv2.solvePnP(obj_pts, img_pts, self.K, self.dist)
                        if ok:
                            cv2.drawFrameAxes(vis, self.K, self.dist, rvec, tvec, 0.05)
                            self.board_rvecs.append(rvec)
                            self.board_tvecs.append(tvec)
                            if len(self.board_rvecs) > 20:
                                self.board_rvecs.pop(0)
                                self.board_tvecs.pop(0)
            else:
                cv2.drawFrameAxes(vis, self.K, self.dist, self.locked_rvec, self.locked_tvec, 0.05)
                proj, _ = cv2.projectPoints(self.target_board_pts, self.locked_rvec, self.locked_tvec, self.K, self.dist)
                for idx, pt in enumerate(proj.reshape(-1, 2)):
                    u, v = int(round(pt[0])), int(round(pt[1]))
                    if idx < len(self.robot_pts):
                        color, label = (0, 220, 0), f"#{idx+1} OK"
                    elif idx == len(self.robot_pts):
                        color, label = (0, 255, 255), f"TOUCH #{idx+1}"
                    else:
                        color, label = (180, 180, 180), f"#{idx+1}"
                    cv2.circle(vis, (u, v), 14 if idx == len(self.robot_pts) else 9, color, 3)
                    cv2.putText(vis, label, (u + 16, v - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.9, color, 2)

            obs = self.robot.get_observation()
            q_deg = {j: float(obs[f"{j}.pos"]) for j in JOINT_NAMES}
            self.latest_ee, _ = self.kin.fk(q_deg)

            if not self.board_locked:
                self.status_var.set(
                    f"Board frames: {len(self.board_rvecs)}/20 | Move arm clear & click 'Lock Board Pose' | EE=({self.latest_ee[0]*1000:.0f},{self.latest_ee[1]*1000:.0f},{self.latest_ee[2]*1000:.0f})mm"
                )
            else:
                self.status_var.set(
                    f"Touches: {len(self.robot_pts)}/4 | Touch yellow TOUCH #{len(self.robot_pts)+1} with closed gripper -> press SPACE | EE=({self.latest_ee[0]*1000:.1f},{self.latest_ee[1]*1000:.1f},{self.latest_ee[2]*1000:.1f})mm"
                )

            disp = cv2.resize(vis, (DISP_W, DISP_H))
            rgb = cv2.cvtColor(disp, cv2.COLOR_BGR2RGB)
            self._photo = ImageTk.PhotoImage(Image.fromarray(rgb))
            self.video_label.configure(image=self._photo)

        self.root.after(25, self.update_frame)

    def close(self):
        self.done = True
        if self.cap.isOpened():
            self.cap.release()
        try:
            self.robot.disconnect()
        except Exception:
            pass
        self.root.destroy()


def main():
    parser = argparse.ArgumentParser(description="Camera-to-SO101 extrinsic calibration")
    parser.add_argument("--intrinsics", default="camera_intrinsics.npz")
    parser.add_argument("--out", default="camera_extrinsics.npz")
    parser.add_argument("--cam", type=int, default=CAM_INDEX)
    parser.add_argument("--port", default=PORT)
    args = parser.parse_args()

    root = tk.Tk()
    HandEyeTableApp(root, args)
    root.mainloop()


if __name__ == "__main__":
    main()
