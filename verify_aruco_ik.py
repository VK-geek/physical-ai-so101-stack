#!/usr/bin/env python3
"""Verify intrinsics + extrinsics + 4-DoF IK using the printed 80 mm ArUco ID 0 (Tkinter + PIL)."""

import argparse
import threading
import time
import tkinter as tk
from tkinter import ttk
import cv2
import numpy as np
from PIL import Image, ImageTk

from lerobot.robots.so_follower import SO101Follower, SO101FollowerConfig
from so101_kinematics_safe import SO101Kinematics, JOINT_NAMES
from so101_pro_controller import ProIKSolver

CAM_INDEX = 2
FRAME_W = 1920
FRAME_H = 1080
DISP_W = 1120
DISP_H = 630
PORT = "/dev/ttyACM0"
ROBOT_ID = "so101_follower"
MARKER_SIZE_M = 0.077  # Measured 77 mm ArUco ID 0 (DICT_4X4_50)


class VerifyArucoApp:
    def __init__(self, root: tk.Tk, args):
        self.root = root
        self.args = args
        self.root.title("SO-101 End-to-End Verification — 80 mm ArUco ID 0 -> 4-DoF Top-Down IK")

        intr = np.load(args.intrinsics)
        self.K, self.dist = intr["K"], intr["dist"]
        extr = np.load(args.extrinsics)
        self.T_base_cam = extr["T_base_cam"]

        aruco_dict = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
        self.detector = cv2.aruco.ArucoDetector(aruco_dict, cv2.aruco.DetectorParameters())
        half = MARKER_SIZE_M / 2.0
        self.obj_pts = np.array(
            [[-half, half, 0], [half, half, 0], [half, -half, 0], [-half, -half, 0]],
            dtype=np.float64,
        )

        self.kin = SO101Kinematics()
        self.ik = ProIKSolver(self.kin)
        self.robot = SO101Follower(
            SO101FollowerConfig(port=args.port, id=ROBOT_ID, use_degrees=True, disable_torque_on_disconnect=False)
        )
        self.robot.connect(calibrate=False)
        self.robot.bus.enable_torque()

        self.cap = cv2.VideoCapture(args.cam, cv2.CAP_V4L2)
        self.cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, FRAME_W)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_H)
        if not self.cap.isOpened():
            self.robot.disconnect()
            raise RuntimeError(f"Could not open /dev/video{args.cam}")

        self.latest_base_xyz = None
        self.moving = False
        self.estop = False
        self.done = False
        self._photo = None

        bar = ttk.Frame(root, padding=8)
        bar.pack(fill="x")
        self.status_var = tk.StringVar(value="Place 80 mm ArUco ID 0 on the table...")
        ttk.Label(bar, textvariable=self.status_var, font=("Monospace", 10, "bold")).pack(side="left")

        btn_bar = ttk.Frame(root, padding=(8, 0, 8, 6))
        btn_bar.pack(fill="x")
        ttk.Button(btn_bar, text=f"Hover {args.hover_mm:.0f}mm Above ArUco ID 0 [g]", command=self.go_hover).pack(side="left", padx=4)
        tk.Button(btn_bar, text="E-STOP [SPACE]", bg="#c62828", fg="white", font=("TkDefaultFont", 9, "bold"), command=self.emergency_stop).pack(side="right", padx=4)
        ttk.Button(btn_bar, text="Quit [q]", command=self.close).pack(side="right", padx=4)

        self.video_label = tk.Label(root, bg="black")
        self.video_label.pack(padx=6, pady=(0, 6))

        root.bind("<g>", lambda _e: self.go_hover())
        root.bind("<space>", lambda _e: self.emergency_stop())
        root.bind("<q>", lambda _e: self.close())
        root.protocol("WM_DELETE_WINDOW", self.close)

        self.update_frame()

    def emergency_stop(self):
        self.estop = True
        try:
            self.robot.bus.disable_torque()
        except Exception:
            pass
        self.status_var.set("EMERGENCY STOP — Torque Disabled")

    def go_hover(self):
        if self.moving or self.latest_base_xyz is None:
            return
        self.estop = False
        self.robot.bus.enable_torque()
        target_xyz = self.latest_base_xyz.copy()
        target_xyz[2] = max(0.035, target_xyz[2] + self.args.hover_mm / 1000.0)

        def worker():
            self.moving = True
            try:
                obs = self.robot.get_observation()
                curr = {j: float(obs[f"{j}.pos"]) for j in JOINT_NAMES}
                ok, q_sol, msg = self.ik.solve(target_xyz, curr, pitch_deg=90.0)
                print(f"IK to {np.round(target_xyz*1000, 1)} mm -> {ok} ({msg})")
                if not ok:
                    self.root.after(0, lambda: self.status_var.set(f"IK Blocked: {msg}"))
                    return
                q_sol["gripper"] = 0.0

                # Safe arc lift waypoint
                curr_ee, _ = self.kin.fk(curr)
                mid_xyz = 0.5 * (curr_ee + target_xyz)
                mid_xyz[2] = max(curr_ee[2], target_xyz[2], 0.095)
                ok_m, q_mid, _ = self.ik.solve(mid_xyz, curr, pitch_deg=90.0)
                waypoints = ([dict(q_mid, gripper=0.0)] if ok_m else []) + [q_sol]

                start = dict(curr)
                for goal in waypoints:
                    steps = 60
                    prev = dict(start)
                    for i in range(1, steps + 1):
                        if self.estop or self.done:
                            return
                        t = i / steps
                        s = 10 * t**3 - 15 * t**4 + 6 * t**5
                        cmd = {j: start[j] + s * (goal[j] - start[j]) for j in JOINT_NAMES}
                        safe, smsg = self.kin.check_safety(cmd, prev)
                        if not safe:
                            print("Safety block:", smsg)
                            return
                        self.robot.send_action({f"{j}.pos": cmd[j] for j in JOINT_NAMES})
                        prev = cmd
                        time.sleep(0.02)
                    start = dict(goal)

                obs_end = self.robot.get_observation()
                q_end = {j: float(obs_end[f"{j}.pos"]) for j in JOINT_NAMES}
                ee_end, _ = self.kin.fk(q_end)
                print(f"Arrived! Actual FK: {np.round(ee_end*1000, 1)} mm")
            finally:
                self.moving = False

        threading.Thread(target=worker, daemon=True).start()

    def update_frame(self):
        if self.done:
            return
        ret, frame = self.cap.read()
        if ret:
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            vis = frame.copy()
            corners, ids, _ = self.detector.detectMarkers(gray)
            self.latest_base_xyz = None

            if ids is not None and 0 in ids.ravel():
                idx = int(np.where(ids.ravel() == 0)[0][0])
                cv2.aruco.drawDetectedMarkers(vis, [corners[idx]], np.array([[0]]))
                ok, rvec, tvec = cv2.solvePnP(self.obj_pts, corners[idx].reshape(4, 2), self.K, self.dist)
                if ok:
                    cv2.drawFrameAxes(vis, self.K, self.dist, rvec, tvec, 0.05)
                    p_cam = np.array([tvec[0, 0], tvec[1, 0], tvec[2, 0], 1.0])
                    self.latest_base_xyz = (self.T_base_cam @ p_cam)[:3]
                    txt = f"ArUco ID 0 in Base (mm): X={self.latest_base_xyz[0]*1000:.1f}  Y={self.latest_base_xyz[1]*1000:.1f}  Z={self.latest_base_xyz[2]*1000:.1f}"
                    cv2.putText(vis, txt, (24, 52), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 0), 2)
                    if not self.moving:
                        self.status_var.set(txt + "  | Press 'g' to hover!")
            else:
                if not self.moving:
                    self.status_var.set("Place 80 mm ArUco ID 0 (DICT_4X4_50) flat on the table...")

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
    parser = argparse.ArgumentParser(description="Verify 80mm ArUco ID 0 -> 4-DoF IK hover")
    parser.add_argument("--intrinsics", default="camera_intrinsics.npz")
    parser.add_argument("--extrinsics", default="camera_extrinsics.npz")
    parser.add_argument("--cam", type=int, default=CAM_INDEX)
    parser.add_argument("--port", default=PORT)
    parser.add_argument("--hover-mm", type=float, default=45.0)
    args = parser.parse_args()

    root = tk.Tk()
    VerifyArucoApp(root, args)
    root.mainloop()


if __name__ == "__main__":
    main()
