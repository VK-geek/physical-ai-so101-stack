#!/usr/bin/env python3
"""SO-101 Pro Controller: 4-DoF orientation-aware Pinocchio IK + minimum-jerk trajectories + safety gate."""

import threading
import time
import tkinter as tk
from tkinter import ttk, messagebox
import numpy as np
import pinocchio as pin

from lerobot.robots.so_follower import SO101Follower, SO101FollowerConfig
from so101_kinematics_safe import (
    SO101Kinematics,
    JOINT_NAMES,
    MIN_TIP_Z,
    WRIST_ROLL_LIMIT_DEG,
)

PORT = "/dev/ttyACM0"
ROBOT_ID = "so101_follower"
CONTROL_HZ = 50.0
LOAD_CUTOFF_PCT = 75.0


class ProIKSolver:
    """Clamped multi-seed 4-DoF Pinocchio IK with optional gripper pitch control."""

    def __init__(self, kin: SO101Kinematics):
        self.kin = kin
        self.active_cols = [kin.joint_q_idx[n] for n in JOINT_NAMES[:4]]
        self.limits_rad = kin._active_joint_limits_rad()

    def _solve_once(
        self,
        target_xyz: np.ndarray,
        q_seed_deg: dict[str, float],
        pitch_deg: float | None,
        max_iters: int = 180,
        tol_m: float = 1e-3,
    ) -> tuple[bool, dict[str, float], float, str]:
        q = self.kin.deg_to_q(q_seed_deg)
        damping = 1.5e-2
        pitch_rad = np.deg2rad(pitch_deg) if pitch_deg is not None else None
        pitch_weight = 0.08  # meters per radian weighting for smooth 4-DoF balance

        for _ in range(max_iters):
            pin.forwardKinematics(self.kin.model, self.kin.data, q)
            pin.updateFramePlacements(self.kin.model, self.kin.data)
            ee_pos = self.kin.data.oMf[self.kin.ee_fid].translation
            pos_err = target_xyz - ee_pos

            J_full = pin.computeFrameJacobian(
                self.kin.model,
                self.kin.data,
                q,
                self.kin.ee_fid,
                pin.ReferenceFrame.LOCAL_WORLD_ALIGNED,
            )
            J_pos = J_full[:3, self.active_cols]

            if pitch_rad is not None:
                # Total planar pitch = shoulder_lift + elbow_flex + wrist_flex
                curr_pitch = q[self.active_cols[1]] + q[self.active_cols[2]] + q[self.active_cols[3]]
                p_err = pitch_rad - curr_pitch
                if np.linalg.norm(pos_err) < tol_m and abs(p_err) < np.deg2rad(1.5):
                    break
                err_vec = np.concatenate([pos_err, [pitch_weight * p_err]])
                J_pitch = np.array([[0.0, pitch_weight, pitch_weight, pitch_weight]])
                J = np.vstack([J_pos, J_pitch])  # 4x4
                dq = J.T @ np.linalg.solve(J @ J.T + (damping**2) * np.eye(4), err_vec)
            else:
                if np.linalg.norm(pos_err) < tol_m:
                    break
                dq = J_pos.T @ np.linalg.solve(J_pos @ J_pos.T + (damping**2) * np.eye(3), pos_err)

            for col, step, (lo, hi) in zip(self.active_cols, dq, self.limits_rad):
                q[col] = float(np.clip(q[col] + 0.5 * step, lo, hi))

        q_out = self.kin.q_to_deg(q)
        q_out["wrist_roll"] = q_seed_deg.get("wrist_roll", 0.0)
        q_out["gripper"] = q_seed_deg.get("gripper", 0.0)

        ee_final, _ = self.kin.fk(q_out)
        err_mm = float(np.linalg.norm(target_xyz - ee_final) * 1000.0)
        if err_mm > 5.0:
            return False, q_out, err_mm, f"Unreachable ({err_mm:.1f} mm residual)"

        safe, msg = self.kin.check_safety(q_out, q_current_deg=None)
        if not safe:
            return False, q_out, err_mm, msg

        return True, q_out, err_mm, f"OK ({err_mm:.2f} mm)"

    def solve(
        self,
        target_xyz: np.ndarray,
        q_current_deg: dict[str, float],
        pitch_deg: float | None = 90.0,
    ) -> tuple[bool, dict[str, float], str]:
        pan_guess = float(np.clip(np.rad2deg(np.arctan2(-target_xyz[1], max(target_xyz[0] - 0.0388, 1e-3))), -95, 95))
        base_extras = {
            "wrist_roll": q_current_deg.get("wrist_roll", 0.0),
            "gripper": q_current_deg.get("gripper", 0.0),
        }
        seeds = [
            q_current_deg,
            {"shoulder_pan": pan_guess, "shoulder_lift": -10.0, "elbow_flex": 50.0, "wrist_flex": 50.0, **base_extras},
            {"shoulder_pan": pan_guess, "shoulder_lift": 15.0, "elbow_flex": 25.0, "wrist_flex": 50.0, **base_extras},
            {"shoulder_pan": pan_guess, "shoulder_lift": -45.0, "elbow_flex": 80.0, "wrist_flex": 55.0, **base_extras},
        ]

        best = None
        # Try requested pitch first, then fallback to free orientation if pitch-constrained is unreachable
        modes = [pitch_deg, None] if pitch_deg is not None else [None]
        for p_mode in modes:
            for seed in seeds:
                ok, q_sol, err_mm, msg = self._solve_once(target_xyz, seed, p_mode)
                if ok:
                    note = "" if p_mode == pitch_deg else " [auto-relaxed pitch]"
                    return True, q_sol, f"Converged ({err_mm:.2f} mm){note}"
                if best is None or err_mm < best[2]:
                    best = (ok, q_sol, err_mm, msg)
        return False, best[1], best[3]


class SO101ProGUI:
    def __init__(self, root: tk.Tk):
        self.root = root
        self.root.title("SO-101 Pro Controller — 4-DoF Pinocchio IK & Smooth Trajectories")
        self.root.geometry("980x740")
        self.root.minsize(920, 680)

        self.kin = SO101Kinematics()
        self.ik = ProIKSolver(self.kin)
        self.robot: SO101Follower | None = None
        self.connected = False
        self.torque_enabled = False
        self.estop = False
        self.moving = False

        self.current_deg = {j: 0.0 for j in JOINT_NAMES}

        # Tk Variables
        self.port_var = tk.StringVar(value=PORT)
        self.status_var = tk.StringVar(value="Disconnected — click Connect to start")
        self.ee_var = tk.StringVar(value="EE Tip (mm):  X= ---.-   Y= ---.-   Z= ---.-   | Pitch= ---.-°")
        self.wrist_var = tk.StringVar(value="Wrist  (mm):  X= ---.-   Y= ---.-   Z= ---.-")
        self.gate_var = tk.StringVar(value="Safety Gate: READY")

        self.tx_var = tk.StringVar(value="227.6")
        self.ty_var = tk.StringVar(value="0.0")
        self.tz_var = tk.StringVar(value="35.0")
        self.pitch_mode_var = tk.StringVar(value="Top-Down (90°)")
        self.duration_var = tk.DoubleVar(value=1.5)
        self.arc_lift_var = tk.BooleanVar(value=True)

        self.slider_vars = {j: tk.DoubleVar(value=0.0) for j in JOINT_NAMES}
        self.readout_vars = {j: tk.StringVar(value="   0.0° | L:  0% | --°C") for j in JOINT_NAMES}

        self._build_ui()
        self.root.bind("<space>", lambda _e: self.emergency_stop())
        self.root.protocol("WM_DELETE_WINDOW", self._on_close)

    def _build_ui(self):
        # Top bar
        top = ttk.Frame(self.root, padding=10)
        top.pack(fill="x")
        ttk.Label(top, text="Port:").pack(side="left")
        ttk.Entry(top, textvariable=self.port_var, width=14).pack(side="left", padx=5)
        self.btn_connect = ttk.Button(top, text="Connect", command=self.toggle_connect)
        self.btn_connect.pack(side="left", padx=4)
        self.btn_torque = ttk.Button(top, text="Torque: OFF", command=self.toggle_torque, state="disabled")
        self.btn_torque.pack(side="left", padx=4)

        tk.Button(
            top,
            text="EMERGENCY STOP [SPACE]",
            bg="#c62828",
            fg="white",
            font=("TkDefaultFont", 10, "bold"),
            padx=12,
            command=self.emergency_stop,
        ).pack(side="right")

        ttk.Label(self.root, textvariable=self.status_var, padding=(12, 0)).pack(fill="x")

        # Telemetry & FK frame
        fk_box = ttk.LabelFrame(self.root, text="Live Forward Kinematics (Base Frame)", padding=10)
        fk_box.pack(fill="x", padx=12, pady=6)
        ttk.Label(fk_box, textvariable=self.ee_var, font=("Monospace", 11, "bold")).pack(anchor="w")
        ttk.Label(fk_box, textvariable=self.wrist_var, font=("Monospace", 10)).pack(anchor="w")
        ttk.Label(fk_box, textvariable=self.gate_var, foreground="#1565c0").pack(anchor="w", pady=(4, 0))

        # Quick Presets
        preset_box = ttk.LabelFrame(self.root, text="Quick Presets (Smooth Minimum-Jerk)", padding=10)
        preset_box.pack(fill="x", padx=12, pady=6)
        presets = [
            ("Ready Pose", self.go_ready_pose),
            ("Zero (0°)", lambda: self.move_joints_smooth({j: 0.0 for j in JOINT_NAMES})),
            ("20 cm Hover (177.6, 0, 35)", lambda: self.quick_xyz(177.6, 0.0, 35.0)),
            ("25 cm Hover (227.6, 0, 35)", lambda: self.quick_xyz(227.6, 0.0, 35.0)),
            ("30 cm Hover (277.6, 0, 35)", lambda: self.quick_xyz(277.6, 0.0, 35.0)),
        ]
        for label, fn in presets:
            ttk.Button(preset_box, text=label, command=fn).pack(side="left", padx=4)

        # 4-DoF Cartesian IK
        ik_box = ttk.LabelFrame(self.root, text="4-DoF Cartesian IK (Base Frame, mm)", padding=10)
        ik_box.pack(fill="x", padx=12, pady=6)

        row1 = ttk.Frame(ik_box)
        row1.pack(fill="x", pady=2)
        for lbl, var in [("X (mm):", self.tx_var), ("Y (mm):", self.ty_var), ("Z (mm):", self.tz_var)]:
            ttk.Label(row1, text=lbl).pack(side="left")
            ttk.Entry(row1, textvariable=var, width=8).pack(side="left", padx=(2, 10))

        ttk.Label(row1, text="Approach:").pack(side="left")
        ttk.Combobox(
            row1,
            textvariable=self.pitch_mode_var,
            values=["Top-Down (90°)", "Angled (60°)", "Forward (0°)", "Free (3-DoF)"],
            state="readonly",
            width=16,
        ).pack(side="left", padx=(4, 10))

        ttk.Checkbutton(row1, text="Safe Arc Lift", variable=self.arc_lift_var).pack(side="left")

        row2 = ttk.Frame(ik_box)
        row2.pack(fill="x", pady=(8, 0))
        ttk.Label(row2, text="Move Duration (s):").pack(side="left")
        ttk.Scale(row2, from_=0.6, to=4.0, variable=self.duration_var, length=160).pack(side="left", padx=6)
        ttk.Button(row2, text="Preview IK (Dry Run)", command=lambda: self.run_ik(execute=False)).pack(side="left", padx=6)
        ttk.Button(row2, text="Solve & Move (Smooth IK)", command=lambda: self.run_ik(execute=True)).pack(side="left", padx=4)

        # Joint sliders + Gripper buttons
        j_box = ttk.LabelFrame(self.root, text="Direct Joint Control & Gripper", padding=10)
        j_box.pack(fill="both", expand=True, padx=12, pady=6)

        for idx, name in enumerate(JOINT_NAMES):
            lo, hi = (0.0, 100.0) if name == "gripper" else (-120.0, 120.0)
            if name == "wrist_roll":
                lo, hi = -WRIST_ROLL_LIMIT_DEG, WRIST_ROLL_LIMIT_DEG
            ttk.Label(j_box, text=name, width=14).grid(row=idx, column=0, sticky="w", pady=4)
            ttk.Scale(j_box, from_=lo, to=hi, variable=self.slider_vars[name], length=380).grid(row=idx, column=1, padx=8)
            ttk.Label(j_box, textvariable=self.readout_vars[name], font=("Monospace", 10), width=30).grid(row=idx, column=2, sticky="w")

        ctrl_row = ttk.Frame(j_box)
        ctrl_row.grid(row=len(JOINT_NAMES), column=0, columnspan=3, sticky="w", pady=(10, 0))
        ttk.Button(ctrl_row, text="Move to Sliders", command=self.send_sliders).pack(side="left", padx=4)
        ttk.Button(ctrl_row, text="Sync Sliders", command=self.sync_sliders).pack(side="left", padx=4)
        ttk.Separator(ctrl_row, orient="vertical").pack(side="left", fill="y", padx=10)
        ttk.Button(ctrl_row, text="Gripper Close (0%)", command=lambda: self.set_gripper(0.0)).pack(side="left", padx=4)
        ttk.Button(ctrl_row, text="Gripper Half (50%)", command=lambda: self.set_gripper(50.0)).pack(side="left", padx=4)
        ttk.Button(ctrl_row, text="Gripper Open (95%)", command=lambda: self.set_gripper(95.0)).pack(side="left", padx=4)

    # ---------- Robot I/O ----------
    def toggle_connect(self):
        if not self.connected:
            try:
                cfg = SO101FollowerConfig(port=self.port_var.get().strip(), id=ROBOT_ID, use_degrees=True)
                self.robot = SO101Follower(cfg)
                self.robot.connect(calibrate=False)
                self.robot.bus.disable_torque()
                self.connected = True
                self.torque_enabled = False
                self.estop = False
                self.btn_connect.config(text="Disconnect")
                self.btn_torque.config(text="Torque: OFF", state="normal")
                self._read_once()
                self.sync_sliders()
                self.status_var.set(f"Connected to {ROBOT_ID} on {cfg.port} (Torque OFF)")
                self._poll()
            except Exception as e:
                messagebox.showerror("Connection Error", str(e))
        else:
            self._disconnect()

    def _disconnect(self):
        self.connected = False
        if self.robot is not None:
            try:
                self.robot.disconnect()
            except Exception:
                pass
            self.robot = None
        self.torque_enabled = False
        self.btn_connect.config(text="Connect")
        self.btn_torque.config(text="Torque: OFF", state="disabled")
        self.status_var.set("Disconnected")

    def toggle_torque(self):
        if not self.connected or self.robot is None:
            return
        if self.torque_enabled:
            self.robot.bus.disable_torque()
            self.torque_enabled = False
            self.btn_torque.config(text="Torque: OFF")
        else:
            self.estop = False
            self.sync_sliders()
            self.robot.bus.enable_torque()
            self.torque_enabled = True
            self.btn_torque.config(text="Torque: ON")

    def emergency_stop(self):
        self.estop = True
        self.gate_var.set("Safety Gate: EMERGENCY STOP — Torque Disabled")
        if self.connected and self.robot is not None:
            try:
                self.robot.bus.disable_torque()
            except Exception:
                pass
        self.torque_enabled = False
        self.btn_torque.config(text="Torque: OFF")

    def _read_once(self):
        if not self.connected or self.robot is None:
            return
        obs = self.robot.get_observation()
        for j in JOINT_NAMES:
            self.current_deg[j] = float(obs[f"{j}.pos"])
            unit = "%" if j == "gripper" else "°"
            try:
                load = abs(float(self.robot.bus.read("Present_Load", j))) * 0.1
                temp = float(self.robot.bus.read("Present_Temperature", j))
                self.readout_vars[j].set(f"{self.current_deg[j]:6.1f}{unit} | L:{load:4.1f}% | {temp:2.0f}°C")
                if load > LOAD_CUTOFF_PCT and self.torque_enabled:
                    self.emergency_stop()
            except Exception:
                self.readout_vars[j].set(f"{self.current_deg[j]:6.1f}{unit} | L:  -- | --°C")

        ee, wr = self.kin.fk(self.current_deg)
        pitch = self.current_deg["shoulder_lift"] + self.current_deg["elbow_flex"] + self.current_deg["wrist_flex"]
        self.ee_var.set(
            f"EE Tip (mm):  X={ee[0]*1000:6.1f}   Y={ee[1]*1000:6.1f}   Z={ee[2]*1000:6.1f}   | Pitch={pitch:5.1f}°"
        )
        self.wrist_var.set(f"Wrist  (mm):  X={wr[0]*1000:6.1f}   Y={wr[1]*1000:6.1f}   Z={wr[2]*1000:6.1f}")

    def _poll(self):
        if not self.connected:
            return
        if not self.moving:
            try:
                self._read_once()
            except Exception:
                pass
        self.root.after(120, self._poll)

    def sync_sliders(self):
        for j in JOINT_NAMES:
            self.slider_vars[j].set(round(self.current_deg[j], 1))

    # ---------- Smooth Minimum-Jerk Execution ----------
    def _selected_pitch(self) -> float | None:
        m = self.pitch_mode_var.get()
        if "90" in m:
            return 90.0
        if "60" in m:
            return 60.0
        if "0" in m and "3-DoF" not in m:
            return 0.0
        return None

    def quick_xyz(self, x: float, y: float, z: float):
        self.tx_var.set(f"{x:.1f}")
        self.ty_var.set(f"{y:.1f}")
        self.tz_var.set(f"{z:.1f}")
        self.run_ik(execute=True)

    def go_ready_pose(self):
        ready = {
            "shoulder_pan": 0.0,
            "shoulder_lift": -20.0,
            "elbow_flex": 45.0,
            "wrist_flex": 65.0,
            "wrist_roll": 0.0,
            "gripper": self.current_deg.get("gripper", 0.0),
        }
        self.move_joints_smooth(ready)

    def set_gripper(self, pct: float):
        tgt = dict(self.current_deg)
        tgt["gripper"] = pct
        self.slider_vars["gripper"].set(pct)
        self.move_joints_smooth(tgt, duration_override=0.6)

    def send_sliders(self):
        tgt = {j: float(self.slider_vars[j].get()) for j in JOINT_NAMES}
        self.move_joints_smooth(tgt)

    def run_ik(self, execute: bool):
        try:
            tgt_xyz = np.array([float(self.tx_var.get()), float(self.ty_var.get()), float(self.tz_var.get())]) / 1000.0
        except ValueError:
            messagebox.showerror("Input Error", "Enter numeric X, Y, Z in mm.")
            return

        pitch = self._selected_pitch()
        ok, q_sol, msg = self.ik.solve(tgt_xyz, self.current_deg, pitch_deg=pitch)
        if not ok:
            self.gate_var.set(f"IK Blocked: {msg}")
            messagebox.showwarning("IK Blocked", msg)
            return

        ee, _ = self.kin.fk(q_sol)
        self.gate_var.set(f"IK {msg} -> FK ({ee[0]*1000:.1f}, {ee[1]*1000:.1f}, {ee[2]*1000:.1f}) mm")
        for j in JOINT_NAMES:
            self.slider_vars[j].set(round(q_sol[j], 1))

        if not execute:
            return

        # Optional safe arc lift if starting low or moving laterally near the table
        waypoints = []
        curr_ee, _ = self.kin.fk(self.current_deg)
        if self.arc_lift_var.get() and (curr_ee[2] < 0.06 or tgt_xyz[2] < 0.06):
            mid_xyz = 0.5 * (curr_ee + tgt_xyz)
            mid_xyz[2] = max(curr_ee[2], tgt_xyz[2], 0.085)
            ok_mid, q_mid, _ = self.ik.solve(mid_xyz, self.current_deg, pitch_deg=pitch)
            if ok_mid:
                waypoints.append(q_mid)
        waypoints.append(q_sol)
        self.move_waypoints_smooth(waypoints)

    def move_joints_smooth(self, target_deg: dict[str, float], duration_override: float | None = None):
        self.move_waypoints_smooth([target_deg], duration_override=duration_override)

    def move_waypoints_smooth(self, waypoints: list[dict[str, float]], duration_override: float | None = None):
        if not self.connected or self.robot is None:
            messagebox.showwarning("Not Connected", "Connect to the arm first.")
            return
        if not self.torque_enabled:
            messagebox.showwarning("Torque OFF", "Enable Torque before moving.")
            return
        if self.moving:
            return

        dur = duration_override if duration_override is not None else float(self.duration_var.get())

        def worker():
            self.moving = True
            try:
                seg_dur = max(0.4, dur / len(waypoints))
                steps = max(10, int(seg_dur * CONTROL_HZ))
                start = dict(self.current_deg)

                for wp_idx, goal in enumerate(waypoints):
                    prev = dict(start)
                    for i in range(1, steps + 1):
                        if self.estop or not self.connected:
                            return
                        t = i / steps
                        # Minimum-jerk 5th-order smoothstep
                        s = 10 * t**3 - 15 * t**4 + 6 * t**5
                        cmd = {j: start[j] + s * (goal[j] - start[j]) for j in JOINT_NAMES}

                        safe, smsg = self.kin.check_safety(cmd, q_current_deg=prev)
                        if not safe:
                            self.root.after(0, lambda m=smsg: self.gate_var.set(f"Blocked: {m}"))
                            return

                        self.robot.send_action({f"{j}.pos": cmd[j] for j in JOINT_NAMES})
                        prev = cmd
                        self.current_deg = cmd
                        time.sleep(1.0 / CONTROL_HZ)
                    start = dict(goal)

                self.root.after(0, self._read_once)
                self.root.after(0, lambda: self.gate_var.set("Safety Gate: Move Complete (OK)"))
            finally:
                self.moving = False

        threading.Thread(target=worker, daemon=True).start()

    def _on_close(self):
        self._disconnect()
        self.root.destroy()


if __name__ == "__main__":
    root = tk.Tk()
    SO101ProGUI(root)
    root.mainloop()
