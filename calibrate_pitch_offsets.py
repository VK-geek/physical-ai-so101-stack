#!/usr/bin/env python3
"""Solve exact pitch zero-offsets (shoulder_lift, elbow_flex, wrist_flex) from ruler table touches."""

import json
from pathlib import Path
import numpy as np
from lerobot.robots.so_follower import SO101Follower, SO101FollowerConfig
from so101_kinematics_safe import SO101Kinematics, JOINT_NAMES

CALIB_PATH = Path.home() / ".cache/huggingface/lerobot/calibration/robots/so_follower/so101_follower.json"
PORT = "/dev/ttyACM0"
ROBOT_ID = "so101_follower"
BACK_EDGE_X_MM = -22.4   # Back edge of base_so101_v2.stl in base_link frame
TABLE_Z_MM = -2.4        # Table surface Z in base_link frame
PITCH_JOINTS = ["shoulder_lift", "elbow_flex", "wrist_flex"]


def solve_offsets(kin: SO101Kinematics, samples: list[tuple[dict[str, float], np.ndarray]]) -> tuple[np.ndarray, float]:
    """Gauss-Newton solver for [d_lift, d_elbow, d_wrist] in degrees."""
    delta = np.zeros(3, dtype=np.float64)

    def residual(d: np.ndarray) -> np.ndarray:
        errs = []
        for q_deg, target_m in samples:
            qt = dict(q_deg)
            for idx, j in enumerate(PITCH_JOINTS):
                qt[j] += d[idx]
            ee_m, _ = kin.fk(qt)
            errs.append(ee_m - target_m)
        return np.concatenate(errs)

    for _ in range(30):
        r0 = residual(delta)
        J = np.zeros((len(r0), 3), dtype=np.float64)
        eps = 1e-3
        for col in range(3):
            dp = delta.copy()
            dp[col] += eps
            J[:, col] = (residual(dp) - r0) / eps
        step, *_ = np.linalg.lstsq(J, -r0, rcond=1e-4)
        step = np.clip(step, -5.0, 5.0)
        delta += step
        if np.linalg.norm(step) < 1e-4:
            break

    rmse_mm = float(np.sqrt(np.mean(residual(delta).reshape(-1, 3) ** 2) * 3.0) * 1000.0)
    return delta, rmse_mm


def main():
    kin = SO101Kinematics()
    robot = SO101Follower(SO101FollowerConfig(port=PORT, id=ROBOT_ID, use_degrees=True))
    robot.connect(calibrate=False)
    robot.bus.disable_torque()

    print("Touch the gripper tip to 3 ruler marks on the table (measured from the BACK edge of the baseplate).")
    print("Suggested distances along centerline (Y=0): 15.0 cm, 20.0 cm, 25.0 cm (or any 3 distinct cm values).\n")

    samples = []
    try:
        for i in range(1, 4):
            dist_cm = float(input(f"Touch #{i} - Place gripper tip at mark, enter distance from back edge (cm, e.g. 20): "))
            y_cm_str = input(f"Touch #{i} - Lateral offset left(+)/right(-) from center (cm, default 0): ").strip()
            y_cm = float(y_cm_str) if y_cm_str else 0.0

            obs = robot.get_observation()
            q_deg = {j: float(obs[f"{j}.pos"]) for j in JOINT_NAMES}
            target_m = np.array([
                (BACK_EDGE_X_MM + dist_cm * 10.0) / 1000.0,
                (y_cm * 10.0) / 1000.0,
                TABLE_Z_MM / 1000.0,
            ])
            ee_before, _ = kin.fk(q_deg)
            print(f"  Before: FK=({ee_before[0]*1000:.1f}, {ee_before[1]*1000:.1f}, {ee_before[2]*1000:.1f}) mm | Target=({target_m[0]*1000:.1f}, {target_m[1]*1000:.1f}, {target_m[2]*1000:.1f}) mm")
            samples.append((q_deg, target_m))

        delta_deg, rmse_mm = solve_offsets(kin, samples)
        print("\nSolved pitch zero-offsets:")
        for j, d in zip(PITCH_JOINTS, delta_deg):
            print(f"  {j:14s}: {d:+6.2f}°")
        print(f"Post-fit 3D RMSE: {rmse_mm:.2f} mm")

        ans = input("\nApply these offsets to so101_follower.json and motors? [y/N]: ").strip().lower()
        if ans == "y":
            calib = json.loads(CALIB_PATH.read_text())
            backup = CALIB_PATH.with_suffix(".json.bak_pitch")
            backup.write_text(CALIB_PATH.read_text())

            for j, d in zip(PITCH_JOINTS, delta_deg):
                # To shift reported deg by +d, decrease Present_Position by +d ticks -> increase homing_offset by -d ticks?
                # Wait: deg = (Present_Position - mid) * 360 / 4095, Present_Position = raw - homing_offset
                # We want NEW_deg = OLD_deg + d  =>  NEW_Present_Position = OLD_Present_Position + d_ticks
                # => raw - NEW_homing_offset = raw - OLD_homing_offset + d_ticks
                # => NEW_homing_offset = OLD_homing_offset - d_ticks
                d_ticks = int(round(d * 4095.0 / 360.0))
                old_off = int(calib[j]["homing_offset"])
                new_off = ((old_off - d_ticks + 2048) % 4096) - 2048
                calib[j]["homing_offset"] = new_off
                robot.calibration[j].homing_offset = new_off

            CALIB_PATH.write_text(json.dumps(calib, indent=4) + "\n")
            robot.bus.write_calibration(robot.calibration)
            print(f"Applied & saved to {CALIB_PATH} (backup: {backup})")

            obs = robot.get_observation()
            q_new = {j: float(obs[f"{j}.pos"]) for j in JOINT_NAMES}
            ee_after, _ = kin.fk(q_new)
            print(f"Live FK now: X={ee_after[0]*1000:.1f}, Y={ee_after[1]*1000:.1f}, Z={ee_after[2]*1000:.1f} mm")
    finally:
        robot.disconnect()


if __name__ == "__main__":
    main()
