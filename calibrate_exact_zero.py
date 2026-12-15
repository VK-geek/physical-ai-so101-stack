#!/usr/bin/env python3
"""Exact hard-stop calibration for SO-101 so 2048 ticks == exact URDF 0° on all joints."""

import json
import select
import sys
import time
from pathlib import Path
from lerobot.robots.so_follower import SO101Follower, SO101FollowerConfig

CALIB_PATH = Path.home() / ".cache/huggingface/lerobot/calibration/robots/so_follower/so101_follower.json"
PORT = "/dev/ttyACM0"
ROBOT_ID = "so101_follower"
ARM_JOINTS = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll"]


def main():
    cfg = SO101FollowerConfig(port=PORT, id=ROBOT_ID, use_degrees=True)
    robot = SO101Follower(cfg)
    robot.connect(calibrate=False)
    robot.bus.disable_torque()

    # Clear homing offsets temporarily so we read pure raw encoder ticks (0..4095)
    # Actually, simpler: read current normalized-off Present_Position with current homing_offset,
    # then adjust homing_offset by (mid - 2048) so the new midpoint lands at exactly 2048!
    calib = json.loads(CALIB_PATH.read_text())

    print("=" * 68)
    print("SO-101 EXACT HARD-STOP CALIBRATION (Torque is OFF)")
    print("Gently move ALL 6 joints from one mechanical stop to the other:")
    print("  - shoulder_pan, shoulder_lift, elbow_flex, wrist_flex")
    print("  - wrist_roll (gently hit BOTH mechanical stops)")
    print("  - gripper (press jaws fully CLOSED, then fully OPEN)")
    print("Press ENTER when finished.")
    print("=" * 68)

    all_joints = ARM_JOINTS + ["gripper"]
    prev_raw = {j: int(robot.bus.read("Present_Position", j, normalize=False)) for j in all_joints}
    unwrapped = dict(prev_raw)
    mins = dict(unwrapped)
    maxs = dict(unwrapped)

    try:
        while True:
            for j in all_joints:
                raw = int(robot.bus.read("Present_Position", j, normalize=False))
                delta = ((raw - prev_raw[j] + 2048) % 4096) - 2048
                unwrapped[j] += delta
                prev_raw[j] = raw
                mins[j] = min(mins[j], unwrapped[j])
                maxs[j] = max(maxs[j], unwrapped[j])

            line = " | ".join(
                f"{j[:5]}:{(maxs[j]-mins[j])*360/4096:5.1f}°" for j in all_joints
            )
            print(f"\rSwept spans -> {line}", end="", flush=True)

            if select.select([sys.stdin], [], [], 0.03)[0]:
                sys.stdin.readline()
                break
        print("\n")

        # Save backup
        backup = CALIB_PATH.with_suffix(".json.bak_exact")
        backup.write_text(CALIB_PATH.read_text())

        for j in ARM_JOINTS:
            mid = (mins[j] + maxs[j]) / 2.0
            shift = int(round(mid - 2048.0))
            old_offset = int(calib[j]["homing_offset"])
            # Feetech: Present_Position = (raw - homing_offset) mod 4096; keep homing_offset in [-2047, 2047]
            new_offset = ((old_offset + shift + 2048) % 4096) - 2048
            half_span = int(round((maxs[j] - mins[j]) / 2.0))
            if j == "wrist_roll":
                # Keep full-turn bounds in LeRobot while centering 2048 halfway between mechanical stops
                calib[j]["homing_offset"] = new_offset
                calib[j]["range_min"] = 0
                calib[j]["range_max"] = 4095
            else:
                calib[j]["homing_offset"] = new_offset
                calib[j]["range_min"] = max(0, 2048 - half_span)
                calib[j]["range_max"] = min(4095, 2048 + half_span)
            print(
                f"{j:14s}: span {maxs[j]-mins[j]:4d} ticks ({(maxs[j]-mins[j])*360/4096:5.1f}°) "
                f"-> new homing_offset={new_offset:5d}, range=[{calib[j]['range_min']}, {calib[j]['range_max']}]"
            )

        # Gripper: keep exact closed (min) and open (max) ticks
        g_min = int(mins["gripper"]) % 4096
        g_max = int(maxs["gripper"]) % 4096
        if g_min > g_max:
            g_min, g_max = g_max, g_min
        calib["gripper"]["range_min"] = g_min
        calib["gripper"]["range_max"] = g_max
        print(
            f"{'gripper':14s}: [{g_min:4d}, {g_max:4d}] "
            f"(span {g_max-g_min:4d} ticks = {(g_max-g_min)*360/4096:5.1f}°)"
        )

        CALIB_PATH.write_text(json.dumps(calib, indent=4) + "\n")
        print(f"\nSaved {CALIB_PATH} (backup at {backup})")

        # Reload calibration into robot and write to motor EEPROM
        for j in all_joints:
            robot.calibration[j].homing_offset = calib[j]["homing_offset"]
            robot.calibration[j].range_min = calib[j]["range_min"]
            robot.calibration[j].range_max = calib[j]["range_max"]
        robot.bus.write_calibration(robot.calibration)
        print("Wrote exact hard-stop calibration to all 6 motors!")

        time.sleep(0.1)
        obs = robot.get_observation()
        print("Current readback:", {k: round(v, 2) for k, v in obs.items()})
    finally:
        robot.disconnect()


if __name__ == "__main__":
    main()
