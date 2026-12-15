#!/usr/bin/env python3
"""Kinesthetic Record (Torque OFF, move by hand) & Smooth Replay on SO-101 using native LeRobotDataset."""

import argparse
import select
import shutil
import sys
import time
from pathlib import Path

import cv2
import numpy as np

from lerobot.datasets.lerobot_dataset import LeRobotDataset
from lerobot.robots.so_follower import SO101Follower, SO101FollowerConfig
from so101_kinematics_safe import SO101Kinematics, JOINT_NAMES

BASE_DIR = Path(__file__).resolve().parent
DATASET_ROOT = BASE_DIR / "datasets" / "so101_replay_demo"
REPO_ID = "local/so101_replay_demo"
PORT = "/dev/ttyACM0"
ROBOT_ID = "so101_follower"
CAM_INDEX = 2
FPS = 30
REC_W, REC_H = 640, 480


def record_episode(task_str: str, overwrite: bool = True):
    if overwrite and DATASET_ROOT.exists():
        shutil.rmtree(DATASET_ROOT)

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
    DATASET_ROOT.parent.mkdir(parents=True, exist_ok=True)
    dataset = LeRobotDataset.create(
        repo_id=REPO_ID,
        fps=FPS,
        features=features,
        root=DATASET_ROOT,
        robot_type="so101_follower",
        use_videos=True,
    )

    robot = SO101Follower(
        SO101FollowerConfig(port=PORT, id=ROBOT_ID, use_degrees=True, disable_torque_on_disconnect=True)
    )
    robot.connect(calibrate=False)
    robot.bus.disable_torque()

    cap = cv2.VideoCapture(CAM_INDEX, cv2.CAP_V4L2)
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1920)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 1080)
    cap.set(cv2.CAP_PROP_FPS, 30)
    if not cap.isOpened():
        robot.disconnect()
        raise RuntimeError(f"Could not open /dev/video{CAM_INDEX}")

    # Warm up camera
    for _ in range(10):
        cap.read()

    print("\n=== KINESTHETIC RECORD MODE (Torque is OFF) ===")
    input("Hold the SO-101 arm at your starting pose, then press ENTER to START recording...")
    print("RECORDING at 30 Hz! Move the arm smoothly by hand. Press ENTER to STOP & SAVE...")

    dt_target = 1.0 / FPS
    frames = 0
    try:
        while True:
            t0 = time.perf_counter()
            ret, frame = cap.read()
            obs = robot.get_observation()
            q = np.array([float(obs[f"{j}.pos"]) for j in JOINT_NAMES], dtype=np.float32)

            if ret:
                img_rgb = cv2.cvtColor(cv2.resize(frame, (REC_W, REC_H)), cv2.COLOR_BGR2RGB)
                dataset.add_frame({
                    "observation.images.tripod": img_rgb,
                    "observation.state": q,
                    "action": q,
                    "task": task_str,
                })
                frames += 1
                if frames % 15 == 0:
                    print(f"\r  Recorded {frames} frames ({frames/FPS:.1f} s)...", end="", flush=True)

            if select.select([sys.stdin], [], [], 0.0)[0]:
                sys.stdin.readline()
                break

            rem = dt_target - (time.perf_counter() - t0)
            if rem > 0:
                time.sleep(rem)

        print(f"\nSaving episode ({frames} frames) to {DATASET_ROOT}...")
        dataset.save_episode()
        if hasattr(dataset, "finalize"):
            dataset.finalize()
        print("Saved cleanly! Run with `--replay` to replay it on the real arm.")
    finally:
        cap.release()
        robot.disconnect()


def replay_episode(episode_idx: int = 0):
    if not DATASET_ROOT.exists():
        raise FileNotFoundError(f"No dataset found at {DATASET_ROOT}. Run with `--record` first.")

    dataset = LeRobotDataset(REPO_ID, root=DATASET_ROOT)
    # Extract actions for requested episode
    actions = []
    for i in range(len(dataset)):
        row = dataset[i]
        if int(row["episode_index"].item()) == episode_idx:
            actions.append(row["action"].numpy())
    if not actions:
        raise ValueError(f"Episode {episode_idx} not found in {DATASET_ROOT}")

    print(f"\n=== REPLAY MODE: Episode {episode_idx} ({len(actions)} frames @ {FPS} Hz = {len(actions)/FPS:.1f} s) ===")
    robot = SO101Follower(
        SO101FollowerConfig(port=PORT, id=ROBOT_ID, use_degrees=True, disable_torque_on_disconnect=True)
    )
    robot.connect(calibrate=False)
    robot.bus.enable_torque()

    try:
        # Smooth 1.8 s ramp from current arm pose to Frame 0
        obs = robot.get_observation()
        start_q = np.array([float(obs[f"{j}.pos"]) for j in JOINT_NAMES], dtype=np.float32)
        first_q = actions[0]
        print("Moving smoothly to start pose...")
        ramp_steps = 60
        for i in range(1, ramp_steps + 1):
            u = i / ramp_steps
            s = 10 * u**3 - 15 * u**4 + 6 * u**5
            cmd = start_q + s * (first_q - start_q)
            robot.send_action({f"{j}.pos": float(cmd[idx]) for idx, j in enumerate(JOINT_NAMES)})
            time.sleep(0.03)

        print("Replaying recorded trajectory!")
        dt_target = 1.0 / FPS
        for step, act in enumerate(actions):
            t0 = time.perf_counter()
            robot.send_action({f"{j}.pos": float(act[idx]) for idx, j in enumerate(JOINT_NAMES)})
            if step % 15 == 0:
                print(f"\r  Replaying frame {step+1}/{len(actions)}...", end="", flush=True)
            rem = dt_target - (time.perf_counter() - t0)
            if rem > 0:
                time.sleep(rem)

        print("\nReplay complete! Support the arm and press ENTER to disable torque safely...")
        input()
    finally:
        robot.bus.disable_torque()
        robot.disconnect()
        print("Torque OFF & disconnected.")


def main():
    parser = argparse.ArgumentParser(description="Kinesthetic Record & Replay on SO-101 (LeRobot Dataset)")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--record", action="store_true", help="Record 1 episode by hand (Torque OFF)")
    group.add_argument("--replay", action="store_true", help="Replay Episode 0 on the real arm (Torque ON)")
    parser.add_argument("--task", default="pick and place the box", help="Task description string")
    parser.add_argument("--episode", type=int, default=0, help="Episode index to replay")
    args = parser.parse_args()

    if args.record:
        record_episode(args.task)
    else:
        replay_episode(args.episode)


if __name__ == "__main__":
    main()
