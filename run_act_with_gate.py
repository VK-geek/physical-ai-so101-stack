#!/usr/bin/env python3
"""Run a trained frozen ACT policy live on SO-101 wrapped with the Tier 1 Dual-Boundary Gate."""

import argparse
import time
from pathlib import Path

import cv2
import numpy as np
import torch

from lerobot.policies.act.modeling_act import ACTPolicy
from lerobot.robots.so_follower import SO101Follower, SO101FollowerConfig
from so101_kinematics_safe import SO101Kinematics, JOINT_NAMES
from reliability_boundary1 import Boundary1VisualGate
from reliability_boundary2 import Boundary2ServoGate, decode_sts3215_load, RESIDUAL_MODEL_PATH
from reliability_supervisor import DualBoundarySupervisor

BASE_DIR = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description="Run Frozen ACT wrapped with Dual-Boundary Reliability Gate")
    parser.add_argument("--checkpoint", required=True, help="Path to trained ACT pretrained_model directory")
    parser.add_argument("--port", default="/dev/ttyACM0")
    parser.add_argument("--cam", type=int, default=2)
    parser.add_argument("--fps", type=float, default=20.0)
    parser.add_argument("--gate", choices=["on", "off"], default="on", help="Enable or bypass Tier 1 Safe-Stop Gate")
    parser.add_argument("--max-steps", type=int, default=400)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Loading frozen ACT policy from {args.checkpoint} onto {device}...")
    policy = ACTPolicy.from_pretrained(args.checkpoint)
    policy.to(device).eval()
    policy.reset()

    intr = np.load(BASE_DIR / "camera_intrinsics.npz")
    extr = np.load(BASE_DIR / "camera_extrinsics.npz")
    kin = SO101Kinematics()
    b1 = Boundary1VisualGate(kin, intr["K"], intr["dist"], extr["T_base_cam"])
    b2 = Boundary2ServoGate(RESIDUAL_MODEL_PATH)
    sup = DualBoundarySupervisor(b1, b2, enable_tier2_routing=False)

    robot = SO101Follower(
        SO101FollowerConfig(port=args.port, id="so101_follower", use_degrees=True, disable_torque_on_disconnect=False)
    )
    robot.connect(calibrate=False)
    robot.bus.enable_torque()

    cap = cv2.VideoCapture(args.cam, cv2.CAP_V4L2)
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1920)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 1080)
    if not cap.isOpened():
        robot.disconnect()
        raise RuntimeError(f"Could not open /dev/video{args.cam}")

    # Warm up camera & calibrate Boundary 1 sharpness
    for _ in range(10):
        ret, frame = cap.read()
    b1.calibrate_baseline("tripod", frame)
    print(f"Running Frozen ACT (Gate={args.gate.upper()}) for up to {args.max_steps} steps... Press Ctrl+C to stop.")

    dt_target = 1.0 / args.fps
    last_goal = None
    try:
        for step in range(args.max_steps):
            t0 = time.perf_counter()
            ret, frame = cap.read()
            if not ret:
                continue

            obs = robot.get_observation()
            q_deg = {j: float(obs[f"{j}.pos"]) for j in JOINT_NAMES}
            if last_goal is None:
                last_goal = dict(q_deg)

            loads = np.zeros(len(JOINT_NAMES), dtype=np.float32)
            for idx, j in enumerate(JOINT_NAMES):
                try:
                    loads[idx] = decode_sts3215_load(robot.bus.read("Present_Load", j, normalize=False))
                except Exception:
                    loads[idx] = 0.0

            # Evaluate Dual-Boundary Gate BEFORE executing policy action
            dec = sup.step({"tripod": frame}, q_deg, last_goal, loads, expect_grasped=(q_deg["gripper"] < 15.0))
            if args.gate == "on" and not dec.allow_action:
                print(f"\n[STEP {step}] TIER 1 GATE SAFE-STOP ({dec.total_latency_ms:.1f} ms): {dec.fault_summary}")
                robot.bus.disable_torque()
                break

            # Prepare ACT observation tensor (CHW float32 in [0, 1])
            img_rgb = cv2.cvtColor(cv2.resize(frame, (640, 480)), cv2.COLOR_BGR2RGB)
            img_t = torch.from_numpy(img_rgb).permute(2, 0, 1).float().div(255.0).unsqueeze(0).to(device)
            state_t = torch.tensor([[q_deg[j] for j in JOINT_NAMES]], dtype=torch.float32, device=device)

            with torch.inference_mode():
                action_t = policy.select_action({"observation.images.tripod": img_t, "observation.state": state_t})
            act = action_t.squeeze(0).cpu().numpy()
            cmd = {j: float(act[idx]) for idx, j in enumerate(JOINT_NAMES)}

            safe, smsg = kin.check_safety(cmd, q_deg)
            if not safe:
                print(f"\n[STEP {step}] KINEMATIC SAFETY BLOCK: {smsg}")
                break

            robot.send_action({f"{j}.pos": cmd[j] for j in JOINT_NAMES})
            last_goal = cmd

            if step % 10 == 0:
                print(f"\rStep {step:3d}/{args.max_steps} | Gate: {dec.tier_mode} ({dec.total_latency_ms:.1f} ms) | Grip: {q_deg['gripper']:4.1f}%", end="", flush=True)

            rem = dt_target - (time.perf_counter() - t0)
            if rem > 0:
                time.sleep(rem)
        print("\nRun finished.")
    finally:
        cap.release()
        robot.disconnect()


if __name__ == "__main__":
    main()
