#!/usr/bin/env python3
"""Interactive Live 3D MuJoCo Digital Twin:
   Mirrors SO-101 Arm + Table + Calibrated Tripod Camera + Live 80mm ArUco ID 0,
   AND lets you command the real arm directly from inside MuJoCo!

   Keys inside MuJoCo viewer:
     G     : Hover 45 mm above live ArUco ID 0 (4-DoF Top-Down IK + Safe Arc Lift)
     R     : Move to Ready Pose
     T     : Toggle Torque ON / OFF (manual hand-move vs IK control)
     O / C : Open / Close gripper
     SPACE : EMERGENCY STOP (Torque OFF)
"""

import argparse
import threading
import time
import cv2
import mujoco
import mujoco.viewer
import numpy as np

from lerobot.robots.so_follower import SO101Follower, SO101FollowerConfig
from so101_kinematics_safe import SO101Kinematics, JOINT_NAMES, URDF_PATH
from so101_pro_controller import ProIKSolver
from visualize_so101_mujoco import load_mujoco_model, draw_xyz_axes

CAM_INDEX = 2
PORT = "/dev/ttyACM0"
ROBOT_ID = "so101_follower"
MARKER_SIZE_M = 0.077


def add_box(scn, pos, rot, half_size, rgba):
    if scn.ngeom >= scn.maxgeom:
        return
    geom = scn.geoms[scn.ngeom]
    mujoco.mjv_initGeom(
        geom,
        mujoco.mjtGeom.mjGEOM_BOX,
        np.asarray(half_size, dtype=np.float64),
        np.asarray(pos, dtype=np.float64),
        np.asarray(rot, dtype=np.float64).ravel(),
        np.asarray(rgba, dtype=np.float32),
    )
    scn.ngeom += 1


def add_sphere(scn, pos, radius, rgba):
    if scn.ngeom >= scn.maxgeom:
        return
    geom = scn.geoms[scn.ngeom]
    mujoco.mjv_initGeom(
        geom,
        mujoco.mjtGeom.mjGEOM_SPHERE,
        np.array([radius, 0.0, 0.0], dtype=np.float64),
        np.asarray(pos, dtype=np.float64),
        np.eye(3, dtype=np.float64).ravel(),
        np.asarray(rgba, dtype=np.float32),
    )
    scn.ngeom += 1


def add_line(scn, p1, p2, width, rgba):
    if scn.ngeom >= scn.maxgeom:
        return
    geom = scn.geoms[scn.ngeom]
    mujoco.mjv_initGeom(
        geom,
        mujoco.mjtGeom.mjGEOM_CAPSULE,
        np.zeros(3, dtype=np.float64),
        np.zeros(3, dtype=np.float64),
        np.eye(3, dtype=np.float64).ravel(),
        np.asarray(rgba, dtype=np.float32),
    )
    mujoco.mjv_connector(
        geom,
        mujoco.mjtGeom.mjGEOM_CAPSULE,
        width,
        np.asarray(p1, dtype=np.float64),
        np.asarray(p2, dtype=np.float64),
    )
    scn.ngeom += 1


def main():
    parser = argparse.ArgumentParser(description="Interactive SO-101 Live MuJoCo Digital Twin")
    parser.add_argument("--intrinsics", default="camera_intrinsics.npz")
    parser.add_argument("--extrinsics", default="camera_extrinsics.npz")
    parser.add_argument("--cam", type=int, default=CAM_INDEX)
    parser.add_argument("--port", default=PORT)
    parser.add_argument("--hover-mm", type=float, default=45.0)
    args = parser.parse_args()

    intr = np.load(args.intrinsics)
    K, dist = intr["K"], intr["dist"]
    extr = np.load(args.extrinsics)
    T_base_cam = extr["T_base_cam"]

    model, data = load_mujoco_model(URDF_PATH)
    kin = SO101Kinematics(URDF_PATH)
    ik = ProIKSolver(kin)
    mj_q_idx = {j: model.jnt_qposadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, j)] for j in JOINT_NAMES}

    robot = SO101Follower(
        SO101FollowerConfig(port=args.port, id=ROBOT_ID, use_degrees=True, disable_torque_on_disconnect=False)
    )
    robot.connect(calibrate=False)
    robot.bus.disable_torque()

    robot_lock = threading.Lock()
    state = {
        "torque": False,
        "moving": False,
        "estop": False,
        "q_deg": {j: 0.0 for j in JOINT_NAMES},
        "target_xyz": None,
    }
    marker_state = {"visible": False, "T_base_marker": np.eye(4)}
    stop_flag = False

    def move_waypoints(waypoints: list[dict[str, float]], dur: float = 1.6):
        if state["moving"]:
            return

        def worker():
            state["moving"] = True
            state["estop"] = False
            try:
                with robot_lock:
                    robot.bus.enable_torque()
                    state["torque"] = True
                    obs = robot.get_observation()
                    start = {j: float(obs[f"{j}.pos"]) for j in JOINT_NAMES}

                seg_dur = max(0.5, dur / len(waypoints))
                steps = max(15, int(seg_dur * 50.0))
                for goal in waypoints:
                    prev = dict(start)
                    for i in range(1, steps + 1):
                        if state["estop"] or stop_flag:
                            return
                        t = i / steps
                        s = 10 * t**3 - 15 * t**4 + 6 * t**5
                        cmd = {j: start[j] + s * (goal[j] - start[j]) for j in JOINT_NAMES}
                        ok, msg = kin.check_safety(cmd, prev)
                        if not ok:
                            print("\n[Digital Twin] Safety block:", msg)
                            return
                        with robot_lock:
                            robot.send_action({f"{j}.pos": cmd[j] for j in JOINT_NAMES})
                        state["q_deg"] = dict(cmd)
                        prev = cmd
                        time.sleep(0.02)
                    start = dict(goal)
                print("\n[Digital Twin] Move complete.")
            finally:
                state["moving"] = False

        threading.Thread(target=worker, daemon=True).start()

    def on_key(keycode: int):
        # GLFW keycodes: Space=32, C=67, G=71, O=79, R=82, T=84
        if keycode == 32:  # SPACE -> E-STOP
            state["estop"] = True
            with robot_lock:
                robot.bus.disable_torque()
                state["torque"] = False
            print("\n[Digital Twin] EMERGENCY STOP — Torque OFF!")
        elif keycode in (ord("T"), ord("t")):
            with robot_lock:
                if state["torque"]:
                    robot.bus.disable_torque()
                    state["torque"] = False
                    print("\n[Digital Twin] Torque OFF (move arm by hand)")
                else:
                    robot.bus.enable_torque()
                    state["torque"] = True
                    print("\n[Digital Twin] Torque ON")
        elif keycode in (ord("G"), ord("g")):
            if not marker_state["visible"]:
                print("\n[Digital Twin] ArUco ID 0 not visible to camera!")
                return
            tgt = marker_state["T_base_marker"][:3, 3].copy()
            tgt[2] = max(0.035, tgt[2] + args.hover_mm / 1000.0)
            state["target_xyz"] = tgt
            curr = dict(state["q_deg"])
            ok, q_sol, msg = ik.solve(tgt, curr, pitch_deg=90.0)
            print(f"\n[Digital Twin] Hover ArUco -> {np.round(tgt*1000, 1)} mm | {ok} ({msg})")
            if not ok:
                return
            q_sol["gripper"] = 0.0
            curr_ee, _ = kin.fk(curr)
            mid = 0.5 * (curr_ee + tgt)
            mid[2] = max(curr_ee[2], tgt[2], 0.095)
            ok_m, q_m, _ = ik.solve(mid, curr, pitch_deg=90.0)
            wps = ([dict(q_m, gripper=0.0)] if ok_m else []) + [q_sol]
            move_waypoints(wps, dur=2.0)
        elif keycode in (ord("R"), ord("r")):
            ready = {
                "shoulder_pan": 0.0, "shoulder_lift": -20.0, "elbow_flex": 45.0,
                "wrist_flex": 65.0, "wrist_roll": 0.0, "gripper": state["q_deg"].get("gripper", 0.0),
            }
            print("\n[Digital Twin] Moving to Ready Pose...")
            move_waypoints([ready], dur=1.6)
        elif keycode in (ord("O"), ord("o")):
            tgt = dict(state["q_deg"], gripper=95.0)
            print("\n[Digital Twin] Opening gripper...")
            move_waypoints([tgt], dur=0.6)
        elif keycode in (ord("C"), ord("c")):
            tgt = dict(state["q_deg"], gripper=0.0)
            print("\n[Digital Twin] Closing gripper...")
            move_waypoints([tgt], dur=0.6)

    # Background camera thread detecting 80mm ArUco ID 0 live
    def cam_loop():
        cap = cv2.VideoCapture(args.cam, cv2.CAP_V4L2)
        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1920)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 1080)
        detector = cv2.aruco.ArucoDetector(
            cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50),
            cv2.aruco.DetectorParameters(),
        )
        half = MARKER_SIZE_M / 2.0
        obj_pts = np.array([[-half, half, 0], [half, half, 0], [half, -half, 0], [-half, -half, 0]], dtype=np.float64)
        try:
            while not stop_flag:
                ret, frame = cap.read()
                if not ret:
                    time.sleep(0.02)
                    continue
                gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                corners, ids, _ = detector.detectMarkers(gray)
                if ids is not None and 0 in ids.ravel():
                    idx = int(np.where(ids.ravel() == 0)[0][0])
                    ok, rvec, tvec = cv2.solvePnP(obj_pts, corners[idx].reshape(4, 2), K, dist)
                    if ok:
                        R, _ = cv2.Rodrigues(rvec)
                        T_cm = np.eye(4)
                        T_cm[:3, :3] = R
                        T_cm[:3, 3] = tvec.ravel()
                        marker_state["T_base_marker"] = T_base_cam @ T_cm
                        marker_state["visible"] = True
                        continue
                marker_state["visible"] = False
        finally:
            cap.release()

    t_cam = threading.Thread(target=cam_loop, daemon=True)
    t_cam.start()

    cam_pos = T_base_cam[:3, 3]
    cam_R = T_base_cam[:3, :3]
    frust_c = [
        cam_pos + cam_R @ np.array([sx * 0.24, sy * 0.135, 0.45])
        for sx, sy in [(-1, -1), (1, -1), (1, 1), (-1, 1)]
    ]

    print("=" * 72)
    print("INTERACTIVE MUJOCO DIGITAL TWIN CONTROLS (click MuJoCo window first):")
    print("  G     : Fly real + sim arm to hover 45 mm above live yellow ArUco ID 0")
    print("  R     : Move to Ready Pose")
    print("  T     : Toggle Torque ON / OFF (move by hand when OFF)")
    print("  O / C : Open / Close gripper")
    print("  SPACE : EMERGENCY STOP (Torque OFF)")
    print("=" * 72)

    with mujoco.viewer.launch_passive(model, data, key_callback=on_key) as viewer:
        viewer.cam.azimuth = 135.0
        viewer.cam.elevation = -28.0
        viewer.cam.distance = 1.05
        viewer.cam.lookat[:] = [0.22, 0.05, 0.12]
        try:
            while viewer.is_running():
                if not state["moving"]:
                    with robot_lock:
                        obs = robot.get_observation()
                    state["q_deg"] = {j: float(obs[f"{j}.pos"]) for j in JOINT_NAMES}

                q_vis = dict(state["q_deg"])
                q_vis["gripper"] = -10.0 + (q_vis["gripper"] / 100.0) * 110.0
                for j, deg in q_vis.items():
                    data.qpos[mj_q_idx[j]] = np.deg2rad(deg)
                mujoco.mj_forward(model, data)

                kin.fk(state["q_deg"])
                ee_pose = kin.data.oMf[kin.ee_fid]

                scn = viewer.user_scn
                scn.ngeom = 0
                # Table slab
                add_box(scn, [0.28, 0.0, -0.0124], np.eye(3), [0.38, 0.35, 0.01], [0.85, 0.87, 0.90, 0.35])
                # Base & EE XYZ axes
                draw_xyz_axes(scn, np.zeros(3), np.eye(3), length=0.10, width=0.0035)
                draw_xyz_axes(scn, ee_pose.translation, ee_pose.rotation, length=0.06, width=0.0028)
                # Calibrated FINGERS 1080p Camera + FOV frustum
                add_box(scn, cam_pos, cam_R, [0.045, 0.018, 0.018], [0.15, 0.65, 0.95, 0.95])
                draw_xyz_axes(scn, cam_pos, cam_R, length=0.08, width=0.0025)
                for i in range(4):
                    add_line(scn, cam_pos, frust_c[i], 0.0018, [0.2, 0.75, 1.0, 0.5])
                    add_line(scn, frust_c[i], frust_c[(i + 1) % 4], 0.0018, [0.2, 0.75, 1.0, 0.5])
                # Live 80mm ArUco Marker ID 0 + Green Hover Target Sphere
                if marker_state["visible"]:
                    T_bm = marker_state["T_base_marker"]
                    add_box(scn, T_bm[:3, 3], T_bm[:3, :3], [0.040, 0.040, 0.002], [1.0, 0.85, 0.1, 0.95])
                    draw_xyz_axes(scn, T_bm[:3, 3], T_bm[:3, :3], length=0.06, width=0.003)
                    hover_pt = T_bm[:3, 3].copy()
                    hover_pt[2] = max(0.035, hover_pt[2] + args.hover_mm / 1000.0)
                    add_sphere(scn, hover_pt, 0.010, [0.15, 0.95, 0.35, 0.8])

                viewer.sync()
                time.sleep(0.02)
        finally:
            stop_flag = True
            t_cam.join(timeout=1.0)
            robot.disconnect()


if __name__ == "__main__":
    main()
