#!/usr/bin/env python3
"""Live MuJoCo 3D visualizer for SO-101 URDF mirroring real servo angles from /dev/ttyACM0."""

import argparse
import glob
import os
import time
import numpy as np
import mujoco
import mujoco.viewer

from so101_kinematics_safe import SO101Kinematics, JOINT_NAMES, URDF_PATH

PORT = "/dev/ttyACM0"
ROBOT_ID = "so101_follower"


def load_mujoco_model(urdf_path: str = URDF_PATH) -> tuple[mujoco.MjModel, mujoco.MjData]:
    urdf_dir = os.path.dirname(os.path.abspath(urdf_path))
    with open(urdf_path, "r", encoding="utf-8") as f:
        urdf_str = f.read()

    # Inject MuJoCo compiler directive in-memory so STL meshes load cleanly from assets/
    inject = '\n  <mujoco><compiler balanceinertia="true" discardvisual="false" strippath="false"/></mujoco>'
    urdf_str = urdf_str.replace('<robot name="so101_new_calib">', f'<robot name="so101_new_calib">{inject}', 1)

    assets = {}
    for stl_path in glob.glob(os.path.join(urdf_dir, "assets", "*.stl")):
        rel = os.path.join("assets", os.path.basename(stl_path))
        with open(stl_path, "rb") as sf:
            assets[rel] = sf.read()

    model = mujoco.MjModel.from_xml_string(urdf_str, assets=assets)
    data = mujoco.MjData(model)
    return model, data


def draw_xyz_axes(scn: mujoco.MjvScene, origin: np.ndarray, rot: np.ndarray, length: float, width: float) -> None:
    """Appends Red (+X), Green (+Y), Blue (+Z) orientation arrows into viewer.user_scn."""
    colors = (
        np.array([1.0, 0.15, 0.15, 1.0], dtype=np.float32),  # +X Red
        np.array([0.15, 1.0, 0.15, 1.0], dtype=np.float32),  # +Y Green
        np.array([0.20, 0.50, 1.0, 1.0], dtype=np.float32),  # +Z Blue
    )
    zero_size = np.zeros(3, dtype=np.float64)
    zero_pos = np.zeros(3, dtype=np.float64)
    eye_mat = np.eye(3, dtype=np.float64).ravel()

    for axis_idx in range(3):
        if scn.ngeom >= scn.maxgeom:
            return
        geom = scn.geoms[scn.ngeom]
        mujoco.mjv_initGeom(geom, mujoco.mjtGeom.mjGEOM_ARROW, zero_size, zero_pos, eye_mat, colors[axis_idx])
        end_pt = origin + rot[:, axis_idx] * length
        mujoco.mjv_connector(geom, mujoco.mjtGeom.mjGEOM_ARROW, width, origin, end_pt)
        scn.ngeom += 1


def main():
    parser = argparse.ArgumentParser(description="Live MuJoCo visualizer for SO-101")
    parser.add_argument("--port", default=PORT)
    parser.add_argument("--urdf", default=URDF_PATH)
    parser.add_argument("--offline", action="store_true", help="Run without connecting to hardware")
    args = parser.parse_args()

    model, data = load_mujoco_model(args.urdf)
    kin = SO101Kinematics(args.urdf)

    # Map joint names to MuJoCo qpos indices
    mj_q_idx = {}
    for name in JOINT_NAMES:
        jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name)
        if jid < 0:
            raise ValueError(f"Joint '{name}' not found in MuJoCo model")
        mj_q_idx[name] = model.jnt_qposadr[jid]

    robot = None
    if not args.offline:
        try:
            from lerobot.robots.so_follower import SO101Follower, SO101FollowerConfig
            robot = SO101Follower(SO101FollowerConfig(port=args.port, id=ROBOT_ID, use_degrees=True))
            robot.connect(calibrate=False)
            robot.bus.disable_torque()
            print(f"Connected to {args.port} (Torque OFF). Move the real arm to see live MuJoCo mirror!")
        except Exception as e:
            print(f"Hardware connect failed ({e}); falling back to offline mode.")
            robot = None

    with mujoco.viewer.launch_passive(model, data) as viewer:
        # Nice front-3/4 camera angle looking at the arm on the table
        viewer.cam.azimuth = 135.0
        viewer.cam.elevation = -25.0
        viewer.cam.distance = 0.75
        viewer.cam.lookat[:] = [0.15, 0.0, 0.10]

        last_print = 0.0
        q_deg = {j: 0.0 for j in JOINT_NAMES}
        try:
            while viewer.is_running():
                if robot is not None:
                    obs = robot.get_observation()
                    q_deg = {j: float(obs[f"{j}.pos"]) for j in JOINT_NAMES}
                    # LeRobot reports gripper as 0..100% (RANGE_0_100); map to URDF [-10°, +100°]
                    q_deg["gripper"] = -10.0 + (q_deg["gripper"] / 100.0) * 110.0
                    for j, deg in q_deg.items():
                        data.qpos[mj_q_idx[j]] = np.deg2rad(deg)
                    mujoco.mj_forward(model, data)

                    now = time.time()
                    if now - last_print > 0.25:
                        ee_xyz, _ = kin.fk(q_deg)
                        print(
                            f"\rEE (mm): X={ee_xyz[0]*1000:6.1f}  Y={ee_xyz[1]*1000:6.1f}  Z={ee_xyz[2]*1000:6.1f} | "
                            + " ".join(f"{j[:5]}={q_deg[j]:5.1f}°" for j in JOINT_NAMES),
                            end="",
                            flush=True,
                        )
                        last_print = now
                else:
                    mujoco.mj_forward(model, data)
                    q_deg = {j: float(np.rad2deg(data.qpos[mj_q_idx[j]])) for j in JOINT_NAMES}

                # Update Base & End-Effector XYZ orientation markers
                kin.fk(q_deg)
                ee_pose = kin.data.oMf[kin.ee_fid]
                viewer.user_scn.ngeom = 0
                draw_xyz_axes(viewer.user_scn, np.zeros(3), np.eye(3), length=0.12, width=0.004)
                draw_xyz_axes(viewer.user_scn, ee_pose.translation, ee_pose.rotation, length=0.07, width=0.003)

                viewer.sync()
                time.sleep(0.02)
        finally:
            print()
            if robot is not None:
                robot.disconnect()


if __name__ == "__main__":
    main()
