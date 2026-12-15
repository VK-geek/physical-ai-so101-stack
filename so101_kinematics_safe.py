import json
import os
import numpy as np
import pinocchio as pin

URDF_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "urdf", "so101_new_calib.urdf")
CALIB_PATH = os.path.expanduser(
    "~/.cache/huggingface/lerobot/calibration/robots/so_follower/so101_follower.json"
)

JOINT_NAMES = [
    "shoulder_pan",
    "shoulder_lift",
    "elbow_flex",
    "wrist_flex",
    "wrist_roll",
    "gripper",
]

# --- Safety Envelope Parameters (meters & degrees) ---
MIN_TIP_Z = 0.025        # 25 mm buffer above desk surface (z = 0)
MIN_WRIST_Z = 0.040      # 40 mm buffer for wrist housing
BASE_RADIUS = 0.085      # 85 mm keep-out cylinder around base/shoulder
BASE_HEIGHT = 0.120      # 120 mm height of base keep-out cylinder
WRIST_ROLL_LIMIT_DEG = 135.0  # Cable-twist protection for ID 5
MAX_STEP_DEG = 10.0      # Max joint jump allowed per single step


class SO101Kinematics:
    def __init__(self, urdf_path: str = URDF_PATH, calib_path: str = CALIB_PATH):
        self.model = pin.buildModelFromUrdf(urdf_path)
        self.data = self.model.createData()

        # Map joint names to Pinocchio q indices
        self.joint_q_idx = {}
        for name in JOINT_NAMES:
            jid = self.model.getJointId(name)
            if jid == 0:
                raise ValueError(f"Joint '{name}' not found in URDF.")
            self.joint_q_idx[name] = self.model.joints[jid].idx_q

        # Pick end-effector and wrist frame IDs from URDF
        frame_names = [f.name for f in self.model.frames]
        self.ee_frame = (
            "gripper_frame_link"
            if "gripper_frame_link" in frame_names
            else frame_names[-1]
        )
        self.wrist_frame = (
            "wrist_link"
            if "wrist_link" in frame_names
            else self.ee_frame
        )
        self.ee_fid = self.model.getFrameId(self.ee_frame)
        self.wrist_fid = self.model.getFrameId(self.wrist_frame)

        # Load calibrated tick limits if available
        self.calib = {}
        if os.path.exists(calib_path):
            with open(calib_path, "r", encoding="utf-8") as f:
                self.calib = json.load(f)

    def deg_to_q(self, q_deg: dict[str, float]) -> np.ndarray:
        q = pin.neutral(self.model)
        for name, deg in q_deg.items():
            if name in self.joint_q_idx:
                q[self.joint_q_idx[name]] = np.deg2rad(deg)
        return q

    def q_to_deg(self, q: np.ndarray) -> dict[str, float]:
        return {
            name: float(np.rad2deg(q[idx]))
            for name, idx in self.joint_q_idx.items()
        }

    def fk(self, q_deg: dict[str, float]) -> tuple[np.ndarray, np.ndarray]:
        """Returns (ee_xyz, wrist_xyz) in meters relative to base_link."""
        q = self.deg_to_q(q_deg)
        pin.forwardKinematics(self.model, self.data, q)
        pin.updateFramePlacements(self.model, self.data)
        ee_xyz = self.data.oMf[self.ee_fid].translation.copy()
        wrist_xyz = self.data.oMf[self.wrist_fid].translation.copy()
        return ee_xyz, wrist_xyz

    def check_safety(
        self,
        q_target_deg: dict[str, float],
        q_current_deg: dict[str, float] | None = None,
    ) -> tuple[bool, str]:
        """Validates joint bounds, cable twist, table floor, base collision, and step size."""
        # 1. Wrist roll cable-twist guard
        roll = q_target_deg.get("wrist_roll", 0.0)
        if abs(roll) > WRIST_ROLL_LIMIT_DEG:
            return False, f"Blocked: wrist_roll {roll:.1f}° exceeds ±{WRIST_ROLL_LIMIT_DEG}° cable limit"

        # 2. Calibrated joint limits (allow inward escape if starting slightly past stop)
        for name, limits in self.calib.items():
            if name in ("wrist_roll", "gripper") or name not in q_target_deg:
                continue
            deg = q_target_deg[name]
            half_span_deg = ((limits["range_max"] - limits["range_min"]) / 2.0) * (360.0 / 4096.0)
            if abs(deg) > half_span_deg + 2.0:
                curr_deg = q_current_deg.get(name) if q_current_deg is not None else None
                escaping_stop = curr_deg is not None and abs(deg) < abs(curr_deg)
                if not escaping_stop:
                    return False, f"Blocked: {name}={deg:.1f}° exceeds calibrated span ±{half_span_deg:.1f}°"

        # 3. Single-step jump guard
        if q_current_deg is not None:
            for name in JOINT_NAMES:
                delta = abs(q_target_deg.get(name, 0.0) - q_current_deg.get(name, 0.0))
                if delta > MAX_STEP_DEG:
                    return False, f"Blocked: {name} step {delta:.1f}° > {MAX_STEP_DEG}° max step"

        # 4. FK workspace checks (virtual floor + base keep-out cylinder)
        ee_xyz, wrist_xyz = self.fk(q_target_deg)
        curr_ee_z = self.fk(q_current_deg)[0][2] if q_current_deg is not None else None
        escaping_floor = curr_ee_z is not None and curr_ee_z < MIN_TIP_Z and ee_xyz[2] > curr_ee_z
        if ee_xyz[2] < MIN_TIP_Z and not escaping_floor:
            return False, f"Blocked: gripper z={ee_xyz[2]*1000:.1f} mm < {MIN_TIP_Z*1000:.0f} mm table floor"
        if wrist_xyz[2] < MIN_WRIST_Z and not escaping_floor:
            return False, f"Blocked: wrist z={wrist_xyz[2]*1000:.1f} mm < {MIN_WRIST_Z*1000:.0f} mm table floor"

        ee_r = np.hypot(ee_xyz[0], ee_xyz[1])
        if ee_r < BASE_RADIUS and ee_xyz[2] < BASE_HEIGHT:
            return False, f"Blocked: gripper inside base keep-out cylinder (r={ee_r*1000:.1f} mm, z={ee_xyz[2]*1000:.1f} mm)"

        wrist_r = np.hypot(wrist_xyz[0], wrist_xyz[1])
        if wrist_r < BASE_RADIUS and wrist_xyz[2] < BASE_HEIGHT:
            return False, f"Blocked: wrist inside base keep-out cylinder (r={wrist_r*1000:.1f} mm, z={wrist_xyz[2]*1000:.1f} mm)"

        return True, "OK"

    def _active_joint_limits_rad(self) -> list[tuple[float, float]]:
        limits = []
        for name in JOINT_NAMES[:4]:
            jid = self.model.getJointId(name)
            idx = self.model.joints[jid].idx_q
            lo = float(self.model.lowerPositionLimit[idx])
            hi = float(self.model.upperPositionLimit[idx])
            if name in self.calib:
                c = self.calib[name]
                half_rad = np.deg2rad(((c["range_max"] - c["range_min"]) / 2.0) * (360.0 / 4096.0))
                lo = max(lo, -half_rad)
                hi = min(hi, half_rad)
            limits.append((lo, hi))
        return limits

    def _solve_ik_from_seed(
        self,
        target_xyz: np.ndarray,
        q_seed_deg: dict[str, float],
        max_iters: int,
        tol: float,
        damping: float,
    ) -> tuple[bool, dict[str, float], str]:
        q = self.deg_to_q(q_seed_deg)
        active_cols = [self.joint_q_idx[n] for n in JOINT_NAMES[:4]]  # pan, lift, elbow, wrist_flex
        joint_lims = self._active_joint_limits_rad()

        for _ in range(max_iters):
            pin.forwardKinematics(self.model, self.data, q)
            pin.updateFramePlacements(self.model, self.data)
            err = target_xyz - self.data.oMf[self.ee_fid].translation
            if np.linalg.norm(err) < tol:
                break

            J_full = pin.computeFrameJacobian(
                self.model, self.data, q, self.ee_fid, pin.ReferenceFrame.LOCAL_WORLD_ALIGNED
            )
            J = J_full[:3, active_cols]  # 3x4 linear velocity Jacobian
            dq_active = J.T @ np.linalg.solve(J @ J.T + (damping**2) * np.eye(3), err)

            for col, step, (lo, hi) in zip(active_cols, dq_active, joint_lims):
                q[col] = float(np.clip(q[col] + 0.5 * step, lo, hi))

        q_out_deg = self.q_to_deg(q)
        q_out_deg["wrist_roll"] = q_seed_deg.get("wrist_roll", 0.0)
        q_out_deg["gripper"] = q_seed_deg.get("gripper", 0.0)

        final_ee, _ = self.fk(q_out_deg)
        pos_err_mm = np.linalg.norm(target_xyz - final_ee) * 1000.0
        if pos_err_mm > 5.0:
            return False, q_out_deg, f"IK did not converge (residual error {pos_err_mm:.1f} mm)"

        safe, msg = self.check_safety(q_out_deg, q_current_deg=None)
        if not safe:
            return False, q_out_deg, msg

        return True, q_out_deg, f"Converged ({pos_err_mm:.2f} mm error)"

    def ik_position(
        self,
        target_xyz: np.ndarray,
        q_seed_deg: dict[str, float],
        max_iters: int = 150,
        tol: float = 1e-3,
        damping: float = 1e-2,
    ) -> tuple[bool, dict[str, float], str]:
        """Joint-limit-clamped Damped Least-Squares 3D position IK with working-pose fallback."""
        ok, q_out, msg = self._solve_ik_from_seed(target_xyz, q_seed_deg, max_iters, tol, damping)
        if ok:
            return True, q_out, msg

        # Fallback: retry from a neutral elbow-up working seed aimed at target (x, y)
        pan_deg = float(np.rad2deg(np.arctan2(-target_xyz[1], max(target_xyz[0] - 0.0388, 1e-3))))
        fallback_seed = {
            "shoulder_pan": np.clip(pan_deg, -95.0, 95.0),
            "shoulder_lift": 0.0,
            "elbow_flex": 45.0,
            "wrist_flex": 45.0,
            "wrist_roll": q_seed_deg.get("wrist_roll", 0.0),
            "gripper": q_seed_deg.get("gripper", 0.0),
        }
        return self._solve_ik_from_seed(target_xyz, fallback_seed, max_iters, tol, damping)


if __name__ == "__main__":
    kin = SO101Kinematics()
    print(f"Loaded URDF successfully. EE frame: '{kin.ee_frame}', Wrist frame: '{kin.wrist_frame}'")

    home_deg = {j: 0.0 for j in JOINT_NAMES}
    ee, wrist = kin.fk(home_deg)
    print("Home FK -> EE (mm):", np.round(ee * 1000, 1), "| Wrist (mm):", np.round(wrist * 1000, 1))

    # Test 1: Safe reachable target
    ok, q_sol, status = kin.ik_position(np.array([0.20, 0.05, 0.12]), home_deg)
    print("\nTest 1 (Safe target [200, 50, 120] mm):", ok, "|", status)
    if ok:
        print("  Solved joints (deg):", {k: round(v, 1) for k, v in q_sol.items()})

    # Test 2: Unsafe target below table floor (z = 5 mm)
    ok2, _, status2 = kin.ik_position(np.array([0.20, 0.0, 0.005]), home_deg)
    print("\nTest 2 (Table collision target z=5 mm):", ok2, "|", status2)

    # Test 3: Unsafe wrist_roll twist (160 deg)
    bad_roll = dict(home_deg, wrist_roll=160.0)
    ok3, status3 = kin.check_safety(bad_roll)
    print("\nTest 3 (Wrist roll 160 deg):", ok3, "|", status3)