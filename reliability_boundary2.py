#!/usr/bin/env python3
"""Boundary 2: Sensorless STS3215 Free-Motion Servo-Residual Gate (NEXT / CoPRE-inspired).
   - Collects contact-free motion telemetry (q, dq, q_goal, Present_Load) safely above the table.
   - Trains a compact PyTorch GRU (~28k params) in ~15 seconds on CPU/GPU predicting nominal free-motion load
     without using recent load inputs (CoPRE state-exclusion principle).
   - Computes noise-weighted residual score with 3-frame confirmation to catch:
       (1) COLLISION_OR_SNAG on arm joints
       (2) SILENT_AIR_GRASP / OBJECT_SLIP on gripper when closed without physical resistance
"""

from collections import deque
from dataclasses import dataclass
from pathlib import Path
import time
import numpy as np
import torch
import torch.nn as nn

from so101_kinematics_safe import SO101Kinematics, JOINT_NAMES

BASE_DIR = Path(__file__).resolve().parent
FREE_MOTION_DATA = BASE_DIR / "free_motion_data.npz"
RESIDUAL_MODEL_PATH = BASE_DIR / "servo_residual_model.pt"
SEQ_LEN = 8
N_JOINTS = len(JOINT_NAMES)


def decode_sts3215_load(raw_val: int) -> float:
    """STS3215 Present_Load uses bit 10 (1024) as sign bit; magnitude 0..1000 -> -100..+100%."""
    val = int(raw_val)
    if val < 0:
        return float(val) * 0.1
    if val >= 1024:
        return -float(val - 1024) * 0.1
    return float(val) * 0.1


class ServoResidualGRU(nn.Module):
    """Predicts nominal contact-free signed load (6,) from H-step history of [q, dq, q_goal - q] (18 dims)."""

    def __init__(self, in_dim: int = 18, hidden: int = 64, out_dim: int = 6):
        super().__init__()
        self.gru = nn.GRU(in_dim, hidden, num_layers=2, batch_first=True, dropout=0.05)
        self.head = nn.Sequential(nn.Linear(hidden, 32), nn.ReLU(), nn.Linear(32, out_dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out, _ = self.gru(x)
        return self.head(out[:, -1, :])


@dataclass
class ServoFaultReport:
    healthy: bool = True
    fault_type: str = "OK"
    arm_score: float = 0.0
    grip_load_pct: float = 0.0
    grip_residual_pct: float = 0.0
    residuals_pct: np.ndarray | None = None
    latency_ms: float = 0.0


def build_feature_sequences(q: np.ndarray, dq: np.ndarray, q_goal: np.ndarray, load: np.ndarray, seq_len: int = SEQ_LEN):
    """CoPRE-style command-only features [q_goal, dq_goal, ddq_goal] so external contact deflection
       never contaminates the predicted free-motion load baseline!
    """
    dq_g = np.zeros_like(q_goal)
    dq_g[1:] = (q_goal[1:] - q_goal[:-1]) * 35.0
    ddq_g = np.zeros_like(q_goal)
    ddq_g[1:] = (dq_g[1:] - dq_g[:-1]) * 35.0
    feats = np.concatenate([q_goal / 100.0, dq_g / 100.0, ddq_g / 500.0], axis=1).astype(np.float32)  # (N, 18)
    X, Y = [], []
    for i in range(seq_len, len(feats)):
        X.append(feats[i - seq_len : i])
        Y.append(load[i])
    return np.asarray(X, dtype=np.float32), np.asarray(Y, dtype=np.float32)


def train_residual_model(
    data_path: Path = FREE_MOTION_DATA,
    out_path: Path = RESIDUAL_MODEL_PATH,
    epochs: int = 45,
    log_cb=print,
) -> dict:
    d = np.load(data_path)
    X, Y = build_feature_sequences(d["q"], d["dq"], d["q_goal"], d["load"], SEQ_LEN)
    if len(X) < 100:
        raise ValueError(f"Need at least 100 free-motion samples, got {len(X)}")

    # 85/15 split (chronological to avoid leakage)
    split = int(0.85 * len(X))
    X_tr, Y_tr = torch.from_numpy(X[:split]), torch.from_numpy(Y[:split])
    X_va, Y_va = torch.from_numpy(X[split:]), torch.from_numpy(Y[split:])

    model = ServoResidualGRU()
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=1e-4)
    loss_fn = nn.SmoothL1Loss()

    bs = 128
    t0 = time.time()
    for ep in range(1, epochs + 1):
        model.train()
        perm = torch.randperm(len(X_tr))
        for i in range(0, len(X_tr), bs):
            idx = perm[i : i + bs]
            opt.zero_grad()
            pred = model(X_tr[idx])
            loss = loss_fn(pred, Y_tr[idx])
            loss.backward()
            opt.step()

    model.eval()
    with torch.no_grad():
        val_pred = model(X_va).numpy()
    val_res = Y_va.numpy() - val_pred
    sigma = np.maximum(np.std(val_res, axis=0), 2.5)  # floor at 2.5% load noise floor
    # Calibrate 98th percentile arm score on contact-free validation data (sensitive to gentle pushes)
    arm_scores = np.linalg.norm(val_res[:, :5] / sigma[:5], axis=1)
    arm_thresh = float(np.clip(np.percentile(arm_scores, 98.5) * 1.15, 3.2, 5.5))
    val_mae = float(np.mean(np.abs(val_res)))

    ckpt = {
        "state_dict": model.state_dict(),
        "sigma": sigma.astype(np.float32),
        "arm_thresh": arm_thresh,
        "seq_len": SEQ_LEN,
        "val_mae_pct": val_mae,
        "n_samples": len(X),
    }
    torch.save(ckpt, out_path)
    dt = time.time() - t0
    log_cb(
        f"Trained ServoResidualGRU in {dt:.1f}s ({len(X)} seqs) | Val MAE={val_mae:.2f}% load "
        f"| sigma={np.round(sigma, 2)} | arm_thresh={arm_thresh:.2f}"
    )
    return ckpt


def collect_free_motion_sweep(
    robot,
    kin: SO101Kinematics,
    duration_s: float = 90.0,
    out_path: Path = FREE_MOTION_DATA,
    stop_event=None,
    progress_cb=None,
    log_cb=print,
) -> int:
    """Runs safe, smooth contact-free sweeps above the table (Z >= 70 mm) and logs STS3215 telemetry."""
    rng = np.random.default_rng(42)
    robot.bus.enable_torque()

    def read_state():
        obs = robot.get_observation()
        q = np.array([float(obs[f"{j}.pos"]) for j in JOINT_NAMES], dtype=np.float32)
        loads = np.zeros(N_JOINTS, dtype=np.float32)
        for idx, j in enumerate(JOINT_NAMES):
            try:
                raw_l = robot.bus.read("Present_Load", j, normalize=False)
                loads[idx] = decode_sts3215_load(raw_l)
            except Exception:
                loads[idx] = 0.0
        return q, loads

    qs, dqs, q_goals, load_list = [], [], [], []
    q_prev, _ = read_state()
    t_prev = time.perf_counter()
    t_start = t_prev

    log_cb(f"Starting {duration_s:.0f}s contact-free sweep (ensure workspace above table is clear)...")
    while (time.perf_counter() - t_start) < duration_s:
        if stop_event is not None and stop_event.is_set():
            break

        # Sample a random safe pose well above the table
        for _ in range(30):
            cand = {
                "shoulder_pan": float(rng.uniform(-55, 55)),
                "shoulder_lift": float(rng.uniform(-40, 25)),
                "elbow_flex": float(rng.uniform(-5, 60)),
                "wrist_flex": float(rng.uniform(-30, 60)),
                "wrist_roll": float(rng.uniform(-60, 60)),
                "gripper": float(rng.uniform(0, 85)),
            }
            ee, wr = kin.fk(cand)
            ok, _ = kin.check_safety(cand)
            if ok and ee[2] >= 0.080 and wr[2] >= 0.090:
                break
        else:
            continue

        start_q, _ = read_state()
        goal_q = np.array([cand[j] for j in JOINT_NAMES], dtype=np.float32)
        max_delta = float(np.max(np.abs(goal_q - start_q)))
        # Gentle speed cap (~30 deg/s) so the 3D-printed arm never vibrates or jerks
        seg_dur = max(2.2, max_delta / 30.0)
        steps = max(40, int(seg_dur * 35.0))

        for i in range(1, steps + 1):
            if stop_event is not None and stop_event.is_set():
                break
            if (time.perf_counter() - t_start) >= duration_s:
                break
            u = i / steps
            s = 10 * u**3 - 15 * u**4 + 6 * u**5
            cmd_arr = start_q + s * (goal_q - start_q)
            cmd_dict = {j: float(cmd_arr[idx]) for idx, j in enumerate(JOINT_NAMES)}
            prev_dict = {j: float(q_prev[idx]) for idx, j in enumerate(JOINT_NAMES)}
            ok, _ = kin.check_safety(cmd_dict, prev_dict)
            if not ok:
                break

            robot.send_action({f"{j}.pos": cmd_dict[j] for j in JOINT_NAMES})
            time.sleep(0.022)
            now = time.perf_counter()
            q_now, l_now = read_state()
            dt = max(now - t_prev, 1e-3)
            dq_now = (q_now - q_prev) / dt

            qs.append(q_now)
            dqs.append(dq_now)
            q_goals.append(cmd_arr)
            load_list.append(l_now)

            q_prev = q_now
            t_prev = now
            if progress_cb is not None and len(qs) % 10 == 0:
                pct = min(100, int((now - t_start) / duration_s * 100))
                progress_cb(pct, len(qs))

    np.savez(
        out_path,
        q=np.asarray(qs, dtype=np.float32),
        dq=np.asarray(dqs, dtype=np.float32),
        q_goal=np.asarray(q_goals, dtype=np.float32),
        load=np.asarray(load_list, dtype=np.float32),
    )
    log_cb(f"Saved {len(qs)} contact-free samples to {out_path.name}")
    return len(qs)


class Boundary2ServoGate:
    """Real-time sensorless servo-residual gate (3-frame confirmation)."""

    def __init__(self, model_path: Path = RESIDUAL_MODEL_PATH):
        self.model: ServoResidualGRU | None = None
        self.sigma = np.full(N_JOINTS, 5.0, dtype=np.float32)
        self.arm_thresh = 4.5
        self.seq_len = SEQ_LEN
        self.hist: deque[np.ndarray] = deque(maxlen=SEQ_LEN)
        self._prev_qg: np.ndarray | None = None
        self._prev_dqg: np.ndarray | None = None
        self._prev_t: float | None = None
        self._collision_streak = 0
        self._air_grasp_streak = 0
        self.loaded = False
        if model_path.exists():
            self.load(model_path)

    def load(self, model_path: Path = RESIDUAL_MODEL_PATH):
        ckpt = torch.load(model_path, map_location="cpu", weights_only=False)
        self.seq_len = int(ckpt.get("seq_len", SEQ_LEN))
        self.hist = deque(maxlen=self.seq_len)
        m = ServoResidualGRU()
        m.load_state_dict(ckpt["state_dict"])
        m.eval()
        self.model = m
        self.sigma = np.asarray(ckpt["sigma"], dtype=np.float32)
        self.arm_thresh = float(ckpt["arm_thresh"])
        self.loaded = True

    def reset(self):
        self.hist.clear()
        self._prev_qg = None
        self._prev_dqg = None
        self._prev_t = None
        self._collision_streak = 0
        self._air_grasp_streak = 0

    def evaluate(
        self,
        q_deg: dict[str, float],
        q_goal_deg: dict[str, float],
        loads_pct: np.ndarray,
        expect_grasped: bool = False,
    ) -> ServoFaultReport:
        t0 = time.perf_counter()
        rep = ServoFaultReport(grip_load_pct=float(loads_pct[5]))

        q = np.array([q_deg[j] for j in JOINT_NAMES], dtype=np.float32)
        qg = np.array([q_goal_deg[j] for j in JOINT_NAMES], dtype=np.float32)
        now = time.perf_counter()
        if self._prev_qg is None or self._prev_t is None:
            dqg = np.zeros(N_JOINTS, dtype=np.float32)
            ddqg = np.zeros(N_JOINTS, dtype=np.float32)
        else:
            dt = max(now - self._prev_t, 1e-3)
            dqg = (qg - self._prev_qg) / dt
            ddqg = (dqg - self._prev_dqg) / dt if self._prev_dqg is not None else np.zeros(N_JOINTS, dtype=np.float32)
        self._prev_qg, self._prev_dqg, self._prev_t = qg, dqg, now

        feat = np.concatenate([qg / 100.0, dqg / 100.0, ddqg / 500.0]).astype(np.float32)
        self.hist.append(feat)

        if self.model is not None and len(self.hist) == self.seq_len:
            x = torch.from_numpy(np.asarray(self.hist, dtype=np.float32)[None, :, :])
            with torch.no_grad():
                pred_load = self.model(x).numpy()[0]
            res = loads_pct - pred_load
        else:
            # Fallback before model is trained: raw load magnitude check
            res = loads_pct.copy()

        rep.residuals_pct = res
        rep.grip_residual_pct = float(abs(res[5]))
        rep.arm_score = float(np.linalg.norm(res[:5] / self.sigma[:5]))

        # 1. Collision / Snag detection (3-frame confirmation)
        if rep.arm_score > self.arm_thresh:
            self._collision_streak += 1
        else:
            self._collision_streak = 0

        # 2. Silent Air-Grasp / Stolen-Object detection when gripper is commanded closed to hold an object
        if expect_grasped and qg[5] < 15.0 and q[5] < 4.5 and abs(loads_pct[5]) < 8.0 and rep.grip_residual_pct < 7.0:
            self._air_grasp_streak += 1
        else:
            self._air_grasp_streak = 0

        if self._collision_streak >= 3:
            rep.healthy = False
            rep.fault_type = "COLLISION_OR_SNAG"
        elif self._air_grasp_streak >= 3:
            rep.healthy = False
            rep.fault_type = "SILENT_AIR_GRASP"

        rep.latency_ms = (time.perf_counter() - t0) * 1000.0
        return rep
