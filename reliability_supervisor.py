#!/usr/bin/env python3
"""Tier 1 (Policy-Agnostic Zero-Retraining Safe-Stop Gate) & Tier 2 (View-Dropout Router)
   Supervisor + CSV Sabotage Evaluation Logger for SO-101.
"""

import csv
from dataclasses import dataclass
from pathlib import Path
import time
import numpy as np

from reliability_boundary1 import Boundary1VisualGate, ViewFaultReport
from reliability_boundary2 import Boundary2ServoGate, ServoFaultReport

LOG_CSV = Path(__file__).resolve().parent / "sabotage_eval_log.csv"


@dataclass
class SupervisorDecision:
    allow_action: bool
    tier_mode: str            # "NOMINAL", "TIER1_SAFE_STOP", "TIER2_VIEW_DROPOUT"
    fault_summary: str
    visual_reports: dict[str, ViewFaultReport]
    servo_report: ServoFaultReport
    routed_frames: dict[str, np.ndarray]
    total_latency_ms: float


class DualBoundarySupervisor:
    """Wraps frozen ACT / frozen SmolVLA / IK policies with zero retraining (Tier 1)
       and optional View-Dropout single-camera continuation (Tier 2).
    """

    def __init__(self, b1: Boundary1VisualGate, b2: Boundary2ServoGate, enable_tier2_routing: bool = True):
        self.b1 = b1
        self.b2 = b2
        self.enable_tier2_routing = enable_tier2_routing

    def step(
        self,
        frames: dict[str, np.ndarray],
        q_deg: dict[str, float],
        q_goal_deg: dict[str, float],
        loads_pct: np.ndarray,
        expect_grasped: bool = False,
        primary_cam: str = "tripod",
    ) -> SupervisorDecision:
        t0 = time.perf_counter()

        # Boundary 1: Per-view visual + FK arm-anchor check
        v_reps: dict[str, ViewFaultReport] = {}
        bad_cams = []
        for name, img in frames.items():
            rep = self.b1.evaluate(name, img, q_deg=q_deg, check_anchor=(name == primary_cam))
            v_reps[name] = rep
            if not rep.healthy:
                bad_cams.append(name)

        # Boundary 2: Sensorless STS3215 servo-residual check
        s_rep = self.b2.evaluate(q_deg, q_goal_deg, loads_pct, expect_grasped=expect_grasped)

        routed = dict(frames)
        allow = True
        mode = "NOMINAL"
        summary = "ALL GATES NOMINAL"

        # Physical collision or silent air-grasp ALWAYS halts (Tier 1 Safe-Stop)
        if not s_rep.healthy:
            allow = False
            mode = "TIER1_SAFE_STOP"
            summary = f"B2 FAULT: {s_rep.fault_type} (arm_score={s_rep.arm_score:.2f}, grip={s_rep.grip_load_pct:.1f}%)"
        elif len(bad_cams) > 0:
            # Tier 2 graceful continuation if >=2 views exist and only 1 view failed
            if self.enable_tier2_routing and len(frames) >= 2 and len(bad_cams) == 1:
                bad = bad_cams[0]
                routed[bad] = np.zeros_like(frames[bad])  # Black-mask bad view for View-Dropout ACT
                allow = True
                mode = "TIER2_VIEW_DROPOUT"
                summary = f"B1 ISOLATED [{bad}: {v_reps[bad].fault_type}] -> Masked & Routed to Backup View"
            else:
                allow = False
                mode = "TIER1_SAFE_STOP"
                reasons = ", ".join(f"{c}:{v_reps[c].fault_type}" for c in bad_cams)
                summary = f"B1 FAULT ({reasons}) -> SAFE STOP"

        dt_ms = (time.perf_counter() - t0) * 1000.0
        return SupervisorDecision(
            allow_action=allow,
            tier_mode=mode,
            fault_summary=summary,
            visual_reports=v_reps,
            servo_report=s_rep,
            routed_frames=routed,
            total_latency_ms=dt_ms,
        )

    @staticmethod
    def log_trial_csv(
        trial_name: str,
        sabotage_type: str,
        gate_enabled: bool,
        decision: SupervisorDecision,
        outcome: str,
        csv_path: Path = LOG_CSV,
    ):
        is_new = not csv_path.exists()
        with open(csv_path, "a", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            if is_new:
                w.writerow([
                    "timestamp", "trial", "sabotage_type", "gate_enabled",
                    "tier_mode", "fault_summary", "latency_ms", "outcome",
                ])
            w.writerow([
                time.strftime("%Y-%m-%d %H:%M:%S"),
                trial_name,
                sabotage_type,
                gate_enabled,
                decision.tier_mode,
                decision.fault_summary,
                f"{decision.total_latency_ms:.2f}",
                outcome,
            ])
