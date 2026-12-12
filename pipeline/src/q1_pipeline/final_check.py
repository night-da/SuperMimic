"""Verify final Q1 motion feasibility against both robot models."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from q1_pipeline.geometry import (
    Q1_CANONICAL_JOINTS,
    SUPPORT_FOOT_HEIGHT_M,
    Array,
    Q1ModelHelper,
    resolve_collision_xml,
    resolve_mc_xml,
    support_foot_slip_speeds,
)

DEFAULT_FINAL_CHECK_MAX_COLL_MM = 1.0
DEFAULT_HAND_DISP_WARN_MM = 100.0


def _nonnegative_mm(value: str) -> float:
    parsed = float(value)
    if not np.isfinite(parsed) or parsed < 0:
        raise argparse.ArgumentTypeError("threshold must be finite and nonnegative")
    return parsed


def add_final_check_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--final-check-max-coll-mm",
        type=_nonnegative_mm,
        default=DEFAULT_FINAL_CHECK_MAX_COLL_MM,
        help="Maximum post-resample arm penetration (mm) allowed in either XML.",
    )
    parser.add_argument(
        "--hand-disp-warn-mm",
        type=_nonnegative_mm,
        default=DEFAULT_HAND_DISP_WARN_MM,
        help="Flag cleaned motions for visual review above this hand displacement (mm).",
    )


def hand_displacement_warning(displacement_mm: float | None, warning_mm: float) -> str:
    if displacement_mm is not None and displacement_mm > warning_mm:
        return f"hand_displacement_exceeds_{warning_mm:g}_mm"
    return ""


@dataclass(frozen=True)
class PhysicalMetrics:
    collision_xml_arm_coll_max_mm: float
    mc_xml_arm_coll_max_mm: float
    collision_xml_lower_coll_max_mm: float
    mc_xml_lower_coll_max_mm: float
    floor_pen_max_mm: float
    foot_slip_samples: int
    foot_slip_median_mps: float
    foot_slip_p90_mps: float
    foot_slip_max_mps: float
    final_check_passed: bool


def _max_arm_penetration_mm(helper: Q1ModelHelper) -> float:
    return 1000.0 * max(
        0.0,
        max(
            (-helper.arm_pair_clearance(int(idx), 0.05) for idx in helper.candidate_arm_pairs()),
            default=0.0,
        ),
    )


def _max_lower_penetration_mm(helper: Q1ModelHelper) -> float:
    return 1000.0 * max(
        0.0,
        max(
            (
                -helper.pair_clearance(int(idx), 0.05)
                for idx in helper.candidate_pairs(0.0)
                if not helper.pair_is_arm[idx]
            ),
            default=0.0,
        ),
    )


class FinalPhysicalCheck:
    def __init__(
        self,
        collision_xml_path: Path | None = None,
        mc_xml_path: Path | None = None,
        max_coll_mm: float = DEFAULT_FINAL_CHECK_MAX_COLL_MM,
        hand_disp_warn_mm: float = DEFAULT_HAND_DISP_WARN_MM,
    ):
        if (
            not np.isfinite([max_coll_mm, hand_disp_warn_mm]).all()
            or min(max_coll_mm, hand_disp_warn_mm) < 0
        ):
            raise ValueError(
                "Final collision and hand displacement thresholds must be finite and nonnegative"
            )
        collision = resolve_collision_xml(collision_xml_path, fallback_to_mc=False)
        mc = resolve_mc_xml(mc_xml_path)
        if collision == mc:
            raise ValueError("Final physical check requires two distinct XML models")
        self.collision = Q1ModelHelper(collision)
        self.mc = Q1ModelHelper(mc)
        self.max_coll_mm = max_coll_mm
        self.hand_disp_warn_mm = hand_disp_warn_mm
        if any(
            tuple(model.joint_names) != Q1_CANONICAL_JOINTS for model in (self.collision, self.mc)
        ):
            raise ValueError("Final check XMLs must match SuperMimic canonical Q1 joint order")
        if any(
            not mask.any()
            for mask in (self.mc.left_foot_geom_local_mask, self.mc.right_foot_geom_local_mask)
        ):
            raise ValueError("MC XML must define collision geoms for both support feet")

    def measure(self, qpos: Array, fps: float) -> PhysicalMetrics:
        collision_max = 0.0
        mc_max = 0.0
        collision_lower_max = 0.0
        mc_lower_max = 0.0
        floor_pen_max = 0.0
        foot_ids = [self.mc.left_foot_body_id, self.mc.right_foot_body_id]
        foot_masks = [self.mc.left_foot_geom_local_mask, self.mc.right_foot_geom_local_mask]
        foot_xy = np.empty((len(qpos), 2, 2))
        foot_z = np.empty((len(qpos), 2))
        for index, pose in enumerate(qpos):
            self.collision.pose(pose)
            self.mc.pose(pose)
            collision_max = max(collision_max, _max_arm_penetration_mm(self.collision))
            mc_max = max(mc_max, _max_arm_penetration_mm(self.mc))
            collision_lower_max = max(
                collision_lower_max, _max_lower_penetration_mm(self.collision)
            )
            mc_lower_max = max(mc_lower_max, _max_lower_penetration_mm(self.mc))
            foot_xy[index] = self.mc.data.xpos[foot_ids, :2]
            lower = self.mc.geom_lower_bounds()
            floor_pen_max = max(floor_pen_max, 1000.0 * max(0.0, float(-lower.min())))
            foot_z[index] = [lower[mask].min() for mask in foot_masks]

        speeds = support_foot_slip_speeds(foot_xy, foot_z, 1.0 / fps)
        return PhysicalMetrics(
            collision_xml_arm_coll_max_mm=collision_max,
            mc_xml_arm_coll_max_mm=mc_max,
            collision_xml_lower_coll_max_mm=collision_lower_max,
            mc_xml_lower_coll_max_mm=mc_lower_max,
            floor_pen_max_mm=floor_pen_max,
            foot_slip_samples=int(speeds.size),
            foot_slip_median_mps=float(np.median(speeds)) if speeds.size else 0.0,
            foot_slip_p90_mps=float(np.percentile(speeds, 90)) if speeds.size else 0.0,
            foot_slip_max_mps=float(speeds.max()) if speeds.size else 0.0,
            final_check_passed=max(collision_max, mc_max) <= self.max_coll_mm,
        )

    def metadata(self) -> dict[str, str | float]:
        return {
            "collision_xml": str(self.collision.xml_path),
            "collision_xml_sha256": self.collision.xml_sha256,
            "mc_xml": str(self.mc.xml_path),
            "mc_xml_sha256": self.mc.xml_sha256,
            "final_check_max_coll_mm": self.max_coll_mm,
            "support_foot_height_mm": SUPPORT_FOOT_HEIGHT_M * 1000.0,
            "hand_disp_warn_mm": self.hand_disp_warn_mm,
        }
