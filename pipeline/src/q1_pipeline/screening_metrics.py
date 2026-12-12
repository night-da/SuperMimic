"""Per-clip kinematic and contact screening metrics."""

from __future__ import annotations

import math
import re
import time
from dataclasses import dataclass
from pathlib import Path

import mujoco
import numpy as np
from numpy.typing import NDArray

from q1_pipeline.geometry import Q1ModelHelper, support_foot_slip_speeds

Array = NDArray[np.float64]


DEFAULT_PROP_KEYWORDS = (
    "sit",
    "sitting",
    "seated",
    "chair",
    "bench",
    "stool",
    "sofa",
    "couch",
    "desk",
    "table",
    "wall",
    "rail",
    "railing",
    "fence",
    "stair",
    "stairs",
    "ladder",
    "bed",
    "car",
    "bike",
    "bicycle",
    "dog",
    "carry",
    "carrying",
    "lift",
    "lifting",
    "box",
    "pull",
    "pulling",
    "push",
    "pushing",
    "lean",
    "leaning",
)


@dataclass(frozen=True)
class ScreenConfig:
    sample_hz: float = 25.0
    coll_threshold_m: float = 0.001
    max_joint_vel_rads: float = 20.0
    max_arm_vel_rads: float = 18.0
    max_raw_arm_coll_mm: float = 70.0
    min_feet_only_balance_ratio: float = 0.0
    max_arm_limit_ratio: float = 0.35
    exclude_props: bool = False
    prop_keywords: tuple[str, ...] = DEFAULT_PROP_KEYWORDS


@dataclass
class ClipMetrics:
    name: str
    content_name: str
    path: str
    frames: int
    fps: float
    duration_s: float
    sample_frames: int
    domain: str
    tier: str
    hard_reject_reasons: str
    quality_score: float
    arm_coll_ratio: float
    arm_coll_max_mm: float
    arm_coll_mean_mm: float
    arm_coll_worst_pair: str
    lower_coll_ratio: float
    lower_coll_max_mm: float
    lower_coll_mean_mm: float
    ground_pen_max_mm: float
    ground_pen_p95_mm: float
    disallowed_ground_ratio: float
    floating_ratio: float
    flight_fit_rmse_m: float
    foot_slip_p90_mps: float
    lower_limit_ratio: float
    lower_limit_max_deg: float
    arm_limit_ratio: float
    arm_limit_max_deg: float
    max_joint_vel_rads: float
    max_arm_vel_rads: float
    p99_joint_vel_rads: float
    max_root_step_m: float
    max_root_horiz_speed_mps: float
    max_root_vert_speed_mps: float
    max_torso_tilt_deg: float
    est_balance_ratio: float
    feet_only_balance_ratio: float
    has_prop_keyword: bool
    reordered_joints: bool
    elapsed_s: float


def evaluate_clip(
    helper: Q1ModelHelper,
    path: Path,
    name: str,
    content_name: str,
    sample_hz: float = 25.0,
    coll_threshold_m: float = 0.001,
    cfg: ScreenConfig | None = None,
) -> ClipMetrics:
    sc = cfg or ScreenConfig(sample_hz=sample_hz, coll_threshold_m=coll_threshold_m)
    sample_hz = sc.sample_hz
    coll_threshold_m = sc.coll_threshold_m
    started = time.perf_counter()
    archive = helper.load_motion(path)
    qpos = archive.qpos
    fps = archive.fps
    n_frames = len(qpos)
    duration_s = n_frames / fps
    matched_prop = match_prop_keyword(name, sc.prop_keywords)
    has_prop_keyword = matched_prop is not None

    if not np.all(np.isfinite(qpos)):
        return ClipMetrics(
            name=name,
            content_name=content_name,
            path=str(path),
            frames=n_frames,
            fps=fps,
            duration_s=duration_s,
            sample_frames=0,
            domain="invalid",
            tier="hard_reject",
            hard_reject_reasons="non_finite_qpos",
            quality_score=0.0,
            arm_coll_ratio=1.0,
            arm_coll_max_mm=999.0,
            arm_coll_mean_mm=999.0,
            arm_coll_worst_pair="",
            lower_coll_ratio=1.0,
            lower_coll_max_mm=999.0,
            lower_coll_mean_mm=999.0,
            ground_pen_max_mm=999.0,
            ground_pen_p95_mm=999.0,
            disallowed_ground_ratio=1.0,
            floating_ratio=1.0,
            flight_fit_rmse_m=999.0,
            foot_slip_p90_mps=999.0,
            lower_limit_ratio=1.0,
            lower_limit_max_deg=999.0,
            arm_limit_ratio=1.0,
            arm_limit_max_deg=999.0,
            max_joint_vel_rads=999.0,
            max_arm_vel_rads=999.0,
            p99_joint_vel_rads=999.0,
            max_root_step_m=999.0,
            max_root_horiz_speed_mps=999.0,
            max_root_vert_speed_mps=999.0,
            max_torso_tilt_deg=180.0,
            est_balance_ratio=0.0,
            feet_only_balance_ratio=0.0,
            has_prop_keyword=has_prop_keyword,
            reordered_joints=archive.reordered,
            elapsed_s=time.perf_counter() - started,
        )

    dt_raw = 1.0 / fps
    if n_frames > 1:
        root_diff = np.diff(qpos[:, :3], axis=0)
        root_step = np.linalg.norm(root_diff, axis=1)
        max_root_step_m = float(root_step.max())
        horiz_speed = np.linalg.norm(root_diff[:, :2], axis=1) / dt_raw
        vert_speed = np.abs(root_diff[:, 2]) / dt_raw
        max_root_horiz_speed = float(np.percentile(horiz_speed, 99))
        max_root_vert_speed = float(np.percentile(vert_speed, 99))
        jvel = np.abs(np.diff(qpos[:, 7:], axis=0)) / dt_raw
        max_joint_vel = float(jvel.max())
        max_arm_vel = float(jvel[:, helper.arm_joint_local_idx].max())
        p99_joint_vel = float(np.percentile(jvel, 99))
    else:
        max_root_step_m = 0.0
        max_root_horiz_speed = 0.0
        max_root_vert_speed = 0.0
        max_joint_vel = 0.0
        max_arm_vel = 0.0
        p99_joint_vel = 0.0

    joints = qpos[:, 7:]
    lo = helper.joint_ranges[:, 0]
    hi = helper.joint_ranges[:, 1]
    over = np.maximum(0.0, np.maximum(lo - joints, joints - hi))
    over[:, ~helper.joint_limited] = 0.0

    lower_over = over[:, helper.lower_joint_local_idx]
    arm_over = over[:, helper.arm_joint_local_idx]
    limit_tol = math.radians(1.0)
    lower_limit_ratio = float(np.mean(np.any(lower_over > limit_tol, axis=1)))
    lower_limit_max_deg = float(math.degrees(lower_over.max()))
    arm_limit_ratio = float(np.mean(np.any(arm_over > limit_tol, axis=1)))
    arm_limit_max_deg = float(math.degrees(arm_over.max()))

    stride = max(1, int(round(fps / sample_hz))) if sample_hz > 0 else 1
    sample_idx = np.arange(0, n_frames, stride, dtype=np.int32)
    if sample_idx[-1] != n_frames - 1:
        sample_idx = np.append(sample_idx, n_frames - 1)
    dt_sample = stride * dt_raw
    n_s = len(sample_idx)

    arm_depths = np.zeros(n_s, dtype=np.float64)
    lower_depths = np.zeros(n_s, dtype=np.float64)
    min_all_z = np.zeros(n_s, dtype=np.float64)
    min_foot_z = np.zeros(n_s, dtype=np.float64)
    min_disallowed_z = np.zeros(n_s, dtype=np.float64)
    pelvis_z = np.zeros(n_s, dtype=np.float64)
    torso_tilt_deg = np.zeros(n_s, dtype=np.float64)
    lfoot_pos = np.zeros((n_s, 3), dtype=np.float64)
    rfoot_pos = np.zeros((n_s, 3), dtype=np.float64)
    lfoot_min_z = np.zeros(n_s, dtype=np.float64)
    rfoot_min_z = np.zeros(n_s, dtype=np.float64)
    com_xy = np.zeros((n_s, 2), dtype=np.float64)

    worst_arm_pair_depth = 0.0
    worst_arm_pair_name = ""
    m = helper.model
    d = helper.data

    for s_i, f_i in enumerate(sample_idx):
        helper.pose(qpos[f_i], with_com=True)
        lower_z = helper.geom_lower_bounds()
        min_all_z[s_i] = float(lower_z.min())
        min_foot_z[s_i] = float(lower_z[helper.foot_geom_local_mask].min())
        min_disallowed_z[s_i] = float(lower_z[helper.disallowed_ground_geom_local_mask].min())
        pelvis_z[s_i] = float(d.xpos[1, 2] - helper.floor_z)
        lfoot_min_z[s_i] = float(lower_z[helper.left_foot_geom_local_mask].min())
        rfoot_min_z[s_i] = float(lower_z[helper.right_foot_geom_local_mask].min())
        lfoot_pos[s_i] = d.xpos[helper.left_foot_body_id]
        rfoot_pos[s_i] = d.xpos[helper.right_foot_body_id]
        com_xy[s_i] = d.subtree_com[1, :2]

        torso_z_axis = d.xmat[helper.torso_body_id].reshape(3, 3)[:, 2]
        cos_tilt = float(np.clip(torso_z_axis[2], -1.0, 1.0))
        torso_tilt_deg[s_i] = math.degrees(math.acos(cos_tilt))

        for ci in helper.candidate_pairs(margin=0.0):
            g1, g2 = int(helper.pairs[ci, 0]), int(helper.pairs[ci, 1])
            dist = float(mujoco.mj_geomDistance(m, d, g1, g2, 0.05, None))
            depth = max(0.0, -dist - float(helper.pair_baseline[ci]))
            if depth <= 0.0:
                continue
            if helper.pair_is_arm[ci]:
                if depth > arm_depths[s_i]:
                    arm_depths[s_i] = depth
                if depth > worst_arm_pair_depth:
                    worst_arm_pair_depth = depth
                    b1 = m.body(int(m.geom_bodyid[g1])).name
                    b2 = m.body(int(m.geom_bodyid[g2])).name
                    worst_arm_pair_name = f"{b1}<->{b2}"
            else:
                if depth > lower_depths[s_i]:
                    lower_depths[s_i] = depth

    arm_coll_ratio = float(np.mean(arm_depths > coll_threshold_m))
    arm_coll_max_mm = float(arm_depths.max() * 1000.0)
    arm_coll_mean_mm = float(arm_depths.mean() * 1000.0)
    lower_coll_ratio = float(np.mean(lower_depths > coll_threshold_m))
    lower_coll_max_mm = float(lower_depths.max() * 1000.0)
    lower_coll_mean_mm = float(lower_depths.mean() * 1000.0)

    ground_pen = np.maximum(0.0, -min_all_z) * 1000.0
    ground_pen_max_mm = float(ground_pen.max())
    ground_pen_p95_mm = float(np.percentile(ground_pen, 95))

    disallowed_ground_mask = min_disallowed_z < 0.015
    disallowed_ground_ratio = float(np.mean(disallowed_ground_mask))

    non_foot_floor_mask = min_disallowed_z < 0.025
    low_pelvis_mask = pelvis_z < 0.25
    high_tilt_mask = torso_tilt_deg > 60.0
    floating_mask = min_foot_z > 0.040
    floating_ratio = float(np.mean(floating_mask))
    flight_spans = _continuous_spans(floating_mask)
    flight_fit_rmse_m = _flight_fit_rmse(
        qpos[sample_idx, 2],
        flight_spans,
        dt_sample,
        float(m.opt.gravity[2]),
    )

    slip_speeds = support_foot_slip_speeds(
        np.stack([lfoot_pos[:, :2], rfoot_pos[:, :2]], axis=1),
        np.column_stack([lfoot_min_z, rfoot_min_z]),
        dt_sample,
    )
    foot_slip_p90 = float(np.percentile(slip_speeds, 90)) if slip_speeds.size else 0.0

    balanced_frames = 0
    stance_frames = 0
    feet_only_balanced = 0
    feet_only_stance = 0
    sample_root_horiz = np.zeros(n_s, dtype=np.float64)
    if n_s > 1:
        s_diff = np.linalg.norm(np.diff(qpos[sample_idx, :2], axis=0), axis=1) / dt_sample
        sample_root_horiz[:-1] = s_diff
        sample_root_horiz[-1] = s_diff[-1]

    for s_i in range(n_s):
        l_on = lfoot_min_z[s_i] < 0.025
        r_on = rfoot_min_z[s_i] < 0.025
        if not (l_on or r_on):
            continue
        stance_frames += 1
        if l_on and r_on:
            a, b = lfoot_pos[s_i, :2], rfoot_pos[s_i, :2]
            ab = b - a
            denom = float(np.dot(ab, ab))
            t_proj = (
                float(np.clip(np.dot(com_xy[s_i] - a, ab) / denom, 0.0, 1.0))
                if denom > 1e-8
                else 0.0
            )
            dist_xy = float(np.linalg.norm(com_xy[s_i] - (a + t_proj * ab)))
        else:
            foot_xy = lfoot_pos[s_i, :2] if l_on else rfoot_pos[s_i, :2]
            dist_xy = float(np.linalg.norm(com_xy[s_i] - foot_xy))
        is_bal = dist_xy <= 0.12
        if is_bal:
            balanced_frames += 1
        if min_disallowed_z[s_i] >= 0.040 and sample_root_horiz[s_i] < 0.8:
            feet_only_stance += 1
            if is_bal:
                feet_only_balanced += 1

    est_balance_ratio = float(balanced_frames / stance_frames) if stance_frames > 0 else 0.0
    feet_only_balance_ratio = (
        float(feet_only_balanced / feet_only_stance) if feet_only_stance > 0 else 1.0
    )

    if (
        _max_span_seconds(non_foot_floor_mask, dt_sample) >= 0.20
        or _max_span_seconds(low_pelvis_mask, dt_sample) >= 0.25
        or _max_span_seconds(high_tilt_mask, dt_sample) >= 0.15
    ):
        domain = "ground_contact_out_of_domain"
    elif (
        max_root_horiz_speed > 1.2
        or max_root_vert_speed > 1.0
        or _max_span_seconds(floating_mask, dt_sample) >= 0.08
    ):
        domain = "high_dynamic"
    else:
        domain = "standard_flat"

    reasons: list[str] = []
    if duration_s < 0.20:
        reasons.append("too_short")
    if max_root_step_m > 0.15:
        reasons.append(f"root_teleport_{max_root_step_m:.3f}m")
    if sc.max_joint_vel_rads > 0.0 and max_joint_vel > sc.max_joint_vel_rads:
        reasons.append(f"joint_vel_spike_{max_joint_vel:.1f}rads")
    if sc.max_arm_vel_rads > 0.0 and max_arm_vel > sc.max_arm_vel_rads:
        reasons.append(f"arm_vel_spike_{max_arm_vel:.1f}rads")
    if sc.max_raw_arm_coll_mm > 0.0 and arm_coll_max_mm > sc.max_raw_arm_coll_mm:
        reasons.append(f"severe_raw_arm_coll_{arm_coll_max_mm:.1f}mm")
    if sc.max_arm_limit_ratio > 0.0 and arm_limit_ratio > sc.max_arm_limit_ratio:
        reasons.append(f"arm_limit_saturated_{arm_limit_ratio:.2f}")
    if lower_coll_max_mm > 25.0 and lower_coll_ratio > 0.05:
        reasons.append(f"severe_lower_coll_{lower_coll_max_mm:.1f}mm")
    ground_pen_reject_mm = 160.0 if domain == "ground_contact_out_of_domain" else 45.0
    if ground_pen_p95_mm > ground_pen_reject_mm:
        reasons.append(f"severe_ground_pen_{ground_pen_p95_mm:.1f}mm")
    if domain == "standard_flat" and disallowed_ground_ratio > 0.15:
        reasons.append(f"flat_disallowed_ground_{disallowed_ground_ratio:.2f}")
    if (
        domain != "ground_contact_out_of_domain"
        and floating_ratio > 0.15
        and flight_fit_rmse_m > 0.045
    ):
        reasons.append(f"unphysical_floating_{flight_fit_rmse_m:.3f}m")
    if (
        sc.min_feet_only_balance_ratio > 0.0
        and feet_only_stance >= max(8, int(round(0.4 * sample_hz)))
        and feet_only_balance_ratio < sc.min_feet_only_balance_ratio
    ):
        reasons.append(f"unsupported_air_pose_{feet_only_balance_ratio:.2f}")
    if sc.exclude_props and matched_prop is not None:
        reasons.append(f"semantic_prop_excluded_{matched_prop}")

    pen_arm = min(45.0, arm_coll_mean_mm * 1.4 + max(0.0, arm_coll_max_mm - 5.0) * 0.35)
    pen_lower = min(30.0, lower_coll_mean_mm * 2.5 + lower_coll_max_mm * 0.5)
    pen_lower_lim = min(15.0, lower_limit_max_deg * 0.4 + lower_limit_ratio * 8.0)
    pen_arm_lim = min(8.0, arm_limit_max_deg * 0.2 + arm_limit_ratio * 4.0)
    pen_ground = min(15.0, max(0.0, ground_pen_p95_mm - 5.0) * 0.4)
    pen_vel = min(12.0, max(0.0, p99_joint_vel - 15.0) * 0.6)
    pen_slip = min(5.0, max(0.0, foot_slip_p90 - 0.15) * 3.0)
    quality_score = float(
        max(
            0.0,
            100.0
            - pen_arm
            - pen_lower
            - pen_lower_lim
            - pen_arm_lim
            - pen_ground
            - pen_vel
            - pen_slip,
        )
    )

    if reasons:
        tier = "hard_reject"
        quality_score = min(quality_score, 10.0)
    elif arm_coll_max_mm <= 1.0 and arm_coll_ratio == 0.0:
        tier = "clean_ready"
    else:
        tier = "needs_arm_clean"

    return ClipMetrics(
        name=name,
        content_name=content_name,
        path=str(path),
        frames=n_frames,
        fps=fps,
        duration_s=round(duration_s, 3),
        sample_frames=n_s,
        domain=domain,
        tier=tier,
        hard_reject_reasons=";".join(reasons),
        quality_score=round(quality_score, 2),
        arm_coll_ratio=round(arm_coll_ratio, 4),
        arm_coll_max_mm=round(arm_coll_max_mm, 2),
        arm_coll_mean_mm=round(arm_coll_mean_mm, 2),
        arm_coll_worst_pair=worst_arm_pair_name,
        lower_coll_ratio=round(lower_coll_ratio, 4),
        lower_coll_max_mm=round(lower_coll_max_mm, 2),
        lower_coll_mean_mm=round(lower_coll_mean_mm, 2),
        ground_pen_max_mm=round(ground_pen_max_mm, 2),
        ground_pen_p95_mm=round(ground_pen_p95_mm, 2),
        disallowed_ground_ratio=round(disallowed_ground_ratio, 4),
        floating_ratio=round(floating_ratio, 4),
        flight_fit_rmse_m=round(flight_fit_rmse_m, 4),
        foot_slip_p90_mps=round(foot_slip_p90, 3),
        lower_limit_ratio=round(lower_limit_ratio, 4),
        lower_limit_max_deg=round(lower_limit_max_deg, 2),
        arm_limit_ratio=round(arm_limit_ratio, 4),
        arm_limit_max_deg=round(arm_limit_max_deg, 2),
        max_joint_vel_rads=round(max_joint_vel, 2),
        max_arm_vel_rads=round(max_arm_vel, 2),
        p99_joint_vel_rads=round(p99_joint_vel, 2),
        max_root_step_m=round(max_root_step_m, 4),
        max_root_horiz_speed_mps=round(max_root_horiz_speed, 3),
        max_root_vert_speed_mps=round(max_root_vert_speed, 3),
        max_torso_tilt_deg=round(float(torso_tilt_deg.max()), 1),
        est_balance_ratio=round(est_balance_ratio, 4),
        feet_only_balance_ratio=round(feet_only_balance_ratio, 4),
        has_prop_keyword=has_prop_keyword,
        reordered_joints=archive.reordered,
        elapsed_s=round(time.perf_counter() - started, 3),
    )


def _continuous_spans(mask: NDArray[np.bool_]) -> list[tuple[int, int]]:
    if mask.size == 0:
        return []
    padded = np.concatenate(([False], mask, [False])).astype(np.int8)
    edges = np.diff(padded)
    starts = np.flatnonzero(edges == 1)
    ends = np.flatnonzero(edges == -1)
    return [(int(s), int(e)) for s, e in zip(starts, ends)]


def _max_span_seconds(mask: NDArray[np.bool_], dt: float) -> float:
    spans = _continuous_spans(mask)
    if not spans:
        return 0.0
    return max((e - s) * dt for s, e in spans)


def _flight_fit_rmse(
    z_vals: Array, spans: list[tuple[int, int]], dt: float, gravity_z: float
) -> float:
    worst_rmse = 0.0
    for s, e in spans:
        length = e - s
        if length < 4:
            continue
        t = np.arange(length, dtype=np.float64) * dt
        y = z_vals[s:e] - 0.5 * gravity_z * (t**2)
        design = np.column_stack((np.ones(length), t))
        coef, *_ = np.linalg.lstsq(design, y, rcond=None)
        pred = design @ coef
        rmse = float(np.sqrt(np.mean((y - pred) ** 2)))
        worst_rmse = max(worst_rmse, rmse)
    return worst_rmse


def match_prop_keyword(name: str, keywords: tuple[str, ...] = DEFAULT_PROP_KEYWORDS) -> str | None:
    """Match external-prop tokens on word boundaries (avoids 'car' matching 'scared' or 'cartwheel')."""
    tokens = set(re.findall(r"[a-z]+", name.lower()))
    for kw in keywords:
        if kw in tokens:
            return kw
    return None
