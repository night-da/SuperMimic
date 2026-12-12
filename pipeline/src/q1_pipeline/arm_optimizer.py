"""Single-motion upper-body collision optimization."""

from __future__ import annotations

import math
import time
from dataclasses import dataclass
from pathlib import Path

import mujoco
import numpy as np
from numpy.typing import NDArray
from scipy.optimize import minimize
from scipy.signal import savgol_filter

from q1_pipeline.geometry import Q1ModelHelper

Array = NDArray[np.float64]


@dataclass(frozen=True)
class CleanConfig:
    margin_m: float = 0.008
    max_delta_deg: float = 25.0
    roll_delta_scale: float = 1.0
    limit_margin_deg: float = 0.5

    w_coll: float = 4000.0
    w_track_pitch: float = 1.0
    w_track_roll: float = 0.35
    w_track_yaw: float = 1.0
    w_track_elbow: float = 1.2
    w_vel: float = 12.0
    w_acc: float = 40.0

    max_iters: int = 45
    pad_seconds: float = 0.24
    smooth_arm: bool = True
    calibrate_root_z: bool = False
    max_root_z_shift_m: float = 0.030

    pass_residual_mm: float = 1.0
    partial_residual_mm: float = 8.0
    max_arm_vel_rads: float = 18.0


@dataclass
class CleanReport:
    name: str
    input_path: str
    output_path: str
    frames: int
    fps: float
    status: str

    active_windows: int
    active_frames: int
    arm_coll_frames_before: int
    arm_coll_frames_after: int
    arm_coll_max_mm_before: float
    arm_coll_max_mm_after: float
    arm_coll_mean_mm_before: float
    arm_coll_mean_mm_after: float
    verify_xml_arm_coll_frames: int
    verify_xml_arm_coll_max_mm: float

    max_arm_delta_deg: float
    mean_arm_delta_deg: float
    max_arm_vel_before: float
    max_arm_vel_after: float
    max_hand_disp_mm: float
    mean_hand_disp_mm: float
    max_elbow_disp_mm: float
    max_com_xy_shift_mm: float

    arm_limit_max_deg_before: float
    arm_limit_max_deg_after: float
    root_z_shift_mm: float
    lower_body_max_diff: float
    elapsed_s: float


def clean_single_motion(
    helper: Q1ModelHelper,
    input_path: Path,
    output_path: Path | None,
    cfg: CleanConfig,
    name: str | None = None,
    verify_helper: Q1ModelHelper | None = None,
) -> CleanReport:
    started = time.perf_counter()
    archive = helper.load_motion(input_path)
    q_orig = archive.qpos
    fps = archive.fps
    n_frames = len(q_orig)
    clip_name = name or input_path.stem

    arm_qidx = helper.arm_qpos_idx
    arm_ranges = helper.joint_ranges[helper.arm_joint_local_idx]
    lim_margin = math.radians(cfg.limit_margin_deg)
    xml_lo = arm_ranges[:, 0] + lim_margin
    xml_hi = arm_ranges[:, 1] - lim_margin

    arm_over_before = np.maximum(
        0.0,
        np.maximum(arm_ranges[:, 0] - q_orig[:, arm_qidx], q_orig[:, arm_qidx] - arm_ranges[:, 1]),
    )
    arm_limit_max_deg_before = float(math.degrees(arm_over_before.max()))

    depths_before, active_mask = _measure_arm_collisions(
        helper, q_orig, coll_thresh_m=0.001, active_margin_m=cfg.margin_m + 0.004
    )
    coll_frames_before = int(np.sum(depths_before > 0.001))
    coll_max_mm_before = float(depths_before.max() * 1000.0)
    coll_mean_mm_before = float(depths_before.mean() * 1000.0)

    q_out = q_orig.copy()
    q_out[:, arm_qidx] = np.clip(q_out[:, arm_qidx], xml_lo, xml_hi)
    q_anchor_all = q_out[:, arm_qidx].copy()

    pad = max(6, int(round(cfg.pad_seconds * fps)))
    windows = _merge_windows(active_mask, pad=pad, n_total=n_frames)
    w_track, delta_max, outward_dir = _arm_joint_weights(helper, cfg)

    active_frames = 0
    for s, e in windows:
        active_frames += e - s
        q_out[s:e, arm_qidx] = _optimize_arm_window(
            helper=helper,
            qpos_full=q_out,
            start=s,
            end=e,
            fps=fps,
            cfg=cfg,
            depths_before=depths_before,
            w_track=w_track,
            delta_max=delta_max,
            outward_dir=outward_dir,
            q_anchor_full=q_anchor_all[s:e],
        )

    if fps > 60.0 and windows:
        d_mid, _ = _measure_arm_collisions(
            helper, q_out, coll_thresh_m=0.001, active_margin_m=0.005
        )
        rem_mask = d_mid > 0.0009
        if np.any(rem_mask):
            rem_windows = _merge_windows(
                rem_mask, pad=max(4, int(round(0.08 * fps))), n_total=n_frames
            )
            for s, e in rem_windows:
                q_out[s:e, arm_qidx] = _optimize_arm_window(
                    helper=helper,
                    qpos_full=q_out,
                    start=s,
                    end=e,
                    fps=fps,
                    cfg=cfg,
                    depths_before=d_mid,
                    w_track=w_track,
                    delta_max=delta_max,
                    outward_dir=outward_dir,
                    force_full_rate=True,
                    q_anchor_full=q_anchor_all[s:e],
                )

    if cfg.smooth_arm and windows:
        candidate = q_out.copy()
        candidate[:, arm_qidx] = _smooth_arm_correction(
            q_anchor_all, q_out[:, arm_qidx], xml_lo, xml_hi, fps, delta_max=delta_max
        )
        d_cand, _ = _measure_arm_collisions(
            helper, candidate, coll_thresh_m=0.001, active_margin_m=0.005
        )
        d_raw, _ = _measure_arm_collisions(
            helper, q_out, coll_thresh_m=0.001, active_margin_m=0.005
        )
        if float(d_cand.max()) <= float(d_raw.max()) + 0.0008:
            q_out = candidate

    root_z_shift_m = 0.0
    if cfg.calibrate_root_z:
        q_out, root_z_shift_m = _calibrate_root_z(helper, q_out, cfg.max_root_z_shift_m)

    lower_mask = np.ones(helper.model.nq, dtype=np.bool_)
    lower_mask[arm_qidx] = False
    if cfg.calibrate_root_z:
        lower_mask[2] = False
    lower_body_max_diff = float(np.max(np.abs(q_out[:, lower_mask] - q_orig[:, lower_mask])))
    if lower_body_max_diff > 1e-12:
        raise AssertionError(f"Lower-body invariance violated: {lower_body_max_diff}")

    depths_after, _ = _measure_arm_collisions(
        helper, q_out, coll_thresh_m=0.001, active_margin_m=0.005
    )
    coll_frames_after = int(np.sum(depths_after > 0.001))
    coll_max_mm_after = float(depths_after.max() * 1000.0)
    coll_mean_mm_after = float(depths_after.mean() * 1000.0)

    verify_coll_frames = 0
    verify_coll_max_mm = 0.0
    if verify_helper is not None:
        v_depths, _ = _measure_arm_collisions(
            verify_helper, q_out, coll_thresh_m=0.001, active_margin_m=0.005
        )
        verify_coll_frames = int(np.sum(v_depths > 0.001))
        verify_coll_max_mm = float(v_depths.max() * 1000.0)

    arm_delta_deg = np.degrees(np.abs(q_out[:, arm_qidx] - q_orig[:, arm_qidx]))
    max_arm_delta_deg = float(arm_delta_deg.max())
    mean_arm_delta_deg = float(arm_delta_deg.mean())
    if n_frames > 1:
        max_arm_vel_before = float(np.max(np.abs(np.diff(q_orig[:, arm_qidx], axis=0)) * fps))
        max_arm_vel_after = float(np.max(np.abs(np.diff(q_out[:, arm_qidx], axis=0)) * fps))
    else:
        max_arm_vel_before = 0.0
        max_arm_vel_after = 0.0
    max_hand_mm, mean_hand_mm, max_elbow_mm, max_com_xy_mm = _measure_cartesian_and_com_drift(
        helper, q_orig, q_out, fps
    )

    arm_over_after = np.maximum(
        0.0,
        np.maximum(arm_ranges[:, 0] - q_out[:, arm_qidx], q_out[:, arm_qidx] - arm_ranges[:, 1]),
    )
    arm_limit_max_deg_after = float(math.degrees(arm_over_after.max()))

    dual_ok = (verify_helper is None) or (verify_coll_max_mm <= cfg.pass_residual_mm)
    delta_cap = cfg.max_delta_deg * max(1.0, cfg.roll_delta_scale) + 0.5
    delta_ok = max_arm_delta_deg <= delta_cap
    vel_ok = (cfg.max_arm_vel_rads <= 0.0) or (max_arm_vel_after <= cfg.max_arm_vel_rads)
    worst_after = max(coll_max_mm_after, verify_coll_max_mm if verify_helper is not None else 0.0)

    if (
        coll_max_mm_before <= cfg.pass_residual_mm
        and coll_frames_before == 0
        and dual_ok
        and delta_ok
        and vel_ok
    ):
        status = "already_clean"
    elif coll_max_mm_after <= cfg.pass_residual_mm and dual_ok and delta_ok and vel_ok:
        status = "cleaned_pass"
    elif (
        delta_ok
        and vel_ok
        and worst_after <= cfg.partial_residual_mm
        and coll_max_mm_after < max(coll_max_mm_before * 0.6, cfg.partial_residual_mm)
    ):
        status = "cleaned_partial"
    else:
        status = "fuse_blocked"

    out_str = ""
    if output_path is not None:
        out_str = str(output_path)
        helper.save_motion(
            archive,
            q_out,
            output_path,
            extra_metadata={
                "q1_clean_method": "frozen_lower_body_arm_proj_v2_1",
                "q1_clean_status": status,
                "q1_clean_xml": helper.xml_path.name,
                "q1_clean_max_arm_delta_deg": max_arm_delta_deg,
                "q1_clean_max_arm_vel_after": max_arm_vel_after,
                "q1_clean_max_hand_disp_mm": max_hand_mm,
                "q1_clean_max_com_xy_shift_mm": max_com_xy_mm,
                "q1_clean_arm_coll_max_mm_before": coll_max_mm_before,
                "q1_clean_arm_coll_max_mm_after": coll_max_mm_after,
                "q1_clean_verify_xml_max_mm": verify_coll_max_mm,
            },
        )

    return CleanReport(
        name=clip_name,
        input_path=str(input_path),
        output_path=out_str,
        frames=n_frames,
        fps=fps,
        status=status,
        active_windows=len(windows),
        active_frames=active_frames,
        arm_coll_frames_before=coll_frames_before,
        arm_coll_frames_after=coll_frames_after,
        arm_coll_max_mm_before=round(coll_max_mm_before, 2),
        arm_coll_max_mm_after=round(coll_max_mm_after, 2),
        arm_coll_mean_mm_before=round(coll_mean_mm_before, 2),
        arm_coll_mean_mm_after=round(coll_mean_mm_after, 2),
        verify_xml_arm_coll_frames=verify_coll_frames,
        verify_xml_arm_coll_max_mm=round(verify_coll_max_mm, 2),
        max_arm_delta_deg=round(max_arm_delta_deg, 2),
        mean_arm_delta_deg=round(mean_arm_delta_deg, 2),
        max_arm_vel_before=round(max_arm_vel_before, 2),
        max_arm_vel_after=round(max_arm_vel_after, 2),
        max_hand_disp_mm=round(max_hand_mm, 2),
        mean_hand_disp_mm=round(mean_hand_mm, 2),
        max_elbow_disp_mm=round(max_elbow_mm, 2),
        max_com_xy_shift_mm=round(max_com_xy_mm, 2),
        arm_limit_max_deg_before=round(arm_limit_max_deg_before, 2),
        arm_limit_max_deg_after=round(arm_limit_max_deg_after, 2),
        root_z_shift_mm=round(root_z_shift_m * 1000.0, 2),
        lower_body_max_diff=lower_body_max_diff,
        elapsed_s=round(time.perf_counter() - started, 3),
    )


def _measure_arm_collisions(
    helper: Q1ModelHelper,
    qpos: Array,
    coll_thresh_m: float = 0.001,
    active_margin_m: float = 0.012,
) -> tuple[Array, NDArray[np.bool_]]:
    n = len(qpos)
    depths = np.zeros(n, dtype=np.float64)
    active = np.zeros(n, dtype=np.bool_)
    for t in range(n):
        helper.pose(qpos[t], with_com=False)
        cands = helper.candidate_arm_pairs(margin=active_margin_m)
        if cands.size == 0:
            continue
        for ci in cands:
            d_eff = helper.arm_pair_clearance(int(ci), active_margin_m + 0.02)
            if d_eff < active_margin_m:
                active[t] = True
            if d_eff < 0.0:
                depth = -d_eff
                if depth > depths[t]:
                    depths[t] = depth
    return depths, active


def _measure_cartesian_and_com_drift(
    helper: Q1ModelHelper,
    q_before: Array,
    q_after: Array,
    fps: float,
) -> tuple[float, float, float, float]:
    stride = max(1, int(round(fps / 25.0)))
    idx = np.arange(0, len(q_before), stride, dtype=np.int32)
    if idx[-1] != len(q_before) - 1:
        idx = np.append(idx, len(q_before) - 1)

    hand_ids = helper.hand_body_ids
    elbow_ids = helper.elbow_body_ids
    d = helper.data

    hand_disps: list[float] = []
    elbow_max = 0.0
    com_xy_max = 0.0

    for t in idx:
        helper.pose(q_before[t], with_com=True)
        h_b = d.xpos[hand_ids].copy() if len(hand_ids) else np.empty((0, 3))
        e_b = d.xpos[elbow_ids].copy() if len(elbow_ids) else np.empty((0, 3))
        c_b = d.subtree_com[1, :2].copy()

        helper.pose(q_after[t], with_com=True)
        h_a = d.xpos[hand_ids] if len(hand_ids) else np.empty((0, 3))
        e_a = d.xpos[elbow_ids] if len(elbow_ids) else np.empty((0, 3))
        c_a = d.subtree_com[1, :2]

        if len(hand_ids):
            hd = np.linalg.norm(h_a - h_b, axis=1) * 1000.0
            hand_disps.extend(hd.tolist())
        if len(elbow_ids):
            ed = float(np.max(np.linalg.norm(e_a - e_b, axis=1)) * 1000.0)
            if ed > elbow_max:
                elbow_max = ed
        cd = float(np.linalg.norm(c_a - c_b) * 1000.0)
        if cd > com_xy_max:
            com_xy_max = cd

    max_hand = float(max(hand_disps)) if hand_disps else 0.0
    mean_hand = float(np.mean(hand_disps)) if hand_disps else 0.0
    return max_hand, mean_hand, elbow_max, com_xy_max


def _merge_windows(active_mask: NDArray[np.bool_], pad: int, n_total: int) -> list[tuple[int, int]]:
    idx = np.flatnonzero(active_mask)
    if idx.size == 0:
        return []
    raw: list[tuple[int, int]] = []
    start = int(idx[0])
    prev = int(idx[0])
    for cur in idx[1:]:
        c = int(cur)
        if c > prev + 1:
            raw.append((max(0, start - pad), min(n_total, prev + 1 + pad)))
            start = c
        prev = c
    raw.append((max(0, start - pad), min(n_total, prev + 1 + pad)))

    merged: list[tuple[int, int]] = []
    for s, e in raw:
        if merged and s <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], e))
        else:
            merged.append((s, e))
    return merged


def _arm_joint_weights(helper: Q1ModelHelper, cfg: CleanConfig) -> tuple[Array, Array, Array]:
    n_arm = len(helper.arm_joint_names)
    w_track = np.ones(n_arm, dtype=np.float64)
    delta_max = np.full(n_arm, math.radians(cfg.max_delta_deg), dtype=np.float64)
    outward_dir = np.zeros(n_arm, dtype=np.float64)
    for i, name in enumerate(helper.arm_joint_names):
        if "shoulder_roll" in name:
            w_track[i] = cfg.w_track_roll
            delta_max[i] *= cfg.roll_delta_scale
            if "left" in name:
                outward_dir[i] = 1.0
            elif "right" in name:
                outward_dir[i] = -1.0
        elif "shoulder_pitch" in name:
            w_track[i] = cfg.w_track_pitch
        elif "shoulder_yaw" in name:
            w_track[i] = cfg.w_track_yaw
        elif "elbow" in name:
            w_track[i] = cfg.w_track_elbow
    return w_track, delta_max, outward_dir


def _optimize_arm_window(
    helper: Q1ModelHelper,
    qpos_full: Array,
    start: int,
    end: int,
    fps: float,
    cfg: CleanConfig,
    depths_before: Array,
    w_track: Array,
    delta_max: Array,
    outward_dir: Array,
    force_full_rate: bool = False,
    q_anchor_full: Array | None = None,
) -> Array:
    m = helper.model
    d = helper.data
    arm_qidx = helper.arm_qpos_idx
    arm_didx = helper.arm_dof_idx
    arm_ranges = helper.joint_ranges[helper.arm_joint_local_idx]
    lim_margin = math.radians(cfg.limit_margin_deg)
    xml_lo = arm_ranges[:, 0] + lim_margin
    xml_hi = arm_ranges[:, 1] - lim_margin

    win_len = end - start
    n_arm = len(arm_qidx)
    q_ref_full = np.clip(qpos_full[start:end, arm_qidx].copy(), xml_lo, xml_hi)
    q_anchor_win = (
        np.clip(q_anchor_full, xml_lo, xml_hi) if q_anchor_full is not None else q_ref_full
    )

    stride = (
        1
        if force_full_rate
        else (max(1, int(round(fps / 45.0))) if fps > 60.0 and win_len > 12 else 1)
    )
    sub_idx = np.arange(0, win_len, stride, dtype=np.int32)
    if sub_idx[-1] != win_len - 1:
        sub_idx = np.append(sub_idx, win_len - 1)
    sub_len = len(sub_idx)

    q_ref = q_ref_full[sub_idx]
    q_anchor = q_anchor_win[sub_idx]
    q_base_win = qpos_full[start + sub_idx].copy()

    envelope = np.ones((sub_len, 1), dtype=np.float64)
    ramp = min(5, sub_len // 4)
    if ramp > 0:
        if start > 0:
            envelope[:ramp, 0] = np.linspace(0.0, 1.0, ramp, endpoint=False)
        if end < len(qpos_full):
            envelope[-ramp:, 0] = np.linspace(1.0, 0.0, ramp, endpoint=True)

    eff_delta = envelope * delta_max[None, :]
    lo = np.maximum(xml_lo[None, :], q_anchor - eff_delta)
    hi = np.minimum(xml_hi[None, :], q_anchor + eff_delta)
    lo = np.minimum(lo, hi)

    x0 = np.clip(q_ref.copy(), lo, hi)
    sub_depths = depths_before[start + sub_idx]
    deep_mask = sub_depths > 0.010
    if np.any(deep_mask):
        shift = np.clip(sub_depths[:, None] * 4.5, 0.0, 0.22)
        x0[deep_mask] = np.clip(
            x0[deep_mask] + shift[deep_mask] * outward_dir[None, :],
            lo[deep_mask],
            hi[deep_mask],
        )

    jacp1 = np.zeros((3, m.nv), dtype=np.float64)
    jacp2 = np.zeros((3, m.nv), dtype=np.float64)
    fromto = np.zeros(6, dtype=np.float64)
    dist_query_max = cfg.margin_m + 0.03
    q_work = np.empty(m.nq, dtype=np.float64)

    def fun_and_grad(x_flat: Array) -> tuple[float, Array]:
        x = x_flat.reshape(sub_len, n_arm)
        diff = x - q_ref

        cost = 0.5 * float(np.sum((diff * diff) * w_track[None, :]))
        grad = diff * w_track[None, :]

        if sub_len > 1 and cfg.w_vel > 0.0:
            vel = diff[1:] - diff[:-1]
            cost += 0.5 * cfg.w_vel * float(np.sum(vel * vel))
            gv = cfg.w_vel * vel
            grad[1:] += gv
            grad[:-1] -= gv

        if sub_len > 2 and cfg.w_acc > 0.0:
            acc = diff[2:] - 2.0 * diff[1:-1] + diff[:-2]
            cost += 0.5 * cfg.w_acc * float(np.sum(acc * acc))
            ga = cfg.w_acc * acc
            grad[2:] += ga
            grad[1:-1] -= 2.0 * ga
            grad[:-2] += ga

        for t in range(sub_len):
            q_work[:] = q_base_win[t]
            q_work[arm_qidx] = x[t]
            helper.pose(q_work, with_com=True)
            cands = helper.candidate_arm_pairs(margin=cfg.margin_m)
            if cands.size == 0:
                continue
            for ci in cands:
                g1 = int(helper.arm_pairs[ci, 0])
                g2 = int(helper.arm_pairs[ci, 1])
                fromto[:] = 0.0
                dist = float(mujoco.mj_geomDistance(m, d, g1, g2, dist_query_max, fromto))
                d_eff = dist + float(helper.arm_pair_baseline[ci])
                viol = cfg.margin_m - d_eff
                if viol <= 0.0:
                    continue
                cost += 0.5 * cfg.w_coll * viol * viol

                p1 = fromto[:3]
                p2 = fromto[3:]
                sep = p1 - p2
                norm = float(np.linalg.norm(sep))
                if norm > 1e-9:
                    sign = 1.0 if dist >= 0.0 else -1.0
                    normal = (sign / norm) * sep
                else:
                    fallback = d.geom_xpos[g1] - d.geom_xpos[g2]
                    fnorm = float(np.linalg.norm(fallback))
                    if fnorm <= 1e-9:
                        continue
                    normal = fallback / fnorm

                b1 = int(helper.arm_pair_body1[ci])
                mujoco.mj_jac(m, d, jacp1, None, p1, b1)
                dd_dq = normal @ jacp1[:, arm_didx]
                if helper.arm_pair_body2_is_arm[ci]:
                    b2 = int(helper.arm_pair_body2[ci])
                    mujoco.mj_jac(m, d, jacp2, None, p2, b2)
                    dd_dq = dd_dq - (normal @ jacp2[:, arm_didx])

                grad[t] -= cfg.w_coll * viol * dd_dq

        return cost, grad.ravel()

    bounds = list(zip(lo.ravel().tolist(), hi.ravel().tolist()))
    res = minimize(
        fun_and_grad,
        x0.ravel(),
        method="L-BFGS-B",
        jac=True,
        bounds=bounds,
        options={"maxiter": cfg.max_iters, "ftol": 1e-7, "gtol": 1e-5},
    )
    sol_sub = np.clip(res.x.reshape(sub_len, n_arm), lo, hi)
    if stride == 1:
        return sol_sub
    delta_sub = sol_sub - q_anchor
    full_t = np.arange(win_len, dtype=np.float64)
    delta_full = np.empty((win_len, n_arm), dtype=np.float64)
    for j in range(n_arm):
        delta_full[:, j] = np.interp(full_t, sub_idx.astype(np.float64), delta_sub[:, j])
    return np.clip(
        q_anchor_win + np.clip(delta_full, -delta_max[None, :], delta_max[None, :]),
        xml_lo,
        xml_hi,
    )


def _smooth_arm_correction(
    q_ref_arm: Array,
    q_opt_arm: Array,
    xml_lo: Array,
    xml_hi: Array,
    fps: float,
    delta_max: Array | None = None,
) -> Array:
    n = len(q_opt_arm)
    win = int(round(fps * 0.14))
    if win % 2 == 0:
        win += 1
    win = max(5, min(win, n if n % 2 == 1 else n - 1))
    if win < 5 or n < win:
        return np.clip(q_opt_arm, xml_lo, xml_hi)
    delta = q_opt_arm - q_ref_arm
    if float(np.max(np.abs(delta))) < 1e-6:
        return np.clip(q_opt_arm, xml_lo, xml_hi)
    delta_smooth = savgol_filter(delta, window_length=win, polyorder=3, axis=0)
    if delta_max is not None:
        delta_smooth = np.clip(delta_smooth, -delta_max[None, :], delta_max[None, :])
    return np.clip(q_ref_arm + delta_smooth, xml_lo, xml_hi)


def _calibrate_root_z(
    helper: Q1ModelHelper,
    qpos: Array,
    max_shift_m: float,
) -> tuple[Array, float]:
    stride = max(1, len(qpos) // 100)
    foot_min_z: list[float] = []
    for t in range(0, len(qpos), stride):
        helper.pose(qpos[t], with_com=False)
        lower_z = helper.geom_lower_bounds()
        foot_min_z.append(float(lower_z[helper.foot_geom_local_mask].min()))
    if not foot_min_z:
        return qpos, 0.0
    p05 = float(np.percentile(foot_min_z, 5))
    shift = float(np.clip(-p05, -max_shift_m, max_shift_m))
    if abs(shift) < 0.001:
        return qpos, 0.0
    out = qpos.copy()
    out[:, 2] += shift
    return out, shift
