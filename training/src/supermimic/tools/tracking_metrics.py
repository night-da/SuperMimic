"""Amplitude, contact and motor diagnostics for Q1 tracking rollouts."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import mujoco
import numpy as np
from numpy.typing import NDArray

Array = NDArray[np.float64]
EPS = 1e-9


def ratio(numerator: float, denominator: float) -> float | None:
    return float(numerator / denominator) if denominator > EPS else None


def joint_tracking(
    actual: Array, goal: Array, *, dt: float, max_lag_ms: float
) -> dict[str, float | None]:
    actual_centered = actual - actual.mean(axis=0)
    goal_centered = goal - goal.mean(axis=0)
    energy = float(np.sum(goal_centered**2))
    metrics = {
        "rmse_deg": float(np.rad2deg(np.sqrt(np.mean((actual - goal) ** 2)))),
        "reference_std_deg": float(np.rad2deg(np.sqrt(np.mean(np.var(goal, axis=0))))),
        "std_ratio": ratio(np.linalg.norm(actual_centered), np.linalg.norm(goal_centered)),
        "ptp_ratio": ratio(
            np.linalg.norm(np.ptp(actual, axis=0)), np.linalg.norm(np.ptp(goal, axis=0))
        ),
        "gain": float(np.sum(actual_centered * goal_centered) / energy) if energy > EPS else None,
        "best_lag_ms": None,
        "aligned_correlation": None,
    }
    radius = min(int(max_lag_ms / (dt * 1000) + EPS), max(0, (len(goal) - 3) // 4))
    target = goal[radius : len(goal) - radius]
    target = target - target.mean(axis=0)
    scores: list[tuple[float, int]] = []
    for lag in range(-radius, radius + 1):
        observed = actual[radius + lag : len(actual) - radius + lag]
        observed = observed - observed.mean(axis=0)
        denom = np.linalg.norm(target) * np.linalg.norm(observed)
        if denom > EPS:
            scores.append((float(np.clip(np.sum(target * observed) / denom, -1.0, 1.0)), lag))
    if scores:
        score, lag = max(scores, key=lambda value: (round(value[0], 12), -abs(value[1])))
        metrics["best_lag_ms"] = round(lag * dt * 1000, 6)
        metrics["aligned_correlation"] = score
    return metrics


def root_tracking(actual: Array, goal: Array) -> dict[str, float | None]:
    def movement(qpos: Array) -> tuple[float, float, float]:
        xy = qpos[:, :2]
        return (
            float(np.linalg.norm(np.diff(xy, axis=0), axis=1).sum()),
            float(np.linalg.norm(xy[-1] - xy[0])),
            float(np.ptp(qpos[:, 2]) * 100),
        )

    path, net, z = movement(actual)
    goal_path, goal_net, goal_z = movement(goal)
    xy_error = np.linalg.norm(actual[:, :2] - goal[:, :2], axis=1) * 100
    return {
        "path_length_m": path,
        "reference_path_length_m": goal_path,
        "path_length_ratio": ratio(path, goal_path),
        "net_displacement_m": net,
        "reference_net_displacement_m": goal_net,
        "net_displacement_ratio": ratio(net, goal_net),
        "xy_mean_error_cm": float(xy_error.mean()),
        "xy_max_error_cm": float(xy_error.max()),
        "z_amplitude_cm": z,
        "reference_z_amplitude_cm": goal_z,
    }


@dataclass
class FootTrace:
    heights_m: Array
    slip_mps: Array
    up_z: Array


class FootKinematics:
    """Find the lowest point of each Q1 foot collision geom using MuJoCo FK."""

    def __init__(self, model: mujoco.MjModel):
        self.model = model
        self.data = mujoco.MjData(model)
        self.feet = tuple(
            tuple(
                geom
                for geom in range(model.ngeom)
                if model.geom_bodyid[geom] == model.body(f"{side}_ankle_roll_link").id
                and (model.geom_contype[geom] or model.geom_conaffinity[geom])
            )
            for side in ("left", "right")
        )
        if not all(self.feet):
            raise ValueError("The Q1 XML needs collision geoms on both feet")
        self.mesh_vertices = {}
        for geom in (*self.feet[0], *self.feet[1]):
            if model.geom_type[geom] == mujoco.mjtGeom.mjGEOM_MESH:
                mesh = model.geom_dataid[geom]
                start = model.mesh_vertadr[mesh]
                self.mesh_vertices[geom] = model.mesh_vert[start : start + model.mesh_vertnum[mesh]]
        floor = model.geom("floor").id
        if model.geom_type[floor] != mujoco.mjtGeom.mjGEOM_PLANE:
            raise ValueError("The Q1 tracking diagnostics expect a flat floor")
        self.floor_z = float(model.geom_pos[floor, 2])

    def lowest(self, geoms: tuple[int, ...], positions: Array, rotations: Array):
        candidates = []
        for geom in geoms:
            vertical = rotations[geom, 2]
            size = self.model.geom_size[geom]
            kind = self.model.geom_type[geom]
            if geom in self.mesh_vertices:
                vertices = self.mesh_vertices[geom]
                heights = vertices @ vertical
                local = vertices[np.isclose(heights, heights.min(), rtol=0, atol=EPS)].mean(axis=0)
            elif kind == mujoco.mjtGeom.mjGEOM_BOX:
                local = -np.sign(vertical) * size
            elif kind in (mujoco.mjtGeom.mjGEOM_SPHERE, mujoco.mjtGeom.mjGEOM_CAPSULE):
                local = -vertical * size[0]
                if kind == mujoco.mjtGeom.mjGEOM_CAPSULE:
                    local[2] -= np.sign(vertical[2]) * size[1]
            else:
                raise ValueError(f"Unsupported Q1 foot geom type: {kind}")
            world = positions[geom] + rotations[geom] @ local
            candidates.append((float(world[2] - self.floor_z), geom, local, world))
        return min(candidates, key=lambda candidate: candidate[0])

    def sample(self, qpos: Array, *, dt: float, stance_m: float) -> FootTrace:
        heights = np.empty((len(qpos), 2))
        slip = np.full((len(qpos), 2), np.nan)
        up_z = np.empty(len(qpos))
        previous = []
        for frame, pose in enumerate(qpos):
            self.data.qpos[:] = pose
            mujoco.mj_kinematics(self.model, self.data)
            positions = self.data.geom_xpos
            rotations = self.data.geom_xmat.reshape(-1, 3, 3)
            up_z[frame] = self.data.xmat[1, 8]
            samples = [self.lowest(foot, positions, rotations) for foot in self.feet]
            for side, sample in enumerate(samples):
                heights[frame, side] = sample[0]
                if frame and max(sample[0], previous[side][0]) <= stance_m:
                    _, geom, local, point = previous[side]
                    moved = positions[geom] + rotations[geom] @ local
                    slip[frame, side] = np.linalg.norm((moved - point)[:2]) / dt
            previous = samples
        return FootTrace(heights, slip, up_z)


def flight_metrics(trace: FootTrace, *, dt: float, clearance_m: float) -> dict[str, Any]:
    airborne = np.all(trace.heights_m > clearance_m, axis=1)
    edges = np.diff(np.r_[False, airborne, False].astype(int))
    starts, ends = np.flatnonzero(edges == 1), np.flatnonzero(edges == -1)
    runs = [
        {
            "takeoff_ms": float(start * dt * 1000) if start else None,
            "landing_ms": float(end * dt * 1000) if end < len(airborne) else None,
            "duration_ms": float((end - start) * dt * 1000),
        }
        for start, end in zip(starts, ends, strict=True)
    ]
    return {
        "flight_frames": int(airborne.sum()),
        "flight_ms": float(airborne.sum() * dt * 1000),
        "max_both_feet_clearance_mm": (
            float(np.min(trace.heights_m, axis=1).max() * 1000) if len(trace.heights_m) else None
        ),
        "events": runs,
    }


def event_error_ms(reference: dict[str, Any], tracking: dict[str, Any], kind: str) -> float | None:
    goals = [event[kind] for event in reference["events"] if event[kind] is not None]
    actual = [event[kind] for event in tracking["events"] if event[kind] is not None]
    if not goals or not actual:
        return None
    return float(actual[0] - goals[0])


def slip_metrics(slip_mps: Array) -> dict[str, float | int | None]:
    valid = slip_mps[np.isfinite(slip_mps)]
    return {
        "samples": len(valid),
        "sample_count": len(valid),
        "median_mps": float(np.median(valid)) if len(valid) else None,
        "p90_mps": float(np.percentile(valid, 90)) if len(valid) else None,
    }


def contact_slip_metrics(
    force_n: Array, slip_mps: Array, *, min_force_n: float = 5.0
) -> dict[str, float | int | None]:
    if force_n.shape != slip_mps.shape:
        raise ValueError("Contact force and slip arrays must have matching shapes")
    return slip_metrics(np.where(force_n > min_force_n, slip_mps, np.nan))


def actuation_metrics(
    raw: Array,
    applied_torque: Array,
    bounds: Array | None,
    targets: Array,
    reference: Array,
    actions: Array,
) -> dict[str, float | None]:
    values: dict[str, float | None] = {
        "torque_sat_ratio": None,
        "sat_peak_excess_ratio": None,
        "zero_direction_limit_ratio": None,
        "motor_clipped_ratio": float(
            np.any(np.abs(raw - applied_torque) > 1e-6, axis=(1, 2)).mean()
        ),
        "pd_target_ref_rmse_deg": float(
            np.rad2deg(np.sqrt(np.mean((targets - reference[:, None]) ** 2)))
        ),
        "pd_target_std_ratio": ratio(
            np.linalg.norm(targets.mean(axis=1).std(axis=0)),
            np.linalg.norm(reference.std(axis=0)),
        ),
        "action_delta_l2_p90": float(
            np.percentile(np.linalg.norm(np.diff(actions, axis=0), axis=1), 90)
        )
        if len(actions) > 1
        else None,
    }
    if bounds is not None:
        cap = np.where(raw >= 0, bounds[..., 1], -bounds[..., 0])
        magnitude = np.abs(raw)
        saturated = (magnitude > 1e-6) & (magnitude >= cap - 1e-6)
        values["torque_sat_ratio"] = float(np.any(saturated, axis=(1, 2)).mean())
        blocked = (cap <= 1e-6) & (magnitude > 1e-6)
        values["zero_direction_limit_ratio"] = float(np.any(blocked, axis=(1, 2)).mean())
        available = cap > 1e-6
        if np.any(available):
            values["sat_peak_excess_ratio"] = max(
                0.0, float(np.max(magnitude[available] / cap[available] - 1))
            )
    return values
