"""Compare Q1 tracking, reference PD and actuator clipping in CPU MuJoCo."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

import mujoco
import numpy as np
import torch

from supermimic.data.motion_library import Q1Motions
from supermimic.envs.robot import Q1Robot, quat_apply, quat_mul
from supermimic.envs.simulator import CpuActuationTrace, Q1Simulator
from supermimic.models import MotionPolicy, goal_features
from supermimic.runners.inference import load_checkpoint_bundle
from supermimic.tools.eval_manifest import ManifestCategories
from supermimic.tools.tracking_metrics import (
    FootKinematics,
    actuation_metrics,
    contact_slip_metrics,
    event_error_ms,
    flight_metrics,
    joint_tracking,
    root_tracking,
    slip_metrics,
)
from supermimic.utils.project_paths import display_path, read_motion_list

DT = 0.02


def joint_groups(names: tuple[str, ...]) -> dict[str, list[int]]:
    groups = {
        key: [i for i, name in enumerate(names) if any(token in name for token in tokens)]
        for key, tokens in {
            "arm": ("shoulder_", "elbow_"),
            "leg": ("hip_", "knee_", "ankle_"),
            "waist": ("waist_",),
            "hip": ("hip_",),
            "knee": ("knee_",),
            "ankle": ("ankle_",),
        }.items()
    }
    if [len(groups[key]) for key in ("arm", "leg", "waist", "hip", "knee", "ankle")] != [
        8,
        12,
        2,
        6,
        2,
        4,
    ]:
        raise ValueError("Unexpected Q1 joint groups")
    return groups


def standing_prefix(
    robot: Q1Robot,
    feet: FootKinematics,
    first: torch.Tensor,
    pose: torch.Tensor,
    frames: int,
    stance_m: float,
) -> torch.Tensor:
    """Build a zero-velocity standing pose and smooth reference approach."""
    stand = pose.clone()
    stand[:2] = first[:2]

    facing = torch.tensor([1.0, 0.0, 0.0])
    first_facing = quat_apply(first[3:7], facing)
    stand_facing = quat_apply(stand[3:7], facing)
    yaw = (
        torch.atan2(first_facing[1], first_facing[0])
        - torch.atan2(stand_facing[1], stand_facing[0])
    ) * 0.5
    yaw_delta = torch.stack((yaw.cos(), yaw.new_zeros(()), yaw.new_zeros(()), yaw.sin()))
    stand[3:7] = quat_mul(yaw_delta, stand[3:7])

    height = feet.sample(stand[None].double().numpy(), dt=DT, stance_m=stance_m).heights_m.min()
    stand[2] += float(0.001 - height)

    target = first[:29].clone()
    if float(stand[3:7] @ target[3:7]) < 0:
        target[3:7] *= -1
    t = torch.linspace(0, 1, frames + 1)
    weight = t**3 * (10 + t * (-15 + 6 * t))
    poses = torch.lerp(stand, target, weight[:, None])
    poses[:, 3:7] /= poses[:, 3:7].norm(dim=1, keepdim=True)

    prefix = first.new_zeros((frames, len(first)))
    prefix[:, :29] = poses[:-1]
    values = poses.double().numpy()
    velocity = np.empty(28, dtype=np.float64)
    for index in range(1, frames):
        mujoco.mj_differentiatePos(
            robot.model, velocity, 2 * DT, values[index - 1], values[index + 1]
        )
        prefix[index, 29:32] = torch.from_numpy(velocity[:3])
        prefix[index, 32:35] = quat_apply(
            prefix[index, 3:7], torch.from_numpy(velocity[3:6]).float()
        )
        prefix[index, 35:57] = torch.from_numpy(velocity[6:])
    return prefix


def make_reference(
    robot: Q1Robot,
    feet: FootKinematics,
    motion: torch.Tensor,
    stand_pose: torch.Tensor | None,
    transition_frames: int,
    hold_frames: int,
    stance_m: float,
) -> torch.Tensor:
    prefix = motion[:0]
    if stand_pose is not None:
        prefix = standing_prefix(robot, feet, motion[0], stand_pose, transition_frames, stance_m)
    hold = motion[-1:].expand(hold_frames, -1).clone()
    hold[:, 29:] = 0
    return torch.cat((prefix, motion, hold))


def condition(sim: Q1Simulator) -> dict[str, float | None]:
    context, layout = sim.context[0], sim.layout
    return {
        "sampled_foot_friction": float(context[layout.friction][0])
        if sim.push_enabled[0]
        else None,
        "torso_added_mass_kg": float(context[layout.torso_added_mass][0]),
        "command_delay_ms": float(context[layout.delay_s][0] * 1000)
        if sim.robot.modeled_action_delay
        else None,
    }


@torch.no_grad()
def roll_out(
    sim: Q1Simulator,
    actor: MotionPolicy | None,
    reference: torch.Tensor,
    *,
    perturbed: bool,
    seed: int,
) -> tuple[torch.Tensor, list[CpuActuationTrace], np.ndarray, dict[str, Any]]:
    robot = sim.robot
    ids = torch.tensor([0])
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        sim.startup_sampled[ids] = False
        sim.reset(ids, reference[:1], randomize=perturbed)
        setup = condition(sim)
        state = sim.state()
        history = robot.observation(state, sim.context)[:, None].repeat(1, 10, 1)

        states = [state[0].clone()]
        traces = []
        actions = []
        pushed_ms = []
        failed_frame = None

        for frame in range(1, len(reference)):
            offsets = torch.arange(frame, frame + 10).clamp(max=len(reference) - 1)
            upcoming = reference[offsets][None]
            if actor is None:
                zero = robot.default_q + sim.context[:, sim.layout.motor_offset]
                action = (upcoming[:, 0, 7:29] - zero) / sim.action_scale
            else:
                action = actor(history, goal_features(robot, upcoming))

            state = sim.step(action, record_actuation=True)
            assert sim.last_cpu_actuation is not None
            traces.append(sim.last_cpu_actuation)
            actions.append(action[0].numpy().copy())
            states.append(state[0].clone())
            if sim.pushed[0]:
                pushed_ms.append(round(frame * DT * 1000, 6))
            if robot.terminated(state, upcoming[:, 0]).item():
                failed_frame = frame
                break

            obs = robot.observation(state, sim.context)
            history = torch.cat((history[:, 1:], obs[:, None]), dim=1)
    return (
        torch.stack(states),
        traces,
        np.stack(actions),
        {**setup, "push_times_ms": pushed_ms, "failed_frame": failed_frame},
    )


def substep_quality(
    traces: list[CpuActuationTrace],
    actions: np.ndarray,
    reference: np.ndarray,
    groups: dict[str, list[int]],
) -> dict[str, Any]:
    if not traces:
        return {}
    raw = np.stack([step.raw_torque[0] for step in traces])
    applied = np.stack([step.motor_torque[0] for step in traces])
    targets = np.stack([step.target_q[0] for step in traces])
    bounds = None
    if traces[0].torque_bounds is not None:
        bounds = np.stack([step.torque_bounds[0] for step in traces])
    return {
        name: actuation_metrics(
            raw[..., joints],
            applied[..., joints],
            None if bounds is None else bounds[:, :, joints, :],
            targets[..., joints],
            reference[:, joints],
            actions[:, joints],
        )
        for name, joints in groups.items()
    }


def score_rollout(
    sim: Q1Simulator,
    feet: FootKinematics,
    actor: MotionPolicy | None,
    reference: torch.Tensor,
    motion_frames: int,
    prefix_frames: int,
    args: argparse.Namespace,
    mode: str,
    seed: int,
) -> dict[str, Any]:
    states, traces, actions, setup = roll_out(
        sim, actor, reference, perturbed=mode == "perturbed", seed=seed
    )
    rollout_qpos = states[:, :29].double().numpy()
    reference_qpos = reference[:, :29].double().numpy()
    end = prefix_frames + motion_frames
    actual = rollout_qpos[prefix_frames:end]
    goal = reference_qpos[prefix_frames:end]

    stance_m = args.stance_clearance_mm / 1000
    flight_m = args.flight_clearance_mm / 1000
    goal_foot = feet.sample(goal, dt=DT, stance_m=stance_m)
    actual_foot = feet.sample(actual, dt=DT, stance_m=stance_m)
    strict_stance_m = args.strict_stance_clearance_mm / 1000
    goal_foot_strict = feet.sample(goal, dt=DT, stance_m=strict_stance_m)
    actual_foot_strict = feet.sample(actual, dt=DT, stance_m=strict_stance_m)
    goal_flight = flight_metrics(goal_foot, dt=DT, clearance_m=flight_m)
    actual_flight = flight_metrics(actual_foot, dt=DT, clearance_m=flight_m)

    finished = len(states) >= end and (
        setup["failed_frame"] is None or setup["failed_frame"] >= end
    )
    hold = None
    if args.hold_seconds > 0:
        tail = rollout_qpos[end:]
        held = feet.sample(tail, dt=DT, stance_m=stance_m)
        hold = bool(
            len(states) == len(reference)
            and setup["failed_frame"] is None
            and len(tail)
            and np.all(np.min(held.heights_m, axis=1) <= stance_m)
            and np.all(held.up_z >= np.cos(np.deg2rad(25)))
            and np.all(np.linalg.norm(states[end:, 29:31].numpy(), axis=1) <= 0.20)
        )

    groups = joint_groups(tuple(sim.robot.joint_names))
    commands_start = max(0, prefix_frames - 1)
    commands_end = max(0, min(end, len(states)) - 1)
    motors = substep_quality(
        traces[commands_start:commands_end],
        actions[commands_start:commands_end],
        reference_qpos[commands_start + 1 : commands_end + 1, 7:29],
        groups,
    )
    contact_force = (
        np.concatenate(
            [step.foot_contact_force_n[0] for step in traces[commands_start:commands_end]]
        )
        if commands_end > commands_start
        else np.empty((0, 2))
    )
    contact_speed = (
        np.concatenate(
            [step.foot_contact_slip_mps[0] for step in traces[commands_start:commands_end]]
        )
        if commands_end > commands_start
        else np.empty((0, 2))
    )
    both = len(actual) > 0
    return {
        "evaluation_mode": mode,
        "seed": seed,
        "controller": "policy" if actor is not None else "reference_pd",
        "start": "standing" if prefix_frames else "rsi",
        "reference_frames": motion_frames,
        "compared_frames": len(actual),
        "completion_ratio": len(actual) / motion_frames,
        "finished": finished,
        "transition_stable": (
            len(states) > prefix_frames
            and (setup["failed_frame"] is None or setup["failed_frame"] > prefix_frames)
        )
        if prefix_frames
        else None,
        "post_motion_hold_stable": hold,
        "landing_stable": (
            bool(hold and any(event["landing_ms"] is not None for event in actual_flight["events"]))
            if hold is not None
            and any(event["landing_ms"] is not None for event in goal_flight["events"])
            else None
        ),
        "joints": {
            key: joint_tracking(
                actual[:, [index + 7 for index in groups[key]]],
                goal[: len(actual), [index + 7 for index in groups[key]]],
                dt=DT,
                max_lag_ms=args.max_lag_ms,
            )
            for key in ("arm", "leg", "waist")
        }
        if both
        else {},
        "root": root_tracking(actual, goal[: len(actual)]) if both else {},
        "flight": {
            "reference": goal_flight,
            "tracking": actual_flight,
            "first_takeoff_error_ms": event_error_ms(goal_flight, actual_flight, "takeoff_ms"),
            "first_landing_error_ms": event_error_ms(goal_flight, actual_flight, "landing_ms"),
        },
        "support_slip": {
            "reference": slip_metrics(goal_foot.slip_mps),
            "tracking": slip_metrics(actual_foot.slip_mps),
            "strict_reference": slip_metrics(goal_foot_strict.slip_mps),
            "strict_tracking": slip_metrics(actual_foot_strict.slip_mps),
            "contact_tracking": contact_slip_metrics(contact_force, contact_speed),
        },
        "motors": motors,
        "condition": setup,
    }


def mean_defined(values) -> float | None:
    valid = [value for value in values if value is not None]
    return float(np.mean(valid)) if valid else None


def aggregate_metrics(records) -> dict[str, float | None]:
    records = list(records)
    keys = sorted(
        {
            key
            for record in records
            for key, value in record.items()
            if value is None or isinstance(value, (float, int))
        }
    )
    return {key: mean_defined(record.get(key) for record in records) for key in keys}


def summary(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    groups = defaultdict(list)
    for row in rows:
        for category in ("all", row["motion_group"]):
            groups[(row["evaluation_mode"], row["controller"], row["start"], category)].append(row)
    return [
        {
            "evaluation_mode": mode,
            "controller": controller,
            "start": start,
            "group": category,
            "count": len(items),
            "seed_count": len({row["seed"] for row in items}),
            "finish_rate": mean_defined(row["finished"] for row in items),
            "finish_rate_by_seed": {
                str(seed): mean_defined(row["finished"] for row in items if row["seed"] == seed)
                for seed in sorted({row["seed"] for row in items})
            },
            "standing_entry_rate": mean_defined(row["transition_stable"] for row in items),
            "landing_stability_rate": mean_defined(row["landing_stable"] for row in items),
            "post_motion_hold_rate": mean_defined(row["post_motion_hold_stable"] for row in items),
            "joints": {
                group: aggregate_metrics(
                    row["joints"].get(group, {})
                    for row in items
                    if group not in ("arm", "leg")
                    or row["joints"].get(group, {}).get("reference_std_deg", 0) >= 2.0
                )
                for group in ("arm", "leg", "waist")
            },
            "root": aggregate_metrics(row["root"] for row in items),
            "flight": {
                "events": aggregate_metrics(
                    {key: value for key, value in row["flight"].items() if key.endswith("_ms")}
                    for row in items
                ),
                **{
                    key: aggregate_metrics(row["flight"][key] for row in items)
                    for key in ("reference", "tracking")
                },
            },
            "support_slip": {
                key: aggregate_metrics(row["support_slip"][key] for row in items)
                for key in (
                    "reference",
                    "tracking",
                    "strict_reference",
                    "strict_tracking",
                    "contact_tracking",
                )
            },
            "motors": {
                group: aggregate_metrics(row["motors"].get(group, {}) for row in items)
                for group in ("hip", "knee", "ankle", "leg", "arm")
            },
            "mean_leg_std_ratio": mean_defined(
                row["joints"].get("leg", {}).get("std_ratio")
                for row in items
                if row["joints"].get("leg", {}).get("reference_std_deg", 0) >= 2.0
            ),
            "mean_leg_lag_ms": mean_defined(
                row["joints"].get("leg", {}).get("best_lag_ms")
                for row in items
                if row["joints"].get("leg", {}).get("reference_std_deg", 0) >= 2.0
            ),
            "mean_leg_torque_sat_ratio": mean_defined(
                row["motors"].get("leg", {}).get("torque_sat_ratio") for row in items
            ),
            "mean_slip_p90_mps": mean_defined(
                row["support_slip"]["tracking"]["p90_mps"] for row in items
            ),
            "mean_contact_slip_p90_mps": mean_defined(
                row["support_slip"]["contact_tracking"]["p90_mps"] for row in items
            ),
        }
        for (mode, controller, start, category), items in sorted(groups.items())
    ]


def diagnose(
    checkpoint_path: Path,
    paths: list[Path],
    args: argparse.Namespace,
    categories: ManifestCategories,
) -> dict[str, Any]:
    bundle = load_checkpoint_bundle(checkpoint_path, device="cpu")
    ckpt, config, robot, actor = bundle.checkpoint, bundle.config, bundle.robot, bundle.actor
    assert actor is not None
    sim = Q1Simulator(
        robot,
        1,
        "cpu",
        config["action_scale"],
        use_tn=config.get("use_tn", False),
        physics_timestep=config.get("physics_timestep"),
    )
    feet = FootKinematics(robot.model)
    motions = Q1Motions(robot, paths, device="cpu", cache_dir=args.output_dir / "motion_cache")
    stand = torch.as_tensor(robot.model.qpos0.copy(), dtype=torch.float32)
    if args.stand_motion is not None:
        stand = Q1Motions(
            robot,
            [args.stand_motion],
            device="cpu",
            cache_dir=args.output_dir / "motion_cache",
        ).load(0)[0, :29]
    modes = ("nominal", "perturbed") if args.eval_mode == "both" else (args.eval_mode,)
    transition_frames = round(args.transition_seconds / DT)
    hold_frames = round(args.hold_seconds / DT)
    controllers = (actor,) if args.policy_only else (actor, None)
    rows = []
    for index, path in enumerate(paths):
        motion = motions.load(index)
        group, source = categories.classify(path)
        content, action_group = categories.classify_action(path)
        for pose in (None, stand):
            goal = make_reference(
                robot,
                feet,
                motion,
                pose,
                transition_frames,
                hold_frames,
                args.stance_clearance_mm / 1000,
            )
            for mode in modes:
                seeds = args.perturbed_seeds if mode == "perturbed" else [args.seed]
                for seed in seeds:
                    for controller in controllers:
                        row = score_rollout(
                            sim,
                            feet,
                            controller,
                            goal,
                            len(motion),
                            transition_frames if pose is not None else 0,
                            args,
                            mode,
                            seed,
                        )
                        rows.append(
                            {
                                "motion": display_path(path),
                                "motion_group": group,
                                "group_source": source,
                                "content_name": content,
                                "action_group": action_group,
                                **row,
                            }
                        )
        print(f"[{index + 1}/{len(paths)}] {checkpoint_path.stem} {path.stem}", flush=True)
    with checkpoint_path.open("rb") as stream:
        checkpoint_hash = hashlib.file_digest(stream, "sha256").hexdigest()
    return {
        "checkpoint": display_path(checkpoint_path),
        "checkpoint_sha256": checkpoint_hash,
        "iteration": int(ckpt.get("iteration", -1)),
        "robot_xml": display_path(bundle.xml_path),
        "asset_sha256": robot.asset_sha256,
        "uses_torque_speed_limits": sim.use_tn,
        "summary": summary(rows),
        "results": rows,
    }


def render_markdown(reports: list[dict[str, Any]]) -> str:
    def fmt(value: float | int | bool | None) -> str:
        if value is None:
            return "—"
        if isinstance(value, bool):
            return "yes" if value else "no"
        return f"{value:.3g}"

    lines = [
        "# Q1 CPU Tracking Diagnosis",
        "",
        "Positive lag means the robot follows late. A dash means unavailable or undefined.",
        "Reference PD commands the joint reference using the same constrained simulator. "
        "Its failure alone is not a proof of dynamic infeasibility.",
        "Landing stability measures completion and the final standstill hold after a detected landing.",
        "The JSON includes full per-joint-group, root, foot and motor metrics per clip and as group means.",
        "Force-confirmed contact slip uses MuJoCo foot-floor contacts above 5 N at physics substeps. "
        "Geometric slip uses 50 Hz samples; the two sampling rates should be interpreted separately.",
        "",
    ]
    for report in reports:
        lines += [
            f"## {report['checkpoint']} (iteration {report['iteration']})",
            "",
            "| Condition | Controller | Start | Group | n | Seeds | Finish | Standing entry | Hold stable | Landing stable | Leg amplitude | Lag (ms) | Leg motor saturation | Contact slip p90 (m/s) |",
            "| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
        for row in report["summary"]:
            labels = [row[key] for key in ("evaluation_mode", "controller", "start", "group")]
            vals = [
                row[key]
                for key in (
                    "count",
                    "seed_count",
                    "finish_rate",
                    "standing_entry_rate",
                    "post_motion_hold_rate",
                    "landing_stability_rate",
                    "mean_leg_std_ratio",
                    "mean_leg_lag_ms",
                    "mean_leg_torque_sat_ratio",
                    "mean_contact_slip_p90_mps",
                )
            ]
            lines.append("| " + " | ".join([*labels, *(fmt(v) for v in vals)]) + " |")
        lines += [
            "",
            "| Motion | Condition | Seed | Controller | Start | Finish | Hold stable | Leg RMSE (deg) | Leg std / ptp / gain | Leg lag (ms) | Actual / target flight (ms) | Peak clearance actual / target (mm) | Slip p90 track / ref 15 mm | Slip p90 track / ref strict | Contact slip p90 (m/s) | Leg motor saturation |",
            "| --- | --- | ---: | --- | --- | --- | --- | ---: | --- | ---: | --- | --- | --- | --- | ---: | ---: |",
        ]
        for row in report["results"]:
            leg = row["joints"].get("leg", {})
            flight = row["flight"]
            legs = " / ".join(fmt(leg.get(key)) for key in ("std_ratio", "ptp_ratio", "gain"))
            flight_pair = " / ".join(
                fmt(flight[key]["flight_ms"]) for key in ("tracking", "reference")
            )
            fields = [
                Path(row["motion"]).name,
                row["evaluation_mode"],
                str(row["seed"]),
                row["controller"],
                row["start"],
                fmt(row["finished"]),
                fmt(row["post_motion_hold_stable"]),
                fmt(leg.get("rmse_deg")),
                legs,
                fmt(leg.get("best_lag_ms")),
                flight_pair,
                " / ".join(
                    fmt(flight[key]["max_both_feet_clearance_mm"])
                    for key in ("tracking", "reference")
                ),
                " / ".join(
                    fmt(row["support_slip"][key]["p90_mps"]) for key in ("tracking", "reference")
                ),
                " / ".join(
                    fmt(row["support_slip"][key]["p90_mps"])
                    for key in ("strict_tracking", "strict_reference")
                ),
                fmt(row["support_slip"]["contact_tracking"]["p90_mps"]),
                fmt(row["motors"].get("leg", {}).get("torque_sat_ratio")),
            ]
            lines.append("| " + " | ".join(fields) + " |")
        lines.append("")
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", "--checkpoints", type=Path, nargs="+", required=True)
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--motion-list", type=Path)
    inputs.add_argument("--motion-dir", type=Path)
    parser.add_argument("--manifest-csv", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--eval-mode", choices=["nominal", "perturbed", "both"], default="nominal")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--perturbed-seeds", type=int, nargs="+")
    parser.add_argument("--transition-seconds", type=float, default=0.5)
    parser.add_argument("--hold-seconds", type=float, default=0.5)
    parser.add_argument(
        "--stand-motion", type=Path, help="Optional stationary 50 Hz NPZ stand pose."
    )
    parser.add_argument("--flight-clearance-mm", type=float, default=15.0)
    parser.add_argument("--stance-clearance-mm", type=float, default=15.0)
    parser.add_argument("--strict-stance-clearance-mm", type=float, default=1.0)
    parser.add_argument("--max-lag-ms", type=float, default=200.0)
    parser.add_argument(
        "--policy-only", action="store_true", help="Skip the reference PD comparison."
    )
    args = parser.parse_args()
    numeric = [
        args.transition_seconds,
        args.hold_seconds,
        args.flight_clearance_mm,
        args.stance_clearance_mm,
        args.strict_stance_clearance_mm,
        args.max_lag_ms,
    ]
    if not np.isfinite(numeric).all() or min(numeric) < 0 or args.transition_seconds < DT:
        parser.error("Use finite nonnegative settings and a transition of at least one 50 Hz step.")
    if 0 < args.hold_seconds < DT:
        parser.error("The optional hold must last at least one 50 Hz step.")
    if args.strict_stance_clearance_mm > args.stance_clearance_mm:
        parser.error("Strict stance clearance must not exceed stance clearance.")
    args.perturbed_seeds = list(dict.fromkeys(args.perturbed_seeds or [args.seed]))
    paths = (
        read_motion_list(args.motion_list)
        if args.motion_list is not None
        else sorted(args.motion_dir.rglob("*.npz"))
    )
    if not paths:
        parser.error("No 50 Hz NPZ motions found.")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    categories = ManifestCategories(args.manifest_csv)
    torch.set_num_threads(min(4, torch.get_num_threads()))
    reports = [diagnose(path, paths, args, categories) for path in args.checkpoint]
    settings = {
        "control_hz": 1 / DT,
        "seed": args.seed,
        "perturbed_seeds": args.perturbed_seeds,
        "evaluation_mode": args.eval_mode,
        "transition_frames": round(args.transition_seconds / DT),
        "hold_frames": round(args.hold_seconds / DT),
        "stand_motion": display_path(args.stand_motion) if args.stand_motion is not None else None,
        "flight_clearance_mm": args.flight_clearance_mm,
        "stance_clearance_mm": args.stance_clearance_mm,
        "strict_stance_clearance_mm": args.strict_stance_clearance_mm,
        "contact_force_threshold_n": 5.0,
        "max_lag_ms": args.max_lag_ms,
    }
    (args.output_dir / "tracking.json").write_text(
        json.dumps({"settings": settings, "checkpoints": reports}, indent=2, allow_nan=False)
        + "\n",
        encoding="utf-8",
    )
    (args.output_dir / "tracking.md").write_text(render_markdown(reports), encoding="utf-8")


if __name__ == "__main__":
    main()
