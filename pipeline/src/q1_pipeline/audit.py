"""Read-only audit of exported 50 Hz Q1 motions."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np

from q1_pipeline.exporter import _read_verified_npz, check_supermimic_npz
from q1_pipeline.final_check import FinalPhysicalCheck, add_final_check_args
from q1_pipeline.geometry import Q1_CANONICAL_JOINTS, display_path


def _extra_metrics(path: Path, checker: FinalPhysicalCheck, min_frames: int) -> dict[str, Any]:
    qpos, fps, _ = _read_verified_npz(path, expected_fps=50.0, min_frames=min_frames)
    velocity = np.abs(np.diff(qpos[:, 7:29].astype(np.float64), axis=0)) * fps
    arms = [
        index
        for index, name in enumerate(Q1_CANONICAL_JOINTS)
        if "shoulder_" in name or "elbow_" in name
    ]
    arm_velocity = velocity[:, arms]
    foot_ids = [checker.mc.left_foot_body_id, checker.mc.right_foot_body_id]
    foot_masks = [checker.mc.left_foot_geom_local_mask, checker.mc.right_foot_geom_local_mask]
    foot_xy = np.empty((len(qpos), 2, 2))
    foot_z = np.empty((len(qpos), 2))
    for index, pose in enumerate(qpos):
        checker.mc.pose(pose)
        foot_xy[index] = checker.mc.data.xpos[foot_ids, :2]
        lower = checker.mc.geom_lower_bounds()
        foot_z[index] = [lower[mask].min() for mask in foot_masks]
    speed = np.linalg.norm(np.diff(foot_xy, axis=0), axis=-1) * fps
    strict = speed[(foot_z[:-1] < 0.001) & (foot_z[1:] < 0.001)]
    return {
        "joint_velocity_over_20_frames": int(np.any(velocity > 20.0, axis=1).sum()),
        "joint_velocity_peak_rads": float(velocity.max()),
        "arm_velocity_over_18_frames": int(np.any(arm_velocity > 18.0, axis=1).sum()),
        "arm_velocity_peak_rads": float(arm_velocity.max()),
        "strict_foot_slip_samples": int(len(strict)),
        "strict_foot_slip_median_mps": float(np.median(strict)) if len(strict) else None,
        "strict_foot_slip_p90_mps": float(np.percentile(strict, 90)) if len(strict) else None,
    }


def _top(clips: list[dict[str, Any]], key: str) -> list[dict[str, Any]]:
    valid = [row for row in clips if isinstance(row.get(key), (int, float))]
    return [
        {"path": row["path"], "value": row[key]}
        for row in sorted(valid, key=lambda row: row[key], reverse=True)[:10]
    ]


def _distribution(clips: list[dict[str, Any]], key: str) -> dict[str, float | int | None]:
    values = [row[key] for row in clips if row.get(key) is not None]
    return {
        "clips": len(values),
        "median": float(np.median(values)) if values else None,
        "p90": float(np.percentile(values, 90)) if values else None,
        "p99": float(np.percentile(values, 99)) if values else None,
    }


def _summary(clips: list[dict[str, Any]], checker: FinalPhysicalCheck) -> dict[str, Any]:
    valid = [row for row in clips if row["final_check_status"] != "invalid"]
    return {
        "collision_xml_over_limit": sum(
            row["collision_xml_arm_coll_max_mm"] > checker.max_coll_mm for row in valid
        ),
        "mc_xml_over_limit": sum(
            row["mc_xml_arm_coll_max_mm"] > checker.max_coll_mm for row in valid
        ),
        "collision_xml_max_mm": max(
            (row["collision_xml_arm_coll_max_mm"] for row in valid), default=None
        ),
        "mc_xml_max_mm": max((row["mc_xml_arm_coll_max_mm"] for row in valid), default=None),
        "collision_xml_lower_coll_max_mm": max(
            (row["collision_xml_lower_coll_max_mm"] for row in valid), default=None
        ),
        "mc_xml_lower_coll_max_mm": max(
            (row["mc_xml_lower_coll_max_mm"] for row in valid), default=None
        ),
        "floor_pen_max_mm": max((row["floor_pen_max_mm"] for row in valid), default=None),
        "collision_xml_lower_coll_distribution": _distribution(
            valid, "collision_xml_lower_coll_max_mm"
        ),
        "mc_xml_lower_coll_distribution": _distribution(valid, "mc_xml_lower_coll_max_mm"),
        "floor_pen_distribution": _distribution(valid, "floor_pen_max_mm"),
        "joint_velocity_over_20_clips": sum(
            row["joint_velocity_over_20_frames"] > 0 for row in valid
        ),
        "arm_velocity_over_18_clips": sum(row["arm_velocity_over_18_frames"] > 0 for row in valid),
        "strict_slip_clips_with_samples": sum(row["strict_foot_slip_samples"] > 0 for row in valid),
        "strict_slip_total_samples": sum(row["strict_foot_slip_samples"] for row in valid),
        "reference_slip_20mm_p90_distribution": _distribution(valid, "foot_slip_p90_mps"),
        "reference_slip_1mm_p90_distribution": _distribution(valid, "strict_foot_slip_p90_mps"),
        "top_collision_xml": _top(valid, "collision_xml_arm_coll_max_mm"),
        "top_mc_xml": _top(valid, "mc_xml_arm_coll_max_mm"),
        "top_collision_xml_lower_coll": _top(valid, "collision_xml_lower_coll_max_mm"),
        "top_mc_xml_lower_coll": _top(valid, "mc_xml_lower_coll_max_mm"),
        "top_floor_pen": _top(valid, "floor_pen_max_mm"),
        "top_joint_velocity": _top(valid, "joint_velocity_peak_rads"),
        "top_arm_velocity": _top(valid, "arm_velocity_peak_rads"),
        "top_reference_slip_1mm": _top(valid, "strict_foot_slip_p90_mps"),
    }


def render_markdown(report: dict[str, Any]) -> str:
    lines = ["# 50 Hz Q1 motion audit", "", f"Input: `{report['input_dir']}`", ""]
    lines += ["## Counts", ""]
    lines += [f"- {key}: {value}" for key, value in report["counts"].items()]
    lines += ["", "## Diagnostic summary", ""]
    for key, value in report["summary"].items():
        if isinstance(value, list):
            lines += ["", f"### {key}", "", "| Motion | Value |", "| :-: | :-: |"]
            lines += [f"| {row['path']} | {row['value']:.4g} |" for row in value]
        elif isinstance(value, dict):
            lines.append(f"- {key}: {json.dumps(value, ensure_ascii=False)}")
        else:
            lines.append(f"- {key}: {value}")
    lines += [
        "",
        "The 1 mm slip statistic is a kinematic proxy, not a force-confirmed contact measure.",
        "",
    ]
    return "\n".join(lines)


def audit_directory(
    input_dir: Path, checker: FinalPhysicalCheck, min_frames: int = 20
) -> dict[str, Any]:
    paths = sorted(input_dir.rglob("*.npz"))
    if not paths:
        raise ValueError(f"No NPZ files found in {input_dir}")

    counts = {"passed": 0, "collision_rejected": 0, "invalid": 0, "hand_disp_warnings": 0}
    clips = []
    for path in paths:
        row: dict[str, Any] = {"path": path.relative_to(input_dir).as_posix()}
        try:
            row.update(check_supermimic_npz(path, checker, min_frames=min_frames))
            row.update(_extra_metrics(path, checker, min_frames))
            status = "passed" if row["final_check_passed"] else "collision_rejected"
            counts["hand_disp_warnings"] += bool(row["hand_disp_review_hint"])
        except Exception as exc:
            status = "invalid"
            row["error"] = str(exc)
        row["final_check_status"] = status
        counts[status] += 1
        clips.append(row)

    checks = checker.metadata()
    checks["collision_xml"] = display_path(checker.collision.xml_path, Path.cwd())
    checks["mc_xml"] = display_path(checker.mc.xml_path, Path.cwd())
    report = {
        "input_dir": display_path(input_dir, Path.cwd()),
        "checks": checks,
        "counts": {"total": len(paths), **counts},
        "clips": clips,
    }
    report["summary"] = _summary(clips, checker)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Audit existing 50 Hz SuperMimic NPZs recursively and print a JSON report."
    )
    parser.add_argument("--input-dir", type=Path, required=True, help="Directory of 50 Hz NPZs.")
    parser.add_argument(
        "--collision-xml", type=Path, help="Collision model for the physical check."
    )
    parser.add_argument("--verify-xml", type=Path, help="MC model for the physical check.")
    parser.add_argument("--min-frames", type=int, default=20, help="Minimum frame count.")
    parser.add_argument("--output-json", type=Path)
    parser.add_argument("--output-md", type=Path)
    add_final_check_args(parser)
    args = parser.parse_args()
    try:
        checker = FinalPhysicalCheck(
            args.collision_xml,
            args.verify_xml,
            args.final_check_max_coll_mm,
            args.hand_disp_warn_mm,
        )
        report = audit_directory(args.input_dir, checker, min_frames=args.min_frames)
    except (FileNotFoundError, ValueError) as exc:
        parser.error(str(exc))
    if args.output_json is not None:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(
            json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8"
        )
    if args.output_md is not None:
        args.output_md.parent.mkdir(parents=True, exist_ok=True)
        args.output_md.write_text(render_markdown(report), encoding="utf-8")
    if args.output_json is None and args.output_md is None:
        print(json.dumps(report, indent=2, allow_nan=False))
    else:
        print(json.dumps({"counts": report["counts"], "summary": report["summary"]}))
    if report["counts"]["collision_rejected"] or report["counts"]["invalid"]:
        raise SystemExit(1)
