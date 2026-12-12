"""Evaluate SuperMimic-Q1 checkpoints on arbitrary motion splits with per-category reporting."""

from __future__ import annotations

import argparse
import json
import os
import random
import time
from collections import Counter, defaultdict
from pathlib import Path, PureWindowsPath
from typing import Any

import torch

from supermimic.tools.eval_manifest import (
    _ACTION_GROUP_LABELS,
    _DATE_QUALIFIED_CLIP,
    _VAL_SOURCE_ERROR,
    ManifestCategories,
    _motion_key,
)
from supermimic.tools.eval_manifest import (
    classify_motion_group as classify_motion_group,
)
from supermimic.utils.project_paths import (
    checkpoint_motion_paths,
    display_path,
    read_motion_list,
)


def _reject_training_overlap(paths: list[Path], training_paths: list[str | Path]) -> None:
    local_training_paths = set()
    dated_training_keys = set()
    for recorded in training_paths:
        raw_path = str(recorded)
        windows_absolute = PureWindowsPath(raw_path).is_absolute()
        posix_absolute = raw_path.startswith("/") and not raw_path.startswith("//")
        if not (windows_absolute and os.name != "nt" or posix_absolute and os.name == "nt"):
            local_training_paths.add(Path(recorded).expanduser().resolve())
        key = _motion_key(recorded)
        if _DATE_QUALIFIED_CLIP.fullmatch(key):
            dated_training_keys.add(key)

    overlap = [
        path
        for path in paths
        if path.resolve() in local_training_paths or _motion_key(path) in dated_training_keys
    ]
    if overlap:
        examples = ", ".join(str(path) for path in overlap[:5])
        raise ValueError(
            f"Validation split overlaps checkpoint training motions ({len(overlap)}): {examples}. "
            "Use --allow-train-overlap to evaluate an intentional overlap."
        )


def _collect_motion_paths(
    identity: dict[str, Any],
    motion_dir: Path | None,
    motion_list: Path | None,
    max_motions: int,
    sample_seed: int,
    categories: ManifestCategories | None = None,
    *,
    split_name: str = "custom",
    allow_train_overlap: bool = False,
) -> list[Path]:
    if motion_list is not None:
        paths = read_motion_list(motion_list)
    elif motion_dir is not None:
        paths = sorted(p for p in motion_dir.rglob("*.npz") if p.is_file())
    else:
        if split_name == "val":
            raise ValueError(_VAL_SOURCE_ERROR)
        paths = checkpoint_motion_paths(identity["motion_paths"])

    if not paths:
        raise ValueError("No motion NPZ files found for evaluation")

    if split_name == "val" and not allow_train_overlap:
        training_paths = identity.get("motion_paths")
        if training_paths is None:
            raise ValueError(
                "Checkpoint has no identity.motion_paths to verify the validation split"
            )
        _reject_training_overlap(paths, training_paths)

    if max_motions > 0 and len(paths) > max_motions:
        by_bucket: dict[str, list[Path]] = defaultdict(list)
        categories = categories or ManifestCategories()
        for p in paths:
            by_bucket[categories.classify(p)[0]].append(p)
        rng = random.Random(sample_seed)
        for bucket_paths in by_bucket.values():
            rng.shuffle(bucket_paths)
        selected: list[Path] = []
        bucket_names = sorted(by_bucket.keys())
        idx = 0
        while len(selected) < max_motions:
            added = False
            for b in bucket_names:
                if idx < len(by_bucket[b]) and len(selected) < max_motions:
                    selected.append(by_bucket[b][idx])
                    added = True
            if not added:
                break
            idx += 1
        paths = sorted(selected)
    return paths


def _group_statistics(rows: list[dict[str, Any]]) -> dict[str, Any]:
    count = len(rows)
    failures = sum(1 for row in rows if row["failed"])
    return {
        "count": count,
        "failures": failures,
        "success_rate": round((count - failures) / count, 4) if count else 0.0,
        **{
            f"mean_{metric}": round(sum(float(row[metric]) for row in rows) / count, 4)
            if count
            else 0.0
            for metric in ("normalized_return", "max_height_error", "max_tilt_error")
        },
    }


def _summarize_rows(rows: list[dict[str, Any]]) -> dict[str, Any]:
    by_bucket: dict[str, list[dict[str, Any]]] = defaultdict(list)
    by_action_group: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        by_bucket[str(row["category"])].append(row)
        if "action_group" in row:
            by_action_group[row["action_group"]].append(row)
    worst = sorted(
        rows,
        key=lambda r: (not bool(r["failed"]), float(r["normalized_return"])),
    )[:10]
    statistics = _group_statistics(rows)
    summary = {
        "motions": statistics.pop("count"),
        **statistics,
        "categories": {
            group: _group_statistics(items) for group, items in sorted(by_bucket.items())
        },
        "worst_10": worst,
    }
    if by_action_group:
        summary["action_groups"] = {
            group: _group_statistics(by_action_group[group])
            for group in _ACTION_GROUP_LABELS
            if group != "unknown" or group in by_action_group
        }
    return summary


@torch.no_grad()
def evaluate_checkpoint(
    checkpoint_path: Path,
    *,
    motion_dir: Path | None = None,
    motion_list: Path | None = None,
    manifest_csv: Path | None = None,
    split_name: str = "custom",
    device: str = "cuda:0",
    max_motions: int = 0,
    sample_seed: int = 0,
    randomize: bool = False,
    allow_train_overlap: bool = False,
) -> dict[str, Any]:
    if split_name == "val" and motion_dir is None and motion_list is None:
        raise ValueError(_VAL_SOURCE_ERROR)

    started = time.perf_counter()
    categories = ManifestCategories(manifest_csv)
    torch.set_num_threads(min(torch.get_num_threads(), 4))

    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=True)
    paths = _collect_motion_paths(
        checkpoint["identity"],
        motion_dir,
        motion_list,
        max_motions,
        sample_seed,
        categories,
        split_name=split_name,
        allow_train_overlap=allow_train_overlap,
    )
    from supermimic.data.motion_library import Q1Motions
    from supermimic.envs.simulator import Q1Simulator
    from supermimic.models import goal_features
    from supermimic.runners.inference import load_checkpoint_bundle

    bundle = load_checkpoint_bundle(checkpoint_path, device=device, checkpoint_data=checkpoint)
    config = bundle.config
    robot, actor = bundle.robot, bundle.actor
    assert actor is not None

    motions = Q1Motions(robot, paths, device=device)
    simulator = Q1Simulator(
        robot,
        1,
        device,
        config["action_scale"],
        use_tn=config.get("use_tn", False),
        physics_timestep=config.get("physics_timestep"),
    )

    rows: list[dict[str, Any]] = []
    ids = torch.tensor([0], device=device)
    for clip, path in enumerate(paths):
        motion = motions.load(clip).to(device)
        simulator.reset(ids, motion[:1], randomize=randomize)
        obs = robot.observation(simulator.state(), simulator.context)
        history = obs[:, None].expand(-1, 10, -1).clone()
        total_reward, max_height_error, max_tilt_error = 0.0, 0.0, 0.0
        failed = False
        steps = 0
        for frame in range(len(motion) - 1):
            offsets = torch.arange(frame + 1, frame + 11, device=device).clamp(max=len(motion) - 1)
            references = motion[offsets][None]
            state = simulator.state()
            action = actor(history, goal_features(robot, references))
            next_state = simulator.step(action)
            total_reward += float(robot.reward(state, next_state, references[:, 0], action, 0.02))
            errors = robot.termination_features(next_state, references[:, 0])
            max_height_error = max(max_height_error, float(errors[0, 0]))
            max_tilt_error = max(max_tilt_error, float(errors[0, 1]))
            steps += 1
            if bool(robot.terminated(next_state, references[:, 0]).item()):
                failed = True
                break
            obs = robot.observation(next_state, simulator.context)
            history = torch.cat((history[:, 1:], obs[:, None]), dim=1)

        category, category_source = categories.classify(path)
        row = {
            "motion": path.name,
            "category": category,
            "category_source": category_source,
            "failed": failed,
            "evaluated_steps": steps,
            "reference_steps": len(motion) - 1,
            "completion_ratio": round(steps / max(1, len(motion) - 1), 4),
            "max_height_error": round(max_height_error, 4),
            "max_tilt_error": round(max_tilt_error, 4),
            "normalized_return": round(total_reward / (0.1 * max(1, len(motion) - 1)), 4),
        }
        if categories.has_action_metadata:
            row["content_name"], row["action_group"] = categories.classify_action(path)
        rows.append(row)

    summary = _summarize_rows(rows)
    return {
        "robot": "q1_v3",
        "checkpoint": display_path(checkpoint_path),
        "checkpoint_name": checkpoint_path.stem,
        "iteration": int(checkpoint.get("iteration", -1)),
        "split": split_name,
        "randomize": randomize,
        "elapsed_seconds": round(time.perf_counter() - started, 2),
        "category_source_counts": dict(Counter(row["category_source"] for row in rows)),
        **summary,
        "results": rows,
    }


def render_markdown_report(reports: list[dict[str, Any]]) -> str:
    lines = [
        "# SuperMimic-Q1 Split Evaluation Summary",
        "",
        "## Checkpoint Overview",
        "",
        "| Checkpoint | Iter | Split | Motions | Success Rate | Failures | Mean Norm Return | Mean Max Height Err (m) | Mean Max Tilt Err (rad) | Time (s) |",
        "| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for rep in reports:
        lines.append(
            f"| `{rep['checkpoint_name']}` | {rep['iteration']} | `{rep['split']}` | "
            f"{rep['motions']} | {rep['success_rate'] * 100:.1f}% | {rep['failures']} | "
            f"{rep['mean_normalized_return']:.3f} | {rep['mean_max_height_error']:.3f} | "
            f"{rep['mean_max_tilt_error']:.3f} | {rep['elapsed_seconds']:.1f} |"
        )

    for rep in reports:
        lines.extend(
            [
                "",
                f"## Category Breakdown: `{rep['checkpoint_name']}` (`{rep['split']}`)",
                "",
            ]
        )
        counts = rep.get("category_source_counts")
        if counts is not None:
            lines.extend(
                [
                    f"Category sources — manifest exact: {counts.get('manifest_exact', 0)}, "
                    f"manifest name: {counts.get('manifest_name', 0)}, "
                    f"filename fallback: {counts.get('filename', 0)}.",
                    "",
                ]
            )
        lines.extend(
            [
                "| Category | Count | Success Rate | Failures | Mean Norm Return | Height Err (m) | Tilt Err (rad) |",
                "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
            ]
        )
        for cat, stats in rep["categories"].items():
            lines.append(
                f"| `{cat}` | {stats['count']} | {stats['success_rate'] * 100:.1f}% | "
                f"{stats['failures']} | {stats['mean_normalized_return']:.3f} | "
                f"{stats['mean_max_height_error']:.3f} | {stats['mean_max_tilt_error']:.3f} |"
            )

        if "action_groups" in rep:
            lines.extend(
                [
                    "",
                    f"### Seen and Unseen Actions (`{rep['checkpoint_name']}` / `{rep['split']}`)",
                    "",
                    "| Action Group | Count | Success Rate | Failures | Mean Norm Return | Height Err (m) | Tilt Err (rad) |",
                    "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
                ]
            )
            for group, stats in rep["action_groups"].items():
                lines.append(
                    f"| {_ACTION_GROUP_LABELS[group]} | {stats['count']} | "
                    f"{stats['success_rate'] * 100:.1f}% | {stats['failures']} | "
                    f"{stats['mean_normalized_return']:.3f} | "
                    f"{stats['mean_max_height_error']:.3f} | {stats['mean_max_tilt_error']:.3f} |"
                )
            lines.extend(
                [
                    "",
                    "#### Action Classification by Clip",
                    "",
                    "| Motion | Content Name | Action Group |",
                    "| --- | --- | --- |",
                ]
            )
            for item in rep["results"]:
                content = f"`{item['content_name']}`" if item["content_name"] else "—"
                lines.append(
                    f"| `{item['motion']}` | {content} | {_ACTION_GROUP_LABELS[item['action_group']]} |"
                )

        lines.extend(
            [
                "",
                f"### Worst 10 Clips (`{rep['checkpoint_name']}` / `{rep['split']}`)",
                "",
                "| Motion | Category | Failed | Completion | Norm Return | Height Err | Tilt Err |",
                "| --- | --- | --- | ---: | ---: | ---: | ---: |",
            ]
        )
        for item in rep["worst_10"]:
            lines.append(
                f"| `{item['motion']}` | `{item['category']}` | {item['failed']} | "
                f"{item['completion_ratio'] * 100:.1f}% | {item['normalized_return']:.3f} | "
                f"{item['max_height_error']:.3f} | {item['max_tilt_error']:.3f} |"
            )

    return "\n".join(lines) + "\n"


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Evaluate one or more SuperMimic-Q1 checkpoints on arbitrary splits with category summaries."
    )
    p.add_argument(
        "--checkpoint",
        "--checkpoints",
        dest="checkpoints",
        type=Path,
        nargs="+",
        required=True,
        help="One or more checkpoint_*.pt paths.",
    )
    p.add_argument(
        "--motion-dir",
        type=Path,
        default=None,
        help="Directory of 50 Hz Q1 NPZ clips to evaluate.",
    )
    p.add_argument(
        "--motion-list",
        type=Path,
        default=None,
        help="Newline-separated TXT file of NPZ paths.",
    )
    p.add_argument(
        "--split-name",
        type=str,
        default="val",
        help="Human-readable split label (e.g. val, train, full).",
    )
    p.add_argument(
        "--manifest-csv",
        type=Path,
        help="Use manifest categories and report action classes from content_name and split.",
    )
    p.add_argument(
        "--allow-train-overlap",
        action="store_true",
        help="Allow validation clips that overlap checkpoint training motions.",
    )
    p.add_argument(
        "--output-dir",
        type=Path,
        required=True,
        help="Output directory for JSON and eval_summary.md.",
    )
    p.add_argument("--device", type=str, default="cuda:0", help="Torch device (cuda:0 or cpu).")
    p.add_argument(
        "--max-motions",
        type=int,
        default=0,
        help="0 = evaluate all; >0 = stratified sample size.",
    )
    p.add_argument(
        "--sample-seed",
        type=int,
        default=0,
        help="Seed for stratified sampling when max-motions > 0.",
    )
    p.add_argument(
        "--randomize",
        action="store_true",
        help="Enable domain randomization during evaluation.",
    )
    args = p.parse_args()
    if args.split_name == "val" and args.motion_dir is None and args.motion_list is None:
        p.error(_VAL_SOURCE_ERROR)
    return args


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    reports: list[dict[str, Any]] = []
    for ckpt in args.checkpoints:
        print(
            f"[EVAL] checkpoint={ckpt} split={args.split_name} device={args.device} ...",
            flush=True,
        )
        rep = evaluate_checkpoint(
            ckpt,
            motion_dir=args.motion_dir,
            motion_list=args.motion_list,
            manifest_csv=args.manifest_csv,
            split_name=args.split_name,
            device=args.device,
            max_motions=args.max_motions,
            sample_seed=args.sample_seed,
            randomize=args.randomize,
            allow_train_overlap=args.allow_train_overlap,
        )
        out_json = args.output_dir / f"{ckpt.stem}_{args.split_name}.json"
        out_json.write_text(json.dumps(rep, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        reports.append(rep)
        if args.manifest_csv is not None:
            source_counts = rep["category_source_counts"]
            manifest_hits = source_counts.get("manifest_exact", 0) + source_counts.get(
                "manifest_name", 0
            )
            print(
                f"[CATEGORIES] manifest={manifest_hits}/{rep['motions']} fallback={source_counts.get('filename', 0)}",
                flush=True,
            )
        print(
            f"[DONE] {ckpt.stem} ({args.split_name}): "
            f"success={rep['success_rate'] * 100:.1f}% ({rep['motions'] - rep['failures']}/{rep['motions']}) "
            f"return={rep['mean_normalized_return']:.3f} -> {out_json}",
            flush=True,
        )

    md_path = args.output_dir / f"eval_summary_{args.split_name}.md"
    md_path.write_text(render_markdown_report(reports), encoding="utf-8")
    print(f"[REPORT] {md_path}", flush=True)


if __name__ == "__main__":
    main()
