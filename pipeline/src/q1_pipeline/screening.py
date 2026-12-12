"""Batch motion screening and command-line entry point."""

from __future__ import annotations

import argparse
import json
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from q1_pipeline import screening_metrics as _metrics
from q1_pipeline.geometry import (
    Q1ModelHelper,
    counts_to_markdown,
    infer_content_name,
    resolve_default_xml,
)

DEFAULT_PROP_KEYWORDS = _metrics.DEFAULT_PROP_KEYWORDS
ClipMetrics = _metrics.ClipMetrics
ScreenConfig = _metrics.ScreenConfig
evaluate_clip = _metrics.evaluate_clip
match_prop_keyword = _metrics.match_prop_keyword

Array = NDArray[np.float64]

_WORKER_HELPER: Q1ModelHelper | None = None


def _init_worker(xml_path: str) -> None:
    global _WORKER_HELPER
    _WORKER_HELPER = Q1ModelHelper(Path(xml_path))


def _eval_worker(task: tuple[str, str, str, ScreenConfig]) -> dict[str, Any]:
    path_str, name, content_name, cfg = task
    assert _WORKER_HELPER is not None
    try:
        res = evaluate_clip(_WORKER_HELPER, Path(path_str), name, content_name, cfg=cfg)
        return {"ok": True, "row": asdict(res)}
    except Exception as exc:
        return {
            "ok": False,
            "path": path_str,
            "name": name,
            "error": str(exc),
        }


def collect_inputs(
    input_dir: Path | None,
    manifest_path: Path | None,
) -> list[tuple[Path, str, str]]:
    items: list[tuple[Path, str, str]] = []
    if manifest_path is not None:
        df = pd.read_csv(manifest_path)
        path_col = None
        for c in ("npz_path", "path", "relative_npz", "relative_path", "npz_file"):
            if c in df.columns:
                path_col = c
                break
        if path_col is None:
            raise ValueError(f"Manifest {manifest_path} lacks a path column")
        name_col = next(
            (c for c in ("name", "move_name", "representative_move_name") if c in df.columns),
            None,
        )
        cat_col = next(
            (c for c in ("content_name", "action_class", "category") if c in df.columns),
            None,
        )
        for row in df.to_dict(orient="records"):
            raw_p = Path(str(row[path_col]))
            p = raw_p if raw_p.is_absolute() else (input_dir / raw_p if input_dir else raw_p)
            if p.suffix.lower() != ".npz":
                p = p.with_suffix(".npz")
            if not p.is_file():
                continue
            name = str(row[name_col]) if name_col and pd.notna(row[name_col]) else p.stem
            cat = (
                str(row[cat_col])
                if cat_col and pd.notna(row[cat_col]) and str(row[cat_col]).strip()
                else infer_content_name(p)
            )
            items.append((p.resolve(), name, cat))
    elif input_dir is not None:
        for p in sorted(input_dir.rglob("*.npz")):
            if "correspondence" in p.name.lower():
                continue
            items.append((p.resolve(), p.stem, infer_content_name(p)))
    else:
        raise ValueError("Provide --input-dir and/or --manifest")
    return items


def run_screening(
    items: list[tuple[Path, str, str]],
    xml_path: Path,
    output_dir: Path,
    top_k: int = 3,
    sample_hz: float = 25.0,
    jobs: int = 4,
    cfg: ScreenConfig | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    output_dir.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    sc = cfg or ScreenConfig(sample_hz=sample_hz)
    tasks = [(str(p), name, cat, sc) for p, name, cat in items]
    rows: list[dict[str, Any]] = []
    skipped: list[dict[str, Any]] = []

    if jobs <= 1 or len(tasks) <= 4:
        helper = Q1ModelHelper(xml_path)
        for path_str, name, cat, task_cfg in tasks:
            try:
                rows.append(asdict(evaluate_clip(helper, Path(path_str), name, cat, cfg=task_cfg)))
            except Exception as exc:
                skipped.append({"path": path_str, "name": name, "error": str(exc)})
    else:
        with ProcessPoolExecutor(
            max_workers=jobs,
            initializer=_init_worker,
            initargs=(str(xml_path),),
        ) as ex:
            futs = [ex.submit(_eval_worker, t) for t in tasks]
            for fut in as_completed(futs):
                out = fut.result()
                if out["ok"]:
                    rows.append(out["row"])
                else:
                    skipped.append(out)

    df = pd.DataFrame(rows)
    if df.empty:
        raise RuntimeError(f"No valid Q1 motion NPZs screened (skipped={len(skipped)}).")

    tier_order = {"clean_ready": 0, "needs_arm_clean": 1, "hard_reject": 2}
    df["_tier_ord"] = df["tier"].map(tier_order).fillna(3)
    df = df.sort_values(
        by=["content_name", "_tier_ord", "quality_score", "arm_coll_mean_mm"],
        ascending=[True, True, False, True],
    ).reset_index(drop=True)
    df["rank_in_category"] = df.groupby("content_name").cumcount() + 1
    df = df.drop(columns=["_tier_ord"])

    non_rejected = df[df["tier"] != "hard_reject"].copy()
    if top_k > 0:
        selected = (
            non_rejected.groupby("content_name", sort=True, group_keys=False)
            .head(top_k)
            .reset_index(drop=True)
        )
    else:
        selected = non_rejected.reset_index(drop=True)

    cat_rows: list[dict[str, Any]] = []
    for cat, grp in df.groupby("content_name", sort=True):
        valid = grp[grp["tier"] != "hard_reject"]
        best = grp.iloc[0]
        quarantine = len(valid) == 0 or (
            float(best["arm_coll_mean_mm"]) > 25.0 and float(best["arm_coll_ratio"]) > 0.60
        )
        cat_rows.append(
            {
                "content_name": cat,
                "total_clips": len(grp),
                "clean_ready": int((grp["tier"] == "clean_ready").sum()),
                "needs_arm_clean": int((grp["tier"] == "needs_arm_clean").sum()),
                "hard_reject": int((grp["tier"] == "hard_reject").sum()),
                "selected_count": int(min(len(valid), top_k) if top_k > 0 else len(valid)),
                "best_clip": best["name"],
                "best_domain": best["domain"],
                "best_tier": best["tier"],
                "best_score": best["quality_score"],
                "best_arm_coll_max_mm": best["arm_coll_max_mm"],
                "best_arm_coll_mean_mm": best["arm_coll_mean_mm"],
                "median_score": round(float(grp["quality_score"].median()), 2),
                "quarantine_template_or_drop": bool(quarantine),
            }
        )
    cat_df = pd.DataFrame(cat_rows).sort_values(
        by=["quarantine_template_or_drop", "best_score"], ascending=[False, True]
    )

    df.to_csv(output_dir / "all_scores.csv", index=False)
    selected.to_csv(output_dir / "selected_top_k.csv", index=False)
    cat_df.to_csv(output_dir / "category_summary.csv", index=False)
    if skipped:
        (output_dir / "skipped_non_motion.json").write_text(
            json.dumps(skipped, indent=2, ensure_ascii=False), encoding="utf-8"
        )

    elapsed = time.perf_counter() - started
    summary_lines = [
        "# Q1 Domain-Aware Best-of-N Screening Summary",
        "",
        f"- Screened clips: **{len(df)}** (skipped non-motion/invalid: {len(skipped)})",
        f"- Categories: **{df['content_name'].nunique()}**",
        f"- Top-K per category: **{top_k}** -> Selected: **{len(selected)}**",
        f"- Runtime: **{elapsed:.2f} s** ({elapsed / max(1, len(df)) * 1000:.1f} ms/clip)",
        "",
        "## Domain Breakdown",
        "",
        counts_to_markdown(df["domain"], "domain"),
        "",
        "## Routing Tier Breakdown",
        "",
        counts_to_markdown(df["tier"], "tier"),
        "",
        "## Selected Top-K Tier Breakdown",
        "",
        counts_to_markdown(selected["tier"], "tier") if not selected.empty else "_None_",
        "",
        f"## Quarantined Categories (template/drop candidates): {int(cat_df['quarantine_template_or_drop'].sum())}",
        "",
    ]
    (output_dir / "summary.md").write_text("\n".join(summary_lines), encoding="utf-8")
    return df, selected, cat_df


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Layer 1: Domain-aware continuous screening & Best-of-N selection for Q1 motions."
    )
    p.add_argument("--input-dir", type=Path, default=None, help="Directory containing NPZ files.")
    p.add_argument("--manifest", type=Path, default=None, help="Optional CSV manifest.")
    p.add_argument(
        "--output-dir", type=Path, required=True, help="Output directory for CSV/MD reports."
    )
    p.add_argument(
        "--xml",
        type=Path,
        default=None,
        help="Path to Q1 XML (prefers q1_v3_collision.xml if omitted).",
    )
    p.add_argument(
        "--top-k",
        type=int,
        default=0,
        help="Max clips to select per action category (0 = keep all).",
    )
    p.add_argument(
        "--sample-hz", type=float, default=25.0, help="Screening sample rate in Hz (0 = full fps)."
    )
    p.add_argument(
        "--max-joint-vel",
        type=float,
        default=20.0,
        help="Single-frame max joint velocity limit (rad/s, 0 disables).",
    )
    p.add_argument(
        "--max-arm-vel",
        type=float,
        default=18.0,
        help="Single-frame max arm joint velocity limit (rad/s, 0 disables).",
    )
    p.add_argument(
        "--max-raw-arm-coll-mm",
        type=float,
        default=70.0,
        help="Reject raw clips with arm penetration above this mm (0 disables).",
    )
    p.add_argument(
        "--min-balance-ratio",
        type=float,
        default=0.0,
        help="Optional min balance ratio on feet-only low-speed stance frames (0 disables).",
    )
    p.add_argument(
        "--exclude-props",
        action="store_true",
        help="Optionally exclude chair/bench/wall/dog prop keywords.",
    )
    p.add_argument("--jobs", type=int, default=4, help="Parallel CPU workers.")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    xml_path = resolve_default_xml(args.xml)
    items = collect_inputs(args.input_dir, args.manifest)
    if not items:
        raise SystemExit("No NPZ files matched inputs.")
    sc = ScreenConfig(
        sample_hz=args.sample_hz,
        max_joint_vel_rads=args.max_joint_vel,
        max_arm_vel_rads=args.max_arm_vel,
        max_raw_arm_coll_mm=args.max_raw_arm_coll_mm,
        min_feet_only_balance_ratio=args.min_balance_ratio,
        exclude_props=args.exclude_props,
    )
    df, selected, cat_df = run_screening(
        items=items,
        xml_path=xml_path,
        output_dir=args.output_dir,
        top_k=args.top_k,
        jobs=args.jobs,
        cfg=sc,
    )
    print(
        f"[DONE] screened={len(df)} categories={df['content_name'].nunique()} "
        f"selected_top_{args.top_k}={len(selected)} "
        f"clean_ready={(selected['tier'] == 'clean_ready').sum()} "
        f"needs_arm_clean={(selected['tier'] == 'needs_arm_clean').sum()} "
        f"quarantined_cats={int(cat_df['quarantine_template_or_drop'].sum())}"
    )


if __name__ == "__main__":
    main()
