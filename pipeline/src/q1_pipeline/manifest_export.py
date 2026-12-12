"""Rebuild BONES-SEED motion manifests from a local run."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

OFFICIAL_COLS = (
    "move_name",
    "content_name",
    "category",
    "actor_uid",
    "move_soma_uniform_path",
)
CLEAN_STATUS_NAMES = {
    "clean_ready": "original",
    "already_clean": "cleaned",
    "cleaned_pass": "cleaned",
}


def _load_seed_metadata_index(seed_metadata_csv: Path) -> pd.DataFrame:
    meta = pd.read_csv(seed_metadata_csv, usecols=list(OFFICIAL_COLS), low_memory=False)
    meta["join_key"] = (
        meta["move_soma_uniform_path"]
        .astype(str)
        .str.replace(r"^soma_uniform/bvh/", "", regex=True)
        .str.replace("/", "__", regex=False)
        .str.replace(r"\.bvh$", "", regex=True)
        .str.lower()
    )
    return meta.drop_duplicates(subset=["join_key"]).set_index("join_key")


def _join_key(series: pd.Series) -> pd.Series:
    return series.astype(str).str.lower().str.replace(r"_q1_v3$", "", regex=True)


def _find_subset_dir(pipeline_dir: Path) -> Path | None:
    for name in ("splits", "balanced_subsets", "balanced_final_subsets"):
        cand = pipeline_dir / name
        if cand.is_dir():
            return cand
    return None


def main() -> None:
    p = argparse.ArgumentParser(
        description="Rebuild motion manifests from locally available metadata and pipeline output."
    )
    p.add_argument(
        "--seed-metadata",
        type=Path,
        required=True,
        help="Official BONES-SEED seed_metadata_v004.csv.",
    )
    p.add_argument(
        "--curated-manifest",
        type=Path,
        default=None,
        help="Curated source CSV emitted before screening.",
    )
    p.add_argument(
        "--pipeline-dir", type=Path, required=True, help="Completed q1-pipeline output folder."
    )
    p.add_argument(
        "--output-dir",
        type=Path,
        required=True,
        help="Destination directory for regenerated manifests.",
    )
    args = p.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    meta_idx = _load_seed_metadata_index(args.seed_metadata)

    if args.curated_manifest is not None and args.curated_manifest.is_file():
        src_df = pd.read_csv(args.curated_manifest)
        key = _join_key(src_df["name"])
        matched = meta_idx.loc[key].reset_index(drop=True)
        out_src = (
            matched[list(OFFICIAL_COLS)]
            .sort_values(["category", "content_name", "move_name"])
            .reset_index(drop=True)
        )
        out_src.to_csv(args.output_dir / "source.csv", index=False)
        print(
            f"Wrote source.csv ({len(out_src)} rows, {out_src['content_name'].nunique()} classes)"
        )

    sub_dir = _find_subset_dir(args.pipeline_dir)
    if sub_dir is None:
        raise SystemExit(f"No subset directory found under {args.pipeline_dir}")

    for src_candidates, dst_name in (
        (("full_manifest.csv", "all_feasible_manifest.csv"), "full.csv"),
        (("companion_manifest.csv", "companion_balanced_manifest.csv"), "companion.csv"),
    ):
        src_p = next(
            (sub_dir / name for name in src_candidates if (sub_dir / name).is_file()), None
        )
        if src_p is None:
            continue
        df = pd.read_csv(src_p)
        matched = meta_idx.loc[_join_key(df["name"])].reset_index(drop=True)
        coll_a = pd.to_numeric(df["arm_coll_max_mm_after"], errors="coerce").fillna(0.0)
        coll_v = pd.to_numeric(df["verify_xml_arm_coll_max_mm"], errors="coerce").fillna(0.0)
        out = (
            pd.DataFrame(
                {
                    "move_name": matched["move_name"].astype(str),
                    "content_name": matched["content_name"].astype(str),
                    "category": matched["category"].astype(str),
                    "actor_uid": matched["actor_uid"].astype(str),
                    "move_soma_uniform_path": matched["move_soma_uniform_path"].astype(str),
                    "split": df["split"].astype(str),
                    "motion_group": df["motion_group"].astype(str),
                    "clean_status": df["final_status"].astype(str).replace(CLEAN_STATUS_NAMES),
                    "arm_collision_mm": np.maximum(coll_a, coll_v).round(2),
                    "arm_delta_deg": pd.to_numeric(df["max_arm_delta_deg"], errors="coerce")
                    .fillna(0.0)
                    .round(2),
                    "max_joint_vel_rads": pd.to_numeric(
                        df["after50hz_max_joint_vel_rads"], errors="coerce"
                    )
                    .fillna(0.0)
                    .round(2),
                }
            )
            .sort_values(["split", "category", "content_name", "move_name"])
            .reset_index(drop=True)
        )
        out.to_csv(args.output_dir / dst_name, index=False)
        print(f"Wrote {dst_name} ({len(out)} rows, {out['content_name'].nunique()} classes)")


if __name__ == "__main__":
    main()
