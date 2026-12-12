"""Hardware-feasibility post-gates and domain-balanced SuperMimic subset builder."""

from __future__ import annotations

import argparse
import json
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from q1_pipeline.exporter import assign_actor_splits, extract_actor_id
from q1_pipeline.geometry import REPO_ROOT, display_path
from q1_pipeline.screening import DEFAULT_PROP_KEYWORDS, match_prop_keyword

ARM_LOCAL_SLICE = slice(14, 22)
SPLITS_DIRNAME = "splits"


@dataclass(frozen=True)
class SubsetConfig:
    max_joint_vel_rads: float = 20.0
    max_arm_vel_rads: float = 18.0
    max_arm_delta_deg: float = 25.0
    max_raw_arm_coll_mm: float = 70.0
    min_balance_ratio: float = 0.0
    exclude_props: bool = False
    prop_keywords: tuple[str, ...] = DEFAULT_PROP_KEYWORDS
    companion_max_dance: int = 0
    companion_max_dynamic: int = 0
    metadata_csv: Path | None = None
    val_ratio: float = 0.1
    seed: int = 0
    lock_val_manifest: Path | None = None


OFFICIAL_CATEGORY_TO_GROUP: dict[str, str] = {
    "Dancing": "dance",
    "Basic Locomotion Neutral": "locomotion",
    "Advanced Locomotion": "locomotion",
    "Basic Locomotion Styles": "locomotion",
    "Unusual Locomotion": "floor_motion",
    "Sports": "high_dynamic",
    "Stunts": "high_dynamic",
    "Martial Arts": "high_dynamic",
    "Complex Actions": "high_dynamic",
    "Gestures": "companion_gesture",
    "Communication": "companion_gesture",
    "Looking and Pointing": "companion_gesture",
    "Object Interaction": "prop_review",
    "Magic": "prop_review",
    "Other": "other",
    "Object Manipulation": "other",
}

REVIEW_REQUIRED_OFFICIAL_CATEGORIES = frozenset({"Object Interaction", "Magic"})

_SAFE_OFFICIAL_PROPS = frozenset({"0", "0.0", "nan", "", "foam pad", "safety pad", "small item"})


def _load_official_metadata_map(metadata_csv: Path | None) -> dict[str, tuple[str, bool, bool]]:
    if metadata_csv is None or not metadata_csv.is_file():
        return {}
    meta_df = pd.read_csv(metadata_csv, low_memory=False)
    if "content_name" not in meta_df.columns:
        return {}
    cat_col = (
        "category"
        if "category" in meta_df.columns
        else ("official_category" if "official_category" in meta_df.columns else None)
    )
    prop_col = (
        "content_props"
        if "content_props" in meta_df.columns
        else ("official_props" if "official_props" in meta_df.columns else None)
    )
    out: dict[str, tuple[str, bool, bool]] = {}
    for row in meta_df.drop_duplicates(subset=["content_name"]).to_dict(orient="records"):
        key = str(row["content_name"]).strip().lower()
        if not key:
            continue
        review_required = False
        if cat_col is not None and pd.notna(row.get(cat_col)):
            cat_str = str(row[cat_col]).strip()
            bucket = OFFICIAL_CATEGORY_TO_GROUP.get(cat_str, "")
            review_required = cat_str in REVIEW_REQUIRED_OFFICIAL_CATEGORIES
        elif "motion_group" in row and pd.notna(row.get("motion_group")):
            bucket = str(row["motion_group"]).strip()
        else:
            bucket = ""
        if "exclude_official_prop" in row and pd.notna(row.get("exclude_official_prop")):
            bad_prop = bool(row["exclude_official_prop"])
        elif prop_col is not None:
            raw_p = str(row.get(prop_col, "")).strip().lower()
            parts = [x.strip() for x in raw_p.split(";") if x.strip()]
            bad_prop = any(part not in _SAFE_OFFICIAL_PROPS for part in parts)
        else:
            bad_prop = False
        out[key] = (bucket, bad_prop, review_required)
    return out


def _load_motion_group_tokens() -> dict[str, frozenset[str]]:
    rules_path = REPO_ROOT / "manifests" / "motion_groups.json"
    if not rules_path.is_file():
        raise FileNotFoundError(f"Motion group rules not found: {rules_path}")
    payload = json.loads(rules_path.read_text(encoding="utf-8"))
    return {
        str(key): frozenset(str(tok).strip().lower() for tok in tokens)
        for key, tokens in payload.items()
    }


_MOTION_GROUP_TOKENS = _load_motion_group_tokens()
_DANCE_TOKENS = _MOTION_GROUP_TOKENS.get("dance", frozenset())
_HIGH_DYNAMIC_TOKENS = _MOTION_GROUP_TOKENS.get("high_dynamic", frozenset())
_FLOOR_MOTION_TOKENS = _MOTION_GROUP_TOKENS.get("floor_motion", frozenset())
_LOCO_CORE_TOKENS = _MOTION_GROUP_TOKENS.get("locomotion", frozenset())
_COMPANION_TOKENS = _MOTION_GROUP_TOKENS.get("companion_gesture", frozenset())


def classify_motion_group(name: str) -> str:
    tokens = set(re.findall(r"[a-z]+", str(name).lower()))
    if tokens & _DANCE_TOKENS:
        return "dance"
    if tokens & _HIGH_DYNAMIC_TOKENS:
        return "high_dynamic"
    if tokens & _FLOOR_MOTION_TOKENS:
        return "floor_motion"
    if tokens & _LOCO_CORE_TOKENS:
        return "locomotion"
    if "turn" in tokens and not (tokens & {"idle", "stand", "standing"}):
        return "locomotion"
    if tokens & _COMPANION_TOKENS:
        return "companion_gesture"
    return "other"


def _measure_50hz_velocities(npz_path: Path) -> tuple[float, float]:
    with np.load(npz_path, allow_pickle=False) as data:
        qpos = np.asarray(data["qpos"], dtype=np.float64)
        fps = float(data["fps"].item()) if "fps" in data else 50.0
    if len(qpos) < 2:
        return 0.0, 0.0
    jvel = np.abs(np.diff(qpos[:, 7:], axis=0)) * fps
    return float(jvel.max()), float(jvel[:, ARM_LOCAL_SLICE].max())


def _resolve_50hz_paths(pipeline_dir: Path, trainable_df: pd.DataFrame) -> pd.DataFrame:
    df = trainable_df.copy()
    exp_manifest = pipeline_dir / "supermimic_50hz" / "manifest.csv"
    if not exp_manifest.is_file():
        exp_manifest = pipeline_dir / "supermimic_50hz" / "export_manifest.csv"
    if exp_manifest.is_file():
        exp_df = pd.read_csv(exp_manifest)
        if "name" in exp_df.columns and "output_path" in exp_df.columns:
            cols = [
                c
                for c in ("name", "output_path", "actor_id", "output_frames", "duration_s")
                if c in exp_df.columns
            ]
            exp_sub = exp_df[cols].rename(columns={"output_path": "npz_50hz_path"})
            df = df.merge(exp_sub, on="name", how="left")
    if "npz_50hz_path" not in df.columns:
        npz_root = pipeline_dir / "supermimic_50hz" / "npz"
        by_stem = (
            {p.stem: str(p.resolve()) for p in npz_root.rglob("*.npz")} if npz_root.is_dir() else {}
        )
        df["npz_50hz_path"] = df["name"].map(by_stem).fillna(df["final_path"])
    if "actor_id" not in df.columns:
        df["actor_id"] = df["name"].map(extract_actor_id)
    return df


def apply_hardware_gates(
    pipeline_dir: Path,
    cfg: SubsetConfig,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    trainable_path = pipeline_dir / "supermimic_trainable.csv"
    scores_path = pipeline_dir / "stage1_screen" / "all_scores.csv"
    if not trainable_path.is_file():
        raise FileNotFoundError(f"Missing {trainable_path}")

    df = pd.read_csv(trainable_path)
    df = _resolve_50hz_paths(pipeline_dir, df)

    if scores_path.is_file():
        s_df = pd.read_csv(scores_path)
        merge_cols = [
            c
            for c in (
                "name",
                "max_joint_vel_rads",
                "max_arm_vel_rads",
                "p99_joint_vel_rads",
                "est_balance_ratio",
                "feet_only_balance_ratio",
                "arm_limit_ratio",
                "lower_limit_ratio",
            )
            if c in s_df.columns
        ]
        df = df.merge(s_df[merge_cols], on="name", how="left")

    after_vel_all: list[float] = []
    after_vel_arm: list[float] = []
    reject_reasons: list[str] = []
    groups: list[str] = []
    review_flags: list[bool] = []
    meta_map = _load_official_metadata_map(cfg.metadata_csv)

    for row in df.to_dict(orient="records"):
        name = str(row["name"])
        content_key = str(row.get("content_name", "")).strip().lower()
        meta_hit = meta_map.get(content_key)
        if meta_hit is not None and meta_hit[0]:
            groups.append(meta_hit[0])
        else:
            groups.append(classify_motion_group(name))
        review_flags.append(bool(meta_hit[2]) if meta_hit is not None else False)

        npz_p = Path(str(row.get("npz_50hz_path") or row.get("final_path") or ""))
        if npz_p.is_file():
            v_all, v_arm = _measure_50hz_velocities(npz_p)
        else:
            v_all = float(row.get("max_joint_vel_rads", 0.0) or 0.0)
            v_arm = float(row.get("max_arm_vel_rads", v_all) or v_all)
        after_vel_all.append(round(v_all, 2))
        after_vel_arm.append(round(v_arm, 2))

        reasons: list[str] = []
        raw_vel = float(row.get("max_joint_vel_rads", 0.0) or 0.0)
        raw_arm_vel = float(row.get("max_arm_vel_rads", 0.0) or 0.0)
        d_arm = float(row.get("max_arm_delta_deg", 0.0) or 0.0)
        before_coll = float(row.get("arm_coll_max_mm_before", 0.0) or 0.0)
        domain = str(row.get("domain", "standard_flat"))
        has_feet_only_col = "feet_only_balance_ratio" in row and not pd.isna(
            row["feet_only_balance_ratio"]
        )
        bal = (
            row["feet_only_balance_ratio"]
            if has_feet_only_col
            else row.get("est_balance_ratio", 1.0)
        )
        bal_val = float(bal) if bal is not None and not pd.isna(bal) else 1.0

        if cfg.max_joint_vel_rads > 0.0:
            if raw_vel > cfg.max_joint_vel_rads:
                reasons.append(f"raw_joint_vel_{raw_vel:.1f}")
            if v_all > cfg.max_joint_vel_rads:
                reasons.append(f"after50hz_joint_vel_{v_all:.1f}")
        if cfg.max_arm_vel_rads > 0.0:
            if raw_arm_vel > cfg.max_arm_vel_rads:
                reasons.append(f"raw_arm_vel_{raw_arm_vel:.1f}")
            if v_arm > cfg.max_arm_vel_rads:
                reasons.append(f"after50hz_arm_vel_{v_arm:.1f}")
        if cfg.max_arm_delta_deg > 0.0 and d_arm > cfg.max_arm_delta_deg + 0.5:
            reasons.append(f"arm_delta_exceeded_{d_arm:.1f}deg")
        if cfg.max_raw_arm_coll_mm > 0.0 and before_coll > cfg.max_raw_arm_coll_mm:
            reasons.append(f"raw_arm_coll_{before_coll:.1f}mm")
        if (
            cfg.min_balance_ratio > 0.0
            and (has_feet_only_col or domain == "standard_flat")
            and bal_val < cfg.min_balance_ratio
        ):
            reasons.append(f"unsupported_air_pose_{bal_val:.2f}")
        if meta_hit is not None and meta_hit[1]:
            reasons.append("official_structural_prop")
        if cfg.exclude_props:
            hit = match_prop_keyword(name, cfg.prop_keywords)
            if hit is not None:
                reasons.append(f"prop_keyword_{hit}")

        reject_reasons.append(";".join(reasons))

    df["motion_group"] = groups
    df["review_required"] = review_flags
    df["after50hz_max_joint_vel_rads"] = after_vel_all
    df["after50hz_max_arm_vel_rads"] = after_vel_arm
    df["reject_reasons"] = reject_reasons

    feasible = df[df["reject_reasons"] == ""].copy().reset_index(drop=True)
    rejected = df[df["reject_reasons"] != ""].copy().reset_index(drop=True)
    return feasible, rejected


def _sort_best_first(df: pd.DataFrame) -> pd.DataFrame:
    return df.sort_values(
        by=["quality_score", "max_arm_delta_deg", "after50hz_max_arm_vel_rads"],
        ascending=[False, True, True],
    )


def _split_full_pool(feasible: pd.DataFrame, cfg: SubsetConfig) -> pd.DataFrame:
    if cfg.lock_val_manifest is None:
        return assign_actor_splits(feasible, val_ratio=cfg.val_ratio, seed=cfg.seed)

    manifest = pd.read_csv(cfg.lock_val_manifest, dtype=str)
    actor_col = next(
        (name for name in ("actor_uid", "actor_id") if name in manifest.columns),
        None,
    )
    if "split" not in manifest.columns or actor_col is None:
        raise ValueError(f"{cfg.lock_val_manifest}: expected split and actor_uid or actor_id")

    val_ids = manifest.loc[manifest["split"].str.strip().str.lower().eq("val"), actor_col]
    val_ids = val_ids.fillna("").str.strip()
    if val_ids.empty or val_ids.eq("").any() or val_ids.str.upper().eq("UNKNOWN").any():
        raise ValueError(f"{cfg.lock_val_manifest}: expected identified validation actors")

    pool_actors = feasible["actor_id"].astype(str).str.strip()
    val_actors = set(val_ids)
    missing = val_actors.difference(pool_actors)
    if missing:
        raise ValueError(
            f"{cfg.lock_val_manifest}: validation actors absent from the feasible pool: "
            f"{', '.join(sorted(missing))}"
        )
    is_val = pool_actors.isin(val_actors)
    if is_val.all():
        raise ValueError(f"{cfg.lock_val_manifest}: no training actors remain")
    return feasible.assign(split=np.where(is_val, "val", "train"))


def build_subsets(
    pipeline_dir: Path,
    output_dir: Path,
    cfg: SubsetConfig,
) -> dict[str, pd.DataFrame]:
    output_dir.mkdir(parents=True, exist_ok=True)
    feasible, rejected = apply_hardware_gates(pipeline_dir, cfg)
    feasible = _sort_best_first(feasible).reset_index(drop=True)
    full = _split_full_pool(feasible, cfg)

    feasible.to_csv(output_dir / "hardware_feasible_all.csv", index=False)
    rejected.to_csv(output_dir / "hardware_rejected_audit.csv", index=False)

    comp_keep = full[
        full["motion_group"].isin(["companion_gesture", "other"]) & ~full["review_required"]
    ]
    loco_top1 = (
        full[full["motion_group"] == "locomotion"]
        .groupby("content_name", sort=True, group_keys=False)
        .head(1)
    )
    dance_top1 = (
        full[full["motion_group"] == "dance"]
        .groupby("content_name", sort=True, group_keys=False)
        .head(1)
    )
    if cfg.companion_max_dance > 0:
        dance_top1 = dance_top1.head(cfg.companion_max_dance)
    dyn_top1 = (
        full[full["motion_group"].isin(["floor_motion", "high_dynamic"])]
        .groupby("content_name", sort=True, group_keys=False)
        .head(1)
    )
    if cfg.companion_max_dynamic > 0:
        dyn_top1 = dyn_top1.head(cfg.companion_max_dynamic)
    companion_df = pd.concat([comp_keep, loco_top1, dance_top1, dyn_top1], ignore_index=True)

    presets: dict[str, pd.DataFrame] = {
        "full": full,
        "companion": companion_df,
    }

    md_lines = [
        "# Q1 Hardware-Feasible SuperMimic Subsets",
        "",
        f"- Source pipeline dir: `{display_path(pipeline_dir, output_dir)}`",
        f"- Hardware gates: `max_joint_vel <= {cfg.max_joint_vel_rads} rad/s`, `max_arm_vel <= {cfg.max_arm_vel_rads} rad/s`, `max_arm_delta <= {cfg.max_arm_delta_deg}°`, `raw_arm_coll <= {cfg.max_raw_arm_coll_mm} mm`, `balance >= {cfg.min_balance_ratio}`, `exclude_props = {cfg.exclude_props}`",
        f"- Input trainable: **{len(feasible) + len(rejected)}** -> Hardware feasible: **{len(feasible)}** ({feasible['content_name'].nunique()} classes), Rejected: **{len(rejected)}**",
        "",
        "## Generated Subset Summary",
        "",
        "| Subset | Clips | Train | Val | Classes | companion+other % | locomotion % | dance % |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]

    for preset_name, pdf in presets.items():
        pdf = pdf.sort_values(["split", "content_name", "name"]).reset_index(drop=True)
        presets[preset_name] = pdf
        pdf.to_csv(output_dir / f"{preset_name}_manifest.csv", index=False)
        for split in ("train", "val"):
            paths = [
                display_path(Path(path), output_dir)
                for path in pdf[pdf["split"] == split]["npz_50hz_path"].astype(str)
            ]
            (output_dir / f"{preset_name}_{split}.txt").write_text(
                "\n".join(paths) + ("\n" if paths else ""), encoding="utf-8"
            )
        n = max(1, len(pdf))
        n_tr = int((pdf["split"] == "train").sum())
        n_va = int((pdf["split"] == "val").sum())
        n_cls = int(pdf["content_name"].nunique()) if len(pdf) else 0
        p_comp = pdf["motion_group"].isin(["companion_gesture", "other"]).sum() / n * 100
        p_loco = (pdf["motion_group"] == "locomotion").sum() / n * 100
        p_dance = (pdf["motion_group"] == "dance").sum() / n * 100
        md_lines.append(
            f"| `{preset_name}` | {len(pdf)} | {n_tr} | {n_va} | {n_cls} | {p_comp:.1f}% | {p_loco:.1f}% | {p_dance:.1f}% |"
        )

    if not rejected.empty:
        reason_counts = (
            rejected["reject_reasons"]
            .str.split(";")
            .explode()
            .str.replace(r"_[0-9.]+[a-z]*$", "", regex=True)
            .value_counts()
        )
        md_lines.extend(
            ["", "## Top Rejection Reasons", "", "| Reason | Count |", "| --- | ---: |"]
        )
        for r, cnt in reason_counts.head(12).items():
            md_lines.append(f"| `{r}` | {int(cnt)} |")

    (output_dir / "subset_summary.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    return presets


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Build balanced SuperMimic subsets from hardware-feasible motions."
    )
    p.add_argument(
        "--pipeline-dir", type=Path, required=True, help="Completed Q1 pipeline output directory."
    )
    p.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help=f"Output directory (defaults to <pipeline-dir>/{SPLITS_DIRNAME}).",
    )
    p.add_argument(
        "--max-joint-vel", type=float, default=20.0, help="Max single-frame joint velocity (rad/s)."
    )
    p.add_argument(
        "--max-arm-vel", type=float, default=18.0, help="Max single-frame arm velocity (rad/s)."
    )
    p.add_argument(
        "--max-arm-delta-deg",
        type=float,
        default=25.0,
        help="Max allowed arm modification angle (deg).",
    )
    p.add_argument(
        "--max-raw-arm-coll-mm",
        type=float,
        default=70.0,
        help="Max allowed pre-clean arm penetration (mm).",
    )
    p.add_argument(
        "--min-balance-ratio",
        type=float,
        default=0.0,
        help="Optional min balance ratio on flat stance clips (0 disables).",
    )
    p.add_argument(
        "--exclude-props",
        action="store_true",
        help="Optionally exclude chair/wall/dog prop keywords.",
    )
    p.add_argument(
        "--companion-max-dance",
        type=int,
        default=0,
        help="Max dance clips in companion split (0 = unlimited, all classes Top-1).",
    )
    p.add_argument(
        "--companion-max-dynamic",
        type=int,
        default=0,
        help="Max floor/dynamic clips in companion split (0 = unlimited, all classes Top-1).",
    )
    p.add_argument(
        "--metadata-csv",
        type=Path,
        default=None,
        help="Optional official BONES-SEED metadata CSV for exact category/prop mapping.",
    )
    p.add_argument("--val-ratio", type=float, default=0.1, help="Actor-grouped validation ratio.")
    p.add_argument(
        "--lock-val-manifest",
        type=Path,
        help="Reuse all validation actors from this CSV instead of sampling new actors.",
    )
    p.add_argument("--seed", type=int, default=0, help="Random seed for actor split.")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    out_dir = args.output_dir or (args.pipeline_dir / SPLITS_DIRNAME)
    cfg = SubsetConfig(
        max_joint_vel_rads=args.max_joint_vel,
        max_arm_vel_rads=args.max_arm_vel,
        max_arm_delta_deg=args.max_arm_delta_deg,
        max_raw_arm_coll_mm=args.max_raw_arm_coll_mm,
        min_balance_ratio=args.min_balance_ratio,
        exclude_props=args.exclude_props,
        companion_max_dance=args.companion_max_dance,
        companion_max_dynamic=args.companion_max_dynamic,
        metadata_csv=args.metadata_csv,
        val_ratio=args.val_ratio,
        seed=args.seed,
        lock_val_manifest=args.lock_val_manifest,
    )
    presets = build_subsets(args.pipeline_dir, out_dir, cfg)
    print(f"[DONE] Wrote subsets to {out_dir}")
    for name, df in presets.items():
        print(
            f"  {name:20s}: total={len(df):4d} "
            f"train={(df['split'] == 'train').sum():4d} "
            f"val={(df['split'] == 'val').sum():3d} "
            f"classes={df['content_name'].nunique():4d}"
        )


if __name__ == "__main__":
    main()
