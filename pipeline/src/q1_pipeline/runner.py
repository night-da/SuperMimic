"""Run the full Q1 screening, cleaning and export pipeline."""

from __future__ import annotations

import argparse
import datetime as dt
import json
import shutil
from pathlib import Path

import pandas as pd

from q1_pipeline.arm_cleaner import CleanConfig, run_batch_clean
from q1_pipeline.exporter import FINAL_CHECK_REPORT_NAME, export_batch_to_supermimic
from q1_pipeline.final_check import add_final_check_args, hand_displacement_warning
from q1_pipeline.geometry import display_path, file_sha256, resolve_collision_xml, resolve_mc_xml
from q1_pipeline.screening import ScreenConfig, collect_inputs, run_screening
from q1_pipeline.subset_builder import SPLITS_DIRNAME, SubsetConfig, build_subsets

TRAINABLE_STATUSES = ("clean_ready", "already_clean", "cleaned_pass")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Unified Q1 pipeline: hardware-feasible screening -> 8mm frozen-lower-body dual-XML arm clean -> 50Hz SLERP export -> domain-balanced subsets."
    )
    p.add_argument(
        "--input-dir", type=Path, default=None, help="Root directory containing UMR/SOMA NPZ files."
    )
    p.add_argument("--manifest", type=Path, default=None, help="Optional CSV manifest.")
    p.add_argument(
        "--output-dir",
        type=Path,
        required=True,
        help="Fresh output directory (use --overwrite to replace prior stage outputs).",
    )
    p.add_argument(
        "--overwrite",
        action="store_true",
        help="Clean existing pipeline outputs inside --output-dir before running.",
    )

    p.add_argument(
        "--xml",
        type=Path,
        default=None,
        help="Primary collision XML (prefers q1_v3_collision.xml).",
    )
    p.add_argument(
        "--verify-xml",
        type=Path,
        default=None,
        help="Secondary XML for dual verification (prefers q1_v3_mc.xml).",
    )
    p.add_argument(
        "--no-verify-xml",
        action="store_true",
        help="Skip the second XML during arm cleaning. Export still checks both XMLs.",
    )

    p.add_argument(
        "--top-k", type=int, default=0, help="Max clips to keep per action category (0 = keep all)."
    )
    p.add_argument(
        "--sample-hz", type=float, default=25.0, help="Layer 1 screening sample rate in Hz."
    )
    p.add_argument(
        "--max-joint-vel",
        type=float,
        default=20.0,
        help="Layer 1 single-frame max joint velocity limit (rad/s, 0 disables).",
    )
    p.add_argument(
        "--max-arm-vel",
        type=float,
        default=18.0,
        help="Layer 1/2 single-frame max arm velocity limit (rad/s, 0 disables).",
    )
    p.add_argument(
        "--max-raw-arm-coll-mm",
        type=float,
        default=70.0,
        help="Layer 1 max raw arm penetration mm (0 disables).",
    )
    p.add_argument(
        "--min-balance-ratio",
        type=float,
        default=0.0,
        help="Optional min feet-only balance ratio (0 disables).",
    )
    p.add_argument(
        "--exclude-props",
        action="store_true",
        help="Optionally exclude chair/bench/wall/dog prop keywords.",
    )

    p.add_argument(
        "--max-delta-deg", type=float, default=25.0, help="Hard max arm joint change in degrees."
    )
    p.add_argument(
        "--roll-delta-scale",
        type=float,
        default=1.0,
        help="Optional multiplier on shoulder_roll delta cap.",
    )
    p.add_argument(
        "--margin-mm", type=float, default=8.0, help="Layer 2 target arm clearance margin (mm)."
    )
    p.add_argument(
        "--pass-residual-mm",
        type=float,
        default=1.0,
        help="Max allowed residual penetration (mm) for cleaned_pass.",
    )
    p.add_argument(
        "--max-iters", type=int, default=45, help="Layer 2 L-BFGS-B iterations per active window."
    )
    p.add_argument(
        "--calibrate-root-z", action="store_true", help="Apply scalar root_z ground alignment."
    )

    p.add_argument(
        "--no-export-supermimic",
        action="store_true",
        help="Skip 50 Hz SuperMimic NPZ export stage.",
    )
    add_final_check_args(p)

    p.add_argument(
        "--no-subsets", action="store_true", help="Skip automatic domain-balanced subset curation."
    )
    p.add_argument(
        "--companion-max-dance",
        type=int,
        default=0,
        help="Max dance clips in companion split (0 = unlimited).",
    )
    p.add_argument(
        "--companion-max-dynamic",
        type=int,
        default=0,
        help="Max floor/dynamic clips in companion split (0 = unlimited).",
    )
    p.add_argument(
        "--metadata-csv",
        type=Path,
        default=None,
        help="Optional official BONES-SEED metadata CSV for exact category/prop mapping.",
    )
    p.add_argument(
        "--val-ratio",
        type=float,
        default=0.1,
        help="Actor-grouped validation ratio for SuperMimic export.",
    )
    p.add_argument(
        "--lock-val-manifest",
        type=Path,
        help="Reuse the validation actors from this CSV in the full and companion subsets.",
    )
    p.add_argument(
        "--seed", type=int, default=0, help="Random seed for actor-grouped train/val split."
    )
    p.add_argument("--jobs", type=int, default=4, help="Parallel CPU workers.")
    return p.parse_args()


def _prepare_clean_output_dir(output_dir: Path, overwrite: bool) -> None:
    managed_dirs = (
        "stage1_screen",
        "stage2_arm_clean",
        "ready_npz",
        "supermimic_50hz",
        SPLITS_DIRNAME,
    )
    managed_files = (
        "supermimic_candidates.csv",
        "supermimic_trainable.csv",
        "review_queue.csv",
        "template_or_drop_queue.csv",
        "run_metadata.json",
    )
    existing = [name for name in (*managed_dirs, *managed_files) if (output_dir / name).exists()]
    if existing and not overwrite:
        raise SystemExit(
            f"Output directory {output_dir} already contains prior results ({existing}). "
            "Use a fresh --output-dir or pass --overwrite to prevent mixing stale runs."
        )
    if existing and overwrite:
        for d in managed_dirs:
            p = output_dir / d
            if p.exists():
                shutil.rmtree(p)
        for f in managed_files:
            p = output_dir / f
            if p.exists():
                p.unlink()
    output_dir.mkdir(parents=True, exist_ok=True)


def main() -> None:
    args = parse_args()
    _prepare_clean_output_dir(args.output_dir, overwrite=args.overwrite)

    xml_path = resolve_collision_xml(args.xml)
    verify_xml: Path | None = None
    if not args.no_verify_xml:
        try:
            cand = resolve_mc_xml(args.verify_xml)
            if cand != xml_path:
                verify_xml = cand
        except FileNotFoundError:
            verify_xml = None

    screen_dir = args.output_dir / "stage1_screen"
    clean_dir = args.output_dir / "stage2_arm_clean"
    final_npz_dir = args.output_dir / "ready_npz"
    final_npz_dir.mkdir(parents=True, exist_ok=True)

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
    print(
        f"[STAGE 1] Screening {len(items)} clips with {xml_path.name} "
        f"(top_k={args.top_k}, max_vel={sc.max_joint_vel_rads}/{sc.max_arm_vel_rads} rad/s, "
        f"bal>={sc.min_feet_only_balance_ratio}, exclude_props={sc.exclude_props}, jobs={args.jobs})...",
        flush=True,
    )
    all_df, selected_df, cat_df = run_screening(
        items=items,
        xml_path=xml_path,
        output_dir=screen_dir,
        top_k=args.top_k,
        jobs=args.jobs,
        cfg=sc,
    )

    in_root = args.input_dir.resolve() if args.input_dir else None

    def rel_target(src: Path) -> Path:
        if in_root is not None and src.resolve().is_relative_to(in_root):
            return final_npz_dir / src.resolve().relative_to(in_root)
        return final_npz_dir / f"{src.stem}.npz"

    clean_items: list[tuple[Path, Path, str]] = []
    ready_rows: list[dict[str, object]] = []

    for row in selected_df.to_dict(orient="records"):
        src = Path(str(row["path"])).resolve()
        dst = rel_target(src).resolve()
        if row["tier"] == "clean_ready":
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dst)
            ready_rows.append(
                {
                    "name": row["name"],
                    "content_name": row["content_name"],
                    "domain": row["domain"],
                    "source_path": str(src),
                    "final_path": str(dst),
                    "final_status": "clean_ready",
                    "quality_score": row["quality_score"],
                    "arm_coll_max_mm_before": row["arm_coll_max_mm"],
                    "arm_coll_max_mm_after": row["arm_coll_max_mm"],
                    "verify_xml_arm_coll_max_mm": 0.0,
                    "max_arm_delta_deg": 0.0,
                    "max_hand_disp_mm": 0.0,
                    "max_com_xy_shift_mm": 0.0,
                }
            )
        elif row["tier"] == "needs_arm_clean":
            clean_items.append((src, dst, str(row["name"])))

    clean_errors: list[dict[str, object]] = []
    if clean_items:
        print(
            f"[STAGE 2] Running frozen-lower-body arm projection on {len(clean_items)} clips "
            f"(primary={xml_path.name}, verify={verify_xml.name if verify_xml else 'none'}, "
            f"margin={args.margin_mm}mm, max_delta={args.max_delta_deg}deg)...",
            flush=True,
        )
        cfg = CleanConfig(
            margin_m=args.margin_mm / 1000.0,
            max_delta_deg=args.max_delta_deg,
            roll_delta_scale=args.roll_delta_scale,
            pass_residual_mm=args.pass_residual_mm,
            max_iters=args.max_iters,
            calibrate_root_z=args.calibrate_root_z,
            max_arm_vel_rads=args.max_arm_vel,
        )
        clean_df, clean_errors = run_batch_clean(
            clean_items,
            xml_path,
            clean_dir,
            cfg,
            jobs=args.jobs,
            verify_xml_path=verify_xml,
        )
        meta_by_name = selected_df.set_index("name").to_dict(orient="index")
        if not clean_df.empty:
            for crow in clean_df.to_dict(orient="records"):
                m = meta_by_name.get(crow["name"], {})
                ready_rows.append(
                    {
                        "name": crow["name"],
                        "content_name": m.get("content_name", ""),
                        "domain": m.get("domain", ""),
                        "source_path": crow["input_path"],
                        "final_path": crow["output_path"],
                        "final_status": crow["status"],
                        "quality_score": m.get("quality_score", 0.0),
                        "arm_coll_max_mm_before": crow["arm_coll_max_mm_before"],
                        "arm_coll_max_mm_after": crow["arm_coll_max_mm_after"],
                        "verify_xml_arm_coll_max_mm": crow["verify_xml_arm_coll_max_mm"],
                        "max_arm_delta_deg": crow["max_arm_delta_deg"],
                        "max_hand_disp_mm": crow["max_hand_disp_mm"],
                        "max_com_xy_shift_mm": crow["max_com_xy_shift_mm"],
                    }
                )

    final_df = pd.DataFrame(ready_rows)
    counts = {
        "input_screened": int(len(all_df)),
        "stage1_hard_reject": int((all_df["tier"] == "hard_reject").sum()),
        "selected_top_k": int(len(selected_df)),
        "clean_ready": int((final_df["final_status"] == "clean_ready").sum())
        if not final_df.empty
        else 0,
        "already_clean": int((final_df["final_status"] == "already_clean").sum())
        if not final_df.empty
        else 0,
        "cleaned_pass": int((final_df["final_status"] == "cleaned_pass").sum())
        if not final_df.empty
        else 0,
        "cleaned_partial": int((final_df["final_status"] == "cleaned_partial").sum())
        if not final_df.empty
        else 0,
        "fuse_blocked": int((final_df["final_status"] == "fuse_blocked").sum())
        if not final_df.empty
        else 0,
        "clean_errors": int(len(clean_errors)),
    }
    conserved_sum = (
        counts["clean_ready"]
        + counts["already_clean"]
        + counts["cleaned_pass"]
        + counts["cleaned_partial"]
        + counts["fuse_blocked"]
        + counts["clean_errors"]
    )
    if conserved_sum != counts["selected_top_k"]:
        raise AssertionError(
            f"Count conservation violated: selected_top_k={counts['selected_top_k']} != sum={conserved_sum} ({counts})"
        )

    exported_count = 0
    trainable_count = 0
    if not final_df.empty:
        final_df = final_df.sort_values(["content_name", "name"]).reset_index(drop=True)
        final_df["hand_disp_review_hint"] = final_df["max_hand_disp_mm"].map(
            lambda displacement: hand_displacement_warning(displacement, args.hand_disp_warn_mm)
        )
        final_df["final_check_status"] = "not_checked"
        trainable = final_df[final_df["final_status"].isin(TRAINABLE_STATUSES)]
        counts["trainable_before_final_check"] = len(trainable)

        if not args.no_export_supermimic and not trainable.empty:
            final_mc_xml = resolve_mc_xml(args.verify_xml)
            export_dir = args.output_dir / "supermimic_50hz"
            export_npz_dir = export_dir / "npz"
            export_items: list[tuple[Path, Path, str, str]] = []
            for row in trainable.to_dict(orient="records"):
                src = Path(str(row["final_path"])).resolve()
                if src.is_relative_to(final_npz_dir.resolve()):
                    rel = src.relative_to(final_npz_dir.resolve())
                else:
                    rel = Path(f"{src.stem}.npz")
                export_items.append(
                    (
                        src,
                        (export_npz_dir / rel).resolve(),
                        str(row["name"]),
                        str(row["content_name"]),
                    )
                )
            print(
                f"[STAGE 3] Exporting {len(export_items)} strictly trainable clips to 50 Hz SuperMimic contract...",
                flush=True,
            )
            exp_df = export_batch_to_supermimic(
                items=export_items,
                xml_path=verify_xml or xml_path,
                output_dir=export_dir,
                target_fps=50.0,
                val_ratio=args.val_ratio,
                seed=args.seed,
                collision_xml_path=xml_path if xml_path != final_mc_xml else None,
                mc_xml_path=final_mc_xml,
                final_check_max_coll_mm=args.final_check_max_coll_mm,
                hand_disp_warn_mm=args.hand_disp_warn_mm,
            )
            checks = pd.read_csv(export_dir / FINAL_CHECK_REPORT_NAME)
            check_status = checks.drop_duplicates("source_path").set_index("source_path")[
                "final_check_status"
            ]
            final_df["final_check_status"] = (
                final_df["final_path"].map(check_status).fillna("not_checked")
            )
            trainable = final_df[final_df["final_check_status"] == "passed"]
            counts["final_collision_rejects"] = int(
                checks["final_check_status"].eq("collision_rejected").sum()
            )
            counts["export_errors"] = int(checks["final_check_status"].eq("export_error").sum())
            exported_count = int(len(exp_df))
            print(
                f"[EXPORT DONE] exported={exported_count} train={(exp_df['split'] == 'train').sum()} "
                f"val={(exp_df['split'] == 'val').sum()}",
                flush=True,
            )

        final_df.to_csv(args.output_dir / "supermimic_candidates.csv", index=False)
        trainable_count = len(trainable)
        trainable.to_csv(args.output_dir / "supermimic_trainable.csv", index=False)

        review_queue = final_df[final_df["final_status"] == "cleaned_partial"]
        if not review_queue.empty:
            review_queue.to_csv(args.output_dir / "review_queue.csv", index=False)

        fuse_blocked = final_df[final_df["final_status"] == "fuse_blocked"]
        if not fuse_blocked.empty:
            fuse_blocked.to_csv(args.output_dir / "template_or_drop_queue.csv", index=False)

        if exported_count and not args.no_subsets:
            sub_dir = args.output_dir / SPLITS_DIRNAME
            sub_cfg = SubsetConfig(
                max_joint_vel_rads=args.max_joint_vel,
                max_arm_vel_rads=args.max_arm_vel,
                max_arm_delta_deg=args.max_delta_deg,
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
            presets = build_subsets(args.output_dir, sub_dir, sub_cfg)
            counts["full"] = int(len(presets["full"]))
            counts["companion"] = int(len(presets["companion"]))
            print(
                f"[SUBSETS DONE] full={counts['full']} companion={counts['companion']}",
                flush=True,
            )

    counts["trainable_auto"] = trainable_count
    counts["exported_50hz"] = exported_count

    pkg_dir = Path(__file__).resolve().parent
    script_hashes = {p.name: file_sha256(p) for p in sorted(pkg_dir.glob("*.py"))}
    metadata = {
        "pipeline_version": "1.0",
        "timestamp_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "primary_xml": display_path(xml_path, args.output_dir),
        "primary_xml_sha256": file_sha256(xml_path),
        "verify_xml": display_path(verify_xml, args.output_dir) if verify_xml else None,
        "verify_xml_sha256": file_sha256(verify_xml) if verify_xml else None,
        "args": {
            k: (display_path(v, args.output_dir) if isinstance(v, Path) else v)
            for k, v in vars(args).items()
        },
        "trainable_statuses": list(TRAINABLE_STATUSES),
        "counts": counts,
        "conservation_verified": True,
        "script_sha256": script_hashes,
    }
    (args.output_dir / "run_metadata.json").write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    print(
        f"[PIPELINE COMPLETE] input={counts['input_screened']} exported_50hz={exported_count} "
        f"full={counts.get('full', 0)} companion={counts.get('companion', 0)} errors={counts['clean_errors']}"
    )


if __name__ == "__main__":
    main()
