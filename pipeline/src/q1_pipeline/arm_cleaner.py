"""Batch arm cleaning, dual-model verification and CLI."""

from __future__ import annotations

import argparse
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from q1_pipeline import arm_optimizer as _optimizer
from q1_pipeline.geometry import (
    Q1ModelHelper,
    counts_to_markdown,
    resolve_collision_xml,
    resolve_mc_xml,
)

CleanConfig = _optimizer.CleanConfig
CleanReport = _optimizer.CleanReport
_measure_arm_collisions = _optimizer._measure_arm_collisions
clean_single_motion = _optimizer.clean_single_motion

Array = NDArray[np.float64]

_WORKER_HELPER: Q1ModelHelper | None = None


def _init_worker(xml_path: str) -> None:
    global _WORKER_HELPER
    _WORKER_HELPER = Q1ModelHelper(Path(xml_path))


def _clean_worker(task: tuple[str, str, str, CleanConfig]) -> dict[str, Any]:
    in_path, out_path, name, cfg = task
    assert _WORKER_HELPER is not None
    try:
        rep = clean_single_motion(
            _WORKER_HELPER,
            Path(in_path),
            Path(out_path) if out_path else None,
            cfg=cfg,
            name=name,
            verify_helper=None,
        )
        return {"ok": True, "row": asdict(rep)}
    except Exception as exc:
        return {"ok": False, "name": name, "input_path": in_path, "error": str(exc)}


def _apply_dual_verify_pass(
    rows: list[dict[str, Any]],
    verify_xml_path: Path,
    cfg: CleanConfig,
) -> None:
    v_helper = Q1ModelHelper(verify_xml_path)
    for row in rows:
        out_str = str(row.get("output_path", ""))
        if not out_str:
            continue
        out_path = Path(out_str)
        if not out_path.is_file():
            continue
        arch = v_helper.load_motion(out_path)
        v_depths, _ = _measure_arm_collisions(
            v_helper, arch.qpos, coll_thresh_m=0.001, active_margin_m=0.005
        )
        v_frames = int(np.sum(v_depths > 0.001))
        v_max_mm = round(float(v_depths.max() * 1000.0), 2)
        row["verify_xml_arm_coll_frames"] = v_frames
        row["verify_xml_arm_coll_max_mm"] = v_max_mm
        if row["status"] in ("already_clean", "cleaned_pass") and v_max_mm > cfg.pass_residual_mm:
            row["status"] = (
                "cleaned_partial" if v_max_mm <= cfg.partial_residual_mm else "fuse_blocked"
            )


def run_batch_clean(
    items: list[tuple[Path, Path, str]],
    xml_path: Path,
    report_dir: Path,
    cfg: CleanConfig,
    jobs: int = 4,
    verify_xml_path: Path | None = None,
) -> tuple[pd.DataFrame, list[dict[str, Any]]]:
    report_dir.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    tasks = [(str(src), str(dst), name, cfg) for src, dst, name in items]
    rows: list[dict[str, Any]] = []
    errors: list[dict[str, Any]] = []

    if jobs <= 1 or len(tasks) <= 2:
        helper = Q1ModelHelper(xml_path)
        for src, dst, name, c in tasks:
            try:
                rows.append(
                    asdict(
                        clean_single_motion(
                            helper, Path(src), Path(dst), c, name=name, verify_helper=None
                        )
                    )
                )
            except Exception as exc:
                errors.append({"name": name, "input_path": src, "error": str(exc)})
    else:
        with ProcessPoolExecutor(
            max_workers=jobs,
            initializer=_init_worker,
            initargs=(str(xml_path),),
        ) as ex:
            futs = [ex.submit(_clean_worker, t) for t in tasks]
            for fut in as_completed(futs):
                out = fut.result()
                if out["ok"]:
                    rows.append(out["row"])
                else:
                    errors.append(out)

    if verify_xml_path is not None and rows:
        _apply_dual_verify_pass(rows, verify_xml_path, cfg)

    df = pd.DataFrame(rows).sort_values("name").reset_index(drop=True) if rows else pd.DataFrame()
    df.to_csv(report_dir / "clean_report.csv", index=False)
    if errors:
        pd.DataFrame(errors).to_csv(report_dir / "clean_errors.csv", index=False)

    elapsed = time.perf_counter() - started
    lines = [
        "# Q1 Frozen-Lower-Body Arm Collision Cleaning Report",
        "",
        f"- Primary XML: `{xml_path.name}`",
        f"- Dual-verify XML: `{verify_xml_path.name if verify_xml_path else 'none'}`",
        f"- Margin: **{cfg.margin_m * 1000:.1f} mm** | Max delta: **{cfg.max_delta_deg:.1f}°** (roll scale `{cfg.roll_delta_scale}x`) | Pass residual: **<= {cfg.pass_residual_mm:.1f} mm**",
        f"- Total clips: **{len(df)}** (errors: {len(errors)})",
        f"- Runtime: **{elapsed:.2f} s** ({elapsed / max(1, len(df)):.2f} s/clip)",
    ]
    if not df.empty:
        lines.extend(
            [
                f"- Max lower-body qpos diff: **{df['lower_body_max_diff'].max():.2e}** (strict 0.0)",
                f"- Max horizontal CoM shift: **{df['max_com_xy_shift_mm'].max():.2f} mm** (median {df['max_com_xy_shift_mm'].median():.2f} mm)",
                f"- Max hand 3D displacement: **{df['max_hand_disp_mm'].max():.1f} mm** (mean {df['mean_hand_disp_mm'].mean():.1f} mm)",
                f"- Mean max arm penetration (primary XML): **{df['arm_coll_max_mm_before'].mean():.1f} mm -> {df['arm_coll_max_mm_after'].mean():.1f} mm**",
                f"- Total arm colliding frames (primary XML): **{int(df['arm_coll_frames_before'].sum())} -> {int(df['arm_coll_frames_after'].sum())}**",
                f"- Dual-verify XML max penetration: **{df['verify_xml_arm_coll_max_mm'].max():.2f} mm** (frames: {int(df['verify_xml_arm_coll_frames'].sum())})",
                "",
                "## Status Breakdown",
                "",
                counts_to_markdown(df["status"], "status"),
                "",
            ]
        )
    (report_dir / "clean_summary.md").write_text("\n".join(lines), encoding="utf-8")
    return df, errors


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Frozen-lower-body 8-DoF arm collision projector with dual-XML verification."
    )
    p.add_argument("--input-dir", type=Path, default=None, help="Directory of input NPZ files.")
    p.add_argument("--manifest", type=Path, default=None, help="Optional CSV manifest.")
    p.add_argument(
        "--output-dir", type=Path, required=True, help="Directory for cleaned NPZs and reports."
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
        help="Optional secondary XML for dual verification (e.g. q1_v3_mc.xml).",
    )
    p.add_argument(
        "--no-verify-xml",
        action="store_true",
        help="Disable auto-detecting secondary q1_v3_mc.xml.",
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
        "--margin-mm", type=float, default=8.0, help="Target arm-to-body clearance margin in mm."
    )
    p.add_argument(
        "--pass-residual-mm",
        type=float,
        default=1.0,
        help="Max allowed residual penetration (mm) for cleaned_pass.",
    )
    p.add_argument(
        "--max-arm-vel",
        type=float,
        default=18.0,
        help="Post-clean single-frame max arm velocity fuse (rad/s, 0 disables).",
    )
    p.add_argument(
        "--max-iters", type=int, default=45, help="Max L-BFGS-B iterations per active window."
    )
    p.add_argument(
        "--no-smooth",
        action="store_true",
        help="Disable Savitzky-Golay smoothing on arm correction.",
    )
    p.add_argument(
        "--calibrate-root-z",
        action="store_true",
        help="Apply scalar root_z ground offset calibration.",
    )
    p.add_argument("--jobs", type=int, default=4, help="Parallel CPU workers.")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    xml_path = resolve_collision_xml(args.xml)
    verify_xml: Path | None = None
    if not args.no_verify_xml:
        try:
            cand = resolve_mc_xml(args.verify_xml)
            if cand != xml_path:
                verify_xml = cand
        except FileNotFoundError:
            verify_xml = None

    cfg = CleanConfig(
        margin_m=args.margin_mm / 1000.0,
        max_delta_deg=args.max_delta_deg,
        roll_delta_scale=args.roll_delta_scale,
        pass_residual_mm=args.pass_residual_mm,
        max_iters=args.max_iters,
        smooth_arm=not args.no_smooth,
        calibrate_root_z=args.calibrate_root_z,
        max_arm_vel_rads=args.max_arm_vel,
    )

    npz_out_dir = args.output_dir / "npz"
    items: list[tuple[Path, Path, str]] = []
    if args.manifest is not None:
        df = pd.read_csv(args.manifest)
        path_col = next((c for c in ("path", "npz_path", "relative_path") if c in df.columns), None)
        if path_col is None:
            raise ValueError(f"Manifest missing path column: {args.manifest}")
        name_col = next((c for c in ("name", "move_name") if c in df.columns), None)
        for row in df.to_dict(orient="records"):
            raw = Path(str(row[path_col]))
            src = raw if raw.is_absolute() else (args.input_dir / raw if args.input_dir else raw)
            if not src.is_file():
                continue
            name = str(row[name_col]) if name_col and pd.notna(row[name_col]) else src.stem
            if args.input_dir and src.resolve().is_relative_to(args.input_dir.resolve()):
                rel = src.resolve().relative_to(args.input_dir.resolve())
            else:
                rel = Path(f"{src.stem}.npz")
            items.append((src.resolve(), (npz_out_dir / rel).resolve(), name))
    elif args.input_dir is not None:
        in_root = args.input_dir.resolve()
        for src in sorted(in_root.rglob("*.npz")):
            if "correspondence" in src.name.lower():
                continue
            rel = src.relative_to(in_root)
            items.append((src, (npz_out_dir / rel).resolve(), src.stem))
    else:
        raise SystemExit("Provide --input-dir and/or --manifest")

    if not items:
        raise SystemExit("No NPZ files matched inputs.")

    df, errors = run_batch_clean(
        items, xml_path, args.output_dir, cfg, jobs=args.jobs, verify_xml_path=verify_xml
    )
    print(
        f"[DONE] clips={len(df)} errors={len(errors)} "
        f"cleaned_pass={(df['status'] == 'cleaned_pass').sum() if not df.empty else 0} "
        f"already_clean={(df['status'] == 'already_clean').sum() if not df.empty else 0} "
        f"cleaned_partial={(df['status'] == 'cleaned_partial').sum() if not df.empty else 0} "
        f"fuse_blocked={(df['status'] == 'fuse_blocked').sum() if not df.empty else 0} "
        f"lower_diff={df['lower_body_max_diff'].max() if not df.empty else 0.0:.1e}"
    )


if __name__ == "__main__":
    main()
