"""Export cleaned Q1 motions to 50 Hz SuperMimic archives."""

from __future__ import annotations

import argparse
import hashlib
import re
import tempfile
import time
import zipfile
from dataclasses import asdict, dataclass, fields
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
from numpy.typing import NDArray

from q1_pipeline.final_check import (
    DEFAULT_FINAL_CHECK_MAX_COLL_MM,
    DEFAULT_HAND_DISP_WARN_MM,
    FinalPhysicalCheck,
    PhysicalMetrics,
    add_final_check_args,
    hand_displacement_warning,
)
from q1_pipeline.geometry import (
    Q1_CANONICAL_JOINTS,
    SUPPORT_FOOT_HEIGHT_M,
    Q1ModelHelper,
    display_path,
    infer_content_name,
    resolve_default_xml,
)

if TYPE_CHECKING:
    import pandas as pd

Array = NDArray[np.float64]

FINAL_CHECK_REPORT_NAME = "final_check.csv"
CHECK_METRIC_COLUMNS = (
    *(field.name for field in fields(PhysicalMetrics)),
    "max_hand_disp_mm",
    "hand_disp_review_hint",
)


def extract_actor_id(name: str) -> str:
    m = re.search(r"__(A\d+)", name)
    return m.group(1) if m else "UNKNOWN"


def resample_qpos_slerp(
    qpos: Array,
    source_fps: float,
    target_fps: float = 50.0,
) -> NDArray[np.float32]:
    values = np.array(qpos, dtype=np.float64, copy=True)
    if values.ndim != 2 or values.shape[1] != 29 or len(values) < 2:
        raise ValueError(f"Expected (T>=2, 29) qpos, got {values.shape}")
    if not np.isfinite(values).all():
        raise ValueError("Nonfinite qpos values")
    if not np.isfinite([source_fps, target_fps]).all() or min(source_fps, target_fps) <= 0.0:
        raise ValueError(f"Invalid fps: source={source_fps}, target={target_fps}")

    norms = np.linalg.norm(values[:, 3:7], axis=-1)
    if np.any(np.abs(norms - 1.0) > 0.01):
        raise ValueError("Root quaternions must be unit length")
    values[:, 3:7] /= norms[:, None]

    if np.isclose(source_fps, target_fps, rtol=1e-4, atol=1e-4):
        return values.astype(np.float32)

    duration = (len(values) - 1) / source_fps
    count = int(np.floor(duration * target_fps + 1e-9)) + 1
    phase = np.arange(count, dtype=np.float64) / target_fps * source_fps
    phase = np.minimum(phase, len(values) - 1)
    left = np.minimum(phase.astype(np.int64), len(values) - 2)
    blend = (phase - left)[:, None]

    result = (1.0 - blend) * values[left] + blend * values[left + 1]
    qa = values[left, 3:7]
    qb = values[left + 1, 3:7]
    dot = (qa * qb).sum(-1, keepdims=True)
    qb = np.where(dot < 0.0, -qb, qb)
    dot = np.abs(dot).clip(0.0, 1.0)
    theta = np.arccos(dot)
    denom = np.sin(theta)
    large = denom > 1e-6
    wa = np.divide(np.sin((1.0 - blend) * theta), denom, out=(1.0 - blend).copy(), where=large)
    wb = np.divide(np.sin(blend * theta), denom, out=blend.copy(), where=large)
    rot = wa * qa + wb * qb
    result[:, 3:7] = rot / np.linalg.norm(rot, axis=-1, keepdims=True)
    return result.astype(np.float32)


def verify_supermimic_npz(
    path: Path, expected_fps: float = 50.0, min_frames: int = 20
) -> dict[str, Any]:
    """Strict read-only check matching supermimic.data.motion_library.Q1Motions._decode and lengths()."""
    qpos, fps, _ = _read_verified_npz(path, expected_fps, min_frames)
    return {"frames": int(qpos.shape[0]), "fps": fps, "dtype": str(qpos.dtype)}


def _read_verified_npz(
    path: Path, expected_fps: float, min_frames: int
) -> tuple[NDArray[np.float32], float, float | None]:
    with zipfile.ZipFile(path) as zf, zf.open("qpos.npy") as stream:
        version = np.lib.format.read_magic(stream)
        if version == (1, 0):
            header_shape, _, _ = np.lib.format.read_array_header_1_0(stream)
        elif version == (2, 0):
            header_shape, _, _ = np.lib.format.read_array_header_2_0(stream)
        else:
            raise ValueError(f"{path}: unsupported NPY header version {version}")
        if len(header_shape) != 2 or header_shape[1] != 29 or header_shape[0] < min_frames:
            raise ValueError(f"{path}: invalid qpos header shape {header_shape}")

    with np.load(path, allow_pickle=False) as data:
        robot_name = str(data["robot_name"].item())
        if robot_name != "q1_v3":
            raise ValueError(f"{path}: expected robot_name='q1_v3', got {robot_name!r}")
        if str(data["root_quat_order"].item()) != "wxyz":
            raise ValueError(f"{path}: expected root_quat_order='wxyz'")
        fps = float(data["fps"].item())
        if not np.isclose(fps, expected_fps):
            raise ValueError(f"{path}: fps={fps}, expected {expected_fps}")
        names = data["robot_joint_names"].tolist()
        if tuple(names) != Q1_CANONICAL_JOINTS:
            raise ValueError(f"{path}: robot_joint_names mismatch")
        qpos = data["qpos"]
        if (
            qpos.dtype != np.float32
            or qpos.ndim != 2
            or qpos.shape[1] != 29
            or len(qpos) < min_frames
        ):
            raise ValueError(f"{path}: invalid qpos shape/dtype {qpos.shape}/{qpos.dtype}")
        if not np.isfinite(qpos).all():
            raise ValueError(f"{path}: nonfinite qpos")
        norms = np.linalg.norm(qpos[:, 3:7].astype(np.float64), axis=-1)
        if np.any(np.abs(norms - 1.0) > 0.01):
            raise ValueError(f"{path}: root quaternion not unit norm")
        try:
            displacement = float(data["q1_clean_max_hand_disp_mm"].item())
        except (KeyError, TypeError, ValueError):
            displacement = None
        if displacement is not None and not np.isfinite(displacement):
            displacement = None

    return qpos, fps, displacement


def check_supermimic_npz(
    path: Path, checker: FinalPhysicalCheck, min_frames: int = 20
) -> dict[str, Any]:
    qpos, fps, displacement = _read_verified_npz(path, expected_fps=50.0, min_frames=min_frames)
    metrics = checker.measure(qpos.astype(np.float64), fps)
    return {
        "frames": int(len(qpos)),
        "fps": fps,
        **asdict(metrics),
        "max_hand_disp_mm": displacement,
        "hand_disp_review_hint": hand_displacement_warning(displacement, checker.hand_disp_warn_mm),
    }


@dataclass
class ExportRow:
    name: str
    content_name: str
    actor_id: str
    source_path: str
    output_path: str
    source_fps: float
    target_fps: float
    source_frames: int
    output_frames: int
    duration_s: float
    reordered_joints: bool
    verified: bool
    split: str = "train"


def assign_actor_splits(
    df: pd.DataFrame,
    val_ratio: float = 0.1,
    seed: int = 0,
) -> pd.DataFrame:
    out = df.copy()
    if out.empty or val_ratio <= 0.0:
        out["split"] = "train"
        return out
    actors = sorted(out["actor_id"].unique().tolist())
    if len(actors) < 2:
        out["split"] = "train"
        return out
    rng = np.random.default_rng(seed)
    perm = list(actors)
    rng.shuffle(perm)
    n_val = max(1, int(round(len(perm) * val_ratio)))
    if n_val >= len(perm):
        n_val = len(perm) - 1
    val_actors = set(perm[:n_val])
    out["split"] = out["actor_id"].apply(lambda a: "val" if a in val_actors else "train")
    return out


def export_batch_to_supermimic(
    items: list[tuple[Path, Path, str, str]],
    xml_path: Path,
    output_dir: Path,
    target_fps: float = 50.0,
    min_frames: int = 20,
    val_ratio: float = 0.1,
    seed: int = 0,
    *,
    collision_xml_path: Path | None = None,
    mc_xml_path: Path | None = None,
    final_check_max_coll_mm: float = DEFAULT_FINAL_CHECK_MAX_COLL_MM,
    hand_disp_warn_mm: float = DEFAULT_HAND_DISP_WARN_MM,
) -> pd.DataFrame:
    import pandas as pd

    if not np.isclose(target_fps, 50.0):
        raise ValueError("SuperMimic-Q1 requires target_fps == 50.0")
    checker = FinalPhysicalCheck(
        collision_xml_path, mc_xml_path, final_check_max_coll_mm, hand_disp_warn_mm
    )
    helper = next(
        (
            model
            for model in (checker.collision, checker.mc)
            if model.xml_path == xml_path.resolve()
        ),
        None,
    )
    if helper is None:
        helper = Q1ModelHelper(xml_path)
    if tuple(helper.joint_names) != Q1_CANONICAL_JOINTS:
        raise ValueError("XML joint names do not match SuperMimic canonical Q1 order")

    output_dir.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    rows: list[dict[str, Any]] = []
    checks: list[dict[str, Any]] = []

    for src, dst, name, content_name in items:
        pending: Path | None = None
        check: dict[str, Any] = {
            "name": name,
            "content_name": content_name,
            "source_path": str(src.resolve()),
            "output_path": str(dst.resolve()),
        }
        checks.append(check)
        try:
            if src.resolve() == dst.resolve():
                raise ValueError("Export source and destination must differ")
            archive = helper.load_motion(src)
            converted = resample_qpos_slerp(archive.qpos, archive.fps, target_fps=target_fps)
            if len(converted) < min_frames:
                raise ValueError(f"Resampled frames {len(converted)} < min_frames {min_frames}")

            dst.parent.mkdir(parents=True, exist_ok=True)
            digest = hashlib.sha256(src.read_bytes()).hexdigest()

            extra: dict[str, Any] = {}
            for k in (
                "q1_clean_method",
                "q1_clean_status",
                "q1_clean_xml",
                "q1_clean_max_arm_delta_deg",
                "q1_clean_max_hand_disp_mm",
                "q1_clean_max_com_xy_shift_mm",
                "q1_clean_arm_coll_max_mm_before",
                "q1_clean_arm_coll_max_mm_after",
                "q1_clean_verify_xml_max_mm",
            ):
                if k in archive.raw_payload:
                    val = archive.raw_payload[k]
                    arr = np.asarray(val)
                    if arr.dtype != object:
                        extra[k] = arr

            with tempfile.NamedTemporaryFile(
                mode="wb", suffix=".tmp", dir=dst.parent, delete=False
            ) as stream:
                pending = Path(stream.name)
                np.savez_compressed(
                    stream,
                    qpos=converted,
                    robot_joint_names=np.asarray(Q1_CANONICAL_JOINTS, dtype=str),
                    robot_name=np.array("q1_v3"),
                    root_quat_order=np.array("wxyz"),
                    fps=np.array(float(target_fps), dtype=np.float64),
                    source_file=np.array(display_path(src, dst.parent)),
                    source_fps=np.array(float(archive.fps), dtype=np.float64),
                    source_npz_sha256=np.array(digest),
                    import_method=np.array("umr_q1_pipeline_v1"),
                    resample_method=np.array("linear_xyz_joints_shortest_path_slerp_v1"),
                    **extra,
                )
            check.update(check_supermimic_npz(pending, checker, min_frames=min_frames))
            if not check["final_check_passed"]:
                dst.unlink(missing_ok=True)
                check["final_check_status"] = "collision_rejected"
                check["error"] = (
                    f"Arm penetration exceeds {final_check_max_coll_mm:g} mm in at least one XML"
                )
                continue

            pending.replace(dst)
            check["final_check_status"] = "passed"

            rows.append(
                {
                    **asdict(
                        ExportRow(
                            name=name,
                            content_name=content_name,
                            actor_id=extract_actor_id(name),
                            source_path=str(src.resolve()),
                            output_path=str(dst.resolve()),
                            source_fps=round(float(archive.fps), 4),
                            target_fps=float(target_fps),
                            source_frames=int(len(archive.qpos)),
                            output_frames=int(len(converted)),
                            duration_s=round(len(converted) / target_fps, 3),
                            reordered_joints=bool(archive.reordered),
                            verified=True,
                        )
                    ),
                    **{column: check[column] for column in CHECK_METRIC_COLUMNS},
                }
            )
        except Exception as exc:
            check["final_check_status"] = "export_error"
            check["error"] = str(exc)
        finally:
            if pending is not None:
                pending.unlink(missing_ok=True)

    report = pd.DataFrame(
        checks,
        columns=[
            "name",
            "content_name",
            "source_path",
            "output_path",
            "frames",
            "fps",
            "final_check_status",
            *CHECK_METRIC_COLUMNS,
            "error",
        ],
    )
    report.to_csv(output_dir / FINAL_CHECK_REPORT_NAME, index=False)
    df = pd.DataFrame(
        rows, columns=[*(field.name for field in fields(ExportRow)), *CHECK_METRIC_COLUMNS]
    )
    df = assign_actor_splits(df, val_ratio=val_ratio, seed=seed)
    df = df.sort_values(["split", "content_name", "name"]).reset_index(drop=True)
    df.to_csv(output_dir / "manifest.csv", index=False)

    train_paths = [
        display_path(Path(path), output_dir) for path in df[df["split"] == "train"]["output_path"]
    ]
    val_paths = [
        display_path(Path(path), output_dir) for path in df[df["split"] == "val"]["output_path"]
    ]
    (output_dir / "train_paths.txt").write_text(
        "\n".join(train_paths) + ("\n" if train_paths else ""), encoding="utf-8"
    )
    (output_dir / "val_paths.txt").write_text(
        "\n".join(val_paths) + ("\n" if val_paths else ""), encoding="utf-8"
    )

    failures = report[report["final_check_status"] != "passed"]
    if not failures.empty:
        failures[["name", "source_path", "error", "final_check_status"]].to_csv(
            output_dir / "export_errors.csv", index=False
        )
    else:
        (output_dir / "export_errors.csv").unlink(missing_ok=True)

    elapsed = time.perf_counter() - started
    collision_rejected = int((report["final_check_status"] == "collision_rejected").sum())
    errors = failures[failures["final_check_status"] == "export_error"]
    hand_warnings = int(report["hand_disp_review_hint"].fillna("").ne("").sum())
    support_foot_height_mm = SUPPORT_FOOT_HEIGHT_M * 1000.0
    summary = [
        "# SuperMimic 50 Hz Export Summary",
        "",
        f"- Exported & strictly verified clips: **{len(df)}**",
        f"- Final collision rejects: **{collision_rejected}** (export errors: {len(errors)})",
        f"- Maximum arm penetration allowed in either XML: **{final_check_max_coll_mm:g} mm**",
        f"- Hand displacement review hints: **{hand_warnings}** (threshold: {hand_disp_warn_mm:g} mm)",
        f"- Train clips: **{len(train_paths)}** ({df[df['split'] == 'train']['actor_id'].nunique()} actors)",
        f"- Val clips: **{len(val_paths)}** ({df[df['split'] == 'val']['actor_id'].nunique()} actors)",
        f"- Total frames @ 50 Hz: **{int(df['output_frames'].sum())}** ({df['duration_s'].sum():.1f} s)",
        f"- Runtime: **{elapsed:.2f} s**",
        f"- Collision XML: `{display_path(checker.collision.xml_path, output_dir)}`",
        f"- MC XML: `{display_path(checker.mc.xml_path, output_dir)}`",
        f"- [Per-clip final checks]({FINAL_CHECK_REPORT_NAME}) include MC support-foot XY speeds across consecutive frames where the sole is less than {support_foot_height_mm:g} mm above the floor at both endpoints.",
        "- Contract verified (`allow_pickle=False`, `robot_name=q1_v3`, `root_quat_order=wxyz`, `fps=50.0`, `float32`, unit quat, zip NPY header).",
    ]
    (output_dir / "export_summary.md").write_text("\n".join(summary) + "\n", encoding="utf-8")
    if df.empty and collision_rejected == 0:
        raise RuntimeError(
            f"No clips exported (errors={len(errors)}): {errors.head(3).to_dict(orient='records')}"
        )
    return df


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Convert UMR/cleaned Q1 NPZs (e.g. 120 Hz) into SuperMimic-Q1 50 Hz contract NPZs with actor-grouped splits."
    )
    p.add_argument("--input-dir", type=Path, default=None, help="Directory of input NPZ files.")
    p.add_argument(
        "--manifest",
        type=Path,
        default=None,
        help="Optional CSV manifest (e.g. supermimic_trainable.csv).",
    )
    p.add_argument(
        "--output-dir",
        type=Path,
        required=True,
        help="Output directory for 50 Hz NPZs and train/val manifests.",
    )
    p.add_argument(
        "--xml", type=Path, default=None, help="Optional XML used to decode source poses."
    )
    p.add_argument(
        "--collision-xml", type=Path, help="Collision model for the final physical check."
    )
    p.add_argument("--verify-xml", type=Path, help="MC model for the final physical check.")
    add_final_check_args(p)
    p.add_argument(
        "--target-fps",
        type=float,
        default=50.0,
        help="Target FPS (must be 50.0 for SuperMimic-Q1).",
    )
    p.add_argument("--min-frames", type=int, default=20, help="Minimum output frame count.")
    p.add_argument(
        "--val-ratio",
        type=float,
        default=0.1,
        help="Actor-grouped validation ratio (0 disables split).",
    )
    p.add_argument("--seed", type=int, default=0, help="Random seed for actor split.")
    p.add_argument(
        "--limit", type=int, default=0, help="Optional max number of clips to convert (0 = all)."
    )
    return p.parse_args()


def main() -> None:
    import pandas as pd

    args = parse_args()
    xml_path = resolve_default_xml(args.xml)
    npz_out = args.output_dir / "npz"
    items: list[tuple[Path, Path, str, str]] = []

    if args.manifest is not None:
        df = pd.read_csv(args.manifest)
        path_col = next(
            (c for c in ("final_path", "output_path", "path", "npz_path") if c in df.columns), None
        )
        if path_col is None:
            raise ValueError(f"Manifest {args.manifest} missing path column")
        name_col = next((c for c in ("name", "move_name") if c in df.columns), None)
        cat_col = next((c for c in ("content_name", "category") if c in df.columns), None)
        for row in df.to_dict(orient="records"):
            raw = Path(str(row[path_col]))
            src = raw if raw.is_absolute() else (args.input_dir / raw if args.input_dir else raw)
            if not src.is_file():
                continue
            name = str(row[name_col]) if name_col and pd.notna(row[name_col]) else src.stem
            cat = (
                str(row[cat_col])
                if cat_col and pd.notna(row[cat_col]) and str(row[cat_col]).strip()
                else infer_content_name(src)
            )
            if args.input_dir and src.resolve().is_relative_to(args.input_dir.resolve()):
                rel = src.resolve().relative_to(args.input_dir.resolve())
            else:
                rel = Path(f"{src.stem}.npz")
            items.append((src.resolve(), (npz_out / rel).resolve(), name, cat))
    elif args.input_dir is not None:
        in_root = args.input_dir.resolve()
        for src in sorted(in_root.rglob("*.npz")):
            if "correspondence" in src.name.lower():
                continue
            rel = src.relative_to(in_root)
            items.append((src, (npz_out / rel).resolve(), src.stem, infer_content_name(src)))
    else:
        raise SystemExit("Provide --input-dir and/or --manifest")

    if args.limit > 0:
        items = items[: args.limit]
    if not items:
        raise SystemExit("No NPZ files matched inputs.")

    df = export_batch_to_supermimic(
        items=items,
        xml_path=xml_path,
        output_dir=args.output_dir,
        target_fps=args.target_fps,
        min_frames=args.min_frames,
        val_ratio=args.val_ratio,
        seed=args.seed,
        collision_xml_path=args.collision_xml,
        mc_xml_path=args.verify_xml,
        final_check_max_coll_mm=args.final_check_max_coll_mm,
        hand_disp_warn_mm=args.hand_disp_warn_mm,
    )
    if df.empty:
        raise SystemExit(
            f"No clips passed the final physical check. See {args.output_dir / FINAL_CHECK_REPORT_NAME}."
        )
    print(
        f"[EXPORT OK] clips={len(df)} train={(df['split'] == 'train').sum()} "
        f"val={(df['split'] == 'val').sum()} frames={int(df['output_frames'].sum())} "
        f"verified={int(df['verified'].sum())}/{len(df)}"
    )


if __name__ == "__main__":
    main()
