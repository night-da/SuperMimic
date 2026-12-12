from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from q1_pipeline import runner
from q1_pipeline.cli import main as pipeline_main
from q1_pipeline.exporter import export_batch_to_supermimic
from q1_pipeline.geometry import Q1ModelHelper, resolve_mc_xml

MC_ONLY_COLLISION = [-1.50694, 0.44488, 0.63792, -0.44199, 0.81658, -0.50908, 0.64217, -0.24083]
COLLISION_XML_ONLY = [1.48602, 1.22154, 0.24940, 0.48420, 1.29390, -0.97933, 0.70470, -0.85190]


@pytest.fixture(scope="module")
def mc_model() -> Q1ModelHelper:
    return Q1ModelHelper(resolve_mc_xml())


def _write_motion(
    path: Path,
    helper: Q1ModelHelper,
    arm_pose: list[float] | None = None,
    collision_frame: int = 2,
    slip_mps: float = 0.0,
    hand_disp_mm: float | None = None,
) -> None:
    fps = 100.0
    qpos = np.repeat(helper.model.qpos0[None, :], 41, axis=0)
    helper.pose(qpos[0])
    qpos[:, 2] -= helper.geom_lower_bounds()[helper.foot_geom_local_mask].min()
    qpos[:, 0] += np.arange(len(qpos)) * slip_mps / fps
    if arm_pose is not None:
        qpos[collision_frame, helper.arm_qpos_idx] = arm_pose
    metadata = (
        {"q1_clean_max_hand_disp_mm": hand_disp_mm, "q1_clean_status": "cleaned_pass"}
        if hand_disp_mm is not None
        else {}
    )
    np.savez(
        path,
        qpos=qpos.astype(np.float32),
        fps=fps,
        robot_joint_names=np.asarray(helper.joint_names),
        **metadata,
    )


def test_export_final_check_audits_resampled_frames_and_both_xmls(
    tmp_path: Path, mc_model: Q1ModelHelper
) -> None:
    export_dir = tmp_path / "export"
    items = []
    for name, arm_pose, frame in (
        ("mc_only__A001", MC_ONLY_COLLISION, 2),
        ("collision_only__A002", COLLISION_XML_ONLY, 2),
        ("wave__A003", MC_ONLY_COLLISION, 3),
    ):
        source = tmp_path / f"{name}.npz"
        output = export_dir / "npz" / source.name
        _write_motion(
            source,
            mc_model,
            arm_pose=arm_pose,
            collision_frame=frame,
            slip_mps=0.5,
            hand_disp_mm=120.0 if name.startswith("wave") else None,
        )
        items.append((source, output, name, name.split("__")[0]))

    survivors = export_batch_to_supermimic(items, mc_model.xml_path, export_dir)
    assert survivors["name"].tolist() == ["wave__A003"]
    assert survivors["output_frames"].tolist() == [21]
    assert survivors["hand_disp_review_hint"].tolist() == ["hand_displacement_exceeds_100_mm"]
    assert survivors["foot_slip_samples"].tolist() == [40]
    assert survivors.loc[0, "foot_slip_median_mps"] == pytest.approx(0.5, abs=1e-5)
    assert survivors.loc[0, "foot_slip_p90_mps"] == pytest.approx(0.5, abs=1e-5)
    assert sorted(path.name for path in (export_dir / "npz").iterdir()) == ["wave__A003.npz"]
    assert pd.read_csv(export_dir / "manifest.csv")["name"].tolist() == ["wave__A003"]
    assert (export_dir / "train_paths.txt").read_text(encoding="utf-8") == ("npz/wave__A003.npz\n")
    with np.load(export_dir / "npz" / "wave__A003.npz", allow_pickle=False) as archive:
        assert not Path(str(archive["source_file"].item())).is_absolute()
    assert (export_dir / "val_paths.txt").read_text(encoding="utf-8") == ""

    checks = pd.read_csv(export_dir / "final_check.csv").set_index("name")
    assert checks.loc["mc_only__A001", "collision_xml_arm_coll_max_mm"] < 1
    assert checks.loc["mc_only__A001", "mc_xml_arm_coll_max_mm"] > 1
    assert checks.loc["collision_only__A002", "collision_xml_arm_coll_max_mm"] > 1
    assert checks.loc["collision_only__A002", "mc_xml_arm_coll_max_mm"] < 1
    assert checks["final_check_status"].tolist() == [
        "collision_rejected",
        "collision_rejected",
        "passed",
    ]
    assert checks["fps"].tolist() == [50, 50, 50]

    assert export_batch_to_supermimic(items[:2], mc_model.xml_path, export_dir).empty
    assert pd.read_csv(export_dir / "manifest.csv").empty
    assert (export_dir / "train_paths.txt").read_text(encoding="utf-8") == ""


def test_audit_50hz_is_read_only_and_reports_invalid_files(
    tmp_path: Path, mc_model: Q1ModelHelper, capsys: pytest.CaptureFixture[str]
) -> None:
    source = tmp_path / "mc_only.npz"
    _write_motion(source, mc_model, arm_pose=MC_ONLY_COLLISION, slip_mps=0.5)
    export_dir = tmp_path / "export"
    audited = export_dir / "npz"
    nested = audited / "nested" / source.name
    result = export_batch_to_supermimic(
        [(source, nested, "mc_only", "mc_only")],
        mc_model.xml_path,
        export_dir,
        final_check_max_coll_mm=10.0,
    )
    assert len(result) == 1
    (audited / "invalid.npz").write_bytes(b"invalid archive")
    snapshots = {p: (p.stat().st_mtime_ns, p.read_bytes()) for p in audited.rglob("*.npz")}

    with pytest.raises(SystemExit) as exit_info:
        pipeline_main(["audit-50hz", "--input-dir", str(audited)])
    assert exit_info.value.code == 1
    report = json.loads(capsys.readouterr().out)
    assert not Path(report["input_dir"]).is_absolute()
    assert not Path(report["checks"]["collision_xml"]).is_absolute()
    assert not Path(report["checks"]["mc_xml"]).is_absolute()
    assert report["counts"] == {
        "total": 2,
        "passed": 0,
        "collision_rejected": 1,
        "invalid": 1,
        "hand_disp_warnings": 0,
    }
    checked = report["clips"][1]
    assert checked["path"] == "nested/mc_only.npz"
    assert checked["mc_xml_arm_coll_max_mm"] == result.loc[0, "mc_xml_arm_coll_max_mm"]
    assert checked["foot_slip_p90_mps"] == result.loc[0, "foot_slip_p90_mps"]
    assert checked["joint_velocity_over_20_frames"] >= 1
    assert checked["arm_velocity_over_18_frames"] >= 1
    assert checked["joint_velocity_peak_rads"] > 20
    assert checked["arm_velocity_peak_rads"] > 18
    assert "strict_foot_slip_samples" in checked
    assert report["summary"]["mc_xml_over_limit"] == 1
    assert report["summary"]["arm_velocity_over_18_clips"] == 1
    assert report["summary"]["reference_slip_1mm_p90_distribution"]["clips"] == 1
    output_json, output_md = tmp_path / "audit.json", tmp_path / "audit.md"
    with pytest.raises(SystemExit) as saved_exit:
        pipeline_main(
            [
                "audit-50hz",
                "--input-dir",
                str(audited),
                "--output-json",
                str(output_json),
                "--output-md",
                str(output_md),
            ]
        )
    assert saved_exit.value.code == 1
    assert json.loads(output_json.read_text(encoding="utf-8"))["summary"]["mc_xml_over_limit"] == 1
    assert "top_reference_slip_1mm" in output_md.read_text(encoding="utf-8")
    assert {p: (p.stat().st_mtime_ns, p.read_bytes()) for p in audited.rglob("*.npz")} == snapshots


def test_runner_applies_final_gate_to_ready_and_cleaned_clips(
    tmp_path: Path, mc_model: Q1ModelHelper, monkeypatch: pytest.MonkeyPatch
) -> None:
    input_dir = tmp_path / "input"
    input_dir.mkdir()
    output_dir = tmp_path / "pipeline"
    ready = input_dir / "idle__A001.npz"
    clean_input = input_dir / "wave__A002.npz"
    clean_rejected = input_dir / "wave__A003.npz"
    _write_motion(ready, mc_model, arm_pose=MC_ONLY_COLLISION)
    _write_motion(clean_input, mc_model)
    _write_motion(clean_rejected, mc_model)
    selected = pd.DataFrame(
        [
            {
                "name": src.stem,
                "content_name": src.stem.split("__")[0],
                "path": str(src),
                "tier": tier,
                "domain": "standard_flat",
                "quality_score": 100,
                "arm_coll_max_mm": 0,
            }
            for src, tier in (
                (ready, "clean_ready"),
                (clean_input, "needs_arm_clean"),
                (clean_rejected, "needs_arm_clean"),
            )
        ]
    )

    def fake_clean(items, *_args, **kwargs):
        assert kwargs["verify_xml_path"] is None
        rows = []
        for source, output, name in items:
            _write_motion(
                output,
                mc_model,
                arm_pose=MC_ONLY_COLLISION if source == clean_rejected else None,
                hand_disp_mm=120.0,
            )
            rows.append(
                {
                    "name": name,
                    "input_path": str(source),
                    "output_path": str(output),
                    "status": "cleaned_pass",
                    "arm_coll_max_mm_before": 5,
                    "arm_coll_max_mm_after": 0,
                    "verify_xml_arm_coll_max_mm": 0,
                    "max_arm_delta_deg": 5,
                    "max_hand_disp_mm": 120,
                    "max_com_xy_shift_mm": 0,
                }
            )
        return pd.DataFrame(rows), []

    monkeypatch.setattr(runner, "run_screening", lambda **_: (selected, selected, None))
    monkeypatch.setattr(runner, "run_batch_clean", fake_clean)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "q1-pipeline run",
            "--input-dir",
            str(input_dir),
            "--output-dir",
            str(output_dir),
            "--no-verify-xml",
        ],
    )
    runner.main()

    candidates = pd.read_csv(output_dir / "supermimic_candidates.csv").set_index("name")
    assert candidates["final_status"].to_dict() == {
        ready.stem: "clean_ready",
        clean_input.stem: "cleaned_pass",
        clean_rejected.stem: "cleaned_pass",
    }
    assert candidates["final_check_status"].to_dict() == {
        ready.stem: "collision_rejected",
        clean_input.stem: "passed",
        clean_rejected.stem: "collision_rejected",
    }
    assert (
        candidates.loc[clean_input.stem, "hand_disp_review_hint"]
        == "hand_displacement_exceeds_100_mm"
    )
    assert pd.read_csv(output_dir / "supermimic_trainable.csv")["name"].tolist() == [
        clean_input.stem
    ]
    assert pd.read_csv(output_dir / "splits" / "full_manifest.csv")["name"].tolist() == [
        clean_input.stem
    ]
