from __future__ import annotations

import importlib.util
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
from supermimic.envs.robot import Q1Robot
from supermimic.models import MotionPolicy, goal_features
from supermimic.runners.inference import load_checkpoint_bundle
from supermimic.tools import eval_splits, export_onnx

REPO_ROOT = Path(__file__).resolve().parents[2]


def test_categories_prefer_date_qualified_manifest_id(tmp_path: Path) -> None:
    manifest = tmp_path / "companion.csv"
    manifest.write_text(
        "move_name,move_soma_uniform_path,motion_group\n"
        "walk_001__A146,soma_uniform/bvh/230125/walk_001__A146.bvh,companion_gesture\n"
        "walk_001__A146,soma_uniform/bvh/230126/walk_001__A146.bvh,dance\n"
        "bow_001__A147,soma_uniform/bvh/230125/bow_001__A147.bvh,companion_gesture\n",
        encoding="utf-8",
    )
    categories = eval_splits.ManifestCategories(manifest)
    assert categories.classify(Path("230125__WALK_001__A146_q1_v3.npz")) == (
        "companion_gesture",
        "manifest_exact",
    )
    assert categories.classify(Path("230126__walk_001__A146.npz")) == ("dance", "manifest_exact")
    assert categories.classify(Path("230126__walk_001__A146_q1_v3.npz")) == (
        "dance",
        "manifest_exact",
    )
    assert categories.classify(Path("bow_001__A147_q1_v3.npz")) == (
        "companion_gesture",
        "manifest_name",
    )
    assert categories.classify(Path("walk_001__A146.npz")) == ("locomotion", "filename")
    assert not categories.has_action_metadata

    with manifest.open("a", encoding="utf-8") as stream:
        stream.write("walk_001__A146,soma_uniform/bvh/230125/walk_001__A146.bvh,dance\n")
    with pytest.raises(ValueError, match="conflicting categories"):
        eval_splits.ManifestCategories(manifest)


def test_manifest_group_names_match_filename_fallback(tmp_path: Path) -> None:
    manifest = tmp_path / "companion.csv"
    manifest.write_text(
        "move_name,move_soma_uniform_path,motion_group\n"
        "crawl__A001,soma_uniform/bvh/230125/crawl__A001.bvh,floor_motion\n"
        "hop__A002,soma_uniform/bvh/230125/hop__A002.bvh,high_dynamic\n",
        encoding="utf-8",
    )
    categories = eval_splits.ManifestCategories(manifest)
    assert categories.classify(Path("230125__crawl__A001_q1_v3.npz")) == (
        "floor_motion",
        "manifest_exact",
    )
    assert categories.classify(Path("hop__A002.npz")) == ("high_dynamic", "manifest_name")
    assert categories.classify(Path("crawl__A003.npz")) == ("floor_motion", "filename")
    assert categories.classify(Path("hop__A004.npz")) == ("high_dynamic", "filename")


def _make_synthetic_checkpoint(tmp_path: Path) -> tuple[Path, Path, Q1Robot, MotionPolicy]:
    xml = REPO_ROOT / "assets" / "q1_v3" / "xml" / "q1_v3_mc.xml"
    robot = Q1Robot(xml, modeled_action_delay=True)
    actor = MotionPolicy(robot, (64, 64), activation="silu", network_profile="legacy").eval()

    motion_dir = tmp_path / "val_motions"
    motion_dir.mkdir()
    qpos = np.tile(robot.model.qpos0.astype(np.float32), (30, 1))
    motion_paths: list[str] = []
    for fname in ("wave_hello_001__A001.npz", "dance_basic_001__A002.npz"):
        p = motion_dir / fname
        np.savez(
            p,
            qpos=qpos,
            fps=np.float32(50.0),
            robot_name="q1_v3",
            root_quat_order="wxyz",
            robot_joint_names=np.asarray(robot.joint_names),
        )
        motion_paths.append(str(p))

    ckpt = tmp_path / "checkpoint_100.pt"
    torch.save(
        {
            "iteration": 100,
            "config": {
                "robot_xml": str(xml),
                "action_scale": 0.5,
                "physics_timestep": 0.002,
                "use_tn": True,
                "modeled_action_delay": True,
                "network_activation": "silu",
                "network_profile": "legacy",
            },
            "identity": {
                "asset_sha256": robot.asset_sha256,
                "actor_hidden": [64, 64],
                "motion_paths": motion_paths,
            },
            "robot": robot.state_dict(),
            "actor": actor.state_dict(),
        },
        ckpt,
    )
    return ckpt, motion_dir, robot, actor


def test_eval_splits_helpers_and_markdown(tmp_path: Path) -> None:
    ckpt, motion_dir, _, _ = _make_synthetic_checkpoint(tmp_path)
    collected = eval_splits._collect_motion_paths(
        {}, motion_dir, None, max_motions=0, sample_seed=0
    )
    assert len(collected) == 2
    manifest = tmp_path / "motions.txt"
    entries = "\n".join(path.relative_to(tmp_path).as_posix() for path in collected)
    manifest.write_text(f"# generated split\n\n{entries}\n", encoding="utf-8")
    assert (
        eval_splits._collect_motion_paths({}, None, manifest, max_motions=0, sample_seed=0)
        == collected
    )

    rows = [
        {
            "motion": "wave_hello_001__A001.npz",
            "category": eval_splits.classify_motion_group("wave_hello_001__A001"),
            "failed": False,
            "evaluated_steps": 29,
            "reference_steps": 29,
            "completion_ratio": 1.0,
            "max_height_error": 0.02,
            "max_tilt_error": 0.05,
            "normalized_return": 0.92,
        },
        {
            "motion": "dance_basic_001__A002.npz",
            "category": eval_splits.classify_motion_group("dance_basic_001__A002"),
            "failed": True,
            "evaluated_steps": 15,
            "reference_steps": 29,
            "completion_ratio": 0.5172,
            "max_height_error": 0.28,
            "max_tilt_error": 0.85,
            "normalized_return": 0.41,
        },
    ]
    summary = eval_splits._summarize_rows(rows)
    assert summary["success_rate"] == 0.5
    md = eval_splits.render_markdown_report(
        [
            {
                "checkpoint_name": "checkpoint_100",
                "iteration": 100,
                "split": "val",
                "elapsed_seconds": 1.0,
                **summary,
            }
        ]
    )
    assert "companion_gesture" in md and "dance" in md

    if importlib.util.find_spec("fcntl") is not None:
        live = eval_splits.evaluate_checkpoint(
            ckpt,
            motion_dir=motion_dir,
            split_name="val",
            device="cpu",
            allow_train_overlap=True,
        )
        assert live["motions"] == 2


def test_val_requires_motion_source_before_loading_checkpoint(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="--motion-dir.*--motion-list"):
        eval_splits.evaluate_checkpoint(tmp_path / "missing.pt", split_name="val", device="cpu")


def test_val_rejects_training_overlap_before_sampling(tmp_path: Path) -> None:
    training_path = tmp_path / "230125__wave__A146.npz"
    training_path.touch()
    other_path = tmp_path / "230126__wave__A146.npz"
    other_path.touch()
    motion_list = tmp_path / "validation.txt"
    motion_list.write_text(f"{other_path.name}\n{training_path.name}\n", encoding="utf-8")
    checkpoint_path = tmp_path / "checkpoint.pt"
    torch.save(
        {
            "config": {},
            "identity": {
                "motion_paths": [
                    r"D:\server\soma_uniform\230125\wave__A146_q1_v3.npz",
                ]
            },
        },
        checkpoint_path,
    )
    with pytest.raises(ValueError, match=r"230125__wave__A146.*--allow-train-overlap"):
        eval_splits.evaluate_checkpoint(
            checkpoint_path,
            motion_list=motion_list,
            split_name="val",
            max_motions=1,
            sample_seed=0,
            device="cpu",
        )


def test_val_overlap_requires_exact_path_or_date_qualified_clip(tmp_path: Path) -> None:
    identity = {
        "motion_paths": [
            "/data/training/soma_uniform/230125/wave__A146_q1_v3.npz",
            str(tmp_path / "train" / ".." / "local.npz"),
            "/data/training/wave__A146.npz",
        ]
    }
    for name in ("230126__wave__A146.npz", "wave__A146.npz", "local.npz"):
        (tmp_path / name).touch()
    with pytest.raises(ValueError, match=r"local\.npz"):
        eval_splits._collect_motion_paths(
            identity, tmp_path, None, max_motions=0, sample_seed=0, split_name="val"
        )
    allowed = eval_splits._collect_motion_paths(
        identity,
        tmp_path,
        None,
        max_motions=0,
        sample_seed=0,
        split_name="val",
        allow_train_overlap=True,
    )
    assert tmp_path / "local.npz" in allowed
    (tmp_path / "local.npz").unlink()
    selected = eval_splits._collect_motion_paths(
        identity, tmp_path, None, max_motions=0, sample_seed=0, split_name="val"
    )
    assert selected == sorted([tmp_path / "230126__wave__A146.npz", tmp_path / "wave__A146.npz"])


def test_report_breaks_down_official_seen_and_zero_shot_actions(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    ckpt, motion_dir, _, _ = _make_synthetic_checkpoint(tmp_path)
    for date, clip in (
        ("230126", "wave_hello_001__A001"),
        ("230127", "dance_basic_001__A002"),
    ):
        (motion_dir / f"{clip}.npz").rename(motion_dir / f"{date}__{clip}.npz")
    shutil.copyfile(
        motion_dir / "230126__wave_hello_001__A001.npz",
        motion_dir / "230128__wave_hello_001__A001.npz",
    )
    manifest = tmp_path / "full.csv"
    manifest.write_text(
        "move_name,content_name,move_soma_uniform_path,split,motion_group\n"
        "another_clip,wave_hello,soma_uniform/bvh/230125/another_clip.bvh,train,companion_gesture\n"
        "wave_hello_001__A001,other,soma_uniform/bvh/230125/wave_hello_001__A001.bvh,val,dance\n"
        "wave_hello_001__A001,wave_hello,soma_uniform/bvh/230126/wave_hello_001__A001.bvh,val,companion_gesture\n"
        r"dance_basic_001__A002,dance_basic,D:\data\soma_uniform\bvh\230127\dance_basic_001__A002.bvh"
        ",val,dance\n",
        encoding="utf-8",
    )
    categories = eval_splits.ManifestCategories(manifest)
    assert categories.classify_action("230128__dance_basic_001__A002.npz") == (None, "unknown")
    assert categories.classify_action("wave_hello_001__A001.npz") == (None, "unknown")
    assert categories.classify_action("dance_basic_001__A002.npz") == (
        "dance_basic",
        "unseen_action",
    )

    output_dir = tmp_path / "output"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "eval_splits.py",
            "--checkpoint",
            str(ckpt),
            "--motion-dir",
            str(motion_dir),
            "--manifest-csv",
            str(manifest),
            "--split-name",
            "val",
            "--device",
            "cpu",
            "--output-dir",
            str(output_dir),
        ],
    )
    eval_splits.main()
    report = json.loads((output_dir / "checkpoint_100_val.json").read_text(encoding="utf-8"))
    assert report["robot"] == "q1_v3"
    assert [(r["content_name"], r["action_group"]) for r in report["results"]] == [
        ("wave_hello", "seen_action"),
        ("dance_basic", "unseen_action"),
        (None, "unknown"),
    ]
    assert report["action_groups"]["seen_action"]["count"] == 1
    assert report["action_groups"]["unseen_action"]["count"] == 1
    assert report["action_groups"]["unknown"]["count"] == 1
    markdown = (output_dir / "eval_summary_val.md").read_text(encoding="utf-8")
    assert "| Seen Action (unseen actor) | 1 |" in markdown
    assert "| Unseen Action (Zero-Shot) | 1 |" in markdown
    assert (
        "| `230127__dance_basic_001__A002.npz` | `dance_basic` | Unseen Action (Zero-Shot) |"
        in markdown
    )


def test_export_onnx_wrappers_and_strip_prefix(tmp_path: Path) -> None:
    ckpt, _, robot, actor = _make_synthetic_checkpoint(tmp_path)
    ref_wrapper = export_onnx._ReferencesPolicyWrapper(robot, actor).eval()
    goal_wrapper = export_onnx._GoalPolicyWrapper(actor).eval()

    torch.manual_seed(0)
    history = torch.randn(1, 10, robot.obs_dim, dtype=torch.float32)
    refs = torch.randn(1, 10, robot.physical_dim, dtype=torch.float32)
    refs[..., 3:7] = refs[..., 3:7] / refs[..., 3:7].norm(dim=-1, keepdim=True).clamp_min(1e-6)

    with torch.no_grad():
        g = goal_features(robot, refs)
        direct = actor(history, g)
        assert torch.allclose(direct, ref_wrapper(history, refs), atol=1e-6)
        assert torch.allclose(direct, goal_wrapper(history, g), atol=1e-6)

    assert "encoder.0.weight" in export_onnx._strip_compile_prefix(
        {"_orig_mod.encoder.0.weight": torch.zeros(1)}
    )
    if importlib.util.find_spec("onnx") is not None:
        out_onnx = tmp_path / "policy.onnx"
        meta = export_onnx.export_checkpoint_to_onnx(ckpt, out_onnx)
        assert out_onnx.is_file() and meta["action_dim"] == 22


def test_load_checkpoint_bundle_strips_compile_prefix_and_reads_architecture(
    tmp_path: Path,
) -> None:
    ckpt, _, _, actor = _make_synthetic_checkpoint(tmp_path)
    payload = torch.load(ckpt, map_location="cpu", weights_only=True)
    payload["actor"] = {f"_orig_mod.{k}": v for k, v in payload["actor"].items()}
    payload["config"].pop("network_activation", None)
    payload["identity"]["network_architecture"] = {
        "activation": "silu",
        "representation": "heading",
        "network_profile": "legacy",
    }
    compiled_ckpt = tmp_path / "checkpoint_compiled.pt"
    torch.save(payload, compiled_ckpt)

    bundle = load_checkpoint_bundle(compiled_ckpt, device="cpu", fp32_actor=True)
    assert bundle.actor is not None
    assert bundle.actor.mlp_precision == "fp32"
    for key, expected in actor.state_dict().items():
        torch.testing.assert_close(bundle.actor.state_dict()[key], expected)
