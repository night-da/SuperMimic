import errno
import json
import os
import runpy
import shutil
import subprocess
import sys
from pathlib import Path

import pandas as pd
import pytest
from q1_pipeline import subset_builder
from q1_pipeline.geometry import infer_content_name

ROOT = Path(__file__).resolve().parents[2]
prepare = runpy.run_path(str(ROOT / "retargeting/scripts/prepare_inputs.py"))["prepare"]
check_repo = runpy.run_path(str(ROOT / "tests/check_release_hygiene.py"))["check_repo"]


def test_subset_command_defaults_to_splits(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    outputs: list[Path] = []

    def record_output(
        _root: Path, output_dir: Path, _cfg: subset_builder.SubsetConfig
    ) -> dict[str, pd.DataFrame]:
        outputs.append(output_dir)
        return {}

    monkeypatch.setattr(subset_builder, "build_subsets", record_output)
    monkeypatch.setattr(sys, "argv", ["q1-pipeline subset", "--pipeline-dir", str(tmp_path)])
    subset_builder.main()
    assert outputs == [tmp_path / "splits"]


def test_manifest_export_uses_public_columns_and_values(tmp_path: Path) -> None:
    metadata = tmp_path / "seed_metadata.csv"
    metadata.write_text(
        "move_name,content_name,category,actor_uid,move_soma_uniform_path\n"
        "crawl__A001,crawl,Unusual Locomotion,A001,soma_uniform/bvh/230125/crawl__A001.bvh\n"
        "hop__A002,hop,Sports,A002,soma_uniform/bvh/230125/hop__A002.bvh\n",
        encoding="utf-8",
    )
    splits = tmp_path / "pipeline" / "splits"
    splits.mkdir(parents=True)
    (splits / "full_manifest.csv").write_text(
        "name,split,motion_group,final_status,arm_coll_max_mm_after,"
        "verify_xml_arm_coll_max_mm,max_arm_delta_deg,after50hz_max_joint_vel_rads\n"
        "230125__crawl__A001_q1_v3,train,floor_motion,clean_ready,0.00,0.00,0.00,5.75\n"
        "230125__hop__A002_q1_v3,val,high_dynamic,cleaned_pass,0.14,0.42,9.25,7.50\n",
        encoding="utf-8",
    )
    output = tmp_path / "export"
    subprocess.run(
        [
            sys.executable,
            str(ROOT / "pipeline/src/q1_pipeline/manifest_export.py"),
            "--seed-metadata",
            str(metadata),
            "--pipeline-dir",
            str(splits.parent),
            "--output-dir",
            str(output),
        ],
        check=True,
    )
    result = pd.read_csv(output / "full.csv")
    assert list(result.columns) == [
        "move_name",
        "content_name",
        "category",
        "actor_uid",
        "move_soma_uniform_path",
        "split",
        "motion_group",
        "clean_status",
        "arm_collision_mm",
        "arm_delta_deg",
        "max_joint_vel_rads",
    ]
    assert result["motion_group"].tolist() == ["floor_motion", "high_dynamic"]
    assert result["clean_status"].tolist() == ["original", "cleaned"]
    assert result["arm_collision_mm"].tolist() == [0.0, 0.42]


def test_manifest_export_prefers_splits_and_reads_legacy_dirs(tmp_path: Path) -> None:
    find_subset_dir = runpy.run_path(str(ROOT / "pipeline/src/q1_pipeline/manifest_export.py"))[
        "_find_subset_dir"
    ]
    assert find_subset_dir(tmp_path) is None
    for name in ("balanced_final_subsets", "balanced_subsets", "splits"):
        folder = tmp_path / name
        folder.mkdir()
        assert find_subset_dir(tmp_path) == folder


def test_q1_retarget_config_and_clip_suffixes() -> None:
    path = ROOT / "retargeting/robot_configs/humanoid_retarget_q1_v3.json"
    config = json.loads(path.read_text(encoding="utf-8"))["robot"]
    assert config["name"] == "q1_v3"
    assert (path.parent / config["xml"]).resolve() == ROOT / "assets/q1_v3/xml/q1_v3_mc.xml"

    join_key = runpy.run_path(str(ROOT / "pipeline/src/q1_pipeline/manifest_export.py"))[
        "_join_key"
    ]
    base = "230101__crouch_loop_001__A001"
    suffixes = ("", "_q1_v3")
    stems = [base + suffix for suffix in suffixes]
    assert join_key(pd.Series(stems)).tolist() == [base.lower()] * len(stems)

    for suffix in suffixes:
        actorless_path = Path(f"230101__crouch_loop_001{suffix}.npz")
        assert infer_content_name(actorless_path) == "crouch_loop"


def test_stage_keeps_dates_and_accepts_both_roots(tmp_path: Path) -> None:
    source_root = tmp_path / "source"
    bvh = source_root / "soma_uniform/bvh"
    clips = [bvh / "230125/wave.bvh", bvh / "230126/wave.bvh"]
    for number, clip in enumerate(clips):
        clip.parent.mkdir(parents=True)
        clip.write_bytes(str(number).encode())
    manifest = tmp_path / "source.csv"
    manifest.write_text(
        "move_soma_uniform_path\n"
        "soma_uniform/bvh/230125/wave.bvh\n"
        "soma_uniform/bvh/230126/wave.bvh\n",
        encoding="utf-8",
    )
    for number, root in enumerate((source_root, bvh)):
        output = prepare(manifest, root, tmp_path / f"out{number}", "hardlink")
        for clip in clips:
            staged = output / clip.relative_to(bvh)
            assert os.path.samefile(staged, clip)
            assert "motions_uniform" in staged.resolve().parts

    assert prepare(manifest, bvh, tmp_path / "out1", "hardlink") == output
    (output / "extra.bvh").touch()
    with pytest.raises(ValueError, match="unlisted BVH"):
        prepare(manifest, bvh, tmp_path / "out1", "hardlink")


def test_stage_falls_back_only_to_copy_and_checks_inputs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    bvh = tmp_path / "soma_uniform/bvh"
    source = bvh / "230125/wave.bvh"
    source.parent.mkdir(parents=True)
    source.write_bytes(b"synthetic BVH fixture")
    manifest = tmp_path / "source.csv"
    manifest.write_text(
        "move_soma_uniform_path\nsoma_uniform/bvh/230125/wave.bvh\n", encoding="utf-8"
    )

    def cross_device(*_args: object) -> None:
        raise OSError(errno.EXDEV, "cross-device")

    monkeypatch.setattr(os, "link", cross_device)
    output = prepare(manifest, bvh, tmp_path / "out", "hardlink")
    staged = output / "230125/wave.bvh"
    assert staged.read_bytes() == source.read_bytes()
    assert not os.path.samefile(staged, source)
    with pytest.raises(ValueError, match="Symlink target must"):
        prepare(manifest, bvh, tmp_path / "link", "symlink")

    with manifest.open("a", encoding="utf-8") as stream:
        stream.write("soma_uniform/bvh/230127/missing.bvh\n")
    with pytest.raises(FileNotFoundError, match="Missing 1 selected"):
        prepare(manifest, bvh, tmp_path / "incomplete", "copy")
    assert not (tmp_path / "incomplete").exists()


@pytest.mark.skipif(shutil.which("git") is None, reason="Git is required for this test")
def test_release_check_skips_ignored_files_until_tracked(tmp_path: Path) -> None:
    def git(*args: str) -> None:
        subprocess.run(["git", *args], cwd=tmp_path, check=True, capture_output=True)

    git("init", "-q")
    (tmp_path / ".gitignore").write_text("/demo/data/\n/work/\n", encoding="utf-8")
    data = tmp_path / "demo/data/wave.json"
    data.parent.mkdir(parents=True)
    data.write_text("{}", encoding="utf-8")
    (tmp_path / "example.npz").touch()
    assert check_repo(tmp_path) == ["Forbidden binary/data artifact: example.npz"]

    git("add", "-f", "demo/data/wave.json")
    assert "Local demo data must not be committed: demo/data/wave.json" in check_repo(tmp_path)


def test_release_check_rejects_sample_data(tmp_path: Path) -> None:
    sample = tmp_path / "demo/sample_data/wave.json"
    sample.parent.mkdir(parents=True)
    sample.write_text("{}", encoding="utf-8")
    assert check_repo(tmp_path) == [
        "Local demo data must not be committed: demo/sample_data/wave.json"
    ]


def test_audit_help_does_not_import_pandas_or_scipy() -> None:
    script = """import builtins
real_import = builtins.__import__
def blocked_import(name, *args, **kwargs):
    if name.split('.')[0] in {'pandas', 'scipy'}:
        raise AssertionError(f'unexpected heavy import: {name}')
    return real_import(name, *args, **kwargs)
builtins.__import__ = blocked_import
from q1_pipeline.cli import main
main(['audit-50hz', '--help'])
"""
    env = os.environ.copy()
    env["PYTHONPATH"] = os.pathsep.join([str(ROOT / "pipeline/src"), env.get("PYTHONPATH", "")])
    result = subprocess.run(
        [sys.executable, "-c", script],
        cwd=ROOT,
        env=env,
        text=True,
        capture_output=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    assert "usage:" in result.stdout.lower()


def test_demo_server_restricts_paths_to_demo_and_assets() -> None:
    serve_ns = runpy.run_path(str(ROOT / "demo/serve.py"))
    handler_cls = serve_ns["ScopedDemoHandler"]
    handler = handler_cls.__new__(handler_cls)

    for allowed in ("/demo", "/demo/", "/demo/index.html", "/assets/q1_v3/xml/q1_v3_mc.xml"):
        handler.path = allowed
        assert handler._is_allowed(handler._normalized_path()), allowed

    for blocked in (
        "/.git/config",
        "/work/runs/checkpoint.pt",
        "/demo/../.git/config",
        "/assets/q1_v3/../../README.md",
    ):
        handler.path = blocked
        assert not handler._is_allowed(handler._normalized_path()), blocked
