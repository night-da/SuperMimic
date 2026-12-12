from dataclasses import replace
from pathlib import Path

import pytest
from supermimic.runners.run_config import (
    TrainCfg,
    discover_motion_paths,
    validate_training_config,
)
from supermimic.scripts.launch import build_command, load_options
from supermimic.utils import project_paths


def test_display_path_is_relative_to_the_requested_base(tmp_path: Path) -> None:
    base = tmp_path / "reports"
    target = tmp_path / "runs" / "checkpoint.pt"
    assert project_paths.display_path(target, base) == "../runs/checkpoint.pt"


def test_stale_checkpoint_robot_xml_falls_back_to_repository(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("Q1_ASSETS_DIR", raising=False)
    monkeypatch.chdir(tmp_path)
    config = {"robot_xml": tmp_path / "old_mount" / "q1_v3_mc.xml"}

    xml = Path(__file__).resolve().parents[2] / "assets" / project_paths.ROBOT_XML
    assert project_paths.checkpoint_robot_xml(config) == xml


def test_checkpoint_robot_xml_prefers_explicit_then_environment_then_cwd(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source = tmp_path / "site-packages"
    work = tmp_path / "checkout"
    nested = work / "scripts"
    nested.mkdir(parents=True)
    custom_assets = tmp_path / "custom_assets"
    custom_xml = custom_assets / project_paths.ROBOT_XML
    cwd_xml = work / "assets" / project_paths.ROBOT_XML
    for path in (custom_xml, cwd_xml):
        path.parent.mkdir(parents=True)
        path.touch()

    monkeypatch.setattr(project_paths, "REPO_ROOT", source)
    monkeypatch.setenv("Q1_ASSETS_DIR", str(custom_assets))
    monkeypatch.chdir(nested)
    config = {"robot_xml": tmp_path / "recorded.xml"}
    config["robot_xml"].touch()
    assert project_paths.checkpoint_robot_xml(config) == config["robot_xml"]

    config["robot_xml"].unlink()
    assert project_paths.checkpoint_robot_xml(config) == custom_xml

    monkeypatch.delenv("Q1_ASSETS_DIR")
    assert project_paths.checkpoint_robot_xml(config) == cwd_xml


def test_launch_and_training_resolve_motion_lists(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config = tmp_path / "configs" / "run.toml"
    config.parent.mkdir()
    lists = tmp_path / "lists"
    lists.mkdir()
    motion = lists / "a clip.npz"
    motion.touch()
    manifest = lists / "train.txt"
    manifest.write_text("# local test\n\na clip.npz\n", encoding="utf-8-sig")
    base = '[train]\nrobot_xml = "../robot.xml"\noutput_dir = "../output"\n'
    config.write_text(base + 'motion_list = "../lists/train.txt"\n', encoding="utf-8")
    monkeypatch.chdir(config.parent)

    options = load_options(config)
    assert options["motion_list"] == str(manifest)
    command = build_command(options, 1)
    assert command[command.index("--motion-list") + 1] == str(manifest)
    cfg = TrainCfg(
        robot_xml=Path(options["robot_xml"]),
        output_dir=Path(options["output_dir"]),
        motion_list=Path(options["motion_list"]),
        device="cpu",
    )
    validate_training_config(cfg)
    assert discover_motion_paths(cfg) == [motion]
    assert discover_motion_paths(replace(cfg, motion_list=None, motion_dir=lists)) == [motion]

    config.write_text(base + 'motion_dir = "../lists"\n', encoding="utf-8")
    assert load_options(config)["motion_dir"] == str(lists)
    assert load_options(config, motion_list=Path("../lists/train.txt")) == options

    with pytest.raises(ValueError, match="exactly one"):
        validate_training_config(replace(cfg, motion_dir=lists))
    with pytest.raises(ValueError, match="exactly one"):
        validate_training_config(replace(cfg, motion_list=None))

    config.write_text(
        base + 'motion_dir = "../lists"\nmotion_list = "../lists/train.txt"\n',
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="exactly one"):
        load_options(config)

    manifest.write_text("# local test\nmissing.npz\n", encoding="utf-8")
    with pytest.raises(FileNotFoundError, match="train.txt:2:.*missing.npz"):
        discover_motion_paths(cfg)
