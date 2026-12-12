"""Resolve repository assets and the external private motion dataset."""

from __future__ import annotations

import os
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[4]
ROBOT_XML = Path("q1_v3/xml/q1_v3_mc.xml")
DEFAULT_DATA_ROOT = REPO_ROOT / "data/q1_motions"


def dataset_root() -> Path:
    value = os.environ.get("Q1_MOTION_DATA_ROOT")
    return Path(value).expanduser().resolve() if value else DEFAULT_DATA_ROOT


def display_path(path: Path, base: Path | None = None) -> str:
    """Format a path relative to the current directory or a report's directory."""
    try:
        return Path(os.path.relpath(path.resolve(), (base or Path.cwd()).resolve())).as_posix()
    except ValueError:
        return path.resolve().as_posix()


def training_motion_root() -> Path:
    return dataset_root() / "training/npz"


def checkpoint_robot_xml(config: Mapping[str, Any]) -> Path:
    """Resolve the recorded XML or locate an equivalent local Q1 asset."""
    recorded = Path(str(config["robot_xml"]))
    if recorded.is_file():
        return recorded

    candidates: list[Path] = []
    assets_dir = os.environ.get("Q1_ASSETS_DIR")
    if assets_dir:
        root = Path(assets_dir).expanduser().resolve()
        candidates.extend((root / ROBOT_XML, root / "assets" / ROBOT_XML))
    cwd = Path.cwd()
    candidates.extend(root / "assets" / ROBOT_XML for root in (REPO_ROOT, cwd, *cwd.parents))
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    raise FileNotFoundError(
        f"Checkpoint robot XML is unavailable: {recorded}. "
        f"Set Q1_ASSETS_DIR to an assets directory containing {ROBOT_XML.as_posix()}."
    )


def read_motion_list(manifest: Path) -> list[Path]:
    """Read paths in manifest order, resolving relative entries beside the list."""
    manifest = manifest.expanduser().resolve()
    paths = []
    for number, line in enumerate(manifest.read_text(encoding="utf-8-sig").splitlines(), start=1):
        entry = line.strip()
        if not entry or entry.startswith("#"):
            continue
        path = (manifest.parent / Path(entry).expanduser()).resolve()
        if not path.is_file():
            raise FileNotFoundError(f"{manifest}:{number}: motion file not found: {path}")
        paths.append(path)
    if not paths:
        raise ValueError(f"No motion files listed in {manifest}")
    return paths


def _motion_suffix(recorded: Path) -> Path | None:
    parts = recorded.parts
    try:
        index = parts.index("soma_uniform")
    except ValueError:
        return None
    return Path(*parts[index:])


def checkpoint_motion_paths(paths: Iterable[str | Path]) -> list[Path]:
    """Resolve recorded motion paths against the external private library."""
    root = training_motion_root()
    local_by_name: dict[str, list[Path]] | None = None
    resolved: list[Path] = []
    for value in paths:
        recorded = Path(value)
        if recorded.is_file():
            resolved.append(recorded)
            continue
        suffix = _motion_suffix(recorded)
        candidate = root / suffix if suffix is not None else None
        if candidate is not None and candidate.is_file():
            resolved.append(candidate)
            continue
        if local_by_name is None:
            local_by_name = {}
            for local in root.rglob("*.npz"):
                local_by_name.setdefault(local.name, []).append(local)
        matches = local_by_name.get(recorded.name, [])
        if len(matches) != 1:
            raise FileNotFoundError(
                f"Cannot uniquely relocate checkpoint motion {recorded}; matches={matches}"
            )
        resolved.append(matches[0])
    return resolved
