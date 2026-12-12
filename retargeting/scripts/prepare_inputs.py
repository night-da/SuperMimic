"""Stage exactly the BVH clips listed in a BONES-SEED source manifest."""

from __future__ import annotations

import argparse
import csv
import errno
import filecmp
import os
import shutil
from pathlib import Path, PurePosixPath

PATH_COLUMN = "move_soma_uniform_path"
LINK_FALLBACK_ERRORS = {errno.EXDEV, errno.ENOSYS, errno.EOPNOTSUPP}


def manifest_paths(manifest: Path) -> list[PurePosixPath]:
    paths: set[PurePosixPath] = set()
    with manifest.open(encoding="utf-8-sig", newline="") as stream:
        rows = csv.DictReader(stream)
        if PATH_COLUMN not in (rows.fieldnames or []):
            raise ValueError(f"{manifest}: missing {PATH_COLUMN}")
        for number, row in enumerate(rows, 2):
            value = (row.get(PATH_COLUMN) or "").strip().replace("\\", "/")
            path = PurePosixPath(value)
            if (
                len(path.parts) < 4
                or path.parts[:2] != ("soma_uniform", "bvh")
                or ".." in path.parts
                or ":" in value
                or path.suffix != ".bvh"
            ):
                raise ValueError(f"{manifest}:{number}: invalid BVH path: {value}")
            if path in paths:
                raise ValueError(f"{manifest}:{number}: duplicate BVH path: {value}")
            paths.add(path)
    if not paths:
        raise ValueError(f"{manifest}: no BVH clips")
    return sorted(paths)


def source_path(root: Path, path: PurePosixPath) -> Path | None:
    for parts in (path.parts, path.parts[1:], path.parts[2:]):
        candidate = root.joinpath(*parts)
        if candidate.is_file():
            return candidate.resolve()
    return None


def stage_file(source: Path, destination: Path, method: str) -> str:
    destination.parent.mkdir(parents=True, exist_ok=True)
    if method == "symlink":
        destination.symlink_to(source)
        return method
    if method == "hardlink":
        try:
            os.link(source, destination)
            return method
        except OSError as exc:
            if exc.errno not in LINK_FALLBACK_ERRORS and getattr(exc, "winerror", None) != 17:
                raise
    with source.open("rb") as original, destination.open("xb") as copied:
        try:
            shutil.copyfileobj(original, copied)
        except OSError:
            copied.close()
            destination.unlink()
            raise
    return "copy"


def prepare(manifest: Path, source_root: Path, output_root: Path, method: str) -> Path:
    source_root = source_root.resolve(strict=True)
    if not source_root.is_dir():
        raise ValueError(f"Source root must be a directory: {source_root}")
    bvh_root = output_root.resolve() / "motions_uniform" / "bvh"
    if bvh_root.resolve() != bvh_root:
        raise ValueError(f"Staging directory must preserve its own paths: {bvh_root}")

    clips: dict[Path, Path] = {}
    missing = []
    for path in manifest_paths(manifest):
        source = source_path(source_root, path)
        if source is None:
            missing.append(path.as_posix())
            continue
        destination = bvh_root.joinpath(*path.parts[2:])
        if destination in clips:
            raise ValueError(f"Multiple manifest entries resolve to {destination}")
        if not destination.parent.resolve().is_relative_to(bvh_root):
            raise ValueError(f"Staging path leaves the output directory: {destination}")
        if method == "symlink" and "motions_uniform" not in source.parts:
            raise ValueError(f"Symlink target must contain motions_uniform: {source}")
        clips[destination] = source
    if missing:
        examples = "\n  ".join(missing[:12])
        raise FileNotFoundError(f"Missing {len(missing)} selected BVH files:\n  {examples}")

    extras = set(bvh_root.rglob("*.bvh")).difference(clips)
    if extras:
        raise ValueError(
            f"Staging contains {len(extras)} unlisted BVH files; choose a fresh output root"
        )

    pending = {}
    for destination, source in clips.items():
        if destination.is_symlink():
            if method != "symlink" or destination.resolve() != source:
                raise ValueError(f"Unexpected existing symlink: {destination}")
        elif destination.exists():
            if not destination.is_file() or not filecmp.cmp(source, destination, shallow=False):
                raise ValueError(f"Existing staged file differs: {destination}")
        else:
            pending[destination] = source

    counts = {"hardlink": 0, "copy": 0, "symlink": 0}
    for destination, source in pending.items():
        counts[stage_file(source, destination, method)] += 1
    print(
        f"Selected {len(clips)} BVH files: {counts['hardlink']} hard links, "
        f"{counts['copy']} copies, {counts['symlink']} symlinks, "
        f"{len(clips) - len(pending)} already present."
    )
    print(f"BONES_SEED_BVH_DIR={bvh_root}")
    return bvh_root


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--source-root", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--method", choices=("hardlink", "copy", "symlink"), default="hardlink")
    args = parser.parse_args()
    try:
        prepare(args.manifest, args.source_root, args.output_root, args.method)
    except (OSError, ValueError) as exc:
        parser.exit(1, f"{exc}\n")


if __name__ == "__main__":
    main()
