"""Shared path, file and report helpers."""

from __future__ import annotations

import hashlib
import os
import re
from pathlib import Path
from typing import Any


def file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def display_path(path: Path, base: Path) -> str:
    try:
        return Path(os.path.relpath(path.resolve(), base.resolve())).as_posix()
    except ValueError:
        return path.resolve().as_posix()


def infer_content_name(path: Path) -> str:
    stem = path.stem
    stem = re.sub(r"^\d{6}__", "", stem)
    stem = re.sub(r"_q1_v3$", "", stem, flags=re.IGNORECASE)
    stem = re.sub(r"__A\d+.*$", "", stem)
    stem = re.sub(r"__clip\d+.*$", "", stem)
    stem = re.sub(r"_(?:opt|clean|cleaned|retargeted)$", "", stem)
    stem = re.sub(r"_\d{3}[a-z]?$", "", stem)
    stem = re.sub(r"^m_", "", stem)
    return stem


def counts_to_markdown(series: Any, key_name: str = "value") -> str:
    counts = series.value_counts()
    if len(counts) == 0:
        return "_None_"
    lines = [f"| {key_name} | count |", "| --- | ---: |"]
    for k, v in counts.items():
        lines.append(f"| {k} | {int(v)} |")
    return "\n".join(lines)
