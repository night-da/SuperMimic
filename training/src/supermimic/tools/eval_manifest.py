"""Shared evaluation manifest matching and motion grouping."""

from __future__ import annotations

import csv
import json
import re
from collections import defaultdict
from pathlib import Path, PurePosixPath

from supermimic.utils.project_paths import REPO_ROOT


def _load_motion_group_rules() -> dict[str, frozenset[str]]:
    rules_path = REPO_ROOT / "manifests" / "motion_groups.json"
    if not rules_path.is_file():
        raise FileNotFoundError(f"Motion group rules not found: {rules_path}")
    payload = json.loads(rules_path.read_text(encoding="utf-8"))
    return {
        str(key): frozenset(str(tok).strip().lower() for tok in tokens)
        for key, tokens in payload.items()
    }


_MOTION_GROUP_TOKENS = _load_motion_group_rules()
_DANCE_TOKENS = _MOTION_GROUP_TOKENS.get("dance", frozenset())
_HIGH_DYNAMIC_TOKENS = _MOTION_GROUP_TOKENS.get("high_dynamic", frozenset())
_FLOOR_MOTION_TOKENS = _MOTION_GROUP_TOKENS.get("floor_motion", frozenset())
_LOCO_CORE_TOKENS = _MOTION_GROUP_TOKENS.get("locomotion", frozenset())
_COMPANION_TOKENS = _MOTION_GROUP_TOKENS.get("companion_gesture", frozenset())

_ACTION_GROUP_LABELS = {
    "seen_action": "Seen Action (unseen actor)",
    "unseen_action": "Unseen Action (Zero-Shot)",
    "unknown": "Unknown",
}
_DATE_QUALIFIED_CLIP = re.compile(r"\d{6}__.+")
_VAL_SOURCE_ERROR = "--split-name val requires an explicit --motion-dir or --motion-list"


def classify_motion_group(name: str) -> str:
    tokens = set(re.findall(r"[a-z]+", str(name).lower()))
    if tokens & _DANCE_TOKENS:
        return "dance"
    if tokens & _HIGH_DYNAMIC_TOKENS:
        return "high_dynamic"
    if tokens & _FLOOR_MOTION_TOKENS:
        return "floor_motion"
    if tokens & _LOCO_CORE_TOKENS:
        return "locomotion"
    if "turn" in tokens and not (tokens & {"idle", "stand", "standing"}):
        return "locomotion"
    if tokens & _COMPANION_TOKENS:
        return "companion_gesture"
    return "other"


def _portable_path(path: str | Path) -> PurePosixPath:
    return PurePosixPath(str(path).replace("\\", "/"))


def _motion_key(path: str | Path) -> str:
    clip = _portable_path(path)
    key = re.sub(r"_q1_v3$", "", clip.stem.casefold())
    if re.fullmatch(r"\d{6}", clip.parent.name) and not _DATE_QUALIFIED_CLIP.fullmatch(key):
        return f"{clip.parent.name}__{key}"
    return key


def _manifest_key(raw_path: str) -> str:
    parts = _portable_path(raw_path.casefold()).parts
    for index in range(len(parts) - 2):
        if parts[index : index + 2] == ("soma_uniform", "bvh"):
            return "__".join(parts[index + 2 :]).removesuffix(".bvh")
    key = _motion_key(raw_path)
    return key if _DATE_QUALIFIED_CLIP.fullmatch(key) else ""


class ManifestCategories:
    """Resolve official clip IDs before applying the filename heuristic."""

    def __init__(self, manifest: Path | None = None) -> None:
        self.exact: dict[str, str] = {}
        self.unique_names: dict[str, str] = {}
        self.has_action_metadata = False
        self._content_exact: dict[str, str] = {}
        self._content_by_name: dict[str, str | None] = {}
        self._train_contents: set[str] = set()
        if manifest is None:
            return
        names: dict[str, dict[str, str]] = defaultdict(dict)
        contents: dict[str, dict[str, str | None]] = defaultdict(dict)
        with manifest.open(encoding="utf-8-sig", newline="") as stream:
            rows = csv.DictReader(stream)
            columns = rows.fieldnames or []
            has_motion_group = "motion_group" in columns
            self.has_action_metadata = {"content_name", "split"}.issubset(columns)
            if "move_name" not in columns or (
                not has_motion_group and not self.has_action_metadata
            ):
                raise ValueError(
                    f"{manifest}: expected move_name and motion_group, "
                    "or both content_name and split"
                )
            for number, row in enumerate(rows, 2):
                name = (row.get("move_name") or "").strip().casefold()
                raw_path = (row.get("move_soma_uniform_path") or "").strip()
                key = _manifest_key(raw_path)
                group = (row.get("motion_group") or "").strip() if has_motion_group else ""
                if name and group:
                    if key and self.exact.setdefault(key, group) != group:
                        raise ValueError(
                            f"{manifest}:{number}: conflicting categories for {raw_path}"
                        )
                    if names[name].setdefault(key or name, group) != group:
                        raise ValueError(f"{manifest}:{number}: conflicting categories for {name}")
                if self.has_action_metadata:
                    content = (row.get("content_name") or "").strip() or None
                    split = (row.get("split") or "").strip().casefold()
                    if name:
                        previous = contents[name].setdefault(key or name, content)
                        if content is not None and previous not in (None, content):
                            raise ValueError(
                                f"{manifest}:{number}: conflicting content_name for {name}"
                            )
                        if previous is None:
                            contents[name][key or name] = content
                    if content is not None and split == "train":
                        self._train_contents.add(content)
                    if (
                        content is not None
                        and key
                        and self._content_exact.setdefault(key, content) != content
                    ):
                        raise ValueError(
                            f"{manifest}:{number}: conflicting content_name for {raw_path}"
                        )
        self.unique_names = {
            name: next(iter(rows.values())) for name, rows in names.items() if len(rows) == 1
        }
        self._content_by_name = {
            name: next(iter(rows.values())) for name, rows in contents.items() if len(rows) == 1
        }

    def classify(self, path: Path) -> tuple[str, str]:
        key = _motion_key(path)
        if key in self.exact:
            return self.exact[key], "manifest_exact"
        name = re.sub(r"^\d{6}__", "", key)
        if name in self.unique_names:
            return self.unique_names[name], "manifest_name"
        return classify_motion_group(path.stem), "filename"

    def classify_action(self, path: str | Path) -> tuple[str | None, str]:
        """Return the official content name and its presence in the training split."""
        key = _motion_key(path)
        content = self._content_exact.get(key)
        if content is None and not _DATE_QUALIFIED_CLIP.fullmatch(key):
            content = self._content_by_name.get(key)
        if content is None:
            return None, "unknown"
        return (
            content,
            "seen_action" if content in self._train_contents else "unseen_action",
        )
