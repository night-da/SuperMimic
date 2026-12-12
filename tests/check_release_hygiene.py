"""Automated pre-release hygiene gate: blocks leaked motion data, checkpoints, secrets, and personal paths."""

from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]

FORBIDDEN_SUFFIXES = frozenset(
    {
        ".bvh",
        ".npz",
        ".npy",
        ".pt",
        ".pth",
        ".ckpt",
        ".onnx",
        ".mp4",
        ".avi",
        ".mov",
        ".tar",
        ".gz",
        ".tgz",
        ".zip",
        ".7z",
    }
)
FORBIDDEN_PATH_PATTERNS = (
    re.compile(r"/mnt/honggd", re.IGNORECASE),
    re.compile(r"C:\\Users\\Voider", re.IGNORECASE),
    re.compile(r"E:\\Program Files", re.IGNORECASE),
    re.compile(r"E:\\Q1-server-package", re.IGNORECASE),
    re.compile(r"E:\\BONES-SEED", re.IGNORECASE),
)
TEXT_SUFFIXES = frozenset(
    {".py", ".sh", ".toml", ".md", ".json", ".csv", ".html", ".js", ".css", ".yml", ".yaml", ".txt"}
)
SKIP_DIRS = frozenset(
    {".git", "__pycache__", ".pytest_cache", ".pytest_tmp", ".venv", ".mcp-trash", "vendor"}
)


def candidate_files(root: Path) -> list[Path]:
    if (root / ".git").exists():
        result = subprocess.run(
            ["git", "ls-files", "-z", "--cached", "--others", "--exclude-standard"],
            cwd=root,
            capture_output=True,
            check=True,
        )
        return [root / name for name in result.stdout.decode("utf-8").split("\0") if name]
    return [
        path
        for path in root.rglob("*")
        if not any(part in SKIP_DIRS for part in path.relative_to(root).parts)
    ]


def check_repo(root: Path) -> list[str]:
    issues: list[str] = []

    for path in candidate_files(root):
        if not path.is_file() and not path.is_symlink():
            continue

        rel = path.relative_to(root).as_posix()

        if path.suffix.lower() in FORBIDDEN_SUFFIXES:
            issues.append(f"Forbidden binary/data artifact: {rel}")

        if rel.startswith(("demo/data/", "demo/sample_data/")):
            issues.append(f"Local demo data must not be committed: {rel}")

        if path.name.startswith(".env") and path.name != ".env.example":
            issues.append(f"Secret env file found: {rel}")

        if (
            path.suffix.lower() in TEXT_SUFFIXES
            and rel != "tests/check_release_hygiene.py"
            and not path.is_symlink()
        ):
            try:
                content = path.read_text(encoding="utf-8")
            except UnicodeDecodeError:
                continue
            for pat in FORBIDDEN_PATH_PATTERNS:
                if pat.search(content):
                    issues.append(f"Hardcoded machine-specific path ({pat.pattern}) in: {rel}")

    return issues


def main() -> None:
    try:
        issues = check_repo(REPO_ROOT)
    except (OSError, subprocess.CalledProcessError, UnicodeDecodeError) as exc:
        detail = getattr(exc, "stderr", None)
        message = detail.decode("utf-8", errors="replace").strip() if detail else str(exc)
        print(f"[FAIL] Could not enumerate release files: {message}", file=sys.stderr)
        raise SystemExit(1) from exc
    if issues:
        print("[FAIL] Release hygiene check found issues:", file=sys.stderr)
        for item in issues:
            print(f"  - {item}", file=sys.stderr)
        raise SystemExit(1)
    print(f"[PASS] Release hygiene check passed cleanly for {REPO_ROOT}")


if __name__ == "__main__":
    main()
