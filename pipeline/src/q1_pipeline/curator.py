"""Word-boundary semantic pre-curation for raw UMR/BONES-SEED motion pools."""

from __future__ import annotations

import argparse
import csv
import re
from pathlib import Path

DEFAULT_CURATION_EXCLUDE_KEYWORDS: frozenset[str] = frozenset(
    {
        "handstand",
        "box",
        "rope",
        "table",
        "wall",
        "door",
        "binoculars",
        "ball",
        "push",
        "hole",
        "bump",
        "sit",
        "sitting",
        "itching",
        "scratch",
        "scratching",
        "buttock",
        "fire",
        "rage",
        "angry",
        "surrender",
        "punch",
        "slap",
        "kozakiewicz",
        "trash",
        "threatening",
        "screaming",
        "dammit",
        "balled",
        "cry",
        "lamenting",
        "prayer",
        "praying",
        "meditate",
        "combat",
        "dodge",
    }
)


def extract_action_tokens(filename: str) -> set[str]:
    """Extract lowercase word tokens from the semantic action stem of a clip filename."""
    stem = Path(filename).stem.lower()
    stem = re.sub(r"^\d+__", "", stem)
    stem = re.sub(r"__a\d+.*$", "", stem)
    return set(re.findall(r"[a-z]+", stem))


def match_curation_exclusions(
    filename: str,
    exclude_keywords: frozenset[str] = DEFAULT_CURATION_EXCLUDE_KEYWORDS,
) -> list[str]:
    """Return sorted excluded keywords matched on exact word boundaries."""
    return sorted(extract_action_tokens(filename) & exclude_keywords)


def curate_directory(
    input_dir: Path,
    output_manifest: Path,
    excluded_manifest: Path | None = None,
    exclude_keywords: frozenset[str] = DEFAULT_CURATION_EXCLUDE_KEYWORDS,
) -> tuple[int, int]:
    """Scan ``input_dir`` recursively for ``*.npz`` clips and emit curated/excluded CSV manifests."""
    keep_rows: list[tuple[str, str]] = []
    drop_rows: list[tuple[str, str, str]] = []

    for path in sorted(input_dir.rglob("*.npz")):
        if "correspondence" in path.name.lower():
            continue
        hits = match_curation_exclusions(path.name, exclude_keywords=exclude_keywords)
        if hits:
            drop_rows.append((str(path.resolve()), path.stem, ";".join(hits)))
        else:
            keep_rows.append((str(path.resolve()), path.stem))

    keep_rows.sort(key=lambda row: row[1])
    drop_rows.sort(key=lambda row: row[1])

    output_manifest.parent.mkdir(parents=True, exist_ok=True)
    with output_manifest.open("w", newline="", encoding="utf-8") as fp:
        writer = csv.writer(fp)
        writer.writerow(["npz_path", "name"])
        writer.writerows(keep_rows)

    if excluded_manifest is not None:
        excluded_manifest.parent.mkdir(parents=True, exist_ok=True)
        with excluded_manifest.open("w", newline="", encoding="utf-8") as fp:
            writer = csv.writer(fp)
            writer.writerow(["npz_path", "name", "excluded_keywords"])
            writer.writerows(drop_rows)

    return len(keep_rows), len(drop_rows)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Filter a raw UMR NPZ directory by exact word-boundary semantic exclusions without modifying source files."
    )
    p.add_argument(
        "--input-dir", type=Path, required=True, help="Root directory containing raw UMR NPZ files."
    )
    p.add_argument(
        "--output-manifest", type=Path, required=True, help="Destination CSV for curated clips."
    )
    p.add_argument(
        "--excluded-manifest",
        type=Path,
        default=None,
        help="Optional CSV logging excluded clips and matched tokens.",
    )
    p.add_argument(
        "--extra-exclude",
        type=str,
        default="",
        help="Optional comma-separated extra word tokens to exclude.",
    )
    p.add_argument(
        "--keep-keywords",
        type=str,
        default="",
        help="Optional comma-separated default exclusion tokens to keep instead.",
    )
    return p.parse_args()


def main() -> None:
    args = parse_args()
    extra = {tok.strip().lower() for tok in args.extra_exclude.split(",") if tok.strip()}
    keep = {tok.strip().lower() for tok in args.keep_keywords.split(",") if tok.strip()}
    exclude = (DEFAULT_CURATION_EXCLUDE_KEYWORDS | extra) - keep

    n_keep, n_drop = curate_directory(
        input_dir=args.input_dir,
        output_manifest=args.output_manifest,
        excluded_manifest=args.excluded_manifest,
        exclude_keywords=exclude,
    )
    print(f"Total scanned : {n_keep + n_drop}")
    print(f"Curated kept  : {n_keep} -> {args.output_manifest}")
    if args.excluded_manifest is not None:
        print(f"Excluded      : {n_drop} -> {args.excluded_manifest}")
    else:
        print(f"Excluded      : {n_drop}")


if __name__ == "__main__":
    main()
