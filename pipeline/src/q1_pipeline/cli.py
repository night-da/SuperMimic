"""Unified command-line entry point for the Q1 motion pipeline."""

from __future__ import annotations

import sys

SUBCOMMANDS = {
    "run": (
        "q1_pipeline.runner",
        "Unified end-to-end pipeline (hardware screening -> 8mm dual-XML clean -> 50Hz export -> balanced subsets).",
    ),
    "curate": (
        "q1_pipeline.curator",
        "Word-boundary semantic pre-curation of raw UMR NPZ directories.",
    ),
    "screen": ("q1_pipeline.screening", "Standalone hardware-feasible domain screening."),
    "clean": ("q1_pipeline.arm_cleaner", "Standalone frozen-lower-body 8mm dual-XML arm cleaner."),
    "export": ("q1_pipeline.exporter", "Standalone 50 Hz SLERP SuperMimic exporter & actor split."),
    "subset": (
        "q1_pipeline.subset_builder",
        "Standalone hardware post-gate & balanced subset builder.",
    ),
    "audit-50hz": ("q1_pipeline.audit", "Read-only 50 Hz dual-XML collision and foot-slip audit."),
    "export-manifests": (
        "q1_pipeline.manifest_export",
        "Export public source/full/companion CSV manifests.",
    ),
    "render": ("q1_pipeline.visualizer", "Render Before vs After side-by-side MuJoCo MP4."),
}


def main(argv: list[str] | None = None) -> None:
    args = list(sys.argv[1:] if argv is None else argv)
    if not args or args[0] in ("-h", "--help"):
        print("usage: q1-pipeline <command> [options]\n\ncommands:")
        for name, (_, desc) in SUBCOMMANDS.items():
            print(f"  {name:16s} {desc}")
        raise SystemExit(0)

    cmd = args[0]
    if cmd not in SUBCOMMANDS:
        print(
            f"Unknown command: {cmd!r}. Valid commands: {', '.join(SUBCOMMANDS)}", file=sys.stderr
        )
        raise SystemExit(2)

    mod_name = SUBCOMMANDS[cmd][0]
    mod = __import__(mod_name, fromlist=["main"])
    old_argv = sys.argv
    try:
        sys.argv = [f"q1-pipeline {cmd}", *args[1:]]
        mod.main()
    finally:
        sys.argv = old_argv


if __name__ == "__main__":
    main()
