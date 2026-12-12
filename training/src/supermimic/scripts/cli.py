"""One discoverable entry point; command modules own their existing options."""

import argparse
import sys
from importlib import import_module
from importlib.metadata import PackageNotFoundError, version


def _package_version() -> str:
    try:
        return version("supermimic-q1")
    except PackageNotFoundError:
        return "0.0.0+local"


COMMANDS = {
    "preflight": ("scripts.preflight", "main", "Check motion schema and static geometry"),
    "index": ("scripts.library_index", "main", "Summarize a motion library"),
    "view-reference": ("scripts.view_reference", "main", "Inspect a reference motion in MuJoCo"),
    "train": ("runners.supermimic_runner", "main", "Train directly with explicit CLI options"),
    "launch": ("scripts.launch", "main", "Launch single/multiple ranks from TOML"),
    "eval": ("scripts.evaluate", "main", "Evaluate checkpoint clips deterministically"),
    "eval-splits": (
        "tools.eval_splits",
        "main",
        "Evaluate checkpoints on motion splits with per-category reports",
    ),
    "diagnose": ("scripts.diagnostics", "main", "Measure 1/8/32-step model forecasts"),
    "diagnose-tracking": (
        "tools.diagnose_tracking",
        "main",
        "Compare Q1 tracking, reference PD and actuator clipping in CPU MuJoCo",
    ),
    "export-onnx": (
        "tools.export_onnx",
        "main",
        "Export deployment policy ONNX with numerical parity verification",
    ),
    "play": ("scripts.play", "main", "View or save a policy rollout"),
    "live-demo": (
        "scripts.live_demo",
        "main",
        "Export synchronized simulator and world-model trajectories",
    ),
    "reshard": ("runners.reshard", "main", "Expand a checkpoint's rank count"),
    "reward-tuning": ("envs.reward_tuning", "main", "Compare rewards on fixed CPU states"),
}


def main() -> None:
    description = "SuperMimic training and evaluation for Primebot Q1 V3."
    descriptions = "\n".join(f"  {name:18} {entry[2]}" for name, entry in COMMANDS.items())
    parser = argparse.ArgumentParser(
        description=description,
        epilog=f"Commands:\n{descriptions}\n\nUse <command> --help for its options.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--version", action="version", version=_package_version())
    parser.add_argument("command", choices=COMMANDS, help="Command to run")
    parser.add_argument("arguments", nargs=argparse.REMAINDER, help=argparse.SUPPRESS)
    args = parser.parse_args()
    module, entry, _ = COMMANDS[args.command]
    function = getattr(import_module(f"supermimic.{module}"), entry)
    original = sys.argv
    try:
        sys.argv = [f"{parser.prog} {args.command}", *args.arguments]
        function()
    finally:
        sys.argv = original
