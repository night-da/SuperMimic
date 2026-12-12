"""Portable TOML launcher using the same TrainCfg and training implementation."""

import math
import os
import shlex
import subprocess
import sys
import tempfile
import tomllib
from dataclasses import dataclass, fields
from pathlib import Path

import tyro

from supermimic.runners.run_config import TrainCfg, validate_motion_source

Scalar = str | int | float | bool
TrainOption = Scalar | tuple[float, float]
RANGE_FIELDS = {"dr_friction", "dr_torso_added_mass", "dr_push_interval_seconds"}
PATH_FIELDS = {
    "robot_xml",
    "motion_dir",
    "motion_list",
    "output_dir",
    "resume",
    "warm_start",
    "motion_cache_dir",
}


@dataclass
class Config:
    config: Path
    """TOML with a [train] table; relative paths resolve against this file."""
    gpus: int = 1
    """Number of visible GPUs/ranks; global env/batch counts are not multiplied."""
    dry_run: bool = False
    """Print the resolved command without creating a run or initializing CUDA."""
    compiler_cache_dir: Path | None = None
    """Compiler/temp root; defaults to local /tmp/supermimic-<uid>."""
    motion_list: Path | None = None
    """Replace the TOML motion source with a list relative to the working directory."""


def load_options(path: Path, *, motion_list: Path | None = None) -> dict[str, TrainOption]:
    with path.open("rb") as stream:
        document = tomllib.load(stream)
    if set(document) != {"train"} or not isinstance(document["train"], dict):
        raise ValueError("Expected one TOML [train] table")
    values = document["train"]
    known = {field.name for field in fields(TrainCfg)}
    unknown = set(values) - known
    if unknown:
        raise ValueError(f"Unknown training options: {', '.join(sorted(unknown))}")
    for required in ("robot_xml", "output_dir"):
        if required not in values:
            raise ValueError(f"Missing training option: {required}")
    resolved: dict[str, TrainOption] = {}
    for key, value in values.items():
        if key in RANGE_FIELDS:
            if (
                not isinstance(value, list)
                or len(value) != 2
                or any(
                    type(bound) not in (int, float) or not math.isfinite(bound) for bound in value
                )
            ):
                raise ValueError(f"Expected two finite numeric bounds: {key}")
            resolved[key] = (float(value[0]), float(value[1]))
            continue
        if type(value) not in (str, int, float, bool):
            raise ValueError(f"Expected a scalar training option: {key}")
        if isinstance(value, float) and not math.isfinite(value):
            raise ValueError(f"Expected a finite training option: {key}")
        if key in PATH_FIELDS:
            if not isinstance(value, str) or not value:
                raise ValueError(f"Expected a nonempty path: {key}")
            location = Path(value).expanduser()
            if not location.is_absolute():
                location = path.resolve().parent / location
            value = str(location.resolve())
        resolved[key] = value
    if motion_list is not None:
        resolved.pop("motion_dir", None)
        resolved["motion_list"] = str(motion_list.expanduser().resolve())
    validate_motion_source(resolved.get("motion_dir"), resolved.get("motion_list"))
    return resolved


def build_command(options: dict[str, TrainOption], gpus: int) -> list[str]:
    """Construct an argument vector; never interpret configuration as shell code."""
    if gpus < 1:
        raise ValueError("Choose at least one GPU/rank")
    defaults = {field.name: field.default for field in fields(TrainCfg)}
    for name in ("num_envs", "model_batch_size", "policy_batch_size"):
        value = options.get(name, defaults[name])
        if type(value) is not int or value < 1 or value % gpus:
            raise ValueError(f"{name} must be positive and divisible by {gpus}")
    command = [sys.executable]
    if gpus > 1:
        command += [
            "-m",
            "torch.distributed.run",
            "--standalone",
            "--nnodes",
            "1",
            "--nproc-per-node",
            str(gpus),
        ]
    command += ["-m", "supermimic.runners.supermimic_runner"]
    for key, value in options.items():
        flag = key.replace("_", "-")
        if isinstance(value, bool):
            command.append(f"--{flag}" if value else f"--no-{flag}")
        elif isinstance(value, tuple):
            command += [f"--{flag}", *(str(bound) for bound in value)]
        else:
            command += [f"--{flag}", str(value)]
    return command


def runtime_environment(cache_dir: Path | None = None) -> dict[str, str]:
    """Keep compiler file operations off an inherited network temporary directory."""
    environment = os.environ.copy()
    if cache_dir is not None:
        root = cache_dir.expanduser()
    elif hasattr(os, "getuid"):
        root = Path("/tmp") / f"supermimic-{os.getuid()}"
    else:
        root = Path(tempfile.gettempdir()) / "supermimic"
    root = root.resolve()
    locations = {
        "TMPDIR": root / "tmp",
        "XDG_CACHE_HOME": root / "xdg",
        "TORCHINDUCTOR_CACHE_DIR": root / "inductor",
        "TRITON_CACHE_DIR": root / "triton",
    }
    for name, location in locations.items():
        location.mkdir(parents=True, exist_ok=True)
        environment[name] = str(location)
    for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        environment.setdefault(name, "1")
    return environment


def main() -> None:
    cfg = tyro.cli(Config)
    command = build_command(load_options(cfg.config, motion_list=cfg.motion_list), cfg.gpus)
    print(shlex.join(command), flush=True)
    if cfg.dry_run:
        return
    environment = runtime_environment(cfg.compiler_cache_dir)
    print(f"Compiler cache: {environment['TORCHINDUCTOR_CACHE_DIR']}", flush=True)
    subprocess.run(command, env=environment, check=True)


if __name__ == "__main__":
    main()
