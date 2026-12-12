"""Lightweight phase profiling for the training loop."""

import json
import time
from collections.abc import Generator
from contextlib import contextmanager
from pathlib import Path

import torch

__all__ = ["PhaseProfiler"]


class PhaseProfiler:
    def __init__(
        self,
        device: str,
        total_iterations: int,
        profile_iterations: int,
        profile_every: int,
    ) -> None:
        self.device = device
        self.total_iterations = total_iterations
        self.profile_iterations = profile_iterations
        self.profile_every = profile_every
        self.enabled = False
        self.iteration = 0
        self.iteration_phases: dict[str, float] = {}
        self.phase_seconds: dict[str, float] = {}

    def begin(self, iteration: int) -> None:
        self.iteration = iteration
        self.iteration_phases.clear()
        self.enabled = iteration >= (self.total_iterations - self.profile_iterations) or bool(
            self.profile_every and iteration > 0 and iteration % self.profile_every == 0
        )

    @contextmanager
    def phase(self, name: str) -> Generator[None]:
        if not self.enabled:
            yield
            return
        self._synchronize()
        started = time.perf_counter()
        yield
        self._synchronize()
        elapsed = time.perf_counter() - started
        self.iteration_phases[name] = self.iteration_phases.get(name, 0.0) + elapsed
        if self.iteration >= self.total_iterations - self.profile_iterations:
            self.phase_seconds[name] = self.phase_seconds.get(name, 0.0) + elapsed

    def metrics(self) -> dict[str, float]:
        return {f"{name}_seconds": value for name, value in self.iteration_phases.items()}

    def memory_metrics(self) -> dict[str, float]:
        if not self.enabled or not self.device.startswith("cuda"):
            return {}
        return {
            "torch_allocated_gib": (torch.cuda.memory_allocated(self.device) / 1024**3),
            "torch_reserved_gib": (torch.cuda.memory_reserved(self.device) / 1024**3),
            "cuda_free_gib": torch.cuda.mem_get_info(self.device)[0] / 1024**3,
        }

    def write_report(
        self,
        output_dir: Path,
        ranks: int,
        num_envs: int,
        small_networks: bool,
    ) -> None:
        if not self.profile_iterations or not self.phase_seconds:
            return
        total = sum(self.phase_seconds.values())
        report = {
            "profiled_iterations": self.profile_iterations,
            "device": self.device,
            "ranks": ranks,
            "num_envs": num_envs,
            "small_networks": small_networks,
            "seconds_per_iteration": {
                name: value / self.profile_iterations for name, value in self.phase_seconds.items()
            },
            "share": {name: value / total for name, value in self.phase_seconds.items()},
        }
        (output_dir / "throughput.json").write_text(json.dumps(report, indent=2) + "\n")
        print(json.dumps(report), flush=True)

    def _synchronize(self) -> None:
        if self.device != "cpu":
            torch.cuda.synchronize(self.device)
