"""Appendix D.1 return-aware reset sampling over one-second motion bins."""

import math
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import torch
from torch import Tensor


class ReturnResetSampler:
    """50/40/10 reset mixture over curated and return-ranked motion bins."""

    def __init__(self, lengths: Tensor, dt: float, gamma: float = 0.99, momentum: float = 0.999):
        self.lengths = lengths.cpu()
        self.momentum = momentum
        self.frames_per_bin = round(1 / dt)
        self.clips = torch.cat(
            [
                torch.full(((int(n) - 2) // self.frames_per_bin + 1,), c)
                for c, n in enumerate(lengths)
            ]
        )
        self.starts = torch.cat(
            [
                torch.arange((int(n) - 2) // self.frames_per_bin + 1) * self.frames_per_bin
                for n in lengths
            ]
        )
        sizes = (self.lengths - 2) // self.frames_per_bin + 1
        self.bin_offsets = torch.cat((torch.zeros(1, dtype=torch.long), sizes.cumsum(0)[:-1]))
        self.gamma, self.dt = gamma, dt

        self.normalized = torch.ones(len(self.clips))
        self.counts = torch.zeros(len(self.clips))
        self.past_weights = torch.ones(len(self.clips)) / len(self.clips)

    def frame_ceiling(self, clips: Tensor, frames: Tensor) -> Tensor:
        """The largest discounted return an episode started at this frame can earn."""
        reachable = (self.lengths[clips.cpu()] - 1 - frames.cpu()).clamp(min=1).float()
        return 5 * self.dt * (1 - self.gamma**reachable) / (1 - self.gamma)

    def sample(self, count: int) -> tuple[Tensor, Tensor, Tensor]:
        hard = torch.softmax(-25 * self.normalized, dim=0)
        past = self.past_weights / self.past_weights.sum()
        weights = 0.5 / len(hard) + 0.4 * hard + 0.1 * past
        bins = torch.multinomial(weights, count, replacement=True)
        clips = self.clips[bins]
        available = (self.lengths[clips] - 1 - self.starts[bins]).clamp(max=self.frames_per_bin)
        frames = self.starts[bins] + (torch.rand(count) * available).long()
        return clips, frames, bins

    def advance_past(self) -> None:
        """Advance historical difficulty once per iteration, equally on every rank."""
        self.past_weights += torch.softmax(-25 * self.normalized, dim=0)

    def state_dict(self) -> dict[str, Any]:
        return {
            "lengths": self.lengths.clone(),
            "normalized": self.normalized.clone(),
            "counts": self.counts.clone(),
            "past_weights": self.past_weights.clone(),
            "dt": self.dt,
            "gamma": self.gamma,
            "momentum": self.momentum,
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        if not torch.equal(state["lengths"], self.lengths) or any(
            state[name] != getattr(self, name) for name in ("dt", "gamma", "momentum")
        ):
            raise ValueError("Curriculum motion lengths/hyperparameters changed on resume")
        for name in ("normalized", "counts", "past_weights"):
            value = state[name]
            if value.shape != self.normalized.shape or not torch.isfinite(value).all():
                raise ValueError(f"Invalid curriculum state: {name}")
            setattr(self, name, value.cpu().clone())

    def update(
        self,
        bins: Tensor,
        normalized: Tensor,
        reduce: Callable[[Tensor], Tensor] | None = None,
    ) -> None:
        """Apply one exponentially weighted curriculum update per observed sample."""
        bins = bins.cpu()
        normalized = normalized.detach().cpu().float().clamp(0.0, 1.0)
        counts = torch.zeros_like(self.counts).scatter_add_(0, bins, torch.ones_like(normalized))
        totals = torch.zeros_like(self.normalized).scatter_add_(0, bins, normalized)
        if reduce is not None:
            shared = reduce(torch.stack((counts, totals)))
            counts, totals = shared[0], shared[1]
        touched = counts > 0
        retained = self.momentum ** counts[touched]
        observed = totals[touched] / counts[touched]
        self.normalized[touched] = retained * self.normalized[touched] + (1 - retained) * observed
        self.counts += counts

    def bin_ids(self, clips: Tensor, frames: Tensor) -> Tensor:
        return self.bin_offsets[clips.cpu()] + frames.cpu() // self.frames_per_bin

    def curriculum_stats(
        self,
        motion_paths: Sequence[str] | None = None,
        top_k: int = 20,
    ) -> dict[str, Any]:
        """Summarize per-clip sampling counts, lowest normalized returns, and concentration."""
        hard = torch.softmax(-25 * self.normalized, dim=0)
        past = self.past_weights / self.past_weights.sum()
        weights = 0.5 / len(hard) + 0.4 * hard + 0.1 * past

        n_bins = len(weights)
        top_n = max(1, int(math.ceil(0.05 * n_bins)))
        total_samples = float(self.counts.sum())
        top_5pct_weight = float(torch.topk(weights, top_n).values.sum())
        top_5pct_count = (
            float(torch.topk(self.counts, top_n).values.sum() / total_samples)
            if total_samples > 0.0
            else 0.0
        )

        clip_rows: list[dict[str, Any]] = []
        n_clips = len(self.lengths)
        for clip_idx in range(n_clips):
            start = int(self.bin_offsets[clip_idx])
            end = int(self.bin_offsets[clip_idx + 1]) if clip_idx + 1 < n_clips else n_bins
            clip_counts = self.counts[start:end]
            clip_norm = self.normalized[start:end]
            clip_weights = weights[start:end]
            label = (
                Path(motion_paths[clip_idx]).name
                if motion_paths is not None and clip_idx < len(motion_paths)
                else str(clip_idx)
            )
            clip_rows.append(
                {
                    "clip_id": clip_idx,
                    "motion": label,
                    "bins": end - start,
                    "total_counts": float(clip_counts.sum()),
                    "min_normalized": float(clip_norm.min()),
                    "mean_normalized": float(clip_norm.mean()),
                    "weight_share": float(clip_weights.sum()),
                }
            )

        top_sampled = sorted(clip_rows, key=lambda row: (-row["total_counts"], row["clip_id"]))[
            :top_k
        ]
        lowest_normalized = sorted(
            clip_rows, key=lambda row: (row["min_normalized"], row["clip_id"])
        )[:top_k]

        return {
            "total_bins": n_bins,
            "total_clips": n_clips,
            "total_samples": total_samples,
            "top_5pct_bin_weight_share": top_5pct_weight,
            "top_5pct_bin_count_share": top_5pct_count,
            "top_sampled_clips": top_sampled,
            "lowest_normalized_clips": lowest_normalized,
        }
