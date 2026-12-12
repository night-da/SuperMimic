"""Environment rollout collection and curriculum updates."""

import torch

from supermimic.data.motion_library import Q1Motions
from supermimic.envs.collection import Q1Collector
from supermimic.envs.robot import Q1Robot
from supermimic.envs.simulator import Q1Simulator
from supermimic.replay_buffer import TemporalReplay
from supermimic.runners.distributed import Distributed
from supermimic.runners.reset_sampling import ReturnResetSampler
from supermimic.runners.run_config import TrainCfg

__all__ = ["RolloutCollection"]


class RolloutCollection:
    def __init__(
        self,
        cfg: TrainCfg,
        group: Distributed,
        robot: Q1Robot,
        motions: Q1Motions,
        sampler: ReturnResetSampler,
        collector: Q1Collector,
        simulator: Q1Simulator,
        replay: TemporalReplay,
        lengths: torch.Tensor,
        local_env_steps: int = 0,
    ) -> None:
        self.cfg = cfg
        self.group = group
        self.robot = robot
        self.motions = motions
        self.sampler = sampler
        self.collector = collector
        self.simulator = simulator
        self.replay = replay
        self.local_env_steps = local_env_steps

        self.history = torch.empty(cfg.num_envs, 10, robot.obs_dim, device=cfg.device)
        self.clips = torch.empty(cfg.num_envs, dtype=torch.long, device=cfg.device)
        self.frames = torch.empty_like(self.clips)
        self.length_device = lengths.to(cfg.device)

        self.episode_traces: list[list[tuple[int, float, float]]] = [
            [] for _ in range(cfg.num_envs)
        ]
        self.pending_bins: list[int] = []
        self.pending_progress: list[float] = []

    def reset(self, ids: torch.Tensor) -> None:
        clips, frames, _ = self.sampler.sample(len(ids))
        clips = clips.to(self.cfg.device)
        frames = frames.to(self.cfg.device)
        reference = self.motions.sequence(
            clips,
            frames,
            torch.tensor([0], device=self.cfg.device),
        )[:, 0]

        self.simulator.reset(ids, reference, self.cfg.randomize)
        self.clips[ids] = clips
        self.frames[ids] = frames

        observation = self.robot.observation(
            self.simulator.state()[ids], self.simulator.context[ids]
        )
        observation += torch.randn_like(observation) * self.robot.noise_scale()
        self.history[ids] = observation[:, None].expand(-1, 10, -1)

        for index in ids.tolist():
            self.episode_traces[index].clear()

    @torch.no_grad()
    def collect(self) -> float:
        state = self.simulator.state()
        context = (
            self.simulator.context.clone()
            if self.cfg.modeled_action_delay
            else self.simulator.context
        )
        references = self.motions.sequence(
            self.clips,
            self.frames,
            torch.arange(1, 11, device=self.cfg.device),
        )

        action = self.collector.action(self.history, references)
        executed = action + self.cfg.action_noise * torch.randn_like(action)
        next_state = self.simulator.step(executed)
        reward, terminated, observation = self.collector.heads(
            state,
            next_state,
            references[:, 0],
            action if self.cfg.clean_policy_actions else executed,
            self.simulator.context,
            self.history[:, -1, -22:] if self.cfg.clean_policy_actions else None,
        )

        boundary = terminated | (self.frames + 1 >= self.length_device[self.clips] - 1)
        self.replay.add(
            state,
            self.simulator.transition_state,
            executed,
            context,
            self.history[:, -1],
            terminated.float(),
            boundary | self.simulator.pushed,
            self.clips,
            self.frames,
        )

        trace_bins = self.sampler.bin_ids(self.clips, self.frames).tolist()
        trace_ceilings = self.sampler.frame_ceiling(self.clips, self.frames).tolist()
        rewards = reward.cpu().tolist()
        for index, (bin_id, ceiling, value) in enumerate(
            zip(trace_bins, trace_ceilings, rewards, strict=True)
        ):
            self.episode_traces[index].append((bin_id, ceiling, value))

        self.frames.add_(1)
        self.local_env_steps += self.cfg.num_envs
        observation += torch.randn_like(observation) * self.robot.noise_scale()
        self.history.copy_(torch.cat((self.history[:, 1:], observation[:, None]), dim=1))

        finished = boundary.nonzero().flatten()
        if len(finished):
            self._record_finished_episodes(finished)
            self.reset(finished)

        return float(reward.mean())

    def _record_finished_episodes(self, ids: torch.Tensor) -> None:
        for index in ids.tolist():
            future = 0.0
            for bin_id, ceiling, value in reversed(self.episode_traces[index]):
                future = value + 0.99 * future
                self.pending_bins.append(bin_id)
                self.pending_progress.append(min(1.0, max(0.0, future / ceiling)))

    def flush_curriculum(self) -> None:
        self.sampler.update(
            torch.tensor(self.pending_bins, dtype=torch.long),
            torch.tensor(self.pending_progress, dtype=torch.float32),
            reduce=self.group.sum_ if self.group.enabled else None,
        )
        self.pending_bins.clear()
        self.pending_progress.clear()
        self.sampler.advance_past()
