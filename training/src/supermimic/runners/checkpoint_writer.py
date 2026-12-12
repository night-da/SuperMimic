"""Checkpoint assembly for distributed Q1 training."""

import json
from pathlib import Path
from typing import Any

import torch

from supermimic.envs.robot import Q1Robot
from supermimic.learners.algorithm import SuperMimic
from supermimic.models import Critic, MotionPolicy, WorldModel
from supermimic.replay_buffer import TemporalReplay
from supermimic.runners.checkpoint import capture_rng, save_checkpoint
from supermimic.runners.distributed import Distributed
from supermimic.runners.reset_sampling import ReturnResetSampler
from supermimic.runners.rollout import RolloutCollection
from supermimic.runners.run_config import TrainCfg

__all__ = ["CheckpointWriter"]


class CheckpointWriter:
    def __init__(
        self,
        cfg: TrainCfg,
        group: Distributed,
        config: dict[str, Any],
        identity: dict[str, Any],
        robot: Q1Robot,
        model: WorldModel,
        actor: MotionPolicy,
        critic: Critic,
        algorithm: SuperMimic,
        sampler: ReturnResetSampler,
        replay: TemporalReplay,
        rollout: RolloutCollection,
    ) -> None:
        self.cfg = cfg
        self.group = group
        self.config = config
        self.identity = identity
        self.robot = robot
        self.model = model
        self.actor = actor
        self.critic = critic
        self.algorithm = algorithm
        self.sampler = sampler
        self.replay = replay
        self.rollout = rollout

    def save(self, iteration: int, include_replay: bool = False) -> Path:
        self.group.validate_update()
        self.group.assert_parameters_synced((self.model, self.actor, self.critic))
        global_steps = int(
            self.group.sum_(
                torch.tensor(
                    self.rollout.local_env_steps,
                    device=self.cfg.device,
                )
            )
        )

        learner = {
            "config": self.config,
            "identity": self.identity,
            "iteration": iteration,
            "global_env_steps": global_steps,
            "model": self.model.state_dict(),
            "actor": self.actor.state_dict(),
            "critic": self.critic.state_dict(),
            "robot": self.robot.state_dict(),
            "model_optimizer": self.algorithm.model_optimizer.state_dict(),
            "actor_optimizer": self.algorithm.actor_optimizer.state_dict(),
            "critic_optimizer": self.algorithm.critic_optimizer.state_dict(),
        }
        with self.group.checked("checkpoint state preparation"):
            local = {
                "rng": capture_rng(self.cfg.device),
                "curriculum": self.sampler.state_dict(),
                "local_env_steps": self.rollout.local_env_steps,
                "pending_bins": list(self.rollout.pending_bins),
                "pending_progress": list(self.rollout.pending_progress),
                "replay": (
                    self.replay.state_dict()
                    if self.cfg.checkpoint_replay or include_replay
                    else None
                ),
            }

        saved_path = save_checkpoint(
            self.cfg.output_dir / f"checkpoint_{iteration}.pt",
            learner,
            local,
            self.group,
        )
        if self.group.main:
            stats = {
                "iteration": iteration,
                **self.sampler.curriculum_stats(self.identity.get("motion_paths")),
            }
            (self.cfg.output_dir / "curriculum_stats.json").write_text(
                json.dumps(stats, indent=2) + "\n", encoding="utf-8"
            )
        return saved_path
