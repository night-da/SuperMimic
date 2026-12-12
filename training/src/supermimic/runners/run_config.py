"""Configuration and deterministic setup rules for Q1 training."""

import math
from dataclasses import dataclass, replace
from pathlib import Path
from random import Random
from typing import TYPE_CHECKING, Literal

import torch

from supermimic.envs.randomization import RandomizationCfg
from supermimic.normalization import MLPPrecision, NetworkProfile
from supermimic.runners.distributed import Distributed
from supermimic.utils.project_paths import read_motion_list

if TYPE_CHECKING:
    from supermimic.envs.reward_tuning import RewardTuningCfg

__all__ = [
    "TrainCfg",
    "discover_motion_paths",
    "domain_randomization",
    "network_widths",
    "rank_configuration",
    "reward_tuning",
    "select_motions",
    "validate_training_config",
]


DEFAULT_RANDOMIZATION = RandomizationCfg()


@dataclass
class TrainCfg:
    robot_xml: Path
    output_dir: Path
    motion_dir: Path | None = None
    motion_list: Path | None = None
    motion_pattern: str = "*.npz"
    max_motions: int = 8

    motion_selection: Literal["random", "first"] = "random"
    motion_seed: int = 0
    motion_memory_gb: float = 8.0
    motion_storage: Literal["shared", "device", "device-fp16"] = "shared"
    motion_cache_dir: Path | None = None
    device: str = "auto"

    num_envs: int = 8
    iterations: int = 20
    replay_steps: int = 1000
    model_batch_size: int = 128
    policy_batch_size: int = 128
    model_batches: int = 10
    horizon: int = 32
    model_warmup_iterations: int = 0
    critic_epochs: int = 5
    critic_minibatches: int = 4
    learning_rate: float = 2e-4
    action_scale: float = 0.5
    use_tn: bool = True
    action_noise: float = 0.0
    clean_policy_actions: bool = False
    action_lag: bool = False
    modeled_action_delay: bool = False
    network_activation: Literal["elu", "silu"] = "elu"
    dynamics_representation: Literal["legacy", "heading"] = "legacy"
    network_profile: NetworkProfile = "legacy"
    mlp_precision: MLPPrecision = "fp32"
    normalize_policy_objective: bool = False
    normalize_model_objective: bool = False
    randomize: bool = True
    small_networks: bool = False
    save_interval: int = 100
    initial_save_iteration: int = 0
    seed: int = 0
    profile_iterations: int = 0
    profile_every: int = 0
    compile_networks: bool = False
    compile_collection: bool = False
    fuse_model_loss: bool = False
    cache_reference_heads: bool = False
    cache_goals: bool = False
    capture_reset: bool = False
    capture_imagination: bool = False
    compile_critic: bool = False
    fused_optimizers: bool = False
    physics_timestep: float | None = None
    q1_reward_scaling: bool = False
    reward_arm_joint_weight: float = 0.0
    reward_arm_pd_target_weight: float = 0.0
    reward_arm_error_std: float = 0.8
    reward_body_orientation_std: float | None = None

    runtime_checks: Literal["per_minibatch", "per_update"] = "per_update"
    collective_timeout_seconds: int = 300
    resume: Path | None = None
    warm_start: Path | None = None
    warm_start_progress: bool = False
    checkpoint_replay: bool = False
    resume_replay: bool = True

    reward_smooth_weight: float = 0.1
    reward_position_std: float | None = None
    reward_leg_joint_weight: float = 0.0

    dr_friction: tuple[float, float] = DEFAULT_RANDOMIZATION.friction
    dr_torso_added_mass: tuple[float, float] = DEFAULT_RANDOMIZATION.torso_added_mass
    dr_push_velocity_scale: float = 1.0
    dr_push_interval_seconds: tuple[float, float] = DEFAULT_RANDOMIZATION.push_interval_seconds


def discover_motion_paths(cfg: TrainCfg) -> list[Path]:
    """Read the configured motion source before selecting a training subset."""
    validate_motion_source(cfg.motion_dir, cfg.motion_list)
    if cfg.motion_list is not None:
        return read_motion_list(cfg.motion_list)
    assert cfg.motion_dir is not None
    paths = sorted(cfg.motion_dir.glob(cfg.motion_pattern))
    if not paths:
        raise ValueError(f"No motions found in {cfg.motion_dir} matching {cfg.motion_pattern}")
    return paths


def validate_motion_source(motion_dir: object, motion_list: object) -> None:
    if (motion_dir is None) == (motion_list is None):
        raise ValueError("Specify exactly one of motion_dir and motion_list")


def select_motions(cfg: TrainCfg, available: list[Path]) -> list[Path]:
    if not cfg.max_motions or cfg.max_motions >= len(available):
        return available
    if cfg.motion_selection == "first":
        return available[: cfg.max_motions]
    indices = Random(cfg.motion_seed).sample(range(len(available)), cfg.max_motions)
    return [available[index] for index in sorted(indices)]


def rank_configuration(cfg: TrainCfg, group: Distributed, visible_gpus: int) -> TrainCfg:
    if cfg.device not in ("cpu", "auto") and not cfg.device.startswith("cuda"):
        raise ValueError("Use auto, CPU MuJoCo or CUDA MuJoCo Warp")
    if cfg.device == "auto":
        cfg = replace(cfg, device="cuda:0" if visible_gpus else "cpu")
    if group.enabled:
        if cfg.device != "cpu":
            cfg = replace(cfg, device=f"cuda:{group.local_rank}")
        cfg = replace(
            cfg,
            num_envs=group.share(cfg.num_envs, "Environment count"),
            model_batch_size=group.share(cfg.model_batch_size, "Model batch"),
            policy_batch_size=group.share(cfg.policy_batch_size, "Policy batch"),
        )
    if cfg.device.startswith("cuda"):
        index = torch.device(cfg.device).index or 0
        if not 0 <= index < visible_gpus:
            raise ValueError(f"Device {cfg.device} is outside {visible_gpus} visible GPUs")
        cfg = replace(cfg, device=f"cuda:{index}")
    return cfg


def validate_training_config(cfg: TrainCfg) -> None:
    validate_motion_source(cfg.motion_dir, cfg.motion_list)
    positive_counts = (
        cfg.num_envs,
        cfg.iterations,
        cfg.model_batch_size,
        cfg.policy_batch_size,
        cfg.model_batches,
        cfg.horizon,
        cfg.critic_epochs,
        cfg.critic_minibatches,
        cfg.save_interval,
    )
    if min(positive_counts) < 1:
        raise ValueError("Counts, batches and intervals must be positive")
    if cfg.model_warmup_iterations < 0:
        raise ValueError("Model warmup must be nonnegative")
    if cfg.replay_steps < 10 or cfg.max_motions < 0 or cfg.learning_rate <= 0:
        raise ValueError("Invalid replay size, motion limit or learning rate")
    if cfg.motion_memory_gb <= 0:
        raise ValueError("Allow a positive motion state budget")
    if cfg.profile_every < 0 or not 0 <= cfg.profile_iterations <= cfg.iterations:
        raise ValueError("Profile at most every iteration of this run")
    if cfg.device != "cpu" and not cfg.device.startswith("cuda"):
        raise ValueError("Use CPU MuJoCo or CUDA MuJoCo Warp")
    if cfg.action_noise < 0 or cfg.action_scale <= 0:
        raise ValueError("Invalid Q1 action noise or scale")
    if cfg.network_profile not in ("legacy", "running_silu"):
        raise ValueError("Unknown network profile")
    if cfg.mlp_precision not in ("fp32", "bf16"):
        raise ValueError("Unknown MLP precision")
    if cfg.network_profile == "running_silu" and cfg.dynamics_representation != "heading":
        raise ValueError("Running SiLU dynamics require heading representation")
    if cfg.runtime_checks not in ("per_minibatch", "per_update"):
        raise ValueError("Use per_minibatch or per_update runtime checks")
    if cfg.resume is not None and cfg.warm_start is not None:
        raise ValueError("Use resume or weights-only warm_start, not both")
    if cfg.warm_start_progress and cfg.warm_start is None:
        raise ValueError("warm_start_progress requires a weights-only warm_start source")


def domain_randomization(cfg: TrainCfg) -> RandomizationCfg:
    scale = cfg.dr_push_velocity_scale
    if not math.isfinite(scale) or scale < 0:
        raise ValueError("Push velocity scale must be finite and nonnegative")
    randomization = RandomizationCfg(
        friction=cfg.dr_friction,
        torso_added_mass=cfg.dr_torso_added_mass,
        push_interval_seconds=cfg.dr_push_interval_seconds,
        push_velocity=tuple(
            (scale * low, scale * high) for low, high in DEFAULT_RANDOMIZATION.push_velocity
        ),
    )
    randomization.validate()
    return randomization


def reward_tuning(cfg: TrainCfg) -> "RewardTuningCfg":
    from supermimic.envs.reward_tuning import RewardTuningCfg

    return RewardTuningCfg(
        arm_joint_weight=cfg.reward_arm_joint_weight,
        arm_pd_target_weight=cfg.reward_arm_pd_target_weight,
        arm_error_std=cfg.reward_arm_error_std,
        body_orientation_std=cfg.reward_body_orientation_std,
        action_scale=cfg.action_scale,
        smooth_weight=cfg.reward_smooth_weight,
        position_std=cfg.reward_position_std,
        leg_joint_weight=cfg.reward_leg_joint_weight,
    )


def network_widths(
    small_networks: bool,
) -> tuple[tuple[int, ...], tuple[int, ...], tuple[int, ...]]:
    if small_networks:
        return (64, 64), (64, 64), (64, 32)
    return (2048, 2048, 2048), (2048, 1024, 512, 256), (256, 128)
