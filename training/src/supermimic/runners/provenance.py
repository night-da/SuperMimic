"""Reproducibility metadata and checkpoint compatibility checks."""

import hashlib
import importlib.metadata
import platform
from dataclasses import asdict
from pathlib import Path
from typing import Any

import torch

from supermimic.data.motion_library import Q1Motions
from supermimic.envs.reward_tuning import RewardTuningCfg
from supermimic.envs.robot import Q1Robot
from supermimic.envs.simulator import Q1Simulator
from supermimic.learners.algorithm import SuperMimic
from supermimic.learners.imagination_terminal import MIN_SURVIVAL, TERMINAL_HANDLING
from supermimic.models import Critic, MotionPolicy, WorldModel
from supermimic.runners.distributed import Distributed
from supermimic.runners.run_config import TrainCfg

__all__ = ["build_run_metadata", "restore_learner"]


def build_run_metadata(
    cfg: TrainCfg,
    requested: TrainCfg,
    group: Distributed,
    robot: Q1Robot,
    motions: Q1Motions,
    simulator: Q1Simulator,
    reward_tuning: RewardTuningCfg,
    hidden_sizes: tuple[tuple[int, ...], tuple[int, ...], tuple[int, ...]],
    available_count: int,
    paths: list[Path],
    lengths: torch.Tensor,
    source_root: Path,
) -> tuple[dict[str, Any], dict[str, Any]]:
    model_hidden, actor_hidden, critic_hidden = hidden_sizes
    precision = cfg.mlp_precision if cfg.device != "cpu" else "fp32"
    config = {
        key: str(value) if isinstance(value, Path) else value
        for key, value in asdict(requested).items()
    }
    identity = {
        "xml_sha256": robot.sha256,
        "asset_sha256": robot.asset_sha256,
        "joint_names": robot.joint_names,
        "control_dt": motions.dt,
        "reward_scaling": robot.reward_identity(),
        "reward_tuning": asdict(reward_tuning),
        "training_semantics": {
            "clean_policy_actions": cfg.clean_policy_actions,
            "action_lag": cfg.action_lag,
            "horizon": cfg.horizon,
            "model_warmup_iterations": cfg.model_warmup_iterations,
            "normalize_policy_objective": cfg.normalize_policy_objective,
            "normalize_model_objective": cfg.normalize_model_objective,
            "imagination_terminal_handling": TERMINAL_HANDLING,
            "imagination_min_survival": MIN_SURVIVAL,
        },
        "physics_timestep": robot.model.opt.timestep,
        "xml_timestep": robot.model.opt.timestep,
        "solver_tolerance": (
            float(simulator.warp_model.opt.tolerance.numpy().reshape(-1)[0])
            if cfg.device.startswith("cuda")
            else robot.model.opt.tolerance
        ),
        "source_file_sha256": {
            path.name: hashlib.sha256(path.read_bytes()).hexdigest()
            for path in sorted(source_root.glob("*.py"))
        },
        "software_versions": {
            name: importlib.metadata.version(name)
            for name in ("torch", "mujoco", "mujoco-warp", "warp-lang", "numpy")
        }
        | {"python": platform.python_version()},
        "device_name": (
            torch.cuda.get_device_name(cfg.device)
            if cfg.device.startswith("cuda")
            else platform.processor()
        ),
        "state_dim": robot.state_dim,
        "obs_dim": robot.obs_dim,
        "context_dim": robot.context_dim,
        "randomization": asdict(simulator.randomization),
        "mlp_precision_actual": precision,
        "network_architecture": {
            "activation": cfg.network_activation,
            "representation": cfg.dynamics_representation,
            "modeled_action_delay": cfg.modeled_action_delay,
            **({"network_profile": cfg.network_profile} if cfg.network_profile != "legacy" else {}),
        },
        "model_hidden": model_hidden,
        "actor_hidden": actor_hidden,
        "critic_hidden": critic_hidden,
        "available_motions": available_count,
        "selected_motions": len(paths),
        "motion_selection": cfg.motion_selection,
        "motion_seed": cfg.motion_seed,
        "motion_paths": [str(path.resolve()) for path in paths],
        "motion_lengths": lengths.tolist(),
        "kp": simulator.kp.tolist(),
        "kd": simulator.kd.tolist(),
        "use_tn": cfg.use_tn,
        "torque_speed_peak_nm": simulator.torque_peaks.tolist(),
        "torque_speed_knee_rad_s": simulator.torque_knees.tolist(),
        "torque_speed_cutoff_rad_s": simulator.torque_cutoffs.tolist(),
        "default_q": robot.default_q.tolist(),
        "calibration_semantics": (
            "episode_default=xml_default+offset; observation=q-episode_default"
        ),
        "world_size": group.world_size,
        "num_envs_per_rank": cfg.num_envs,
        "global_parallel_envs": requested.num_envs,
        "model_batch_size_per_rank": cfg.model_batch_size,
        "policy_batch_size_per_rank": cfg.policy_batch_size,
        "motion_storage": cfg.motion_storage,
    }
    return config, identity


def restore_learner(
    resumed: dict[str, Any],
    identity: dict[str, Any],
    cfg: TrainCfg,
    algorithm: SuperMimic,
    model: WorldModel,
    actor: MotionPolicy,
    critic: Critic,
) -> int:
    saved_architecture = resumed["identity"].get(
        "network_architecture",
        {
            "activation": "elu",
            "representation": "legacy",
            "modeled_action_delay": False,
        },
    )
    if saved_architecture != identity["network_architecture"]:
        raise ValueError("Checkpoint network representation changed; start a fresh run")

    stable_fields = (
        "asset_sha256",
        "joint_names",
        "state_dim",
        "obs_dim",
        "context_dim",
        "model_hidden",
        "actor_hidden",
        "critic_hidden",
        "motion_paths",
        "motion_lengths",
        "control_dt",
        "kp",
        "kd",
        "default_q",
        "num_envs_per_rank",
        "model_batch_size_per_rank",
        "policy_batch_size_per_rank",
    )
    for name in stable_fields:
        if resumed["identity"][name] != identity[name]:
            raise ValueError(f"Checkpoint identity changed: {name}")

    if resumed["config"]["action_scale"] != cfg.action_scale:
        raise ValueError("Checkpoint action scale changed")
    if resumed["config"].get("use_tn", False) != cfg.use_tn:
        raise ValueError("Checkpoint torque-speed control changed")
    if resumed["config"].get("q1_reward_scaling", False) != cfg.q1_reward_scaling:
        raise ValueError("Checkpoint Q1 reward scaling changed")

    saved_identity = resumed["identity"]
    if saved_identity.get("randomization") != identity["randomization"]:
        raise ValueError("Checkpoint domain randomization changed; use a new run")

    saved_semantics = saved_identity.get(
        "training_semantics",
        {
            name: resumed["config"].get(name, default)
            for name, default in (
                ("clean_policy_actions", False),
                ("action_lag", True),
                ("horizon", 32),
                ("model_warmup_iterations", 0),
                ("normalize_policy_objective", False),
                ("normalize_model_objective", False),
            )
        },
    )
    saved_semantics = identity["training_semantics"] | saved_semantics
    if saved_semantics != identity["training_semantics"]:
        raise ValueError("Checkpoint training semantics changed; use a new warm-start run")

    saved_timestep = saved_identity.get("physics_timestep", saved_identity.get("xml_timestep"))
    if saved_timestep != identity["physics_timestep"]:
        raise ValueError("Checkpoint physics timestep changed")
    if (
        saved_identity.get("reward_scaling", identity["reward_scaling"])
        != identity["reward_scaling"]
    ):
        raise ValueError("Checkpoint reward parameters changed")

    default_tuning = asdict(RewardTuningCfg(action_scale=resumed["config"]["action_scale"]))
    saved_tuning = default_tuning | saved_identity.get("reward_tuning", {})
    if saved_tuning != identity["reward_tuning"]:
        raise ValueError("Checkpoint reward tuning changed; use a new warm-start run")
    if "initialization" in saved_identity:
        identity["initialization"] = saved_identity["initialization"]

    if cfg.use_tn:
        motor_fields = (
            "torque_speed_peak_nm",
            "torque_speed_knee_rad_s",
            "torque_speed_cutoff_rad_s",
        )
        for name in motor_fields:
            if resumed["identity"].get(name) != identity[name]:
                raise ValueError(f"Checkpoint motor curve changed: {name}")

    modules = (("model", model), ("actor", actor), ("critic", critic))
    for name, module in modules:
        module.load_state_dict(resumed[name])
        optimizer = getattr(algorithm, f"{name}_optimizer")
        optimizer.load_state_dict(resumed[f"{name}_optimizer"])

    iteration = int(resumed["iteration"])
    if not 0 <= iteration < cfg.iterations:
        raise ValueError("--iterations must exceed the checkpoint iteration")
    return iteration
