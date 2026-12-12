"""Train SuperMimic on the explicit Q1 V3 XML and named Q1 motions."""

import json
import math
import random
import time
from pathlib import Path

import numpy as np
import torch
import tyro
from torch.utils.tensorboard import SummaryWriter

from supermimic.data.motion_library import Q1Motions
from supermimic.envs.collection import Q1Collector
from supermimic.envs.robot import Q1Robot
from supermimic.envs.simulator import Q1Simulator
from supermimic.learners.algorithm import SuperMimic
from supermimic.models import (
    Critic,
    MotionPolicy,
    WorldModel,
)
from supermimic.normalization import RunningNorm
from supermimic.replay_buffer import TemporalReplay
from supermimic.runners import (
    TrainCfg,
    network_widths,
    rank_configuration,
    reward_tuning,
    select_motions,
    validate_training_config,
)
from supermimic.runners.checkpoint import (
    StopRequest,
    load_checkpoint,
    restore_rng,
)
from supermimic.runners.checkpoint_writer import CheckpointWriter
from supermimic.runners.distributed import Distributed
from supermimic.runners.profiling import PhaseProfiler
from supermimic.runners.provenance import build_run_metadata, restore_learner
from supermimic.runners.reset_sampling import ReturnResetSampler
from supermimic.runners.rollout import RolloutCollection
from supermimic.runners.run_config import discover_motion_paths, domain_randomization
from supermimic.runners.warm_start import (
    load_warm_start,
    restore_warm_start,
    warm_start_identity,
)

__all__ = ["TrainCfg", "rank_configuration", "select_motions", "train"]


def _scheduled_learning_rate(base_rate: float, iteration: int) -> float:
    factor = 0.03 + 0.97 * 0.5 * (1 + math.cos(math.pi * min(iteration, 250000) / 250000))
    return base_rate * factor


def train(cfg: TrainCfg) -> Path:
    requested = cfg
    group = Distributed.from_environment(validation_mode=cfg.runtime_checks)
    cfg = rank_configuration(cfg, group, torch.cuda.device_count())
    group.initialize(cfg.device, cfg.collective_timeout_seconds)
    try:
        with StopRequest() as stop:
            return _train(cfg, group, requested, stop)
    finally:
        group.shutdown()


def _train(cfg: TrainCfg, group: Distributed, requested: TrainCfg, stop: StopRequest) -> Path:
    validate_training_config(cfg)
    reward_tuning_config = reward_tuning(cfg)
    randomization_config = domain_randomization(cfg)

    with group.checked("run directory"):
        if cfg.output_dir.exists():
            raise FileExistsError("Use a fresh output directory, including when resuming")

    resumed, rank_state, warm_started = None, None, None
    if cfg.resume is not None:
        with group.checked("checkpoint loading"):
            resumed, rank_state = load_checkpoint(cfg.resume, group)
    if cfg.warm_start is not None:
        with group.checked("weights-only checkpoint loading"):
            warm_started = load_warm_start(cfg.warm_start)

    torch.manual_seed(cfg.seed)
    if cfg.device == "cpu":
        torch.set_num_threads(min(torch.get_num_threads(), 4))
    else:
        torch.backends.cuda.matmul.allow_tf32 = True

    with group.checked("Q1 assets and motion preparation"):
        robot = Q1Robot(
            cfg.robot_xml,
            reward_scaling="q1_scaled" if cfg.q1_reward_scaling else None,
            modeled_action_delay=cfg.modeled_action_delay,
        ).to(cfg.device)
        available = discover_motion_paths(cfg)
        available_count = len(available)
        paths = select_motions(cfg, available)
        motions = Q1Motions(
            robot,
            paths,
            device=cfg.device,
            memory_budget_gb=cfg.motion_memory_gb,
            storage=cfg.motion_storage,
            cache_dir=cfg.motion_cache_dir,
        )
        lengths = motions.lengths()
        motions.prepare()

    sampler = ReturnResetSampler(lengths, motions.dt)
    model_hidden, actor_hidden, critic_hidden = network_widths(cfg.small_networks)

    with group.checked("network allocation"):
        model = WorldModel(
            robot,
            model_hidden,
            activation=cfg.network_activation,
            representation=cfg.dynamics_representation,
            network_profile=cfg.network_profile,
        ).to(cfg.device)
        actor = MotionPolicy(
            robot,
            actor_hidden,
            activation=cfg.network_activation,
            network_profile=cfg.network_profile,
        ).to(cfg.device)
        critic = Critic(
            robot,
            critic_hidden,
            activation=cfg.network_activation,
            network_profile=cfg.network_profile,
        ).to(cfg.device)

        precision = cfg.mlp_precision if cfg.device != "cpu" else "fp32"
        for network in (model, actor, critic):
            network.mlp_precision = precision

        algorithm = SuperMimic(
            robot,
            motions,
            model,
            actor,
            critic,
            cfg.learning_rate,
            horizon=cfg.horizon,
            distributed=group,
            cache_reference_heads=cfg.cache_reference_heads,
            cache_goals=cfg.cache_goals,
            fuse_model_loss=cfg.fuse_model_loss,
            reward_tuning=reward_tuning_config,
            clean_policy_actions=cfg.clean_policy_actions,
            normalize_policy_objective=cfg.normalize_policy_objective,
            normalize_model_objective=cfg.normalize_model_objective,
            capture_imagination=cfg.capture_imagination,
            compile_critic=cfg.compile_critic,
            fused_optimizers=cfg.fused_optimizers,
        )
        if cfg.compile_networks:
            algorithm.enable_compile()

        collector = Q1Collector(
            robot,
            actor,
            motions.dt,
            reward_tuning=reward_tuning_config,
            clean_policy_actions=cfg.clean_policy_actions,
        )
        if cfg.compile_collection:
            collector.enable_compile()

    with group.checked("simulator and replay allocation"):
        simulator = Q1Simulator(
            robot,
            cfg.num_envs,
            cfg.device,
            cfg.action_scale,
            randomization=randomization_config,
            use_tn=cfg.use_tn,
            physics_timestep=cfg.physics_timestep,
            capture_reset=cfg.capture_reset,
        )
        replay = TemporalReplay(
            cfg.replay_steps,
            cfg.num_envs,
            robot.state_dim,
            robot.context_dim,
            robot.obs_dim,
            cfg.device,
        )

    rollout = RolloutCollection(
        cfg,
        group,
        robot,
        motions,
        sampler,
        collector,
        simulator,
        replay,
        lengths,
        int(rank_state.get("local_env_steps", 0)) if rank_state else 0,
    )

    profiler = PhaseProfiler(
        cfg.device,
        cfg.iterations,
        cfg.profile_iterations,
        cfg.profile_every,
    )

    config, identity = build_run_metadata(
        cfg,
        requested,
        group,
        robot,
        motions,
        simulator,
        reward_tuning_config,
        (model_hidden, actor_hidden, critic_hidden),
        available_count,
        paths,
        lengths,
        Path(__file__).parent,
    )
    start_iteration = 0
    inherited_normalizers: list[str] = []
    with group.checked("learner and rank state restoration"):
        if resumed is not None:
            start_iteration = restore_learner(
                resumed,
                identity,
                cfg,
                algorithm,
                model,
                actor,
                critic,
            )
            if rank_state is not None:
                sampler.load_state_dict(rank_state["curriculum"])
                rollout.pending_bins.extend(rank_state["pending_bins"])
                rollout.pending_progress.extend(rank_state["pending_progress"])
                if cfg.resume_replay and rank_state.get("replay") is not None:
                    replay.load_state_dict(rank_state["replay"])
        if warm_started is not None:
            inherited_normalizers = restore_warm_start(
                warm_started,
                identity,
                model,
                actor,
                action_scale=cfg.action_scale,
                use_tn=cfg.use_tn,
            )
            assert cfg.warm_start is not None
            if cfg.warm_start_progress:
                start_iteration = int(warm_started["iteration"])
                global_steps = int(warm_started["global_env_steps"])
                if not 0 <= start_iteration < cfg.iterations or global_steps < 0:
                    raise ValueError(
                        "Warm-start progress must precede the cumulative iteration target"
                    )
                if global_steps % group.world_size:
                    raise ValueError("Warm-start environment steps must divide across ranks")
                rollout.local_env_steps = global_steps // group.world_size
            initialization = warm_start_identity(
                cfg.warm_start, warm_started, preserve_progress=cfg.warm_start_progress
            )
            initialization["copied"].extend(inherited_normalizers)
            initialization["policy_warmup_start_iteration"] = start_iteration
            identity["initialization"] = initialization

    warmup_start_iteration = identity.get("initialization", {}).get(
        "policy_warmup_start_iteration", 0
    )
    first_actor_index = max(start_iteration, warmup_start_iteration + cfg.model_warmup_iterations)
    group.broadcast_parameters((model, actor, critic))

    with group.checked("RNG restoration and physics reset"):
        rank_seed = cfg.seed + 1_000_003 * group.rank
        torch.manual_seed(rank_seed)
        random.seed(rank_seed)
        np.random.seed(rank_seed % 2**32)
        if rank_state is not None:
            restore_rng(rank_state["rng"], cfg.device)
        rollout.reset(torch.arange(cfg.num_envs, device=cfg.device))

    with group.checked("run creation"):
        if group.main:
            cfg.output_dir.mkdir(parents=True, exist_ok=False)
            (cfg.output_dir / "config.json").write_text(json.dumps(config, indent=2) + "\n")
            (cfg.output_dir / "identity.json").write_text(json.dumps(identity, indent=2) + "\n")

    writer = None
    with group.checked("log initialization"):
        if group.main:
            writer = SummaryWriter(str(cfg.output_dir / "tensorboard"))

    start_time = time.monotonic()
    completed_iteration = start_iteration
    checkpoint_writer = CheckpointWriter(
        cfg,
        group,
        config,
        identity,
        robot,
        model,
        actor,
        critic,
        algorithm,
        sampler,
        replay,
        rollout,
    )

    if group.main:
        print(
            json.dumps(
                {
                    "robot": "q1_v3",
                    "selected_motions": len(paths),
                    "ranks": group.world_size,
                    "num_envs": cfg.num_envs * group.world_size,
                    "num_envs_per_rank": cfg.num_envs,
                    "obs_dim": robot.obs_dim,
                    "small_networks": cfg.small_networks,
                    "start_iteration": start_iteration,
                    "first_iteration_learning_rate": _scheduled_learning_rate(
                        cfg.learning_rate, start_iteration
                    ),
                    "first_policy_update_iteration": first_actor_index + 1
                    if first_actor_index < cfg.iterations
                    else None,
                    "inherited_running_norms": inherited_normalizers,
                }
            ),
            flush=True,
        )
    try:
        for _ in range(40):
            if group.any(stop.requested):
                return checkpoint_writer.save(
                    completed_iteration,
                    include_replay=True,
                )
            with group.checked("warmup collection"):
                rollout.collect()
        rollout.flush_curriculum()
        if group.main:
            print(
                json.dumps(
                    {
                        "warmup_collection_complete": 40,
                        "compile_networks": cfg.compile_networks,
                    }
                ),
                flush=True,
            )

        for iteration in range(start_iteration, cfg.iterations):
            if group.any(stop.requested):
                checkpoint_writer.save(completed_iteration, include_replay=True)
                break

            update_started = time.monotonic()
            profiler.begin(iteration)
            actor_update = iteration >= first_actor_index

            with profiler.phase("collect"):
                with group.checked("collection"):
                    collection_reward = sum(rollout.collect() for _ in range(2 + iteration % 2)) / (
                        2 + iteration % 2
                    )
                rollout.flush_curriculum()
                model_batch = None
                policy_batch = None
                with group.checked("replay readiness"):
                    for attempt in range(500):
                        try:
                            model_batch = replay.sample(cfg.model_batch_size, window=8, history=1)
                            if actor_update:
                                policy_batch = replay.sample(
                                    cfg.policy_batch_size, window=1, history=10
                                )
                            break
                        except ValueError:
                            if attempt == 499:
                                raise RuntimeError(
                                    "No valid replay windows; inspect reset poses and controls"
                                ) from None
                            rollout.collect()

            assert model_batch is not None
            algorithm.update_normalizers(model_batch)
            learning_rate = _scheduled_learning_rate(cfg.learning_rate, iteration)
            for optimizer in (
                algorithm.model_optimizer,
                algorithm.actor_optimizer,
                algorithm.critic_optimizer,
            ):
                for param_group in optimizer.param_groups:
                    param_group["lr"] = learning_rate

            model_metrics = {}
            model_tensors: dict[str, torch.Tensor] = {}
            staged_batches = None
            if cfg.runtime_checks == "per_update":
                with group.checked("model replay sampling"):
                    staged_batches = [model_batch] + [
                        replay.sample(cfg.model_batch_size, 8, 1)
                        for _ in range(cfg.model_batches - 1)
                    ]

            group.begin_update()
            with profiler.phase("model"):
                for update in range(cfg.model_batches):
                    if staged_batches is not None:
                        batch = staged_batches[update]
                    else:
                        with group.checked("model replay sampling"):
                            batch = (
                                model_batch
                                if update == 0
                                else replay.sample(cfg.model_batch_size, 8, 1)
                            )
                    model_tensors = algorithm.fit_model_tensors(batch)
                model_metrics = {name: float(value) for name, value in model_tensors.items()}

            with profiler.phase("policy"):
                metrics = model_metrics
                if actor_update:
                    assert policy_batch is not None
                    metrics = metrics | algorithm.improve_policy(
                        policy_batch, cfg.critic_epochs, cfg.critic_minibatches
                    )
                metrics["actor_update"] = float(actor_update)
            group.validate_update()

            metrics["collection_reward"] = collection_reward
            if iteration % 10 == 0:
                for name, norm in (
                    ("model_input", model.input_norm),
                    ("model_output", model.output_norm),
                    ("observation", actor.obs_norm),
                    ("goal", actor.goal_norm),
                    ("critic", critic.input_norm),
                ):
                    if isinstance(norm, RunningNorm):
                        metrics[f"normalizer_samples/{name}"] = float(norm.count)
            if group.enabled:
                names = sorted(metrics)
                metrics = dict(zip(names, group.mean([metrics[n] for n in names]), strict=True))
            metrics |= {
                "iteration": iteration + 1,
                "startup_update": iteration == start_iteration,
                "learning_rate": learning_rate,
                "update_seconds": time.monotonic() - update_started,
                "elapsed_seconds": time.monotonic() - start_time,
                "global_env_steps": int(
                    group.sum_(torch.tensor(rollout.local_env_steps, device=cfg.device))
                ),
            }
            metrics.update(profiler.metrics())
            metrics.update(profiler.memory_metrics())
            completed_iteration = iteration + 1

            with group.checked("training log"):
                if group.main:
                    assert writer is not None
                    with (cfg.output_dir / "metrics.jsonl").open("a") as stream:
                        stream.write(json.dumps(metrics) + "\n")
                    for name, value in metrics.items():
                        writer.add_scalar(name, value, iteration + 1)
                    print(json.dumps(metrics), flush=True)

            stopping = group.any(stop.requested)
            if (
                (iteration + 1) % cfg.save_interval == 0
                or iteration + 1 == cfg.initial_save_iteration
                or (cfg.compile_networks and iteration == start_iteration)
                or iteration + 1 == cfg.iterations
                or stopping
            ):
                checkpoint_writer.save(
                    completed_iteration,
                    include_replay=stopping or iteration + 1 == cfg.iterations,
                )
            if stopping:
                break
    finally:
        if writer is not None:
            writer.close()
    if group.main:
        profiler.write_report(
            cfg.output_dir,
            group.world_size,
            cfg.num_envs * group.world_size,
            cfg.small_networks,
        )
    return cfg.output_dir / f"checkpoint_{completed_iteration}.pt"


def main() -> None:
    train(tyro.cli(TrainCfg))


if __name__ == "__main__":
    main()
