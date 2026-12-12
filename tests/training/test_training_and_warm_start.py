import json
import math
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import torch
import tyro
from supermimic.envs.randomization import VELOCITY_RANGE, RandomizationCfg, sample_push
from supermimic.envs.reward_tuning import RewardTuningCfg, tuned_reward
from supermimic.envs.robot import Q1Robot
from supermimic.envs.simulator import Q1Simulator
from supermimic.models import MotionPolicy, WorldModel
from supermimic.runners.run_config import TrainCfg, domain_randomization, reward_tuning
from supermimic.runners.supermimic_runner import train
from supermimic.runners.warm_start import load_warm_start, restore_warm_start
from supermimic.scripts.evaluate import EvalCfg, evaluate
from supermimic.scripts.launch import build_command, load_options

REPO = Path(__file__).resolve().parents[2]
XML = REPO / "assets" / "q1_v3" / "xml" / "q1_v3_mc.xml"
HIDDEN = (64, 64)
START = 150000


def _networks(robot, profile="legacy"):
    return (
        WorldModel(
            robot, HIDDEN, activation="silu", representation="heading", network_profile=profile
        ),
        MotionPolicy(robot, HIDDEN, activation="silu", network_profile=profile),
    )


def _physical_identity(robot, profile="legacy"):
    simulator = Q1Simulator(robot, 1, "cpu", 0.5, use_tn=True, physics_timestep=0.002)
    return {
        "asset_sha256": robot.asset_sha256,
        "joint_names": robot.joint_names,
        "state_dim": robot.state_dim,
        "obs_dim": robot.obs_dim,
        "context_dim": robot.context_dim,
        "model_hidden": HIDDEN,
        "actor_hidden": HIDDEN,
        "control_dt": 0.02,
        "kp": simulator.kp.tolist(),
        "kd": simulator.kd.tolist(),
        "default_q": robot.default_q.tolist(),
        "physics_timestep": simulator.robot.model.opt.timestep,
        "torque_speed_peak_nm": simulator.torque_peaks.tolist(),
        "torque_speed_knee_rad_s": simulator.torque_knees.tolist(),
        "torque_speed_cutoff_rad_s": simulator.torque_cutoffs.tolist(),
        "network_architecture": {
            "activation": "silu",
            "representation": "heading",
            "modeled_action_delay": True,
            **({"network_profile": profile} if profile != "legacy" else {}),
        },
    }


@pytest.fixture
def legacy_checkpoint(tmp_path):
    robot = Q1Robot(XML, reward_scaling="q1_scaled", modeled_action_delay=True)
    motion_path = tmp_path / "stand.npz"
    np.savez(
        motion_path,
        qpos=np.tile(robot.model.qpos0.astype(np.float32), (100, 1)),
        fps=np.float32(50),
        robot_name="q1_v3",
        root_quat_order="wxyz",
        robot_joint_names=np.asarray(robot.joint_names),
    )
    model, policy = _networks(robot)
    actor_keys = {"obs_scale"} | {
        f"{part}.{index}.{parameter}"
        for part in ("encoder", "decoder")
        for index in (0, 2, 4)
        for parameter in ("weight", "bias")
    }
    model_keys = {
        "scale",
        "context_scale",
        "termination_scale",
        "heading_state.input_scale",
        "heading_state.output_scale",
        "heading_state.error_scale",
    } | {
        f"{part}.{index}.{parameter}"
        for part in ("dynamics", "termination")
        for index in (0, 2, 4)
        for parameter in ("weight", "bias")
    }
    actor_state, model_state = policy.state_dict(), model.state_dict()
    assert set(actor_state) == actor_keys
    assert set(model_state) == model_keys
    identity = _physical_identity(robot) | {"motion_paths": [str(motion_path)]}
    source = {
        "iteration": START,
        "global_env_steps": 123456,
        "config": {
            "robot_xml": str(XML),
            "action_scale": 0.5,
            "use_tn": True,
            "network_activation": "silu",
            "dynamics_representation": "heading",
            "modeled_action_delay": True,
            "physics_timestep": 0.002,
        },
        "identity": identity,
        "actor": actor_state,
        "model": model_state,
        "robot": robot.state_dict(),
    }
    path = tmp_path / "flat_checkpoint.pt"
    torch.save(source, path)
    return path


def test_training_configs_and_warm_start_options_round_trip_through_cli(tmp_path: Path):
    configs = REPO / "training" / "configs"

    def parse(path: Path, gpus: int = 1):
        command = build_command(load_options(path), gpus=gpus)
        offset = command.index("supermimic.runners.supermimic_runner") + 1
        return tyro.cli(TrainCfg, args=command[offset:])

    smoke = parse(configs / "smoke.toml")
    baseline = parse(configs / "train_1gpu.toml")
    multi_gpu = parse(configs / "train_8gpu.toml", gpus=8)

    assert smoke.iterations == 20
    assert baseline.iterations == 250000
    assert multi_gpu.num_envs == 4096
    assert smoke.motion_list == baseline.motion_list == multi_gpu.motion_list
    assert len({smoke.output_dir, baseline.output_dir, multi_gpu.output_dir}) == 3
    assert domain_randomization(baseline) == RandomizationCfg()
    assert reward_tuning(baseline) == RewardTuningCfg(arm_joint_weight=0.05)

    warm_start_toml = tmp_path / "warm_start_tuned.toml"
    warm_start_toml.write_text(
        "[train]\n"
        f'robot_xml = "{XML.as_posix()}"\n'
        f'motion_list = "{baseline.motion_list.as_posix()}"\n'
        f'output_dir = "{(tmp_path / "warm_start_out").as_posix()}"\n'
        f'warm_start = "{(baseline.output_dir / "checkpoint_250000.pt").as_posix()}"\n'
        "warm_start_progress = false\n"
        "iterations = 40000\n"
        "model_warmup_iterations = 500\n"
        "learning_rate = 0.0001\n"
        "reward_arm_joint_weight = 0.08\n"
        "reward_smooth_weight = 0.035\n"
        "reward_position_std = 0.11\n"
        "reward_leg_joint_weight = 0.05\n"
        "dr_friction = [0.5, 1.2]\n"
        "dr_torso_added_mass = [-0.5, 0.5]\n"
        "dr_push_velocity_scale = 0.4\n"
        "dr_push_interval_seconds = [3.0, 6.0]\n",
        encoding="utf-8",
    )
    tuned = parse(warm_start_toml)
    assert tuned.warm_start == baseline.output_dir / "checkpoint_250000.pt"
    assert not tuned.warm_start_progress
    assert tuned.iterations == 40000
    assert tuned.model_warmup_iterations == 500
    assert tuned.learning_rate == 1e-4
    dr = domain_randomization(tuned)
    assert dr.friction == (0.5, 1.2)
    assert dr.torso_added_mass == (-0.5, 0.5)
    assert dr.push_interval_seconds == (3.0, 6.0)
    assert dr.push_velocity == tuple((0.4 * low, 0.4 * high) for low, high in VELOCITY_RANGE)
    assert (sample_push(dr, 10, "cpu").abs() <= torch.tensor(dr.push_velocity)[:, 1]).all()
    assert reward_tuning(tuned) == RewardTuningCfg(
        smooth_weight=0.035,
        position_std=0.11,
        leg_joint_weight=0.05,
        arm_joint_weight=0.08,
    )


def test_reward_tuning_reweights_terms_and_limits_leg_penalty_to_twelve_joints():
    robot = Q1Robot(XML, reward_scaling="q1_scaled")
    legs = [
        7 + index
        for index, name in enumerate(robot.joint_names)
        if "hip" in name or "knee" in name or "ankle" in name
    ]
    assert len(legs) == 12
    state = torch.zeros(1, robot.state_dim)
    state[:, :29] = torch.from_numpy(robot.model.qpos0)
    visually_shifted = state.clone()
    visually_shifted[:, 0] += 0.1
    action = torch.full((1, 22), 0.1)
    target = state.clone()
    target[:, legs] += 0.2
    target[:, 7 + robot.joint_names.index("left_shoulder_pitch_joint")] += 0.4

    def score(next_state, tuning=RewardTuningCfg()):
        return tuned_reward(robot, state, next_state, target, action, 0.02, tuning=tuning)

    expected_improvement = 0.02 * (0.1 - 0.035) * (29 / 22) * float(action.square().sum())
    assert float(score(state, RewardTuningCfg(smooth_weight=0.035)) - score(state)) == (
        pytest.approx(expected_improvement, abs=1e-8)
    )
    assert score(visually_shifted, RewardTuningCfg(position_std=0.11)) < score(visually_shifted)
    assert float(score(state) - score(state, RewardTuningCfg(leg_joint_weight=0.05))) == (
        pytest.approx(0.02 * 0.05 * 0.2**2, abs=1e-8)
    )
    assert torch.equal(score(state), robot.reward(state, state, target, action, 0.02))


def test_legacy_flat_checkpoint_evaluates_and_warm_starts(tmp_path, legacy_checkpoint, monkeypatch):
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    report = evaluate(EvalCfg(legacy_checkpoint, tmp_path / "evaluation.json"))
    assert report["motions"] == 1
    assert report["results"][0]["evaluated_steps"] > 0

    source = load_warm_start(legacy_checkpoint)
    robot = Q1Robot(XML, modeled_action_delay=True)
    model, actor = _networks(robot)
    identity = _physical_identity(robot)
    termination = {name: tensor.clone() for name, tensor in model.termination.state_dict().items()}
    assert restore_warm_start(source, identity, model, actor, action_scale=0.5, use_tn=True) == []
    assert all(
        torch.equal(tensor, source["actor"][name]) for name, tensor in actor.state_dict().items()
    )
    assert all(
        torch.equal(tensor, source["model"][f"dynamics.{name}"])
        for name, tensor in model.dynamics.state_dict().items()
    )
    assert all(
        torch.equal(tensor, termination[name])
        for name, tensor in model.termination.state_dict().items()
    )
    for key in ("kp", "kd"):
        with pytest.raises(ValueError, match=key):
            restore_warm_start(
                source, identity | {key: []}, model, actor, action_scale=0.5, use_tn=True
            )
    with pytest.raises(ValueError, match="action scale"):
        restore_warm_start(source, identity, model, actor, action_scale=0.4, use_tn=True)
    with pytest.raises(ValueError, match="torque-speed"):
        restore_warm_start(source, identity, model, actor, action_scale=0.5, use_tn=False)


def test_running_silu_warm_start_restores_all_actor_and_model_statistics():
    robot = Q1Robot(XML, modeled_action_delay=True)
    model, actor = _networks(robot, "running_silu")
    saved_model, saved_actor = _networks(robot, "running_silu")
    identity = _physical_identity(robot, "running_silu")
    normalizers = (
        ("actor.obs_norm", actor.obs_norm, saved_actor.obs_norm),
        ("actor.goal_norm", actor.goal_norm, saved_actor.goal_norm),
        ("model.input_norm", model.input_norm, saved_model.input_norm),
        ("model.output_norm", model.output_norm, saved_model.output_norm),
    )
    for index, (_, _, norm) in enumerate(normalizers):
        norm.mean.fill_(index + 0.1)
        norm.var.fill_(index + 0.2)
        norm.count.fill_(index + 10)
    source = {
        "identity": identity,
        "config": {"action_scale": 0.5, "use_tn": True},
        "model": saved_model.state_dict(),
        "actor": saved_actor.state_dict(),
    }
    copied = restore_warm_start(source, identity, model, actor, action_scale=0.5, use_tn=True)
    assert copied == [name for name, _, _ in normalizers]
    for _, current, saved in normalizers:
        assert current.mean.equal(saved.mean)
        assert current.var.equal(saved.var)
        assert current.count.equal(saved.count)
    source["actor"].pop("obs_norm.mean")
    with pytest.raises(ValueError, match=r"RunningNorm statistic: actor\.obs_norm\.mean"):
        restore_warm_start(source, identity, model, actor, action_scale=0.5, use_tn=True)


def test_progress_warm_start_updates_after_relative_warmup_even_if_resumed(
    tmp_path, capsys, legacy_checkpoint
):
    cfg = TrainCfg(
        XML,
        tmp_path / "warm",
        motion_dir=tmp_path,
        device="cpu",
        motion_storage="device",
        small_networks=True,
        num_envs=2,
        model_batches=1,
        model_batch_size=2,
        policy_batch_size=2,
        critic_epochs=1,
        critic_minibatches=1,
        horizon=2,
        iterations=START + 1,
        replay_steps=128,
        model_warmup_iterations=2,
        learning_rate=1e-4,
        warm_start=legacy_checkpoint,
        warm_start_progress=True,
        physics_timestep=0.002,
        q1_reward_scaling=True,
        network_activation="silu",
        dynamics_representation="heading",
        modeled_action_delay=True,
        dr_friction=(0.8, 0.8),
        dr_torso_added_mass=(0.1, 0.1),
        dr_push_velocity_scale=0.4,
        dr_push_interval_seconds=(3.0, 3.0),
        reward_smooth_weight=0.035,
        reward_position_std=0.11,
        reward_leg_joint_weight=0.05,
    )
    checkpoint_path = train(cfg)

    def startup():
        return next(
            json.loads(line)
            for line in capsys.readouterr().out.splitlines()
            if line.startswith('{"robot"')
        )

    first_startup = startup()
    first_rate = cfg.learning_rate * (0.03 + 0.97 * (1 + math.cos(math.pi * 0.6)) / 2)
    assert first_startup["start_iteration"] == START
    assert first_startup["first_iteration_learning_rate"] == pytest.approx(first_rate)
    assert first_startup["first_policy_update_iteration"] is None
    warm = torch.load(checkpoint_path, weights_only=True)
    assert warm["iteration"] == START + 1
    assert warm["global_env_steps"] > 123456
    for name in ("model", "actor", "critic"):
        assert warm[f"{name}_optimizer"]["param_groups"][0]["lr"] == pytest.approx(first_rate)
    assert warm["actor_optimizer"]["state"] == {}
    assert warm["identity"]["randomization"]["friction"] == (0.8, 0.8)
    assert warm["identity"]["reward_tuning"]["position_std"] == 0.11

    resumed = replace(
        cfg,
        output_dir=tmp_path / "resumed",
        resume=checkpoint_path,
        warm_start=None,
        warm_start_progress=False,
        iterations=START + 3,
    )
    result = train(resumed)
    second_startup = startup()
    assert second_startup["start_iteration"] == START + 1
    assert second_startup["first_policy_update_iteration"] == START + 3
    metrics = [
        json.loads(line) for line in (resumed.output_dir / "metrics.jsonl").read_text().splitlines()
    ]
    assert [row["actor_update"] for row in metrics] == [0.0, 1.0]
    assert torch.load(result, weights_only=True)["actor_optimizer"]["state"]
