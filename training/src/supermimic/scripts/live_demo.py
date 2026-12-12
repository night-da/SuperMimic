"""Export matched MuJoCo, world-model and goal trajectories for the web demo."""

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, TypedDict

import numpy as np
import torch

from supermimic.data.motion_library import Q1Motions
from supermimic.envs.simulator import Q1Simulator
from supermimic.models import goal_features
from supermimic.runners.inference import load_checkpoint_bundle
from supermimic.utils.project_paths import checkpoint_motion_paths


class LiveDemoResult(TypedDict):
    motion: str
    frames: int
    failed: bool
    output: str
    world_model_mean_joint_rmse: float
    world_model_max_root_error: float


@dataclass(frozen=True)
class LiveDemoCfg:
    checkpoint: Path
    """A checkpoint written by supermimic train."""

    output: Path
    """Destination NPZ containing the three synchronized trajectories."""

    motion: Path | None = None
    """Motion to track; defaults to one of the checkpoint's training motions."""

    motion_index: int = 0
    """Checkpoint motion index used when --motion is absent."""

    device: str = "cpu"
    """Torch device used for actor and world-model inference."""

    max_steps: int | None = None
    """Optional prefix length for a quick export."""

    action_noise: float = 0.0
    """Gaussian action noise applied identically to the MuJoCo policy rollout."""

    seed: int = 0
    """Noise seed."""

    prediction_mode: Literal["closed_loop", "same_action"] = "closed_loop"
    """Closed-loop imagination or dynamics-only comparison with identical actions."""


@torch.no_grad()
def export_live_demo(cfg: LiveDemoCfg) -> LiveDemoResult:
    if cfg.motion_index < 0:
        raise ValueError("Motion index must be nonnegative")
    if cfg.max_steps is not None and cfg.max_steps < 1:
        raise ValueError("max_steps must be positive")
    if cfg.action_noise < 0:
        raise ValueError("action_noise cannot be negative")
    if cfg.output.exists():
        raise FileExistsError(f"{cfg.output} exists; choose a new destination")

    bundle = load_checkpoint_bundle(cfg.checkpoint, device=cfg.device, load_world_model=True)
    config, identity, robot = bundle.config, bundle.identity, bundle.robot
    actor, model = bundle.actor, bundle.model
    assert actor is not None and model is not None

    if cfg.motion is not None:
        motion_path = cfg.motion
    else:
        trained = identity["motion_paths"]
        if cfg.motion_index >= len(trained):
            raise ValueError(f"Checkpoint holds {len(trained)} motions; index is lower")
        motion_path = checkpoint_motion_paths([trained[cfg.motion_index]])[0]

    motions = Q1Motions(robot, [motion_path])
    motion = motions.load(0).to(cfg.device)
    simulator = Q1Simulator(
        robot,
        1,
        cfg.device,
        config["action_scale"],
        use_tn=config.get("use_tn", False),
        physics_timestep=config.get("physics_timestep"),
    )
    ids = torch.tensor([0], device=cfg.device)
    simulator.reset(ids, motion[:1], randomize=False)

    actual_state = simulator.state()
    world_state = actual_state.clone()
    actual_obs = robot.observation(actual_state, simulator.context)
    actual_history = actual_obs[:, None].expand(-1, 10, -1).clone()
    world_history = actual_history.clone()
    world_context = simulator.context.clone()
    generator = torch.Generator(device=cfg.device).manual_seed(cfg.seed)

    actual_qpos: list[np.ndarray] = []
    world_qpos: list[np.ndarray] = []
    goal_qpos: list[np.ndarray] = []
    actions: list[np.ndarray] = []
    world_actions: list[np.ndarray] = []
    terminations: list[float] = []
    failed = False
    steps = len(motion) - 1
    if cfg.max_steps is not None:
        steps = min(steps, cfg.max_steps)

    for frame in range(steps):
        offsets = torch.arange(frame + 1, frame + 11, device=cfg.device).clamp(max=len(motion) - 1)
        references = motion[offsets][None]
        goal = goal_features(robot, references)
        action = actor(actual_history, goal)
        if cfg.action_noise:
            action = action + cfg.action_noise * torch.randn(
                action.shape,
                generator=generator,
                device=action.device,
                dtype=action.dtype,
            )

        actual_state = simulator.step(action)
        if cfg.prediction_mode == "same_action":
            world_action = action
        else:
            world_action = actor(world_history, goal)
        world_state = model(world_state, world_action, world_context)
        world_context = model.advance_context(world_context, world_action)

        actual_qpos.append(actual_state[0, :29].cpu().numpy())
        world_qpos.append(world_state[0, :29].cpu().numpy())
        goal_qpos.append(references[0, 0, :29].cpu().numpy())
        actions.append(action[0].cpu().numpy())
        world_actions.append(world_action[0].cpu().numpy())
        terminations.append(
            float(model.termination_logits(robot, world_state, references[:, 0]).sigmoid())
        )

        failed = failed or bool(robot.terminated(actual_state, references[:, 0]).item())
        actual_obs = robot.observation(actual_state, simulator.context)
        actual_history = torch.cat((actual_history[:, 1:], actual_obs[:, None]), dim=1)
        world_obs = robot.observation(world_state, world_context)
        world_history = torch.cat((world_history[:, 1:], world_obs[:, None]), dim=1)

    actual = np.stack(actual_qpos).astype(np.float32)
    world = np.stack(world_qpos).astype(np.float32)
    goal_array = np.stack(goal_qpos).astype(np.float32)
    joint_rmse = np.sqrt(np.mean((world[:, 7:29] - actual[:, 7:29]) ** 2, axis=1))
    root_error = np.linalg.norm(world[:, :3] - actual[:, :3], axis=1)

    cfg.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        cfg.output,
        schema_version=np.int32(1),
        source="supermimic_q1_world_model",
        prediction_mode=cfg.prediction_mode,
        checkpoint=str(cfg.checkpoint),
        motion=str(motion_path),
        robot_name="q1_v3",
        root_quat_order="wxyz",
        fps=np.float64(1 / motions.dt),
        robot_joint_names=np.array(robot.joint_names),
        qpos=actual,
        world_model_qpos=world,
        reference_qpos=goal_array,
        actions=np.stack(actions).astype(np.float32),
        world_model_actions=np.stack(world_actions).astype(np.float32),
        world_model_termination=np.asarray(terminations, dtype=np.float32),
    )
    result: LiveDemoResult = {
        "motion": motion_path.name,
        "frames": len(actual),
        "failed": failed,
        "output": str(cfg.output.resolve()),
        "world_model_mean_joint_rmse": float(joint_rmse.mean()),
        "world_model_max_root_error": float(root_error.max()),
    }
    print(json.dumps(result), flush=True)
    return result


def main() -> None:
    import tyro

    export_live_demo(tyro.cli(LiveDemoCfg))


if __name__ == "__main__":
    main()
