"""Unified checkpoint loading for evaluation, playback, diagnostics, and export."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import mujoco
import torch
from torch import Tensor

from supermimic.envs.robot import Q1Robot
from supermimic.models import MotionPolicy, WorldModel
from supermimic.utils.project_paths import checkpoint_robot_xml


def strip_compile_prefix(state_dict: Mapping[str, Tensor]) -> dict[str, Tensor]:
    """Normalize torch.compile state dict keys by removing leading '_orig_mod.'."""
    return {
        (key[10:] if key.startswith("_orig_mod.") else key): value
        for key, value in state_dict.items()
    }


def network_options(checkpoint: Mapping[str, Any]) -> tuple[str, str, str]:
    """Resolve (activation, representation, network_profile) across checkpoint versions."""
    config, identity = checkpoint["config"], checkpoint["identity"]
    architecture = identity.get("network_architecture", {})
    activation = str(architecture.get("activation", config.get("network_activation", "elu")))
    representation = str(
        architecture.get("representation", config.get("dynamics_representation", "legacy"))
    )
    profile = str(architecture.get("network_profile", config.get("network_profile", "legacy")))
    return activation, representation, profile


@dataclass(frozen=True)
class CheckpointBundle:
    checkpoint: dict[str, Any]
    config: dict[str, Any]
    identity: dict[str, Any]
    xml_path: Path
    robot: Q1Robot
    actor: MotionPolicy | None = None
    model: WorldModel | None = None


def load_checkpoint_bundle(
    path: Path,
    *,
    device: str = "cpu",
    load_actor: bool = True,
    load_world_model: bool = False,
    robot_xml_override: Path | None = None,
    verify_full_identity: bool = False,
    fp32_actor: bool = False,
    checkpoint_data: dict[str, Any] | None = None,
) -> CheckpointBundle:
    """Load and validate a SuperMimic checkpoint into eval-ready Q1 modules."""
    checkpoint = (
        checkpoint_data
        if checkpoint_data is not None
        else torch.load(path, map_location=device, weights_only=True)
    )
    config, identity = checkpoint["config"], checkpoint["identity"]
    xml_path = robot_xml_override or checkpoint_robot_xml(config)

    robot = Q1Robot(
        xml_path,
        modeled_action_delay=bool(config.get("modeled_action_delay", False)),
    ).to(device)

    saved_mujoco = str(identity.get("software_versions", {}).get("mujoco", "unknown"))
    current_mujoco = str(mujoco.__version__)

    if verify_full_identity:
        if (
            robot.sha256 != identity["xml_sha256"]
            or robot.asset_sha256 != identity["asset_sha256"]
            or robot.joint_names != tuple(identity["joint_names"])
        ):
            raise ValueError(
                "Q1 XML/mesh/joint identity differs from the checkpoint "
                f"(saved mujoco={saved_mujoco}, current mujoco={current_mujoco})"
            )
        if (
            robot.physical_dim != 57
            or robot.state_dim != identity["state_dim"]
            or robot.obs_dim != identity["obs_dim"]
            or robot.context_dim != identity["context_dim"]
            or identity["control_dt"] != 0.02
        ):
            raise ValueError("Checkpoint does not describe the 50 Hz Q1 state interface")
    elif robot.asset_sha256 != identity["asset_sha256"]:
        raise ValueError(
            "Q1 XML/mesh identity differs from the training checkpoint "
            f"(saved mujoco={saved_mujoco}, current mujoco={current_mujoco})"
        )

    robot.load_state_dict(checkpoint["robot"])
    robot.eval()

    activation, representation, profile = network_options(checkpoint)

    actor: MotionPolicy | None = None
    if load_actor:
        actor = MotionPolicy(
            robot,
            tuple(identity["actor_hidden"]),
            activation=activation,
            network_profile=profile,
        ).to(device)
        actor.load_state_dict(strip_compile_prefix(checkpoint["actor"]))
        if fp32_actor:
            actor.mlp_precision = "fp32"
        actor.eval()

    model: WorldModel | None = None
    if load_world_model:
        model = WorldModel(
            robot,
            tuple(identity["model_hidden"]),
            activation=activation,
            representation=representation,
            network_profile=profile,
        ).to(device)
        model.load_state_dict(strip_compile_prefix(checkpoint["model"]))
        model.eval()

    return CheckpointBundle(
        checkpoint=checkpoint,
        config=config,
        identity=identity,
        xml_path=xml_path,
        robot=robot,
        actor=actor,
        model=model,
    )
