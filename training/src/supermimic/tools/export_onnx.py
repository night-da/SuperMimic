"""Offline ONNX exporter for SuperMimic-Q1 MotionPolicy with metadata and numerical parity verification."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Literal

import numpy as np
import torch
from torch import Tensor, nn

from supermimic.envs.robot import Q1Robot
from supermimic.models import MotionPolicy, goal_features
from supermimic.runners.inference import load_checkpoint_bundle, strip_compile_prefix
from supermimic.utils.project_paths import display_path

InputMode = Literal["references", "goal"]
_strip_compile_prefix = strip_compile_prefix


def _exclude_robot_metadata(
    _module: nn.Module,
    state_dict: dict[str, Any],
    prefix: str,
    _metadata: dict[str, Any],
) -> None:
    """Keep checkpoint-only robot metadata outside the traced tensor state."""
    state_dict.pop(f"{prefix}robot._extra_state", None)


class _ReferencesPolicyWrapper(nn.Module):
    def __init__(self, robot: Q1Robot, actor: MotionPolicy):
        super().__init__()
        self.robot = robot
        self.actor = actor
        self.register_state_dict_post_hook(_exclude_robot_metadata)

    def forward(self, history: Tensor, references: Tensor) -> Tensor:
        return self.actor(history, goal_features(self.robot, references))


class _GoalPolicyWrapper(nn.Module):
    def __init__(self, actor: MotionPolicy):
        super().__init__()
        self.actor = actor

    def forward(self, history: Tensor, goal: Tensor) -> Tensor:
        return self.actor(history, goal)


def _attach_onnx_metadata(onnx_path: Path, meta: dict[str, Any]) -> bool:
    try:
        import onnx
    except ImportError:
        return False
    model = onnx.load(str(onnx_path))
    existing = {p.key: p for p in model.metadata_props}
    for key, val in meta.items():
        text = val if isinstance(val, str) else json.dumps(val, ensure_ascii=False)
        if key in existing:
            existing[key].value = text
        else:
            entry = model.metadata_props.add()
            entry.key = key
            entry.value = text
    onnx.save(model, str(onnx_path))
    return True


def _verify_with_onnxruntime(
    onnx_path: Path,
    wrapper: nn.Module,
    sample_inputs: tuple[Tensor, Tensor],
    input_names: list[str],
    tol: float,
) -> dict[str, Any]:
    try:
        import onnxruntime as ort
    except ImportError:
        return {"verified": False, "status": "onnxruntime_not_installed"}

    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    feed = {
        input_names[0]: sample_inputs[0].detach().cpu().numpy().astype(np.float32),
        input_names[1]: sample_inputs[1].detach().cpu().numpy().astype(np.float32),
    }
    ort_out = sess.run(None, feed)[0]
    with torch.no_grad():
        pt_out = wrapper(*sample_inputs).detach().cpu().numpy().astype(np.float32)

    max_abs = float(np.max(np.abs(ort_out - pt_out)))
    mean_abs = float(np.mean(np.abs(ort_out - pt_out)))
    if max_abs > tol:
        raise ValueError(
            f"ONNX numerical parity failed: max_abs_diff={max_abs:.3e} > tol={tol:.3e}"
        )
    return {
        "verified": True,
        "status": "passed",
        "max_abs_diff": max_abs,
        "mean_abs_diff": mean_abs,
        "tolerance": tol,
    }


def export_checkpoint_to_onnx(
    checkpoint_path: Path,
    output_onnx: Path,
    *,
    input_mode: InputMode = "references",
    opset: int = 17,
    dynamic_batch: bool = False,
    parity_tol: float = 1e-4,
    robot_xml_override: Path | None = None,
) -> dict[str, Any]:
    bundle = load_checkpoint_bundle(
        checkpoint_path,
        device="cpu",
        robot_xml_override=robot_xml_override,
        fp32_actor=True,
    )
    checkpoint, config, identity = bundle.checkpoint, bundle.config, bundle.identity
    robot, actor = bundle.robot, bundle.actor
    assert actor is not None

    torch.manual_seed(0)
    history = torch.randn(1, 10, robot.obs_dim, dtype=torch.float32)

    if input_mode == "references":
        wrapper: nn.Module = _ReferencesPolicyWrapper(robot, actor).eval()
        refs = torch.randn(1, 10, robot.physical_dim, dtype=torch.float32)
        refs[..., 3:7] = refs[..., 3:7] / refs[..., 3:7].norm(dim=-1, keepdim=True).clamp_min(1e-6)
        second_input = refs
        input_names = ["history", "references"]
        second_shape = [1, 10, robot.physical_dim]
    else:
        wrapper = _GoalPolicyWrapper(actor).eval()
        second_input = torch.randn(1, 10 * robot.physical_dim, dtype=torch.float32)
        input_names = ["history", "goal"]
        second_shape = [1, 10 * robot.physical_dim]

    output_names = ["action"]
    dynamic_axes = (
        {
            input_names[0]: {0: "batch"},
            input_names[1]: {0: "batch"},
            "action": {0: "batch"},
        }
        if dynamic_batch
        else None
    )

    output_onnx.parent.mkdir(parents=True, exist_ok=True)
    export_kwargs: dict[str, Any] = {
        "input_names": input_names,
        "output_names": output_names,
        "opset_version": opset,
        "do_constant_folding": True,
        "dynamic_axes": dynamic_axes,
    }
    try:
        torch.onnx.export(
            wrapper,
            (history, second_input),
            str(output_onnx),
            dynamo=False,
            **export_kwargs,
        )
    except TypeError:
        torch.onnx.export(wrapper, (history, second_input), str(output_onnx), **export_kwargs)

    meta: dict[str, Any] = {
        "format": "q1_policy_onnx_v1",
        "source_checkpoint": display_path(checkpoint_path, output_onnx.parent),
        "iteration": int(checkpoint.get("iteration", -1)),
        "robot": "q1_v3",
        "asset_sha256": robot.asset_sha256,
        "control_fps": 50.0,
        "physics_timestep": float(config.get("physics_timestep", 0.002)),
        "action_scale": float(config["action_scale"]),
        "history_len": 10,
        "lookahead_len": 10,
        "obs_dim": int(robot.obs_dim),
        "physical_dim": int(robot.physical_dim),
        "action_dim": len(robot.joint_names),
        "input_mode": input_mode,
        "input_spec": {
            input_names[0]: {"shape": [1, 10, robot.obs_dim], "dtype": "float32"},
            input_names[1]: {"shape": second_shape, "dtype": "float32"},
        },
        "output_spec": {
            "action": {"shape": [1, len(robot.joint_names)], "dtype": "float32"},
            "target_q_formula": "default_q + action * action_scale",
        },
        "joint_names": list(robot.joint_names),
        "default_q": [round(float(x), 6) for x in robot.default_q.tolist()],
        "joint_limits": [
            [round(float(lo), 6), round(float(hi), 6)] for lo, hi in robot.joint_limits.tolist()
        ],
        "obs_scale": [round(float(x), 6) for x in actor.obs_scale.tolist()],
        "network_profile": str(config.get("network_profile", "legacy")),
        "network_activation": str(config.get("network_activation", "elu")),
        "actor_hidden": list(identity["actor_hidden"]),
        "modeled_action_delay": bool(config.get("modeled_action_delay", False)),
    }

    embedded = _attach_onnx_metadata(output_onnx, meta)
    parity = _verify_with_onnxruntime(
        output_onnx, wrapper, (history, second_input), input_names, parity_tol
    )
    meta["onnx_metadata_embedded"] = embedded
    meta["parity_check"] = parity

    meta_path = output_onnx.with_suffix(".meta.json")
    meta_path.write_text(json.dumps(meta, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return meta


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Export a SuperMimic-Q1 checkpoint actor to deployment ONNX with metadata & parity check."
    )
    p.add_argument("--checkpoint", type=Path, required=True, help="Path to checkpoint_*.pt.")
    p.add_argument("--output", type=Path, required=True, help="Output .onnx path.")
    p.add_argument(
        "--input-mode",
        choices=("references", "goal"),
        default="references",
        help="references: embed goal_features() in ONNX (1,10,57); goal: precomputed (1,570).",
    )
    p.add_argument("--opset", type=int, default=17, help="ONNX opset version.")
    p.add_argument("--dynamic-batch", action="store_true", help="Allow dynamic batch dimension.")
    p.add_argument(
        "--parity-tol",
        type=float,
        default=1e-4,
        help="Max allowed abs diff vs PyTorch.",
    )
    p.add_argument("--robot-xml", type=Path, default=None, help="Optional explicit Q1 XML path.")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    meta = export_checkpoint_to_onnx(
        args.checkpoint,
        args.output,
        input_mode=args.input_mode,
        opset=args.opset,
        dynamic_batch=args.dynamic_batch,
        parity_tol=args.parity_tol,
        robot_xml_override=args.robot_xml,
    )
    print(json.dumps({"onnx": str(args.output), "parity": meta["parity_check"]}, indent=2))


if __name__ == "__main__":
    main()
