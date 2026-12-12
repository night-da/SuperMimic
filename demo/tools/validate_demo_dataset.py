"""Validate the semantic and numerical integrity of a live-imagination bundle."""

import argparse
import json
from pathlib import Path

import numpy as np


def validate(path: Path) -> dict[str, float | int | str]:
    with np.load(path, allow_pickle=False) as archive:
        required = ("qpos", "world_model_qpos", "reference_qpos")
        missing = [name for name in required if name not in archive.files]
        if missing:
            raise ValueError(f"{path}: missing {', '.join(missing)}")
        actual, world, goal = (np.asarray(archive[name]) for name in required)
        fps = float(archive["fps"])
    if actual.shape != world.shape or actual.shape != goal.shape:
        raise ValueError(
            f"Trajectory shapes differ: sim={actual.shape}, world={world.shape}, goal={goal.shape}"
        )
    if actual.ndim != 2 or actual.shape[1] != 29 or len(actual) < 2:
        raise ValueError(f"Expected [frames, 29], got {actual.shape}")
    if not all(np.isfinite(array).all() for array in (actual, world, goal)):
        raise ValueError("Bundle contains NaN or infinity")
    if fps <= 0:
        raise ValueError("fps must be positive")

    quaternion_norms = np.linalg.norm(world[:, 3:7], axis=1)
    if np.max(np.abs(quaternion_norms - 1)) > 5e-3:
        raise ValueError("World-model root quaternions are not normalized")
    joint_rmse = np.sqrt(np.mean((world[:, 7:29] - actual[:, 7:29]) ** 2, axis=1))
    root_error = np.linalg.norm(world[:, :3] - actual[:, :3], axis=1)
    goal_joint_rmse = np.sqrt(np.mean((goal[:, 7:29] - actual[:, 7:29]) ** 2, axis=1))
    return {
        "file": str(path.resolve()),
        "frames": len(actual),
        "fps": fps,
        "duration_seconds": len(actual) / fps,
        "world_model_mean_joint_rmse": float(joint_rmse.mean()),
        "world_model_p95_joint_rmse": float(np.quantile(joint_rmse, 0.95)),
        "world_model_max_root_error": float(root_error.max()),
        "goal_mean_joint_rmse": float(goal_joint_rmse.mean()),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("paths", nargs="+", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    results = [validate(path) for path in args.paths]
    text = json.dumps(results, ensure_ascii=False, indent=2)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text + "\n", encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
