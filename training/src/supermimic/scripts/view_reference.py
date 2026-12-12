"""Play a raw SuperMimic Q1 reference motion without a trained checkpoint."""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import mujoco
import mujoco.viewer
import numpy as np
import numpy.typing as npt


def load_reference(
    path: Path, model_joint_names: tuple[str, ...]
) -> tuple[npt.NDArray[np.float64], float]:
    """Load and reorder one named Q1 NPZ to the supplied MuJoCo model."""
    with np.load(path, allow_pickle=False) as data:
        required = {"qpos", "fps", "robot_joint_names", "root_quat_order"}
        missing = required - set(data.files)
        if missing:
            raise ValueError(f"{path}: missing fields {sorted(missing)}")
        if str(data["root_quat_order"].item()) != "wxyz":
            raise ValueError(f"{path}: expected WXYZ root quaternions")
        names = tuple(str(name) for name in data["robot_joint_names"].tolist())
        if len(names) != 22 or set(names) != set(model_joint_names):
            raise ValueError(f"{path}: joint names differ from the Q1 XML")
        raw = np.asarray(data["qpos"], dtype=np.float64)
        fps = float(data["fps"].item())
    if raw.ndim != 2 or raw.shape[1] != 29 or len(raw) < 2:
        raise ValueError(f"{path}: expected at least two qpos frames with 29 columns")
    if not np.isfinite(raw).all() or not np.isfinite(fps) or fps <= 0:
        raise ValueError(f"{path}: motion values and fps must be finite and valid")
    norms = np.linalg.norm(raw[:, 3:7], axis=1)
    if np.any(np.abs(norms - 1) > 0.01):
        raise ValueError(f"{path}: root quaternions are not unit length")
    order = [names.index(name) for name in model_joint_names]
    qpos = np.concatenate((raw[:, :7], raw[:, 7:][:, order]), axis=1)
    qpos[:, 3:7] /= np.linalg.norm(qpos[:, 3:7], axis=1, keepdims=True)
    return qpos, fps


def view_reference(robot_xml: Path, motion: Path, speed: float = 1.0, loops: int = 1) -> None:
    if speed <= 0 or loops < 1:
        raise ValueError("speed must be positive and loops at least one")
    model = mujoco.MjModel.from_xml_path(str(robot_xml.resolve()))
    if (model.nq, model.nv, model.nu) != (29, 28, 22):
        raise ValueError("Expected a free-base Q1 model with 22 actuators")
    names = tuple(model.joint(index).name for index in range(1, 23))
    qpos, fps = load_reference(motion, names)
    data = mujoco.MjData(model)
    period = 1.0 / (fps * speed)
    pelvis = model.body("pelvis").id

    with mujoco.viewer.launch_passive(model, data) as viewer:
        viewer.cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING
        viewer.cam.trackbodyid = pelvis
        viewer.cam.distance = 2.2
        viewer.cam.azimuth = 135
        viewer.cam.elevation = -15
        for _ in range(loops):
            for pose in qpos:
                if not viewer.is_running():
                    return
                started = time.perf_counter()
                data.qpos[:] = pose
                mujoco.mj_forward(model, data)
                viewer.sync()
                remaining = period - (time.perf_counter() - started)
                if remaining > 0:
                    time.sleep(remaining)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--robot-xml", type=Path, required=True)
    parser.add_argument("--motion", type=Path, required=True)
    parser.add_argument("--speed", type=float, default=1.0)
    parser.add_argument("--loops", type=int, default=1)
    args = parser.parse_args()
    view_reference(args.robot_xml, args.motion, args.speed, args.loops)


if __name__ == "__main__":
    main()
