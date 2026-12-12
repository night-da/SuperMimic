"""Convert Q1 rollout NPZ files into small browser-readable kinematics bundles."""

import argparse
import json
import re
import shutil
import tempfile
from pathlib import Path

import mujoco
import numpy as np

DEFAULT_OUTPUT_DIR = Path(__file__).resolve().parents[1] / "data"


def load_model_portable(path: Path) -> mujoco.MjModel:
    """Load MJCF even when MuJoCo on Windows cannot open a Unicode path."""
    resolved = path.resolve()
    try:
        return mujoco.MjModel.from_xml_path(str(resolved))
    except ValueError as error:
        if "Error opening file" not in str(error):
            raise
    with tempfile.TemporaryDirectory(prefix="q1_mjcf_") as directory:
        root = Path(directory)
        copied_xml = root / "xml" / resolved.name
        copied_xml.parent.mkdir(parents=True)
        shutil.copy2(resolved, copied_xml)
        mesh_source = resolved.parent.parent / "meshes"
        if mesh_source.is_dir():
            shutil.copytree(mesh_source, root / "meshes")
        return mujoco.MjModel.from_xml_path(str(copied_xml))


def compact_name(path: Path) -> str:
    name = path.stem
    return re.sub(r"^(?:rollout|live_demo)_(?:[1-9]\d{3,6}_)?", "", name, count=1)


def body_frames(model: mujoco.MjModel, qpos: np.ndarray) -> list[list[list[float]]]:
    """Return body transforms as [x, y, z, qx, qy, qz, qw]."""
    if qpos.ndim != 2 or qpos.shape[1] != model.nq:
        raise ValueError(f"Expected qpos [frames, {model.nq}], got {qpos.shape}")
    data = mujoco.MjData(model)
    result: list[list[list[float]]] = []
    for pose in qpos:
        data.qpos[:] = pose
        mujoco.mj_forward(model, data)
        positions = data.xpos[1:]

        quaternions = data.xquat[1:][:, [1, 2, 3, 0]]
        transforms = np.concatenate((positions, quaternions), axis=1)
        result.append(np.round(transforms, 5).tolist())
    return result


def convert_one(model: mujoco.MjModel, source: Path, destination: Path) -> dict:
    with np.load(source, allow_pickle=False) as archive:
        keys = set(archive.files)
        if "qpos" not in keys or "reference_qpos" not in keys:
            raise ValueError(f"{source}: qpos and reference_qpos are required")
        sim = np.asarray(archive["qpos"], dtype=np.float64)
        goal = np.asarray(archive["reference_qpos"], dtype=np.float64)
        world = (
            np.asarray(archive["world_model_qpos"], dtype=np.float64)
            if "world_model_qpos" in keys
            else None
        )
        fps = float(archive["fps"]) if "fps" in keys else 50.0

    count = min(len(sim), len(goal), len(world) if world is not None else len(sim))
    if count < 1:
        raise ValueError(f"{source}: no frames")
    frames = {
        "sim": body_frames(model, sim[:count]),
        "goal": body_frames(model, goal[:count]),
        "world": body_frames(model, world[:count]) if world is not None else None,
    }
    body_names = [model.body(i).name for i in range(1, model.nbody)]
    parents = [int(model.body_parentid[i]) - 1 for i in range(1, model.nbody)]
    payload = {
        "schema_version": 2,
        "source": source.name,
        "fps": fps,
        "frame_count": count,
        "has_world_model": world is not None,
        "bodies": body_names,
        "parents": parents,
        "frames": frames,
    }
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(
        json.dumps(payload, ensure_ascii=False, separators=(",", ":")), encoding="utf-8"
    )
    return payload


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--robot-xml", type=Path, required=True)
    parser.add_argument("--input-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    args = parser.parse_args()

    model = load_model_portable(args.robot_xml)
    sources = sorted(args.input_dir.glob("*.npz"))
    if not sources:
        raise FileNotFoundError(f"No NPZ files in {args.input_dir}")

    motions = []
    for source in sources:
        key = compact_name(source)
        category, label = "Motions", key.replace("_", " ").strip().title()
        filename = f"{key}.json"
        payload = convert_one(model, source, args.output_dir / filename)
        motions.append(
            {
                "category": category,
                "name": label,
                "file": filename,
                "frames": payload["frame_count"],
                "has_world_model": payload["has_world_model"],
            }
        )

    (args.output_dir / "index.json").write_text(
        json.dumps({"schema_version": 2, "motions": motions}, indent=2),
        encoding="utf-8",
    )
    print(
        json.dumps(
            {
                "motions": len(motions),
                "with_world_model": sum(m["has_world_model"] for m in motions),
                "output": str(args.output_dir.resolve()),
            },
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
