"""Read named Q1 qpos motions without importing a retargeting framework."""

import hashlib
import json
import os
import uuid
import zipfile
from pathlib import Path
from typing import Literal

import mujoco
import numpy as np
import torch
from filelock import FileLock
from torch import Tensor

from supermimic.envs.robot import Q1Robot, normalize_quat, quat_apply
from supermimic.robot_contract import require_robot_name
from supermimic.runners.reset_sampling import ReturnResetSampler

__all__ = ["Q1Motions", "ReturnResetSampler"]


class Q1Motions:
    """Physical Q1 states in shared CPU storage or a bounded device buffer."""

    def __init__(
        self,
        robot: Q1Robot,
        paths: list[Path],
        dt: float = 0.02,
        device: str = "cpu",
        memory_budget_gb: float = 8.0,
        storage: Literal["shared", "device", "device-fp16"] = "shared",
        cache_dir: Path | None = None,
    ):
        if not paths:
            raise ValueError("No Q1 motion files selected")
        if memory_budget_gb <= 0:
            raise ValueError("Allow a positive motion state budget")
        if storage not in ("shared", "device", "device-fp16"):
            raise ValueError("Motion storage must be shared or device")
        self.robot = robot
        self.paths = paths
        self.dt = dt
        self.device = device
        self.memory_budget_gb = memory_budget_gb
        self.storage = storage
        self.cache_dir = cache_dir or Path.home() / ".cache/supermimic/motions"
        self._states: Tensor | None = None

    def prepare(self) -> None:
        """Decode selected physical states once; pad previous actions on gather.

        Shared storage uses a locked CPU mmap file, reused by every rank. Device
        storage keeps the full selection on the requested device within its budget.
        Both validate the complete selection before creating a training run.
        """
        if self._states is not None:
            return
        lengths = self.lengths()
        frames = int(lengths.sum())
        needed = frames * self.robot.physical_dim * (2 if self.storage == "device-fp16" else 4)
        if self.storage != "shared" and needed > self.memory_budget_gb * 1024**3:
            raise ValueError(
                f"Decoding {len(self.paths)} clips ({frames} frames) needs "
                f"{needed / 1024**3:.2f} GiB of state, above the "
                f"{self.memory_budget_gb:g} GiB budget: select fewer motions or raise "
                f"the budget"
            )
        bounds = torch.cat((torch.zeros(1, dtype=torch.long), lengths.cumsum(0)))
        if self.storage == "shared":
            states = self._mapped_states(lengths, bounds)
            self.device = "cpu"
        elif self.storage == "device-fp16":
            source = self._mapped_states(lengths, bounds)
            states = torch.empty(
                frames, self.robot.physical_dim, device=self.device, dtype=torch.float16
            )
            for start in range(0, frames, 1_000_000):
                end = min(start + 1_000_000, frames)
                chunk = source[start:end].to(self.device, dtype=torch.float16)
                if not torch.isfinite(chunk).all():
                    raise ValueError("Reference states exceed finite FP16 storage range")
                states[start:end].copy_(chunk)
        else:
            states = torch.empty(frames, self.robot.physical_dim, device=self.device)
            for clip in range(len(self.paths)):
                physical = self._decode(clip)[:, : self.robot.physical_dim]
                states[bounds[clip] : bounds[clip + 1]] = physical.to(self.device)
        self._bounds = bounds
        self._starts = bounds[:-1].to(self.device)
        self._limits = (lengths - 1).to(self.device)
        self._states = states

    def _mapped_states(self, lengths: Tensor, bounds: Tensor) -> Tensor:
        """One atomic, locked CPU mapping shared by all processes on this node.

        All ranks keep the same global clip IDs and curriculum. The operating
        system shares reference pages; only gathered samples travel to each GPU.
        No rank stores the entire library in VRAM or repeats the frame decoding.
        """
        files = []
        for path in self.paths:
            stat = path.stat()
            files.append((str(path.resolve()), stat.st_size, stat.st_mtime_ns))
        signature = hashlib.sha256(
            json.dumps(
                [
                    "q1_physical_v1",
                    self.robot.asset_sha256,
                    self.dt,
                    files,
                    lengths.tolist(),
                ]
            ).encode()
        ).hexdigest()
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        path = self.cache_dir / f"{signature}.npy"
        with FileLock(self.cache_dir / f"{signature}.lock"):
            if not path.exists():
                temporary = path.with_name(f".{path.stem}.{uuid.uuid4().hex}.tmp.npy")
                output = None
                try:
                    print(
                        f"[motion-cache] decoding {len(self.paths)} clips, "
                        f"{int(lengths.sum())} frames into shared CPU storage",
                        flush=True,
                    )
                    try:
                        output = np.lib.format.open_memmap(
                            temporary,
                            mode="w+",
                            dtype=np.float32,
                            shape=(int(lengths.sum()), self.robot.physical_dim),
                        )
                        for clip in range(len(self.paths)):
                            if int(lengths[clip]) * self.robot.state_dim * 4 > (
                                self.memory_budget_gb * 1024**3
                            ):
                                raise ValueError(
                                    "One clip exceeds the motion decoding memory budget"
                                )
                            physical = self._decode(clip)[:, : self.robot.physical_dim]
                            output[int(bounds[clip]) : int(bounds[clip + 1])] = physical.numpy()
                            if (clip + 1) % 1000 == 0 or clip + 1 == len(self.paths):
                                print(
                                    f"[motion-cache] {clip + 1}/{len(self.paths)} clips",
                                    flush=True,
                                )
                        output.flush()
                    finally:
                        if output is not None:
                            output._mmap.close()
                    with temporary.open("rb+") as stream:
                        os.fsync(stream.fileno())
                    os.replace(temporary, path)
                finally:
                    temporary.unlink(missing_ok=True)
            mapped = np.load(path, mmap_mode="c", allow_pickle=False)
            if mapped.shape != (int(lengths.sum()), self.robot.physical_dim):
                raise ValueError(f"Invalid shared motion cache: {path}")
            if mapped.dtype != np.float32:
                raise ValueError(f"Invalid shared motion dtype: {path}")
        return torch.from_numpy(mapped)

    def _state_with_action(self, physical: Tensor) -> Tensor:
        if physical.dtype == torch.float16:
            physical = physical.float()
            rotation = physical[..., 3:7]
            rotation = rotation / rotation.norm(dim=-1, keepdim=True).clamp_min(1e-8)
            physical = torch.cat((physical[..., :3], rotation, physical[..., 7:]), -1)
        return torch.cat((physical, physical.new_zeros((*physical.shape[:-1], 22))), -1)

    def load(self, clip: int) -> Tensor:
        """One clip's state trajectory, with zero previous-action fields appended."""
        self.prepare()
        assert self._states is not None
        return self._state_with_action(self._states[self._bounds[clip] : self._bounds[clip + 1]])

    def _decode(self, clip: int) -> Tensor:
        path = self.paths[clip]
        with np.load(path, allow_pickle=False) as data:
            require_robot_name(data["robot_name"].item(), str(path))
            if str(data["root_quat_order"].item()) != "wxyz":
                raise ValueError(f"{path}: expected WXYZ root quaternions")
            if not np.isclose(float(data["fps"].item()), 1 / self.dt):
                raise ValueError(f"{path}: resample to {1 / self.dt:g} Hz before training")
            names = data["robot_joint_names"].tolist()
            if len(names) != 22 or set(names) != set(self.robot.joint_names):
                raise ValueError(f"{path}: Q1 joint names mismatch or duplicate")
            raw = data["qpos"].astype(np.float64)
        if raw.ndim != 2 or raw.shape[1] != 29 or len(raw) < 20:
            raise ValueError(f"{path}: expected at least 20 frames of 29-dimensional qpos")
        if not np.isfinite(raw).all():
            raise ValueError(f"{path}: nonfinite qpos")
        norms = np.linalg.norm(raw[:, 3:7], axis=-1)
        if np.any(np.abs(norms - 1) > 0.01):
            raise ValueError(f"{path}: root quaternion is not unit length")
        raw[:, 3:7] /= norms[:, None]
        qpos = np.concatenate(
            (raw[:, :7], raw[:, [7 + names.index(n) for n in self.robot.joint_names]]),
            axis=-1,
        )

        qvel = np.empty((len(qpos), 28), dtype=np.float64)
        for t in range(len(qpos)):
            lo, hi = max(0, t - 1), min(len(qpos) - 1, t + 1)
            mujoco.mj_differentiatePos(
                self.robot.model, qvel[t], (hi - lo) * self.dt, qpos[lo], qpos[hi]
            )
        s = torch.zeros(len(qpos), self.robot.state_dim)
        s[:, :29] = torch.from_numpy(qpos.astype(np.float32))
        s[:, 29:32] = torch.from_numpy(qvel[:, :3].astype(np.float32))
        s[:, 32:35] = quat_apply(
            normalize_quat(s[:, 3:7]), torch.from_numpy(qvel[:, 3:6].astype(np.float32))
        )
        s[:, 35:57] = torch.from_numpy(qvel[:, 6:].astype(np.float32))
        return s

    def sequence(self, clips: Tensor, frames: Tensor, offsets: Tensor) -> Tensor:
        """Gather reference sequences, clamping only after a clip's last frame."""
        self.prepare()
        assert self._states is not None
        caller = clips.device
        clips = clips.to(self.device)
        rows = frames.to(self.device)[:, None] + offsets.to(self.device)
        rows = rows.clamp(min=0).minimum(self._limits[clips][:, None])
        physical = self._states[self._starts[clips][:, None] + rows]
        return self._state_with_action(physical).to(caller)

    def lengths(self) -> Tensor:
        if not hasattr(self, "_lengths"):
            lengths = []
            for path in self.paths:
                with (
                    zipfile.ZipFile(path) as archive,
                    archive.open("qpos.npy") as stream,
                ):
                    version = np.lib.format.read_magic(stream)
                    if version == (1, 0):
                        shape, _, _ = np.lib.format.read_array_header_1_0(stream)
                    elif version == (2, 0):
                        shape, _, _ = np.lib.format.read_array_header_2_0(stream)
                    else:
                        raise ValueError(f"{path}: unsupported NPY header {version}")
                    if len(shape) != 2 or shape[1] != 29 or shape[0] < 20:
                        raise ValueError(f"{path}: invalid Q1 motion shape {shape}")
                    lengths.append(shape[0])
            self._lengths = torch.tensor(lengths)
        return self._lengths

    def remaining(self, clips: Tensor, frames: Tensor) -> Tensor:
        """Reference horizon on the storage device, without a GPU-to-CPU gather."""
        self.prepare()
        return (self._limits[clips.to(self.device)] - frames.to(self.device)).to(frames.device)
