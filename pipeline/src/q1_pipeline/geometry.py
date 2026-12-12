"""Q1 model loading, kinematics and collision geometry."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import mujoco
import numpy as np
from numpy.typing import NDArray

from q1_pipeline import io_utils as _io_utils

counts_to_markdown = _io_utils.counts_to_markdown
display_path = _io_utils.display_path
file_sha256 = _io_utils.file_sha256
infer_content_name = _io_utils.infer_content_name

Array = NDArray[np.float64]
API = mujoco

REPO_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_COLLISION_XML_CANDIDATES = (Path("assets/q1_v3/xml/q1_v3_collision.xml"),)
DEFAULT_MC_XML_CANDIDATES = (Path("assets/q1_v3/xml/q1_v3_mc.xml"),)

FOOT_SUPPORT_BODIES = ("left_ankle_roll_link", "right_ankle_roll_link")
ALLOWED_NON_SUPPORT_GROUND_BODIES = ("left_ankle_pitch_link", "right_ankle_pitch_link")
ARM_BODY_TOKENS = ("shoulder", "elbow", "wrist")
ARM_JOINT_TOKENS = ("shoulder", "elbow")
HAND_BODIES = ("left_wrist_yaw_link", "right_wrist_yaw_link")
ELBOW_BODIES = ("left_elbow_link", "right_elbow_link")
SUPPORT_FOOT_HEIGHT_M = 0.020

Q1_CANONICAL_JOINTS = (
    "left_hip_pitch_joint",
    "left_hip_roll_joint",
    "left_hip_yaw_joint",
    "left_knee_joint",
    "left_ankle_pitch_joint",
    "left_ankle_roll_joint",
    "right_hip_pitch_joint",
    "right_hip_roll_joint",
    "right_hip_yaw_joint",
    "right_knee_joint",
    "right_ankle_pitch_joint",
    "right_ankle_roll_joint",
    "waist_roll_joint",
    "waist_yaw_joint",
    "left_shoulder_pitch_joint",
    "left_shoulder_roll_joint",
    "left_shoulder_yaw_joint",
    "left_elbow_joint",
    "right_shoulder_pitch_joint",
    "right_shoulder_roll_joint",
    "right_shoulder_yaw_joint",
    "right_elbow_joint",
)


@dataclass
class MotionArchive:
    path: Path
    qpos: Array
    fps: float
    joint_names: list[str]
    raw_payload: dict[str, Any]
    reordered: bool


class Q1ModelHelper:
    def __init__(self, xml_path: Path):
        self.xml_path = xml_path.resolve()
        self.xml_sha256 = file_sha256(self.xml_path)
        self.model = mujoco.MjModel.from_xml_path(str(self.xml_path))
        self.data = mujoco.MjData(self.model)
        m = self.model
        if m.nq < 29 or m.nv < 28:
            raise ValueError(
                f"Expected Q1 free-base + 22 DoF model (nq>=29, nv>=28), got nq={m.nq}, nv={m.nv}"
            )
        self.joint_names = [m.joint(j).name for j in range(1, m.njnt)]
        self.joint_qpos_adr = np.asarray(
            [int(m.joint(j).qposadr[0]) for j in range(1, m.njnt)], dtype=np.int32
        )
        self.joint_dof_adr = np.asarray(
            [int(m.joint(j).dofadr[0]) for j in range(1, m.njnt)], dtype=np.int32
        )
        self.joint_ranges = np.asarray(
            [m.joint(j).range.copy() for j in range(1, m.njnt)], dtype=np.float64
        )
        self.joint_limited = np.asarray(
            [bool(m.jnt_limited[j]) for j in range(1, m.njnt)], dtype=np.bool_
        )

        self.arm_joint_local_idx = np.asarray(
            [
                i
                for i, name in enumerate(self.joint_names)
                if any(tok in name for tok in ARM_JOINT_TOKENS)
            ],
            dtype=np.int32,
        )
        self.lower_joint_local_idx = np.asarray(
            [
                i
                for i in range(len(self.joint_names))
                if i not in set(self.arm_joint_local_idx.tolist())
            ],
            dtype=np.int32,
        )
        self.arm_qpos_idx = self.joint_qpos_adr[self.arm_joint_local_idx]
        self.arm_dof_idx = self.joint_dof_adr[self.arm_joint_local_idx]
        self.lower_qpos_idx = self.joint_qpos_adr[self.lower_joint_local_idx]
        self.arm_joint_names = [self.joint_names[i] for i in self.arm_joint_local_idx]

        self.arm_body_ids = {
            b for b in range(1, m.nbody) if any(tok in m.body(b).name for tok in ARM_BODY_TOKENS)
        }
        self.hand_body_ids = np.asarray(
            [
                int(m.body(name).id)
                for name in HAND_BODIES
                if mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, name) >= 0
            ],
            dtype=np.int32,
        )
        self.elbow_body_ids = np.asarray(
            [
                int(m.body(name).id)
                for name in ELBOW_BODIES
                if mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, name) >= 0
            ],
            dtype=np.int32,
        )
        self.foot_support_body_ids = {
            int(m.body(name).id)
            for name in FOOT_SUPPORT_BODIES
            if mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, name) >= 0
        }
        self.allowed_non_support_body_ids = {
            int(m.body(name).id)
            for name in ALLOWED_NON_SUPPORT_GROUND_BODIES
            if mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, name) >= 0
        }
        self.allowed_ground_body_ids = (
            self.foot_support_body_ids | self.allowed_non_support_body_ids
        )
        self.torso_body_id = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "torso_link")
        if self.torso_body_id < 0:
            self.torso_body_id = 1
        self.left_foot_body_id = mujoco.mj_name2id(
            m, mujoco.mjtObj.mjOBJ_BODY, "left_ankle_roll_link"
        )
        self.right_foot_body_id = mujoco.mj_name2id(
            m, mujoco.mjtObj.mjOBJ_BODY, "right_ankle_roll_link"
        )

        self.geoms = np.asarray(
            [
                g
                for g in range(m.ngeom)
                if int(m.geom_bodyid[g]) > 0
                and (int(m.geom_contype[g]) != 0 or int(m.geom_conaffinity[g]) != 0)
            ],
            dtype=np.int32,
        )
        self.geom_body_ids = m.geom_bodyid[self.geoms].astype(np.int32)
        self.geom_kinds = m.geom_type[self.geoms].astype(np.int32)
        self.geom_sizes = m.geom_size[self.geoms].astype(np.float64)
        self.mesh_vertices: dict[int, Array] = {}
        for local_idx, gid in enumerate(self.geoms):
            if int(m.geom_type[gid]) == int(API.mjtGeom.mjGEOM_MESH):
                mesh_id = int(m.geom_dataid[gid])
                adr = int(m.mesh_vertadr[mesh_id])
                num = int(m.mesh_vertnum[mesh_id])
                self.mesh_vertices[local_idx] = m.mesh_vert[adr : adr + num].astype(np.float64)

        self.foot_geom_local_mask = np.isin(self.geom_body_ids, list(self.foot_support_body_ids))
        self.left_foot_geom_local_mask = self.geom_body_ids == self.left_foot_body_id
        self.right_foot_geom_local_mask = self.geom_body_ids == self.right_foot_body_id
        self.disallowed_ground_geom_local_mask = ~np.isin(
            self.geom_body_ids, list(self.allowed_ground_body_ids)
        )

        floor_ids = [
            g
            for g in range(m.ngeom)
            if int(m.geom_bodyid[g]) == 0 and int(m.geom_type[g]) == int(API.mjtGeom.mjGEOM_PLANE)
        ]
        self.pose(m.qpos0)
        self.floor_z = float(self.data.geom_xpos[floor_ids[0], 2]) if floor_ids else 0.0

        adjacent_clusters: set[tuple[int, int]] = set()
        for body in range(1, m.nbody):
            parent = int(m.body_parentid[body])
            w1, w2 = int(m.body_weldid[body]), int(m.body_weldid[parent])
            if w1 != w2:
                adjacent_clusters.add((min(w1, w2), max(w1, w2)))

        all_pairs: list[tuple[int, int]] = []
        arm_pair_flags: list[bool] = []
        for idx, g1 in enumerate(self.geoms):
            b1 = int(m.geom_bodyid[g1])
            w1 = int(m.body_weldid[b1])
            for g2 in self.geoms[idx + 1 :]:
                b2 = int(m.geom_bodyid[g2])
                w2 = int(m.body_weldid[b2])
                if b1 == b2 or w1 == w2:
                    continue
                if (min(w1, w2), max(w1, w2)) in adjacent_clusters:
                    continue
                is_arm = (b1 in self.arm_body_ids) or (b2 in self.arm_body_ids)
                if is_arm and (b1 not in self.arm_body_ids) and (b2 in self.arm_body_ids):
                    all_pairs.append((int(g2), int(g1)))
                else:
                    all_pairs.append((int(g1), int(g2)))
                arm_pair_flags.append(is_arm)

        self.pairs = np.asarray(all_pairs, dtype=np.int32).reshape(-1, 2)
        self.pair_is_arm = np.asarray(arm_pair_flags, dtype=np.bool_)
        self.pair_bound_sum = m.geom_rbound[self.pairs].sum(axis=1).astype(np.float64)
        self.pair_baseline = np.zeros(len(self.pairs), dtype=np.float64)

        self.pose(m.qpos0)
        for ci in self.candidate_pairs(margin=0.0):
            g1, g2 = int(self.pairs[ci, 0]), int(self.pairs[ci, 1])
            dist = float(API.mj_geomDistance(m, self.data, g1, g2, 0.05, None))
            if dist < 0.0:
                self.pair_baseline[ci] = -dist

        self.arm_pair_indices = np.flatnonzero(self.pair_is_arm)
        self.arm_pairs = self.pairs[self.arm_pair_indices]
        self.arm_pair_bound_sum = self.pair_bound_sum[self.arm_pair_indices]
        self.arm_pair_baseline = self.pair_baseline[self.arm_pair_indices]
        self.arm_pair_body1 = m.geom_bodyid[self.arm_pairs[:, 0]].astype(np.int32)
        self.arm_pair_body2 = m.geom_bodyid[self.arm_pairs[:, 1]].astype(np.int32)
        self.arm_pair_body2_is_arm = np.asarray(
            [int(b) in self.arm_body_ids for b in self.arm_pair_body2], dtype=np.bool_
        )

    def pose(self, qpos: Array, with_com: bool = False) -> None:
        self.data.qpos[:] = qpos
        API.mj_kinematics(self.model, self.data)
        if with_com:
            API.mj_comPos(self.model, self.data)

    def candidate_pairs(self, margin: float = 0.0) -> NDArray[np.int64]:
        xpos = self.data.geom_xpos
        delta = xpos[self.pairs[:, 0]] - xpos[self.pairs[:, 1]]
        limit = self.pair_bound_sum + margin
        return np.flatnonzero(np.einsum("ij,ij->i", delta, delta) <= limit * limit)

    def candidate_arm_pairs(self, margin: float = 0.0) -> NDArray[np.int64]:
        xpos = self.data.geom_xpos
        delta = xpos[self.arm_pairs[:, 0]] - xpos[self.arm_pairs[:, 1]]
        limit = self.arm_pair_bound_sum + margin
        return np.flatnonzero(np.einsum("ij,ij->i", delta, delta) <= limit * limit)

    def pair_clearance(self, index: int, max_dist: float) -> float:
        g1, g2 = self.pairs[index]
        distance = API.mj_geomDistance(self.model, self.data, int(g1), int(g2), max_dist, None)
        return float(distance + self.pair_baseline[index])

    def arm_pair_clearance(self, index: int, max_dist: float) -> float:
        g1, g2 = self.arm_pairs[index]
        distance = API.mj_geomDistance(self.model, self.data, int(g1), int(g2), max_dist, None)
        return float(distance + self.arm_pair_baseline[index])

    def geom_lower_bounds(self) -> Array:
        rows = self.data.geom_xmat[self.geoms].reshape(-1, 3, 3)[:, 2, :]
        support = np.zeros(len(self.geoms), dtype=np.float64)
        for kind in np.unique(self.geom_kinds):
            mask = self.geom_kinds == kind
            row = rows[mask]
            size = self.geom_sizes[mask]
            if kind == int(API.mjtGeom.mjGEOM_SPHERE):
                support[mask] = size[:, 0]
            elif kind == int(API.mjtGeom.mjGEOM_BOX):
                support[mask] = (np.abs(row) * size).sum(axis=1)
            elif kind == int(API.mjtGeom.mjGEOM_CAPSULE):
                support[mask] = size[:, 0] + size[:, 1] * np.abs(row[:, 2])
            elif kind == int(API.mjtGeom.mjGEOM_CYLINDER):
                support[mask] = size[:, 0] * np.linalg.norm(row[:, :2], axis=1) + size[
                    :, 1
                ] * np.abs(row[:, 2])
            elif kind == int(API.mjtGeom.mjGEOM_ELLIPSOID):
                support[mask] = np.linalg.norm(row * size, axis=1)
        lower = self.data.geom_xpos[self.geoms, 2] - support - self.floor_z
        for local_idx, verts in self.mesh_vertices.items():
            lower[local_idx] += float((verts @ rows[local_idx]).min())
        return lower

    def load_motion(self, path: Path) -> MotionArchive:
        with np.load(path, allow_pickle=True) as archive:
            raw_payload = {k: archive[k] for k in archive.files}
        if "qpos" not in raw_payload:
            raise ValueError(f"NPZ missing 'qpos' key: {path}")
        qpos = np.asarray(raw_payload["qpos"], dtype=np.float64)
        if qpos.ndim != 2 or qpos.shape[1] != self.model.nq:
            raise ValueError(
                f"Expected qpos shape (T, {self.model.nq}), got {qpos.shape} in {path}"
            )
        if "fps" in raw_payload:
            fps_arr = np.asarray(raw_payload["fps"])
            fps = float(fps_arr.item() if fps_arr.ndim == 0 else fps_arr.flat[0])
        else:
            fps = 50.0
        if not np.isfinite(fps) or fps <= 0.0:
            fps = 50.0

        reordered = False
        file_joints = list(self.joint_names)
        if "robot_joint_names" in raw_payload:
            raw_names = [
                str(x.decode("utf-8") if isinstance(x, bytes) else x)
                for x in np.asarray(raw_payload["robot_joint_names"]).tolist()
            ]
            if len(raw_names) == len(self.joint_names) and raw_names != self.joint_names:
                name_to_idx = {name: i for i, name in enumerate(raw_names)}
                if all(name in name_to_idx for name in self.joint_names):
                    perm = [name_to_idx[name] for name in self.joint_names]
                    qpos = qpos.copy()
                    qpos[:, 7:] = qpos[:, 7:][:, perm]
                    reordered = True
                    file_joints = list(self.joint_names)
                else:
                    file_joints = raw_names
            elif len(raw_names) == len(self.joint_names):
                file_joints = raw_names

        quat_norms = np.linalg.norm(qpos[:, 3:7], axis=1, keepdims=True)
        valid_quat = quat_norms[:, 0] > 1e-8
        if np.any(valid_quat):
            qpos = qpos.copy()
            qpos[valid_quat, 3:7] /= quat_norms[valid_quat]

        return MotionArchive(
            path=path,
            qpos=qpos,
            fps=fps,
            joint_names=file_joints,
            raw_payload=raw_payload,
            reordered=reordered,
        )

    def save_motion(
        self,
        archive: MotionArchive,
        qpos: Array,
        output_path: Path,
        extra_metadata: dict[str, Any] | None = None,
    ) -> None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        payload = dict(archive.raw_payload)
        orig_dtype = np.asarray(archive.raw_payload["qpos"]).dtype
        save_qpos = np.asarray(qpos, dtype=orig_dtype)
        if archive.reordered and "robot_joint_names" in payload:
            payload["robot_joint_names"] = np.asarray(self.joint_names)
        payload["qpos"] = save_qpos
        if extra_metadata:
            for k, v in extra_metadata.items():
                payload[k] = np.asarray(v)
        np.savez(output_path, **payload)


def support_foot_slip_speeds(foot_xy: Array, foot_z: Array, dt: float) -> Array:
    in_contact = foot_z < SUPPORT_FOOT_HEIGHT_M
    stance_intervals = in_contact[:-1] & in_contact[1:]
    speeds = np.linalg.norm(np.diff(foot_xy, axis=0), axis=-1) / dt
    return speeds[stance_intervals]


def _resolve_from_candidates(
    explicit: Path | None, candidates: tuple[Path, ...], label: str
) -> Path:
    if explicit is not None:
        if not explicit.is_file():
            raise FileNotFoundError(f"{label} not found: {explicit}")
        return explicit.resolve()
    roots: list[Path] = [REPO_ROOT, Path.cwd()]
    env_assets = os.environ.get("Q1_ASSETS_DIR")
    if env_assets:
        roots.insert(0, Path(env_assets).expanduser())
    for cand in candidates:
        for root in roots:
            p = root / cand
            if p.is_file():
                return p.resolve()
            p_flat = root / cand.name
            if p_flat.is_file():
                return p_flat.resolve()
    raise FileNotFoundError(
        f"Could not locate {label} automatically. Pass it explicitly or set Q1_ASSETS_DIR."
    )


def resolve_collision_xml(explicit: Path | None = None, fallback_to_mc: bool = True) -> Path:
    try:
        return _resolve_from_candidates(
            explicit, DEFAULT_COLLISION_XML_CANDIDATES, "q1_v3_collision.xml"
        )
    except FileNotFoundError:
        if explicit is not None or not fallback_to_mc:
            raise
        return resolve_mc_xml(None)


def resolve_mc_xml(explicit: Path | None = None) -> Path:
    return _resolve_from_candidates(explicit, DEFAULT_MC_XML_CANDIDATES, "q1_v3_mc.xml")


def resolve_default_xml(explicit: Path | None = None) -> Path:
    return resolve_collision_xml(explicit, fallback_to_mc=True)
