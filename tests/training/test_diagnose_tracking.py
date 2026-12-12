from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
from supermimic.envs.robot import Q1Robot
from supermimic.envs.simulator import Q1Simulator
from supermimic.models import MotionPolicy
from supermimic.tools.diagnose_tracking import DT, make_reference
from supermimic.tools.tracking_metrics import (
    FootKinematics,
    actuation_metrics,
    contact_slip_metrics,
    flight_metrics,
    joint_tracking,
)

ROOT = Path(__file__).resolve().parents[2]
XML = ROOT / "assets/q1_v3/xml/q1_v3_mc.xml"


def test_tracking_separates_small_amplitude_from_time_lag() -> None:
    phase = np.arange(180) * 0.08
    target = np.stack((np.sin(phase), np.cos(phase)), axis=1)
    actual = 0.5 * np.stack((np.sin(phase - 0.24), np.cos(phase - 0.24)), axis=1)
    metrics = joint_tracking(actual, target, dt=DT, max_lag_ms=200)
    assert metrics["std_ratio"] == pytest.approx(0.5, abs=0.01)
    assert metrics["ptp_ratio"] == pytest.approx(0.5, abs=0.01)
    assert metrics["gain"] < 0.5
    assert metrics["best_lag_ms"] == 60.0
    assert metrics["aligned_correlation"] == pytest.approx(1.0)
    rest = joint_tracking(np.zeros((10, 1)), np.zeros((10, 1)), dt=DT, max_lag_ms=200)
    assert rest["best_lag_ms"] is None and rest["std_ratio"] is None


def test_standing_prefix_resets_velocity_and_foot_fk_detects_flight() -> None:
    robot = Q1Robot(XML)
    feet = FootKinematics(robot.model)
    stand = torch.tensor(robot.model.qpos0.copy(), dtype=torch.float32)
    target = torch.zeros(8, 79)
    target[:, :29] = stand
    target[:, 0] = 0.5
    target[:, 2] += 0.03
    target[0, 29] = 0.12
    combined = make_reference(robot, feet, target, stand, 5, 3, 0.015)
    assert len(combined) == len(target) + 8
    assert not combined[0, 29:].any()
    torch.testing.assert_close(combined[5 : 5 + len(target)], target)
    assert not combined[-1, 29:].any()

    floor_pose = combined[0, :29].double().numpy()
    qpos = np.tile(floor_pose, (7, 1))
    qpos[:, 0] += np.arange(len(qpos)) * 0.002
    qpos[2:5, 2] += 0.12
    trace = feet.sample(qpos, dt=DT, stance_m=0.015)
    result = flight_metrics(trace, dt=DT, clearance_m=0.015)
    assert result["flight_frames"] == 3
    assert result["max_both_feet_clearance_mm"] > 100
    assert result["events"] == [{"takeoff_ms": 40, "landing_ms": 100, "duration_ms": 60}]
    assert trace.slip_mps[1] == pytest.approx([0.1, 0.1])
    assert np.isnan(trace.slip_mps[5]).all()


def test_contact_slip_excludes_unloaded_swing_foot() -> None:
    force = np.array([[10.0, 0.0], [2.0, 12.0]])
    speed = np.array([[0.02, 1.5], [1.2, 0.04]])
    result = contact_slip_metrics(force, speed)
    assert result["sample_count"] == 2
    assert result["median_mps"] == pytest.approx(0.03)
    assert result["p90_mps"] == pytest.approx(0.038)


def test_motor_statistics_use_pre_limit_substep_torque_and_record_motor_output() -> None:
    raw = np.array([[[2.0, 0.0], [6.0, 0.0]], [[-3.0, 0.0], [-2.0, 1.0]]])
    bounds = np.broadcast_to([-4.0, 4.0], (*raw.shape, 2))
    clipped = np.clip(raw, -4, 4)
    result = actuation_metrics(raw, clipped, bounds, raw * 0, raw[:, 0] * 0, raw[:, 0])
    assert result["torque_sat_ratio"] == 0.5
    assert result["sat_peak_excess_ratio"] == 0.5
    assert result["pd_target_ref_rmse_deg"] == 0.0

    robot = Q1Robot(XML)
    sim = Q1Simulator(robot, 1, "cpu", use_tn=True)
    state = torch.zeros((1, 79))
    state[0, :29] = torch.tensor(robot.model.qpos0.copy())
    sim.reset(torch.tensor([0]), state, randomize=False)
    sim.step(torch.ones((1, 22)) * 6, record_actuation=True)
    trace = sim.last_cpu_actuation
    assert trace is not None and trace.torque_bounds is not None
    assert trace.raw_torque.shape == (1, sim.substeps, 22)
    assert trace.foot_contact_force_n.shape == (1, sim.substeps, 2)
    assert trace.foot_contact_slip_mps.shape == (1, sim.substeps, 2)
    assert np.any(trace.raw_torque[0, 0] > trace.torque_bounds[0, 0, :, 1])
    assert np.all(trace.motor_torque <= trace.torque_bounds[..., 1] + 1e-6)


def test_tracking_cli_reports_both_starts_and_reuses_perturbations(tmp_path: Path) -> None:
    robot = Q1Robot(XML)
    actor = MotionPolicy(robot, (32, 32)).eval()
    checkpoint = tmp_path / "checkpoint_100.pt"
    torch.save(
        {
            "iteration": 100,
            "config": {"robot_xml": str(XML), "action_scale": 0.5, "use_tn": True},
            "identity": {"asset_sha256": robot.asset_sha256, "actor_hidden": [32, 32]},
            "robot": robot.state_dict(),
            "actor": actor.state_dict(),
        },
        checkpoint,
    )
    qpos = np.tile(robot.model.qpos0, (24, 1))
    qpos[:, 7] += 0.02 * np.sin(np.arange(len(qpos)) * 0.15)
    motion = tmp_path / "wave.npz"
    np.savez(
        motion,
        qpos=qpos,
        fps=50.0,
        robot_name="q1_v3",
        root_quat_order="wxyz",
        robot_joint_names=robot.joint_names,
    )
    listing = tmp_path / "motions.txt"
    listing.write_text("wave.npz\n", encoding="utf-8")
    output = tmp_path / "reports"
    subprocess.run(
        [
            sys.executable,
            "-B",
            "-m",
            "supermimic.tools.diagnose_tracking",
            "--checkpoint",
            str(checkpoint),
            "--motion-list",
            str(listing),
            "--output-dir",
            str(output),
            "--eval-mode",
            "both",
            "--seed",
            "12",
            "--perturbed-seeds",
            "12",
            "13",
            "--transition-seconds",
            "0.1",
            "--hold-seconds",
            "0",
        ],
        check=True,
    )
    report = json.loads((output / "tracking.json").read_text(encoding="utf-8"))
    rows = report["checkpoints"][0]["results"]
    assert len(rows) == 12
    assert {row["seed"] for row in rows if row["evaluation_mode"] == "perturbed"} == {12, 13}
    assert {row["start"] for row in rows} == {"rsi", "standing"}
    assert {row["controller"] for row in rows} == {"policy", "reference_pd"}
    for seed in (12, 13):
        conditions = [
            row["condition"]
            for row in rows
            if row["evaluation_mode"] == "perturbed" and row["seed"] == seed
        ]
        assert len({row["sampled_foot_friction"] for row in conditions}) == 1
    assert all("contact_tracking" in row["support_slip"] for row in rows)
    assert all("max_both_feet_clearance_mm" in row["flight"]["tracking"] for row in rows)
    assert any(row["seed_count"] == 2 for row in report["checkpoints"][0]["summary"])
    assert all(row["mean_leg_std_ratio"] is None for row in report["checkpoints"][0]["summary"])
    assert set(rows[0]["motors"]) == {"arm", "leg", "waist", "hip", "knee", "ankle"}
    assert "Standing entry" in (output / "tracking.md").read_text(encoding="utf-8")
