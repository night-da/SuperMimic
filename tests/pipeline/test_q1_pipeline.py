from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from q1_pipeline.arm_cleaner import CleanConfig, clean_single_motion
from q1_pipeline.curator import curate_directory, match_curation_exclusions
from q1_pipeline.exporter import export_batch_to_supermimic, verify_supermimic_npz
from q1_pipeline.geometry import Q1ModelHelper, resolve_collision_xml, resolve_mc_xml
from q1_pipeline.screening import ScreenConfig, evaluate_clip, match_prop_keyword
from q1_pipeline.subset_builder import SubsetConfig, build_subsets, classify_motion_group


def test_semantic_pre_curation(tmp_path: Path) -> None:
    assert match_curation_exclusions("230101__handstand_loop_001__a001.npz") == ["handstand"]
    assert match_curation_exclusions("230101__jump_on_box_001__a001.npz") == ["box"]
    assert match_curation_exclusions("230101__sitting_arms_cross_001__a001.npz") == ["sitting"]
    assert match_curation_exclusions("230101__kick_trash_001__a001.npz") == ["trash"]
    assert match_curation_exclusions("230101__itching_buttock_001__a001.npz") == [
        "buttock",
        "itching",
    ]
    assert match_curation_exclusions("230101__threatening_pose_001__a001.npz") == ["threatening"]
    assert match_curation_exclusions("230101__meditate_pose_001__a001.npz") == ["meditate"]
    assert match_curation_exclusions("230101__side_dodge_001__a001.npz") == ["dodge"]

    for keep_name in (
        "230101__flip_090_001__a001.npz",
        "230101__shadow_boxing_001__a001.npz",
        "230101__dance_hiphop_roll_001__a001.npz",
        "230101__dance_pull_up_001__a001.npz",
        "230101__jog_butt_kick_001__a001.npz",
        "230101__cheering_wave_001__a001.npz",
    ):
        assert match_curation_exclusions(keep_name) == []

    src_dir = tmp_path / "raw"
    src_dir.mkdir()
    (src_dir / "230101__wave_hello_001__a001.npz").write_bytes(b"")
    (src_dir / "230101__jump_on_box_001__a002.npz").write_bytes(b"")
    keep_csv = tmp_path / "keep.csv"
    drop_csv = tmp_path / "drop.csv"
    n_keep, n_drop = curate_directory(src_dir, keep_csv, drop_csv)
    assert (n_keep, n_drop) == (1, 1)
    assert list(pd.read_csv(keep_csv)["name"]) == ["230101__wave_hello_001__a001"]
    assert list(pd.read_csv(drop_csv)["excluded_keywords"]) == ["box"]


def test_calibrated_motion_group_classification() -> None:
    assert classify_motion_group("230101__dance_vogue_walk_001__a001") == "dance"
    assert classify_motion_group("230101__dance_hiphop_run_001__a001") == "dance"
    assert classify_motion_group("230101__dance_salsa_step_001__a001") == "dance"
    assert classify_motion_group("230101__handstand_loop_001__a001") == "high_dynamic"
    assert classify_motion_group("230101__shadow_boxing_001__a001") == "high_dynamic"
    assert classify_motion_group("230101__idle_turn_001__A001") == "companion_gesture"
    assert classify_motion_group("230101__thinking_pose_001__a001") == "companion_gesture"
    assert classify_motion_group("230101__walk_turn_090_001__a001") == "locomotion"


def test_word_boundary_prop_matching() -> None:
    assert match_prop_keyword("230101__sitting_idle_001__A001") == "sitting"
    assert match_prop_keyword("230101__driving_car_001__A001") == "car"
    assert match_prop_keyword("230101__scared_jump_001__A001") is None
    assert match_prop_keyword("230101__cartwheel_001__A001") is None
    assert match_prop_keyword("230101__wave_hello_001__A001") is None


def test_end_to_end_pipeline_gates(tmp_path: Path) -> None:
    xml = resolve_collision_xml(None)
    mc_xml = resolve_mc_xml(None)
    helper = Q1ModelHelper(xml)
    verify_helper = Q1ModelHelper(mc_xml)

    n = 40
    helper.pose(helper.model.qpos0)
    neutral_foot_z = float(helper.geom_lower_bounds()[helper.foot_geom_local_mask].min())
    qpos = np.tile(helper.model.qpos0, (n, 1))
    qpos[:, 2] -= neutral_foot_z
    arm_qidx = helper.arm_qpos_idx
    qpos[:, arm_qidx] = np.array([-0.353, 0.254, -1.349, -0.446, -0.283, -0.272, 1.309, 0.767])

    in_path = tmp_path / "synthetic_bow.npz"
    out_path = tmp_path / "synthetic_bow_clean.npz"
    rev_names = list(reversed(helper.joint_names))
    rev_qpos = qpos.copy()
    rev_qpos[:, 7:] = qpos[:, 7:][:, ::-1]
    np.savez(
        in_path,
        qpos=rev_qpos.astype(np.float32),
        fps=np.float64(50.0),
        robot_joint_names=np.asarray(rev_names),
    )

    metrics = evaluate_clip(
        helper, in_path, "synthetic_bow", "bow", cfg=ScreenConfig(sample_hz=50.0)
    )
    assert metrics.reordered_joints is True
    assert metrics.domain == "standard_flat"
    assert metrics.arm_coll_max_mm > 5.0
    assert metrics.tier == "needs_arm_clean"

    cfg = CleanConfig(margin_m=0.008, max_delta_deg=25.0, pass_residual_mm=1.0, max_iters=45)
    rep = clean_single_motion(helper, in_path, out_path, cfg, verify_helper=verify_helper)
    assert rep.lower_body_max_diff == 0.0
    assert rep.max_arm_delta_deg <= 25.01
    assert rep.arm_coll_max_mm_after <= 1.0
    assert rep.verify_xml_arm_coll_max_mm <= 1.0
    assert rep.status == "cleaned_pass"

    cleaned = helper.load_motion(out_path)
    umr_120 = tmp_path / "synthetic_bow_001__A429.npz"
    np.savez(
        umr_120,
        qpos=np.tile(cleaned.qpos, (3, 1)).astype(np.float32),
        fps=np.array([120.0048]),
        robot_name=np.array("q1_v3"),
        robot_joint_names=np.array(helper.joint_names, dtype=object),
    )
    sm_dir = tmp_path / "sm50"
    sm_out = sm_dir / "npz" / "synthetic_bow_001__A429.npz"
    exp_df = export_batch_to_supermimic(
        items=[(umr_120, sm_out, "synthetic_bow_001__A429", "synthetic_bow")],
        xml_path=mc_xml,
        output_dir=sm_dir,
    )
    assert len(exp_df) == 1
    assert verify_supermimic_npz(sm_out, expected_fps=50.0)["fps"] == 50.0

    q_spike = qpos.copy()
    q_spike[20:, arm_qidx[0]] += 0.90
    spike_path = tmp_path / "dance_flip_001__A100.npz"
    np.savez(
        spike_path,
        qpos=q_spike.astype(np.float32),
        fps=np.float64(50.0),
        robot_joint_names=np.asarray(helper.joint_names),
    )
    m_spike = evaluate_clip(
        helper, spike_path, "dance_flip_001__A100", "dance_flip", cfg=ScreenConfig(sample_hz=50.0)
    )
    assert m_spike.tier == "hard_reject" and "arm_vel_spike" in m_spike.hard_reject_reasons

    q_air = np.tile(helper.model.qpos0, (n, 1))
    q_air[:, 2] -= neutral_foot_z
    for side in ("left", "right"):
        q_air[:, 7 + helper.joint_names.index(f"{side}_hip_pitch_joint")] = -1.45
        q_air[:, 7 + helper.joint_names.index(f"{side}_knee_joint")] = 1.45
        q_air[:, 7 + helper.joint_names.index(f"{side}_ankle_pitch_joint")] = -0.35
    helper.pose(q_air[0])
    q_air[:, 2] -= float(helper.geom_lower_bounds()[helper.foot_geom_local_mask].min())
    air_path = tmp_path / "mystery_pose_001__A101.npz"
    np.savez(
        air_path,
        qpos=q_air.astype(np.float32),
        fps=np.float64(50.0),
        robot_joint_names=np.asarray(helper.joint_names),
    )
    m_air_default = evaluate_clip(
        helper, air_path, "mystery_pose_001__A101", "mystery_pose", cfg=ScreenConfig(sample_hz=50.0)
    )
    assert "unsupported_air_pose" not in m_air_default.hard_reject_reasons
    m_air = evaluate_clip(
        helper,
        air_path,
        "mystery_pose_001__A101",
        "mystery_pose",
        cfg=ScreenConfig(sample_hz=50.0, min_feet_only_balance_ratio=0.70, exclude_props=False),
    )
    assert m_air.tier == "hard_reject" and "unsupported_air_pose" in m_air.hard_reject_reasons

    in_120 = tmp_path / "bow_120_001__A102.npz"
    np.savez(
        in_120,
        qpos=np.tile(qpos, (3, 1)).astype(np.float32),
        fps=np.float64(120.0),
        robot_joint_names=np.asarray(helper.joint_names),
    )
    rep_120 = clean_single_motion(
        helper, in_120, None, CleanConfig(max_delta_deg=12.0, max_iters=25)
    )
    assert rep_120.max_arm_delta_deg <= 12.5

    pipe_dir = tmp_path / "mock_pipe"
    (pipe_dir / "stage1_screen").mkdir(parents=True)
    (pipe_dir / "supermimic_50hz" / "npz").mkdir(parents=True)
    good_50 = pipe_dir / "supermimic_50hz" / "npz" / "wave_hello_001__A001.npz"
    bad_50 = pipe_dir / "supermimic_50hz" / "npz" / "dance_fast_001__A002.npz"
    np.savez(good_50, qpos=cleaned.qpos.astype(np.float32), fps=np.float64(50.0))
    np.savez(bad_50, qpos=q_spike.astype(np.float32), fps=np.float64(50.0))
    pd.DataFrame(
        [
            {
                "name": "wave_hello_001__A001",
                "content_name": "wave_hello",
                "domain": "standard_flat",
                "source_path": str(good_50),
                "final_path": str(good_50),
                "final_status": "cleaned_pass",
                "quality_score": 95.0,
                "arm_coll_max_mm_before": 15.0,
                "arm_coll_max_mm_after": 0.0,
                "verify_xml_arm_coll_max_mm": 0.0,
                "max_arm_delta_deg": 10.0,
            },
            {
                "name": "dance_fast_001__A002",
                "content_name": "dance_fast",
                "domain": "high_dynamic",
                "source_path": str(bad_50),
                "final_path": str(bad_50),
                "final_status": "cleaned_pass",
                "quality_score": 88.0,
                "arm_coll_max_mm_before": 30.0,
                "arm_coll_max_mm_after": 0.0,
                "verify_xml_arm_coll_max_mm": 0.0,
                "max_arm_delta_deg": 18.0,
            },
        ]
    ).to_csv(pipe_dir / "supermimic_trainable.csv", index=False)
    pd.DataFrame(
        [
            {"name": "wave_hello_001__A001", "max_joint_vel_rads": 4.0, "est_balance_ratio": 1.0},
            {"name": "dance_fast_001__A002", "max_joint_vel_rads": 45.0, "est_balance_ratio": 0.98},
        ]
    ).to_csv(pipe_dir / "stage1_screen" / "all_scores.csv", index=False)
    presets = build_subsets(pipe_dir, pipe_dir / "subsets", SubsetConfig())
    assert set(presets.keys()) == {"full", "companion"}
    assert len(presets["full"]) == 1
    assert len(presets["companion"]) == 1

    meta_csv = tmp_path / "official_meta.csv"
    pd.DataFrame(
        [
            {
                "content_name": "wave_hello",
                "official_category": "Gestures",
                "official_props": "0",
                "exclude_official_prop": False,
            },
            {
                "content_name": "jog_loop",
                "official_category": "Baseline",
                "official_props": "0",
                "exclude_official_prop": False,
            },
            {
                "content_name": "wall_stand_loop",
                "official_category": "Advanced Locomotion",
                "official_props": "wall",
                "exclude_official_prop": True,
            },
        ]
    ).to_csv(meta_csv, index=False)
    jog_50 = pipe_dir / "supermimic_50hz" / "npz" / "jog_loop_001__A003.npz"
    wall_50 = pipe_dir / "supermimic_50hz" / "npz" / "wall_stand_loop_001__A004.npz"
    np.savez(jog_50, qpos=cleaned.qpos.astype(np.float32), fps=np.float64(50.0))
    np.savez(wall_50, qpos=cleaned.qpos.astype(np.float32), fps=np.float64(50.0))
    pd.DataFrame(
        [
            {
                "name": "wave_hello_001__A001",
                "content_name": "wave_hello",
                "domain": "standard_flat",
                "source_path": str(good_50),
                "final_path": str(good_50),
                "final_status": "cleaned_pass",
                "quality_score": 95.0,
                "arm_coll_max_mm_before": 15.0,
                "arm_coll_max_mm_after": 0.0,
                "verify_xml_arm_coll_max_mm": 0.0,
                "max_arm_delta_deg": 10.0,
            },
            {
                "name": "jog_loop_001__A003",
                "content_name": "jog_loop",
                "domain": "standard_flat",
                "source_path": str(jog_50),
                "final_path": str(jog_50),
                "final_status": "cleaned_pass",
                "quality_score": 92.0,
                "arm_coll_max_mm_before": 10.0,
                "arm_coll_max_mm_after": 0.0,
                "verify_xml_arm_coll_max_mm": 0.0,
                "max_arm_delta_deg": 8.0,
            },
            {
                "name": "wall_stand_loop_001__A004",
                "content_name": "wall_stand_loop",
                "domain": "standard_flat",
                "source_path": str(wall_50),
                "final_path": str(wall_50),
                "final_status": "cleaned_pass",
                "quality_score": 90.0,
                "arm_coll_max_mm_before": 10.0,
                "arm_coll_max_mm_after": 0.0,
                "verify_xml_arm_coll_max_mm": 0.0,
                "max_arm_delta_deg": 8.0,
            },
        ]
    ).to_csv(pipe_dir / "supermimic_trainable.csv", index=False)
    pd.DataFrame(
        [
            {"name": "wave_hello_001__A001", "max_joint_vel_rads": 4.0, "est_balance_ratio": 1.0},
            {
                "name": "jog_loop_001__A003",
                "max_joint_vel_rads": 6.0,
                "est_balance_ratio": 1.0,
            },
            {
                "name": "wall_stand_loop_001__A004",
                "max_joint_vel_rads": 5.0,
                "est_balance_ratio": 1.0,
            },
        ]
    ).to_csv(pipe_dir / "stage1_screen" / "all_scores.csv", index=False)
    presets_meta = build_subsets(
        pipe_dir, pipe_dir / "subsets_meta", SubsetConfig(metadata_csv=meta_csv)
    )
    comp_meta = presets_meta["companion"]
    assert set(comp_meta["content_name"]) == {"wave_hello", "jog_loop"}
    buckets_by_cls = dict(zip(comp_meta["content_name"], comp_meta["motion_group"]))
    assert buckets_by_cls["wave_hello"] == "companion_gesture"
    assert buckets_by_cls["jog_loop"] == "locomotion"
