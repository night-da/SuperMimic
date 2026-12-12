"""Render Q1 motion comparisons for visual review."""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import imageio.v2 as imageio
import mujoco
import numpy as np

from q1_pipeline.geometry import Q1ModelHelper, resolve_default_xml


def frame_arm_depth_mm(helper: Q1ModelHelper) -> float:
    m = helper.model
    d = helper.data
    best = 0.0
    for ci in helper.candidate_arm_pairs(margin=0.0):
        g1 = int(helper.arm_pairs[ci, 0])
        g2 = int(helper.arm_pairs[ci, 1])
        dist = float(mujoco.mj_geomDistance(m, d, g1, g2, 0.05, None))
        d_eff = dist + float(helper.arm_pair_baseline[ci])
        if d_eff < 0.0 and -d_eff > best:
            best = -d_eff
    return best * 1000.0


def render_side_by_side(
    xml_path: Path,
    before_npz: Path,
    after_npz: Path,
    output_mp4: Path,
    title: str = "",
    width: int = 480,
    height: int = 540,
    target_fps: float = 30.0,
) -> None:
    helper = Q1ModelHelper(xml_path)
    before = helper.load_motion(before_npz)
    after = helper.load_motion(after_npz)
    q_before = before.qpos
    q_after = after.qpos
    n_frames = min(len(q_before), len(q_after))
    stride = max(1, int(round(before.fps / target_fps)))
    out_fps = before.fps / stride

    renderer = mujoco.Renderer(helper.model, height=height, width=width)
    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    cam.distance = 1.65
    cam.elevation = -12.0
    cam.azimuth = 140.0

    output_mp4.parent.mkdir(parents=True, exist_ok=True)
    writer = imageio.get_writer(
        str(output_mp4),
        fps=out_fps,
        codec="libx264",
        quality=7,
        macro_block_size=1,
    )
    try:
        for f in range(0, n_frames, stride):
            cam.lookat[:] = [q_before[f, 0], q_before[f, 1], max(0.35, q_before[f, 2] + 0.08)]

            helper.pose(q_before[f], with_com=False)
            d_b = frame_arm_depth_mm(helper)
            renderer.update_scene(helper.data, camera=cam)
            img_b = renderer.render().copy()

            helper.pose(q_after[f], with_com=False)
            d_a = frame_arm_depth_mm(helper)
            renderer.update_scene(helper.data, camera=cam)
            img_a = renderer.render().copy()

            arm_delta = float(
                np.degrees(
                    np.max(
                        np.abs(q_after[f, helper.arm_qpos_idx] - q_before[f, helper.arm_qpos_idx])
                    )
                )
            )

            color_b = (255, 80, 80) if d_b > 1.0 else (120, 255, 120)
            color_a = (255, 80, 80) if d_a > 1.0 else (120, 255, 120)

            cv2.rectangle(img_b, (0, 0), (width, 62), (20, 20, 20), -1)
            cv2.rectangle(img_a, (0, 0), (width, 62), (20, 20, 20), -1)
            cv2.putText(
                img_b,
                f"BEFORE (UMR)  f={f}/{n_frames}",
                (12, 24),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.62,
                (240, 240, 240),
                2,
                cv2.LINE_AA,
            )
            cv2.putText(
                img_b,
                f"Arm Pen: {d_b:.1f} mm",
                (12, 50),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.62,
                color_b,
                2,
                cv2.LINE_AA,
            )

            cv2.putText(
                img_a,
                "AFTER (Frozen-Lower Arm Clean)",
                (12, 24),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.60,
                (240, 240, 240),
                2,
                cv2.LINE_AA,
            )
            cv2.putText(
                img_a,
                f"Arm Pen: {d_a:.1f} mm | Max dArm: {arm_delta:.1f} deg",
                (12, 50),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.56,
                color_a,
                2,
                cv2.LINE_AA,
            )

            frame = np.concatenate([img_b, img_a], axis=1)
            if title:
                cv2.rectangle(frame, (0, height - 30), (width * 2, height), (15, 15, 15), -1)
                cv2.putText(
                    frame,
                    title,
                    (12, height - 9),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.56,
                    (220, 220, 220),
                    1,
                    cv2.LINE_AA,
                )
            writer.append_data(frame)
    finally:
        writer.close()
        renderer.close()


def main() -> None:
    p = argparse.ArgumentParser(
        description="Render Before vs After side-by-side MuJoCo comparison MP4."
    )
    p.add_argument("--before", type=Path, required=True)
    p.add_argument("--after", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--xml", type=Path, default=None)
    p.add_argument("--title", type=str, default="")
    p.add_argument("--fps", type=float, default=30.0)
    args = p.parse_args()
    render_side_by_side(
        xml_path=resolve_default_xml(args.xml),
        before_npz=args.before,
        after_npz=args.after,
        output_mp4=args.output,
        title=args.title,
        target_fps=args.fps,
    )
    print(f"[OK] Saved {args.output}")


if __name__ == "__main__":
    main()
