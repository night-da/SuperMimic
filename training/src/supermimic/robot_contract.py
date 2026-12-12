"""Q1 V3 motion data contract sharing the 29-dimensional qpos interface."""

from typing import Literal

RobotName = Literal["q1_v3"]
SUPPORTED_ROBOT_NAMES = ("q1_v3",)


def require_robot_name(value: object, source: str = "motion") -> RobotName:
    """Accept only the Q1 V3 robot contract tag."""
    name = str(value)
    if name not in SUPPORTED_ROBOT_NAMES:
        raise ValueError(f"{source}: expected robot_name='q1_v3', got {name!r}")
    return "q1_v3"
