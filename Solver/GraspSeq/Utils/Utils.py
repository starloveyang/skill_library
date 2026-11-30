import logging
import numpy as np
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple


@dataclass
class Pose:
    """位姿数据类，统一管理位姿参数。"""

    x: float
    y: float
    z: float
    roll: float = 0.0
    pitch: float = 0.0
    yaw: float = 0.0
    frame_id: str = "base_link"
    pos_tol: float = 0.05
    orient_tol: float = 0.05
    timeout: float = 5.0
    loop_freq: float = 200.0

    def to_tuple(self) -> tuple[float, float, float, float, float, float, str, float, float, float, float]:
        """转换为控制器函数需要的参数元组。"""
        return (
            self.x,
            self.y,
            self.z,
            self.roll,
            self.pitch,
            self.yaw,
            self.frame_id,
            self.pos_tol,
            self.orient_tol,
            self.timeout,
            self.loop_freq,
        )

    def copy(self, **kwargs) -> "Pose":
        """复制位姿并修改指定参数。"""
        return Pose(
            x=kwargs.get("x", self.x),
            y=kwargs.get("y", self.y),
            z=kwargs.get("z", self.z),
            roll=kwargs.get("roll", self.roll),
            pitch=kwargs.get("pitch", self.pitch),
            yaw=kwargs.get("yaw", self.yaw),
            frame_id=kwargs.get("frame_id", self.frame_id),
            pos_tol=kwargs.get("pos_tol", self.pos_tol),
            orient_tol=kwargs.get("orient_tol", self.orient_tol),
            timeout=kwargs.get("timeout", self.timeout),
            loop_freq=kwargs.get("loop_freq", self.loop_freq),
        )


@dataclass
class BoxConfig:
    """箱子尺寸配置。"""

    width: float = 600
    depth: float = 400
    height: float = 340

    @property
    def half_width(self) -> float:
        """箱子半宽。"""
        return self.width / 2


@dataclass
class DefaultPoses:
    """默认位姿库。"""

    left_vertical: Pose = field(default_factory=lambda: Pose(x=0.0, y=0.253, z=-0.425))
    right_vertical: Pose = field(default_factory=lambda: Pose(x=0.0, y=-0.253, z=-0.425))

    @staticmethod
    def get_prepare_pose(box_config: BoxConfig, arm_side: str) -> Pose:
        """生成手臂预备位姿。"""
        y_offset = box_config.half_width + 0.1
        y = y_offset if arm_side == "left" else -y_offset
        return Pose(x=0.3, y=y, z=0.0, roll=0.0, pitch=-90.0, yaw=0.0)


class GraspSequence:
    """
    从 flow_v6_3.py 中提取双手、左手、右手模式下的纯抓取序列。

    - 不包含手臂控制逻辑
    - 保持原始参数与偏移量计算方式不变
    - 仅输出抓取位姿序列
    """

    def __init__(self):
        self.logger = logging.getLogger(__name__)

    def solve_dual(
            self,
            box_config: BoxConfig,
            target_pose: List[float],
    ) -> dict[str, dict[str, Pose]]:
        """提取双手抓取序列。"""
        left_prepare = DefaultPoses.get_prepare_pose(box_config, "left")
        right_prepare = DefaultPoses.get_prepare_pose(box_config, "right")

        return {
            "step1": {
                "left_pose": left_prepare.copy(z=0.07, roll=90.0, pitch=-125.0),
                "right_pose": right_prepare.copy(z=0.07, roll=-90.0, pitch=-125.0),
            },
            "step2":
                {
                    "left_pose": DefaultPoses.get_prepare_pose(box_config, "left").copy(
                        x=target_pose[0] - 0.07,
                        z=target_pose[2] - 0.1,
                        roll=90.0,
                        pitch=-125.0,
                    ),
                    "right_pose": DefaultPoses.get_prepare_pose(box_config, "right").copy(
                        x=target_pose[0] - 0.07,
                        z=target_pose[2] - 0.1,
                        roll=-90.0,
                        pitch=-125.0,
                    ),
                },
            "step3": {
                "left_pose": Pose(
                    x=target_pose[0] - 0.07,
                    y=target_pose[1] + box_config.half_width + 0.05,
                    z=target_pose[2] - 0.1,
                    roll=90.0,
                    pitch=-125.0,
                ),
                "right_pose": Pose(
                    x=target_pose[0] - 0.07,
                    y=target_pose[1] - (box_config.half_width + 0.05),
                    z=target_pose[2] - 0.1,
                    roll=-90.0,
                    pitch=-125.0,
                )},
            "step4": {
                "left_pose": Pose(
                    x=target_pose[0] - 0.07,
                    y=target_pose[1] + box_config.half_width + 0.00,
                    z=target_pose[2] - 0.05,
                    roll=90.0,
                    pitch=-125.0,
                ),
                "right_pose": Pose(
                    x=target_pose[0] - 0.07,
                    y=target_pose[1] - (box_config.half_width + 0.00),
                    z=target_pose[2] - 0.05,
                    roll=-90.0,
                    pitch=-125.0,
                )},
            "step5": {
                "left_pose": Pose(
                    x=target_pose[0] - 0.07,
                    y=target_pose[1] + box_config.half_width + 0.0,
                    z=target_pose[2] + 0.05,
                    roll=90.0,
                    pitch=-125.0,
                ),
                "right_pose": Pose(
                    x=target_pose[0] - 0.07,
                    y=target_pose[1] - (box_config.half_width + 0.0),
                    z=target_pose[2] + 0.05,
                    roll=-90.0,
                    pitch=-125.0,
                ),
            }
        }

    def solve_left(
            self,
            box_config: BoxConfig,
            target_pose: List[float],
    ) -> dict[str, dict[str, Pose]]:
        """提取左手模式抓取序列。"""
        left_prepare_pose = DefaultPoses.get_prepare_pose(box_config, "left")
        target_grasp_z = target_pose[2]

        left_step_1_pose = Pose(
            x=left_prepare_pose.x,
            y=left_prepare_pose.y,
            z=0.0,
            roll=90.0,
            pitch=-125.0,
            frame_id="base_link",
            orient_tol=0.15,
            timeout=15.0,
            loop_freq=100.0,
        )
        left_step_2_pose = Pose(
            x=target_pose[0] - 0.17,
            y=left_prepare_pose.y + 0.02,
            z=target_grasp_z - 0.015,
            roll=90.0,
            pitch=-125.0,
            frame_id="base_link",
            orient_tol=0.15,
            timeout=10.0,
        )
        left_step_3_pose = Pose(
            x=target_pose[0] - 0.17,
            y=target_pose[1] + box_config.half_width + 0.025,
            z=target_grasp_z - 0.015,
            roll=90.0,
            pitch=-125.0,
        )
        left_step_4_pose = Pose(
            x=target_pose[0] - 0.17,
            y=target_pose[1] + box_config.half_width + 0.025,
            z=target_grasp_z + 0.03,
            roll=90.0,
            pitch=-125.0,
            frame_id="base_link",
            orient_tol=0.15,
            timeout=10.0,
        )
        pull_left_pose = left_step_4_pose.copy(y=left_step_4_pose.y + 0.25)

        right_step_1_pose = Pose(
            x=left_prepare_pose.x,
            y=-left_prepare_pose.y,
            z=0.1,
            roll=-90.0,
            pitch=-125.0,
            frame_id="base_link",
            orient_tol=0.15,
            timeout=10.0,
        )
        right_step_2_pose = Pose(
            x=target_pose[0] - 0.17,
            y=right_step_1_pose.y,
            z=right_step_1_pose.z,
            roll=-90.0,
            pitch=-125.0,
            frame_id="base_link",
            orient_tol=0.15,
            timeout=10.0,
        )

        left_current_y = pull_left_pose.y
        box_y_size = box_config.width
        right_grasp_y = left_current_y - box_y_size + 0.02

        right_step_3_pose = Pose(
            x=target_pose[0] - 0.17,
            y=right_grasp_y,
            z=right_step_2_pose.z - 0.015,
            roll=-90.0,
            pitch=-125.0,
            frame_id="base_link",
            orient_tol=0.15,
            timeout=10.0,
        )
        right_step_4_pose = Pose(
            x=target_pose[0] - 0.17,
            y=right_grasp_y,
            z=pull_left_pose.z,
            roll=-90.0,
            pitch=-125.0,
            frame_id="base_link",
            orient_tol=0.15,
            timeout=10.0,
        )

        return {
            "left1": {"pose": left_step_1_pose},
            "left2": {"pose": left_step_2_pose},
            "left3": {"pose": left_step_3_pose},
            "left4": {"pose": left_step_4_pose},
            "right1": {"pose": right_step_1_pose},
            "right2": {"pose": right_step_2_pose},
            "right3": {"pose": right_step_3_pose},
            "right4": {"pose": right_step_4_pose}
        }

    def solve_right(
            self,
            box_config: BoxConfig,
            target_pose: List[float],
    ) -> dict[str, dict[str, Pose]]:
        """提取右手模式抓取序列。"""
        right_prepare_pose = DefaultPoses.get_prepare_pose(box_config, "right")

        right_step_1_pose = Pose(
            x=right_prepare_pose.x,
            y=right_prepare_pose.y,
            z=0.0,
            roll=-90.0,
            pitch=-125.0,
            frame_id="base_link",
            orient_tol=0.15,
            timeout=15.0,
        )
        right_step_2_pose = Pose(
            x=target_pose[0] - 0.11,
            y=right_prepare_pose.y,
            z=0.0,
            roll=-90.0,
            pitch=-125.0,
            frame_id="base_link",
            orient_tol=0.15,
            timeout=10.0,
        )
        right_step_3_pose = Pose(
            x=target_pose[0] - 0.11,
            y=target_pose[1] - box_config.half_width + 0.03,
            z=0.0,
            roll=-90.0,
            pitch=-125.0,
            frame_id="base_link",
            orient_tol=0.15,
            timeout=10.0,
        )
        right_step_4_pose = Pose(
            x=target_pose[0] - 0.11,
            y=target_pose[1] - box_config.half_width + 0.03,
            z=target_pose[2] + 0.03,
            roll=-90.0,
            pitch=-125.0,
            frame_id="base_link",
            orient_tol=0.15,
            timeout=10.0,
        )
        pull_right_pose = right_step_4_pose.copy(y=right_step_4_pose.y - 0.25)

        left_step_1_pose = Pose(
            x=right_prepare_pose.x,
            y=-right_prepare_pose.y,
            z=0.0,
            roll=90.0,
            pitch=-125.0,
            frame_id="base_link",
            orient_tol=0.15,
            timeout=10.0,
        )
        left_step_2_pose = Pose(
            x=left_step_1_pose.x,
            y=left_step_1_pose.y - 0.1,
            z=left_step_1_pose.z,
            roll=90.0,
            pitch=-125.0,
            frame_id="base_link",
            orient_tol=0.15,
            timeout=10.0,
        )
        left_step_3_pose = Pose(
            x=target_pose[0] - 0.11,
            y=left_step_2_pose.y + 0.03,
            z=left_step_2_pose.z - 0.02,
            roll=90.0,
            pitch=-125.0,
            frame_id="base_link",
            orient_tol=0.15,
            timeout=10.0,
        )
        left_step_4_pose = Pose(
            x=target_pose[0] - 0.11,
            y=target_pose[1] + (box_config.half_width + 0.02) - 0.1,
            z=left_step_3_pose.z - 0.02,
            roll=90.0,
            pitch=-125.0,
            frame_id="base_link",
            orient_tol=0.15,
            timeout=10.0,
        )
        left_step_5_pose = Pose(
            x=target_pose[0] - 0.11,
            y=left_step_4_pose.y,
            z=pull_right_pose.z,
            roll=90.0,
            pitch=-125.0,
            frame_id="base_link",
            orient_tol=0.15,
            timeout=10.0,
        )

        return {
            "right1": {"pose": right_step_1_pose},
            "right2": {"pose": right_step_2_pose},
            "right3": {"pose": right_step_3_pose},
            "right4": {"pose": right_step_4_pose},
            "right_pull": {"pose": pull_right_pose},
            "left1": {"pose": left_step_1_pose},
            "left2": {"pose": left_step_2_pose},
            "left3": {"pose": left_step_3_pose},
            "left4": {"pose": left_step_4_pose},
            "left5": {"pose": left_step_5_pose}
        }