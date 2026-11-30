"""
main.py  —  graspSequence 原子能力入口
从 flow_v6_3.py 中提取双手 / 左手 / 右手模式下的纯抓取序列。
对外提供统一的 GraspSolver 类（entry_point，与 yaml 对应），
内部逻辑全部委托给 utils_GraspSequence.GraspSequenceSolver。
"""

import logging, os, sys, cv2
import numpy as np
from typing import Any, Dict, List, Optional, Tuple

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..', 'Utils'))
from Utils import BoxConfig, GraspSequence

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class GraspSequenceSolver:
    """
      plan_dual  — 双手抓取序列提取
      plan_left  — 左手模式抓取序列提取
      plan_right — 右手模式抓取序列提取
      plan_grasp — 按抓取模式统一提取抓取序列
    """

    def __init__(self, box_config: Optional[BoxConfig] = None, debug: bool = False):

        if debug:
            logging.getLogger().setLevel(logging.DEBUG)

        if box_config is None:

            self.box_config = BoxConfig(width=0.600, depth=0.400, height=0.340)
        else:
            self.box_config = box_config
        
        logger.info(
            f"初始化 GraspSolver，箱子尺寸: "
            f"width={self.box_config.width}, depth={self.box_config.depth}, height={self.box_config.height}"
        )
        self.solver = GraspSequence()

    def update_box_config(self, width: float, depth: float, height: float):

        """运行时更新箱体尺寸配置。"""

        self.box_config = BoxConfig(width=width, depth=depth, height=height)
        logger.info(
            f"箱体配置已更新: x={depth:.3f}m  y={width:.3f}m  z={height:.3f}m")

    # 抓取序列提取入口
    def get_graspsequence(
        self,
        target_pose: List[float],
        grasp_mode: str = None) -> Optional[Any]:

        """按抓取模式统一提取抓取序列。"""

        if grasp_mode == "both":
            return self.solver.solve_dual(self.box_config, target_pose), grasp_mode

        elif grasp_mode == "left":
            return self.solver.solve_left(self.box_config, target_pose), grasp_mode

        elif grasp_mode == "right":
            return self.solver.solve_right(self.box_config, target_pose), grasp_mode

        logger.error(f"未知的抓取模式: {grasp_mode}")
        return None, None


if __name__ == "__main__":

    planner = GraspSequenceSolver(debug=False)
    target_pose = [0.65, 0.0, 0.36]

    # -----------------------------------------------------------------
    # 示例 1：图像获取与处理入口示例
    # -----------------------------------------------------------------
    logger.info("\n【示例 1】图像获取与处理入口")


    results = planner.Get_graspSequence(
        target_pose=target_pose,
        grasp_mode="left",
    )

    logger.warning(f"抓取序列提取结果: {results}")