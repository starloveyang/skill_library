"""
main.py  —  dualGraspPlanner 原子能力入口
售货仓场景下乐聚 V4Pro 机器人双臂抓取最优站位规划器。
对外提供统一的 DualGraspPlanner 类（entry_point，与 yaml 对应），
内部逻辑全部委托给 utils_dualGraspPlanner.DualGraspSolver。
"""

#! /usr/bin/env python3
# -*- coding: utf-8 -*-

import logging, time, roslibpy, threading, sys, os, copy
import numpy as np
from typing import Any, Dict, List, Optional, Tuple

# 导入通用工具函数
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..', 'Utils'))
from Utils import Func

class NavSolver:
    """
      plan_grasp       — 根据当前物体位置计算机器人位置

    """

    def __init__(
        self,
        urdf_path: str,
        debug: bool = False,
        robot_type : str = "leju",
        **config_overrides,
    ):
        """
        **config_overrides: 可覆盖 DualGraspSolver.DEFAULT_CONFIG 中的任意参数，例如 hand_length=0.18, optimal_reach_ratio=0.70。
        """

        if debug:
            logging.getLogger().setLevel(logging.DEBUG)

        self.Func_tool = Func(log_level=logging.INFO, project_name='HeadController',urdf_path = urdf_path,
                              config=config_overrides or None, robot_type=robot_type)

        logging.info(f"初始化 DualGraspPlanner，URDF: {urdf_path}")

    def set_shelf_offset(self, x: float = 0.0, y: float = 0.0, z: float = 0.0):
        """当货架位置与建图时发生偏移，用此接口补偿，无需重启"""

        self.Func_tool.set_shelf_offset(x, y, z)

    def set_config(self, **kwargs):

        """
        运行时更新规划器参数，例如调整 hand_length 或 optimal_reach_ratio。
        Example:
            planner.update_config(hand_length=0.18, safe_min_dist=0.25)
        """
        self.Func_tool.update_config(**kwargs)

    def get_grasp_position(self, ObjP_list: Optional[List[Dict[Any, Any]]], split: int = 5) -> List[Dict[str, Any]]:

        assert ObjP_list is not None and len(ObjP_list) > 0, "ObjP_list cannot be empty"
        assert split >= 1, "split must be >= 1"

        split = len(ObjP_list) if split > len(ObjP_list) else split
        used = [False] * len(ObjP_list)
        result: List[Dict[str, Any]] = []

        # 主循环：只要还有未抓取物体，就继续规划
        while True:

            unused_indices = [idx for idx, flag in enumerate(used) if not flag]
            if not unused_indices:
                logging.warning("当前无要抓取的物体，退出当前循环")
                break

            # 内层范围：从剩余未使用物体中选择最多 split 个
            window = unused_indices[:split]

            # 匹配 window 中第一个对象与其他对象的双手机会
            primary_idx = window[0]
            primary_obj = ObjP_list[primary_idx]
            paired = False

            for cand_idx in window[1:]:

                cand_obj = ObjP_list[cand_idx]
                dual_result = self.Func_tool.solve_dual(primary_obj['position'], cand_obj['position'])
                logging.warning(f"primary_obj: {primary_obj}, cand_obj: {cand_obj}, dual_result: {dual_result}")

                if dual_result is not None:
                    # 反推真实物体字典（优先使用 dual_result 内给出的 left_object/right_object）
                    logging.warning("可以进行双手抓取---------")
                    assert 'left_object' in dual_result and 'right_object' in dual_result, "双手规划结果必须包含 'left_object' 和 'right_object' 字段"
                    
                    dr_left = dual_result['left_object']

                    if self.Func_tool.match_obj(dr_left, primary_obj):
                        left_obj = primary_obj
                        right_obj = cand_obj
                    else:
                        left_obj = cand_obj
                        right_obj = primary_obj

                    result.append({
                        'type': 'dual',
                        'robot_position': dual_result['robot_position'],
                        'left_object': left_obj,
                        'right_object': right_obj,
                        'left_hand': 'left',
                        'right_hand': 'right',
                    })
                    used[primary_idx] = True
                    used[cand_idx] = True
                    paired = True
                    break

            if paired:
                continue

            # 如果 primary 物体与 window 中其它对象都不支持双手，则 primary 单手处理
            logging.warning("进行单手抓取机器人位置计算---------")
            robot_pos, left, right = self.Func_tool.solve_single(primary_obj['position'])
            if left or right:
                result.append({
                    'type': 'single',
                    'robot_position': robot_pos,
                    'object': primary_obj,
                    'hand': 'left' if left else 'right',
                })
            else:
                result.append({'type': 'unreachable', 'object': primary_obj})

            used[primary_idx] = True

        return result

if __name__ == "__main__":

    DEFAULT_CONFIG: Dict[str, Any] = {

        'hand_length':                 0.135,
        'safe_min_dist':               0.20,

        # 升降柱行程 = shoulder_height_max - shoulder_height_min
        'shoulder_height_min':         0.65,
        'shoulder_height_max':         1.35,

        'optimal_reach_ratio':         0.65,
        'min_reach_ratio':             0.15,
        'max_reach_ratio':             0.95,

        'robot_base_height':           0.0,

        # ── 双手协同约束 ──
        'dual_grasp_max_y_diff':       0.80,
        'dual_grasp_max_x_diff':       0.15,
        'dual_grasp_max_z_diff':       0.15,
        'dual_grasp_min_y_separation': 0.10,

        # ── 底盘硬件偏置 ──
        'x_bias':                      -0.0,
        'x_extra_offset':              -0.0,

        # ── 货架偏置 ──
        'shelf_offset_x': 0.0,
        'shelf_offset_y': 0.0,
        'shelf_offset_z': 0.0,
    }
    OBJECTS_LIST: List[Dict[str, Any]] = [
    # {'id': 16, 'position': [0.5, 0.20, 0.5]},
    {'id': 18, 'position':  [0.5, -0.20, 1.8, 0.0, 0.0, 0.0]},
    ]

    # URDF_PATH = os.path.join(os.path.dirname(__file__), "..", "urdf", "urdf_arm.urdf")
    URDF_PATH = "r1_pro_with_hand.urdf"
    planner = NavSolver(urdf_path=URDF_PATH, config_overrides=DEFAULT_CONFIG)

    # 示例运行：使用有效物体坐标
    result = planner.get_grasp_position(ObjP_list=OBJECTS_LIST)
    print(result)
