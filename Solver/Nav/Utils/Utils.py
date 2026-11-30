"""
通用工具函数库
提供日志配置、时间戳、停止判断、等待条件和安全关闭功能
"""

import csv, logging, time, os, copy
import numpy as np
import xml.etree.ElementTree as ET
from typing import Any, Dict, List, Optional, Tuple

class Func:
    """Solver内部控制解算工具类"""

    DEFAULT_CONFIG: Dict[str, Any] = {

        'hand_length':                 0.135,
        'safe_min_dist':               0.20,

        # 升降柱行程 = shoulder_height_max - shoulder_height_min
        'shoulder_height_min':         1.35,
        'shoulder_height_max':         1.85,

        'optimal_reach_ratio':         0.85,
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

        # ── 机器人当前 yaw（世界坐标系，弧度制） ──
        'robot_current_yaw_rad': 0.0,
    }

    def __init__(self, urdf_path: str, log_level = logging.INFO, project_name :str = None, config: Optional[Dict[str, Any]] = None, 
                 robot_type:str = "galaxea"):
        
        # 设定logging
        self.setup_logging(log_level, project_name=project_name)

        # 抽取URDF
        self.urdf_path = urdf_path
        self.joints: Dict[str, Dict[str, Any]] = {}
        self._parse_urdf()

        self.config: Dict[str, Any] = {**self.DEFAULT_CONFIG, **(config or {})}

        self.shelf_offset = np.array([
            self.config['shelf_offset_x'],
            self.config['shelf_offset_y'],
            self.config['shelf_offset_z'],
        ])

        # 根据不同的机器人进行解析，默认星海图

        if robot_type == "galaxea":

            self._extract_robot_params_Galaxea()
        
        elif robot_type == "leju":
            self._extract_robot_params_Leju()
        
    def _parse_urdf(self):

        if not os.path.exists(self.urdf_path):
            raise FileNotFoundError(f"URDF文件不存在: {self.urdf_path}")

        tree = ET.parse(self.urdf_path)
        root = tree.getroot()

        for joint in root.findall('joint'):
            name = joint.get('name')
            joint_data: Dict[str, Any] = {'name': name, 'type': joint.get('type'),}

            origin = joint.find('origin')
            if origin is not None:
                xyz = origin.get('xyz', '0 0 0')
                joint_data['origin_xyz'] = np.array([float(v) for v in xyz.split()])

            else:
                joint_data['origin_xyz'] = np.zeros(3)

            limit = joint.find('limit')
            if limit is not None:
                joint_data['limit_lower'] = float(limit.get('lower', -3.14))
                joint_data['limit_upper'] = float(limit.get('upper', 3.14))

            else:
                joint_data['limit_lower'] = -3.14
                joint_data['limit_upper'] = 3.14

            self.joints[name] = joint_data
    
    def _extract_robot_params_Galaxea(self):

        """
        从 URDF 解析运动学参数。
        关键逻辑（对照 OptimalStancePlanner_last.py）：
          1. 从底盘到肩部的关节链提取初始肩部位置（X, Y, Z）。
          2. 肩部 Z 作为 **初始肩高**（升降柱未动时的绝对高度）。
          3. 根据用户指定的肩高范围 [shoulder_height_min, shoulder_height_max]，
             反推升降柱行程 lift_min / lift_max。
          4. 臂长 = 关节链长度 + hand_length（夹爪修正）。
        """

        # 1. 躯干关节链（从底盘到躯干顶部）
        torso_chain = ['torso_joint1', 'torso_joint2', 'torso_joint3', 'torso_joint4']
        torso_offset = np.sum([self.get_joint_origin(j) for j in torso_chain], axis=0)

        # 2. 肩部初始绝对位置（URDF 默认姿态，即升降柱在某一固定位置时）
        self.left_shoulder_base = (
                self.get_joint_origin('left_arm_base_joint') +
                self.get_joint_origin('left_arm_joint1') +
                torso_offset
        )
        self.right_shoulder_base = (
                self.get_joint_origin('right_arm_base_joint') +
                self.get_joint_origin('right_arm_joint1') +
                torso_offset
        )
        # 初始肩高（URDF 默认姿态下的绝对肩高）
        self.avg_shoulder_height_base = (self.left_shoulder_base[2] + self.right_shoulder_base[2]) / 2

        # 3. 根据用户指定的肩高范围推导升降柱行程
        #    lift_value 表示相对于初始肩高的升降量
        #    实际肩高 = avg_shoulder_height_base + lift_value
        #    肩高范围 = [shoulder_height_min, shoulder_height_max]
        #    ∴ lift_min = shoulder_height_min - avg_shoulder_height_base
        #      lift_max = shoulder_height_max - avg_shoulder_height_base
        self.shoulder_height_min = self.config['shoulder_height_min']
        self.shoulder_height_max = self.config['shoulder_height_max']

        self.lift_min = self.shoulder_height_min - self.avg_shoulder_height_base
        self.lift_max = self.shoulder_height_max - self.avg_shoulder_height_base
        self.lift_stroke = self.lift_max - self.lift_min

        # 4. 臂长计算（含夹爪有效长度）
        left_joints = [
            'left_arm_joint1', 'left_arm_joint2', 'left_arm_joint3', 'left_arm_joint4',
            'left_arm_joint5', 'left_arm_joint6', 'left_arm_joint7', 'L_hand_base_joint',
        ]
        right_joints = [
            'right_arm_joint1', 'right_arm_joint2', 'right_arm_joint3', 'right_arm_joint4',
            'right_arm_joint5', 'right_arm_joint6', 'right_arm_joint7', 'R_hand_base_joint',
        ]

        def _sum_arm(joints: List[str]) -> float:

            total = self.config['hand_length']

            for jn in joints[1:]:
                origin = self.get_joint_origin(jn)
                total += abs(origin[2]) if abs(origin[2]) > 0.01 else np.linalg.norm(origin)

            return total

        self.left_arm_length  = _sum_arm(left_joints)
        self.right_arm_length = _sum_arm(right_joints)
        self.avg_arm_length = (self.left_arm_length + self.right_arm_length) / 2
        self.shoulder_width = abs(self.left_shoulder_base[1] - self.right_shoulder_base[1])

        logging.info(
            f"运动学参数提取完成:\n"
            f"  左臂有效长={self.left_arm_length:.4f}m  右臂有效长={self.right_arm_length:.4f}m\n"
            f"  平均臂长={self.avg_arm_length:.4f}m  肩宽={self.shoulder_width:.4f}m\n"
            f"  初始肩高(URDF)={self.avg_shoulder_height_base:.4f}m\n"
            f"  肩高绝对范围=[{self.shoulder_height_min:.2f}, {self.shoulder_height_max:.2f}]m\n"
            f"  升降行程=[{self.lift_min:.4f}, {self.lift_max:.4f}]m (相对初始肩高)"
        )

    def _extract_robot_params_Leju(self):

        """
        从 URDF 解析运动学参数。
        关键逻辑（对照 OptimalStancePlanner_last.py）：
          1. 从底盘到肩部的关节链提取初始肩部位置（X, Y, Z）。
          2. 肩部 Z 作为 **初始肩高**（升降柱未动时的绝对高度）。
          3. 根据用户指定的肩高范围 [shoulder_height_min, shoulder_height_max]，
             反推升降柱行程 lift_min / lift_max。
          4. 臂长 = 关节链长度 + hand_length（夹爪修正）。
        """
        p = self.urdf_parser

        # 躯干高度偏移（根据 URDF chassis joint 决定，当前默认 0）
        torso_offset = np.array([0.0, 0.0, 0.4545])

        self.left_shoulder_pos  = p.get_joint_origin('l_arm_pitch') + torso_offset
        self.right_shoulder_pos = p.get_joint_origin('r_arm_pitch') + torso_offset

        left_joints  = ['l_arm_pitch', 'l_arm_roll', 'l_arm_yaw', 'l_foream',
                        'l_hand_yaw',  'l_hand_roll', 'l_hand_pitch']
        right_joints = ['r_arm_pitch', 'r_arm_roll', 'r_arm_yaw', 'r_foream',
                        'r_hand_yaw',  'r_hand_roll', 'r_hand_pitch']

        def _sum_arm(joints: List[str]) -> float:

            total = self.config['hand_length']
            for jn in joints[1:]:

                origin = p.get_joint_origin(jn)
                total += abs(origin[2]) if abs(origin[2]) > 0.01 else np.linalg.norm(origin)

            return total

        self.left_arm_length  = _sum_arm(left_joints)
        self.right_arm_length = _sum_arm(right_joints)
        self.avg_arm_length   = (self.left_arm_length + self.right_arm_length) / 2

        self.avg_shoulder_height = (self.left_shoulder_pos[2] + self.right_shoulder_pos[2]) / 2
        self.shoulder_width = abs(self.left_shoulder_pos[1] - self.right_shoulder_pos[1])

        logging.info(f"运动学参数提取完成: "
                    f"左臂={self.left_arm_length:.4f}m  右臂={self.right_arm_length:.4f}m  "
                    f"肩高={self.avg_shoulder_height:.4f}m  肩宽={self.shoulder_width:.4f}m")


    def _calc_world_yaw_rad(self, relative_grasp_yaw_rad: float) -> float:

        """按 test.py 同样逻辑：世界 yaw = 当前机器人 yaw + 相对抓取 yaw（弧度制）"""

        robot_current_yaw_rad = float(self.config.get('robot_current_yaw_rad', 0.0))
        return robot_current_yaw_rad + relative_grasp_yaw_rad

    def _apply_shelf_offset(self, pos: list) -> np.ndarray:
        """将货架偏置量叠加到物体坐标上"""
        return np.array(pos) + self.shelf_offset

    def _calculate_lift_and_shoulder(self, target_z: float) -> Tuple[float, float]:

        """
        根据目标物体 Z 坐标，计算最优肩高和对应的升降值。
        逻辑与 OptimalStancePlanner_last._calculate_robot_position_with_lift 一致：
          1. 理想肩高 = 物体 Z（让肩部与物体同高最舒适）
          2. 裁剪到 [shoulder_height_min, shoulder_height_max]
          3. lift_value = optimal_shoulder_z - avg_shoulder_height_base
          4. 裁剪 lift_value 到 [lift_min, lift_max]，再反推实际肩高
        Returns:
            (lift_value, actual_shoulder_z)
        """
        optimal_shoulder_z = float(np.clip(
            target_z, self.shoulder_height_min, self.shoulder_height_max
        ))

        lift_value = optimal_shoulder_z - self.avg_shoulder_height_base
        lift_value = float(np.clip(lift_value, self.lift_min, self.lift_max))

        actual_shoulder_z = self.avg_shoulder_height_base + lift_value

        return lift_value, actual_shoulder_z

    def _calc_optimal_horizontal_distance(self, obj_pos: np.ndarray, current_z: float, reach_ratio: Optional[float] = None) -> float:

        """
        根据物体位置与手臂伸展比例，计算机器人到物体的水平距离（沿机器人前向轴）。
        """
        ratio = reach_ratio or self.config['optimal_reach_ratio']

        reach = self.avg_arm_length * ratio

        vertical_diff = obj_pos[2] - current_z

        if abs(vertical_diff) < reach * 0.99:
            horizontal = np.sqrt(max(0.0, reach ** 2 - vertical_diff ** 2))
        else:
            horizontal = reach * 0.20

        return float(np.clip(
            horizontal,
            self.config['safe_min_dist'],
            self.avg_arm_length * 0.90))

    def _calc_optimal_robot_x(self, obj_pos: np.ndarray, current_z: float, reach_ratio: Optional[float] = None) -> float:

        """
        保留兼容性：计算当前世界坐标系下的最优 X。
        """
        horizontal = self._calc_optimal_horizontal_distance(obj_pos, current_z, reach_ratio)
        raw_x = obj_pos[0] - horizontal
        return raw_x + self.config['x_bias'] + self.config['x_extra_offset']

    def _build_robot_position(self, ref_pos: np.ndarray, current_z:float, reach_ratio: Optional[float] = None, relative_grasp_yaw_rad = 0.0) -> np.ndarray:
        """
        基于参考位置（单物体坐标 或 双物体中点）生成 [x, y, z, yaw] 底盘位置。
          - x/y：机器人站位应沿当前朝向在物体前方中心线上
          - z：升降柱目标高度（当前实现固定为 0.0）
          - yaw：世界坐标系下的机器人朝向
        """
        
        logging.warning(f"current ratio is {reach_ratio}")

        horizontal = self._calc_optimal_horizontal_distance(obj_pos=ref_pos, current_z=current_z, reach_ratio=reach_ratio)
        world_yaw_rad = self._calc_world_yaw_rad(relative_grasp_yaw_rad=relative_grasp_yaw_rad)
        logging.info(world_yaw_rad)
        forward = np.array([np.cos(world_yaw_rad), np.sin(world_yaw_rad)])
        
        robot_xy = ref_pos[:2] - horizontal * forward
        robot_xy[0] += self.config['x_bias'] + self.config['x_extra_offset']

        # TODO z的求解方法有待深究
        # lift_z = self._compute_lift_height(ref_pos[2])
        # return np.array([robot_xy[0], robot_xy[1], lift_z, world_yaw_rad])
        return np.array([robot_xy[0], robot_xy[1], 0.0, world_yaw_rad])

        # return np.array([robot_xyxy, ref_pos[1], 0.0, 0.0])

    def _try_reach_adjust(self, robot_pos: np.ndarray, ref_pos: np.ndarray, check_fn, current_z) -> np.ndarray:

        """
        当初始站位无法满足可达性时，在多个伸展比例下搜索备选站位。
        check_fn(robot_pos) -> bool，表示当前站位是否满足要求。
        返回调整后的站位（若所有候选均失败，返回原站位）。
        """

        search_ratios = [0.68, 0.70, 0.65, 0.75, 0.60, 0.80]

        for ratio in search_ratios:
            
            robot_pos = self._build_robot_position(ref_pos, reach_ratio=ratio, current_z=current_z, relative_grasp_yaw_rad=ref_pos[5])
            
            left_ok, right_ok = check_fn(robot_pos)

            if left_ok or right_ok:
                logging.warning(f"站位调整成功，reach_ratio={ratio:.2f}")
                return robot_pos, left_ok, right_ok

        return robot_pos, False, False

    def _can_dual_grasp(self, obj1_pos: np.ndarray, obj2_pos: np.ndarray) -> Tuple[bool, str]:

        """
        约束条件：
          - X（深度）差 ≤ dual_grasp_max_x_diff
          - Z（高度）差 ≤ dual_grasp_max_z_diff
          - dual_grasp_min_y_separation ≤ Y（左右）差 ≤ dual_grasp_max_y_diff
          - 两物体须分列中线左右两侧（一左一右）
        Returns:
            (feasible, reason_str)
        """

        cfg = self.config

        x_diff = abs(obj1_pos[0] - obj2_pos[0])
        y_diff = abs(obj1_pos[1] - obj2_pos[1])
        z_diff = abs(obj1_pos[2] - obj2_pos[2])

        if x_diff > cfg['dual_grasp_max_x_diff']:
            return False, f"X差异过大: {x_diff:.3f}m > {cfg['dual_grasp_max_x_diff']}m"

        if y_diff > cfg['dual_grasp_max_y_diff']:
            return False, f"Y距离过远: {y_diff:.3f}m > {cfg['dual_grasp_max_y_diff']}m"

        if y_diff < cfg['dual_grasp_min_y_separation']:
            return False, f"Y距离过近: {y_diff:.3f}m < {cfg['dual_grasp_min_y_separation']}m"

        if z_diff > cfg['dual_grasp_max_z_diff']:
            return False, f"Z差异过大: {z_diff:.3f}m > {cfg['dual_grasp_max_z_diff']}m"

        mid_y = (obj1_pos[1] + obj2_pos[1]) / 2

        if (obj1_pos[1] > mid_y) == (obj2_pos[1] > mid_y):
            return False, "两物体位于同侧，无法左右手分配"

        return True, "满足双手抓取约束"

    @staticmethod
    def match_obj(dr_obj, candidate):
                        
        return np.allclose(np.array(dr_obj, dtype=float), np.array(candidate['position'], dtype=float))

    def setup_logging(self, log_level=logging.INFO, project_name=None, log_format=None):
        """
        配置日志格式
        
        Args:
            log_level: 日志级别
            project_name: 项目名称，如果提供则显示在日志中
            log_format: 日志格式字符串
        """
        if log_format is None:
            if project_name:
                log_format = '%(asctime)s - [%(project_name)s] - %(name)s - %(levelname)s - %(filename)s:%(lineno)d - %(message)s'
            else:
                log_format = '%(asctime)s - %(name)s - %(levelname)s - %(filename)s:%(lineno)d - %(message)s'
        
        # 创建自定义日志记录器以支持项目名称
        logger = logging.getLogger()
        logger.setLevel(log_level)
        
        # 清除已有的处理器
        for handler in logger.handlers[:]:
            logger.removeHandler(handler)
        
        # 创建控制台处理器
        console_handler = logging.StreamHandler()
        console_handler.setLevel(log_level)
        
        # 如果提供了项目名称，创建自定义格式化器
        if project_name:
            class ProjectNameFilter(logging.Filter):
                def filter(self, record):
                    record.project_name = project_name
                    return True
            
            console_handler.addFilter(ProjectNameFilter())
        
        formatter = logging.Formatter(log_format)
        console_handler.setFormatter(formatter)
        logger.addHandler(console_handler)

    def utils_format_plan(self, plan: List[Dict[str, Any]]) -> None:

        """将抓取计划以可读格式打印到控制台（仅供调试）"""
        for idx, step in enumerate(plan):

            if step['type'] == 'dual':
                pos = [round(v, 4) for v in step['robot_position']]
                logging.info(f"  站位: {pos}, 左手 → 物体{step['left_object']['id']}  {step['left_object']['position']}")
                logging.info(f"  右手 → 物体{step['right_object']['id']}  {step['right_object']['position']}")

            elif step['type'] == 'single':
                pos = [round(v, 4) for v in step['robot_position']]
                logging.info(f"  类型: 单手抓取 ({step['hand']}, 站位: {pos},物体{step['object']['id']}  {step['object']['position']}")

            elif step['type'] == 'unreachable':
                logging.warning(f"  类型: 无法抓取, 物体{step['object']['id']}  {step['object']['position']}")

            else:
                logging.error(f"  类型: 未知 ID={step.get('id')}")

    def get_joint_origin(self, joint_name: str) -> np.ndarray:
        """返回指定关节在父坐标系下的原点坐标（xyz）"""

        if joint_name in self.joints:
            return self.joints[joint_name]['origin_xyz'].copy()

        return np.array([0.0, 0.0, 0.0])

    def set_shelf_offset(self, x: float = 0.0, y: float = 0.0, z: float = 0.0):

        self.shelf_offset = np.array([x, y, z])
        logging.info(f"货架偏置已更新: x={x:.3f}m  y={y:.3f}m  z={z:.3f}m")

    def update_config(self, **kwargs):
        """运行时更新配置参数并重新推导依赖量"""
        self.config.update(kwargs)

        # 若手臂或肩高相关参数发生变化，需要重新提取
        need_reparse = any(
            k in kwargs for k in (
                'hand_length', 'shoulder_height_min', 'shoulder_height_max',
            )
        )
        if need_reparse:
            self._extract_robot_params()

        logging.info(f"配置已更新: {kwargs}")

    def check_arm_reachability(self, robot_pos: np.ndarray, obj_pos: np.ndarray, arm: str, current_shoulder_z: float) -> Tuple[bool, float]:
        """

        检查指定手臂（'left' 或 'right'）在给定底盘站位下能否抓取目标物体。
        Returns:
            (is_reachable, score)
            is_reachable: 是否可达
            score: 质量分数 [0, 1]，越高表示姿态越舒适
        """
        yaw = robot_pos[3] if len(robot_pos) > 3 else 0.0
        cos_yaw, sin_yaw = np.cos(yaw), np.sin(yaw)
        R = np.array([[cos_yaw, -sin_yaw, 0],
                      [sin_yaw,  cos_yaw, 0],
                      [0,        0,       1]])

        # 将物体位置转换到机器人本体坐标系
        local_obj = R.T @ (obj_pos[:3] - robot_pos[:3])
        
        if arm == 'left':
            shoulder_pos = np.array([self.left_shoulder_base[0],self.left_shoulder_base[1],current_shoulder_z])

        else:
            shoulder_pos = np.array([self.right_shoulder_base[0],self.right_shoulder_base[1],current_shoulder_z])

        arm_length   = self.left_arm_length   if arm == 'left' else self.right_arm_length

        dist_to_shoulder = np.linalg.norm(local_obj - shoulder_pos)
        min_reach = arm_length * self.config['min_reach_ratio']
        max_reach = arm_length * self.config['max_reach_ratio']

        # 基本可达条件：距离在范围内，且物体在机器人前方
        is_reachable = (min_reach < dist_to_shoulder < max_reach) and (local_obj[0] > 0.03)
        if not is_reachable:
            return False, 0.0

        optimal_dist = arm_length * self.config['optimal_reach_ratio']
        dist_score   = max(0.0, 1.0 - abs(dist_to_shoulder - optimal_dist) / (max_reach - min_reach))

        lat = local_obj[1]

        if arm == 'left':
            lateral_score = 0.5 + 0.5 * np.tanh(lat / 0.2)
        else:
            lateral_score = 0.5 - 0.5 * np.tanh(lat / 0.2)

        height_score = max(0.0, 1.0 - abs(local_obj[2] - shoulder_pos[2]) / 0.4)

        score = 0.35 * dist_score + 0.40 * lateral_score + 0.25 * height_score

        return True, float(np.clip(score, 0.0, 1.0))

    def solve_single(self, obj_position: list) -> Tuple[list, Optional[str], Optional[str]]:

        """
        Args:
            obj_position: 物体世界坐标 [x, y, z]
        Returns:
            (robot_position, left_hand, right_hand)
            robot_position: [x, y, lift_z, yaw]
            left_hand:  'left'  或 None
            right_hand: 'right' 或 None
        """

        if not (isinstance(obj_position, (list, tuple, np.ndarray)) and len(obj_position) >= 3):
            raise ValueError("obj_position must be a 3-element sequence [x, y, z], got: %r" % (obj_position,))
        
        obj_pos = np.array(obj_position)
        obj_pos[:3]  = self._apply_shelf_offset(obj_position[:3])

        # 1. 动态升降
        lift_value, shoulder_z = self._calculate_lift_and_shoulder(obj_pos[2])

        # 2. 初始站位
        robot_pos = self._build_robot_position(ref_pos=obj_pos, current_z=shoulder_z, relative_grasp_yaw_rad = obj_pos[5] )

        left_ok, left_score = self.check_arm_reachability(robot_pos, obj_pos, 'left', current_shoulder_z=shoulder_z)
        right_ok, right_score = self.check_arm_reachability(robot_pos, obj_pos, 'right', current_shoulder_z=shoulder_z)

        if left_ok and right_ok:

            left_ok, right_ok = (True, False) if (left_score - right_score) > 0 else (False, True)

        elif not left_ok and not right_ok:

            def _check(rp):
                
                left_ok, left_score = self.check_arm_reachability(rp, obj_pos, 'left', current_shoulder_z=shoulder_z)
                right_ok, right_score = self.check_arm_reachability(rp, obj_pos, 'right', current_shoulder_z=shoulder_z)
                
                if left_ok and right_ok:

                    left_ok, right_ok = (True, False) if (left_score - right_score) > 0 else (False, True)
                    
                return left_ok, right_ok

            robot_pos_new, left_new_ok, right_new_ok, = self._try_reach_adjust(robot_pos, obj_pos, _check, current_z=shoulder_z)

            if np.array_equal(robot_pos_new, robot_pos):
                logging.error("站位调整后仍无法同时可达，放弃规划")

            robot_pos = copy.deepcopy(robot_pos_new)
            
            left_ok = copy.deepcopy(left_new_ok)
            right_ok = copy.deepcopy(right_new_ok)

        return (
            robot_pos.tolist(),
            'left' if left_ok else None,
            'right' if right_ok else None,
        )

    def solve_dual(self, obj1_position: list, obj2_position: list) -> Optional[Dict[str, Any]]:

        """
        Args:
            obj1_position, obj2_position: 两个物体的世界坐标 [x, y, z]
        Returns:
            若可行，返回 Dict：
              {
                'robot_position': [x, y, lift_z, yaw],
                'left_object':    obj_position (Y 更大的物体，由左手抓取),
                'right_object':   obj_position (Y 更小的物体，由右手抓取),
                'left_hand':      'left',
                'right_hand':     'right',
                'left_score':     float,
                'right_score':    float,
              }
            若不可行，返回 None
        """
        obj1_pos = self._apply_shelf_offset(obj1_position)
        obj2_pos = self._apply_shelf_offset(obj2_position)

        feasible, reason = self._can_dual_grasp(obj1_pos, obj2_pos)

        if not feasible:
            logging.info(f"双手抓取不可行: {reason}")
            return None

        # 以两物体中点为参考位置规划底盘站位
        mid_pos = (obj1_pos + obj2_pos) / 2

        # 动态升降
        lift_value, shoulder_z = self._calculate_lift_and_shoulder(mid_pos[2])

        # 2. 初始站位
        robot_pos = self._build_robot_position(ref_pos=mid_pos, current_z=shoulder_z, relative_grasp_yaw_rad = mid_pos[5] )

        # 按 Y 坐标分配左右手（Y 大者在左）
        if obj1_pos[1] > obj2_pos[1]:
            left_pos,  right_pos  = obj1_pos,   obj2_pos
            left_orig, right_orig = obj1_position, obj2_position

        else:
            left_pos,  right_pos  = obj2_pos,   obj1_pos
            left_orig, right_orig = obj2_position, obj1_position

        # 去检查当前的底盘位置是否可行
        left_ok,  left_score  = self.check_arm_reachability(robot_pos, left_pos,  'left', current_shoulder_z=shoulder_z)
        right_ok, right_score = self.check_arm_reachability(robot_pos, right_pos, 'right', current_shoulder_z=shoulder_z)

        if not (left_ok and right_ok):
            
            def _check(rp):
                
                left_ok, left_score = self.check_arm_reachability(rp, left_pos, 'left', current_shoulder_z=shoulder_z)
                right_ok, right_score = self.check_arm_reachability(rp, right_pos, 'right', current_shoulder_z=shoulder_z)
                
                if left_ok and right_ok:
                    
                    return left_ok, right_ok
                
                return False, False

            robot_pos_new, left_new_ok, right_new_ok, = self._try_reach_adjust(robot_pos, mid_pos, _check, current_z=shoulder_z)

            if np.array_equal(robot_pos_new, robot_pos):
                logging.debug("双手站位调整后仍无法同时可达，放弃双手规划")

            robot_pos = copy.deepcopy(robot_pos_new)

        return {
            'robot_position': robot_pos.tolist(),
            'left_object':    left_orig,
            'right_object':   right_orig,
            'left_hand':      'left',
            'right_hand':     'right',
            'left_score':     left_score,
            'right_score':    right_score,
        }
