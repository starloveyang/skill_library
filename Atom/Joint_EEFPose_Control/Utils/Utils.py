"""
通用工具函数库
提供日志配置、时间戳、停止判断、等待条件和安全关闭功能
"""


from asyncio.log import logger
import csv
import logging
import time
import math
from matplotlib import axis
import numpy as np
from math import pi
from scipy.spatial.transform import Rotation as R
from typing import Any, Dict, List, Optional, Tuple
from dataclasses import dataclass
from pyquaternion import Quaternion


@dataclass
class Func:
    """手臂末端控制基础类，提供日志配置、时间戳生成、停止判断和安全关闭等通用功能"""
    x: float = 0.0
    y: float = 0.0
    z: float = 0.0
    roll: float = 0.0
    pitch: float = 0.0
    yaw: float = 0.0
    frame_id: str = "torso_link4"
    pos_tol: float = 0.1
    orient_tol: float = 0.5
    timeout: float = 5.0
    loop_freq: float = 0.2

    def __post_init__(self):
        pass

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
        logging.warning("*************************当前是手臂末端控制工具类*************************")


    def to_tuple(self) -> Tuple[float, ...]:
        """将Func实例的属性转换为元组，方便传递给其他函数"""
        return (self.x, self.y, self.z, self.roll, self.pitch, self.yaw, self.frame_id, self.pos_tol, self.orient_tol, self.timeout, self.loop_freq)

    def copy(self, **kwargs) -> "Func":
        """创建一个新的Func实例，属性值可以通过kwargs覆盖"""
        return Func(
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
            log_level=kwargs.get("log_level", self.log_level),
        )

    def check_stop(self, current_positions:dict, target_positions: dict, pos_tol: float, orient_tol: float, description: str = "位置到达") -> bool:
        """判断是否到达目标位置
        
        Args:
            current_positions: 当前位置列表
            target_positions: 目标位置列表
            pos_tol: 位置容差
            orient_tol: 姿态容差
            description: 描述信息
            
        Returns:
            bool: 是否全部到达目标位置
        """

        if len(current_positions) != len(target_positions):
            logging.error(f"{description}：目标位置数量({len(target_positions)})不匹配")
            return False
        
        pos_error, orient_error = self.calculate_pose_error(current_pose=current_positions, target_pose=target_positions)

        logging.info(f"误差：位置={pos_error:.4f}m | 姿态={orient_error:.4f}rad")

        # 判断是否到达目标
        scuccess = False
        if pos_error <= pos_tol and orient_error <= orient_tol:
            logging.info(f"{description}已到达目标位置")
            scuccess = True

        return scuccess

    def safe_close(self, connection_obj, close_method='close', connection_name: str = "连接"):
        """安全关闭连接对象
        
        Args:
            connection_obj: 连接对象
            close_method: 关闭方法名
            connection_name: 连接名称
        """
        try:
            if connection_obj is None:
                logging.warning(f"{connection_name}对象为None，无需关闭")
                return
            if hasattr(connection_obj, close_method):
                close_func = getattr(connection_obj, close_method)
                if callable(close_func):
                    close_func()
                    logging.info(f"{connection_name}已关闭")
            else:
                logging.warning(f"{connection_name}没有{close_method}方法")
        except Exception as e:
            logging.error(f"关闭{connection_name}时出错: {e}")

    def create_timestamp_message(self, frame_id: str) -> Dict[str, Any]:
        """创建时间戳消息

        Args:
            frame_id: 帧ID

        Returns:
            Dict[str, Any]: 时间戳消息字典
        """
        now = time.time()
        secs = int(now)
        nanosecs = int((now - secs) * 1e9)
                
        return {
            "stamp": {
                "secs": secs,
                "nanosec": nanosecs
            },
            'frame_id': frame_id
        }
    
    def quaternion_to_euler(self, qx: float, qy: float, qz: float, qw: float) -> Tuple[float, float, float]:
        """四元数转欧拉角（与标准逻辑对齐）"""
        q = Quaternion(w=qw, x=qx, y=qy, z=qz)
        yaw, pitch, roll = q.yaw_pitch_roll
        return roll, pitch, yaw

    def euler_to_quaternion(self, euler_angles: List[float], seq :str ='xyz') -> np.ndarray:
        """欧拉角转四元数（与标准逻辑对齐）"""
        euler_angles = np.asarray(euler_angles, dtype=np.float64)
        euler_rad = np.radians(euler_angles)
        rot = R.from_euler(seq.upper(), euler_rad, degrees=False)
        quat = rot.as_quat()

        logging.warning(f"欧拉角转四元数，输入：{euler_angles}，输出：{quat}")

        target_quat = np.array([0.0, -0.70682518, 0.0, 0.70738827], dtype=np.float64)
        if np.dot(quat, target_quat) < 0:
            quat = -quat
        return quat
    
    def sim_euler_to_quaternion(euler_angles: List[float], seq='xyz') -> np.ndarray:
        """欧拉角转四元数（与标准逻辑对齐，仿真使用）"""
        roll, pitch, yaw = euler_angles
        cy = math.cos(yaw * 0.5)
        sy = math.sin(yaw * 0.5)
        cp = math.cos(pitch * 0.5)
        sp = math.sin(pitch * 0.5)
        cr = math.cos(roll * 0.5)
        sr = math.sin(roll * 0.5)

        qw = cr * cp * cy + sr * sp * sy
        qx = sr * cp * cy - cr * sp * sy
        qy = cr * sp * cy + sr * cp * sy
        qz = cr * cp * sy - sr * sp * cy
        quat = np.asarray([qx,qy,qz,qw])

        target_quat = np.array([0.0, -0.70682518, 0.0, 0.70738827], dtype=np.float64)
        if np.dot(quat, target_quat) < 0:
            quat = -quat
        return quat
    
    @staticmethod
    def calculate_pose_error(current_pose: dict, target_pose: dict) -> Tuple[float, float]:
        pos_current = np.array([
            current_pose['position']['x'],
            current_pose['position']['y'],
            current_pose['position']['z']
        ])
        pos_target = np.array([
            target_pose['position']['x'],
            target_pose['position']['y'],
            target_pose['position']['z']
        ])
        pos_error = np.linalg.norm(pos_current - pos_target)

        quat_current = np.array([
            current_pose['orientation']['x'],
            current_pose['orientation']['y'],
            current_pose['orientation']['z'],
            current_pose['orientation']['w']
        ])
        quat_target = np.array([
            target_pose['orientation']['x'],
            target_pose['orientation']['y'],
            target_pose['orientation']['z'],
            target_pose['orientation']['w']
        ])
        quat_current = quat_current / np.linalg.norm(quat_current)
        quat_target = quat_target / np.linalg.norm(quat_target)
        dot_product = np.clip(np.dot(quat_current, quat_target), -1.0, 1.0)
        orient_error = 2 * np.arccos(np.abs(dot_product))

        return pos_error, orient_error
    
    def parse_stamp(self, stamp: dict) -> Optional[float]:
        """解析时间戳字典，支持不同格式的时间戳"""
        if "sec" in stamp and "nanosec" in stamp:
            return stamp["sec"] + stamp["nanosec"] / 1e9
        elif "secs" in stamp and "nsecs" in stamp:
            return stamp["secs"] + stamp["nsecs"] / 1e9
        logging.warning(f"时间戳格式不支持：{stamp}")
        return None
    
    def transform_pose(self, pose: dict, transform: dict) -> dict:
        """将 pose 从原坐标系变换到目标坐标系"""

        pos = np.array([pose['position']['x'],
                        pose['position']['y'],
                        pose['position']['z']])
        quat = np.array([pose['orientation']['x'],
                         pose['orientation']['y'],
                         pose['orientation']['z'],
                         pose['orientation']['w']])

        t_pos = np.array(transform['position'])
        t_quat = np.array(transform['orientation'])

        rot = R.from_quat(t_quat)
        new_pos = rot.apply(pos) + t_pos
        new_quat = (rot * R.from_quat(quat)).as_quat()

        new_pose = {
            "pose": {
                "position": {"x": new_pos[0], "y": new_pos[1], "z": new_pos[2]},
                "orientation": {"x": new_quat[0], "y": new_quat[1], "z": new_quat[2], "w": new_quat[3]}
            }
        }
        return new_pose
    
class CartesianPolynomialTrajectoryGeneratorFunc:
    """笛卡尔五次多项式轨迹生成器，提供顺序插值和非顺序插值两种模式"""

    def __init__(self):
        self.t = np.linspace(0, 1, 1000)

    def fifth_order_polynomial(self, s: float, s0: float, s1: float) -> float:
        """五次多项式插值核心公式"""
        a0 = s0
        a1 = 0
        a2 = 0
        a3 = 10 * (s1 - s0)
        a4 = -15 * (s1 - s0)
        a5 = 6 * (s1 - s0)
        return a0 + a1*s + a2*(s**2) + a3*(s**3) + a4*(s**4) + a5*(s**5)

    def calculate_num_points(self, start_pose:Func, target_pose:Func, step_distance: float, max_num_points: int) -> int:
        dx = abs(target_pose.x - start_pose.x)
        dy = abs(target_pose.y - start_pose.y)
        dz = abs(target_pose.z - start_pose.z)
        
        if step_distance <= 0:
            step_distance = 0.01
            logging.warning("插值间隔≤0，自动设为0.01m")
        
        nx = max(1, int(np.ceil(dx / step_distance)))
        ny = max(1, int(np.ceil(dy / step_distance)))
        nz = max(1, int(np.ceil(dz / step_distance)))
        
        num_points = max(nx, ny, nz)
        min_num_points = 5
        num_points = max(num_points, min_num_points)
        num_points = min(num_points, max_num_points)
        
        logging.info(
            f"自动计算插值点数：dx={dx:.3f}m, dy={dy:.3f}m, dz={dz:.3f}m → "
            f"各轴点数(nx={nx}, ny={ny}, nz={nz}) → 最终点数={num_points} "
            f"(间隔={step_distance}m，上限={max_num_points})"
        )
        return num_points

    def generate_cartesian_trajectory(
        self,
        start_pose: Func,
        target_pose: Func,
        num_points: Optional[int] = None,
        speed: float = 0.05,
        axis_order: str = "xyz",
        sequential: bool = True,
        step_distance: float = 0.01,
        max_num_points: int = 100
    ) -> List[Func]:
        """生成笛卡尔五次多项式轨迹"""
        if num_points is None:
            num_points = self.calculate_num_points(start_pose, target_pose, step_distance, max_num_points)
        
        if num_points < 5:
            num_points = 5
        
        axis_order = axis_order.lower()
        logging.info(
            f"生成笛卡尔五次多项式轨迹：点数={num_points}，速度={speed}m/s，"
            f"轴顺序={axis_order}，顺序插值={sequential}"
        )
        
        trajectory = []
        s_list = np.linspace(0, 1, num_points)
        
        if not sequential:
            x_vals = [self.fifth_order_polynomial(s, start_pose.x, target_pose.x) for s in s_list]
            y_vals = [self.fifth_order_polynomial(s, start_pose.y, target_pose.y) for s in s_list]
            z_vals = [self.fifth_order_polynomial(s, start_pose.z, target_pose.z) for s in s_list]
            roll_vals = [self.fifth_order_polynomial(s, start_pose.roll, target_pose.roll) for s in s_list]
            pitch_vals = [self.fifth_order_polynomial(s, start_pose.pitch, target_pose.pitch) for s in s_list]
            yaw_vals = [self.fifth_order_polynomial(s, start_pose.yaw, target_pose.yaw) for s in s_list]
            for i in range(num_points):
                trajectory.append(
                    Func(
                        x=x_vals[i], y=y_vals[i], z=z_vals[i],
                        roll=roll_vals[i], pitch=pitch_vals[i], yaw=yaw_vals[i],
                        frame_id=start_pose.frame_id
                    )
                )
            return trajectory
        
        axis_time_ranges = {
            axis_order[0]: (0.0, 1/3),
            axis_order[1]: (1/3, 2/3),
            axis_order[2]: (2/3, 1.0)
        }
        
        current_x = start_pose.x
        current_y = start_pose.y
        current_z = start_pose.z
        
        for s in s_list:
            pose_x = start_pose.x
            pose_y = start_pose.y
            pose_z = start_pose.z
            
            axis1 = axis_order[0]
            t1_start, t1_end = axis_time_ranges[axis1]
            if s >= t1_start and s <= t1_end:
                s_axis = (s - t1_start) / (t1_end - t1_start)
                if axis1 == "x":
                    pose_x = self.fifth_order_polynomial(s_axis, start_pose.x, target_pose.x)
                    current_x = pose_x
                elif axis1 == "y":
                    pose_y = self.fifth_order_polynomial(s_axis, start_pose.y, target_pose.y)
                    current_y = pose_y
                elif axis1 == "z":
                    pose_z = self.fifth_order_polynomial(s_axis, start_pose.z, target_pose.z)
                    current_z = pose_z
            elif s > t1_end:
                if axis1 == "x":
                    pose_x = target_pose.x
                    current_x = pose_x
                elif axis1 == "y":
                    pose_y = target_pose.y
                    current_y = pose_y
                elif axis1 == "z":
                    pose_z = target_pose.z
                    current_z = pose_z
            
            axis2 = axis_order[1]
            t2_start, t2_end = axis_time_ranges[axis2]
            if s >= t2_start and s <= t2_end:
                s_axis = (s - t2_start) / (t2_end - t2_start)
                if axis2 == "x":
                    pose_x = self.fifth_order_polynomial(s_axis, current_x, target_pose.x)
                elif axis2 == "y":
                    pose_y = self.fifth_order_polynomial(s_axis, current_y, target_pose.y)
                elif axis2 == "z":
                    pose_z = self.fifth_order_polynomial(s_axis, current_z, target_pose.z)
            elif s > t2_end:
                if axis2 == "x":
                    pose_x = target_pose.x
                elif axis2 == "y":
                    pose_y = target_pose.y
                elif axis2 == "z":
                    pose_z = target_pose.z
            
            axis3 = axis_order[2]
            t3_start, t3_end = axis_time_ranges[axis3]
            if s >= t3_start and s <= t3_end:
                s_axis = (s - t3_start) / (t3_end - t3_start)
                if axis3 == "x":
                    pose_x = self.fifth_order_polynomial(s_axis, current_x, target_pose.x)
                elif axis3 == "y":
                    pose_y = self.fifth_order_polynomial(s_axis, current_y, target_pose.y)
                elif axis3 == "z":
                    pose_z = self.fifth_order_polynomial(s_axis, current_z, target_pose.z)
            elif s > t3_end:
                if axis3 == "x":
                    pose_x = target_pose.x
                elif axis3 == "y":
                    pose_y = target_pose.y
                elif axis3 == "z":
                    pose_z = target_pose.z
            
            roll = self.fifth_order_polynomial(s, start_pose.roll, target_pose.roll)
            pitch = self.fifth_order_polynomial(s, start_pose.pitch, target_pose.pitch)
            yaw = self.fifth_order_polynomial(s, start_pose.yaw, target_pose.yaw)
            
            trajectory.append(
                Func(
                    x=pose_x, y=pose_y, z=pose_z,
                    roll=roll, pitch=pitch, yaw=yaw,
                    frame_id=start_pose.frame_id
                )
            )
        
        return trajectory
    
class CartesianCircleTrajectoryGeneratorFunc:
    """笛卡尔空间圆弧插值生成器"""

    def __init__(self, center: Tuple[float, float, float], normal: Tuple[float, float, float] = (0, 0, 1)):
        self.center = np.array(center)
        self.normal = np.array(normal) / np.linalg.norm(normal)

    def generate_cartesian_trajectory(
        self,
        start_pose: Func,
        target_pose: Func,
        num_points: Optional[int] = None,
        speed: float = 0.05,
        axis_order: str = "xyz",
        sequential: bool = True,
        step_distance: float = 0.01,
        max_num_points: int = 100
    ) -> List[Func]:
        if num_points is None:
            start_pos = np.array([start_pose.x, start_pose.y, start_pose.z])
            target_pos = np.array([target_pose.x, target_pose.y, target_pose.z])
            
            r1 = np.linalg.norm(start_pos - self.center)
            r2 = np.linalg.norm(target_pos - self.center)
            r = (r1 + r2) / 2 if abs(r1 - r2) > 0.001 else r1
            
            v1 = start_pos - self.center
            v2 = target_pos - self.center
            v1 = v1 / np.linalg.norm(v1)
            v2 = v2 / np.linalg.norm(v2)
            angle = np.arccos(np.clip(np.dot(v1, v2), -1.0, 1.0))
            if np.cross(v1, v2).dot(self.normal) < 0:
                angle = 2 * pi - angle
            
            arc_length = r * angle
            if step_distance <= 0:
                step_distance = 0.01
            
            num_points = max(5, int(np.ceil(arc_length / step_distance)))
            num_points = min(num_points, max_num_points)
            
            logging.info(
                f"圆弧轨迹自动计算点数：半径={r:.3f}m，圆心角={angle:.2f}rad，弧长={arc_length:.3f}m → "
                f"点数={num_points}（间隔={step_distance}m，上限={max_num_points}）"
            )
        
        if num_points < 5:
            num_points = 5
        
        start_pos = np.array([start_pose.x, start_pose.y, start_pose.z])
        target_pos = np.array([target_pose.x, target_pose.y, target_pose.z])
        
        r1 = np.linalg.norm(start_pos - self.center)
        r2 = np.linalg.norm(target_pos - self.center)
        if abs(r1 - r2) > 0.001:
            logging.warning("起始/目标点到圆心距离不一致，自动调整为平均半径")
            r = (r1 + r2) / 2
        else:
            r = r1
        
        v1 = start_pos - self.center
        v2 = target_pos - self.center
        v1 = v1 / np.linalg.norm(v1)
        v2 = v2 / np.linalg.norm(v2)
        
        angle = np.arccos(np.clip(np.dot(v1, v2), -1.0, 1.0))
        if np.cross(v1, v2).dot(self.normal) < 0:
            angle = 2 * pi - angle
        
        angles = np.linspace(0, angle, num_points)
        trajectory = []
        for i, theta in enumerate(angles):
            rot = R.from_rotvec(theta * self.normal)
            current_pos = self.center + rot.apply(v1 * r)
            
            roll = start_pose.roll + (target_pose.roll - start_pose.roll) * i / (num_points - 1)
            pitch = start_pose.pitch + (target_pose.pitch - start_pose.pitch) * i / (num_points - 1)
            yaw = start_pose.yaw + (target_pose.yaw - start_pose.yaw) * i / (num_points - 1)
            
            trajectory.append(
                Func(
                    x=current_pos[0], y=current_pos[1], z=current_pos[2],
                    roll=roll, pitch=pitch, yaw=yaw,
                    frame_id=start_pose.frame_id,
                    pos_tol = 0.1,
                    timeout= 10.0
                )
            )
        
        logging.info(f"生成笛卡尔圆弧轨迹：圆心={self.center}, 半径={r:.3f}m, 角度={angle:.2f}rad")
        return trajectory
