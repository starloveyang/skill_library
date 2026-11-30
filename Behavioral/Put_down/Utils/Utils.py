"""
通用工具函数库
提供日志配置、时间戳、停止判断、等待条件和安全关闭功能
"""

from asyncio.log import logger
import csv
import logging
import random
import time
import math
from matplotlib import axis
import numpy as np
from math import pi
from scipy.spatial.transform import Rotation as R
from typing import Any, Dict, List, Optional, Tuple
from pyquaternion import Quaternion

class Func:
    """手臂末端控制基础类，提供日志配置、时间戳生成、停止判断和安全关闭等通用功能"""
    
    def __init__(self, x: float = 0.0, y: float = 0.0, z: float = 0.0,
                 roll: float = 0.0, pitch: float = 0.0, yaw: float = 0.0,
                 frame_id: str = "torso_link4", pos_tol: float = 0.1,
                 orient_tol: float = 0.5, timeout: float = 5.0,
                 loop_freq: float = 0.2, log_level=logging.INFO, project_name=None):
        self.x = x
        self.y = y
        self.z = z
        self.roll = roll
        self.pitch = pitch
        self.yaw = yaw
        self.frame_id = frame_id
        self.pos_tol = pos_tol
        self.orient_tol = orient_tol
        self.timeout = timeout
        self.loop_freq = loop_freq
        self.log_level = log_level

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
        logging.warning("*************************当前是 Grab_Up 控制工具类*************************")

    def to_tuple(self) -> Tuple[float, ...]:
        """将Func实例的属性转换为元组，方便传递给其他函数"""
        return (self.x, self.y, self.z, self.roll, self.pitch, self.yaw, self.frame_id, self.pos_tol, self.orient_tol, self.timeout, self.loop_freq)

    def copy(self, **kwargs) -> "Func":
        """创建一个新的Func实例,属性值可以通过kwargs覆盖"""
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
            log_level=kwargs.get("log_level", getattr(self, 'log_level', logging.INFO)),
        )

    def biased_random(self, min:float, max:float):
        
        # 生成两个[0, 1]的均匀分布随机数并取平均
        # 这会形成一个三角分布，中间值概率最高
        u1 = random.random()
        u2 = random.random()
        normalized_value = (u1 + u2) / 2.0

        # 将[0, 1]范围映射到[box_height, max_z]
        random_height = min + normalized_value * (max - min)

        return random_height
    
    def safe_close(self, connection_obj, close_method='close', connection_name: str = "连接"):
        """
        安全关闭连接对象
        
        Args:
            connection_obj: 连接对象
            close_method: 关闭方法名
            connection_name: 连接名称（用于日志）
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

    # 坐标系转换
    def transform_pose(self, pose: dict, transform: dict) -> dict:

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
    
    def parse_pose_stamped(self, msg: Dict[str, Any]):

        try:
            pose = msg["pose"]
            position = pose["position"]
            orientation = pose.get("orientation", {"x": 0.0, "y": 0.0, "z": 0.0, "w": 1.0})
            
            logging.warning(f"当前的x,y,z分别是{float(position["x"])},{float(position["y"])},{float(position["z"])}")

            pose_data = {
                "x": float(position["x"]),
                "y": float(position["y"]),
                "z": float(position["z"]),
                "qx": float(orientation.get("x", 0.0)),
                "qy": float(orientation.get("y", 0.0)),
                "qz": float(orientation.get("z", 0.0)),
                "qw": float(orientation.get("w", 1.0))}

        except (KeyError, TypeError, ValueError) as exc:
            pass

        return pose_data
    
