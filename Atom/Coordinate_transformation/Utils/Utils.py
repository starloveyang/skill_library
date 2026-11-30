"""
通用工具函数库
提供日志配置、时间戳、停止判断、等待条件和安全关闭功能
"""

import csv
import logging
import time
import numpy as np
from typing import Any, Dict, List, Optional
from pyquaternion import Quaternion

class Func:
    """夹爪控制工具类"""

    def __init__(self, log_level=logging.INFO):
        self.setup_logging(log_level)
        logging.warning("*************************当前是坐标变换控制工具类*************************")
    def setup_logging(self, log_level=logging.INFO, log_format=None):
        """配置日志格式
        
        Args:
            log_level: 日志级别
            log_format: 日志格式字符串
        """
        if log_format is None:
            log_format = '%(asctime)s - %(name)s - %(levelname)s - %(filename)s:%(lineno)d - %(message)s'
        
        logging.basicConfig(level=log_level,format=log_format)

    
    @staticmethod
    def rotation_matrix(r_x: float, r_y: float, r_z: float) -> np.ndarray:
        """根据欧拉角（绕X、Y、Z轴的旋转）计算旋转矩阵（纯numpy实现）"""
        Rx = np.array([[1, 0, 0],
                       [0, np.cos(r_x), -np.sin(r_x)],
                       [0, np.sin(r_x), np.cos(r_x)]])
        Ry = np.array([[np.cos(r_y), 0, np.sin(r_y)],
                       [0, 1, 0],
                       [-np.sin(r_y), 0, np.cos(r_y)]])
        Rz = np.array([[np.cos(r_z), -np.sin(r_z), 0],
                       [np.sin(r_z), np.cos(r_z), 0],
                       [0, 0, 1]])
        return np.dot(Rz, np.dot(Ry, Rx))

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

    def normalize_frame_name(self, frame_name):
        """统一坐标系名称，消除前导/尾随斜杠差异"""
        if frame_name is None:
            return None
        return str(frame_name).strip().strip('/')
    
    def quaternion_to_euler(self, qx: float, qy: float, qz: float, qw: float) -> tuple:
        
        """
            将四元数转换为欧拉角
        Returns:
            tuple: (roll, pitch, yaw) 单位：弧度
        """

        q = Quaternion(w=qw, x=qx, y=qy, z=qz)
        yaw, pitch, roll = q.yaw_pitch_roll
        return roll, pitch, yaw
    
    def inverse_transform(self, transform: Dict[str, Any]) -> Dict[str, Any]:
        """计算逆变换"""

        rot = Quaternion(w=transform['rotation']['w'], x=transform['rotation']['x'],
                        y=transform['rotation']['y'], z=transform['rotation']['z'])
        trans = np.array([transform['translation']['x'], 
                         transform['translation']['y'], 
                         transform['translation']['z']])
        
        rot_inv = rot.inverse
        trans_inv = -rot_inv.rotate(trans)
        
        return {
            "translation": {"x": float(trans_inv[0]), "y": float(trans_inv[1]), "z": float(trans_inv[2])},
            "rotation": {"x": float(rot_inv.x), "y": float(rot_inv.y), "z": float(rot_inv.z), "w": float(rot_inv.w)}
        }
    
    def pose_to_matrix(self, transformer_martix: list) -> np.ndarray:

        """将转换矩阵[x,y,z,rx,ry,rz] 转换为4x4变换矩阵（纯numpy实现）"""

        if len(transformer_martix) != 6:
            raise ValueError("转换矩阵必须是长度为6的列表：[x, y, z, rx, ry, rz]")

        x, y, z, rx, ry, rz = transformer_martix
        R = self.rotation_matrix(rx, ry, rz)
        T = np.eye(4)
        T[:3, :3] = R
        T[:3, 3] = [x, y, z]

        return T   
    
    def compute_chain_transform(self, first_transform, second_transform):
        
        """组合两个连续变换：A->B 与 B->C，得到 A->C"""
        first_rot = Quaternion(
            w=first_transform['rotation']['w'],
            x=first_transform['rotation']['x'],
            y=first_transform['rotation']['y'],
            z=first_transform['rotation']['z']
        )
        first_trans = np.array([
            first_transform['translation']['x'],
            first_transform['translation']['y'],
            first_transform['translation']['z']
        ])

        second_rot = Quaternion(
            w=second_transform['rotation']['w'],
            x=second_transform['rotation']['x'],
            y=second_transform['rotation']['y'],
            z=second_transform['rotation']['z']
        )
        second_trans = np.array([
            second_transform['translation']['x'],
            second_transform['translation']['y'],
            second_transform['translation']['z']
        ])

        composed_rot = second_rot * first_rot
        composed_trans = second_rot.rotate(first_trans) + second_trans

        return {
            "translation": {
                "x": composed_trans[0],
                "y": composed_trans[1],
                "z": composed_trans[2]
            },
            "rotation": {
                "x": composed_rot.x,
                "y": composed_rot.y,
                "z": composed_rot.z,
                "w": composed_rot.w
            }
        }

    def find_transform_path(self, source_frame: str, tf_cache):
        """基于 TF 缓存查找 source_frame 到 target_frame 的变换路径。"""

        current = source_frame
        visited = set()
        
        total_transform = {
            "translation": {"x": 0.0, "y": 0.0, "z": 0.0},
            "rotation": {"x": 0.0, "y": 0.0, "z": 0.0, "w": 1.0}
        }

        while True:

            if current in visited:
                return None
            
            visited.add(current)

            if current in tf_cache:
                parent = tf_cache[current]["parent_frame"]
                edge_transform = {
                    "translation": tf_cache[current]["translation"],
                    "rotation": tf_cache[current]["rotation"]
                }
                total_transform = self.compute_chain_transform(total_transform, edge_transform)
                current = parent
                continue
            break

        total_transform["root_frame"] = current
        return total_transform