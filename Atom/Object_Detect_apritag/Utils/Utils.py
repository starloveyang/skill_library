"""
通用工具函数库
提供日志配置、时间戳、停止判断、等待条件和安全关闭功能
"""

import csv
import logging
import math
import time
from typing import Any, Dict, List, Optional

class Func:
    """目标检测-二维码检测工具类"""

    def __init__(self, log_level=logging.INFO, project_name=None):
        self.setup_logging(log_level, project_name=project_name)
        self.set_Mode()
        self.MPC_MODES : Optional[Dict[int, str]] = None
        self.Arm_MODES : Optional[Dict[int, str]] = None
        logging.warning("*************************当前是AprilTag检测工具类*************************")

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

    def quaternion_to_euler(self, w: float, x: float, y: float, z: float) -> float:
        """
        将四元数转换为欧拉角（yaw）。
        :param w, x, y, z: 四元数的分量。
        :return: 以度为单位的yaw角。
        """
        siny_cosp = 2 * (w * x + y * z)
        cosy_cosp = 1 - 2 * (x**2 + y**2)
        yaw = math.atan2(siny_cosp, cosy_cosp)
        
        return math.degrees(yaw)
    
    def parse_tag_pose(self, detection_data: Dict[str, Any]):
        """
        从检测数据中解析姿态信息。
        :param detection_data: 单个AprilTag检测数据字典。
        :return: 解析后的位置和姿态信息。
        """
        pose_data = detection_data.get('pose', {})
        pose_with_covariance = pose_data.get('pose', {})
        pose = pose_with_covariance.get('pose', {})
        
        position = pose.get('position', {})
        orientation = pose.get('orientation', {})
        
        pos_x = position.get('x', 0.0)
        pos_y = position.get('y', 0.0)
        pos_z = position.get('z', 0.0)
        
        orient_x = orientation.get('x', 0.0)
        orient_y = orientation.get('y', 0.0)
        orient_z = orientation.get('z', 0.0)
        orient_w = orientation.get('w', 1.0)
        
        return pos_x, pos_y, pos_z, orient_x, orient_y, orient_z, orient_w

