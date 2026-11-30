"""
通用工具函数库
提供日志配置、时间戳、停止判断、等待条件和安全关闭功能
"""

import csv
import logging
import time
import numpy as np
import random
from datetime import datetime
from typing import Any, Dict, List, Optional
from scipy.spatial import KDTree
from scipy.optimize import minimize_scalar
from pathlib import Path

class Func:
    """语义导航工具类"""

    def __init__(self):

        logging.warning("*************************当前是语义导航工具类*************************")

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
     
    def check_stop(self, current_positions: List[float], tolerances: float, description: str = "位置到达") -> dict[str:float]:
        """判断是否到达目标位置
        
        Args:
            current_positions: 当前位置列表
            tolerances: 容差
            description: 描述信息
            
        Returns:
            到达位置返回空字典
        """

        adjust_pose = {}

        if len(current_positions) == 0 or len(tolerances) ==0 :
            logging.error(f"{description}：目标位置数量({len(current_positions)})或者容差数量({len(tolerances)})等于0")
            return False, adjust_pose
        
        if current_positions[0] <= tolerances[0] and abs(current_positions[1]) <= tolerances[1] and abs(current_positions[5]) <= tolerances[2]:
            logging.info(f"{description}已到达目标位置")
            return True, adjust_pose
        
        if round(float(current_positions[0]), 3)  > tolerances[0]:
            
            adjust_pose["x"] = round(float(current_positions[0]) - tolerances[0], 3)  

        if abs(round(float(current_positions[1]), 3)) > tolerances[1]:
           adjust_pose["y"] = round(float(current_positions[1]), 2) * 0.45
        
        if abs(round(float(current_positions[5]), 2)) > tolerances[2]:

            adjust_pose["z"] = round(float(current_positions[5]), 2) / 2

        return False, adjust_pose