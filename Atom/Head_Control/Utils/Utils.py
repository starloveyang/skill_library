"""
通用工具函数库
提供日志配置、时间戳、停止判断、等待条件和安全关闭功能
"""

import csv
import logging
import time
from typing import Any, Dict, List, Optional

class Func:
    """头部控制工具类"""

    def __init__(self, log_level=logging.INFO, project_name=None):
        self.setup_logging(log_level, project_name=project_name)
        logging.warning("*************************当前是头部控制工具类*************************")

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

    def check_stop(self, current_positions, target_positions: List[float], tolerances: List[float], description: str = "位置到达") -> bool:
        """判断是否到达目标位置
        
        Args:
            current_positions: 当前位置列表
            target_positions: 目标位置列表
            tolerances: 容差列表
            description: 描述信息
            
        Returns:
            bool: 是否全部到达目标位置
        """

        if len(current_positions) != len(target_positions):
            logging.error(f"{description}：目标位置数量({len(target_positions)})与容差数量({len(tolerances)})不匹配")
            return False

        # 计算每个关节的误差
        errors = [abs(current_positions[i] - target_positions[i]) for i in range(len(target_positions))]
        
        # 记录误差信息
        error_str = ", ".join([f"关节{i+1}={errors[i]:.4f}" for i in range(len(errors))])
        logging.info(f"{description}误差：{error_str}")

        # 检查是否所有关节都到达目标
        all_reached = all(errors[i] <= tolerances[i] for i in range(len(target_positions)))
        
        if all_reached:
            logging.info(f"{description}已到达目标位置")
        
        return all_reached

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

    def create_timestamp_message(self) -> Dict[str, Any]:
        """创建时间戳消息
        
        Returns:
            Dict[str, Any]: 时间戳消息字典
        """
        now = time.time()
        secs = int(now)
        nanosecs = int((now - secs) * 1e9)
                
        return {
            "stamp": {
                "secs": secs,
                "nsecs": nanosecs
            },
            'frame_id': 'world'
        }