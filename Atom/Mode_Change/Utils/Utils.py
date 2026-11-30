"""
通用工具函数库
提供日志配置、时间戳、停止判断、等待条件和安全关闭功能
"""

import csv
import logging
import time
from typing import Any, Dict, List, Optional

class Func:
    """模式切换控制工具类"""

    def __init__(self, log_level=logging.INFO, project_name=None):
        self.setup_logging(log_level, project_name=project_name)
        self.set_Mode()
        self.MPC_MODES : Optional[Dict[int, str]] = None
        self.Arm_MODES : Optional[Dict[int, str]] = None
        logging.warning("*************************当前是模式切换控制工具类*************************")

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

    def set_Mode(self):
        """设置模式"""
        
        logging.info(f"设置预设控制模式")

        self.MPC_MODES = {
        0: "NoControl - 无控制",
        1: "ArmOnly - 同时控制基座和手臂",
        2: "BaseOnly - 无控制",
        3: "BaseArm - 仅控制手臂，基座固定",
        4: "ArmEeOnly - 仅控制手臂末端"
        }

        self.Arm_MODES = {
            0: "NoControl - 保持姿势",
            1: "ArmOnly - 行走时自动摆手（auto_swing_arm）",
            2: "BaseOnly - 外部控制（external_control）",
        }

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
    
    def wait_for_condition(self, condition_func, timeout: float = 5.0, check_interval: float = 0.1, description: str = "条件") -> bool:
        """
        等待直到条件满足或超时
        
        参数:
            condition_func: 条件检查函数，返回bool
            timeout: 超时时间（秒）
            check_interval: 检查间隔（秒）
            description: 条件描述（用于日志）
        """

        start_time = time.time()
        while time.time() - start_time < timeout:
            if condition_func():
                elapsed = time.time() - start_time
                logging.info(f"{description}在{elapsed:.2f}s内满足")
                return True
            time.sleep(check_interval)
        logging.warning(f"等待{description}超时({timeout}s)")
        return False
    
    def write_diff_to_csv(self, left_diff, right_diff, filename='claw_diff.csv'):
        
        """将左右差值写入CSV文件"""

        file_exists = False
        try:
            with open(filename, 'r') as f:
                file_exists = True
        except FileNotFoundError:
            file_exists = False
        
        with open(filename, 'a', newline='') as f:
            writer = csv.writer(f)
            
            # 如果文件不存在，写入表头
            if not file_exists:
                writer.writerow(['left_diff', 'right_diff'])
            
            # 写入数据行
            writer.writerow([f"{left_diff:.2f}", f"{right_diff:.2f}"])

