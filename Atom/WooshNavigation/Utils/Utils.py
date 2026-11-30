"""
底盘控制通用工具函数库
提供日志配置、单位转换、消息构造等通用功能
"""

import logging, time, threading, math
from typing import Dict, Any, Tuple

class Func:
    """底盘控制工具函数库"""

    def __init__(self, log_level=logging.INFO, project_name=None):
        self.setup_logging(log_level, project_name=project_name)
        logging.warning("*************************当前是导航控制工具类*************************")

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

    def utils_yaw_to_quaternion(self, yaw: float) -> Tuple[float, float, float, float]:
        """
        将偏航角（弧度）转换为四元数
        :param yaw: 偏航角 (rad)
        :return: (qx, qy, qz, qw)
        """
        yaw = math.radians(yaw)
        qx = 0.0
        qy = 0.0
        qz = math.sin(yaw / 2.0)
        qw = math.cos(yaw / 2.0)
        return qx, qy, qz, qw

    def utils_quaternion_to_yaw(self, qx: float, qy: float, qz: float, qw: float) -> float:
        """
        从四元数转换为偏航角（弧度）

        :return: 偏航角 (rad)
        """
        # 计算偏航角 (yaw)
        siny_cosp = 2 * (qw * qz + qx * qy)
        cosy_cosp = 1 - 2 * (qy * qy + qz * qz)
        yaw = math.atan2(siny_cosp, cosy_cosp)
        return yaw

    def wait_for_localization(
        self,
        localization_received: bool = False,
        localization_available: bool = False,
        timeout: float = 3.0
    ) -> bool:
        start_time = time.time()
        wait_count = 0
        while not localization_received and (time.time() - start_time) < timeout:
            logging.info(f"等待定位数据...({wait_count+1}/{int(timeout*10)})")
            time.sleep(0.1)
            wait_count += 1
        
        if localization_received:
            if localization_available:
                logging.info("✅ 成功获取有效定位数据")
            else:
                logging.warning("⚠️  获取到定位数据但无效，默认使用积分模式")
        else:
            logging.warning("⚠️  未获取到定位数据，将使用积分模式")

    def stop_motion(self, now_time, publishers):
        """停止所有运动"""
        
        stop_msg =  {
            "header": {
                "frame_id": "base_link",
                "stamp": {"sec": now_time.secs, "nanosec": now_time.nsecs}
            },
            "twist": {
                "linear": {"x": 0.0, "y": 0.0, "z": 0.0},
                "angular": {"x": 0.0, "y": 0.0, "z": 0.0}
            }
        }
        for i in range(10):
            publisher = publishers.get('/motion_target/target_speed_chassis')
            if publisher:
                publisher.publish(stop_msg)
            time.sleep(0.02)
