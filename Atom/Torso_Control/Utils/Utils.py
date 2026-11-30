"""
躯干控制通用工具函数库
提供日志配置、单位转换、数据记录、连接管理等通用功能
"""

from fileinput import filename
import logging, csv, time, os
import numpy as np

from typing import List, Dict, Any

class Func:
    """躯干控制工具类"""

    def __init__(self, log_level=logging.INFO, project_name=None):
        self.setup_logging(log_level, project_name=project_name)
        logging.warning("*************************当前是躯干控制工具类*************************")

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

    def angle_to_rad(self, angle):
        """角度转弧度"""
        if isinstance(angle, (list, tuple)):
            return [a * np.pi / 180 for a in angle]
        
        else:
            return angle * np.pi / 180

    def rad_to_angle(self, rad):
        """弧度转角度"""

        if isinstance(rad, (list, tuple)):
            if len(rad) == 1:
                return rad[0] * 180 / np.pi
            return [r * 180 / np.pi for r in rad]
        else:
            return rad * 180 / np.pi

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

        if len(target_positions) != len(tolerances) or len(current_positions) != len(target_positions):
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

    def create_timestamp_message(self) -> Dict[str, Any]:
        
        """创建带时间戳的消息字典"""
        now = time.time()
        secs = int(now)
        nanosecs = int((now - secs) * 1e9)
        
        return {
            "stamp": {
                "sec": secs,
                "nanosec": nanosecs
            }
        }

    def calculate_differences(self, published_positions: List[float], actual_positions: List[float], filename: str = 'differences.csv',
                         append_mode: bool = True) -> List[float]:
        
        """计算并发布位置与实际位置的差值, 保存到CSV文件
        
        Args:
            published_positions: 发布的位置列表
            actual_positions: 实际位置列表
            filename: 输出文件名
            append_mode: 是否追加模式
        """

        if len(published_positions) != len(actual_positions):
            raise ValueError(f"错误: 数据长度不匹配 (发布:{len(published_positions)}, 实际:{len(actual_positions)})")
        
        # 计算差值
        differences = [act - pub for pub, act in zip(published_positions, actual_positions)]
        
        # 确定文件写入模式
        file_exists = os.path.exists(filename)
        mode = 'a' if append_mode else 'w'
        
        with open(filename, mode, newline='') as f:
            writer = csv.writer(f)
            
            # 如果文件不存在或覆盖模式，写入表头
            if not file_exists or not append_mode:
                header = [f'axis_{i}' for i in range(len(published_positions))]
                writer.writerow(header)
            
            # 写入控制指令
            row_cmd = [f"{cmd:.6f}" for cmd in published_positions]
            writer.writerow(row_cmd)
            
            # 写入实际测量数据
            row_act = [f"{act:.6f}" for act in actual_positions]
            writer.writerow(row_act)
            
            # 写入差值
            row_diff = [f"{diff:.6f}" for diff in differences]
            writer.writerow(row_diff)
            
            # 添加空行分隔
            writer.writerow([])
        
        print(f"差值已写入 {filename}")
        return differences
    
    def validate_parameters(self, params: Dict[str, Any], required_fields: List[str], param_name: str = "参数") -> bool:
        
        """验证参数是否包含必需字段
        
        Args:
            params: 参数字典
            required_fields: 必需字段列表
            param_name: 参数名称（用于错误提示）
        """
        missing_fields = [field for field in required_fields if field not in params]
        
        if missing_fields:
            logging.error(f"{param_name}缺少以下字段: {missing_fields}")
            return False
        
        return True
    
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
    
    def clamp_value(self, value: float, min_val: float, max_val: float, value_name: str = "值") -> float:
        """
        将值限制在指定范围内
        
        参数:
            value: 需要限制的值
            min_val: 最小值
            max_val: 最大值
            value_name: 值的名称（用于警告日志）
        """
        if value < min_val:
            logging.warning(f"{value_name}({value})小于最小值{min_val}，已限制")
            return min_val
        elif value > max_val:
            logging.warning(f"{value_name}({value})大于最大值{max_val}，已限制")
            return max_val
        return value
    
    def retry_operation(self, operation_func, max_retries: int = 3, retry_interval: float = 1.0, operation_name: str = "操作") -> Any:
        """
        重试执行操作
        
        参数:
            operation_func: 要执行的操作函数
            max_retries: 最大重试次数
            retry_interval: 重试间隔（秒）
            operation_name: 操作名称（用于日志）
        """
        for attempt in range(1, max_retries + 1):
            try:
                result = operation_func()
                if result is not None:
                    logging.info(f"{operation_name}在第{attempt}次尝试成功")
                    return result
            except Exception as e:
                logging.warning(f"{operation_name}第{attempt}次尝试失败: {e}")
            
            if attempt < max_retries:
                time.sleep(retry_interval)
        
        logging.error(f"{operation_name}在{max_retries}次尝试后仍然失败")
        return None
