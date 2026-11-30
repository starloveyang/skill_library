"""
通用工具函数库
提供日志配置、时间戳、停止判断、等待条件和安全关闭功能
"""

import csv
import logging
import time
import numpy as np
from typing import Any, Dict, List, Optional

class Func:
    """夹爪控制工具类"""

    def __init__(self, log_level=logging.INFO, project_name=None):
        self.setup_logging(log_level, project_name=project_name)
        logging.warning("*************************当前是手臂控制工具类*************************")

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

    def create_timestamp_message(self, frame_world) -> Dict[str, Any]:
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
    
    def check_stop(self, current_positions: List[float], target_positions: List[float], tolerances: float, description: str = "位置到达") -> bool:
        """判断是否到达目标位置
        
        Args:
            current_positions: 当前位置列表
            target_positions: 目标位置列表
            tolerances: 容差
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
        all_reached = all(errors[i] <= tolerances for i in range(len(target_positions)))
        
        if all_reached:
            logging.info(f"{description}已到达目标位置")
        
        return all_reached
    
    @staticmethod
    def generate_joint_trajectory(start_joints: List[float], target_joints: List[float], num_points: int = 50) -> List[List[float]]:
        if num_points < 2:
            num_points = 2
        if len(start_joints) != len(target_joints):
            raise ValueError("起始/目标关节数量不一致")

        joint_trajectory = []
        for i in range(num_points):
            ratio = i / (num_points - 1)
            joint_pos = [
                start_joints[j] + ratio * (target_joints[j] - start_joints[j])
                for j in range(len(start_joints))
            ]
            joint_trajectory.append(joint_pos)
        return joint_trajectory
    
    @staticmethod
    def calculate_Differences(filename='arm_differences.csv', published_positions=None, actual_positions=None):
        """计算 发布的控制角度 与 实际测量的角度 的差值并写入CSV文件"""
        if not published_positions or not actual_positions:
            print("错误: 数据不完整")
            return
        if len(published_positions) != len(actual_positions):
            print(f"错误: 数据长度不匹配")
            return
        # 计算差值
        differences = []
        for pub_val, act_val in zip(published_positions, actual_positions):
            diff = act_val - pub_val
            differences.append(diff)
        # 写入CSV文件
        file_exists = False
        try:
            with open(filename, 'r') as f:
                file_exists = True
        except FileNotFoundError:
            file_exists = False

        with open(filename, 'a', newline='') as f:
            writer = csv.writer(f)
            # 如果文件不存在，写入表头, 目前设置的数据写入是追加格式, 如果有其他需要，可以修改'a'
            if not file_exists:
                header = ['l_arm_pitch', 'l_arm_roll', 'l_arm_yaw', 'l_forearm_pitch', 
                        'l_hand_yaw', 'l_hand_pitch', 'l_hand_roll',
                        'r_arm_pitch', 'r_arm_roll', 'r_arm_yaw', 'r_forearm_pitch',
                        'r_hand_yaw', 'r_hand_pitch', 'r_hand_roll']
                writer.writerow(header)
            
            # 1. 先添加控制指令
            row_cmd = []
            for cmd in published_positions:
                row_cmd.append(f"{cmd:.6f}")
            writer.writerow(row_cmd)
            
            # 第二行：写入实际测量数据
            row_act = []
            for act in actual_positions:
                row_act.append(f"{act:.6f}")
            writer.writerow(row_act)
            
            # 第三行：写入差值数据
            row_diff = []
            for diff in differences:
                row_diff.append(f"{diff:.6f}") 
            writer.writerow(row_diff) 
            
            # 第四行：写入空行
            row = []
            writer.writerow(row)  # 这行应该删除，因为row是空列表
        
        print(f"差值已写入 {filename}")

    @staticmethod
    def angle_to_rad(angle):
        """角度转弧度"""
        return angle * np.pi / 180

    @staticmethod
    def rad_to_angle(rad):
        """弧度转角度"""
        return rad * 180 / np.pi

