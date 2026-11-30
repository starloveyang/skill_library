#! /usr/bin/env python3
# -*- coding: utf-8 -*-

import logging, time, roslibpy, threading, sys, os, math
from typing import Optional, Dict, Any
from datetime import datetime

# 导入通信类
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..', '..', 'Communication'))
from Connect_Ros import ConnectRos

# 导入通用工具函数
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..', 'Utils'))
from Utils import Func

class ForceFeedback:

    def __init__(self, ros_host: str = '192.168.1.239', ros_port: int = 9091, ros_connect: bool = True, ros=None):
        
        # 初始化工具函数
        self.Func_tool = Func(log_level=logging.INFO, project_name='ForceFeedback')

        # 创建ROS连接
        self.ros_connection = ConnectRos(ros_host=ros_host, ros_port=ros_port, ros_connect=ros_connect, ros=ros)
        if not self.ros_connection.connect_flag:
            logging.error("ROS连接失败")
            raise RuntimeError("ROS连接失败，无法初始化控制器")

        # 初始化力反馈数据存储
        self.left_arm_force = None
        self.right_arm_force = None
        
        # 初始化状态锁和紧急停止标志
        self.state_lock = threading.Lock()
        self.localization_lock = threading.Lock()

        # 初始化ROS话题和服务
        self._init_topics_and_services()

        logging.info("✅ 力反馈控制器初始化完成")

    def _init_topics_and_services(self):
        """初始化ROS话题发布者与订阅者"""
        # 订阅左臂力反馈
        self.ros_connection.create_subscriber(
            topic='/hdas/feedback_left_arm_wrench',
            message_type='geometry_msgs/msg/WrenchStamped',
            callback=self._left_arm_callback
        )
        
        # 订阅右臂力反馈
        self.ros_connection.create_subscriber(
            topic='/hdas/feedback_right_arm_wrench',
            message_type='geometry_msgs/msg/WrenchStamped',
            callback=self._right_arm_callback
        )

    def _left_arm_callback(self, msg):
        """左臂力反馈回调函数"""
        with self.state_lock:
            self.left_arm_force = msg

    def _right_arm_callback(self, msg):
        """右臂力反馈回调函数"""
        with self.state_lock:
            self.right_arm_force = msg

    def get_current_status(self, timeout: Optional[float] = 30) -> dict:
        """
        获取当前力反馈状态
        
        Returns:
            dict: 包含左右臂力反馈数据的字典
        """
        wait_count = 0
        while (not self.left_arm_force or not self.right_arm_force) and wait_count < timeout:
            logging.info(f"等待力反馈数据...({wait_count+1}/30)")
            if wait_count > timeout:
                logging.warning("等待力反馈数据超时")
                return None
            time.sleep(0.1)
            wait_count += 1

        with self.state_lock:
            with self.localization_lock:
                status = {
                    "left_arm": self.left_arm_force if self.left_arm_force else {},
                    "right_arm": self.right_arm_force if self.right_arm_force else {}
                }

        return status

    def get_force_data(self, timeout: Optional[float] = 30) -> dict:
        """
        获取力反馈数据
        Args:
            timeout (Optional[float]): 等待力反馈数据的超时时间，默认为30秒
        Returns:
            dict: 包含左右臂力反馈数据的字典
        """
        # 获取当前力反馈状态
        raw_status = self.get_current_status(timeout=timeout)

        if not raw_status['left_arm'] or not raw_status['right_arm']:
            logging.warning("力反馈数据不完整")
            return {}
        
        def header_value(msg: Dict[str, Any], field: str, default=None):
            header = msg.get('header') if isinstance(msg, dict) else None
            if not isinstance(header, dict):
                return default
            return header.get(field, default)

        try:
            logging.debug("力反馈数据完整")
            processed_status = {
                "left_arm": {
                    "frame_id": str(header_value(raw_status['left_arm'], 'frame_id', '')).strip().strip('/'),
                    "stamp": header_value(raw_status['left_arm'], 'stamp'),
                    "force_x": raw_status['left_arm']['wrench']['force']['x'],
                    "force_y": raw_status['left_arm']['wrench']['force']['y'],
                    "force_z": raw_status['left_arm']['wrench']['force']['z'],
                    "torque_x": raw_status['left_arm']['wrench']['torque']['x'],
                    "torque_y": raw_status['left_arm']['wrench']['torque']['y'],
                    "torque_z": raw_status['left_arm']['wrench']['torque']['z']
                },
                "right_arm": {
                    "frame_id": str(header_value(raw_status['right_arm'], 'frame_id', '')).strip().strip('/'),
                    "stamp": header_value(raw_status['right_arm'], 'stamp'),
                    "force_x": raw_status['right_arm']['wrench']['force']['x'],
                    "force_y": raw_status['right_arm']['wrench']['force']['y'],
                    "force_z": raw_status['right_arm']['wrench']['force']['z'],
                    "torque_x": raw_status['right_arm']['wrench']['torque']['x'],
                    "torque_y": raw_status['right_arm']['wrench']['torque']['y'],
                    "torque_z": raw_status['right_arm']['wrench']['torque']['z']
                }
            }
            logging.debug(f"完整力反馈数据:{processed_status}")

            return processed_status
            
        except KeyError as e:
            logging.error(f"力反馈数据结构错误: {e}")
            logging.error(f"原始数据: {raw_status}")
            return {}

    def close(self):
        """关闭ROS连接并释放资源"""
        self.Func_tool.safe_close(self.ros_connection, 'close', "ROS连接")
        logging.info("控制器已关闭，ROS连接终止")

# 使用示例
if __name__ == '__main__':
    # 创建力反馈控制器
    force_feedback = ForceFeedback(ros_host='192.168.1.233', ros_port=9091)
    
    try:
        while True:
            # 获取力反馈数据
            logging.info(f"力反馈真实时间：{datetime.now()}")
            result = force_feedback.get_force_data(timeout=30)
            time.sleep(1)

    finally:
        # 关闭连接
        force_feedback.close()
