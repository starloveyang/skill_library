"""手臂控制模式设置脚本
通过rosbridge与ROS通信，调用服务设置手臂控制模式。
乐聚5代提供了两种方式的控制模式转换，建议使用第二种"""

import threading

from git import List
from pyparsing import Optional
import roslibpy
import logging
import time
import csv
import sys
import os
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..', '..', 'Communication'))
from Connect_Ros import ConnectRos

# 导入通用工具函数
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..', 'Utils'))
from Utils import Func

MODES = {
    "x": 0.0,
    "y": 0.0,
    "z": 0.3,
    "rx": 0.0,
    "ry": 0.0,
    "rz": 0.0}

class TorsoControl:

    def __init__(self, ros_host: str = '192.168.1.235', ros_port: int = 9091, ros_connect: bool = True, ros=None):
        
        # 初始化工具函数
        self.Func_tool = Func(log_level=logging.INFO, project_name='TorsoControl')

        # 创建ROS连接
        self.ros_connection = ConnectRos(ros_host=ros_host, ros_port=ros_port, ros_connect=ros_connect, ros=ros)
        if not self.ros_connection.connect_flag:
            logging.error("ROS连接失败")
            raise RuntimeError("ROS连接失败，无法初始化躯干控制器")

        # 状态变量
        self.torso_joint_state: Optional[dict] = None  # 躯干关节状态
        self.torso_status: Optional[dict] = None  # 躯干状态反馈

        self.subscribers = {}
        self.torso_service_control = {}

        self.state_lock = threading.Lock()

        # 初始化话题和服务
        self._init_topics_and_services()

    def _init_topics_and_services(self):
        '''初始化ros话题'''

        self.ros_connection.create_publisher(
            topic='/cmd_lb_torso_pose',
            message_type='geometry_msgs/Twist'
        )

        self.ros_connection.create_subscriber(
            topic='/mobile_manipulator/torso_target_6D',
            message_type='std_msgs/Float64MultiArray',
            callback=self._torso_joint_callback
        )

        self.torso_service_control = self.ros_connection.publishers.copy()
    
    def _torso_joint_callback(self, msg: dict):

        """躯干关节状态回调函数"""
        with self.state_lock:
            self.torso_joint_state = msg.get('data')

    def _create_msg(self, positions: List[float], velocities: List[float]) -> dict:
        """创建躯干控制消息"""
        
        timestamp = self.Func_tool.create_timestamp_message()
        assert len(positions) == 6 and len(velocities) == 6, "位置和速度列表必须包含6个元素"

        x = positions[0] if len(positions) > 0 else MODES['x']
        y = positions[1] if len(positions) > 1 else MODES['y']
        z = positions[2] if len(positions) > 2 else MODES['z']
        rx = positions[3] if len(positions) > 3 else MODES['rx']
        ry = positions[4] if len(positions) > 4 else MODES['ry']
        rz = positions[5] if len(positions) > 5 else MODES['rz']
              
        twist_msg = {

            "linear": {"x": float(x),"y": float(y), "z": float(z)},
            "angular": {"x": float(rx),"y": float(ry), "z": float(rz)}
            
        }
        return roslibpy.Message(twist_msg)
            
    def control_torso_joints(self, positions: List[float],
            speeds: List[float] = [1.0, 1.6, 1.4, 1.4, 1.0, 1.0],
            tolerances: List[float] = [0.02, 0.02, 0.02, 0.02, 0.02, 0.02], 
            timeout: float = 10.0, loop_period: float = 0.1) -> bool:
        """
        控制躯干关节移动到目标位置，并等待到达目标位置或超时
        
        Args:
            positions: 目标位置列表(6个关节)
            speeds: 目标速度列表(6个关节)
            tolerances: 容差列表(6个关节)
            timeout: 超时时间(秒)
            loop_period: 检查间隔(秒)
        
        Returns:
            bool: 是否在超时前到达目标位置
        """

        if len(positions) != 6 or len(speeds) != 6 or len(tolerances) != 6:
            logging.error("躯干控制参数长度必须为6(六关节)")
            return False

        msg = self._create_msg(positions=positions, velocities=speeds)

        # 发布控制消息
        publisher = self.torso_pub.get('/cmd_lb_torso_pose')
        if publisher:
            publisher.publish(msg)
            logging.info(f"躯干关节移动到: 位置={positions}, 速度={speeds}")
        else:
            logging.error("未找到躯干控制publisher")
            return False
        
        # 等待到达目标位置
        start_time = time.time()
        success = False
        
        while time.time() - start_time < timeout:

            current_positions = self.get_torso_positions()
            
            if self.Func_tool.check_stop(
                current_positions=current_positions,
                target_positions=positions,
                tolerances=tolerances,
                description="躯干关节控制"
            ):
                elapsed = time.time() - start_time
                logging.info(f"躯干关节控制在{elapsed:.2f}s内完成")
                success = True
                break
            
            time.sleep(loop_period)
        
        if not success:
            elapsed = time.time() - start_time
            logging.warning(f"躯干关节控制超时({timeout}s)，已耗时{elapsed:.2f}s")
        
        return success
    
    def get_torso_positions(self):
        """获取当前躯干的关节角度值"""

        start_time = time.time()
        while time.time() - start_time < 5.0:
            with self.state_lock:
                if self.torso_joint_state is not None:
                    break
            time.sleep(0.05)
        else:
            logging.error("未能接收到躯干数据,退出程序")
            self.close()
            sys.exit(1)

        with self.state_lock:
            if len(self.torso_joint_state) >= 3:
                logging.info(f"躯干当前位置：{self.torso_joint_state}")
                return list(self.torso_joint_state)
            
    def close(self):
        """关闭连接"""
        self.Func_tool.safe_close(self.ros_connection, 'close', "ROS连接")
        logging.info("控制器已关闭，ROS连接终止")

if __name__ == "__main__":

    controller = TorsoControl('172.130.0.100', 9091)  # 注意端口9000

    try:
        input_data = {

            "x": -0.12, "y": 0.0, "z": 0.707,
            "rx": 0.0, "ry": 0.1, "rz": 0.0
        }  

        controller.control_torso_joints(positions=list(input_data.values()))

        # 等待一段时间
        time.sleep(3) 
        # 关闭连接
        controller.close()
    except KeyboardInterrupt:
        print("\n用户中断程序")