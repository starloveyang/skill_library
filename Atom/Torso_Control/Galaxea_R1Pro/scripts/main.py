#! /usr/bin/env python3
# -*- coding: utf-8 -*-

import logging, time, roslibpy, threading, sys, os,copy
from tracemalloc import start
from typing import Optional, List

# 导入通信类
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..', '..', 'Communication'))
from Connect_Ros import ConnectRos

# 导入通用工具函数
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..', 'Utils'))
from Utils import Func

class TorsoControl:
    
    """躯干关节控制器"""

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
        self.torso_pub = {}

        self.state_lock = threading.Lock()

        # 初始化话题和服务
        self._init_topics_and_services()

    def _init_topics_and_services(self):
        """初始化ROS话题"""

        self.ros_connection.create_publisher(
            topic='/motion_target/target_joint_state_torso',
            message_type='sensor_msgs/msg/JointState'
        )
        
        # 订阅躯干关节状态
        self.ros_connection.create_subscriber(
            topic='/hdas/feedback_torso',
            message_type='sensor_msgs/msg/JointState',
            callback=self._torso_joint_callback
        )

        # 订阅躯干状态反馈
        self.ros_connection.create_subscriber(
            topic='/hdas/feedback_status_torso',
            message_type='hdas_msg/msg/FeedbackStatus',
            callback=self._torso_status_callback
        )

        self.torso_pub = self.ros_connection.publishers.copy()

    def _torso_joint_callback(self, msg: dict):
        """躯干关节状态回调"""
        with self.state_lock:
            self.torso_joint_state = msg

    def _torso_status_callback(self, msg: dict):
        """躯干状态反馈回调"""
        with self.state_lock:
            self.torso_status = msg

    def _create_msg(self, positions: List[float], velocities: List[float]) -> dict:
        """创建躯干控制消息"""
        
        timestamp = self.Func_tool.create_timestamp_message()
        return {
            "header": timestamp,
            "name": [],
            "position": positions,
            "velocity": velocities,
            "effort": []
        }

    def control_torso_joints(self, positions: List[float],
            speeds: List[float] = [0.5, 0.5, 0.5, 0.5],
            tolerances: List[float] = [0.02, 0.02, 0.02, 0.02],
            timeout: float = 10.0, loop_period: float = 0.1) -> bool:
        """
        控制躯干四关节运动
        
        Args:
            positions: 目标位置列表(4个关节)
            speeds: 目标速度列表(4个关节)
            tolerances: 容差列表(4个关节)
            timeout: 超时时间(秒)
            loop_period: 检查间隔(秒)
        
        Returns:
            bool: 是否在超时前到达目标位置
        """
        if len(positions) != 4 or len(speeds) != 4 or len(tolerances) != 4:
            logging.error("躯干控制参数长度必须为4(四关节)")
            return False

        msg = self._create_msg(positions=positions, velocities=speeds)

        # 发布控制消息
        publisher = self.torso_pub.get('/motion_target/target_joint_state_torso')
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

    def control_single_torso_joint(self, joint_id: int, target_pos: float, speed: float = 1.5,
                                tol: float = 0.02, timeout: float = 8.0, loop_period: float = 0.1) -> bool:
        """
        单独控制躯干某个关节（其他关节保持当前位置）
        
        Args:
            joint_id: 关节ID(1-4)
            target_pos: 目标位置
            speed: 目标速度
            tol: 容差
            timeout: 超时时间(秒)
            loop_period: 检查间隔(秒)
        
        Returns:
            bool: 是否成功
        """
        if joint_id < 1 or joint_id > 4:
            logging.error("关节ID必须为1-4")
            return False

        current_positions = self.get_torso_positions()

        target_positions = current_positions.copy()
        target_positions[joint_id-1] = target_pos

        return self.control_torso_joints(
            positions=target_positions,
            speeds=[speed if i == joint_id-1 else 0.05 for i in range(4)],
            tolerances=[tol if i == joint_id-1 else 0.02 for i in range(4)],
            timeout=timeout, 
            loop_period=loop_period
        )

    def get_torso_positions(self) -> Optional[List[float]]:
        """获取躯干当前位置"""
        # 等待数据就绪(简单轮询，避免死锁)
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
            if len(self.torso_joint_state.get("position", [])) >= 4:
                logging.info(f"躯干当前位置：{self.torso_joint_state['position'][:4]}")
                return list(self.torso_joint_state["position"][:4])
        return None
    
    def get_torso_status(self) -> Optional[dict]:
        with self.state_lock:
            return self.torso_status.copy() if self.torso_status else None

    def close(self):
        """关闭连接"""
        self.Func_tool.safe_close(self.ros_connection, 'close', "ROS连接")
        logging.info("控制器已关闭，ROS连接终止")

# 使用示例
if __name__ == '__main__':
    # 创建控制器
    torso = TorsoControl(ros_host='192.168.1.235', ros_port=9091)

    try:
        # 获取当前位置
        current_pos = torso.get_torso_positions()
        logging.info(f"躯干当前位置：{current_pos}")

        # 控制所有关节
        # torso.control_torso_joints(positions=[0.9, -1.8, -0.9, 0.0], speeds=[1.0, 1.6, 1.4, 1.4])  # 下降
        # torso.control_torso_joints(positions=[0.2, 0.0, 0.0, 0.0], speeds=[0.5, 0.5, 0.5, 0.5])  # 直立
        torso.control_single_torso_joint(joint_id=1, target_pos=0.0, speed=0.1)  # 单关节控制示例
        result = torso.get_torso_positions()
        logging.info(f"躯干当前位置：{result}")
        if result is not None:
            logging.info("躯干控制成功")
        else:
            logging.info("躯干控制失败")

    except KeyboardInterrupt:
        logging.info("\n用户中断程序")
    except Exception as e:
        logging.error(f"程序运行出错: {e}")
    finally:
        torso.close()
        logging.info("连接已关闭")