#! /usr/bin/env python3
# -*- coding: utf-8 -*-

import logging, time, roslibpy, threading, sys, os, copy
from turtle import position
from typing import Optional, List

# 导入通信类
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..', '..', 'Communication'))
from Connect_Ros import ConnectRos

# 导入通用工具函数
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..', 'Utils'))
from Utils import Func

class GripperControl:
    
    """基于 LejuClawController 类定义的夹爪与灵巧手控制能力，包含夹爪发布、灵巧手控制、状态订阅等接口。"""

    def __init__(self, ros_host: str = '192.168.1.236', ros_port: int = 9090, ros_connect: bool = True, ros=None):
        
        # 初始化工具函数
        self.Func_tool = Func(log_level=logging.INFO, project_name='GripperControl')

        # 创建ROS连接
        self.ros_connection = ConnectRos(ros_host=ros_host, ros_port=ros_port, ros_connect=ros_connect, ros=ros)
        if not self.ros_connection.connect_flag:
            logging.error("ROS连接失败")
            raise RuntimeError("ROS连接失败，无法初始化控制器")

        # 状态变量
        self.leju_claw_state: Optional[dict] = None  # 状态变量

        self.subscribers = {}
        self.gripper_pub = {}

        self.state_lock = threading.Lock()

        # 初始化话题和服务
        self._init_topics_and_services()

    def _init_topics_and_services(self):
        """初始化ROS话题"""

        self.ros_connection.create_service(
            topic='/control_robot_leju_claw',
            message_type='kuavo_msgs/controlLejuClaw'
        )

        # 订阅leju_claw_state
        self.ros_connection.create_subscriber(
            topic='/leju_claw_state',
            message_type='kuavo_msgs/lejuClawState',
            callback=self._leju_claw_state_callback
        )

        self.gripper_pub = self.ros_connection.services.copy()

    def _leju_claw_state_callback(self, msg: dict):
        """leju_claw_state回调"""
        with self.state_lock:
            self.leju_claw_state = msg

    def _create_msg(self, positions: List[float], velocities: List[float]) -> dict:
        """创建控制消息"""

        timestamp = self.Func_tool.create_timestamp_message()

        message = {
            'header': timestamp,
            'data': {
                'name': ['left_claw', 'right_claw'],
                'position': positions,
                'velocity': velocities,
                'effort': []
            }
        } 

        return roslibpy.ServiceRequest(message)

    def control_both_gripper(self,
            left_position: float = 50,
            right_position: float = 50,
            left_speed: float = 0.5,
            right_speed: float = 0.5,
            timeout: float = 10.0,
            loop_period: float = 0.1,
            tol: float = 5
    ) -> bool:
        """
        左夹爪目标位置
        
        Args:
            left_position: 左夹爪目标位置，默认50
            right_position: 右夹爪目标位置，默认50
            left_speed: 左夹爪速度，默认0.5
            right_speed: 右夹爪速度，默认0.5
            timeout: 超时时间（秒），默认10.0
            loop_period: 检查间隔（秒），默认0.1
        
        Returns:
            bool: 双夹爪是否同时成功到达目标位置
        """

        service = self.services.get(f"/control_robot_leju_claw")
        if service is None:
            logging.error(f"未找到夹爪控制service")
            return False
        
        msg = self._create_msg(positions=[float(left_position), float(right_position)], velocities=[float(left_speed), float(right_speed)])
        response = service.call(msg)

        logging.info(f"双夹爪目标位置发布：{left_position}, {right_position} (速度：{left_speed}, {right_speed})")
        # 等待到达目标位置
        start_time = time.time()
        success = False

        while time.time() - start_time < timeout:
            current_positions = [self.get_left_gripper_state(), self.get_right_gripper_state()]
            if current_positions is None:
                time.sleep(loop_period)
                continue

            if self.Func_tool.check_stop(
                current_positions=current_positions,
                target_positions=[left_position, right_position],
                tolerances=[tol, tol],
                description="双夹爪控制"
            ):
                elapsed = time.time() - start_time
                logging.info(f"双夹爪控制在{elapsed:.2f}s内完成")
                success = True
                break

            time.sleep(loop_period)

        if not success and response.get('result', False):
            elapsed = time.time() - start_time
            logging.warning(f"双夹爪控制超时({timeout}s)，已耗时{elapsed:.2f}s")

        return success

    def get_left_gripper_state(self) -> Optional[float]:
        """
        Returns:
            Optional[float]: 左夹爪当前位置或 None
        """

        start_time = time.time()
        while time.time() - start_time < 5.0:
            with self.state_lock:
                if self.leju_claw_state is not None:
                    break
            time.sleep(0.05)
        else:
            logging.error("未能接收到左夹爪数据,退出程序")
            self.close()
            sys.exit(1)

        with self.state_lock:
            if len(self.leju_claw_state.get('data', {}).get("position", [])) > 0:
                return self.leju_claw_state.get('data', {}).get("position", [])[0]

    def get_right_gripper_state(self) -> Optional[float]:
        """  
        Returns:
            Optional[float]: 右夹爪当前位置或 None
        """
        start_time = time.time()
        while time.time() - start_time < 5.0:
            with self.state_lock:
                if self.leju_claw_state is not None:
                    break
            time.sleep(0.05)
        else:
            logging.error("未能接收到右夹爪数据,退出程序")
            self.close()
            sys.exit(1)

        with self.state_lock:
            if len(self.leju_claw_state.get('data', {}).get("position", [])) > 0:
                return self.leju_claw_state.get('data', {}).get("position", [])[1]
            
    def close(self):
        """关闭连接"""
        self.Func_tool.safe_close(self.ros_connection, 'close', "ROS连接")
        logging.info("控制器已关闭，ROS连接终止")

# 使用示例
if __name__ == '__main__':
    # 创建控制器
    gripperControl = GripperControl(ros_host='192.168.1.236', ros_port=9090)

    try:
        # TODO: 添加使用示例代码
        gripperControl.control_both_gripper(left_position=50, right_position=50, left_speed=0.5, right_speed=0.5, timeout=10.0, loop_period=0.1, tol=5)
        logging.info("控制器创建成功")

    except KeyboardInterrupt:
        logging.info("\n用户中断程序")
    except Exception as e:
        logging.error(f"程序运行出错: {e}")
    finally:
        gripperControl.close()
        logging.info("连接已关闭")
