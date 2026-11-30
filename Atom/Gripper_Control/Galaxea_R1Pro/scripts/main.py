#! /usr/bin/env python3
# -*- coding: utf-8 -*-

import logging, time, roslibpy, threading, sys, os, copy
from typing import Optional, List

# 导入通信类
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..', '..', 'Communication'))
from Connect_Ros import ConnectRos

# 导入通用工具函数
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..', 'Utils'))
from Utils import Func

class GripperControl:
    
    """基于 GripperController 类定义的夹爪控制能力，包含左右夹爪单独/双重控制、状态查询和连接关闭。"""

    def __init__(self, ros_host: str = '192.168.1.239', ros_port: int = 9091, ros_connect: bool = True, ros=None):
        
        # 初始化工具函数
        self.Func_tool = Func(log_level=logging.INFO, project_name='GripperControl')

        # 创建ROS连接
        self.ros_connection = ConnectRos(ros_host=ros_host, ros_port=ros_port, ros_connect=ros_connect, ros=ros)
        if not self.ros_connection.connect_flag:
            logging.error("ROS连接失败")
            raise RuntimeError("ROS连接失败，无法初始化控制器")

        # 状态变量
        self.gripper_left_state: Optional[dict] = None  # 状态变量
        self.gripper_right_state: Optional[dict] = None  # 状态变量

        self.subscribers = {}
        self.publishers = {}

        self.state_lock = threading.Lock()

        # 初始化话题和服务
        self._init_topics_and_services()

    def _init_topics_and_services(self):
        """初始化ROS话题"""

        self.ros_connection.create_publisher(
            topic='/motion_target/target_position_gripper_left',
            message_type='sensor_msgs/msg/JointState'
        )

        self.ros_connection.create_publisher(
            topic='/motion_target/target_position_gripper_right',
            message_type='sensor_msgs/msg/JointState'
        )

        # 订阅feedback_gripper_left
        self.ros_connection.create_subscriber(
            topic='/hdas/feedback_gripper_left',
            message_type='sensor_msgs/msg/JointState',
            callback=self._left_gripper_callback
        )

        # 订阅feedback_gripper_right
        self.ros_connection.create_subscriber(
            topic='/hdas/feedback_gripper_right',
            message_type='sensor_msgs/msg/JointState',
            callback=self._right_gripper_callback
        )

        self.publishers = self.ros_connection.publishers.copy()

    def _left_gripper_callback(self, msg: dict):
        """feedback_gripper_left回调"""
        with self.state_lock:
            self.gripper_left_state = msg

    def _right_gripper_callback(self, msg: dict):
        """feedback_gripper_right回调"""
        with self.state_lock:
            self.gripper_right_state = msg

    def _create_msg(self, joint_names: List[str], positions: List[float], velocities: List[float]) -> dict:
        """创建控制消息"""
        
        timestamp = self.Func_tool.create_timestamp_message()
        return {
            "header": timestamp,
            "name": joint_names,
            "position": positions,
            "velocity": velocities,
            "effort": []
        }

    def control_single_gripper(self,
            arm_side: str,
            position: float,
            speed: float = 0.5,
            tol: float = 5,
            timeout: float = 10.0,
            loop_period: float = 0.1,
    ) -> bool:
        """
        Args:
            arm_side: 夹爪侧，left 或 right
            position: 目标位置
            speed: 目标速度，默认0.5
            tol: 位置容差，默认5
            timeout: 超时时间（秒），默认10.0
            loop_period: 检查间隔（秒），默认0.1
        
        Returns:
            bool: 单侧夹爪是否在超时前到达目标位置
        """

        # 发布控制消息
        if arm_side not in ["left", "right"]:
            logging.error(f"无效的手臂侧: {arm_side}")
            return False

        joint_name = f"gripper_{arm_side}_joint"
        msg = self._create_msg(positions=[position], velocities=[speed], joint_names=[joint_name])

        publisher = self.publishers.get(f"/motion_target/target_position_gripper_{arm_side}")
        if publisher is None:
            logging.error(f"未找到{arm_side}夹爪控制publisher")
            return False

        publisher.publish(msg)
        logging.info(f"{arm_side}夹爪目标位置发布：{position} (速度：{speed})")

        # 等待到达目标位置
        start_time = time.time()
        success = False

        while time.time() - start_time < timeout:
            current_positions = self.get_left_gripper_state() if arm_side == "left" else self.get_right_gripper_state()
            if current_positions is None:
                time.sleep(loop_period)
                continue

            if self.Func_tool.check_stop(
                current_positions=[current_positions],
                target_positions=[position],
                tolerances=[tol],
                description=f"{arm_side}单侧夹爪控制"
            ):
                elapsed = time.time() - start_time
                logging.info(f"单侧夹爪控制在{elapsed:.2f}s内完成")
                success = True
                break

            time.sleep(loop_period)

        if not success:
            elapsed = time.time() - start_time
            logging.warning(f"单侧夹爪控制超时({timeout}s)，已耗时{elapsed:.2f}s")

        return success

    def control_both_gripper(self,
            left_position: float = 50,
            right_position: float = 50,
            left_speed: float = 0.5,
            right_speed: float = 0.5,
            timeout: float = 10.0,
            loop_period: float = 0.1,
            tol: float = 5,
    ) -> bool:
        """
        控制双夹爪
        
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
        results = {"left": False, "right": False}

        def _run_side(side: str, pos: float, spd: float):
            results[side] = self.control_single_gripper(
                arm_side=side,
                position=pos,
                speed=spd,
                timeout=timeout,
                loop_period=loop_period,
                tol=tol
            )

        left_thread = threading.Thread(target=_run_side, args=("left", left_position, left_speed), daemon=True)
        right_thread = threading.Thread(target=_run_side, args=("right", right_position, right_speed), daemon=True)

        left_thread.start()
        right_thread.start()
        left_thread.join()
        right_thread.join()

        return results["left"] and results["right"]

    def get_left_gripper_state(self) -> Optional[float]:
        """获取左夹爪当前状态位置"""

        start_time = time.time()
        while time.time() - start_time < 5.0:
            with self.state_lock:
                if self.gripper_left_state is not None:
                    break
            time.sleep(0.05)
        else:
            logging.error("未能接收到左夹爪数据,退出程序")
            self.close()
            sys.exit(1)

        with self.state_lock:
            if len(self.gripper_left_state.get("position", [])) > 0:
                return self.gripper_left_state["position"][0]      

    def get_right_gripper_state(self) -> Optional[float]:
        """获取右夹爪状态"""

        start_time = time.time()
        while time.time() - start_time < 5.0:
            with self.state_lock:
                if self.gripper_right_state is not None:
                    break
            time.sleep(0.05)
        else:
            logging.error("未能接收到右夹爪数据,退出程序")
            self.close()
            sys.exit(1)

        with self.state_lock:
            if len(self.gripper_right_state.get("position", [])) > 0:
                return self.gripper_right_state["position"][0]

    def close(self):
        """关闭连接"""
        self.Func_tool.safe_close(self.ros_connection, 'close', "ROS连接")
        logging.info("控制器已关闭，ROS连接终止")

# 使用示例
if __name__ == '__main__':
    # 创建控制器
    gripperControl = GripperControl(ros_host='192.168.1.239', ros_port=9091, ros_connect=True)
    logging.info("控制器创建成功")

    try:
        # TODO: 添加使用示例代码
        # gripperControl.control_single_gripper(arm_side="left", position=10, speed=0.5, timeout=10.0, loop_period=0.1, tol=5)
        gripperControl.control_both_gripper(left_position=100, right_position=10, left_speed=0.1, right_speed=0.1, timeout=10.0, loop_period=0.1, tol=5)
        
        print(gripperControl.get_left_gripper_state(),"$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$4")
        print(gripperControl.get_right_gripper_state())


    except KeyboardInterrupt:
        logging.info("\n用户中断程序")
    except Exception as e:
        logging.error(f"程序运行出错: {e}")
    finally:
        gripperControl.close()
        logging.info("连接已关闭")
