#! /usr/bin/env python3
# -*- coding: utf-8 -*-

from asyncio.log import logger
import math

import logging, time, roslibpy, threading, sys, os, copy
from turtle import position
from typing import Dict, Optional, List,Tuple

from skill_library_1.skill_library.Atom.Joint_Control.Leju_4Pro_1.scripts.main import utils_rad_to_angle

# 导入通信类
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..', '..', 'Communication'))
from Connect_Ros import ConnectRos

# 导入通用工具函数
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..', 'Utils'))
from Utils import Func

class JointController:

    """Leju4Pro机械臂关节状态控制类，仅保留手臂关节相关逻辑。"""

    def __init__(self, ros_host: str = '192.168.1.86', ros_port: int = 9091, ros_connect: bool = True, ros=None):
        
        # 初始化工具函数
        self.Func_tool = Func(log_level=logging.INFO, project_name='JointController')

        # 创建ROS连接
        self.ros_connection = ConnectRos(ros_host=ros_host, ros_port=ros_port, ros_connect=ros_connect, ros=ros)
        if not self.ros_connection.connect_flag:
            logging.error("ROS连接失败")
            raise RuntimeError("ROS连接失败，无法初始化控制器")

        # 状态变量
        self.joint_state: Optional[dict] = None
        self.state_lock = threading.Lock()

        self.publishers: Dict[str, roslibpy.Topic] = {}
        self.subscribers: Dict[str, roslibpy.Topic] = {}

        # 初始化话题和服务
        self._init_topics_and_services()

    def _init_topics_and_services(self) -> None:

        # 创建手臂关节目标发布者
        self.ros_connection.create_publisher(topic='/kuavo_arm_target_poses',message_type='kuavo_msgs/armTargetPoses')
        self.ros_connection.create_publisher(topic='/kuavo_arm_traj',message_type='sensor_msgs/JointState')

        # 订阅手臂关节状态反馈
        self.ros_connection.create_subscriber(topic='/sensors_data_raw',message_type='kuavo_msgs/sensors_data_raw',callback=self._joint_callback)

        self.publishers = self.ros_connection.publishers.copy()

    def _joint_callback(self, msg: dict) -> None:

        with self.state_lock:
            self.joint_state = msg

    def _create_traj_msg(
        self,
        joint_names: List[str],
        positions: List[float],
        velocities: Optional[List[float]] = [],
        effort: Optional[List[float]] = [],
    ) -> dict:

        time_stamp = self.Func_tool.create_timestamp_message(frame_world="")

        return roslibpy.Message({
            'header':time_stamp,
            'name': joint_names,
            'position': positions,
            'velocity': velocities,  # 留空或设置具体值
            'effort': effort,  # 留空或设置具体值
            })

    def _create_target_msg(
        self,
        positions: List[float]):

        return roslibpy.Message({
            'times': [3],
            'values': positions
        })
    
    def control_both_arms_joint(
        self,
        left_positions: List[float],
        right_positions: List[float],
        left_joint_names: List[str],
        right_joint_names: List[str],
        left_velocities: Optional[List[float]] = None,
        right_velocities: Optional[List[float]] = None,
        left_effort: Optional[List[float]] = None,
        right_effort: Optional[List[float]] = None,
        timeout: float = 10.0,
        tol: float = 0.01,
        loop_freq: float = 5.0,
    ) -> bool:
        
        if len(left_positions) == 0 or len(right_positions) == 0:
            logging.error("左臂关节名称和目标位置不能为空")
            return False
        
        joint_msg = self._create_traj_msg(
            joint_names= left_joint_names + right_joint_names,
            positions = left_positions + right_positions,
            velocities = left_velocities + right_velocities if left_velocities and right_velocities else [],
            effort=left_effort + right_effort if left_effort and right_effort else [],
        )

        publisher = self.publishers.get("/kuavo_arm_traj")

        if publisher is None:
            logging.error("未找到手臂关节控制publisher")
            return False

        publisher.publish(joint_msg)

        logging.info(f"手臂关节目标发布：name={left_joint_names + right_joint_names}, position={left_positions + right_positions}")

        start_time = time.time()
        success = False

        while time.time() - start_time < timeout:

            current_positions = self.get_left_joint_state() + self.get_right_joint_state()

            if self.Func_tool.check_stop(
                current_positions=current_positions,
                target_positions=left_positions + right_positions,
                tolerances=tol,
                description="双臂控制"
            ):
                elapsed = time.time() - start_time
                logging.info(f"双臂控制在{elapsed:.2f}s内完成")
                success = True
                break

            time.sleep(loop_freq)

        if not success:
            elapsed = time.time() - start_time
            logging.warning(f"双臂控制超时({timeout}s)，已耗时{elapsed:.2f}s")

        return success
    
    def control_both_arms_target(
        self,
        left_positions: List[float],
        right_positions: List[float],
        left_joint_names: List[str],
        right_joint_names: List[str],
        left_velocities: Optional[List[float]] = None,
        right_velocities: Optional[List[float]] = None,
        left_effort: Optional[List[float]] = None,
        right_effort: Optional[List[float]] = None,
        timeout: float = 10.0,
        tol: float = 0.01,
        loop_freq: float = 5.0,
    ) -> bool:
        
        if len(left_positions) == 0 or len(right_positions) == 0:
            logging.error("左臂关节名称和目标位置不能为空")
            return False
        
        joint_message = self._create_target_msg(
            positions = left_positions + right_positions
        )

        publisher = self.publishers.get("/kuavo_arm_target_poses")

        if publisher is None:
            logging.error("未找到手臂关节控制publisher")
            return False

        publisher.publish(joint_message)

        logging.info(f"手臂关节目标发布：name={left_joint_names + right_joint_names}, position={left_positions + right_positions}")

        start_time = time.time()
        success = False

        while time.time() - start_time < timeout:

            current_positions = self.get_left_joint_state() + self.get_right_joint_state()

            if self.Func_tool.check_stop(
                current_positions=current_positions,
                target_positions=left_positions + right_positions,
                tolerances=tol,
                description="双臂控制"
            ):
                elapsed = time.time() - start_time
                logging.info(f"双臂控制在{elapsed:.2f}s内完成")
                success = True
                break

            time.sleep(loop_freq)

        if not success:
            elapsed = time.time() - start_time
            logging.warning(f"双臂控制超时({timeout}s)，已耗时{elapsed:.2f}s")

        return success

    def get_left_joint_state(self) -> list[float]:
        
        start_time = time.time()
        while time.time() - start_time < 5.0:
            with self.state_lock:

                if self.joint_state is not None:

                    current_joint_q = self.joint_state.get('joint_data', {}).get('joint_q', [])

                    actual_positions_rad = current_joint_q[12:19]  # 索引12-18共7个关节
                    
                    return copy.deepcopy(self.Func_tool.rad_to_angle(actual_positions_rad))
                
            time.sleep(0.05)
        else:
            logging.error("未能接收到左臂关节数据,退出程序")
            self.close()
            sys.exit(1)

    def get_right_joint_state(self) -> list[float]:

        start_time = time.time()
        while time.time() - start_time < 5.0:
            with self.state_lock:

                if self.joint_state is not None:

                    current_joint_q = self.joint_state.get('joint_data', {}).get('joint_q', [])

                    actual_positions_rad = current_joint_q[19:26]  # 索引19-25共7个关节
                    
                    return copy.deepcopy(self.Func_tool.rad_to_angle(actual_positions_rad))
                
            time.sleep(0.05)
        else:
            logging.error("未能接收到右臂关节数据,退出程序")
            self.close()
            sys.exit(1)

    def close(self):
        """关闭连接"""
        self.Func_tool.safe_close(self.ros_connection, 'close', "ROS连接")
        logging.info("控制器已关闭，ROS连接终止")

if __name__ == '__main__':
    # 初始化
    jointController = JointController(ros_host='192.168.1.236', ros_port=9000)  # 注意端口9000
    
    try:
        # TODO: 添加使用示例代码
        state = [-15, 0, 0, -80, -90, 0, 0, 0, 0, 0, 0, 0, 0, 0]

        # 单臂控制测试（使用当前状态作为目标，实际不会移动）
        if state:
            
            logging.info("发送当前关节位置作为目标进行测试（不会改变位置）")
            jointController.control_both_arms_joint(
                left_positions=state[:7],
                right_positions=state[7:],
                left_joint_names=[f"left_joint_{i+1}" for i in range(7)],
                right_joint_names=[f"right_joint_{i+1}" for i in range(7)],
                left_velocities=[0.0] * 7,
                right_velocities=[0.0] * 7,
                left_effort=[0.0] * 7,
                right_effort=[0.0] * 7,
            )

        logging.info("手臂关节控制测试完成")

    except KeyboardInterrupt:
        logging.info("\n用户中断程序")
    except Exception as e:
        logging.error(f"程序运行出错: {e}")
    finally:
        JointController.close()
        logging.info("连接已关闭")