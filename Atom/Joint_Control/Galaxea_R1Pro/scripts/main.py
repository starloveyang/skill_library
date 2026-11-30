#! /usr/bin/env python3
# -*- coding: utf-8 -*-

from asyncio.log import logger
import math

import logging, time, roslibpy, threading, sys, os, copy
from turtle import position
from typing import Dict, Optional, List,Tuple

# 导入通信类
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..', '..', 'Communication'))
from Connect_Ros import ConnectRos

# 导入通用工具函数
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..', 'Utils'))
from Utils import Func

class JointController:
    """R1 Pro机械臂关节状态控制类，仅保留手臂关节相关逻辑。"""

    def __init__(self, ros_host: str = '192.168.1.86', ros_port: int = 9091, ros_connect: bool = True, ros=None):
        
        # 初始化工具函数
        self.Func_tool = Func(log_level=logging.INFO, project_name='JointController')

        # 创建ROS连接
        self.ros_connection = ConnectRos(ros_host=ros_host, ros_port=ros_port, ros_connect=ros_connect, ros=ros)
        if not self.ros_connection.connect_flag:
            logging.error("ROS连接失败")
            raise RuntimeError("ROS连接失败，无法初始化控制器")

        # 状态变量
        self.left_arm_joint_state: Optional[dict] = None
        self.right_arm_joint_state: Optional[dict] = None
        self.state_lock = threading.Lock()

        self.publishers: Dict[str, roslibpy.Topic] = {}
        self.subscribers: Dict[str, roslibpy.Topic] = {}

        # 初始化话题和服务
        self._init_topics_and_services()

    def _init_topics_and_services(self) -> None:

        # 创建手臂关节目标发布者
        self.ros_connection.create_publisher(topic='/motion_target/target_joint_state_arm_left',message_type='sensor_msgs/msg/JointState')
        self.ros_connection.create_publisher(topic='/motion_target/target_joint_state_arm_right',message_type='sensor_msgs/msg/JointState')

        # 订阅手臂关节状态反馈
        self.ros_connection.create_subscriber(topic='/hdas/feedback_arm_left',message_type='sensor_msgs/msg/JointState',callback=self._left_joint_callback)
        self.ros_connection.create_subscriber(topic='/hdas/feedback_arm_right',message_type='sensor_msgs/msg/JointState',callback=self._right_joint_callback)

        self.publishers = self.ros_connection.publishers.copy()

    def _left_joint_callback(self, msg: dict) -> None:
        with self.state_lock:
            self.left_arm_joint_state = msg

    def _right_joint_callback(self, msg: dict) -> None:
        with self.state_lock:
            self.right_arm_joint_state = msg

    def _create_msg(
        self,
        joint_names: List[str],
        positions: List[float],
        velocities: Optional[List[float]] = [],
        effort: Optional[List[float]] = [],
    ) -> dict:

        now = roslibpy.Time.now()
        return {
            "header": {"stamp": {"sec": now.secs, "nanosec": now.nsecs}},
            "name": joint_names,
            "position": positions,
            "velocity": velocities,
            "effort": effort,
        }

    def control_single_arm_joint(
        self,
        arm_side: str,
        positions: List[float],
        joint_names: List[str],
        velocities: Optional[List[float]] = None,
        effort: Optional[List[float]] = None,
        timeout: float = 10.0,
        tol: float = 0.01,
        loop_freq: float = 0.2,
    ) -> bool:

        if arm_side not in ["left", "right"]:
            logging.error(f"无效的手臂侧: {arm_side}")
            return False

        joint_msg = self._create_msg(
            joint_names=joint_names,
            positions=positions,
            velocities=velocities,
            effort=effort,
        )
        logging.info(f"准备发布{arm_side}手臂关节目标: {joint_msg}")
        publisher = self.publishers.get(f"/motion_target/target_joint_state_arm_{arm_side}")
        if publisher is None:
            logging.error(f"未找到{arm_side}手臂关节控制publisher")
            return False

        publisher.publish(joint_msg)
        logging.info(f"{arm_side}手臂关节目标发布：name={joint_names}, position={positions}")

        start_time = time.time()
        success = False

        while time.time() - start_time < timeout:

            current_positions = self.get_left_joint_state()[:len(positions)] if arm_side == "left" else self.get_right_joint_state()[:len(positions)]

            if self.Func_tool.check_stop(
                current_positions=current_positions,
                target_positions=positions,
                tolerances=tol,
                description="单侧手臂控制"
            ):
                elapsed = time.time() - start_time
                logging.info(f"单侧手臂控制在{elapsed:.2f}s内完成")
                success = True
                break

            time.sleep(loop_freq)

        if not success:
            elapsed = time.time() - start_time
            logging.warning(f"单侧手臂控制超时({timeout}s)，已耗时{elapsed:.2f}s")

        return success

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

        results = {"left": False, "right": False}

        def _arm_target_thread(
            arm_side: str,
            positions: List[float],
            joint_names: List[str],
            velocities: Optional[List[float]],
            effort: Optional[List[float]],
        ) -> None:
            results[arm_side] = self.control_single_arm_joint(
                arm_side=arm_side,
                positions=positions,
                joint_names=joint_names,
                velocities=velocities,
                effort=effort,
                timeout=timeout,
                tol=tol,
                loop_freq=loop_freq,
            )

        left_thread = threading.Thread(
            target=_arm_target_thread,
            args=("left", left_positions, left_joint_names, left_velocities, left_effort),
            daemon=True,
        )
        right_thread = threading.Thread(
            target=_arm_target_thread,
            args=("right", right_positions, right_joint_names, right_velocities, right_effort),
            daemon=True,
        )

        logging.info(
            f"双臂关节目标开始多线程发布：左臂name={left_joint_names}, position={left_positions} | "
            f"右臂name={right_joint_names}, position={right_positions}"
        )

        left_thread.start()
        right_thread.start()
        left_thread.join()
        right_thread.join()

        return results["left"] and results["right"]

    def control_single_arm_joint_trajectory(
        self,
        arm_side: str,
        joint_names: List[str],
        start_positions: List[float],
        target_positions: List[float],
        num_points: Optional[int] = 10,
        velocities: Optional[List[float]] = None,
        effort: Optional[List[float]] = None,
        timeout: float = 10.0,
        tol: float = 0.01,
        loop_freq: float = 5.0,
    ) -> bool:
        if arm_side not in ["left", "right"]:
            logging.error(f"无效的手臂侧: {arm_side}")
            return False
        if len(joint_names) == 0 or len(start_positions) == 0 or len(target_positions) == 0:
            logging.error("关节名称、起始位置和目标位置不能为空")
            return False

        trajectory = self.Func_tool.generate_joint_trajectory(start_positions, target_positions, num_points)
        logging.info(f"{arm_side}手臂关节轨迹生成：{len(trajectory)}个点")

        for idx, positions in enumerate(trajectory):
            logging.info(f"{arm_side}手臂轨迹点 {idx + 1}/{len(trajectory)}")
            if not self.control_single_arm_joint(
                arm_side=arm_side,
                positions=positions,
                joint_names=joint_names,
                velocities=velocities,
                effort=effort,
                timeout=timeout,
                tol=tol,
                loop_freq=loop_freq,
            ):
                logging.error(f"{arm_side}手臂轨迹执行失败，停止在点 {idx + 1}")
                return False
        return True

    def control_both_arms_joint_trajectory(
        self,
        left_joint_names: List[str],
        right_joint_names: List[str],
        left_start_positions: List[float],
        left_target_positions: List[float],
        right_start_positions: List[float],
        right_target_positions: List[float],
        num_points: Optional[int] = 10,
        left_velocities: Optional[List[float]] = None,
        right_velocities: Optional[List[float]] = None,
        left_effort: Optional[List[float]] = None,
        right_effort: Optional[List[float]] = None,
        timeout: float = 10.0,
        tol: float = 0.01,
        loop_freq: float = 5.0,
    ) -> bool:
        
        if len(left_joint_names) == 0 or len(right_joint_names) == 0:
            logging.error("双臂关节名称不能为空")
            return False

        left_trajectory = self.Func_tool.generate_joint_trajectory(left_start_positions, left_target_positions, num_points)
        right_trajectory = self.Func_tool.generate_joint_trajectory(right_start_positions, right_target_positions, num_points)
        logging.info(f"双臂关节轨迹生成：{len(left_trajectory)}个点")

        left_ok = True
        right_ok = True
        for idx, (left_positions, right_positions) in enumerate(zip(left_trajectory, right_trajectory)):
            logging.info(f"双臂轨迹点 {idx + 1}/{len(left_trajectory)}")
            left_res, right_res = self.control_both_arms_joint(
                left_positions=left_positions,
                right_positions=right_positions,
                left_joint_names=left_joint_names,
                right_joint_names=right_joint_names,
                left_velocities=left_velocities,
                right_velocities=right_velocities,
                left_effort=left_effort,
                right_effort=right_effort,
                timeout=timeout,
                tol=tol,
                loop_freq=loop_freq,
            )
            left_ok &= left_res
            right_ok &= right_res
            
            if not (left_res and right_res):
                logging.error(f"双臂轨迹执行中断，点 {idx + 1} 失败 (左={left_res} 右={right_res})")
                break

        return left_ok and right_ok

    def get_left_joint_state(self) -> Optional[dict]:
        
        start_time = time.time()
        while time.time() - start_time < 5.0:
            with self.state_lock:

                if self.left_arm_joint_state is not None:
                    return copy.deepcopy(self.left_arm_joint_state.get("position", []))
                
            time.sleep(0.05)
        else:
            logging.error("未能接收到左臂关节数据,退出程序")
            self.close()
            sys.exit(1)

    def get_right_joint_state(self) -> Optional[dict]:

        start_time = time.time()
        while time.time() - start_time < 5.0:
            with self.state_lock:

                if self.right_arm_joint_state is not None:
                    return copy.deepcopy(self.right_arm_joint_state.get("position", []))
                
            time.sleep(0.05)
        else:
            logging.error("未能接收到右臂关节数据,退出程序")
            self.close()
            sys.exit(1)

    def close(self):
        """关闭连接"""
        self.Func_tool.safe_close(self.ros_connection, 'close', "ROS连接")
        logging.info("控制器已关闭，ROS连接终止")

# 使用示例
if __name__ == '__main__':
    # 创建控制器
    JointController = JointController(ros_host='192.168.1.235', ros_port=9091)

    try:
        # TODO: 添加使用示例代码
        left_state = {
            "name": [f"left_joint_{i+1}" for i in range(7)],
            "position": [0.0] * 7,
            "velocity": [0.1] * 7,
            "effort": [0.1] * 7,
        }
        right_state = {
            "name": [f"right_joint_{i+1}" for i in range(7)],
            "position": [-0.0] * 7,
            "velocity": [0.1] * 7,
            "effort": [0.1] * 7,
        }

        # # 单臂控制测试（使用当前状态作为目标，实际不会移动）
        # if left_state:
        #     logging.info("发送左臂当前关节位置作为目标进行测试（不会改变位置）")
        #     JointController.control_single_arm_joint(
        #         "left",
        #         left_state.get("position", []),
        #         left_state.get("name", []),
        #         velocities=left_state.get("velocity", []),
        #         effort=left_state.get("effort", [])
        #     )

        # 双臂同步控制测试（使用当前状态作为目标，实际不会移动）
        # if left_state and right_state:
        #     logging.info("测试双臂同步关节闭环（当前目标位置）")
        #     JointController.control_both_arms_joint(
        #         left_positions=left_state.get("position", []),
        #         right_positions=right_state.get("position", []),
        #         left_joint_names=left_state.get("name", []),
        #         right_joint_names=right_state.get("name", []),
        #         left_velocities=left_state.get("velocity", []),
        #         right_velocities=right_state.get("velocity", []),
        #         left_effort=left_state.get("effort", []),
        #         right_effort=right_state.get("effort", []),
        #     )

        # 单臂轨迹控制测试（使用当前状态作为起点和目标，实际不会移动）
        if left_state:
            logging.info("测试左臂关节轨迹执行（当前点位，不实际移动）")
            JointController.control_single_arm_joint_trajectory(
                arm_side="left",
                joint_names=left_state.get("name", []),
                start_positions=left_state.get("position", []),
                target_positions=left_state.get("position", []),
                num_points=5,
                velocities=left_state.get("velocity", []),
                effort=left_state.get("effort", []),
                timeout=5.0,
                tol=0.01,
                loop_freq=2.0,
            )

        ## 双臂轨迹控制测试（使用当前状态作为起点和目标，实际不会移动）
        # if left_state and right_state:
        #     logging.info("测试双臂关节轨迹执行（当前点位，不实际移动）")
        #     JointController.control_both_arms_joint_trajectory(
        #         left_joint_names=left_state.get("name", []),
        #         right_joint_names=right_state.get("name", []),
        #         left_start_positions=left_state.get("position", []),
        #         left_target_positions=left_state.get("position", []),
        #         right_start_positions=right_state.get("position", []),
        #         right_target_positions=right_state.get("position", []),
        #         num_points=5,
        #         left_velocities=left_state.get("velocity", []),
        #         right_velocities=right_state.get("velocity", []),
        #         left_effort=left_state.get("effort", []),
        #         right_effort=right_state.get("effort", []),
        #         timeout=5.0,
        #         tol=0.01,
        #         loop_freq=2.0,
        #     )

        logging.info("手臂关节控制测试完成")

    except KeyboardInterrupt:
        logging.info("\n用户中断程序")
    except Exception as e:
        logging.error(f"程序运行出错: {e}")
    finally:
        JointController.close()
        logging.info("连接已关闭")
