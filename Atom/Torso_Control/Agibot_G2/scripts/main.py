#! /usr/bin/env python3
# -*- coding: utf-8 -*-
# Agibot_G2 Torso Control Skill

import logging, os, sys
import agibot_gdk
import time
from typing import List, Optional

# 导入通用工具函数
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..', 'Utils'))
from Utils import Func

class TorsoControl:

    joint_names = ["idx01_body_joint1", 
        "idx02_body_joint2", "idx03_body_joint3", 
        "idx04_body_joint4", "idx05_body_joint5"]

    # 控制参数
    CONTROL_PERIOD = 0.01  # 控制周期（秒）
    RATE_HZ = 100.0        # 发送频率（Hz）
    DURATION = 5.0         # 控制持续时间（秒）

    def __init__(self):

        # 初始化工具函数
        self.Func_tool = Func(log_level=logging.INFO, project_name='TorsoControl')

        # 初始化GDK系统
        if agibot_gdk.gdk_init() != agibot_gdk.GDKRes.kSuccess:
            logging.error("GDK initialization failed")
            exit(1)
        logging.info("GDK initialized successfully")

        try:
            self.robot = agibot_gdk.Robot()
            time.sleep(2)  # 等待机器人初始化
            logging.info("Robot initialized successfully")
        except Exception as e:
            logging.error(f"Robot initialization failed: {e}")
            exit(1)

    # 线性插值计算中间位置
    def interpolate_position(self, start_pos, target_pos, t):
        return start_pos + t * (target_pos - start_pos)

    # 躯干多关节伺服控制
    def control_torso_joints(self, positions: List[float] = [0.0, 0.0, 0.0, 0.0, 0.0],
            speeds: List[float] = [0.1, 0.1, 0.1, 0.1, 0.1],
            tolerances: List[float] = [0.02, 0.02, 0.02, 0.02, 0.02],
            timeout: float = 5.0, loop_period: float = 0.01) -> bool:

        if len(positions) != 5 or len(speeds) != 5 or len(tolerances) != 5:
            logging.error("Positions, speeds, and tolerances must be lists of length 5")
            return False

        logging.info("Starting torso joint position servo control")
        logging.info(f"Target position: {positions}")

        # 获取当前躯干状态
        torso_status = self.get_torso_status()
        if torso_status is None:
            logging.error("Failed to get torso status")
            return False
        else:
            logging.info(f"Current torso position: {torso_status}")

        # 计算步数
        steps = int(self.DURATION * self.RATE_HZ)
        logging.info(f"Total steps: {steps}, Duration: {self.DURATION} seconds")

        # 执行轨迹
        dt = 1.0 / self.RATE_HZ
        start_time = time.time()

        for i in range(steps):
            t = float(i) / (steps - 1) if steps > 1 else 0.0

            # 计算当前目标位置（线性插值）
            current_positions = []
            for j in range(len(self.joint_names)):
                interp_pos = self.interpolate_position(
                    torso_status[j], positions[j], t
                )
                current_positions.append(interp_pos)

            try:
                # 使用普通模式（enable_low_latency=False，默认值）
                result = self.robot.move_waist_joint_servo(
                    current_positions, self.CONTROL_PERIOD
                )
                # 如需使用低延时模式，可传入 enable_low_latency=True：
                # result = self.robot.move_waist_joint_servo(
                #     current_positions, self.CONTROL_PERIOD, enable_low_latency=True
                # )
                if result != 0:
                    logging.error(f"Control command send failed, step: {i}")
                    return False
            except Exception as e:
                logging.error(f"Control command send exception, step: {i}, error: {e}")
                return False

            # 控制发送频率
            elapsed = time.time() - start_time
            if elapsed > timeout:
                logging.error("Torso joint position servo control timeout")
                return False
            expected_time = (i + 1) * dt
            sleep_time = expected_time - elapsed
            if sleep_time > 0:
                time.sleep(sleep_time)

            # 获取当前躯干位置用于误差计算
            current_torso_status = self.get_torso_status()
            if current_torso_status is None:
                logging.error(f"Failed to get torso status at step {i+1}")
                return False

            # 每发送十次记录一次当前躯干位置
            if (i + 1) % 10 == 0:

                logging.info(f"Current torso position at step {i+1}: {current_torso_status}")

                # 计算每个关节误差
                joint_error = [abs(positions[i] - current_torso_status[i]) for i in range(len(self.joint_names))]

                # 记录误差信息
                error_str = ", ".join([f"{self.joint_names[i]}={joint_error[i]:.4f}" for i in range(len(joint_error))])

                logging.info(f"Torso joint error: {error_str}")

                # 检查是否所有关节都到达目标
                all_reached = all(joint_error[i] <= tolerances[i] for i in range(len(self.joint_names)))

                if all_reached:
                    logging.info("Torso joint position servo control successfully completed")
                    return True

        logging.info(f"Torso joint position servo control completed with error: {joint_error}")
        return False

    # 躯干单关节伺服控制
    def control_single_torso_joint(self, joint_id: int = 5,
            target_pos: float = 0.0, speed: float = 0.1,
            tol: float = 0.02, timeout: float = 5.0,
            loop_period: float = 0.1) -> bool:

        if joint_id < 1 or joint_id > 5:
            logging.error("Joint ID must be between 1 and 5")
            return False

        current_positions = self.get_torso_status()
        if current_positions is None:
            logging.error("Failed to get torso status")
            return False

        target_position = current_positions.copy()
        target_position[joint_id-1] = target_pos

        return self.control_torso_joints(
            positions = target_position,
            tolerances = [tol if i == joint_id-1 else 0.01 for i in range(len(self.joint_names))],
            timeout = timeout)

    # 获取躯干关节状态
    def get_torso_status(self) -> Optional[List[float]]:

        try:
            # 获取当前关节状态
            current_joint_states = self.robot.get_joint_states()

            # 获取起始位置
            joint_states = []
            for joint_name in self.joint_names:
                # 查找对应关节的位置
                found = False
                for state in current_joint_states['states']:
                    if state['name'] == joint_name:
                        pos = state['motor_position']
                        joint_states.append(pos)
                        found = True
                        break

                if not found:
                    logging.error(f"Error: Joint {joint_name} not found")
                    return None

            return joint_states

        except Exception as e:
            logging.error(f"Get torso status failed: {e}")
            return None

    # 释放GDK系统资源
    def close(self):
        if agibot_gdk.gdk_release() != agibot_gdk.GDKRes.kSuccess:
            logging.error("GDK release failed")
        else:
            logging.info("GDK released successfully")

if __name__ == "__main__":
    torso_control = TorsoControl()
    torso_control.control_torso_joints(positions=[0.0, 0.0, 0.0, 0.0, 0.0])
    # tol和loop_period参数未开发完成
    # torso_control.control_single_torso_joint(joint_id=5, target_pos=0.5, speed=0.1, timeout=5.0)
    torso_control.close()
