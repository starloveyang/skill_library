#! /usr/bin/env python3
# -*- coding: utf-8 -*-
# Agibot G2 Chassis Relative Movement Skill

import logging, os, sys
import agibot_gdk
import time, math
from typing import List, Optional, Dict

# 导入通信类
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..', '..', 'Communication'))
from Connect_Gdk import ConnectGdk

# 导入通用工具函数
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..', 'Utils'))
from Utils import Func

class WooshMove:

    def __init__(self):

        # 初始化工具函数
        self.Func_tool = Func(log_level=logging.INFO, project_name='WooshMove')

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

        self.chassis_init()

    # 初始化底盘状态
    def chassis_init(self):

        # 等待PNC初始化
        self.pnc = agibot_gdk.Pnc()
        time.sleep(2)

        for i in range(10):

            chassis_status = self.get_chassis_status()

            # 对当前任务状态进行判断
            if chassis_status.state == 7 or chassis_status.state == 9:
                logging.info("Chassis is not ready")
                # 请求底盘控制权限
                try:
                    self.pnc.request_chassis_control(0)
                    time.sleep(1)
                    logging.info("Chassis control permission request sent successfully")
                except Exception as e:
                    logging.error(f"Chassis control permission request failed: {e}")
            elif chassis_status.state == 2:
                logging.info("Chassis is ready")
                break

    # 获取底盘状态
    def get_chassis_status(self):

        try:
            chassis_status = self.pnc.get_task_state()
            logging.info(f"PNC task state: {chassis_status.state}")
            logging.info(f"PNC task ID: {chassis_status.id}")
            logging.info(f"PNC task message: {chassis_status.message}")
            logging.info(f"PNC task type: {chassis_status.type}")
            return chassis_status
        except Exception as e:
            logging.error(f"Failed to get chassis status: {e}")
            return None

    # 底盘相对移动接口
    def move_robot(self,
            axis: str = 'x',
            target_value: float = 0.5,
            speed: Optional[float] = 0.5,
            tolerance: Optional[float] = 0.02,
            timeout: Optional[float] = 1.0,
    ) -> Dict:

        if axis not in ['x', 'y', 'z']:
            logging.error("Invalid axis. Please choose 'x', 'y', or 'z'.")
            return False

        # 计算移动时间
        if target_value == 0:
            logging.info("Target value is 0")
            logging.info("The chassis moves to the target position completed")
            return True
        else:
            move_time = (abs(target_value)) / (abs(speed)) if speed != 0 else 0

        # 判断移动时间是否超过超时时间
        if move_time > timeout:
            logging.error("Move time exceeds timeout")
            return False

        # 创建速度指令(阿克曼行走)
        twist = agibot_gdk.Twist()
        twist.linear.x = speed if axis == 'x' and speed is not None else 0.0
        twist.linear.y = speed if axis == 'y' and speed is not None else 0.0
        twist.angular.z = speed if axis == 'z' and speed is not None else 0.0

        logging.info(f"Twist: {twist.linear.x}, {twist.linear.y}, {twist.angular.z}")

        # 获取当前时间
        start_time = time.time()

        # 废弃方案
        # # 循环移动，直到达到目标位置或超时
        # while time.time() - start_time <= timeout:
        #     for i in range(math.ceil(move_time)):
        #         chassis_status = self.get_chassis_status()
        #         logging.info(f"Chassis status: {chassis_status.state}")
        #         if chassis_status.state == 2:
        #             result = self.pnc.move_chassis(twist)
        #             logging.info(f"result: {result}")
        #             # if result is not True:
        #             #     logging.error("Chassis move request sent failed")
        #             #     return False
        #             logging.info(f"Chassis move request sent successfully ({i}/{move_time})")
        #             time.sleep(0.1)
        #         elif chassis_status.state == 9:
        #             logging.info("The chassis moves to the target position completed")
        #             return True
        #         else:
        #             logging.info("Chassis is not ready, please check the chassis status")

        #         time.sleep(0.1)

    # 释放GDK系统资源
    def close(self):
        if agibot_gdk.gdk_release() != agibot_gdk.GDKRes.kSuccess:
            logging.error("GDK release failed")
        else:
            logging.info("GDK released successfully")

if __name__ == '__main__':
    woosh_move = WooshMove()
    woosh_move.move_robot(axis='x', target_value=2, speed=-0.5, timeout=5.0)
    woosh_move.close()
