#! /usr/bin/env python3
# -*- coding: utf-8 -*-

import math, time, logging, subprocess, json, sys, os
from typing import Optional, List, Dict, Any

# 导入通信类
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..', '..', 'Communication'))
from Connect_Http import ConnectHttp

# 导入通用工具函数
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..', 'Utils'))
from Utils import Func

class WooshMove:
    """仿真底盘控制器 - 通过HTTP接口控制仿真环境中的机器人运动"""
    # ========== 默认配置 ==========
    DEFAULT_LINEAR_SPEED_X = 0.1                # X轴线速度 (m/s)
    DEFAULT_LINEAR_SPEED_Y = 0.08               # Y轴线速度 (m/s)
    DEFAULT_ANGULAR_SPEED_Z = 15.0              # Z轴角速度 (°/s)
    DEFAULT_POSITION_TOLERANCE = 0.02           # 位置误差阈值 (m)
    DEFAULT_ANGLE_TOLERANCE = 0.5               # 角度误差阈值 (°)
    DEFAULT_MOTION_TIMEOUT = 10.0               # 运动超时时间 (s)
    ANGULAR_DECEL_THRESHOLD = 5.0               # 旋转减速阈值 (°)

    def __init__(self, ros_host: str = "localhost", ros_port: int = 8000):
        """
        初始化仿真底盘控制器
        
        Args:
            ros_host: HTTP服务主机地址
            ros_port: HTTP服务端口号
        """

        # 初始化工具函数
        self.Func_tool = Func(log_level=logging.INFO, project_name='WooshMove')
        
        # 创建HTTP连接
        self.http_connection = ConnectHttp(http_host=ros_host, http_port=ros_port)
        
        # 记录原始角速度（用于旋转减速）
        self._angular_original_speed = 0.0

        logging.info("✅ 底盘控制器初始化完成")

    def move_robot(self, axis: str, target_value: float, speed: Optional[float] = None, tolerance: Optional[float] = None, timeout: Optional[float] = None):
        """
        控制机器人沿指定轴移动或旋转
        
        Args:
            axis: 运动轴 ('x'-前后, 'y'-左右, 'z'-旋转/yaw)
            target_value: 目标值 (x/y: 米, z: 度)
            speed: 运动速度 (x/y: m/s, z: °/s), None时使用默认值
            tolerance: 到位误差阈值 (x/y: 米, z: 度)
            timeout: 超时时间 (秒)
        """

        # 1. 参数校验
        if axis not in ['x', 'y', 'z']:
            logging.error(f"❌ 无效的运动轴：{axis}，仅支持 x/y/z")
            return 

        # 2. 设置默认参数
        if speed is None:
            speed = self.DEFAULT_LINEAR_SPEED_X if axis == 'x' else (
                self.DEFAULT_LINEAR_SPEED_Y if axis == 'y' else self.DEFAULT_ANGULAR_SPEED_Z)

        if tolerance is None:
            tolerance = self.DEFAULT_POSITION_TOLERANCE if axis in ['x', 'y'] else self.DEFAULT_ANGLE_TOLERANCE

        if timeout is None:
            timeout = self.DEFAULT_MOTION_TIMEOUT

        # 3. 限制速度范围
        if axis in ['x', 'y']:
            speed = max(min(speed, 0.3), -0.3)  # 线速度限制在 ±0.3 m/s
            target_speed = speed if target_value > 0 else -abs(speed)

        else:  # z 轴
            speed = max(min(speed, 30.0), -30.0)  # 角速度限制在 ±30 °/s
            target_speed = math.radians(speed if target_value > 0 else -abs(speed))
            self._angular_original_speed = target_speed  # 保存初始角速度，供减速阶段使用

        # 4. 输出日志
        axis_name = {"x": "X轴（前后）", "y": "Y轴（左右）", "z": "Z轴（旋转）"}
        unit = {"x": "米", "y": "米", "z": "度"}
        speed_unit = {"x": "m/s", "y": "m/s", "z": "°/s"}
        logging.info(f" 🚀 开始{axis_name[axis]}运动：")
        logging.info(f"  车体目标：{target_value}{unit[axis]} | 速度：{abs(speed)}{speed_unit[axis]}")
        logging.info(f"  到位阈值：{tolerance}{unit[axis]} | 超时时间：{timeout}秒")
        if axis == 'z':
            logging.info(
                f"  旋转优化：初始角速度={math.degrees(target_speed):.1f}°/s | 减速阈值={self.ANGULAR_DECEL_THRESHOLD}°")

        # 5. 构造控制参数
        # 约定：x/y 位移写入 angle[0]/angle[1]，z 旋转弧度写入 angle[2]
        angle: List[float]
        if axis == "z":
            angle = [0.0, 0.0, math.radians(float(target_value))]
        elif axis == "x":
            angle = [float(target_value), 0.0, 0.0]
        else:  # axis == "y"
            angle = [0.0, float(target_value), 0.0]

        # 6. 发送控制命令
        payload = {
            "action": "robot_control",
            "timestamp": int(time.time()),
            "params": {
                "scene_name": "palletizing_depalletizing_001",
                "scene_id": "1",
                "robot_name": "r1_pro_chassis",
                "robot_id": "1",
                "part": "self-chassis",
                "angle": angle,
            },
            "timeout": int(time.time() * 1000) + 30_000,
        }

        if payload is not None:
            logging.info("🚀 启动运动")
            return self.http_connection.send_command(payload)

        else:
            logging.error("❌ 发送控制命令失败")
            return 

def main():
    """主函数 - 演示仿真底盘控制"""
    
    chassis = WooshMove(ros_host = "localhost", ros_port = 8000)
    # x,y单位为米，输入示例：(axis="x", target_value=0.5, speed=0.1, tolerance=0.01, timeout=15.0)
    # z单位为°，输入示例：(axis="z", target_value=180, speed=60, tolerance=0.01, timeout=15.0)
    chassis.move_robot(axis="x", target_value=-0.5, speed=0.1, tolerance=0.01, timeout=15.0)

if __name__ == "__main__":
    main()