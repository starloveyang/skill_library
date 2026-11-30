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

class WooshNavigation:
    """
    三轮底盘控制器。

    提供地图坐标导航能力，通过 HTTP 接口下发底盘控制指令。
    """

    NAVIGATION_API_URL = "http://localhost:8000/api/v1/mujoco/control/robot_control"
    DEFAULT_NAVIGATION_TIMEOUT = 30.0

    def __init__(self, ros_host: str = "localhost", ros_port: int = 8000):
        
        # 初始化工具函数
        self.Func_tool = Func(log_level=logging.INFO, project_name='WooshNavigation')

        # 创建HTTP连接
        self.http_connection = ConnectHttp(http_host=ros_host, http_port=ros_port)

        self.navigation_result: Optional[Dict[str, Any]] = None
        self.navigation_error: Optional[str] = None
        
        logging.info("✅ 底盘控制器初始化完成")

    # 地图导航接口
    def navigate_to_map_pose(self,x: float,y: float,yaw: float = 0.0,
        target_point_type: int = 1, frame_id: str = 'map', timeout: float = None) -> bool:

        """
        导航到地图坐标系下的目标点。
        :param x: 地图坐标X (m)
        :param y: 地图坐标Y (m)
        :param yaw: 目标偏航角（度）
        :param target_point_type: 目标点类型，默认 1
        :param frame_id: 坐标系，默认 "map"
        :param timeout: 超时时间（秒），默认使用 DEFAULT_NAVIGATION_TIMEOUT
        :return: 导航是否成功
        """

        timeout = timeout or self.DEFAULT_NAVIGATION_TIMEOUT

        angle = [x, y, yaw]
        payload = {
            "action": "robot_control",
            "timestamp": int(time.time()),
            "params": {
                "scene_name": "palletizing_depalletizing_001",
                "scene_id": "1",
                "robot_name": "r1_pro_chassis",
                "robot_id": "1",
                "part": "chassis",
                "frame_id": frame_id,
                "target_point_type": target_point_type,
                "angle": angle
            },
            "timeout": int(time.time() * 1000) + int(timeout * 1000),
        }

        try:
            logging.info(f"\n🗺️  开始地图导航：")
            logging.info(f"  目标坐标：X={x:.2f}m, Y={y:.2f}m, Yaw={yaw:.2f}m")
            logging.info(f"  目标类型：{target_point_type} | 坐标系：{frame_id} | 超时：{timeout}秒")

            success = self.http_connection.send_command(payload, timeout=timeout)
            if success and not self.navigation_error:
                logging.info("✅ 导航任务执行成功！")
                return True
            logging.error(f"❌ 导航任务执行失败：{self.navigation_error or '未知错误'}")
            return False

        except Exception as e:
            logging.error(f"❌ 执行地图导航时异常: {str(e)}")
            self.navigation_error = str(e)
            return False

def main():
    try:
        chassis = WooshNavigation(ros_host = "localhost", ros_port = 8000)
        time.sleep(1.5)
        position_x = 1
        position_y = 0.5
        position_yaw = 0
        success = chassis.navigate_to_map_pose(x=position_x, y=position_y, yaw=position_yaw, timeout=30.0)
        # 地图导航
        print(f"\n目标坐标：X={position_x}, Y={position_y}, Yaw={position_yaw}")
        input("按回车开始地图导航...")

        time.sleep(1)
        logging.info(f"导航结果：{'成功' if success else '失败'}")
        input("\n按回车继续（导航已完成）...")

    except KeyboardInterrupt:
        logging.info("🛑 用户中断控制程序")
    except Exception as e:
        logging.error(f"❌ 导航过程中发生异常：{str(e)}")
    finally:
        logging.info("🔌 控制器已关闭")

if __name__ == "__main__":
    main()