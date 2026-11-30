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

class HeadControl:
    
    """基于 HeadControl 类定义的机器人头部控制能力，单点姿态设置"""

    def __init__(self, ros_host: str = '192.168.1.236', ros_port: int = 9090, ros_connect: bool = True, ros=None):
        
        # 初始化工具函数
        self.Func_tool = Func(log_level=logging.INFO, project_name='HeadController')

        # 创建ROS连接
        self.ros_connection = ConnectRos(ros_host=ros_host, ros_port=ros_port, ros_connect=ros_connect, ros=ros)
        if not self.ros_connection.connect_flag:
            logging.error("ROS连接失败")
            raise RuntimeError("ROS连接失败，无法初始化控制器")

        self.subscribers = {}
        self.head_pub = {}

        self.state_lock = threading.Lock()

        # 初始化话题和服务
        self._init_topics_and_services()

    def _init_topics_and_services(self):
        """初始化ROS话题"""

        self.ros_connection.create_publisher(
            topic='/robot_head_motion_data',
            message_type='kuavo_msgs/robotHeadMotionData'
        )

        # TODO 当前SDK中无头部状态反馈话题，后续如有增加可在此处添加订阅和回调函数

        self.head_pub = self.ros_connection.publishers.copy()

    def _create_msg(self, positions: List[float], velocities: List[float]) -> dict:
        """创建控制消息"""
        
        timestamp = self.Func_tool.create_timestamp_message()

        # TODO: 根据实际消息结构调整字段名称和内容，目前假设为一个包含header和joint_data的消息
        return roslibpy.Message({
            "header": timestamp,
            "joint_data": positions
        })

    def control_head(self,
            yaw: float,
            pitch: float,
    ) -> None:
        """
        设置头部姿态
        
        Args:
            yaw: 头部偏航角，范围[-30, 30]度
            pitch: 头部俯仰角，范围[-25, 25]度
        
        Returns:
            None: 无返回值，直接发布头部目标姿态
        """
        
        # 将角度转换为弧度
        if not (-30 <= yaw <= 30) or not (-25 <= pitch <= 25):
            logging.error("输入的yaw或pitch超出安全范围，命令未发送")
            return

        # 创建消息并发布
        msg = self._create_msg(positions=[yaw, pitch], velocities=[0.5, 0.5])
        publisher = self.head_pub.get('/robot_head_motion_data')
        if publisher is None:
            logging.error("未找到头部控制publisher")
            return
        
        publisher.publish(msg)
        logging.info(f"已发布头部控制指令：yaw={yaw}°, pitch={pitch}°")

        success = True
        # TODO 当前缺乏判断逻辑，等待后续加入订阅后判断
        return success
    def get_head_pose(self) -> Optional[dict]:
        """
        获取当前头部姿态
        
        Returns:
            dict: 包含当前头部yaw和pitch的字典，格式如{"yaw": value, "pitch": value}，如果未获取到状态则返回None
        """
        # TODO: 当前SDK中无头部状态反馈话题，后续如有增加可在此处添加获取当前头部状态的逻辑
        pass

    def close(self):
        """关闭连接"""
        self.Func_tool.safe_close(self.ros_connection, 'close', "ROS连接")
        logging.info("控制器已关闭，ROS连接终止")

# 使用示例
if __name__ == '__main__':
    # 创建控制器
    headControl = HeadControl(ros_host='192.168.1.236', ros_port=9090)

    try:
        # TODO: 添加使用示例代码
        headControl.control_head(yaw=15, pitch=-10)
        logging.info("控制器创建成功")

    except KeyboardInterrupt:
        logging.info("\n用户中断程序")
    except Exception as e:
        logging.error(f"程序运行出错: {e}")
    finally:
        headControl.close()
        logging.info("连接已关闭")
