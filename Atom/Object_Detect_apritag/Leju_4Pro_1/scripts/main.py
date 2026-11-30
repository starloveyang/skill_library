#! /usr/bin/env python3
# -*- coding: utf-8 -*-

import logging, time, roslibpy, threading, sys, os, copy
import numpy as np
from typing import Optional, List

# 导入通信类
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..', '..', 'Communication'))
from Connect_Ros import ConnectRos

# 导入通用工具函数
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..', 'Utils'))
from Utils import Func

class ObjectDetectApriltag:

    """目标检测能力，基于AprilTag实现，提供单次检测和多次平均检测两种模式。"""

    def __init__(self, ros_host: str = '192.168.1.236', ros_port: int = 9090, ros_connect: bool = True, ros=None):
        
        # 初始化工具函数
        self.Func_tool = Func(log_level=logging.INFO, project_name='ObjectDetectApriltag')

        # 创建ROS连接
        self.ros_connection = ConnectRos(ros_host=ros_host, ros_port=ros_port, ros_connect=ros_connect, ros=ros)
        if not self.ros_connection.connect_flag:
            logging.error("ROS连接失败")
            raise RuntimeError("ROS连接失败，无法初始化控制器")

        # 状态变量
        self.subscribers = {}
        self.apritag_message = None

        self.state_lock = threading.Lock()

        # 初始化话题和服务
        self._init_topics_and_services()

    def _init_topics_and_services(self):
        """初始化ROS话题"""

        # 订阅AprilTag检测结果话题，获取基于机器人基坐标系的坐标，调用'/tag_detections'获取基于相机坐标系的坐标
        self.ros_connection.create_subscriber(
            topic='/robot_tag_info',
            message_type='apriltag_ros/AprilTagDetectionArray',
            callback=self._apritag_callback
        )
    
    def _apritag_callback(self, msg):
        """
        AprilTag消息回调函数，处理接收到的AprilTag消息。
        :param msg: 接收到的ROS消息。
        """
        self.apritag_message = msg
    
    def get_apriltag_by_id(self, tag_id, timeout=5.0):
        """
        根据ID获取特定的AprilTag数据。
        :param tag_id: 要查找的AprilTag的ID。
        :param timeout: 超时时间（秒），默认为5秒。
        :return: 匹配的AprilTag数据字典，或None（如果未找到）。
        """
        try:

            start_time = time.time()
            while time.time() - start_time < timeout:
                with self.state_lock:
                    if self.apritag_message is not None:
                        current_message = copy.deepcopy(self.apritag_message)
                        break
                time.sleep(0.05)
            else:
                logging.error("未能接收到AprilTag数据,退出程序")
                self.close()
                sys.exit(1)
            
            # 解析消息，查找指定ID的标签
            if 'detections' not in current_message:
                logging.error("消息中没有detections字段")
                return None
            
            for detection in current_message['detections']:
                try:

                    # 检查ID是否匹配
                    if not detection.get('id', []) or detection.get('id', [])[0] != tag_id:
                        continue

                    # 解析姿态信息
                    pos_x, pos_y, pos_z, orient_x, orient_y, orient_z, orient_w = self.Func_tool.parse_tag_pose(detection)
                    
                    # 将四元数转换为yaw角
                    yaw_angle = self.Func_tool.quaternion_to_euler(orient_w, orient_x, orient_y, orient_z)
                    
                    # 构建AprilTag数据字典
                    return  {
                        "id": tag_id,
                        "off_horizontal": round(pos_x, 3),
                        "off_camera": round(pos_y, 3),
                        "off_vertical": round(pos_z, 3),
                        "yaw_angle": round(yaw_angle, 3)
                    }
                    
                except Exception as e:
                    logging.error(f"解析检测数据时出错: {e}")
                    continue
            
            logging.error(f"未找到ID为{tag_id}的AprilTag")
            return None
            
        except Exception as e:
            logging.error(f"获取AprilTag数据时出错: {e}")
            return None
    
    def get_averaged_apriltag_by_id(self, tag_id, num_samples=10, timeout=5.0):
        """
        获取指定ID的AprilTag的平均位置和姿态数据。
        :param tag_id: 要查找的AprilTag的ID。
        :param num_samples: 用于计算平均值的样本数量，默认为10。
        :param timeout: 每次获取数据的超时时间，默认为5秒。
        :return: 包含平均位置和姿态的字典。
        """
        data_list = []
        attempts = 0
        max_attempts = num_samples  # 最大尝试次数

        logging.info(f"开始收集ID为{tag_id}的AprilTag数据，需要{num_samples}个样本...")
        while len(data_list) < num_samples and attempts < max_attempts:
            tag_data = self.get_apriltag_by_id(tag_id, timeout)
            if tag_data:
                data_list.append(tag_data)
                logging.info(f"已收集 {len(data_list)}/{num_samples} 个样本")
            else:
                logging.warning(f"未找到ID为{tag_id}的AprilTag，等待重试... ({attempts+1}/{max_attempts})")
                time.sleep(0.5)  # 等待0.5秒后重试
            
            attempts += 1

        if len(data_list) == 0:
            logging.error(f"未收集到ID为{tag_id}的AprilTag的任何数据")
            return None

        # 使用numpy计算平均值
        avg_off_horizontal = np.mean([tag["off_horizontal"] for tag in data_list])
        avg_off_camera = np.mean([tag["off_camera"] for tag in data_list])
        avg_off_vertical = np.mean([tag["off_vertical"] for tag in data_list])
        avg_yaw_angle = np.mean([tag["yaw_angle"] for tag in data_list])

        result = {
            "id": tag_id,
            "avg_off_horizontal": round(avg_off_horizontal, 3),
            "avg_off_camera": round(avg_off_camera, 3),
            "avg_off_vertical": round(avg_off_vertical, 3),
            "avg_yaw_angle": round(avg_yaw_angle, 3),
            "samples_collected": len(data_list)
        }
        
        logging.info(f"\nAprilTag ID {result['id']}的平均数据:")
        logging.info(f"  水平偏移: {result['avg_off_horizontal']} 米")
        logging.info(f"  相机偏移: {result['avg_off_camera']} 米")
        logging.info(f"  垂直偏移: {result['avg_off_vertical']} 米")
        logging.info(f"  偏航角: {result['avg_yaw_angle']}°")
        logging.info(f"  样本数量: {result['samples_collected']}")
        
        return result
    
    def close(self):
        """关闭连接"""
        self.Func_tool.safe_close(self.ros_connection, 'close', "ROS连接")
        logging.info("控制器已关闭，ROS连接终止")

if __name__ == '__main__':
    # 创建ObjectDetectApriltag实例
    processor = ObjectDetectApriltag(ros_host='192.168.20.81', ros_port=9090)
    
    try:
        # 获取ID为6的AprilTag的平均数据
        tag_data = processor.get_averaged_apriltag_by_id(tag_id=2, num_samples=5)
        
    except KeyboardInterrupt:
        logging.info("\n用户中断程序")
    except Exception as e:
        logging.error(f"程序运行出错: {e}")
    finally:
        processor.close()
        logging.info("连接已关闭")
