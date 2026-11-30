#! /usr/bin/env python3
# -*- coding: utf-8 -*-

import logging, time, roslibpy, threading, sys, os, copy, math
import numpy as np
from typing import Optional, List
from collections import deque

from pyquaternion import Quaternion

# 导入通信类
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..', '..', 'Communication'))
from Connect_Ros import ConnectRos

# 导入通用工具函数
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..', 'Utils'))
from Utils import Func

class CordinateTransformer_tf:

    """坐标系转换工具类，支持任意 TF 坐标系之间的点位转换。"""

    def __init__(self, ros_host: str = '192.168.1.86', ros_port: int = 9091, ros_connect: bool = True, ros=None):
        
        # 初始化工具函数
        self.Func_tool = Func(log_level=logging.INFO)

        # 创建ROS连接
        self.ros_connection = ConnectRos(ros_host=ros_host, ros_port=ros_port, ros_connect=ros_connect, ros=ros)
        if not self.ros_connection.connect_flag:
            logging.error("ROS连接失败")
            raise RuntimeError("ROS连接失败，无法初始化控制器")

        # 状态变量
        self.gripper_left_state: Optional[dict] = None  # 状态变量
        self.gripper_right_state: Optional[dict] = None  # 状态变量

        self.tf_cache = {}
        self.publishers = {}
        self.is_running = True
        self.last_update_time = time.time()
        self.state_lock = threading.Lock()

        # 初始化话题和服务
        self._init_topics_and_services()

    def _init_topics_and_services(self):
        """初始化ROS话题"""

        # 订阅tf
        self.ros_connection.create_subscriber(topic='/tf', message_type='tf2_msgs/TFMessage', callback=self._tf_callback)

    def _tf_callback(self, msg: dict):
        """TF 数据回调，更新缓存。"""
        with self.state_lock:
            transforms = msg.get('transforms', [])
            for transform in transforms:
                parent_frame = self.Func_tool.normalize_frame_name(transform['header']['frame_id'])
                child_frame = self.Func_tool.normalize_frame_name(transform['child_frame_id'])
                self.tf_cache[child_frame] = {
                    'parent_frame': parent_frame,
                    'translation': {
                        'x': transform['transform']['translation']['x'],
                        'y': transform['transform']['translation']['y'],
                        'z': transform['transform']['translation']['z'],
                    },
                    'rotation': {
                        'x': transform['transform']['rotation']['x'],
                        'y': transform['transform']['rotation']['y'],
                        'z': transform['transform']['rotation']['z'],
                        'w': transform['transform']['rotation']['w'],
                    },
                }
            self.last_update_time = time.time()

    def _get_transform_martix(self, source_frame: str, target_frame: str):

        """获取源坐标系到目标坐标系之间的变换矩阵。"""
        source_frame = self.Func_tool.normalize_frame_name(source_frame)
        target_frame = self.Func_tool.normalize_frame_name(target_frame)
        logging.warning(f"######################source frame, target frame is {source_frame}, {target_frame}")

        start_time = time.time()
        while time.time() - start_time < 5.0:

            if len(self.tf_cache) > 0:
                with self.state_lock:
                    current_tf_cache = copy.deepcopy(self.tf_cache)
                    break
            time.sleep(0.05)
        else:
            logging.error("未能接收到数据转换矩阵数据,退出程序")
            self.close()
            return None
        
        logging.warning(f"获取到tf_cache的数值")

        # 根据当前的信息直接变化
        if source_frame in current_tf_cache and current_tf_cache[source_frame]["parent_frame"] == target_frame:

            logging.warning(f"^^^^^^^^^^^^^^^^当前的source_frame 和target_frame的对应关系为{source_frame}->{target_frame},当前是正变换")

            return current_tf_cache[source_frame].copy()

        elif target_frame in current_tf_cache and current_tf_cache[target_frame]["parent_frame"] == source_frame:

            logging.warning(f"^^^^^^^^^^^^^^^^^^^当前的source_frame 和target_frame的对应关系为{source_frame}->{target_frame}，当前是逆变换")

            return self.Func_tool.inverse_transform(current_tf_cache[target_frame])

        # 查找变换路径
        logging.warning(f"当前无法直接获取{source_frame}->{target_frame}的变换,查找对应的变换路径解决相关问题")
        source_root_tf = self.Func_tool.find_transform_path(source_frame, current_tf_cache)
        target_root_tf = self.Func_tool.find_transform_path(target_frame, current_tf_cache)
        
        if source_root_tf.get("root_frame") != target_root_tf.get("root_frame"):
            return None

        source_to_root = {
            "translation": source_root_tf['translation'],
            "rotation": source_root_tf['rotation']
        }
        target_to_root = {
            "translation": target_root_tf['translation'],
            "rotation": target_root_tf['rotation']
        }

        root_to_target = self.Func_tool.inverse_transform(target_to_root)
        return self.Func_tool.compute_chain_transform(source_to_root, root_to_target)

    def get_pose_source_from_target(self, pose: dict, source_frame: str, target_frame: str, timeout :float = 5.0):
        """将点/位姿从源坐标系转换到目标坐标系。"""

        transform = self._get_transform_martix(source_frame, target_frame)

        start_time = time.time()
        while time.time() - start_time < timeout:
            if transform is not None:
                logging.warning(f"转换矩阵是{transform},^^^^^^^^^^^^^^^^^^^^^^^^^^")
                break
            transform = self._get_transform_martix(source_frame, target_frame)

        else:
            logging.info(f"❌ 无法获取机器人位姿：{source_frame} → {target_frame}")
            return None

        rot = Quaternion(
            w=transform['rotation']['w'],
            x=transform['rotation']['x'],
            y=transform['rotation']['y'],
            z=transform['rotation']['z'],
        )
        trans = np.array([
            transform['translation']['x'],
            transform['translation']['y'],
            transform['translation']['z'],
        ])

        point_vec = np.array([pose['x'], pose['y'], pose['z']])
        transformed_point = rot.rotate(point_vec) + trans

        pose_rot = None
        if {'qx', 'qy', 'qz', 'qw'}.issubset(pose):
            pose_rot = Quaternion(
                w=pose['qw'], x=pose['qx'], y=pose['qy'], z=pose['qz']
            )

        elif {'roll', 'pitch', 'yaw'}.issubset(pose):
            pose_rot = (
                Quaternion(axis=[0, 0, 1], angle=pose['yaw'])
                * Quaternion(axis=[0, 1, 0], angle=pose['pitch'])
                * Quaternion(axis=[1, 0, 0], angle=pose['roll'])
            )

        if pose_rot is not None:
            transformed_rot = rot * pose_rot

            rot_r, rot_p, rot_y  = self.Func_tool.quaternion_to_euler(qx = transformed_rot.x, 
                                                                     qy = transformed_rot.y,
                                                                     qz = transformed_rot.z,  
                                                                     qw = transformed_rot.w)
            return {
                'x': float(transformed_point[0]),
                'y': float(transformed_point[1]),
                'z': float(transformed_point[2]),
                'roll': float(rot_r),
                'pitch': float(rot_p),
                'yaw': float(rot_y),
            }

        return {
            'x': float(transformed_point[0]),
            'y': float(transformed_point[1]),
            'z': float(transformed_point[2]),
        }
    
    def get_transformer_martix(self, source_frame: str = 'map', target_frame: str = 'body', timeout :float = 5.0):
        """获取不同坐标系之间的矩阵。"""
        transform = self._get_transform_martix(source_frame, target_frame)

        start_time = time.time()

        while time.time() - start_time < timeout:

            transform = self._get_transform_martix(source_frame, target_frame)

            if transform is not None:

                logging.warning(f"转换矩阵是{transform}")
                rot_r, rot_p, rot_y  = self.Func_tool.quaternion_to_euler(qx = transform['rotation']['x'], qy = transform['rotation']['y'], 
                                                                          qz = transform['rotation']['z'], qw = transform['rotation']['w'])
                return {
                'x': float(transform['translation']['x']),
                'y': float(transform['translation']['y']),
                'z': float(transform['translation']['z']),
                'roll': float(rot_r),
                'pitch': float(rot_p),
                'yaw': float(rot_y),
                }
        else:
            logging.info(f"❌ 无法获取机器人位姿：{source_frame} → {target_frame}")
            return None

    def close(self):
        """关闭连接"""
        self.Func_tool.safe_close(self.ros_connection, 'close', "ROS连接")
        logging.info("控制器已关闭，ROS连接终止")

if __name__ == '__main__':

    # 创建控制器
    trans_martix = CordinateTransformer_tf(ros_host='192.168.1.233', ros_port=9091)
    logging.info("控制器创建成功")

    try:
        # TODO: 添加使用示例代码
        world_point = {'x': 2.6586, 'y': -1.5824, 'z': 1.2667}
        result = trans_martix.get_transformer_martix(source_frame = 'map', target_frame = 'body', )
        # result = trans_martix.get_pose_source_from_target(pose=world_point, source_frame="map", target_frame="body")
        logging.info(f"当前的结果是{result}")

    except KeyboardInterrupt:
        logging.info("\n用户中断程序")
    except Exception as e:
        logging.error(f"程序运行出错: {e}")
    finally:
        trans_martix.close()
        logging.info("连接已关闭")

