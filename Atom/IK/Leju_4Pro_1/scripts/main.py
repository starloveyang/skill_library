
#! /usr/bin/env python3
# -*- coding: utf-8 -*-

import math
import logging, time, roslibpy, threading, sys, os, copy
from typing import Optional, List

# 导入通信类
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..', '..', 'Communication'))
from Connect_Ros import ConnectRos

# 导入通用工具函数
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..', 'Utils'))
from Utils import Func

class IK:

    """基于 drake 的运动学反解和正解。"""
    def __init__(self, ros_host: str = '192.168.1.86', ros_port: int = 9091, ros_connect: bool = True, ros=None):
        
        # 初始化工具函数
        self.Func_tool = Func(log_level=logging.INFO, project_name='IKController')

        # 创建ROS连接
        self.ros_connection = ConnectRos(ros_host=ros_host, ros_port=ros_port, ros_connect=ros_connect, ros=ros)
        if not self.ros_connection.connect_flag:
            logging.error("ROS连接失败")
            raise RuntimeError("ROS连接失败，无法初始化控制器")

        # 状态变量
        self.IK_state: Optional[dict] = None  # 状态变量
        self.FK_state: Optional[dict] = None  # 状态变量

        self.state_lock = threading.Lock()

        self.service = {}

        # 初始化话题和服务
        self._init_topics_and_services()

    def _init_topics_and_services(self):
        """初始化ROS话题"""

        # 创建FK服务客户端
        self.ros_connection.create_service(
            topic='/ik/fk_srv',
            message_type='motion_capture_ik/fkSrv'
        )

        # 创建IK服务客户端
        self.ros_connection.create_service(
            topic='/ik/two_arm_hand_pose_cmd_srv',
            message_type='motion_capture_ik/twoArmHandPoseCmdSrv'
        )
        
        self.service = self.ros_connection.services.copy()

    def _creat_FK_message(self, joints_rad: List[float]) -> roslibpy.ServiceRequest:
        """创建FK服务请求消息"""
        request = roslibpy.ServiceRequest({'q': joints_rad})
        return request

    def _creat_IK_message(self, left_pose: dict, right_pose: dict) -> roslibpy.ServiceRequest:
        """创建IK服务请求消息"""
        request_dict = {
            'hand_poses': {
                'header': {
                    'seq': 0,
                    'stamp': {'secs': 0, 'nsecs': 0},
                    'frame_id': 'world'
                },
                'left_pose': {
                    'pos_xyz': left_pose.get('pos', [0.0, 0.0, 0.0]),
                    'quat_xyzw': left_pose.get('quat', [0.0, 0.0, 0.0, 1.0]),
                    'elbow_pos_xyz': [0.0, 0.0, 0.0],
                    'joint_angles': [0.0] * 7
                },
                'right_pose': {
                    'pos_xyz': right_pose.get('pos', [0.0, 0.0, 0.0]),
                    'quat_xyzw': right_pose.get('quat', [0.0, 0.0, 0.0, 1.0]),
                    'elbow_pos_xyz': [0.0, 0.0, 0.0],
                    'joint_angles': [0.0] * 7
                }
            },
            'use_custom_ik_param': False,
            'joint_angles_as_q0': False,
            'ik_param': {
                'major_optimality_tol': 1e-3,
                'major_feasibility_tol': 1e-3,
                'minor_feasibility_tol': 1e-3,
                'major_iterations_limit': 1000,
                'oritation_constraint_tol': 0.1,
                'pos_constraint_tol': 0.001,
                'pos_cost_weight': 1.0
            },
            'frame': 0
        }
        request = roslibpy.ServiceRequest({
            'twoArmHandPoseCmdRequest': request_dict
        })
        return request
        
    def get_FK_state(self, joints_rad: List[float]):
        """获取当前FK状态"""
        request = self._creat_FK_message(joints_rad)

        service = self.service.get('/ik/fk_srv')
        if service is None:
            logging.error("FK服务未找到，无法调用")
            return None
        
        try:
            logging.info('正在调用FK服务...')
            response = service.call(request)

            if not response or not response['success']:
                logging.error("FK服务返回失败")
                return None
            
            # 提取手部位姿
            hand_poses = response['hand_poses']
            left_pos = hand_poses['left_pose']['pos_xyz']
            left_quat = hand_poses['left_pose']['quat_xyzw']
            right_pos = hand_poses['right_pose']['pos_xyz']
            right_quat = hand_poses['right_pose']['quat_xyzw']
            result = {
                'left': {'pos': left_pos, 'quat': left_quat},
                'right': {'pos': right_pos, 'quat': right_quat}
            }
            logging.info(f'FK计算成功: {result}')
            return result
        
        except Exception as e:
            logging.error(f'FK计算失败: {e}')
            return None
    
    def get_IK_state(self, left_pose: dict, right_pose: dict):
        """逆向运动学 - 根据末端位姿计算关节角度"""

        request = self._creat_IK_message(left_pose, right_pose)

        service = self.service.get('/ik/two_arm_hand_pose_cmd_srv')
        if service is None:
            logging.error("IK服务未找到，无法调用")
            return None
        try:
            logging.info('正在调用IK服务...')
            response = service.call(request)

            if not response or not response.get('success', False):
                logging.error("IK求解失败，服务返回失败")
                return None

            q_arm = response.get('q_arm', [])
            logging.warning(f'IK求解成功，得到关节角度: {q_arm}')

            if q_arm:
                # 转换为角度制
                ik_joints = [angle * 180.0 / math.pi for angle in q_arm]
                logging.info(f'IK计算成功，得到关节角度: {ik_joints}')
                return ik_joints
            else:
                logging.error("IK求解失败，未返回关节角度")
                return None

        except Exception as e:
            logging.error(f'IK计算失败: {e}')
            return None
    
    def close(self):
        """关闭连接"""
        self.Func_tool.safe_close(self.ros_connection, 'close', "ROS连接")
        logging.info("控制器已关闭，ROS连接终止")

# 使用示例
if __name__ == '__main__':
    # 创建控制器
    IKControl = IK(ros_host='192.168.1.236', ros_port=9090)
    logging.info("控制器创建成功")

    try:
        # TODO: 添加使用示例代码
        # 1. 测试正向运动学
        print("=== 测试正向运动学 ===")
        test_joints = [0.0] * 14  # 14个关节角度（7左+7右）
        IKControl.get_FK_state(joints_rad=test_joints)

        # 2. 测试逆向运动学（使用FK的结果）
        print("\n=== 测试逆向运动学 ===")
        left_pose = {
            'pos': [0.3, 0.2, 0.5],  # 位置 (x, y, z)
            'quat': [0.0, 0.0, 0.0, 1.0]  # 姿态四元数 (x, y, z, w)
        }
        right_pose = {
            'pos': [0.3, -0.2, 0.5],
            'quat': [0.0, 0.0, 0.0, 1.0]
        }
        ik_result2 = IKControl.get_IK_state(left_pose, right_pose)
        if ik_result2:
            print(f"IK求解成功，得到关节角度: {ik_result2}")
        else:
            print("IK求解失败")
  

    except KeyboardInterrupt:
        logging.info("\n用户中断程序")
    except Exception as e:
        logging.error(f"程序运行出错: {e}")
    finally:
        IKControl.close()
        logging.info("连接已关闭")
