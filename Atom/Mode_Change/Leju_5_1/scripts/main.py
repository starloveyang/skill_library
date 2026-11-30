#! /usr/bin/env python3
# -*- coding: utf-8 -*-

import logging, time, roslibpy, threading, sys, os, copy
from typing import Optional, List, Tuple

from skill_library_1.skill_library.Atom.Change_Mode.Leju_5_1.scripts.main import MPC_MODES

# 导入通信类
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..', '..', 'Communication'))
from Connect_Ros import ConnectRos

# 导入通用工具函数
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..', 'Utils'))
from Utils import Func

class ModeChange:
    
    """基于 Leju 5 代手臂控制模式设置的原子能力，使用 rosbridge 调用 ROS 服务切换手臂控制模式。
    支持：
    - MPC 控制模式切换（set_mpc_control_mode）
    - 手臂控制模式切换（set_arm_control_mode）
    - 关闭 ROS 连接（close）
    """

    def __init__(self, ros_host: str = '192.168.20.81', ros_port: int = 9090, ros_connect: bool = True, ros=None):
        
        # 初始化工具函数
        self.Func_tool = Func(log_level=logging.INFO, project_name='ModeChange')

        # 创建ROS连接
        self.ros_connection = ConnectRos(ros_host=ros_host, ros_port=ros_port, ros_connect=ros_connect, ros=ros)
        
        if not self.ros_connection.connect_flag:
            logging.error("ROS连接失败")
            raise RuntimeError("ROS连接失败，无法初始化控制器")

        self.state_lock = threading.Lock()

        # 接受变量
        self.mpc_response = None
        self.arm_response = None

        # 初始化话题和服务
        self._init_topics_and_services()

    def _init_topics_and_services(self):
        """初始化ROS话题"""

        self.ros_connection.create_service(
            topic='/mobile_manipulator_mpc_control',
            message_type='kuavo_msgs/changeTorsoCtrlMode'
        )

        self.ros_connection.create_service(
            topic='change_arm_ctrl_mode',
            message_type='kuavo_msgs/changeArmCtrlMode'
        )
        self.service = self.ros_connection.services.copy()

    def _create_msg(self, control_mode: int) -> dict:
        """创建控制消息"""
        
        timestamp = self.Func_tool.create_timestamp_message()
        logging.debug(f"创建消息，control_mode={control_mode}, timestamp={timestamp}")
        
        return roslibpy.ServiceRequest({'control_mode': control_mode})

    def control_mpc_mode(self, control_mode: int,) -> bool:
        """
        MPC 控制模式编号
        
        Args:
            control_mode: MPC 控制模式编号，参考 MPC_MODES
        
        Returns:
            bool: 服务调用是否成功
        """
        logging.info(f"调用服务: 切换到模式 {control_mode} - {self.Func_tool.MPC_MODES[control_mode]}")
        
        if control_mode not in self.Func_tool.MPC_MODES.keys():
            logging.error(f"无效模式号 {control_mode}，允许值 {list(self.Func_tool.MPC_MODES.keys())}")
            return False
        
        service = self.service.get(f"/mobile_manipulator_mpc_control")
        if service is None:
            logging.error(f"未找到MPC控制模式切换service")
            return False
        
        control_mpc_message = self._create_msg(control_mode=control_mode)
        self.mpc_response = service.call(control_mpc_message) 
        success = self.mpc_response.get('result', False)

        # 处理响应
        if success:
            logging.info(f"✓ 成功切换到模式 {control_mode}: {MPC_MODES[control_mode]}")
   
        else:
            logging.warning(f"✗ 服务调用失败")
        return success

    def control_arm_mode(self,
            control_mode: int,
    ) -> bool:
        """
        手臂控制模式编号
        
        Args:
            control_mode: 手臂控制模式编号，参考 Arm_MODES
        
        Returns:
            bool: 服务调用是否成功，以及返回消息
        """
        logging.info(f"调用服务: 切换到模式 {control_mode} - {self.Func_tool.Arm_MODES[control_mode]}")
        
        if control_mode not in self.Func_tool.Arm_MODES.keys():
            logging.error(f"无效模式号 {control_mode}，允许值 {list(self.Func_tool.Arm_MODES.keys())}")
            return False
        
        service = self.service.get(f"change_arm_ctrl_mode")
        if service is None:
            logging.error(f"未找到手臂控制模式切换service")
            return False
        
        control_arm_message = self._create_msg(control_mode=control_mode)
        self.arm_response = service.call(control_arm_message) 
        success = self.arm_response.get('result', False)

        # 处理响应
        if success:
            logging.info(f"✓ 成功切换到模式 {control_mode}: {self.Func_tool.Arm_MODES[control_mode]}")
   
        else:
            logging.warning(f"✗ 服务调用失败")
        return success

    def get_mpc_state(self,
    ) -> float:
        """       
        Returns:
            float: 获取当前MPC控制模式状态，返回模式编号或 None
        """

        message = self.mpc_response.get('message', '')
        with self.state_lock:
            return message

    def get_armmode_state(self,
    ) -> int:
        """
        Returns:
            int: 获取当前手臂控制模式状态，返回模式编号或 None
        """
        message = self.arm_response.get('message', '')
        with self.state_lock:
            return message

    def close(self):
        """关闭连接"""
        self.Func_tool.safe_close(self.ros_connection, 'close', "ROS连接")
        logging.info("控制器已关闭，ROS连接终止")

# 使用示例
if __name__ == '__main__':
    # 创建控制器
    modeChange = ModeChange(ros_host='192.168.20.81', ros_port=9090)

    try:
        # TODO: 添加使用示例代码
        modeChange.control_mpc_mode(control_mode=1)
        logging.info("控制器创建成功")

    except KeyboardInterrupt:
        logging.info("\n用户中断程序")
    except Exception as e:
        logging.error(f"程序运行出错: {e}")
    finally:
        modeChange.close()
        logging.info("连接已关闭")
