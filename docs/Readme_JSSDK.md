# 基于JS-SDK的开发手册

## Step1、创建文件夹(根据不同的类型在不同文件夹下进行创建，主要分为Atom、Behavioral、Solver，以下均以Atom举例)
- 根据JS-SDK的类型将其放到对应的文件夹：
   - Coordinate_transformation（坐标转换）、ForceFeedback（力控）Gripper_Control（夹爪控制）、Head_Control（头部控制）、IK（正解逆解）、Joint_Control（手臂关节控制）、Joint_EEFPose_Control（手臂末端控制）、Mode_Change（模式切换-有些机器人运动之前需要进行模式切换）、Object_Detect_apritag（目标检测-apritag）、Object_Detect_Yolo（目标检测-yolo）、
   Torso_Control（躯干控制）、WooshMove（相对移动）、WooshNavigation（导航）

- 在相关文件夹创建对应机器人文件夹：创建规范如下：机器人名称_机器人型号_机器人软件版本型号，创建相关文件夹后如下：
  - Atom
    - Gripper_Control
      - Galaxea_R1_Pro
    - Utils（功能函数文件夹，后续详细介绍其功能和包含的内容）

- 在当前文件夹下创建packages文件夹和源代码文件夹
  - Atom
    - Gripper_Control
      - Galaxea_R1_Pro
        - packages
          - GripperControl.yaml(和下方main函数中的类名对应)
        - scripts
          - main.py(主函数文件)

## Step2、创建描述文件
- GripperControl.yaml

```yaml

kind: Atom  #代表当前是原子能力
spec:
  version: 2.0.0  # 当前能力的版本
  
metadata:
  Ab_name: GripperControl  # 当前的能力--与函数类型相同
  Ro_name: Leju_woosh  # 轮臂机器人
  freedom: 7  # 手臂自由度
  EEF_name: claw  # 夹爪
  
paramaters:
  Controlxxx: XXX  # 当前控制函数1
      inputs: XXX # 输入的介绍
      outputs: XXX # 输出的相关介绍
  Contro2xxx: XXX  # 当前控制函数2
      inputs: XXX # 输入的介绍
      outputs: XXX # 输出的相关介绍
  get1xxx: XXX  # 当前获取状态相关函数
      inputs: XXX # 输入的介绍
      outputs: XXX # 输出的相关介绍
  get2xxx: XXX  # 当前获取状态相关函数
      inputs: XXX # 输入的介绍
      outputs: XXX # 输出的相关介绍
  close:  # 通用函数
    inputs:
      type: "None"
      description: "无"
    outputs:
      type: "None"
      description: "关闭ROS连接"

description:
  TODO: 需要添加的描述文件
  
config:
  ros_host: 192.168.1.235  # 当前rosbrige的地址
  ros_port: 9091  # 当前rosbrige的地址
  publish1:   # 当前发布者函数
    topic: xxx  # 话题
    message: xxx  # 消息类型
  publish2:  # 当前发布者函数
    topic: xxx  # 话题
    message: xxx  # 消息类型
  service1:  # 当前发布者函数
    topic: xxx  # 话题
    message: xxx  # 消息类型
  subcribe1: # 当前订阅者函数
    topic: xxx  # 话题
    message: xxx  # 消息类型
    callback: xxx  # callbcak函数名称
  subcribe2:   # 当前订阅者函数
    topic: xxx  # 话题
    message: xxx  # 消息类型
    callback: xxx  # callbcak函数名称

```

## Step3、根据描述文件生成相关的代码

- Step3-1（根据.yaml文件调用相关的工具生成main函数）：
  
  - 具体代码生成readme参考 [README_tool_generate.md](../skill_generation_tool/README_tool_generate.md)文件
  - 生成的main函数中必须包含control(控制函数)和get函数【ps：默认某些状态获取的功能中可以只包含get函数】
  - 根据机器人sdk添加业务逻辑控制函数和消息类型函数

```python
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

class GripperControl:
    
    """基于 LejuClawController 类定义的夹爪与灵巧手控制能力，包含夹爪发布、灵巧手控制、状态订阅等接口。"""

    def __init__(self, ros_host: str = '192.168.1.236', ros_port: int = 9090, ros_connect: bool = True, ros=None):
        
        # 初始化工具函数
        self.Func_tool = Func(log_level=logging.INFO)

        # 创建ROS连接
        self.ros_connection = ConnectRos(ros_host=ros_host, ros_port=ros_port, ros_connect=ros_connect, ros=ros)
        if not self.ros_connection.connect_flag:
            logging.error("ROS连接失败")
            raise RuntimeError("ROS连接失败，无法初始化控制器")

        # 状态变量
        self.leju_claw_state: Optional[dict] = None  # 状态变量

        self.subscribers = {}
        self.services = {}

        self.state_lock = threading.Lock()

        # 初始化话题和服务
        self._init_topics_and_services()

    def _init_topics_and_services(self):
        """初始化ROS话题和服务"""

        self.ros_connection.create_service(
            topic='/control_robot_leju_claw',
            message_type='kuavo_msgs/controlLejuClaw'
        )

        # 订阅leju_claw_state
        self.ros_connection.create_subscriber(
            topic='/leju_claw_state',
            message_type='kuavo_msgs/lejuClawState',
            callback=self._leju_claw_state_callback
        )

        self.services = self.ros_connection.services.copy()

    def _leju_claw_state_callback(self, msg: dict):
        """leju_claw_state回调"""
        with self.state_lock:
            self.leju_claw_state = msg

    def _creat_msg(self):
        """创建相关的消息"""
        # TODO 需要在当前的代码中创建相关的消息控制函数
        logging.info("创建控制消息")

    def control_both_gripper(self,
            left_position: float = 50,
            right_position: float = 50,
            left_speed: float = 0.5,
            right_speed: float = 0.5,
            timeout: float = 10.0,
            loop_period: float = 0.1,
    ) -> bool:
     # TODO 需要在当前以及下方代码中创建业务逻辑控制函数

        """
        左夹爪目标位置
        
        Args:
            left_position: 左夹爪目标位置，默认50
            right_position: 右夹爪目标位置，默认50
            left_speed: 左夹爪速度，默认0.5
            right_speed: 右夹爪速度，默认0.5
            timeout: 超时时间（秒），默认10.0
            loop_period: 检查间隔（秒），默认0.1
        
        Returns:
            bool: 双夹爪是否同时成功到达目标位置
        """
        pass

    def get_left_gripper_state(self,
    ) -> Optional[float]:
        """
        无
        
        
        Returns:
            Optional[float]: 左夹爪当前位置或 None
        """
        pass

    def get_right_gripper_state(self,
    ) -> Optional[float]:
        """
        无
        
        
        Returns:
            Optional[float]: 右夹爪当前位置或 None
        """
        pass

    def close(self):
        """关闭连接"""
        self.Func_tool.safe_close(self.ros_connection, 'close', "ROS连接")
        logging.info("控制器已关闭，ROS连接终止")

# 使用示例
if __name__ == '__main__':
    # 创建控制器
    gripperControl = GripperControl(ros_host='192.168.1.236', ros_port=9090)

    try:
        # TODO: 添加使用示例代码
        logging.info("控制器创建成功")

    except KeyboardInterrupt:
        logging.info("\n用户中断程序")
    except Exception as e:
        logging.error(f"程序运行出错: {e}")
    finally:
        gripperControl.close()
        logging.info("连接已关闭")
```

- Step3-2(可选。生成utils工具函数)
  - 具体代码生成readme参考 [README_tool_generate.md](../skill_generation_tool/README_tool_generate.md)文件
  - 当前的所有出控制函数、get函数、close函数、creat_msg函数之外的所有函数均为功能函数，放到Utils.py中的Func类中
  - 根据自己的内容书写相关的工具函数类

```python
"""
通用工具函数库
提供日志配置、单位转换、消息构造等通用功能
"""

import logging

class Func:
    """控制工具函数库"""

    def __init__(self, log_level=logging.INFO, project_name=None):
        self.setup_logging(log_level, project_name=project_name)

    def setup_logging(self, log_level=logging.INFO, project_name=None, log_format=None):
        """
        配置日志格式
        
        Args:
            log_level: 日志级别
            project_name: 项目名称，如果提供则显示在日志中
            log_format: 日志格式字符串
        """
        if log_format is None:
            if project_name:
                log_format = '%(asctime)s - [%(project_name)s] - %(name)s - %(levelname)s - %(filename)s:%(lineno)d - %(message)s'
            else:
                log_format = '%(asctime)s - %(name)s - %(levelname)s - %(filename)s:%(lineno)d - %(message)s'
        
        # 创建自定义日志记录器以支持项目名称
        logger = logging.getLogger()
        logger.setLevel(log_level)
        
        # 清除已有的处理器
        for handler in logger.handlers[:]:
            logger.removeHandler(handler)
        
        # 创建控制台处理器
        console_handler = logging.StreamHandler()
        console_handler.setLevel(log_level)
        
        # 如果提供了项目名称，创建自定义格式化器
        if project_name:
            class ProjectNameFilter(logging.Filter):
                def filter(self, record):
                    record.project_name = project_name
                    return True
            
            console_handler.addFilter(ProjectNameFilter())
        
        formatter = logging.Formatter(log_format)
        console_handler.setFormatter(formatter)
        logger.addHandler(console_handler)

    def safe_close(self, connection_obj, close_method='close', connection_name: str = "连接"):
        """
        安全关闭连接对象
        
        Args:
            connection_obj: 连接对象
            close_method: 关闭方法名
            connection_name: 连接名称（用于日志）
        """
        try:
            if connection_obj is None:
                logging.warning(f"{connection_name}对象为None，无需关闭")
                return
            if hasattr(connection_obj, close_method):
                close_func = getattr(connection_obj, close_method)
                if callable(close_func):
                    close_func()
                    logging.info(f"{connection_name}已关闭")
            else:
                logging.warning(f"{connection_name}没有{close_method}方法")
        except Exception as e:
            logging.error(f"关闭{connection_name}时出错: {e}")

```


- Step3-3（根据.yaml文件自己写相关的代码）

  - 根据自己的方式手写main函数和utils函数的所有内容，格式参考上方3-1和3-2


## Step4、测试技能是否可用
  
  - 在3-1或者3-3生成的main函数最下方书写测试逻辑代码测试代码可行性

```python
# 使用示例
if __name__ == '__main__':
    # 创建控制器
    gripperControl = GripperControl(ros_host='192.168.1.236', ros_port=9090)

    try:
        # TODO: 添加使用示例代码
        logging.info("控制器创建成功")

    except KeyboardInterrupt:
        logging.info("\n用户中断程序")
    except Exception as e:
        logging.error(f"程序运行出错: {e}")
    finally:
        gripperControl.close()
        logging.info("连接已关闭")
```