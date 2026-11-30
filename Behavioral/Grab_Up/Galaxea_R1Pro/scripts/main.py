import os
import sys
import time
import random
import logging
from typing import Dict

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..', 'Utils'))
from Utils import Func

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..', '..', '..', 'Atom'))
sys.modules.pop('Utils', None)
from Joint_EEFPose_Control.Galaxea_R1Pro_S2.scripts.main import EEFController
sys.modules.pop('Utils', None)
from ForceFeedback.Galaxea_R1Pro.scripts.main import ForceFeedback
sys.modules.pop('Utils', None)
from Torso_Control.Galaxea_R1Pro.scripts.main import TorsoControl
sys.modules.pop('Utils', None)
from WooshMove.Galaxea_R1Pro.scripts.main import WooshMove

class GrabUp:

    # 左右臂y方向界限，基于x=0.3，z=0.0位置的界限
    left_rightmost_limit = 0.0   # 基于x=0.3，z=0.0的值，若x=0.5，z=0.0值可取-0.2
    left_leftmost_limit = 0.6    # 基于x=0.3，z=0.0的值可达0.75，若x=0.5，z=0.0值取0.7较为保险
    right_leftmost_limit = 0.0   # 基于x=0.3，z=0.0的值，若x=0.5，z=0.0值可取0.2
    right_rightmost_limit = -0.6 # 基于x=0.3，z=0.0的值可达-0.75，若x=0.5，z=0.0值取-0.7较为保险

    def __init__(self, ros_host: str = '192.168.1.233', ros_port: int = 9091,
                 init_x: float = 0.2, init_y: float = 0.45, init_z: float = 0.1,
                 init_roll: float = -90.0, init_pitch: float = -30.0, init_yaw: float = 0.0):

        # 初始化力控信息
        self.init_force = None

        # 创建需要的实例函数
        self.eef_controller : EEFController = None
        self.force_feedback : ForceFeedback = None
        self.torso_control  : TorsoControl  = None
        self.chassis_controller : WooshMove = None

        # 初始化原子技能对象
        self.ros_host, self.ros_port = ros_host, ros_port
        self._init_controller()

        # 创建工具函数实例
        self.Func_tool = Func()
        self.Func_tool.setup_logging(log_level=logging.INFO, project_name='GrabUp')

        # 创建相关参数
        self.init_x, self.init_y, self.init_z = init_x, init_y, init_z
        self.init_roll, self.init_pitch, self.init_yaw = init_roll, init_pitch, init_yaw

        # 箱子大小参数
        self.box_long,self.box_width, self.box_height   = None, None, None # 箱子长(算上夹爪末端值)，箱子本体长0.525, 箱子本体宽度, 箱子本体高度

        # 躯干角度参数
        self.torso_angle = None

        # 手臂能达到的最高高度
        self.max_z = 0.40

        # 动作间隔时间
        self.ACTION_DELAYS = {
            'move_delay': 1.0,
        }

    def _init_controller(self) -> None:
        """初始化原子技能对象"""

        # 初始化手臂控制
        if self.eef_controller is None or not self.eef_controller.ros_connection.client.is_connected :
            self.eef_controller = EEFController(ros_host=self.ros_host, ros_port=self.ros_port)

        # 初始化力反馈
        if self.force_feedback is None or not self.force_feedback.ros_connection.client.is_connected:
            self.force_feedback = ForceFeedback(ros_host=self.ros_host, ros_port=self.ros_port) 

        # 初始化躯干控制
        if self.torso_control is None or not self.torso_control.ros_connection.client.is_connected :
            self.torso_control = TorsoControl(ros_host=self.ros_host, ros_port=self.ros_port)

        # 初始化底盘控制
        if self.chassis_controller is None or not self.chassis_controller.ros_connection.client.is_connected:
            self.chassis_controller = WooshMove(ros_host=self.ros_host, ros_port=self.ros_port)

        # 获取第一次力控的信息
        self.init_force = self.force_feedback.get_force_data()

    # ------------------------通用函数部分------------------------

    # 初始化姿态，测试用代码，正式使用时应删除直接删除
    def pose_init(self):
        logging.info("-------------------------------------------------------")
        logging.info("Pose Initialization: Move to initial position")
        logging.info("-------------------------------------------------------")

        self.eef_controller.control_both_arm(left_x=self.init_x, left_y=self.init_y, left_z=self.init_z, left_roll=self.init_roll, left_pitch=self.init_pitch, left_yaw=self.init_yaw, 
                         right_x=self.init_x, right_y=-(self.init_y), right_z=self.init_z, right_roll=self.init_roll, right_pitch=-(self.init_pitch), right_yaw=self.init_yaw)

        logging.info("-------------------------------------------------------")
        logging.info("Pose Initialization: Move to initial position completed")
        logging.info("-------------------------------------------------------")

    # 力反馈模块，用于精确移动手臂到目标位置
    def move_arm_with_force_feedback(self, x:float, y:float, z:float,
                                    roll:float, pitch:float, yaw:float,
                                    force_threshold:float = 1.0, step_size:float = 0.01,
                                    loop_freq:float = 0.1, timeout:float = 30.0,
                                    axis:str = "left", move_coordinate:str = "y",
                                    force_coordinate: set = {"x", "y", "z"},
                                    direction:str = "negative"):
        """ force_threshold: 力反馈变化阈值（相对于初始值），默认0.2
            step_size: 每次移动的步长（米），默认0.01
            loop_freq: 循环间隔时间（秒），默认0.1
            timeout: 超时时间（秒），默认30.0
            axis: 移动的手臂，默认"left"，可选"left"或"right"
            move_coordinate: 移动的坐标，默认"y"，可选"x"或"y"
            force_coordinate: 力反馈的坐标集合，默认{"x", "y", "z"}，可包含"x"、"y"、"z"中的任意一到三个
            direction: 移动方向，默认"negative"，可选"negative"或"positive" """

        logging.info("Starting force feedback movement")
        logging.info(f"Force threshold for stopping: {force_threshold}")
        logging.info(f"Moving arm: {axis}, moving axis: {move_coordinate}, force monitoring axes: {force_coordinate}, direction: {direction}")

        start_time = time.time()
        # 根据要移动的轴获取初始力反馈值和初始位置
        if axis == "left":
            if move_coordinate == "x":
                current_point = x
                init_force = round(self.init_force["left_arm"]["force_x"], 2)
                logging.info(f"Left arm X-axis initial position: {current_point}")
                logging.info(f"Left arm X-axis initial force: {init_force}")
            elif move_coordinate == "y":
                current_point = y
                init_force = self.init_left_y_force = round(self.init_force["left_arm"]["force_y"], 2)
                logging.info(f"Left arm Y-axis initial position: {current_point}")
                logging.info(f"Left arm Y-axis initial force: {init_force}")
            elif move_coordinate == "z":
                current_point = z
                init_force = self.init_left_z_force = round(self.init_force["left_arm"]["force_z"], 2)
                logging.info(f"Left arm Z-axis initial position: {current_point}")
                logging.info(f"Left arm Z-axis initial force: {init_force}")
        elif axis == "right":
            if move_coordinate == "x":
                current_point = x
                init_force = self.init_right_x_force = round(self.init_force["right_arm"]["force_x"], 2)
                logging.info(f"Right arm X-axis initial position: {current_point}")
                logging.info(f"Right arm X-axis initial force: {init_force}")
            elif move_coordinate == "y":
                current_point = y
                init_force = self.init_right_y_force = round(self.init_force["right_arm"]["force_y"], 2)
                logging.info(f"Right arm Y-axis initial position: {current_point}")
                logging.info(f"Right arm Y-axis initial force: {init_force}")
            elif move_coordinate == "z":
                current_point = z
                init_force = self.init_right_z_force = round(self.init_force["right_arm"]["force_z"], 2)
                logging.info(f"Right arm Z-axis initial position: {current_point}")
                logging.info(f"Right arm Z-axis initial force: {init_force}")
        else:
            logging.warning("Invalid axis parameter, please check input")
            return None

        arm_name = "left_arm" if axis == "left" else "right_arm"
        
        # 判断 force_coordinate 集合中包含哪些坐标轴
        use_x = "x" in force_coordinate
        use_y = "y" in force_coordinate
        use_z = "z" in force_coordinate
        
        logging.info(f"Force monitoring axes: x={use_x}, y={use_y}, z={use_z}")
        
        # 获取初始力反馈值（根据选择的坐标轴）
        init_forces = {}
        if use_x:
            init_forces["x"] = round(self.init_force[arm_name]["force_x"], 2)
            logging.info(f"{axis} arm X-axis initial force: {init_forces['x']}")
        if use_y:
            init_forces["y"] = round(self.init_force[arm_name]["force_y"], 2)
            logging.info(f"{axis} arm Y-axis initial force: {init_forces['y']}")
        if use_z:
            init_forces["z"] = round(self.init_force[arm_name]["force_z"], 2)
            logging.info(f"{axis} arm Z-axis initial force: {init_forces['z']}")

        while time.time() - start_time < timeout:
            current_force = self.force_feedback.get_force_data(timeout=5)
            if not current_force or arm_name not in current_force:
                logging.warning("Unable to get force feedback data, waiting...")
                time.sleep(loop_freq)
                continue

            # Get current force feedback value
            logging.info(f"Current force feedback: {current_force}")
            
            # 计算所有选中坐标轴的力反馈变化量
            max_force_change = 0.0
            force_details = []
            
            if use_x:
                current_x_force = round(current_force[arm_name]["force_x"], 2)
                x_change = abs(current_x_force - init_forces["x"])
                max_force_change = max(max_force_change, x_change)
                force_details.append(f"X: {current_x_force:.2f}(Δ{x_change:.2f})")
            
            if use_y:
                current_y_force = round(current_force[arm_name]["force_y"], 2)
                y_change = abs(current_y_force - init_forces["y"])
                max_force_change = max(max_force_change, y_change)
                force_details.append(f"Y: {current_y_force:.2f}(Δ{y_change:.2f})")
            
            if use_z:
                current_z_force = round(current_force[arm_name]["force_z"], 2)
                z_change = abs(current_z_force - init_forces["z"])
                max_force_change = max(max_force_change, z_change)
                force_details.append(f"Z: {current_z_force:.2f}(Δ{z_change:.2f})")
            
            logging.info(f"Current force feedback: {', '.join(force_details)}, max change: {max_force_change:.2f}")

            # 检查力反馈是否达到阈值
            if max_force_change >= force_threshold:
                logging.info(f"Force feedback change reached threshold {force_threshold}, stopping movement")
                logging.info(f"Final force feedback: {', '.join(force_details)}, max change: {max_force_change:.2f}")
                break

            if direction == "negative":
                current_point -= step_size
                # 添加位置判断, 避免移动超出范围
                if move_coordinate == "y" and axis == "left" and current_point < self.left_rightmost_limit:
                    logging.warning(f"Left arm Y-axis has reached rightmost limit {self.left_rightmost_limit}, cannot move further")
                    break
                if move_coordinate == "y" and axis == "right" and current_point < self.right_rightmost_limit:
                    logging.warning(f"Right arm Y-axis has reached rightmost limit {self.right_rightmost_limit}, cannot move further")
                    break
                logging.info(f"Moving in negative {move_coordinate} direction, current {move_coordinate} coordinate: {current_point:.3f}")
            elif direction == "positive":
                current_point += step_size
                # 添加位置判断, 避免移动超出范围
                if move_coordinate == "y" and axis == "left" and current_point > self.right_leftmost_limit:
                    logging.warning(f"Left arm Y-axis has reached leftmost limit {self.right_leftmost_limit}, cannot move further")
                    break
                if move_coordinate == "y" and axis == "right" and current_point > self.right_leftmost_limit:
                    logging.warning(f"Right arm Y-axis has reached leftmost limit {self.right_leftmost_limit}, cannot move further")
                    break
                logging.info(f"Moving in positive {move_coordinate} direction, current {move_coordinate} coordinate: {current_point:.3f}")
            else:
                logging.warning("Invalid movement direction, please check input")
                return None
            
            # 控制手臂移动
            self.eef_controller.control_single_arm(
                x=current_point if move_coordinate == "x" else x,
                y=current_point if move_coordinate == "y" else y,
                z=current_point if move_coordinate == "z" else z,
                roll=roll,
                pitch=pitch,
                yaw=yaw,
                axis=axis,
                pos_tol=0.05,
                orient_tol=0.01,
                timeout=2.0,
                loop_freq=0.05
            )
            time.sleep(loop_freq)
        else:
            logging.warning(f"Movement timeout ({timeout}s), forced stop")
            return None

        logging.info(f"{axis} arm {move_coordinate}-axis {direction} direction movement completed")
        return current_point

    # 获取第一步目标点（适用于单双手），双臂默认获取左臂抓取点，单臂需要输入选取的机械臂来获取对应抓取点
    # 未对拉取极限进行判断
    def get_capture_point(self, box_middle_point:Dict[str, float] = {"x": 0.5, "y": 0.0, "z": 0.0}, axis:str="left"):
        x = box_middle_point["x"]
        z = box_middle_point["z"] + 0.1

        safe_offset = 0.0

        if axis == "left":
            left_left = self.left_leftmost_limit
            left_right = self.left_rightmost_limit
            box_left_y = box_middle_point["y"] + (self.box_long / 2) + safe_offset
            # 如果箱子最左侧超过了手臂最左界限，则报错
            if box_left_y > left_left:
                logging.warning(f"The box left position {box_left_y} exceeds left arm leftmost limit {self.left_leftmost_limit}, please check box middle position")
                return None
            else:
                # 如果箱子最左侧超过了手臂右侧界限，则更新手臂右侧界限
                if box_left_y > left_right:
                    left_right = box_left_y
            y = round(self.Func_tool.biased_random(min=left_right, max=left_left), 2)
            logging.info(f"left_right: {left_right}, left_left: {left_left}")
            logging.info(f"Current left grasp Y-axis position: {y}")
        elif axis == "right":
            right_left = self.right_leftmost_limit
            right_right = self.right_rightmost_limit
            box_right_y = box_middle_point["y"] - (self.box_long / 2) - safe_offset
            if box_right_y < right_right:
                logging.warning(f"The box right position {box_right_y} exceeds right arm rightmost limit {self.right_rightmost_limit}, please check box middle position")
                return None
            else:
                if box_right_y < right_left:
                    right_left = box_right_y
            y = round(self.Func_tool.biased_random(min=right_right, max=right_left), 2)
            logging.info(f"right_left: {right_left}, right_right: {right_right}")
            logging.info(f"Current right grasp Y-axis position: {y}")
        else:
            logging.warning("Invalid axis parameter, please check input")
            return None
        
        return {"x": x, "y": y, "z": z}

    # 手臂移动到第一个抓取点位，从初始状态移动到要抓取的点位（单双臂），
    # 双臂缺少阈值判断部分
    def move_to_capture_point(self, capture_point:Dict[str, float] = {"x": 0.5, "y": 0.6, "z": 0.1}, axis:str="left"):
        logging.info("-------------------------------------------------------")
        logging.info("{} Arm Move to Capture Point: Move to position".format(axis.capitalize()))
        logging.info("-------------------------------------------------------")
        logging.info("X: {}, Y: {}, Z: {}, Roll: {}, Pitch: {}, Yaw: {}".format(capture_point["x"], capture_point["y"], capture_point["z"], 0, 0, 0))
        logging.info("-------------------------------------------------------")

        if axis == "left":
            left_start = Func(x=self.init_x, y=self.init_y, z=self.init_z, roll=self.init_roll, pitch=self.init_pitch, yaw=self.init_yaw, frame_id="1")
            left_target = Func(x=capture_point["x"], y=capture_point["y"], z=capture_point["z"], roll=self.init_roll, pitch=self.init_pitch, yaw=self.init_yaw, frame_id="1")
            self.eef_controller.control_single_arm_trajectory(
                start_pose=left_start, target_pose=left_target,
                speed=0.001, axis_order="zyx", sequential=True,
                step_distance=0.01, max_num_points=100, axis="left")
        elif axis == "right":
            right_start = Func(x=self.init_x, y=-(self.init_y), z=self.init_z, roll=self.init_roll, pitch=-(self.init_pitch), yaw=self.init_yaw, frame_id="1")
            right_target = Func(x=capture_point["x"], y=capture_point["y"], z=capture_point["z"], roll=self.init_roll, pitch=-(self.init_pitch), yaw=self.init_yaw, frame_id="1")
            self.eef_controller.control_single_arm_trajectory(
                start_pose=right_start, target_pose=right_target,
                speed=0.001, axis_order="zyx", sequential=True,
                step_distance=0.01, max_num_points=100, axis="right")
        elif axis == "both":
            left_start = Func(x=self.init_x, y=self.init_y, z=self.init_z, roll=self.init_roll, pitch=self.init_pitch, yaw=self.init_yaw, frame_id="1")
            left_target = Func(x=capture_point["x"], y=capture_point["y"], z=capture_point["z"], roll=self.init_roll, pitch=self.init_pitch, yaw=self.init_yaw, frame_id="1")
            right_start = Func(x=self.init_x, y=-(self.init_y), z=self.init_z, roll=self.init_roll, pitch=-(self.init_pitch), yaw=self.init_yaw, frame_id="1")
            right_target = Func(x=capture_point["x"], y=-(capture_point["y"]), z=capture_point["z"], roll=self.init_roll, pitch=-(self.init_pitch), yaw=self.init_yaw, frame_id="1")
            self.eef_controller.control_both_arms_trajectory(
                left_start_pose=left_start, left_target_pose=left_target,
                right_start_pose=right_start, right_target_pose=right_target,
                speed=0.001, left_axis_order="zyx", left_sequential=True,
                right_axis_order="zyx", right_sequential=True,
                step_distance=0.01, max_num_points=100)
        else:
            logging.info("-------------------------------------------------------")
            logging.info("{} Arm Move to Capture Point: Move to position Failed".format(axis.capitalize()))
            logging.info("-------------------------------------------------------")
            logging.warning("Invalid axis parameter, please check input")
            logging.info("-------------------------------------------------------")
            return False

        logging.info("-------------------------------------------------------")
        logging.info("{} Arm Move to Capture Point: Move to position completed".format(axis.capitalize()))
        logging.info("-------------------------------------------------------")

        return True

    # 手臂Y轴精确移动，双臂只需要输入左臂数值(先左后右)
    def arm_y_accurate(self, x:float, y:float, z:float, roll:float, pitch:float, yaw:float, axis:str="left", axis_sub: str = "left"):
        logging.info("-------------------------------------------------------")
        logging.info("{} Arm Y Axis Accurate: Move to accurate position".format(axis.capitalize()))
        logging.info("-------------------------------------------------------")
        logging.info("X: {}, Y: {}, Z: {}, Roll: {}, Pitch: {}, Yaw: {}".format(x, y, z, roll, pitch, yaw))
        logging.info("-------------------------------------------------------")

        left_y = None
        right_y = None

        # 左臂向y轴负方向移动，右臂向y轴正方向移动，直到力反馈变化达到阈值
        if axis == "left":
            left_y = self.move_arm_with_force_feedback(x=x, y=y, z=z, roll=roll, pitch=pitch, yaw=yaw, axis="left", move_coordinate="y", force_coordinate="x", direction="negative")
            logging.info("-------------------------------------------------------")
            logging.info("Left Arm Y Axis Accurate: Move to accurate position completed")
            logging.info("-------------------------------------------------------")
            logging.info(f"Current left arm Y-axis position: {left_y}")
            return left_y
        elif axis == "right":
            right_y = self.move_arm_with_force_feedback(x=x, y=y, z=z, roll=roll, pitch=pitch, yaw=yaw, axis="right", move_coordinate="y", force_coordinate="x", direction="positive")
            logging.info("-------------------------------------------------------")
            logging.info("Right Arm Y Axis Accurate: Move to accurate position completed")
            logging.info("-------------------------------------------------------")
            logging.info(f"Current right arm Y-axis position: {right_y}")
            return right_y
        elif axis == "both":

            # 添加相关的输入，根据输入选择先做哪一个
            if axis_sub=="left":
                left_y = self.move_arm_with_force_feedback(x=x, y=y, z=z, roll=roll, pitch=pitch, yaw=yaw, axis="left", move_coordinate="y", force_coordinate="x", direction="negative")
                right_y = self.move_arm_with_force_feedback(x=x, y=-y, z=z, roll=roll, pitch=-pitch, yaw=yaw, axis="right", move_coordinate="y", force_coordinate="x", direction="positive")
            else:
                right_y = self.move_arm_with_force_feedback(x=x, y=-y, z=z, roll=roll, pitch=-pitch, yaw=yaw, axis="right", move_coordinate="y", force_coordinate="x", direction="positive")
                left_y = self.move_arm_with_force_feedback(x=x, y=y, z=z, roll=roll, pitch=pitch, yaw=yaw, axis="left", move_coordinate="y", force_coordinate="x", direction="negative")

            logging.info("-------------------------------------------------------")
            logging.info("Both Arms Y Axis Accurate: Move to accurate position completed")
            logging.info("-------------------------------------------------------")
            logging.info(f"Current left arm Y-axis position: {left_y}, right arm Y-axis position: {right_y}")
            return left_y, right_y
        else:
            logging.warning("Invalid axis parameter, please check input")
            return None

    # 手臂Z轴抬起，双臂只需要输入左臂数值(双臂只能从同一高度运行到同一高度)
    def arm_z_lift(self, x:float, left_y:float, right_y:float, z:float, roll:float, pitch:float, yaw:float, axis:str="left"):
        logging.info("-------------------------------------------------------")
        logging.info("{} Arm Z Axis Lift: Move to position".format(axis.capitalize()))
        logging.info("-------------------------------------------------------")
        logging.info("X: {}, Y: {}, Z: {}, Roll: {}, Pitch: {}, Yaw: {}".format(x, left_y, right_y, z, roll, pitch, yaw))
        logging.info("-------------------------------------------------------")

        if axis == "left":
            self.eef_controller.control_single_arm(x=x, y=left_y, z=z, roll=roll, pitch=pitch, yaw=yaw, axis=axis)
        elif axis == "right":
            self.eef_controller.control_single_arm(x=x, y=right_y, z=z, roll=roll, pitch=pitch, yaw=yaw, axis=axis)
        elif axis == "both":
            self.eef_controller.control_both_arm(left_x=x, left_y=left_y, left_z=z, left_roll=roll, left_pitch=pitch, left_yaw=yaw, 
                                     right_x=x, right_y=right_y, right_z=z, right_roll=roll, right_pitch=-pitch, right_yaw=yaw)
        else:
            logging.warning("Invalid axis parameter, please check input")
            return None

        logging.info("-------------------------------------------------------")
        logging.info("{} Arm Z Axis Lift: Move to position completed".format(axis.capitalize()))
        logging.info("-------------------------------------------------------")

    # 将箱子移动到机器人中心位置(用于最后将箱子移动到固定点位)
    def move_box_to_center(self, x:float, left_y:float, right_y:float, z:float, roll:float, pitch:float, yaw:float):
        logging.info("-------------------------------------------------------")
        logging.info("Move Box to Center: Move to position")
        logging.info("-------------------------------------------------------")
        logging.info("X: {}, Left Y: {}, Right Y: {}, Z: {}, Roll: {}, Pitch: {}, Yaw: {}".format(x, left_y, right_y, z, roll, pitch, yaw))
        logging.info("-------------------------------------------------------")

        try:
            # 箱子目标位置的z坐标，默认为0.3
            end_pose_z = (self.box_height / 2) + 0.2
            # 箱子目标位置的x坐标，默认为0.4
            end_pose_x = (self.box_width / 2) + 0.2
            # 通过计算箱子当前左右两臂的间距，获得箱子目标位置的y坐标
            end_pose_y = (left_y - right_y) / 2

            # 用于生成手臂运动的起始和目标位置
            left_start = Func(x=x, y=left_y, z=z, roll=-90.0, pitch=-30.0, yaw=0.0, frame_id="1")
            left_target = Func(x=end_pose_x, y=end_pose_y, z=end_pose_z, roll=-90.0, pitch=-30.0, yaw=0.0, frame_id="1")
            right_start = Func(x=x, y=right_y, z=z, roll=-90.0, pitch=30.0, yaw=0.0, frame_id="1")
            right_target = Func(x=end_pose_x, y=-end_pose_y, z=end_pose_z, roll=-90.0, pitch=30.0, yaw=0.0, frame_id="1")

            self.eef_controller.control_both_arms_trajectory(
                left_start_pose=left_start, left_target_pose=left_target,
                right_start_pose=right_start, right_target_pose=right_target,
                speed=0.001, left_axis_order="xyz", left_sequential=True,
                right_axis_order="xyz", right_sequential=True,
                step_distance=0.01, max_num_points=100)

        except Exception as e:
            logging.error("Error occurred during move box to center: {}".format(e))
            return False

        logging.info("-------------------------------------------------------")
        logging.info("Move Box to Center: Move to position completed")
        logging.info("-------------------------------------------------------")

        return True

    # 机器人躯干转动，简化结构
    # 代码未完善
    def torso_rotate(self, target_pos: float = 90.0):
        target_pos = (target_pos / 180) * 3.14
        self.torso_control.control_single_torso_joint(joint_id=4, target_pos=target_pos, speed=0.5)

    # ------------------------通用函数部分------------------------

    # 双臂抓箱子流程
    def both_arms_grab(self, box_middle_point:Dict[str, float] = {"x": 0.5, "y": 0.0, "z": 0.0}, axis_sub:str = "left"):
        # 获取第一支胳膊的抓取点位
        capture_point = self.get_capture_point(box_middle_point = box_middle_point)
        logging.info(f"Left arm grasp position: {capture_point}")

        # 双臂同时移动到第一步目标点,
        # 缺少阈值判断部分
        move_to_capture_point = self.move_to_capture_point(capture_point=capture_point, axis="both")
        if not move_to_capture_point:
            return False

        left_y, right_y = self.arm_y_accurate(x=capture_point["x"], y=capture_point["y"], z=capture_point["z"], roll=-90.0, pitch=-30.0, yaw=0.0, axis="both", axis_sub=axis_sub)

        # 双臂抬起
        time.sleep(1)
        z = capture_point["z"] + self.lift_z
        self.arm_z_lift(x=capture_point["x"], left_y=left_y, right_y=right_y, z=z, roll=-90.0, pitch=-30.0, yaw=0.0, axis="both")

        # 将箱子移动到机器人中心位置
        move_box_to_center = self.move_box_to_center(x=capture_point["x"], left_y=left_y, right_y=right_y, z=z, roll=-90.0, pitch=-30.0, yaw=0.0)

        if not move_box_to_center:
            return False
        else:
            return True

    # 单臂抓箱子（拖拉拽）
    def signle_arm_grab(self, box_middle_point:Dict[str, float] = {"x": 0.5, "y": 0.0, "z": 0.0}, grasp_mode: str = "left"):

        # 获取第一支胳膊的抓取点位
        capture_point = self.get_capture_point(box_middle_point = box_middle_point, axis=grasp_mode)
        if capture_point is None:
            return False

        if grasp_mode == "left":
            logging.info(f"Left arm grasp position: {capture_point}")
        elif grasp_mode == "right":
            logging.info(f"Right arm grasp position: {capture_point}")
        else:
            logging.error("Invalid grasp mode")
            return False

        # 单臂移动到抓取点
        if grasp_mode == "left":
            move_to_capture_point = self.move_to_capture_point(capture_point=capture_point, axis="left")
        elif grasp_mode == "right":
            move_to_capture_point = self.move_to_capture_point(capture_point=capture_point, axis="right")
        if not move_to_capture_point:
            return False

        # 左臂拖拉拽流程
        if grasp_mode == "left":
            # 左臂精调
            left_y = self.arm_y_accurate(x=capture_point["x"], y=capture_point["y"], z=capture_point["z"], roll=-90.0, pitch=-30.0, yaw=0.0, axis="left")

            # 左臂微抬
            left_z = capture_point["z"] + 0.1
            self.arm_z_lift(x=capture_point["x"], left_y=left_y, right_y=None, z=left_z, roll=-90.0, pitch=-30.0, yaw=0.0, axis="left")

            # 左臂外拉
            pull_y = 0.3
            left_y = left_y + pull_y
            self.eef_controller.control_single_arm(x=capture_point["x"], y=left_y, z=left_z, roll=-90.0, pitch=-30.0, yaw=0.0, axis="left")

            # 右臂抓箱子，先移动y方向
            safe_y_move = 0.1
            right_y = left_y - self.box_long - safe_y_move
            self.eef_controller.control_single_arm(x=self.init_x, y=right_y, z=capture_point["z"], roll=-90.0, pitch=30.0, yaw=0.0, axis="right")
            logging.info(f"Right arm grasp position: {left_y}")

            # 右臂y移动后, 后移动x方向
            right_start = Func(x=self.init_x, y=right_y, z=self.init_z, roll=-90.0, pitch=30.0, yaw=0.0, frame_id="1")
            right_target = Func(x=capture_point["x"], y=right_y, z=capture_point["z"], roll=-90.0, pitch=30.0, yaw=0.0, frame_id="1")
            self.eef_controller.control_single_arm_trajectory(
                start_pose=right_start, target_pose=right_target,
                speed=0.001, axis_order="zyx", sequential=True,
                step_distance=0.01, max_num_points=100, axis="right")
            time.sleep(1)

            # 右臂精调
            right_y = self.arm_y_accurate(x=capture_point["x"], y=right_y, z=capture_point["z"], roll=-90.0, pitch=30.0, yaw=0.0, axis="right")
            time.sleep(1)

            # 右臂微抬(到与左臂同一高度)
            right_z = left_z
            self.arm_z_lift(x=capture_point["x"], left_y=None, right_y=right_y, z=right_z, roll=-90.0, pitch=30.0, yaw=0.0, axis="right")

        # 右臂拖拉拽流程
        elif grasp_mode == "right":
            # 右臂精调
            right_y = self.arm_y_accurate(x=capture_point["x"], y=capture_point["y"], z=capture_point["z"], roll=-90.0, pitch=30.0, yaw=0.0, axis="right")

            # 右臂微抬
            right_z = capture_point["z"] + 0.1
            self.arm_z_lift(x=capture_point["x"], left_y=None, right_y=right_y, z=right_z, roll=-90.0, pitch=30.0, yaw=0.0, axis="right")

            # 右臂外拉
            pull_y = 0.3
            right_y = right_y - pull_y
            self.eef_controller.control_single_arm(x=capture_point["x"], y=right_y, z=right_z, roll=-90.0, pitch=30.0, yaw=0.0, axis="right")

            # 左臂抓箱子，先移动y方向
            safe_y_move = 0.1
            left_y = right_y + self.box_long + safe_y_move
            self.eef_controller.control_single_arm(x=self.init_x, y=left_y, z=capture_point["z"], roll=-90.0, pitch=-30.0, yaw=0.0, axis="left")
            logging.info(f"Left arm grasp position: {left_y}")

            # 左臂y移动后, 后移动x方向
            left_start = Func(x=self.init_x, y=left_y, z=self.init_z, roll=-90.0, pitch=-30.0, yaw=0.0, frame_id="1")
            left_target = Func(x=capture_point["x"], y=left_y, z=capture_point["z"], roll=-90.0, pitch=-30.0, yaw=0.0, frame_id="1")
            self.eef_controller.control_single_arm_trajectory(
                start_pose=left_start, target_pose=left_target,
                speed=0.001, axis_order="zyx", sequential=True,
                step_distance=0.01, max_num_points=100, axis="left")
            time.sleep(1)

            # 左臂精调
            left_y = self.arm_y_accurate(x=capture_point["x"], y=left_y, z=capture_point["z"], roll=-90.0, pitch=-30.0, yaw=0.0, axis="left")
            time.sleep(1)

            # 左臂微抬(到与右臂同一高度)
            left_z = right_z
            self.arm_z_lift(x=capture_point["x"], left_y=left_y, right_y=None, z=left_z, roll=-90.0, pitch=-30.0, yaw=0.0, axis="left")

        # 基于箱子中心点抬起的高度
        z = capture_point["z"] + self.lift_z
        # 双臂抬起
        self.arm_z_lift(x=capture_point["x"], left_y=left_y, right_y=right_y, z=z, roll=-90.0, pitch=-30.0, yaw=0.0, axis="both")

        # 将箱子移动到机器人中心位置
        move_box_to_center = self.move_box_to_center(x=capture_point["x"], left_y=left_y, right_y=right_y, z=z, roll=-90.0, pitch=-30.0, yaw=0.0)

        if not move_box_to_center:
            return False
        else:
            return True

    # 特殊垛位处理，拖箱子，转动躯干
    def special_pallet(self, box_middle_point:Dict[str, float] = {"x": 0.6, "y": 0.0, "z": 0.0}, grasp_mode: str = "left"):

        # 只需要找到箱子的中心点(y和z即可),角度已经给定
        capture_point = {"x": box_middle_point["x"], "y": box_middle_point["y"], "z": (box_middle_point["z"]+0.08)}
        
        if grasp_mode == "left":
            # 移动到抓取中心
            left_start = Func(x=self.init_x, y=self.init_y, z=self.init_z, roll=self.init_roll, pitch=self.init_pitch, yaw=self.init_yaw, frame_id="1")
            left_target = Func(x=self.init_x + 0.1, y=capture_point["y"], z=capture_point["z"], roll=-90.0, pitch=50.0, yaw=0.0, frame_id="1")
            self.eef_controller.control_single_arm_trajectory(
                start_pose=left_start, target_pose=left_target,
                speed=0.001, axis_order="zyx", sequential=True,
                step_distance=0.01, max_num_points=100, axis="left")

            # 触碰到箱子
            left_x = self.move_arm_with_force_feedback(
                x=self.init_x + 0.1, y=capture_point["y"], z=capture_point["z"], roll=-90.0, pitch=50.0, yaw=0.0, 
                axis="left", move_coordinate="x", force_coordinate="x", direction="positive")
            logging.info(f"Left arm grasp position: {left_x}")

            # 左臂微抬
            left_z = capture_point["z"] + 0.12
            self.arm_z_lift(x=left_x, left_y=capture_point["y"], right_y=None, z=left_z, roll=-90.0, pitch=50.0, yaw=0.0, axis="left")

            # 计算旋转箱子轨迹点，不执行动作
            start = Func(x=right_x, y=capture_point["y"], z=capture_point["z"]+0.12, roll=-90.0, pitch=50.0, yaw=0.0, frame_id="1")
            temp_1 = Func(x=right_x+0.05, y=capture_point["y"]+0.10, z=capture_point["z"]+0.12, roll=-90.0, pitch=25.0, yaw=0.0, frame_id="1")
            temp_2 = Func(x=right_x+0.10, y=capture_point["y"]+0.2, z=capture_point["z"]+0.12, roll=-90.0, pitch=-0.0, yaw=0.0, frame_id="1")
            target = Func(x=self.init_x, y=self.init_y, z=self.init_z, roll=self.init_roll, pitch=self.init_pitch, yaw=self.init_yaw, frame_id="1")

        elif grasp_mode == "right":
            # 移动到抓取中心
            right_start = Func(x=self.init_x, y=-(self.init_y), z=self.init_z, roll=self.init_roll, pitch=-(self.init_pitch), yaw=self.init_yaw, frame_id="1")
            right_target = Func(x=self.init_x + 0.1, y=capture_point["y"], z=capture_point["z"], roll=-90.0, pitch=-50.0, yaw=0.0, frame_id="1")
            self.eef_controller.control_single_arm_trajectory(
                start_pose=right_start, target_pose=right_target,
                speed=0.001, axis_order="zyx", sequential=True,
                step_distance=0.01, max_num_points=100, axis="right")

            time.sleep(1)

            # 触碰到箱子
            right_x = self.move_arm_with_force_feedback(
                x=self.init_x + 0.1, y=capture_point["y"], z=capture_point["z"], roll=-90.0, pitch=-50.0, yaw=0.0, 
                axis="right", move_coordinate="x", force_coordinate="x", direction="positive")
            logging.info(f"Right arm grasp position: {right_x}")

            time.sleep(1)

            # 右臂微抬
            right_z = capture_point["z"] + 0.12
            self.arm_z_lift(x=right_x, left_y=None, right_y=capture_point["y"], z=right_z, roll=-90.0, pitch=-50.0, yaw=0.0, axis="right")

            start = Func(x=right_x, y=capture_point["y"], z=capture_point["z"]+0.12, roll=-90.0, pitch=-50.0, yaw=0.0, frame_id="1")
            temp_1 = Func(x=right_x+0.05, y=capture_point["y"]-0.10, z=capture_point["z"]+0.12, roll=-90.0, pitch=-25.0, yaw=0.0, frame_id="1")
            temp_2 = Func(x=right_x+0.10, y=capture_point["y"]-0.2, z=capture_point["z"]+0.12, roll=-90.0, pitch=-0.0, yaw=0.0, frame_id="1")
            target = Func(x=self.init_x, y=-self.init_y, z=self.init_z, roll=self.init_roll, pitch=-self.init_pitch, yaw=self.init_yaw, frame_id="1")

        self.chassis_controller.move_robot(axis='x', target_value=-0.3,speed=0.1, tolerance=0.02, timeout=30)
        while self.chassis_controller._is_moving:
            time.sleep(0.1)
        time.sleep(1)

        self.eef_controller.control_single_arm_trajectory(
            start_pose=start, target_pose=temp_1,
            speed=0.001, axis_order="yxz", sequential=True,
            step_distance=0.01, max_num_points=10, axis=grasp_mode)

        self.chassis_controller.move_robot(axis='y',target_value=-0.15,speed=0.1, tolerance=0.02, timeout=30)
        while self.chassis_controller._is_moving:
            time.sleep(0.1)
        time.sleep(1)

        self.eef_controller.control_single_arm_trajectory(
            start_pose=temp_1, target_pose=temp_2,
            speed=0.001, axis_order="zyx", sequential=True,
            step_distance=0.01, max_num_points=100, axis=grasp_mode)

        self.arm_z_lift(x=right_x+0.15, left_y=None, right_y=capture_point["y"]-0.15, z=capture_point["z"]+0.08, roll=-90.0, pitch=0.0, yaw=0.0, axis="right")

        self.eef_controller.control_single_arm_trajectory(
            start_pose=temp_2, target_pose=target,
            speed=0.001, axis_order="zxy", sequential=True,
            step_distance=0.01, max_num_points=100, axis=grasp_mode)

        self.torso_rotate(target_pos=-45)

        self.chassis_controller.move_robot(axis='x',target_value=0.3,speed=0.1, tolerance=0.02, timeout=30)
        while self.chassis_controller._is_moving:
            time.sleep(0.1)
        time.sleep(1)

    # 对外接口, 未对手臂位置做适配，turn_target用于判断是否需要转动躯干
    def grab_up(self, box_middle_point_x: float = 0.5, box_middle_point_y: float = 0.0, box_middle_point_z: float = 0.0,
                
                grasp_mode: str = "left", sepecial_mode: bool = False, torso_angle: float = 90.0,

                left_roll: float = -90.0, left_pitch: float = -30.0, left_yaw: float = 0.0,
                right_roll: float = -90.0, right_pitch: float = 30.0, right_yaw: float = 0.0,
                box_long: float = 0.60, box_width: float = 0.40, box_height: float = 0.23):

        box_middle_point = {"x": box_middle_point_x, "y": box_middle_point_y, "z": box_middle_point_z}

        logging.info(f"Box center point: {box_middle_point}")
        logging.info(f"Grasp mode: {grasp_mode}")
        logging.info(f"Left arm roll: {left_roll}, pitch: {left_pitch}, yaw: {left_yaw}")
        logging.info(f"Right arm roll: {right_roll}, pitch: {right_pitch}, yaw: {right_yaw}")

        # 设置箱子尺寸参数
        self.box_long, self.box_width, self.box_height = box_long, box_width, box_height

        # 双臂抬起高度(通过双阈偏重随机求得)，基于箱子中心点(半个箱子高度)和最高可达高度进行取值
        self.lift_z = round(self.Func_tool.biased_random(min=self.box_height, max=self.max_z), 2)
        logging.info(f"Dual arm lift height: {self.lift_z}")

        start_time = time.time()

        grasp_mode_sub = grasp_mode
        # 特殊垛位处理
        if sepecial_mode:
            # 设置躯干角度参数
            self.torso_angle = torso_angle
            self.special_pallet(box_middle_point=box_middle_point, grasp_mode=grasp_mode)
            grasp_mode = "both"
            box_middle_point={"x":box_middle_point_x - 0.15, "y":0.0, "z":0.0,}

        # 抓箱子流程
        if grasp_mode == "left":
            result = self.signle_arm_grab(box_middle_point=box_middle_point, grasp_mode="left")
        elif grasp_mode == "right":
            result = self.signle_arm_grab(box_middle_point=box_middle_point, grasp_mode="right")
        elif grasp_mode == "both":
            result = self.both_arms_grab(box_middle_point=box_middle_point, axis_sub=grasp_mode_sub)
        else:
            logging.error("Invalid grasp mode")
            result = False

        self.torso_rotate(target_pos=0)

        if result:
            logging.info("-------------------------------------------------------")
            logging.info("Grab up completed successfully")
            logging.info("-------------------------------------------------------")
        else:
            logging.info("-------------------------------------------------------")
            logging.info("Grab up failed")
            logging.info("-------------------------------------------------------")
            return False

        end_time = time.time()
        logging.info(f"Grab up completed in {end_time - start_time} seconds")
        return True
    
    def close(self):
        """关闭ROS连接并释放资源"""
        self.Func_tool.safe_close(self.eef_controller.ros_connection, 'close', "ROS连接")
        self.Func_tool.safe_close(self.force_feedback.ros_connection, 'close', "ROS连接")
        self.Func_tool.safe_close(self.torso_control.ros_connection, 'close', "ROS连接")
        self.Func_tool.safe_close(self.chassis_controller.ros_connection, 'close', "ROS连接")
        logging.info("控制器已关闭，ROS连接终止")

if __name__ == '__main__':
    pose_line = GrabUp(ros_host='192.168.1.233', ros_port=9091)
    time.sleep(1)
    logging.info("GrabUp start")
    pose_line.pose_init()
    pose_line.grab_up(box_middle_point_x=0.6, box_middle_point_y=-0.30, box_middle_point_z=0, grasp_mode="left",
                      sepecial_mode=False, box_long=0.6, box_width=0.41, box_height=0.24)
