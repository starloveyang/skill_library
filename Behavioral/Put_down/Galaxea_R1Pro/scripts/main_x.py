#! /usr/bin/env python3
# -*- coding: utf-8 -*-

import copy, random, logging
import math
import os
import statistics
import sys
import threading
import time
from typing import Any, Deque, Dict, Iterable, List, Optional, Sequence, Tuple

from scipy.spatial.transform import Rotation as SciPyRotation

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "Utils"))
from Utils import Func

sys.modules.pop("Utils", None)
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "..", "..", "Atom"))

from Joint_EEFPose_Control.Galaxea_R1Pro_S2.scripts.main import EEFController
sys.modules.pop("Utils", None)

from ForceFeedback.Galaxea_R1Pro.scripts.main import ForceFeedback
sys.modules.pop("Utils", None)

from Coordinate_transformation.Galaxea_R1Pro.scripts.main import CordinateTransformer_tf
sys.modules.pop("Utils", None)

from Gripper_Control.Galaxea_R1Pro.scripts.main import GripperControl
sys.modules.pop("Utils", None)

class BoxPlaceAlign:
    """Fine box placement Behavioral for Galaxea R1Pro."""

    # 左右臂y方向界限，基于x=0.3，z=0.0位置的界限
    left_rightmost_limit = 0.0   # 基于x=0.3，z=0.0的值，若x=0.5，z=0.0值可取-0.2
    left_leftmost_limit = 0.6    # 基于x=0.3，z=0.0的值可达0.75，若x=0.5，z=0.0值取0.7较为保险
    right_leftmost_limit = 0.0   # 基于x=0.3，z=0.0的值，若x=0.5，z=0.0值可取0.2
    right_rightmost_limit = -0.6 # 基于x=0.3，z=0.0的值可达-0.75，若x=0.5，z=0.0值取-0.7较为保险

    def __init__(
        self,
        ros_host: str = "192.168.1.233",
        ros_port: int = 9091,
    ):
        # 测试可注入 Mock 控制器；真机运行时延迟创建真实 Atom，避免离线测试连接 ROS。
        self.ros_host = ros_host
        self.ros_port = ros_port

        # 创建需要的实例函数
        self.eef_controller : EEFController = None
        self.force_feedback : ForceFeedback = None
        self.tf_provider : CordinateTransformer_tf = None
        self.gripper_controller : GripperControl = None

        # 初始化相关变量信息
        self.init_left_x,self.init_left_y, self.init_left_z = None, None, None
        self.init_left_roll, self.init_left_pitch,self.init_left_yaw = None, None,None

        self.init_right_x, self.init_right_y,self.init_right_z = None, None, None
        self.init_right_roll, self.init_right_pitch,self.init_right_yaw = None, None, None

        self.init_force = None
        self.state_lock = threading.Lock()  # 线程安全锁

        self.Func_tool = Func()
        self.Func_tool.setup_logging(log_level=logging.INFO, project_name="BoxPlaceAlign")

        self._init_controllers()
        self.get_init_pose()

    def _init_controllers(self) -> None:
        if self.eef_controller is None or not self.eef_controller.ros_connection.client.is_connected:
            self.eef_controller = EEFController(ros_host=self.ros_host, ros_port=self.ros_port)

        if self.force_feedback is None or self.force_feedback.ros_connection.client.is_connected:
            self.force_feedback = ForceFeedback(ros_host=self.ros_host, ros_port=self.ros_port)

        if self.tf_provider is None or self.tf_provider.ros_connection.client.is_connected:
            self.tf_provider = CordinateTransformer_tf(ros_host=self.ros_host, ros_port=self.ros_port)

        if self.gripper_controller is None or self.gripper_controller.ros_connection.client.is_connected:
            self.gripper_controller = GripperControl(ros_host=self.ros_host, ros_port=self.ros_port)

        # 获取第一次力控的信息
        self.init_force = self.force_feedback.get_force_data()

    # 获取手臂初始位姿，并进行必要的坐标系转换
    def get_init_pose(self, target_frame_id: str = "torso_link4"):

        # 获取手臂末端位姿
        left_ee_pose = self.Func_tool.parse_pose_stamped(self.eef_controller.get_left_ee_pose())
        right_ee_pose = self.Func_tool.parse_pose_stamped(self.eef_controller.get_right_ee_pose())

        left_ee_pose_base =  self.tf_provider.get_pose_source_from_target(pose = left_ee_pose, source_frame = "base_link", target_frame = "torso_link4")
        right_ee_pose_base =  self.tf_provider.get_pose_source_from_target(pose = right_ee_pose, source_frame = "base_link", target_frame = "torso_link4")

        # left_ee_pose_base["roll"], left_ee_pose_base["pitch"], left_ee_pose_base["yaw"] = math.degrees(left_ee_pose_base["roll"]),math.degrees(left_ee_pose_base["pitch"]),math.degrees(left_ee_pose_base["yaw"])
        # right_ee_pose_base["roll"], right_ee_pose_base["pitch"],right_ee_pose_base["yaw"] = math.degrees(right_ee_pose_base["roll"]),math.degrees(right_ee_pose_base["pitch"]),math.degrees(right_ee_pose_base["yaw"])

        self.init_left_x,self.init_left_y,self.init_left_z = left_ee_pose_base["x"], left_ee_pose_base["y"], left_ee_pose_base["z"]
        self.init_left_roll, self.init_left_pitch,self.init_left_yaw = left_ee_pose["roll"], left_ee_pose["pitch"],left_ee_pose["yaw"]

        self.init_right_x,self.init_right_y,self.init_right_z = right_ee_pose_base["x"], right_ee_pose_base["y"],right_ee_pose_base["z"]
        self.init_right_roll, self.init_right_pitch,self.init_right_yaw = right_ee_pose["roll"], right_ee_pose["pitch"], right_ee_pose["yaw"]

        logging.warning(f"当前的左手x,y,z,roll,pitch,yaw分别是{self.init_left_x}, {self.init_left_y}, {self.init_left_z}, {self.init_left_roll},{self.init_left_pitch}, {self.init_left_yaw}")
        logging.warning(f"当前的右手x,y,z,roll,pitch,yaw分别是{self.init_right_x}, {self.init_right_y}, {self.init_right_z}, {self.init_right_roll},{self.init_right_pitch}, {self.init_right_yaw}")

    # 获取放置目标点，根据当前箱子位置和可达最大范围的阈值做判断
    def get_capture_point(self, box_middle_point:Dict[str, float] = {"x": 0.5, "y": 0.0, "z": 0.0}, axis:str="left"):

        x = box_middle_point["x"] + 0.02
        z = box_middle_point["z"] + 0.03

        safe_offset = 0.1

        if axis == "left":
            left_point_y  = box_middle_point["y"] + self.box_long / 2

            left_left = min(self.left_leftmost_limit, left_point_y + safe_offset)
            left_right = max(self.left_rightmost_limit, left_point_y)

            y = round(self.Func_tool.biased_random(min=left_right, max=left_left), 2)

            logging.info(f"left_right: {left_right}, left_left: {left_left}")
            logging.info(f"Current left grasp Y-axis position: {y}")

        elif axis == "right":
            right_point_y  = box_middle_point["y"] - self.box_long / 2

            right_left = min(self.right_leftmost_limit, right_point_y)
            right_right = max(self.right_rightmost_limit, right_point_y - safe_offset)

            y = round(self.Func_tool.biased_random(min=right_right, max=right_left), 2)
            logging.info(f"right_left: {right_left}, right_right: {right_right}")
            logging.info(f"Current right grasp Y-axis position: {y}")
        else:
            logging.warning("Invalid axis parameter, please check input")
            return None

        logging.warning(f"current x ,y ,z is {x}, {y}, {z}")

        return {"x": x, "y": y, "z": z}

    # 双手移动当前箱子到中心位置
    def move_to_capture_point(self, capture_point:Dict[str, float] = {"x": 0.5, "y": 0.6, "z": 0.1}, axis = "left"):
        logging.info("-------------------------------------------------------")
        logging.info("X: {}, Y: {}, Z: {}, Roll: {}, Pitch: {}, Yaw: {}".format(capture_point["x"], capture_point["y"], capture_point["z"], 0, 0, 0))
        logging.info("-------------------------------------------------------")

        left_start = Func(x=self.init_left_x, y=self.init_left_y, z=self.init_left_z, roll=self.init_left_roll, pitch=self.init_left_pitch, yaw=self.init_left_yaw, frame_id="1")
        right_start = Func(x=self.init_right_x, y=self.init_right_y, z=self.init_right_z, roll=self.init_right_roll, pitch=self.init_right_pitch, yaw=self.init_right_yaw, frame_id="1")

        if axis == "left":

            left_target = Func(x=capture_point["x"], y=capture_point["y"], z=capture_point["z"], roll=self.init_left_roll, pitch=self.init_left_pitch, yaw=self.init_left_yaw, frame_id="1")
            right_target = Func(x=capture_point["x"], y=(capture_point["y"] - self.box_long), z=capture_point["z"], roll=self.init_right_roll, pitch=(self.init_right_pitch), yaw=self.init_right_yaw, frame_id="1")
            # self.eef_controller.control_single_arm_trajectory(
            #     start_pose=left_start, target_pose=left_target,
            #     speed=0.001, axis_order="zyx", sequential=True,
            #     step_distance=0.01, max_num_points=100, axis="left")

        elif axis == "right":

            right_target = Func(x=capture_point["x"], y=capture_point["y"], z=capture_point["z"], roll=self.init_right_roll, pitch=self.init_right_pitch, yaw=self.init_right_yaw, frame_id="1")
            left_target = Func(x=capture_point["x"], y=capture_point["y"] + self.box_long, z=capture_point["z"], roll=self.init_left_roll, pitch=self.init_left_pitch, yaw=self.init_left_yaw, frame_id="1")
            # self.eef_controller.control_single_arm_trajectory(
            #     start_pose=right_start, target_pose=right_target,
            #     speed=0.001, axis_order="zyx", sequential=True,
            #     step_distance=0.01, max_num_points=100, axis="right")

        else:
            logging.error(f"当前不支持{axis}模式")
            return False

        self.eef_controller.control_both_arms_trajectory(
            left_start_pose=left_start, left_target_pose=left_target,
            right_start_pose=right_start, right_target_pose=right_target,
            speed=0.001, left_axis_order="xyz", left_sequential=True,
            right_axis_order="xyz", right_sequential=True,
            step_distance=0.001, max_num_points=500)
        # else:
        #     logging.info("-------------------------------------------------------")
        #     logging.info("{} Arm Move to Capture Point: Move to position Failed".format(axis.capitalize()))
        #     logging.info("-------------------------------------------------------")
        #     logging.warning("Invalid axis parameter, please check input")
        #     logging.info("-------------------------------------------------------")
        #     return False

        logging.info("-------------------------------------------------------")
        logging.info("{} Arm Move to Capture Point: Move to position completed".format(axis.capitalize()))
        logging.info("-------------------------------------------------------")

        with self.state_lock:

            self.init_left_x, self.init_left_y, self.init_left_z = left_target.x, left_target.y, left_target.z
            self.init_right_x,self.init_right_y,self.init_right_z = right_target.x, right_target.y, right_target.z

        return True

    # 抽取某个手
    def move_to_retract_point(self, box_middle_y, axis_iso: str = "left", offset_z: float = 0.08, offset_x: float = 0.07, loop_freq:float = 0.1):

        left_point_y  = box_middle_y + self.box_long / 2
        right_point_y  = box_middle_y - self.box_long / 2

        target_z = self.init_left_z - offset_z
        target_x = (self.init_left_x - self.box_width / 2.0) - offset_x
        y_offset_target = 0.02

        # 先移动Z的方向，把手放下来
        with self.state_lock:

            if axis_iso == "left":

                current_init_y = self.init_left_y
                current_init_roll, current_init_pitch, current_init_yaw = self.init_left_roll, self.init_left_pitch, self.init_left_yaw

                y_offset = abs(left_point_y) - abs(current_init_y)

            if axis_iso == "right":

                current_init_y = self.init_right_y
                current_init_roll, current_init_pitch, current_init_yaw = self.init_right_roll, self.init_right_pitch, self.init_right_yaw

                y_offset = abs(right_point_y) - abs(current_init_y)

        target_y_offset = max(abs(y_offset / 2.0), y_offset_target)

        target_y = current_init_y + target_y_offset if axis_iso == "left" else current_init_y - target_y_offset

        logging.warning(f"当前的axis是{axis_iso}")
        logging.warning(f"当前的x,y, z 分别是{self.init_left_x}, {current_init_y}, {target_z} ")

        init_pose=Func(x = self.init_left_x, y = current_init_y,z = self.init_left_z,roll = current_init_roll,pitch = current_init_pitch,yaw = current_init_yaw)
        target_pose_z=Func(x = self.init_left_x, y = current_init_y, z = target_z, roll = current_init_roll, pitch = current_init_pitch,yaw = current_init_yaw)

        self.eef_controller.control_single_arm_trajectory(
            start_pose=init_pose, target_pose=target_pose_z,
            speed=0.001, axis_order="zyx", sequential=True,
            step_distance=0.001, max_num_points=500, axis=axis_iso)
        time.sleep(loop_freq)
        logging.info(f"{axis_iso} arm {target_z}-axis direction movement completed")

        # 在移动y的方向，但是移动距离不能过大，应该在当前的init_point 和target_point之间,当前的init_point是移动之后的位置, target_y是箱子位置
        target_y_offset = y_offset / 2.0 if abs(y_offset) > 0.06 else y_offset
        target_y = current_init_y + target_y_offset

        target_pose_y = Func(x = self.init_left_x, y = target_y, z = target_z,roll = current_init_roll,pitch = current_init_pitch,yaw = current_init_yaw)

        self.eef_controller.control_single_arm_trajectory(
            start_pose=target_pose_z, target_pose=target_pose_y,
            speed=0.001, axis_order="zyx", sequential=True,
            step_distance=0.001, max_num_points=500, axis=axis_iso)

        time.sleep(loop_freq)
        logging.info(f"{axis_iso} arm {target_y}-axis direction movement completed")

        target_x = (self.init_left_x - self.box_width / 2.0) - offset_x

        x_target_pose=Func(x = target_x,y = target_y,z = target_z,roll = current_init_roll,pitch = current_init_pitch,yaw = current_init_yaw)
        self.eef_controller.control_single_arm_trajectory(
            start_pose=target_pose_y, target_pose=x_target_pose,
            speed=0.001, axis_order="zyx", sequential=True,
            step_distance=0.001, max_num_points=1000, axis=axis_iso)

        time.sleep(loop_freq)
        logging.info(f"{axis_iso} arm {target_x}-axis direction movement completed")

        # 反向赋值，将当前的值在复制给相关的init
        with self.state_lock:
            if axis_iso == "left":
                self.init_left_x, self.init_left_y, self.init_left_z = target_x, target_y, target_z
                self.init_right_z = self.init_right_z + 0.05

            if axis_iso == "right":
                self.init_right_x, self.init_right_y, self.init_right_z = target_x, target_y, target_z

                self.init_left_z = self.init_left_z + 0.05

    def move_arm_with_force_feedback(
            self,
            force_threshold: float = 1.0, step_size: float = 0.01, loop_freq: float = 0.1, timeout: float = 30.0,
            axis: str = "left", move_coordinate: str = "y", force_coordinate: set = {"x", "y", "z"}, direction: str = "negative",
            stable_samples: int = 1, force_arm: str = "left"):
        """
        基于力反馈控制机械臂逐步移动。
        参数：
            force_threshold:力反馈变化阈值，相对于初始力反馈。
            step_size:每次移动的步长，单位为米。
            loop_freq:循环间隔时间，单位为秒。
            timeout:整个运动过程的超时时间，单位为秒。
            axis:执行运动的机械臂。可选："left""right""both"
            move_coordinate:运动坐标轴。可选："x""y""z"
            force_coordinate:监测的力反馈坐标轴集合。例如：{"x"}{"z"}，{"x", "y", "z"}
            direction:运动方向。可选："negative"，"positive"
            stable_samples:力变化连续达到阈值多少次后停止。
            force_arm:axis="both" 时指定使用哪只手的力反馈进行停止判断。可选："left"，"right"。注：axis="left" 或 axis="right" 时，该参数不生效。
        """
        start_time = time.time()
        # 根据运动手臂和运动轴获取初始坐标
        if axis == "left":
            if move_coordinate == "x":
                current_point = self.init_left_x
                init_force = round(self.init_force["left_arm"]["force_x"],2)
                logging.info("Left arm X-axis initial position: %s",current_point)
                logging.info("Left arm X-axis initial force: %s",init_force)
            elif move_coordinate == "y":
                current_point = self.init_left_y
                init_force = round(self.init_force["left_arm"]["force_y"],2)
                self.init_left_y_force = init_force
                logging.info("Left arm Y-axis initial position: %s",current_point)
                logging.info("Left arm Y-axis initial force: %s",init_force)
            elif move_coordinate == "z":
                current_point = self.init_left_z
                init_force = round( self.init_force["left_arm"]["force_z"], 2)
                self.init_left_z_force = init_force
                logging.info("Left arm Z-axis initial position: %s",current_point)
                logging.info("Left arm Z-axis initial force: %s",init_force)

        elif axis == "right":
            if move_coordinate == "x":
                current_point = self.init_right_x
                init_force = round(self.init_force["right_arm"]["force_x"],2)
                self.init_right_x_force = init_force
                logging.info("Right arm X-axis initial position: %s",current_point)
                logging.info("Right arm X-axis initial force: %s",init_force)
            elif move_coordinate == "y":
                current_point = self.init_right_y
                init_force = round(self.init_force["right_arm"]["force_y"],2)
                self.init_right_y_force = init_force
                logging.info("Right arm Y-axis initial position: %s",current_point)
                logging.info("Right arm Y-axis initial force: %s",init_force)
            elif move_coordinate == "z":
                current_point = self.init_right_z
                init_force = round(self.init_force["right_arm"]["force_z"],2)
                self.init_right_z_force = init_force
                logging.info("Right arm Z-axis initial position: %s",current_point)
                logging.info("Right arm Z-axis initial force: %s",init_force)
        elif axis == "both":
            if move_coordinate == "x":
                current_point_left = self.init_left_x
                init_force_left = round(self.init_force["left_arm"]["force_x"],2)
                logging.info("Left arm X-axis initial position: %s",current_point_left)
                logging.info("Left arm X-axis initial force: %s",init_force_left)
                current_point_right = self.init_right_x
                init_force_right = round(self.init_force["right_arm"]["force_x"],2)
                self.init_right_x_force = init_force_right
                logging.info("Right arm X-axis initial position: %s",current_point_right)
                logging.info("Right arm X-axis initial force: %s",init_force_right)
            elif move_coordinate == "y":
                current_point_left = self.init_left_y
                init_force_left = round(self.init_force["left_arm"]["force_y"],2)
                logging.info("Left arm Y-axis initial position: %s",current_point_left)
                logging.info("Left arm Y-axis initial force: %s",init_force_left)
                current_point_right = self.init_right_y
                init_force_right = round(self.init_force["right_arm"]["force_y"],2)
                self.init_right_y_force = init_force_right
                logging.info("Right arm Y-axis initial position: %s",current_point_right)
                logging.info("Right arm Y-axis initial force: %s",init_force_right)
            elif move_coordinate == "z":
                current_point_left = self.init_left_z
                init_force_left = round(self.init_force["left_arm"]["force_z"],2)
                logging.info("Left arm Z-axis initial position: %s", current_point_left)
                logging.info("Left arm Z-axis initial force: %s",init_force_left)
                current_point_right = self.init_right_z
                init_force_right = round(self.init_force["right_arm"]["force_z"],2)
                self.init_right_z_force = init_force_right
                logging.info("Right arm Z-axis initial position: %s",current_point_right)
                logging.info("Right arm Z-axis initial force: %s",init_force_right)

        # 确定使用哪只手的力反馈
        if axis == "both":
            arm_name = f"{force_arm}_arm"
        else:
            arm_name = f"{axis}_arm"

        logging.info("Force feedback will be monitored from: %s",arm_name)
        use_x = "x" in force_coordinate
        use_y = "y" in force_coordinate
        use_z = "z" in force_coordinate
        logging.info("Force monitoring axes: x=%s, y=%s, z=%s",use_x,use_y,use_z)

        # 获取被监测手臂的初始力反馈
        init_forces = {}
        if use_x:
            init_forces["x"] = float(self.init_force[arm_name]["force_x"])
            logging.info("%s X-axis initial force: %.3f",arm_name,init_forces["x"])

        if use_y:
            init_forces["y"] = float(self.init_force[arm_name]["force_y"])
            logging.info("%s Y-axis initial force: %.3f",arm_name,init_forces["y"])

        if use_z:
            init_forces["z"] = float( self.init_force[arm_name]["force_z"])
            logging.info( "%s Z-axis initial force: %.3f",arm_name,init_forces["z"])

        # 连续达到阈值的计数
        stable_count = 0

        while time.time() - start_time < timeout:
            current_force = self.force_feedback.get_force_data(timeout=5)
            if not current_force or arm_name not in current_force:
                logging.warning("Unable to get %s force feedback data, waiting...",arm_name)
                time.sleep(loop_freq)
                continue
            logging.info("Current force feedback: %s",current_force)
            max_force_change = 0.0
            force_details = []
            if use_x:
                current_x_force = float(current_force[arm_name]["force_x"])
                x_change = abs(current_x_force - init_forces["x"])
                max_force_change = max(max_force_change,x_change)
                force_details.append(f"X: {current_x_force:.3f}"f"(Δ{x_change:.3f})")
            if use_y:
                current_y_force = float(current_force[arm_name]["force_y"])
                y_change = abs(current_y_force - init_forces["y"])
                max_force_change = max(max_force_change,y_change)
                force_details.append(f"Y: {current_y_force:.3f}"f"(Δ{y_change:.3f})")
            if use_z:
                current_z_force = float(current_force[arm_name]["force_z"])
                z_change = abs(current_z_force - init_forces["z"])
                max_force_change = max(max_force_change,z_change)
                force_details.append(f"Z: {current_z_force:.3f}"f"(Δ{z_change:.3f})")
            logging.info("%s force feedback: %s, max change: %.3f",arm_name,", ".join(force_details),max_force_change)
            # 连续稳定判断
            if max_force_change >= force_threshold:
                stable_count += 1
                logging.info("Force threshold reached: %d/%d, ""max change: %.3f, threshold: %.3f",stable_count,stable_samples,max_force_change,force_threshold)
            else:
                if stable_count > 0:
                    logging.info("Force feedback dropped below threshold, ""reset stable count from %d to 0",stable_count)
                stable_count = 0
            if stable_count >= stable_samples:
                logging.info("%s force feedback continuously reached ""threshold %.3f, stopping movement",arm_name,force_threshold)
                logging.info("Final force feedback: %s, max change: %.3f",", ".join(force_details),max_force_change)
                break
            # 更新下一步运动坐标
            if direction == "negative":
                if axis == "both":
                    current_point_left -= step_size
                    current_point_right -= step_size
                    logging.info("Moving both arms in negative %s direction, ""left coordinate: %.3f, right coordinate: %.3f",move_coordinate,
                        current_point_left, current_point_right)
                else:
                    current_point -= step_size
                    logging.info("Moving %s arm in negative %s direction, ""current coordinate: %.3f",axis,move_coordinate,current_point)

            elif direction == "positive":
                if axis == "both":
                    current_point_left += step_size
                    current_point_right += step_size
                    logging.info("Moving both arms in positive %s direction, ""left coordinate: %.3f, right coordinate: %.3f",move_coordinate,
                        current_point_left,current_point_right)
                else:
                    current_point += step_size
                    logging.info("Moving %s arm in positive %s direction, ""current coordinate: %.3f",axis,move_coordinate,current_point)

            # 单臂 Y 轴限位判断
            if axis == "left" and move_coordinate == "y":
                if (direction == "negative"and current_point < self.left_rightmost_limit) or (direction == "positive"and current_point > self.left_leftmost_limit):
                    logging.warning("Left arm Y-axis has reached rightmost limit %s, ""cannot move further",self.left_rightmost_limit)
                    logging.warning("Left arm Y-axis has reached rightmost limit %s, ""cannot move further",self.left_leftmost_limit)
                    break

            if axis == "right" and move_coordinate == "y":
                if (direction == "negative"and current_point < self.right_rightmost_limit) or (direction == "positive"and current_point > self.right_leftmost_limit):
                    logging.warning("Right arm Y-axis has reached rightmost limit %s, ""cannot move further",self.right_rightmost_limit)
                    logging.warning("Right arm Y-axis has reached rightmost limit %s, ""cannot move further",self.right_leftmost_limit)
                    break

            # 双臂 Y 轴分别判断限位
            if axis == "both" and move_coordinate == "y":
                if direction == "negative":
                    if current_point_left < self.left_rightmost_limit or current_point_right < self.right_rightmost_limit:
                        logging.warning("Left arm Y-axis has reached rightmost limit %s",self.left_rightmost_limit)
                        logging.warning("Right arm Y-axis has reached rightmost limit %s",self.right_rightmost_limit)
                        break

                elif direction == "positive":
                    if current_point_left > self.left_leftmost_limit or current_point_right > self.right_leftmost_limit:
                        logging.warning("Left arm Y-axis has reached rightmost limit %s",self.left_rightmost_limit)
                        logging.warning("Right arm Y-axis has reached rightmost limit %s",self.right_leftmost_limit)
                        break

            # 控制机械臂运动
            if axis == "both":
                self.eef_controller.control_both_arm(
                    left_x=(current_point_left if move_coordinate == "x" else self.init_left_x),
                    left_y=(current_point_left if move_coordinate == "y" else self.init_left_y),
                    left_z=(current_point_left if move_coordinate == "z" else self.init_left_z),
                    left_roll=self.init_left_roll,
                    left_pitch=self.init_left_pitch,
                    left_yaw=self.init_left_yaw,
                    right_x=(current_point_right if move_coordinate == "x" else self.init_right_x),
                    right_y=(current_point_right if move_coordinate == "y" else self.init_right_y),
                    right_z=(current_point_right if move_coordinate == "z" else self.init_right_z),
                    right_roll=self.init_right_roll,
                    right_pitch=self.init_right_pitch,
                    right_yaw=self.init_right_yaw)
            else:
                x = self.init_left_x
                z = self.init_left_z
                y = self.init_left_y if axis == "left" else self.init_right_y
                pitch = self.init_left_pitch if axis == "left" else self.init_right_pitch
                yaw = self.init_left_yaw if axis == "left" else self.init_right_yaw
                roll = self.init_left_roll if axis == "left" else self.init_right_roll

                self.eef_controller.control_single_arm(
                    x=(current_point if move_coordinate == "x" else x),
                    y=(current_point if move_coordinate == "y" else y),
                    z=(current_point if move_coordinate == "z" else z),
                    roll=roll, pitch=pitch, yaw=yaw,
                    axis=axis, pos_tol=0.05, orient_tol=0.01, timeout=2.0, loop_freq=0.05)
            time.sleep(loop_freq)
        else:
            logging.warning("Movement timeout (%.3fs), forced stop",timeout)
            return None
        logging.info("%s arm %s-axis %s direction movement completed",axis,move_coordinate,direction)

        if axis == "both":
            return {"point": [current_point_left, current_point_right], "axis":axis,"move_coordinate":move_coordinate}

        return {"point": current_point, "axis":axis, "move_coordinate":move_coordinate}

    def arm_put(self, box_middle_point:Dict[str, float] = {"x": 0.5, "y": 0.0, "z": 0.0}, put_mode: str = "left"):

        axis_iso = "left" if put_mode == "right" else "right"

        # 获取当前箱子相对于机器人基坐标系的位姿
        # box_middle_point_body = self.tf_provider.get_pose_source_from_target(pose = box_middle_point, source_frame = "map", target_frame = "body")box_middle_point_body
        # box_middle_point_base = self.tf_provider.get_pose_source_from_target(pose = box_middle_point_body, source_frame = "base_link", target_frame = "torso_link4")

        # 因为当前body和base差10cm，手动减去
        # box_middle_point_base["z"] = box_middle_point_base["z"] - 0.06
        box_middle_point_base = box_middle_point
        # 获取当前放置箱子的点位
        capture_point = self.get_capture_point(box_middle_point = box_middle_point_base, axis=put_mode)

        if capture_point is None:
            logging.error(f"当前超过阈值，无法正确获取放置位置")
            return False

        move_to_capture_point = self.move_to_capture_point(capture_point=capture_point, axis=put_mode)
        if not move_to_capture_point:
            return False

        # 加入Z方向的放置
        result = self.move_arm_with_force_feedback(axis="both",
            move_coordinate="z",
            direction="negative",
            force_coordinate={"z"},
            force_arm="left",
            force_threshold=0.2,
            stable_samples=3
        )

        if result["axis"] == "both":
            with self.state_lock:
                self.init_left_z = result["point"][0]
                self.init_right_z = result["point"][1]
        else:
            pass

        # 加入X方向的推
        result = self.move_arm_with_force_feedback(axis="both",
            move_coordinate="x",
            direction="positive",
            force_coordinate={"x"},
            force_arm=axis_iso,
            force_threshold=0.5,
            stable_samples=3
        )

        if result["axis"] == "both":
            with self.state_lock:
                self.init_left_x = result["point"][0]
                self.init_right_x = result["point"][1]
        else:
            pass

        # 抽手
        self.move_to_retract_point(axis=axis_iso, box_middle_y = box_middle_point_base["y"])

        # # TODO Y方向的放置
        result =self.move_arm_with_force_feedback(axis=put_mode,
            move_coordinate="y",
            direction="negative",
            force_coordinate={"y"},
            force_threshold=0.7,
            stable_samples=3
        )

        if result["axis"] == "left":
            with self.state_lock:
                self.init_left_y = result["point"]
        elif result["axis"] == "right":
            with self.state_lock:
                self.init_right_y = result["point"]
        else:
            pass

        #抽推手
        self.move_to_retract_point(axis=put_mode, box_middle_y = box_middle_point_base["y"])

        return True

    # 对外接口, 未对手臂位置做适配，turn_target用于判断是否需要转动躯干
    def put_down(self, target_x: float, target_y: float, target_z: float, put_mode: str = "left",
        box_long: float = 0.60, box_width: float = 0.40, box_height: float = 0.23) -> bool:

        # 对外主接口。所有可预期失败都返回 False，同时记录失败阶段和恢复动作。
        box_middle_point = {"x": target_x, "y": target_y, "z": target_z}

        logging.info(f"Box center point: {box_middle_point}")
        logging.info(f"Grasp mode: {put_mode}")

        # 设置箱子尺寸参数
        self.box_long, self.box_width, self.box_height = box_long, box_width, box_height

        if put_mode in ["left", "right"]:

            result = self.arm_put(box_middle_point=box_middle_point, put_mode=put_mode)

        else:
            logging.error("Invalid grasp mode")
            result = False

        logging.warning(f"当前的执行结果是{result}")
        return result

    def close(self) -> None:
        """关闭ROS连接并释放资源"""
        self.Func_tool.safe_close(self.eef_controller.ros_connection, 'close', "ROS连接")
        self.Func_tool.safe_close(self.force_feedback.ros_connection, 'close', "ROS连接")
        self.Func_tool.safe_close(self.tf_provider.ros_connection, 'close', "ROS连接")
        self.Func_tool.safe_close(self.gripper_controller.ros_connection, 'close', "ROS连接")
        logging.info("控制器已关闭，ROS连接终止")

if __name__ == "__main__":
    align = BoxPlaceAlign(
        ros_host="192.168.1.233",
        ros_port=9091,
    )
    try:
        result = align.put_down(
            target_x=0.55,
            target_y=0.0,
            target_z=0.03,
            put_mode="left"
        )
        logging.info("production place_align result=%s", result)
    finally:
        align.close()
