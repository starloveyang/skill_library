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

class PutDown:

    # 左右臂y方向界限，基于x=0.3，z=0.0位置的界限
    left_rightmost_limit = 0.0   # 基于x=0.3，z=0.0的值，若x=0.5，z=0.0值可取-0.2
    left_leftmost_limit = 0.6    # 基于x=0.3，z=0.0的值可达0.75，若x=0.5，z=0.0值取0.7较为保险
    right_leftmost_limit = 0.0   # 基于x=0.3，z=0.0的值，若x=0.5，z=0.0值可取0.2
    right_rightmost_limit = -0.6 # 基于x=0.3，z=0.0的值可达-0.75，若x=0.5，z=0.0值取-0.7较为保险

    def __init__(self, ros_host: str = '192.168.1.233', ros_port: int = 9091):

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

        # 箱子大小参数
        self.box_long,self.box_width, self.box_height   = None, None, None # 箱子长(算上夹爪末端值)，箱子本体长0.525, 箱子本体宽度, 箱子本体高度

    # 初始化原子技能对象
    def _init_controller(self) -> None:

        # 初始化手臂控制
        if self.eef_controller is None or not self.eef_controller.ros_connection.client.is_connected :
            self.eef_controller = EEFController(ros_host=self.ros_host, ros_port=self.ros_port)

        # 初始化力反馈
        if self.force_feedback is None or not self.force_feedback.ros_connection.client.is_connected:
            self.force_feedback = ForceFeedback(ros_host=self.ros_host, ros_port=self.ros_port) 

        # 获取第一次力控的信息
        self.init_force = self.force_feedback.get_force_data()

    # ------------------------通用函数部分------------------------

    # 获取手臂初始位姿，并进行必要的坐标系转换
    def get_init_pose(self, target_frame_id: str = "torso_link4"):

        # 获取手臂末端位姿
        left_ee_pose = self.eef_controller.get_left_ee_pose()
        right_ee_pose = self.eef_controller.get_right_ee_pose()
        # 获取变换矩阵
        trans_matrix = self.eef_controller.get_trans_martix()

        if left_ee_pose is None or right_ee_pose is None:
            return None

        # 判断坐标系，对左臂进行坐标系转换
        if left_ee_pose and 'header' in left_ee_pose:
            current_frame_id = left_ee_pose['header']['frame_id'].strip()

            if current_frame_id != target_frame_id:
                left_ee_pose_transformed = self.Func_tool.transform_pose(
                    pose=left_ee_pose["pose"], 
                    transform=trans_matrix
                )
                left_ee_pose = left_ee_pose_transformed
        else:
            logging.info("Left arm pose get failed")
            return None

        # 判断坐标系，对右臂进行坐标系转换
        if right_ee_pose and 'header' in right_ee_pose:
            current_frame_id = right_ee_pose['header']['frame_id'].strip()
            if current_frame_id != target_frame_id:
                right_ee_pose_transformed = self.Func_tool.transform_pose(
                    pose=right_ee_pose["pose"], 
                    transform=trans_matrix
                )
                right_ee_pose = right_ee_pose_transformed
        else:
            logging.info("Right arm pose get failed")
            return None

        arm_init_pose = {
            "left_x": float(left_ee_pose["pose"]["position"]["x"]),
            "left_y": float(left_ee_pose["pose"]["position"]["y"]),
            "left_z": float(left_ee_pose["pose"]["position"]["z"]),
            "right_x": float(right_ee_pose["pose"]["position"]["x"]),
            "right_y": float(right_ee_pose["pose"]["position"]["y"]),
            "right_z": float(right_ee_pose["pose"]["position"]["z"])
        }

        logging.info(f"current arm pose: {arm_init_pose}")

        return arm_init_pose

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

    # 执行放下动作
    def put_down(self, put_mode:str = "left"):

        roll = -90.0
        pitch = -30.0
        yaw = 0.0

        arm_init_pose = self.get_init_pose(target_frame_id="torso_link4")

        # 移动箱子到y方向偏移量位置
        if put_mode == "left":
            y_safe_move = 0.1
        elif put_mode == "right":
            y_safe_move = -0.1
        else:
            logging.warning("Invalid put_mode, please check input")
            return False

        left_start = Func(x=arm_init_pose["left_x"], y=arm_init_pose["left_y"], z=arm_init_pose["left_z"], roll=-90.0, pitch=-30.0, yaw=0.0, frame_id="1")
        left_target = Func(x=arm_init_pose["left_x"], y=arm_init_pose["left_y"] + y_safe_move, z=arm_init_pose["left_z"], roll=-90.0, pitch=-30.0, yaw=0.0, frame_id="1")
        right_start = Func(x=arm_init_pose["right_x"], y=arm_init_pose["right_y"], z=arm_init_pose["right_z"], roll=-90.0, pitch=30.0, yaw=0.0, frame_id="1")
        right_target = Func(x=arm_init_pose["right_x"], y=arm_init_pose["right_y"] + y_safe_move, z=arm_init_pose["right_z"], roll=-90.0, pitch=30.0, yaw=0.0, frame_id="1")

        self.eef_controller.control_both_arms_trajectory(
            left_start_pose=left_start, left_target_pose=left_target,
            right_start_pose=right_start, right_target_pose=right_target,
            speed=0.001, left_axis_order="zyx", left_sequential=True,
            right_axis_order="zyx", right_sequential=True,
            step_distance=0.01, max_num_points=100)

if __name__ == "__main__":
    put_down = PutDown(ros_host='192.168.1.233', ros_port=9091)
    put_down.get_init_pose(target_frame_id="torso_link4")
    put_down.put_down(put_mode="left")
