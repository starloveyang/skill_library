#! /usr/bin/env python3
# -*- coding: utf-8 -*-

import logging, time, roslibpy, threading, sys, os, copy
from turtle import position
from typing import Optional, List, Tuple
from scipy.spatial.transform import Rotation as R

# 导入通信类
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..', '..', 'Communication'))
from Connect_Ros import ConnectRos

# 导入通用工具函数
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..', 'Utils'))
from Utils import Func, CartesianPolynomialTrajectoryGeneratorFunc, CartesianCircleTrajectoryGeneratorFunc

class EEFController:
    """末端执行器控制器，支持单臂/双臂闭环控制、轨迹执行和资源管理。"""

    def __init__(self, ros_host: str = '192.168.1.86', ros_port: int = 9091, ros_connect: bool = True, ros=None):
        """初始化控制器。

        Args:
            ros_host: ROS主机地址
            ros_port: ROS端口号
            ros_connect: 是否自动连接ROS
            ros: 已有的ROS连接实例
        """
        
        # 初始化工具函数
        self.Func_tool = Func()
        self.Func_tool.setup_logging(log_level=logging.INFO, project_name='EEFController')

        # 创建ROS连接
        self.ros_connection = ConnectRos(ros_host=ros_host, ros_port=ros_port, ros_connect=ros_connect, ros=ros)
        if not self.ros_connection.connect_flag:
            logging.error("ROS连接失败")
            raise RuntimeError("ROS连接失败，无法初始化控制器")

        # 状态存储（实时位姿）
        self.left_ee_pose: Optional[dict] = None
        self.right_ee_pose: Optional[dict] = None
        self.trans_martix_msg: Optional[dict] = None

        self.state_lock = threading.Lock()  # 线程安全锁
        self.stop_event = threading.Event()  # 退出信号
        
        # 轨迹生成器
        self.trajectory_generator = None
        self.publishers = {}  # 发布器字典
        self.subscribers = {}  # 订阅器字典

        # 初始化话题和服务
        self._init_topics_and_services()

        # 使用五次多项式轨迹生成器
        cartesian_generator = CartesianPolynomialTrajectoryGeneratorFunc()
        self._set_trajectory_generator(cartesian_generator)

    def _init_topics_and_services(self):
        """初始化ROS发布器和订阅器。"""

        self.ros_connection.create_publisher(topic='/motion_target/target_pose_arm_left',message_type='geometry_msgs/msg/PoseStamped')

        self.ros_connection.create_publisher(topic='/motion_target/target_pose_arm_right',message_type='geometry_msgs/msg/PoseStamped')

        # 订阅左臂末端位姿
        self.ros_connection.create_subscriber(topic='/motion_control/pose_ee_arm_left',message_type='geometry_msgs/msg/PoseStamped',
            callback=self._left_ee_callback)

        # 订阅右臂末端位姿
        self.ros_connection.create_subscriber(topic='/motion_control/pose_ee_arm_right',message_type='geometry_msgs/msg/PoseStamped',
            callback=self._right_ee_callback)
        
        # 订阅浮动基座标变换
        self.ros_connection.create_subscriber(topic='/motion_control/pose_floating_base',message_type='geometry_msgs/msg/PoseStamped',
            callback=self._floating_base_callback)

        self.publishers = self.ros_connection.publishers.copy()

    def _left_ee_callback(self, msg: dict):
        """处理左臂末端位姿回调。

        Args:
            msg: 位姿消息
        """
        with self.state_lock:
            self.left_ee_pose = msg

    def _right_ee_callback(self, msg: dict):
        """处理右臂末端位姿回调。

        Args:
            msg: 位姿消息
        """
        with self.state_lock:
            self.right_ee_pose = msg
    
    def _floating_base_callback(self, msg: dict):
        """处理浮动基座标变换回调。

        Args:
            msg: 位姿消息
        """
        with self.state_lock:
            self.trans_martix_msg = msg

    def _set_trajectory_generator(self, generator):
        """设置轨迹生成器。

        Args:
            generator: 轨迹生成器实例
        """
        self.trajectory_generator = generator
        logging.info(f"轨迹生成器已替换为：{generator.__class__.__name__}")

    def _create_msg(self, x: float, y: float, z: float, quat: tuple, frame_id: str) -> dict:
        """构造位姿消息。

        Args:
            x: X坐标
            y: Y坐标
            z: Z坐标
            quat: 四元数(x, y, z, w)
            frame_id: 坐标系ID

        Returns:
            dict: ROS位姿消息
        """
        timestamp = self.Func_tool.create_timestamp_message(frame_id=frame_id)
        
        return {
            "header": timestamp,
            "pose": {
                "position": {"x": x, "y": y, "z": z},
                "orientation": {"x": quat[0], "y": quat[1], "z": quat[2], "w": quat[3]}
            }
        }

    def control_single_arm(self, x: float, y: float, z: float, roll: float = 0.0, pitch: float = 0.0, yaw: float = 0.0, frame_id: str = "torso_link4",
                                        pos_tol: float = 0.05, orient_tol: float = 0.01, timeout: float = 10.0, loop_freq: float = 1.0, axis: str = "left") -> bool:
        """单臂闭环控制。

        Args:
            x: 目标X坐标
            y: 目标Y坐标
            z: 目标Z坐标
            roll: Roll角（度）
            pitch: Pitch角（度）
            yaw: Yaw角（度）
            frame_id: 目标坐标系
            pos_tol: 位置容差（米）
            orient_tol: 姿态容差（弧度）
            timeout: 超时时间（秒）
            loop_freq: 循环频率（秒）
            axis: 控制轴（'left'或'right'）

        Returns:
            bool: 控制是否成功
        """
        logging.info(f"开始单侧手臂控制，目标位姿：({x:.3f},{y:.3f},{z:.3f}) | 欧拉角({roll:.1f},{pitch:.1f},{yaw:.1f}) | frame_id={frame_id} | 轴={axis}")

        if axis not in ["left", "right"]:
            logging.error(f"无效的轴参数：{axis}，必须为'left'或'right'")
            return False
        
        # 角度转四元数
        quat = self.Func_tool.euler_to_quaternion(euler_angles = [roll, pitch, yaw], seq = 'yxz')

        # 创建消息并发布
        target_pose = self._create_msg(x, y, z, quat, frame_id)
        publisher = self.publishers.get(f"/motion_target/target_pose_arm_{axis}")

        logging.info(f"创建话题成功，准备发布{axis}臂目标位姿")

        if publisher is None:
            logging.error(f"未找到{axis}臂控制publisher")
            return False

        publisher.publish(target_pose)

        start_time = time.time()
        success = False
        
        while time.time() - start_time < timeout:
            if self.stop_event.is_set():
                logging.warning(f"[{axis}] 检测到退出信号，提前停止单臂控制")
                break

            current_pose = self.get_left_ee_pose() if axis == "left" else self.get_right_ee_pose()
            
            # 坐标系转换
            if current_pose['header']['frame_id'].strip() != frame_id:
                logging.error(f"坐标系不匹配： 目标{frame_id},进行坐标系转换")
                trans_martix = self.get_trans_martix()
                current_pose = self.Func_tool.transform_pose(pose = current_pose["pose"], transform = trans_martix)
                logging.info(f"坐标系转换完成，当前位姿已更新")

            # 计算误差
            if self.Func_tool.check_stop(
                current_positions=current_pose["pose"],
                target_positions=target_pose["pose"],
                pos_tol=pos_tol,
                orient_tol=orient_tol,
                description="单侧手臂控制"
            ):
                elapsed = time.time() - start_time
                logging.info(f"单侧手臂控制在{elapsed:.2f}s内完成")
                success = True
                break

            time.sleep(loop_freq)
            logging.info(f"单侧手臂控制进行中，当前位姿与目标位姿误差未满足条件，继续等待...")
            timestamp = self.Func_tool.create_timestamp_message(frame_id=frame_id)
            target_pose["header"] = timestamp  # 更新时间戳
            publisher.publish(target_pose)  # 持续发布目标位姿
        
        if not success:
            elapsed = time.time() - start_time
            logging.warning(f"单侧手臂控制超时({timeout}s)，已耗时{elapsed:.2f}s")

        return success

    def control_both_arm(
        self,
        left_x: float, left_y: float, left_z: float, left_roll: float, left_pitch: float, left_yaw: float,
        right_x: float, right_y: float, right_z: float, right_roll: float, right_pitch: float, right_yaw: float,
        left_frame_id: str = "1", right_frame_id: str = "1",
        left_pos_tol: float = 0.05, left_orient_tol: float = 0.01,
        right_pos_tol: float = 0.05, right_orient_tol: float = 0.01,
        timeout: float = 10.0, loop_freq: float = 1.0
    ) -> Tuple[bool, bool]:
        """双臂同步闭环控制。

        Args:
            left_x: 左臂目标X坐标
            left_y: 左臂目标Y坐标
            left_z: 左臂目标Z坐标
            left_roll: 左臂Roll角
            left_pitch: 左臂Pitch角
            left_yaw: 左臂Yaw角
            right_x: 右臂目标X坐标
            right_y: 右臂目标Y坐标
            right_z: 右臂目标Z坐标
            right_roll: 右臂Roll角
            right_pitch: 右臂Pitch角
            right_yaw: 右臂Yaw角
            left_frame_id: 左臂坐标系
            right_frame_id: 右臂坐标系
            left_pos_tol: 左臂位置容差
            left_orient_tol: 左臂姿态容差
            right_pos_tol: 右臂位置容差
            right_orient_tol: 右臂姿态容差
            timeout: 超时时间（秒）
            loop_freq: 循环频率（秒）

        Returns:
            Tuple[bool, bool]: (左臂成功标志, 右臂成功标志)
        """
        def _thread_target(axis: str, x: float, y: float, z: float, roll: float, pitch: float, yaw: float,
                           frame_id: str, pos_tol: float, orient_tol: float, timeout: float, loop_freq: float, result: dict):
            result[axis] = self.control_single_arm(
                x=x, y=y, z=z,
                roll=roll, pitch=pitch, yaw=yaw,
                frame_id=frame_id,
                pos_tol=pos_tol, orient_tol=orient_tol,
                timeout=timeout, loop_freq=loop_freq,
                axis=axis
            )

        logging.info(f"[双臂多线程] 左臂目标：({left_x:.3f},{left_y:.3f},{left_z:.3f}) | 欧拉角({left_roll:.1f},{left_pitch:.1f},{left_yaw:.1f})")
        logging.info(f"[双臂多线程] 右臂目标：({right_x:.3f},{right_y:.3f},{right_z:.3f}) | 欧拉角({right_roll:.1f},{right_pitch:.1f},{right_yaw:.1f})")

        results = {"left": False, "right": False}

        left_thread = threading.Thread(
            target=_thread_target,
            args=("left", left_x, left_y, left_z, left_roll, left_pitch, left_yaw,
                  left_frame_id, left_pos_tol, left_orient_tol, timeout, loop_freq, results)
        )
        right_thread = threading.Thread(
            target=_thread_target,
            args=("right", right_x, right_y, right_z, right_roll, right_pitch, right_yaw,
                  right_frame_id, right_pos_tol, right_orient_tol, timeout, loop_freq, results)
        )

        left_thread.start()
        right_thread.start()
        left_thread.join()
        right_thread.join()

        return results["left"] and results["right"]

    def control_single_arm_trajectory(
        self,
        start_pose: Func,
        target_pose: Func,
        num_points: Optional[int] = None,
        speed: float = 0.05,
        axis_order: str = "xyz",
        sequential: bool = True,
        step_distance: float = 0.01,
        max_num_points: int = 200,
        axis: str = "left"
    ) -> bool:
        """单臂轨迹控制。

        Args:
            start_pose: 起始位姿
            target_pose: 目标位姿
            num_points: 轨迹点数
            speed: 运动速度
            axis_order: 轴顺序
            sequential: 是否顺序执行
            step_distance: 步长距离
            max_num_points: 最大点数
            axis: 控制轴

        Returns:
            bool: 轨迹执行是否成功
        """
        if self.trajectory_generator is None:
            logging.error("轨迹生成器未设置！")
            return False

        trajectory = self.trajectory_generator.generate_cartesian_trajectory(
            start_pose, target_pose, num_points, speed, axis_order, sequential, step_distance, max_num_points
        )

        logging.info(f"[左臂] 开始执行轨迹，共{len(trajectory)}个点")
        success = True

        for i, pose in enumerate(trajectory):
            logging.info(f"[{axis}] 正在执行轨迹点{i+1}/{len(trajectory)}")
            if not self.control_single_arm(*pose.to_tuple(), axis=axis):
                logging.error(f"[{axis}] 轨迹点{i+1}执行失败")
                success = False
                break
            pass
        return success

    def control_both_arms_trajectory(
        self,
        left_start_pose: Func, left_target_pose: Func,
        right_start_pose: Func, right_target_pose: Func,
        left_axis_order: str = "zyx", left_sequential: bool = True,
        right_axis_order: str = "zyx", right_sequential: bool = True,
        num_points: Optional[int] = None, speed: float = 0.05,
        step_distance: float = 0.01, max_num_points: int = 100
    ) -> Tuple[bool, bool]:
        """双臂同步轨迹控制。

        Args:
            left_start_pose: 左臂起始位姿
            left_target_pose: 左臂目标位姿
            right_start_pose: 右臂起始位姿
            right_target_pose: 右臂目标位姿
            left_axis_order: 左臂轴顺序
            left_sequential: 左臂是否顺序执行
            right_axis_order: 右臂轴顺序
            right_sequential: 右臂是否顺序执行
            num_points: 轨迹点数
            speed: 运动速度
            step_distance: 步长距离
            max_num_points: 最大点数

        Returns:
            Tuple[bool, bool]: (左臂成功标志, 右臂成功标志)
        """
        if self.trajectory_generator is None:
            logging.error("轨迹生成器未设置！")
            return False

        if num_points is None and hasattr(self.trajectory_generator, '_calculate_num_points'):
            left_num = self.trajectory_generator._calculate_num_points(left_start_pose, left_target_pose, step_distance, max_num_points)
            right_num = self.trajectory_generator._calculate_num_points(right_start_pose, right_target_pose, step_distance, max_num_points)
            num_points = max(left_num, right_num)
            logging.info(f"双臂同步轨迹，统一点数：{num_points}（左臂建议{left_num}，右臂建议{right_num}）")

        left_traj = self.trajectory_generator.generate_cartesian_trajectory(
            left_start_pose, left_target_pose, num_points, speed, left_axis_order, left_sequential, step_distance, max_num_points
        )
        right_traj = self.trajectory_generator.generate_cartesian_trajectory(
            right_start_pose, right_target_pose, num_points, speed, right_axis_order, right_sequential, step_distance, max_num_points
        )

        max_len = max(len(left_traj), len(right_traj))
        left_traj += [left_traj[-1]] * (max_len - len(left_traj))
        right_traj += [right_traj[-1]] * (max_len - len(right_traj))

        logging.info(f"[双臂] 同步执行轨迹，最终点数={max_len}")
        both_ok = True

        for i, (l_pose, r_pose) in enumerate(zip(left_traj, right_traj)):
            l_x, l_y, l_z, l_roll, l_pitch, l_yaw, l_frame, l_pos_tol, l_orient_tol, _, _ = l_pose.to_tuple()
            r_x, r_y, r_z, r_roll, r_pitch, r_yaw, r_frame, r_pos_tol, r_orient_tol, _, _ = r_pose.to_tuple()

            both_ok = self.control_both_arm(
                left_x=l_x, left_y=l_y, left_z=l_z, left_roll=l_roll, left_pitch=l_pitch, left_yaw=l_yaw,
                right_x=r_x, right_y=r_y, right_z=r_z, right_roll=r_roll, right_pitch=r_pitch, right_yaw=r_yaw,
                left_frame_id=l_frame, right_frame_id=r_frame,
                left_pos_tol=l_pos_tol, left_orient_tol=l_orient_tol,
                right_pos_tol=r_pos_tol, right_orient_tol=r_orient_tol,
                timeout=l_pose.timeout, loop_freq=l_pose.loop_freq
            )

            if not both_ok:
                logging.error(f"[双臂] 第{i+1}点执行失败（左臂：{l_res}，右臂：{r_res}）")
                break

        return both_ok

    def get_left_ee_pose(self) -> Optional[dict]:
        """获取左臂末端执行器当前位姿。

        Returns:
            Optional[dict]: 左臂位姿数据，超时返回None
        """
        start_time = time.time()
        while time.time() - start_time < 5.0:
            if self.stop_event.is_set():
                logging.warning("检测到退出信号，停止获取左臂位姿")
                return None
            with self.state_lock:
                if self.left_ee_pose is not None and len(self.left_ee_pose.get("pose", {})) > 0:
                    return copy.deepcopy(self.left_ee_pose)
                    
            time.sleep(0.05)
        else:
            logging.error("未能接收到左臂末端位姿数据,退出程序")
            self.close()
            sys.exit(1)
    
    def get_right_ee_pose(self) -> Optional[dict]:
        """获取右臂末端执行器当前位姿。

        Returns:
            Optional[dict]: 右臂位姿数据，超时返回None
        """
        start_time = time.time()
        while time.time() - start_time < 5.0:
            if self.stop_event.is_set():
                logging.warning("检测到退出信号，停止获取右臂位姿")
                return None
            with self.state_lock:
                if self.right_ee_pose is not None and len(self.right_ee_pose.get("pose", {})) > 0:
                    return copy.deepcopy(self.right_ee_pose)
            time.sleep(0.05)
        else:
            logging.error("未能接收到右臂末端位姿数据,退出程序")
            self.close()
            sys.exit(1)

    def get_trans_martix(self) -> Optional[dict]:
        """获取浮动基座标变换矩阵。

        Returns:
            Optional[dict]: 逆变换矩阵，包含position和orientation
        """
        start_time = time.time()
        while time.time() - start_time < 5.0:

            if self.stop_event.is_set():
                logging.warning("检测到退出信号，停止获取右臂位姿")
                return None
            
            with self.state_lock:

                if self.trans_martix_msg is not None:

                    t_base_link_to_base = {
                        "position": (
                            self.trans_martix_msg['pose']['position']['x'],
                            self.trans_martix_msg['pose']['position']['y'],
                            self.trans_martix_msg['pose']['position']['z']
                        ),
                        "orientation": (
                            self.trans_martix_msg['pose']['orientation']['x'],
                            self.trans_martix_msg['pose']['orientation']['y'],
                            self.trans_martix_msg['pose']['orientation']['z'],
                            self.trans_martix_msg['pose']['orientation']['w']
                        )
                    }
                    rot = R.from_quat(t_base_link_to_base["orientation"])
                    inv_rot = rot.inv()
                    inv_quat = inv_rot.as_quat()
                    inv_pos = -inv_rot.apply(t_base_link_to_base["position"])

                    return  {"position": tuple(inv_pos),"orientation": tuple(inv_quat)}
            
            time.sleep(0.05)
        else:
            logging.error("未能接收到浮动基座标变换矩阵,退出程序")
            self.close()
            sys.exit(1)

    def close(self):
        """关闭控制器并释放资源。"""
        self.stop_event.set()
        self.Func_tool.safe_close(self.ros_connection, 'close', "ROS连接")
        logging.info("控制器已关闭，ROS连接终止")


# 使用示例
if __name__ == '__main__':
    # 创建控制器
    Controller = EEFController(ros_host='192.168.1.233', ros_port=9091)

    try:

        # 定义双臂位姿
        left_start = Func(x=0.4, y=0.3, z=0.1, roll=90.0, pitch=-125.0, yaw=0.0, frame_id="1")
        left_target = Func(x=0.4, y=0.4, z=0.2, roll=90.0, pitch=-125.0, yaw=0.0, frame_id="1")
        right_start = Func(x=0.4, y=-0.3, z=0.1, roll=-90.0, pitch=-125.0, yaw=0.0, frame_id="1")
        right_target = Func(x=0.4, y=-0.4, z=0.2, roll=-90.0, pitch=-125.0, yaw=0.0, frame_id="1")

        # 1. 左臂闭环轨迹执行
        logging.info("\n=== 1. 左臂闭环轨迹执行 ===")

        Controller.control_single_arm(x=0.6, y=0.3, z=0.1, roll=90.0, pitch=-125.0, yaw=0.0, axis="left")
        # Controller.control_single_arm(x=0.4, y=-0.3, z=0.1, roll=-90, pitch=-125, yaw=0.0, axis="right")
        # Controller.control_both_arm(left_x=0.4, left_y=0.3, left_z=0.1, left_roll=90, left_pitch=-125, left_yaw=0.0, 
        #                             right_x=0.4, right_y=-0.3, right_z=0.1, right_roll=-90, right_pitch=-125, right_yaw=0.0)
        # Controller.control_single_arm_trajectory(
        #     start_pose=left_start, target_pose=left_target,
        #     speed=0.001, axis_order="zyx", sequential=True,
        #     step_distance=0.01, max_num_points=100, axis="left")
        # Controller.control_single_arm_trajectory(
        #     start_pose=right_start, target_pose=right_target,
        #     speed=0.001, axis_order="zyx", sequential=True,
        #     step_distance=0.01, max_num_points=100, axis="right")
        # Controller.control_both_arms_trajectory(
        #     left_start_pose=left_start, left_target_pose=left_target,
        #     right_start_pose=right_start, right_target_pose=right_target,
        #     speed=0.001, left_axis_order="zyx", left_sequential=True,
        #     right_axis_order="zyx", right_sequential=True,
        #     step_distance=0.01, max_num_points=100)

    except KeyboardInterrupt:
        logging.info("\n用户中断程序")
    except Exception as e:
        logging.error(f"程序运行出错: {e}")
    finally:
        Controller.close()
        logging.info("连接已关闭")