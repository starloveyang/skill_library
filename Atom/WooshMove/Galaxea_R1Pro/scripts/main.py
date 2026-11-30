#! /usr/bin/env python3
# -*- coding: utf-8 -*-

import logging, time, roslibpy, threading, sys, os, math
from typing import Optional, Dict, Any

# 导入通信类
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..', '..', 'Communication'))
from Connect_Ros import ConnectRos

# 导入通用工具函数
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..', 'Utils'))
from Utils import Func

class WooshMove:
    """底盘运动控制器 - 支持X/Y/Z轴运动控制、定位辅助、状态查询与紧急停止"""

    # ========== 默认配置 ==========
    DEFAULT_LINEAR_SPEED_X = 0.1                # X轴线速度 (m/s)
    DEFAULT_LINEAR_SPEED_Y = 0.08               # Y轴线速度 (m/s)
    DEFAULT_ANGULAR_SPEED_Z = 15.0              # Z轴角速度 (°/s)
    DEFAULT_POSITION_TOLERANCE = 0.02           # 位置误差阈值 (m)
    DEFAULT_ANGLE_TOLERANCE = 0.5               # 角度误差阈值 (°)
    DEFAULT_MOTION_TIMEOUT = 10.0               # 运动超时时间 (s)
    ANGULAR_SPEED_TOLERANCE = math.radians(0.5) # 角速度稳定阈值 (rad/s)
    ANGULAR_STABLE_DURATION = 0.05              # 角速度稳定时长 (s)
    PUB_FREQ = 50                               # 指令发布频率 (Hz)
    WHEELBASE = 0.496                           # 轴距 (m)
    WHEEL_INDEX = {                             # 轮子索引
        "left_front": 0,
        "right_front": 1,
        "rear": 2
    }
    LOCALIZATION_USE_GLOBAL = True             # 坐标系: True-全局, False-本地
    ANGULAR_DECEL_THRESHOLD = 5.0               # 旋转减速阈值 (°)

    def __init__(self, ros_host: str = '192.168.1.239', ros_port: int = 9091, ros_connect: bool = True, ros=None):
        # 初始化工具函数
        self.Func_tool = Func(log_level=logging.INFO, project_name='WooshMove')

        # 创建ROS连接
        self.ros_connection = ConnectRos(ros_host=ros_host, ros_port=ros_port, ros_connect=ros_connect, ros=ros)
        if not self.ros_connection.connect_flag:
            logging.error("ROS连接失败")
            raise RuntimeError("ROS连接失败，无法初始化控制器")

        # 定位状态
        self._emergency_stop = False
        self.latest_localization: Dict[str, Any] = {}
        self.localization_received = False
        self.localization_available = False
        self.feedback_received = False

        # 线程锁
        self.state_lock = threading.Lock()
        self.localization_lock = threading.Lock()

        # 反馈数据
        self.wheel_speeds = {"left_front": 0.0, "right_front": 0.0, "rear": 0.0}
        self.wheel_angles = {"left_front": 0.0, "right_front": 0.0, "rear": 0.0}
        self.latest_linear_x = 0.0
        self.latest_linear_y = 0.0
        self.latest_angular_z = 0.0

        # 运动控制参数
        self._target_value = 0.0
        self._current_value = 0.0
        self._speed_value = 0.0
        self._tolerance = 0.0
        self._last_update_time = None
        self._last_valid_rotate_time = None
        self._is_angular_booting = False
        self._angular_stable_start_time = None
        self._timer_running = False
        self._is_moving = False
        self._motion_axis: Optional[str] = None
        self._pub_count = 0
        self._motion_start_time = 0.0
        self._motion_timeout = self.DEFAULT_MOTION_TIMEOUT
        self._initial_localization: Optional[Dict[str, Any]] = None
        self._localization_last_update = 0.0
        self._angular_original_speed = 0.0
        self._publish_timer = None

        # 初始化ROS话题和服务
        self._init_topics_and_services()

        # 解锁刹车并等待定位
        self.Func_tool.unlock_brake(
            brake_publisher=self.ros_connection.publishers['/motion_target/brake_mode'],
            emergency_stop_flag=lambda: self._emergency_stop
        )
        self.Func_tool.wait_for_localization(
            check_available_func=lambda: self.localization_available,
            timeout=3.0
        )
        logging.info("✅ 底盘控制器初始化完成（含地图导航功能）")

    def _init_topics_and_services(self):
        """初始化ROS话题发布者与订阅者"""
        self.ros_connection.create_publisher(
            topic='/motion_target/target_speed_chassis',
            message_type='geometry_msgs/msg/TwistStamped'
        )
        self.ros_connection.create_publisher(
            topic='/motion_target/brake_mode',
            message_type='std_msgs/msg/Bool'
        )
        self.ros_connection.create_subscriber(
            topic='/hdas/feedback_chassis',
            message_type='sensor_msgs/msg/JointState',
            callback=self._feedback_callback
        )
        self.ros_connection.create_subscriber(
            topic='/localization/localization_results',
            message_type='localization_msg/msg/LocLocalization',
            callback=self._localization_callback
        )

    def _localization_callback(self, msg: dict):
        """定位数据回调"""
        if self._emergency_stop:
            return
        with self.localization_lock:
            try:
                self.latest_localization = {
                    'position_global': {
                        'x': msg.get('position', {}).get('position_global', {}).get('x', 0.0),
                        'y': msg.get('position', {}).get('position_global', {}).get('y', 0.0),
                        'available': msg.get('position', {}).get('available', 0)
                    },
                    'position_local': {
                        'x': msg.get('position', {}).get('position_local', {}).get('x', 0.0),
                        'y': msg.get('position', {}).get('position_local', {}).get('y', 0.0),
                        'available': msg.get('position', {}).get('available', 0)
                    },
                    'orientation_global': {
                        'yaw': msg.get('orientation', {}).get('euler_global', {}).get('yaw', 0.0),
                        'available': msg.get('orientation', {}).get('available', 0)
                    },
                    'orientation_local': {
                        'yaw': msg.get('orientation', {}).get('euler_local', {}).get('yaw', 0.0),
                        'available': msg.get('orientation', {}).get('available', 0)
                    },
                    'status_available': msg.get('status', {}).get('available', 0)
                }
                self.localization_received = True
                self._localization_last_update = time.time()
                pos_available = self.latest_localization['position_global']['available'] == 1
                ori_available = self.latest_localization['orientation_global']['available'] == 1
                status_available = self.latest_localization['status_available'] == 1
                self.localization_available = pos_available and ori_available and status_available
            except Exception as e:
                logging.error(f"解析定位消息出错: {str(e)}")

    def _feedback_callback(self, msg: dict):
        """底盘反馈回调"""
        if self._emergency_stop:
            return
        with self.state_lock:
            self.feedback_received = True
            self.wheel_speeds["left_front"] = msg.get("velocity", [0.0] * 3)[self.WHEEL_INDEX["left_front"]]
            self.wheel_speeds["right_front"] = msg.get("velocity", [0.0] * 3)[self.WHEEL_INDEX["right_front"]]
            self.wheel_speeds["rear"] = msg.get("velocity", [0.0] * 3)[self.WHEEL_INDEX["rear"]]
            self.wheel_angles["left_front"] = msg.get("position", [0.0] * 3)[self.WHEEL_INDEX["left_front"]]
            self.wheel_angles["right_front"] = msg.get("position", [0.0] * 3)[self.WHEEL_INDEX["right_front"]]
            self.wheel_angles["rear"] = 0.0

            if self._motion_axis == 'z':
                front_avg_speed = (self.wheel_speeds["left_front"] + self.wheel_speeds["right_front"]) / 2.0
                front_avg_angle = (self.wheel_angles["left_front"] + self.wheel_angles["right_front"]) / 2.0
                self.latest_angular_z = front_avg_speed * math.tan(front_avg_angle) / self.WHEELBASE
                if abs(self.latest_angular_z) < 0.001:
                    self.latest_angular_z = self._speed_value
            else:
                front_avg_speed = (self.wheel_speeds["left_front"] + self.wheel_speeds["right_front"]) / 2.0
                self.latest_linear_x = front_avg_speed * math.cos(self.wheel_angles["left_front"])
                self.latest_linear_y = front_avg_speed * math.sin(self.wheel_angles["left_front"])

        if self._is_moving and self._last_update_time is not None:
            current_time = time.time()
            self._last_update_time = current_time
            if self._motion_axis == 'z' and self._is_angular_booting:
                result = self.Func_tool.check_angular_boot_completion(
                    latest_angular_z=self.latest_angular_z,
                    target_speed=self._speed_value,
                    is_booting=self._is_angular_booting,
                    stable_start_time=self._angular_stable_start_time,
                    tolerance_rad=self.ANGULAR_SPEED_TOLERANCE,
                    stable_duration_req=self.ANGULAR_STABLE_DURATION
                )
                self._is_angular_booting, self._angular_stable_start_time, new_last_valid_time = result
                if new_last_valid_time is not None:
                    self._last_valid_rotate_time = new_last_valid_time
            else:
                if self._last_valid_rotate_time is not None:
                    valid_dt = current_time - self._last_valid_rotate_time
                    if self._motion_axis == 'x':
                        self._current_value += self.latest_linear_x * valid_dt
                    elif self._motion_axis == 'y':
                        self._current_value += self.latest_linear_y * valid_dt
                    elif self._motion_axis == 'z':
                        self._speed_value = self.Func_tool.adjust_angular_speed(
                            current_speed=self._speed_value,
                            original_speed=self._angular_original_speed,
                            target_value=self._target_value,
                            current_loc_value=self.Func_tool.get_localization_value(
                                initial_localization=self._initial_localization,
                                localization_available=self.localization_available,
                                latest_localization=self.latest_localization,
                                use_global=self.LOCALIZATION_USE_GLOBAL,
                                motion_axis=self._motion_axis,
                                target_value=self._target_value
                            ),
                            decel_threshold=self.ANGULAR_DECEL_THRESHOLD,
                            min_decel_speed_rad=math.radians(2.0)
                        )
                        self._current_value += math.degrees(self.latest_angular_z) * valid_dt
                self._last_valid_rotate_time = current_time

    def _create_msg(self, linear_x: float, linear_y: float, angular_z: float) -> dict:
        """创建TwistStamped控制消息
        
        Args:
            linear_x: X轴线速度 (m/s)
            linear_y: Y轴线速度 (m/s)
            angular_z: Z轴角速度 (rad/s)
            
        Returns:
            dict: ROS TwistStamped消息格式
        """
        now = roslibpy.Time.now()
        ros_timestamp = {"sec": now.secs, "nanosec": now.nsecs}

        return {
            "header": {
                "frame_id": "base_link",
                "stamp": ros_timestamp
            },
            "twist": {
                "linear": {"x": linear_x, "y": linear_y, "z": 0.0},
                "angular": {"x": 0.0, "y": 0.0, "z": angular_z}
            }
        }

    def _stop_motion(self):
        """停止所有运动并发布零速度指令"""
        with self.state_lock:
            self.Func_tool.execute_stop_motion(
                state_dict=self.__dict__,
                publishers=self.ros_connection.publishers,
                msg_func=self._create_msg
            )

    def _publish_control_cmd(self):
        """周期性发布控制指令"""
        should_continue = self.Func_tool.execute_publish_control_cmd(
            state_dict=self.__dict__,
            config_dict={'LOCALIZATION_USE_GLOBAL': self.LOCALIZATION_USE_GLOBAL},
            publishers=self.ros_connection.publishers,
            msg_func=self._create_msg,
            stop_motion_func=self._stop_motion
        )

        if should_continue:
            self._publish_timer, self._timer_running = self.Func_tool.manage_publish_timer(
                current_timer=self._publish_timer,
                timer_running=self._timer_running,
                pub_freq=self.PUB_FREQ,
                control_cmd_func=self._publish_control_cmd
            )

    def move_robot(self,
            axis: str,
            target_value: float,
            speed: Optional[float],
            tolerance: Optional[float] = 0.02,
            timeout: Optional[float] = 10.0,
    ) -> Dict:
        """执行机器人运动控制
        
        Args:
            axis: 运动轴 ('x'-前后, 'y'-左右, 'z'-旋转)
            target_value: 目标值 (x/y: 米, z: 度)
            speed: 运动速度 (x/y: m/s, z: °/s), None时使用默认值
            tolerance: 到位误差阈值 (x/y: 米, z: 度)
            timeout: 超时时间 (秒)
        """
        # 1. 参数校验
        if axis not in ['x', 'y', 'z']:
            logging.error("无效的轴，必须是 'x', 'y' 或 'z'")
            return {
                'success': False,
                'status_code': None,
                'response': None,
                'error': "无效的轴，必须是 'x', 'y' 或 'z'"
            }
        if self._emergency_stop:
            logging.error("机器人已紧急停止，请等待恢复")

            return {
                'success': False,
                'status_code': None,
                'response': None,
                'error': "机器人已紧急停止，请等待恢复"
            }

        # 2. 设置默认参数
        if speed is None:
            speed = self.DEFAULT_LINEAR_SPEED_X if axis == 'x' else (
                self.DEFAULT_LINEAR_SPEED_Y if axis == 'y' else self.DEFAULT_ANGULAR_SPEED_Z)
        if tolerance is None:
            tolerance = self.DEFAULT_POSITION_TOLERANCE if axis in ['x', 'y'] else self.DEFAULT_ANGLE_TOLERANCE
        if timeout is None:
            timeout = self.DEFAULT_MOTION_TIMEOUT

        # 3. 限制速度范围
        if axis in ['x', 'y']:
            speed = max(min(speed, 0.3), -0.3)  # 线速度限制 ±0.3m/s
            target_speed = speed if target_value > 0 else -abs(speed)
        else:  # z轴
            speed = max(min(speed, 30.0), -30.0)  # 角速度限制 ±30°/s
            target_speed = math.radians(speed if target_value > 0 else -abs(speed))
            self._angular_original_speed = target_speed

        # 4. 初始化运动参数
        with self.state_lock:
            self._motion_axis = axis
            self._target_value = target_value
            self._current_value = 0.0
            self._speed_value = target_speed
            self._tolerance = tolerance
            self._pub_count = 0
            self._is_moving = True
            self._timer_running = False
            self._motion_start_time = time.time()
            self._is_angular_booting = False
            self._angular_stable_start_time = None
            self._motion_timeout = timeout
            self._last_update_time = time.time()
            self._last_valid_rotate_time = None
            self._angular_original_speed = 0.0 if axis != 'z' else target_speed

            # 记录初始定位
            with self.localization_lock:
                self._initial_localization = self.Func_tool.record_initial_localization(
                    localization_available=self.localization_available,
                    latest_localization=self.latest_localization,
                    use_global=self.LOCALIZATION_USE_GLOBAL
                )

            if axis == 'z':
                self._is_angular_booting = True
                self._angular_stable_start_time = None
            else:
                self._last_valid_rotate_time = time.time()

        # 5. 启动发布定时器
        self._publish_timer, self._timer_running = self.Func_tool.manage_publish_timer(
            current_timer=self._publish_timer,
            timer_running=self._timer_running,
            pub_freq=self.PUB_FREQ,
            control_cmd_func=self._publish_control_cmd
        )

        # 6. 输出日志
        axis_name = {"x": "X轴（前后）", "y": "Y轴（左右）", "z": "Z轴（旋转）"}
        unit = {"x": "米", "y": "米", "z": "度"}
        speed_unit = {"x": "m/s", "y": "m/s", "z": "°/s"}
        logging.info(f"  🚀 开始{axis_name[axis]}运动：")
        logging.info(f"  车体目标：{target_value}{unit[axis]} | 速度：{abs(speed)}{speed_unit[axis]}")
        logging.info(f"  到位阈值：{tolerance}{unit[axis]} | 超时时间：{timeout}秒")
        logging.info(f"  定位辅助：{'启用' if self._initial_localization else '禁用'}")
        if axis == 'z':
            logging.info(
                f"  旋转优化：初始角速度={math.degrees(target_speed):.1f}°/s | 减速阈值={self.ANGULAR_DECEL_THRESHOLD}°")
        
        # TODO 对齐仿真和真机的输出
        return {
                'success': True,
                'status_code': None,
                'response': None,
                'error': None
            }

    def get_current_status(self) -> dict:
        """获取底盘当前状态
        
        Returns:
            dict: 包含运动状态、轮速、轮角、速度、定位等信息
        """
        wait_count = 0
        while not self.feedback_received and wait_count < 30 and not self._emergency_stop:
            logging.info(f"等待底盘反馈...({wait_count+1}/30)")
            time.sleep(0.1)
            wait_count += 1

        with self.state_lock:
            with self.localization_lock:
                status = {
                    "motion_axis": self._motion_axis,
                    "is_moving": self._is_moving,
                    "motion_start_time": self._motion_start_time,
                    "motion_timeout": self._motion_timeout,
                    "target_value": self._target_value,
                    "current_value": self._current_value,
                    "speed_value": self._speed_value,
                    "tolerance": self._tolerance,
                    "wheel_speeds": self.wheel_speeds.copy(),
                    "wheel_angles": {k: math.degrees(v) for k, v in self.wheel_angles.items()},
                    "linear_speed_x": self.latest_linear_x,
                    "linear_speed_y": self.latest_linear_y,
                    "angular_speed_z": math.degrees(self.latest_angular_z),
                    "feedback_received": self.feedback_received,
                    "localization_received": self.localization_received,
                    "localization_available": self.localization_available,
                    "initial_localization": self._initial_localization,
                    "latest_localization": self.latest_localization.copy() if self.localization_received else {},
                }

        logging.info("\n========== 底盘当前状态 ==========")
        logging.info(f"  运动状态：{'运动中' if status['is_moving'] else '停止'} | 运动轴：{status['motion_axis']}")
        logging.info(f"  目标值：{status['target_value']} | 当前值：{round(status['current_value'], 3)} | 阈值：{status['tolerance']}")
        if status['feedback_received']:
            logging.info(f"  轮速：左前={round(status['wheel_speeds']['left_front'],3)} | 右前={round(status['wheel_speeds']['right_front'],3)} | 后轮={round(status['wheel_speeds']['rear'],3)} m/s")
            logging.info(f"  轮角：左前={round(status['wheel_angles']['left_front'],1)}° | 右前={round(status['wheel_angles']['right_front'],1)}° | 后轮={round(status['wheel_angles']['rear'],1)}°")
            logging.info(f"  实时速度：X={round(status['linear_speed_x'],3)} | Y={round(status['linear_speed_y'],3)} m/s | Z={round(status['angular_speed_z'],1)}°/s")
        logging.info(f"  定位状态：{'有效' if status['localization_available'] else '无效'}")
        logging.info("========== 状态查询结束 ==========\n")

        return status

    def stop(self) -> None:
        """紧急停止所有运动"""
        with self.state_lock:
            self._emergency_stop = True
        self._stop_motion()

    def close(self):
        """关闭ROS连接并释放资源"""
        self.Func_tool.safe_close(self.ros_connection, 'close', "ROS连接")
        logging.info("控制器已关闭，ROS连接终止")


# 使用示例
if __name__ == '__main__':
    # 创建控制器
    wooshMove = WooshMove(ros_host='192.168.1.233', ros_port=9091)

    try:
        # TODO: 添加使用示例代码
        logging.info("控制器创建成功")
        wooshMove.get_current_status()

        # 1. X轴移动测试（前进0.2米）
        input("\n按回车开始X轴移动测试...")
        
        wooshMove.move_robot(
            axis='x',
            target_value=-0.5,
            speed=0.1,
            tolerance=0.03,
            timeout=15.0
        )
        while wooshMove._is_moving:
            time.sleep(0.1)

        time.sleep(1)
        result = wooshMove.get_current_status()
        print(result["latest_localization"])

    except KeyboardInterrupt:
        logging.info("\n用户中断程序")
    except Exception as e:
        logging.error(f"程序运行出错: {e}")
    finally:
        wooshMove.close()
        logging.info("连接已关闭")
