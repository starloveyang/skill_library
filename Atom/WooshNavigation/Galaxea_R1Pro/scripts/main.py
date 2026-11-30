#! /usr/bin/env python3
# -*- coding: utf-8 -*-

import roslibpy, threading, math, time, logging, sys, os
from typing import Optional, Dict, Any

# 导入 ConnectRos 类
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..', '..', 'Communication'))
from Connect_Ros import ConnectRos

# 导入通用工具函数
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..', 'Utils'))
from Utils import Func

class WooshNavigation:
    """三轮底盘导航控制器（支持地图坐标导航）

    特性：
    - 基于 ROS Action 的地图导航功能
    - 定位优先 + 积分兜底的定位策略
    - 统一的运动控制接口
    """
    def __init__(self, ros_host: str = "192.168.1.239", ros_port: int = 9091, ros_connect: bool = True, ros=None):
        """初始化导航控制器

        Args:
            ros_host: ROS bridge 主机地址
            ros_port: ROS bridge 端口
            ros_connect: 是否自动连接 ROS
            ros: 已有的 ROS 连接实例
        """

        # 初始化工具函数
        self.Func_tool = Func(log_level=logging.INFO, project_name='WooshNavigation')

        # 建立 ROS 连接
        self.ros_connection = ConnectRos(ros_host=ros_host, ros_port=ros_port, ros_connect=ros_connect, ros=ros)
        
        if not self.ros_connection.connect_flag:
            logging.error("ROS 连接失败")
            raise RuntimeError("ROS 连接失败，无法初始化控制器")

        # 核心状态
        self._emergency_stop = False

        # 定位状态
        self.latest_localization: Dict[str, Any] = {}  # 最新定位数据
        self.localization_received = False             # 是否获取到定位数据
        self.localization_available = False            # 定位数据是否有效
        self._initial_localization: Optional[Dict[str, Any]] = None  # 运动初始定位
        self._localization_last_update = 0.0           # 定位数据最后更新时间

        # 反馈状态
        self.wheel_speeds = {"left_front": 0.0, "right_front": 0.0, "rear": 0.0}
        self.wheel_angles = {"left_front": 0.0, "right_front": 0.0, "rear": 0.0}
        self.latest_linear_x = 0.0              # 实时X轴线速度 (m/s)
        self.latest_linear_y = 0.0              # 实时Y轴线速度 (m/s)
        self.latest_angular_z = 0.0             # 实时Z轴角速度 (rad/s)
        self.feedback_received = False          # 是否获取到底盘反馈

        # 导航状态
        self.is_navigating = False              # 是否正在执行导航任务
        self.navigation_feedback = {}           # 导航反馈数据
        self.navigation_result = None           # 导航结果数据
        self.navigation_error = None            # 导航错误信息
        self.navigation_action_client = None    # 导航Action客户端

        # 线程锁
        self.navigation_lock = threading.Lock()

        # 初始化 Topic 和 Action 客户端
        self.subscribers = {}
        self.publishers = {}

        if not self._init_topic():
            logging.error(f"⚠️  导航Action服务器连接超时: /system_manager/navi/action")
            return

        # 初始化流程
        self._unlock_brake()
        # self.Func_tool.wait_for_localization(
        #     localization_received=self.localization_received,
        #     localization_available=self.localization_available,
        #     timeout=3.0
        # )
        logging.info("✅ 底盘控制器初始化完成")

    # ========== 基础初始化方法 ==========
    def _init_topic(self):
        """初始化 ROS 发布器和 Action 客户端

        Returns:
            bool: 初始化是否成功
        """

        self.ros_connection.create_publisher(
            topic='/motion_target/brake_mode',
            message_type='std_msgs/msg/Bool'
        )

        self.ros_connection.create_publisher(
            topic='/motion_target/target_speed_chassis',
            message_type='geometry_msgs/msg/TwistStamped'
        )

        self.navigation_action_client = self.ros_connection.create_action(
            topic='/system_manager/navi/action',
            message_type='system_manager_msg/action/NavigationTask'
        )

        # 保存发布者字典副本
        self.publishers = self.ros_connection.publishers.copy()

        return True

    def _navigation_feedback_callback(self, feedback: dict):
        """导航反馈回调函数

        Args:
            feedback: 导航反馈数据
        """
        with self.navigation_lock:
            self.navigation_feedback = feedback

        # 解析并打印关键反馈信息
        try:
            if 'current_pose' in feedback:
                current_x = feedback['current_pose']['position']['x']
                current_y = feedback['current_pose']['position']['y']
                current_yaw = self.Func_tool.utils_quaternion_to_yaw(
                    feedback['current_pose']['orientation']['x'],
                    feedback['current_pose']['orientation']['y'],
                    feedback['current_pose']['orientation']['z'],
                    feedback['current_pose']['orientation']['w']
                )
                logging.info(
                    f"🔄 导航中 - 当前位置：X={current_x:.3f}m, Y={current_y:.3f}m, Yaw={math.degrees(current_yaw):.1f}°")
            elif 'status' in feedback:
                logging.info(f"🔄 导航反馈：{feedback['status']}")
        except Exception as e:
            logging.debug(f"解析导航反馈失败: {str(e)}，原始反馈: {feedback}")

    def _navigation_result_callback(self, result: dict):
        """导航结果回调函数

        Args:
            result: 导航结果数据
        """

        with self.navigation_lock:
            self.navigation_result = result
            self.is_navigating = False

        # 解析结果状态
        try:
            
            if result.get('success') == False:
                
                self.navigation_error = result.get('message', '未知错误')
                logging.error(f"❌ 导航结果：执行失败 - {self.navigation_error}")

            else:
                self.navigation_error = result.get('message', '无法获取导航信息，但是并未收到错误信息，判定成功')
                logging.warning(f"👌 导航结果：执行成功 - {self.navigation_error}")
                self.navigation_error = None

        except Exception as e:
            logging.error(f"解析导航结果失败: {str(e)}，原始结果: {result}")
            self.navigation_error = f"解析结果失败: {str(e)}"

    def _navigation_error_callback(self, error: Any):
        """导航错误回调函数

        Args:
            error: 错误信息
        """
        with self.navigation_lock:
            self.is_navigating = False
            self.navigation_error = str(error)
            logging.error(f"❌ 导航错误: {error}")

    def _unlock_brake(self):
        """解锁刹车"""
        if self._emergency_stop:
            return

        brake_msg = {"data": False}
        logging.info("🔓 开始解锁刹车...")
        for i in range(10):
            if self._emergency_stop:
                return
            publisher = self.publishers.get('/motion_target/brake_mode')
            if publisher:
                publisher.publish(brake_msg)
            time.sleep(0.05)
        logging.info("✅ 刹车解锁完成")
        
    def _cancel_navigation_task(self):
        """取消当前导航任务"""
        with self.navigation_lock:
            goal_id = self.current_navigation_goal_id
            if goal_id and self.navigation_action_client:
                try:
                    self.navigation_action_client.cancel_goal(goal_id)
                    logging.info("✅ 已取消当前导航任务")
                except Exception as e:
                    logging.error(f"❌ 取消导航任务失败：{str(e)}")
            self.is_navigating = False
            self.current_navigation_goal_id = None

    def _build_navigation_goal_msg(
        self,
        x: float,
        y: float,
        yaw: Optional[float] = None,
        z: float = 0.0,
        qx: Optional[float] = None,
        qy: Optional[float] = None,
        qz: Optional[float] = None,
        qw: Optional[float] = None,
        frame_id: str = 'map',
        target_point_type: int = 1,
    ) -> Dict[str, Any]:
        """构造导航目标消息

        Args:
            x: 目标 X 坐标 (m)
            y: 目标 Y 坐标 (m)
            yaw: 目标偏航角 (rad)，与四元数二选一
            z: 目标 Z 坐标 (m)
            qx, qy, qz, qw: 目标姿态四元数
            frame_id: 坐标系 ID
            target_point_type: 目标点类型

        Returns:
            Dict: 导航目标消息
        """
        if yaw is not None:
            logging.warning(f"当前获取的转向角yaw是{yaw}")
            qx, qy, qz, qw = self.Func_tool.utils_yaw_to_quaternion(yaw)
        else:
            qx = 0.0 if qx is None else qx
            qy = 0.0 if qy is None else qy
            qz = 0.0 if qz is None else qz
            qw = 1.0 if qw is None else qw

        return {
            "header": {
                "stamp": {"sec": 0, "nanosec": 0},
                "frame_id": frame_id
            },
            "pose": {
                "position": {"x": x, "y": y, "z": z},
                "orientation": {"x": qx, "y": qy, "z": qz, "w": qw}
            },
            "frame_id": frame_id,
            "target_point_type": target_point_type
        }

    def _send_navigation_goal(self, goal_msg: Dict[str, Any], timeout: Optional[float] = None) -> bool:
        """发送导航目标并等待完成

        Args:
            goal_msg: 导航目标消息
            timeout: 超时时间 (s)

        Returns:
            bool: 导航是否成功
        """
        # 参数处理
        timeout = timeout or 30.0

        # 状态检查
        if self._emergency_stop:
            logging.warning("⚠️ 紧急停止状态，禁止执行导航指令")
            return False
        
        with self.navigation_lock:
            if self.is_navigating:
                logging.warning("⚠️ 已有导航任务正在执行，无法启动新的导航")
                return False

            # 重置导航状态
            self.is_navigating = True
            self.navigation_feedback = {}
            self.navigation_result = None
            self.navigation_status = None
            self.navigation_error = None
            self.navigation_goal_info = goal_msg.copy()
            self.current_navigation_goal = roslibpy.Goal(goal_msg)
            self.current_navigation_goal_id = None
            self.navigation_status = 'ACCEPTED'

        try:
            logging.info("🚀 发送导航任务...")
            logging.info(f"  frame_id={goal_msg.get('frame_id')} | target_point_type={goal_msg.get('target_point_type')}")
            logging.info(f"  position={goal_msg.get('pose', {}).get('position')}")
            logging.info(f"  orientation={goal_msg.get('pose', {}).get('orientation')}")

            # send_goal 返回 goal_id,不是 goal 对象
            goal_id = self.navigation_action_client.send_goal(
                self.current_navigation_goal,
                self._navigation_result_callback,
                self._navigation_feedback_callback,
                self._navigation_error_callback,
            )

            with self.navigation_lock:
                self.current_navigation_goal_id = goal_id

            logging.info(f"\n🗺️ 开始地图导航：")
            logging.info(f"  目标坐标：{goal_msg.get('pose', {}).get('position')}")
            logging.info(f"  目标类型：{goal_msg.get('target_point_type')} | 坐标系：{goal_msg.get('frame_id')} | 超时：{timeout}秒")
            
            # 等待导航完成或超时
            start_time = time.time()
            while self.is_navigating and (time.time() - start_time) < timeout:

                if self._emergency_stop:
                    logging.error("🛑 紧急停止，取消导航任务")
                    self._cancel_navigation_task()
                    return False
                time.sleep(0.1)
            
            # 处理超时
            if self.is_navigating:
                logging.error(f"❌ 导航超时（已等待{timeout}秒），取消导航任务")
                self._cancel_navigation_task()
                return False
            
            # 检查导航结果
            if self.navigation_result and not self.navigation_error:
                logging.info("✅ 导航任务执行成功！")
                return True
            else:
                logging.warning(f"❌ 导航任务执行失败：{self.navigation_error or '未知错误'}")
                return True
                
        except Exception as e:
            logging.error(f"❌ 执行地图导航时异常: {str(e)}")
            self.is_navigating = False
            return False

    def navigate_to_map_pose(self,
        x: float,
        y: float,
        yaw: float = 0.0,
        z: float = 0.0,
        target_point_type: int = 0,
        frame_id: str = 'map',
        timeout: float = 30.0,
        qx: Optional[float] = None,
        qy: Optional[float] = None,
        qz: Optional[float] = None,
        qw: Optional[float] = None) -> bool:
        """导航到地图坐标系下的指定位置

        Args:
            x: 目标 X 坐标 (m)
            y: 目标 Y 坐标 (m)
            yaw: 目标偏航角 (°)
            z: 目标 Z 坐标 (m)
            target_point_type: 目标点类型
            frame_id: 坐标系 ID
            timeout: 超时时间 (s)
            qx, qy, qz, qw: 目标姿态四元数（与 yaw 二选一）

        Returns:
            bool: 导航是否成功
        """

        goal_msg = self._build_navigation_goal_msg(
            x=x, y=y, yaw=yaw, z=z, qx=qx, qy=qy, qz=qz, qw=qw,
            frame_id=frame_id, target_point_type=target_point_type
        )

        return self._send_navigation_goal(goal_msg, timeout=timeout)

    def get_current_status(self) -> dict:
        """获取当前底盘状态

        Returns:
            dict: 包含导航状态、紧急停止标志等信息
        """
        with self.navigation_lock:
            status = {
                # 基础状态
                "is_navigating": self.is_navigating,
                "emergency_stop": self._emergency_stop,
                # 导航状态
                "navigation_feedback": self.navigation_feedback.copy(),
                "navigation_result": self.navigation_result,
                "navigation_error": self.navigation_error
            }
        
        # 打印状态
        logging.info(f"  导航状态：{'导航中' if status['is_navigating'] else '停止'}")
        return status
    
    def stop(self):
        """主动停止所有运动和导航"""
        with self.navigation_lock:
            self._emergency_stop = True
        
        now = roslibpy.Time.now()
        
        # 停止底盘运动
        self.Func_tool.stop_motion(now_time=now, publishers=self.publishers)

    def close(self):
        """关闭 ROS 连接"""
        
        self.Func_tool.safe_close(self.ros_connection, 'close', "ROS连接")
        logging.info("控制器已关闭，ROS连接终止")

# ------------------------------ 测试函数 ------------------------------
def test_unified_chassis_control():
    """测试底盘运动和地图导航功能"""

    try:
        # 初始化控制器
        chassis = WooshNavigation(ros_host='192.168.1.233', ros_port=9091)
        time.sleep(1.5)

        # 获取初始状态
        chassis.get_current_status()

        # 1. 地图导航测试（目标坐标 X=0.2, Y=0.0）
        logging.info("\n🗺️ 开始地图导航测试（X=1.418, Y=-0.285）...")
        time.sleep(1)  # 给用户一点时间查看日志
        success = chassis.navigate_to_map_pose(
            x=3.2,
            y=-1.3,
            yaw=180.0,
            timeout=20.0
        )
        while chassis.is_navigating and not chassis._emergency_stop:
            time.sleep(0.1)
        time.sleep(1)
        logging.info(f"导航测试结果：{'成功' if success else '失败'}")
        logging.info("\n✅ 导航测试已完成")
        time.sleep(1)  # 给用户一点时间查看结果
      
        chassis.get_current_status()

    except KeyboardInterrupt:
        logging.info(" 用户中断控制程序")
        if 'chassis' in locals():
            chassis.reset_emergency_stop()
    except ConnectionError as e:
        logging.error(f"❌ 连接错误：{str(e)}")
        logging.info(" 排查建议：")
        logging.info("  1. 检查rosbridge是否运行：ros2 launch rosbridge_server rosbridge_websocket_launch.xml")
        logging.info(f"  2. 检查IP/端口是否正确：")
        logging.info("  3. 检查防火墙是否放行9091端口")
        logging.info(f"  4. 确认ROS主机可ping通：ping")
    except Exception as e:
        logging.error(f"❌ 测试过程中发生异常：{str(e)}")
    finally:
        if 'chassis' in locals():
            chassis.stop()

if __name__ == "__main__":
    test_unified_chassis_control()