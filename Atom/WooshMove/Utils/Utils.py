"""
底盘控制通用工具函数库
提供日志配置、单位转换、消息构造等通用功能
"""

import logging, time, threading, math
from typing import Dict, Any

class Func:
    """底盘控制工具函数库"""

    def __init__(self, log_level=logging.INFO, project_name=None):
        self.setup_logging(log_level, project_name=project_name)
        logging.warning("*************************当前是底盘控制工具类*************************")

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

    def normalize_angle(self, angle: float) -> float:
        """
        角度归一化到 [-180, 180] 范围
        
        Args:
            angle: 输入角度 (度)
            
        Returns:
            float: 归一化后的角度
        """
        angle = angle % 360
        if angle > 180:
            angle -= 360
        elif angle < -180:
            angle += 360
        return angle

    def adjust_angular_speed(self, current_speed, original_speed, target_value, current_loc_value, decel_threshold, min_decel_speed_rad):
        """
        旋转减速控制 - 剩余角度小于阈值时降低角速度避免过冲
        
        Args:
            current_speed: 当前角速度 (rad/s)
            original_speed: 原始角速度 (rad/s)
            target_value: 目标角度 (度)
            current_loc_value: 当前位置值
            decel_threshold: 减速阈值 (度)
            min_decel_speed_rad: 最小减速角速度 (rad/s)
            
        Returns:
            float: 调整后的角速度
        """
        if current_loc_value == -999.0:
            return current_speed
        
        remaining_angle = abs(abs(target_value) - abs(current_loc_value))
        if remaining_angle < decel_threshold:
            decel_ratio = remaining_angle / decel_threshold
            decel_speed = decel_ratio * original_speed
            decel_speed = max(abs(decel_speed), min_decel_speed_rad) * (1 if current_speed > 0 else -1)
            logging.warning(f"🔄 旋转减速：剩余角度={remaining_angle:.1f}° | 新角速度={math.degrees(decel_speed):.1f}°/s")
            return decel_speed
        else:
            if abs(current_speed) < abs(original_speed * 0.95):
                return original_speed
        return current_speed

    def check_angular_boot_completion(self, latest_angular_z, target_speed, is_booting, stable_start_time, tolerance_rad, stable_duration_req):
        """
        检查Z轴旋转启动完成状态
        
        Args:
            latest_angular_z: 最新角速度 (rad/s)
            target_speed: 目标角速度 (rad/s)
            is_booting: 是否处于启动阶段
            stable_start_time: 稳定开始时间
            tolerance_rad: 角速度容差 (rad/s)
            stable_duration_req: 所需稳定时长 (s)
            
        Returns:
            tuple: (is_booting, stable_start_time, last_valid_rotate_time)
        """
        angular_error = abs(latest_angular_z - target_speed)
        if angular_error <= tolerance_rad:
            if stable_start_time is None:
                stable_start_time = time.time()
                logging.info(f"📌 Z轴旋转角速度稳定（误差{round(math.degrees(angular_error),1)}°/s），等待稳定...")
            else:
                stable_duration = time.time() - stable_start_time
                if stable_duration >= stable_duration_req:
                    is_booting = False
                    last_valid_rotate_time = time.time()
                    logging.info(f"✅ Z轴旋转启动完成（稳定{stable_duration:.2f}秒），进入稳定旋转阶段")
                    return is_booting, stable_start_time, last_valid_rotate_time
        else:
            stable_start_time = None
            logging.warning(f"Z轴旋转启动中：当前{round(math.degrees(latest_angular_z),1)}°/s | 目标{round(math.degrees(target_speed),1)}°/s")
        return is_booting, stable_start_time, None

    def check_stop_condition(self, emergency_stop, motion_start_time, motion_timeout, initial_localization, localization_available, get_loc_value_func, target_value, current_value, tolerance):
        """
        检查运动停止条件 - 定位优先+积分兜底
        
        Args:
            emergency_stop: 紧急停止标志
            motion_start_time: 运动开始时间
            motion_timeout: 超时时间 (s)
            initial_localization: 初始定位数据
            localization_available: 定位是否可用
            get_loc_value_func: 获取定位值的函数
            target_value: 目标值
            current_value: 当前值
            tolerance: 误差阈值
            
        Returns:
            bool: True-应停止, False-继续运动
        """
        if emergency_stop:
            logging.info("⚠️  紧急停止状态，强制停止")
            return True
        
        motion_elapsed = time.time() - motion_start_time
        if motion_elapsed > motion_timeout:
            logging.error(f"❌ 运动超时（已耗时{motion_elapsed:.1f}秒 > 超时{motion_timeout}秒），强制停止")
            return True
        
        # 1. 定位优先判断
        if initial_localization and localization_available:
            loc_value = get_loc_value_func()
            if loc_value != -999.0:
                error = abs(abs(loc_value) - abs(target_value))
                logging.warning(f"📏 定位模式 - 目标：{abs(target_value):.3f} | 定位值：{abs(loc_value):.3f} | 误差：{error:.3f} | 阈值：{tolerance:.3f}")

                if error <= tolerance:
                    logging.info(f"✅ 基于定位判断到位：误差{error:.3f} ≤ 阈值{tolerance}")
                    return True
                
        else:
            # 2. 积分兜底判断
            error = abs(abs(current_value) - abs(target_value))
            logging.warning(f"📏 积分模式 - 目标：{abs(target_value):.3f} | 当前：{abs(current_value):.3f} | 误差：{error:.3f} | 阈值：{tolerance:.3f}")
            if error <= tolerance:
                logging.info(f"✅ 基于积分判断到位：误差{error:.3f} ≤ 阈值{tolerance}")
                return True
        
        return False

    def record_initial_localization(self, localization_available, latest_localization, use_global):
        """
        记录运动初始定位数据
        
        Args:
            localization_available: 定位是否可用
            latest_localization: 最新定位数据
            use_global: 是否使用全局坐标系
            
        Returns:
            dict or None: 初始定位数据字典
        """
        if localization_available and latest_localization:
            pos_key = 'position_global' if use_global else 'position_local'
            ori_key = 'orientation_global' if use_global else 'orientation_local'
            initial_loc = {
                'position': latest_localization[pos_key],
                'orientation': latest_localization[ori_key]
            }
            logging.info(f"📌 记录初始定位：X={initial_loc['position']['x']:.6f}, Y={initial_loc['position']['y']:.6f}, Yaw={initial_loc['orientation']['yaw']:.1f}°")
            return initial_loc
        return None

    def stop_motion_logic(self, is_moving, publish_timer, timer_running, speed_publisher, stop_msg_func, stop_count=10, stop_interval=0.02):
        """
        停止运动的通用逻辑
        
        Args:
            is_moving: 运动状态标志
            publish_timer: 发布定时器
            timer_running: 定时器运行状态
            speed_publisher: 速度发布者
            stop_msg_func: 停止消息构造函数
            stop_count: 停止指令发布次数
            stop_interval: 发布间隔 (s)
            
        Returns:
            tuple: (is_moving, publish_timer, timer_running)
        """
        is_moving = False
        if publish_timer is not None and timer_running:
            publish_timer.cancel()
            publish_timer = None
            timer_running = False
            logging.info("⏹️ 已停止指令发布")
        
        stop_msg = stop_msg_func(0.0, 0.0, 0.0)
        for i in range(stop_count):
            speed_publisher.publish(stop_msg)
            time.sleep(stop_interval)
        
        return is_moving, publish_timer, timer_running

    def unlock_brake(self, brake_publisher, emergency_stop_flag, publish_count: int = 10, interval: float = 0.05):
        """
        解锁刹车
        
        Args:
            brake_publisher: 刹车发布者
            emergency_stop_flag: 紧急停止标志或函数
            publish_count: 发布次数
            interval: 发布间隔 (s)
        """
        if callable(emergency_stop_flag) and emergency_stop_flag():
            return
        if not callable(emergency_stop_flag) and emergency_stop_flag:
            return

        brake_msg = {"data": False}
        logging.info("🔓 开始解锁刹车...")
        for i in range(publish_count):
            brake_publisher.publish(brake_msg)
            time.sleep(interval)
        logging.info("✅ 刹车解锁完成")

    def wait_for_localization(self, check_available_func, timeout: float = 3.0):
        """
        等待定位数据就绪
        
        Args:
            check_received_func: 检查接收状态的函数
            check_available_func: 检查可用状态的函数
            timeout: 超时时间 (s)
        """
        start_time = time.time()
        wait_count = 0
        
        # 修改判断逻辑，根据check_available_func()判断是否可行，即定位模式和数据判断合并在一起 @Liuxin-2026.06.09
        while not check_available_func() and (time.time() - start_time) < timeout:
            logging.info(f"等待定位数据有效果...({wait_count + 1}/{int(timeout * 10)})")
            time.sleep(0.1)
            wait_count += 1
        
        if check_available_func():
            logging.warning("使用导航模式进行到位判断")
        
        else:
            logging.warning("⚠️  默认使用积分模式")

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

    def publish_control_cmd_logic(self, emergency_stop, is_moving, stop_condition, stop_motion_func, motion_axis, speed_value, msg_func, publisher, pub_count):
        """
        发布运动控制指令
        
        Args:
            emergency_stop: 紧急停止标志
            is_moving: 运动状态
            stop_condition: 停止条件
            stop_motion_func: 停止运动函数
            motion_axis: 运动轴 ('x'/'y'/'z')
            speed_value: 速度值
            msg_func: 消息构造函数
            publisher: ROS发布者
            pub_count: 发布计数
            
        Returns:
            tuple: (should_continue, pub_count)
        """
        if emergency_stop or not is_moving or stop_condition:
            stop_motion_func()
            return False, pub_count

        linear_x, linear_y, angular_z = 0.0, 0.0, 0.0
        if motion_axis == 'x':
            linear_x = speed_value
        elif motion_axis == 'y':
            linear_y = speed_value
        elif motion_axis == 'z':
            angular_z = speed_value

        twist_msg = msg_func(linear_x, linear_y, angular_z)
        publisher.publish(twist_msg)
        pub_count += 1
        return True, pub_count

    def get_localization_value(self, initial_localization, localization_available, latest_localization, use_global, motion_axis, target_value):
        """
        基于定位数据计算【机器人本体坐标系】运动值（修复坐标系旋转变换）
        Args:
            initial_localization: 初始定位数据
            localization_available: 定位是否可用
            latest_localization: 最新定位数据
            use_global: 是否使用全局坐标系
            motion_axis: 运动轴 ('x'/'y'/'z')
            target_value: 目标值
        Returns:
            float: 本体坐标系运动值 (x/y为距离，z为角度)，失败返回-999.0
        """
        if not initial_localization or not localization_available:
            return -999.0

        # 1. 统一坐标系读取（严格匹配use_global，杜绝混用）
        pos_key = 'position_global' if use_global else 'position_local'
        ori_key = 'orientation_global' if use_global else 'orientation_local'
        
        current_pos = latest_localization[pos_key]
        current_ori = latest_localization[ori_key]
        initial_pos = initial_localization['position']
        initial_ori = initial_localization['orientation']

        # 2. Z轴旋转（原逻辑正确，保留）
        if motion_axis == 'z':
            current_yaw = current_ori['yaw'] % 360
            initial_yaw = initial_ori['yaw'] % 360
            angle_diff = current_yaw - initial_yaw
            # 归一化到[-180, 180]
            if angle_diff > 180:
                angle_diff -= 360
            elif angle_diff < -180:
                angle_diff += 360
            return angle_diff

        # 3. X/Y轴：核心修复 → 地图坐标 → 机器人本体坐标 逆旋转变换
        if motion_axis in ['x', 'y']:
            # 读取初始航向角（机器人本体朝向，关键参数）
            yaw_deg = initial_ori['yaw']
            yaw_rad = math.radians(yaw_deg)  # 角度转弧度
            
            # 计算机器人启动后，地图坐标系的位移增量
            dX_map = current_pos['x'] - initial_pos['x']
            dY_map = current_pos['y'] - initial_pos['y']
            
            # ========== 正确公式：地图增量 → 机器人本体坐标系位移 ==========
            dx_body = dX_map * math.cos(yaw_rad) + dY_map * math.sin(yaw_rad)  # 本体X（前后）
            dy_body = -dX_map * math.sin(yaw_rad) + dY_map * math.cos(yaw_rad) # 本体Y（左右）
            
            # 适配底盘方向：和你_robot_to_slam_transform里的robot_dx=-robot_dx保持一致
            dx_body = -dx_body
            dy_body = -dy_body  # Y轴同步适配，保证方向统一
            
            # 4. 返回对应轴的本体坐标系位移
            if motion_axis == 'x':
                current_dis = dx_body
            elif motion_axis == 'y':
                current_dis = dy_body
            
            # 5. 符号修正：匹配目标值正负（保证后退/右移时计算正确）
            current_dis = abs(current_dis) if target_value >= 0 else -abs(current_dis)
            
            # 调试日志（可选，方便排查）
            # logging.debug(f"坐标系转换：地图dX={dX_map:.3f}, dY={dY_map:.3f} → 本体X={dx_body:.3f}, Y={dy_body:.3f}")
            return current_dis
        return -999.0

    def execute_publish_control_cmd(self, state_dict, config_dict, publishers, msg_func, stop_motion_func):
        """
        执行指令发布流程 - 包含停止判断、构造与发布
        
        Args:
            state_dict: 状态字典
            config_dict: 配置字典
            publishers: ROS发布者们
            msg_func: 消息构造函数
            stop_motion_func: 停止运动函数
            
        Returns:
            bool: 是否继续发布
        """
        # 1. 计算停止条件
        stop_condition = self.check_stop_condition(
            emergency_stop=state_dict['_emergency_stop'],
            motion_start_time=state_dict['_motion_start_time'],
            motion_timeout=state_dict['_motion_timeout'],
            initial_localization=state_dict['_initial_localization'],
            localization_available=state_dict['localization_available'],
            get_loc_value_func=lambda: self.get_localization_value(
                state_dict['_initial_localization'],
                state_dict['localization_available'],
                state_dict['latest_localization'],
                config_dict['LOCALIZATION_USE_GLOBAL'],
                state_dict['_motion_axis'],
                state_dict['_target_value']
            ),
            target_value=state_dict['_target_value'],
            current_value=state_dict['_current_value'],
            tolerance=state_dict['_tolerance']
        )

        # 2. 执行发布逻辑
        should_continue, new_pub_count = self.publish_control_cmd_logic(
            emergency_stop=state_dict['_emergency_stop'],
            is_moving=state_dict['_is_moving'],
            stop_condition=stop_condition,
            stop_motion_func=stop_motion_func,
            motion_axis=state_dict['_motion_axis'],
            speed_value=state_dict['_speed_value'],
            msg_func=msg_func,
            publisher=publishers['/motion_target/target_speed_chassis'],
            pub_count=state_dict['_pub_count']
        )

        state_dict['_pub_count'] = new_pub_count
        return should_continue

    def manage_publish_timer(self, current_timer, timer_running, pub_freq, control_cmd_func):
        """
        管理发布定时器 - 创建或重置
        
        Args:
            current_timer: 当前定时器
            timer_running: 定时器运行状态
            pub_freq: 发布频率 (Hz)
            control_cmd_func: 控制命令函数
            
        Returns:
            tuple: (new_timer, timer_running)
        """
        if current_timer is not None:
            current_timer.cancel()
            
        interval = 1.0 / pub_freq
        new_timer = threading.Timer(interval, control_cmd_func)
        new_timer.daemon = True
        new_timer.start()
        return new_timer, True

    def execute_stop_motion(self, state_dict, publishers, msg_func):
        """
        执行停止运动完整流程
        
        Args:
            state_dict: 状态字典
            publishers: ROS发布者们
            msg_func: 消息构造函数
        """
        is_moving, publish_timer, timer_running = self.stop_motion_logic(
            is_moving=state_dict['_is_moving'],
            publish_timer=state_dict['_publish_timer'],
            timer_running=state_dict['_timer_running'],
            speed_publisher=publishers['/motion_target/target_speed_chassis'],
            stop_msg_func=msg_func
        )
        state_dict['_is_moving'] = is_moving
        state_dict['_publish_timer'] = publish_timer
        state_dict['_timer_running'] = timer_running
