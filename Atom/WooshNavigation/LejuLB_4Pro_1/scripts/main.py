import time
import json
import logging
from utils_wooshNavigation import WooshApi  # 导入你的WebSocket API


class WooshNavigation:
    def __init__(self, robot_ip="192.168.1.238", port=5410, debug=False, map_name="dylan"):
        """
        初始化机器人导航器

        参数:
            robot_ip: 机器人IP地址
            port: WebSocket端口
            debug: 是否开启调试模式
            map_name: 要使用的地图名称
        """
        logging.basicConfig(level=logging.INFO)
        self.robot_ip = robot_ip
        self.port = port
        self.debug = debug
        self.current_scene = map_name  # 当前使用的地图场景
        self.current_map = map_name  # 当前使用的地图名称
        self.map_loaded = False  # 地图是否已加载
        self.robot = None  # WebSocket客户端实例

        # 尝试连接机器人
        self._connect_to_robot()

    def _connect_to_robot(self):
        """连接到机器人并加载地图"""
        logging.info(f"正在连接到机器人: ws://{self.robot_ip}:{self.port}/")
        try:
            # 1. 创建WebSocket连接
            self.robot = WooshApi(f"ws://{self.robot_ip}:{self.port}/", debug=self.debug)
            time.sleep(2)  # 等待连接稳定

            # 2. 检查连接状态
            if not self._check_connection():
                raise ConnectionError("无法连接到机器人")

            logging.info("机器人连接成功")

            # 3. 确保切换到指定地图
            if self.current_map:
                self._ensure_map_loaded(self.current_map)

            # 4. 获取机器人基本信息
            self._get_basic_info()

        except Exception as e:
            logging.error(f"连接失败: {e}")
            raise

    def _ensure_map_loaded(self, target_map_name):
        """确保地图已加载 - 检查确认版"""
        logging.info(f"切换地图: {target_map_name}")

        try:
            # 1. 发送切换地图命令
            self.robot.robot_switch_map(target_map_name, target_map_name)
            # 2. 获取当前地图名称
            scene_info = self.robot.robot_scene()
            if scene_info:
                current_map = scene_info.get('mapName', '未知')
                current_scene = scene_info.get('sceneName', '未知')
                # 3. 核对地图名称
                if current_map == target_map_name:
                    logging.info(f"地图已正确加载: {current_map}")
                    self.map_loaded = True
                    return True
                else:
                    logging.error(f"地图不匹配: 当前={current_map}, 目标={target_map_name}")
                    self.map_loaded = False
                    return False
            else:
                logging.error("无法获取当前地图信息")
                self.map_loaded = False
                return False
        except Exception as e:
            logging.error(f"地图处理失败: {e}")
            self.map_loaded = False
            return False

    def _check_connection(self):
        """检查WebSocket连接状态"""
        try:
            # 尝试获取机器人信息
            info = self.robot.robot_info()
            if info:
                robot_id = info.get('robotId', '未知')
                logging.info(f"机器人ID: {robot_id}")
                return True
            return False
        except Exception as e:
            logging.error(f"连接检查失败: {e}")
            return False

    def _get_basic_info(self):
        """获取机器人基本信息"""
        logging.info("获取机器人基本信息...")
        # 获取当前位置
        start_pose = self._get_current_position()
        logging.info(f"当前位置: {start_pose}")
        # 获取电池信息
        battery = self.robot.robot_battery()
        if battery:
            power = battery.get('power', 0)
            logging.info(f"电池电量: {power}%")
            if power < 20:
                logging.warning("警告：电池电量低，建议充电")
        # 获取机器人模式
        mode_info = self.robot.robot_mode()
        if mode_info:
            work_mode = mode_info.get('work', 0)
            ctrl_mode = mode_info.get('ctrl', 0)
            work_names = {0: "未定义", 1: "部署模式", 2: "任务模式", 3: "调度模式"}
            ctrl_names = {0: "未定义", 1: "手动模式", 2: "自动模式"}
            logging.info(f"工作模式: {work_names.get(work_mode, '未知')}")
            logging.info(f"控制模式: {ctrl_names.get(ctrl_mode, '未知')}")
            # 检查是否为任务模式，如果不是，尝试切换到任务模式
            if work_mode != 2:
                logging.warning("当前不是任务模式，尝试切换到任务模式...")
                try:
                    self.robot.robot_switch_work_mode(2)
                    time.sleep(1)
                except Exception as e:
                    logging.warning(f"模式切换失败: {e}")

    def _get_current_position(self):
        """获取当前位置"""
        pose = self.robot.robot_pose_speed()
        theta = pose['pose']['theta']
        x = pose['pose']['x']
        y = pose['pose']['y']
        return {"x": x, "y": y, "theta": theta}

    def _stop_navigation(self):
        """停止当前导航"""
        logging.info("停止导航...")
        try:
            result = self.robot.robot_action_order(4)  # 4 = 取消
            if result:
                logging.info("导航已停止")
            else:
                logging.error("停止导航失败")
            return result
        except Exception as e:
            logging.error(f"停止导航出错: {e}")
            return False

    def _pause_navigation(self):
        """暂停导航"""
        logging.info("暂停导航...")
        try:
            result = self.robot.robot_action_order(2)  # 2 = 暂停
            if result:
                logging.info("导航已暂停")
            else:
                logging.error("暂停导航失败")
            return result
        except Exception as e:
            logging.error(f"暂停导航出错: {e}")
            return False

    def _resume_navigation(self):
        """恢复导航"""
        logging.info("恢复导航...")
        try:
            result = self.robot.robot_action_order(3)  # 3 = 继续
            if result:
                logging.info("导航已恢复")
            else:
                logging.error("恢复导航失败")
            return result
        except Exception as e:
            logging.error(f"恢复导航出错: {e}")
            return False

    def _speak(self, text):
        """语音播报"""
        logging.info(f"语音播报: {text}")
        try:
            return self.robot.robot_speak(text)
        except Exception as e:
            logging.error(f"语音播报出错: {e}")
            return False

    def navigate_to(self, target_x, target_y, target_theta, timeout=60, tolerance=0.1):
        """
        导航到指定位置
        参数:
            target_x: 目标X坐标
            target_y: 目标Y坐标
            target_theta: 目标角度
            tolerance: 到达容忍距离（米）
        """
        logging.info("开始导航任务")
        logging.info(f"目标位置: x={target_x}, y={target_y}, theta={target_theta}")
        logging.info(f"使用地图: {self.current_map}")
        # 确保使用正确的地图
        if not self.map_loaded:
            logging.warning("地图可能未正确加载，尝试重新加载...")
            self.ensure_map_loaded(self.current_map)
        # 获取起始位置
        start_pose = self.robot.robot_pose_speed()
        if not start_pose:
            logging.error("无法获取起始位置")
            return False
        start_x = start_pose.get('x', 0)
        start_y = start_pose.get('y', 0)
        logging.info(f"起始位置: x={start_x:.3f}, y={start_y:.3f}")
        # 计算初始距离
        initial_distance = ((start_x - target_x) ** 2 + (start_y - target_y) ** 2) ** 0.5
        logging.info(f"初始距离目标: {initial_distance:.3f}米")
        # 检查是否已经在目标位置
        if initial_distance < tolerance:
            logging.info("机器人已经在目标位置附近")
            return True
        # 发送导航命令
        logging.info("发送导航命令...")
        self.robot.robot_go_to(target_x, target_y, target_theta)
        return True


# 使用示例
if __name__ == "__main__":
    try:
        # 1. 创建导航器实例，指定使用"dylan"地图
        navigator = WooshNavigation(
            robot_ip="192.168.1.238",
            port=5480,
            debug=False,
            map_name="dylan"  # 指定地图名称
        )
        # 2. 导航到目标位置
        # success = navigator.navigate_to(
        #     target_x=-0.34,
        #     target_y=-0.58,
        #     target_theta=2.57,
        # )
        success1 = navigator.navigate_to(
            target_x=0.57,
            target_y=-0.16,
            target_theta=1.02,
        )
        if success1:
            logging.info("导航任务完成")
            time.sleep(2)

    except KeyboardInterrupt:
        logging.info("用户中断程序")
    except ConnectionError as e:
        logging.error(f"连接错误: {e}")
    except Exception as e:
        logging.error(f"程序运行出错: {e}")
    finally:
        logging.info("程序结束")
