import time
import logging
import sys
import os
from utils_LiftControl import WooshApi  # 导入你的WebSocket API

# 导入通用工具函数

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..', '..', 'Communication'))
from Communication.Connect_Ros import ConnectRos

# 导入通用工具函数
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..', 'Utils'))
from Utils.Utils import Func

class TorsoControl:
    # 使用统一的ros连接
    def __init__(self, robot_ip="192.168.1.238", port=5480, debug=False):
        """
        初始化机器人升降控制器

        参数:
            robot_ip: 机器人IP地址
            port: WebSocket端口
            debug: 是否开启调试模式
        """
        # 使用通用日志配置
        self.Func_tool = Func(log_level=logging.INFO, project_name='TorsoControl')
        
        self.robot_ip = robot_ip
        self.port = port
        self.debug = debug
        self.robot = None  # WebSocket客户端实例

        # 尝试连接机器人
        self._connect_to_robot()

    def _connect_to_robot(self):
        """连接到机器人"""
        print(f"🔗 正在连接到机器人: ws://{self.robot_ip}:{self.port}/")
        try:
            # 1. 创建WebSocket连接
            self.robot = WooshApi(f"ws://{self.robot_ip}:{self.port}/", debug=self.debug)
            time.sleep(2)  # 等待连接稳定

            # 2. 检查连接状态（使用通用验证函数）
            if not validate_connection(self.robot, "机器人连接"):
                raise ConnectionError("无法连接到机器人")

            print("✅ 机器人连接成功")

        except Exception as e:
            print(f"❌ 连接失败: {e}")
            raise

    def _check_connection(self):
        """检查WebSocket连接状态"""
        try:
            # 尝试获取机器人信息
            info = self.robot.robot_info()

            if info:
                robot_id = info.get('robotId', '未知')
                print(f" 机器人ID: {robot_id}")
                return True
            return False
        except Exception as e:
            print(f"连接检查失败: {e}")
            return False

    def _get_basic_info(self):
        """获取机器人基本信息（可选，用于调试）"""
        print("\n 获取机器人基本信息...")

        # 获取电池信息
        battery = self.robot.robot_battery()
        if battery:
            power = battery.get('power', 0)
            print(f"🔋 电池电量: {power}%")
            if power < 20:
                print("⚠️  警告：电池电量低，建议充电")

    def control_lift(self, speed, height, execute_mode=1, action=1):
        """
        控制升降

        参数:
            speed: 升降速度
            height: 目标高度
            execute_mode: 执行模式 (默认为1)
            action: 动作类型 (默认为1)

        返回:
            bool: 命令是否成功发送
        """
        print(f"控制升降: 速度={speed}, 高度={height}")
        try:
            result = self.robot.robot_lift_control3(speed, height, execute_mode, action)
            if result:
                print(" 升降控制命令已发送")
            else:
                print(" 升降控制失败")
            return result
        except Exception as e:
            print(f"升降控制出错: {e}")
            return False

    def close(self):
        """关闭连接"""
        safe_close_connection(self.robot, 'close', "机器人WebSocket连接")
        logging.info("控制器已关闭，WebSocket连接终止")


# 使用示例
if __name__ == "__main__":
    try:

        # 1. 创建升降控制器实例
        controller = TorsoControl(
            robot_ip="192.168.1.238",
            port=5480,
            debug=False
        )

        # 2. 执行升降操作
        # 示例：以0.1的速度上升到0.4米高度
        controller.control_lift(speed=0.1, height=0.3)
        time.sleep(3)

    except KeyboardInterrupt:
        print("\n 用户中断程序")
    except ConnectionError as e:
        print(f"\n 连接错误: {e}")
    except Exception as e:
        print(f"\n 程序运行出错: {e}")
    finally:
        print("\n 程序结束")
