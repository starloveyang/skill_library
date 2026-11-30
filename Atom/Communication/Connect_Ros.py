import time
import logging
import roslibpy
from typing import Optional, Dict, Callable

class ConnectRos:
    def __init__(self, ros_host='172.130.0.100', ros_port=9091,
                ros_connect: bool = True, ros: Optional[roslibpy.Ros] = None,
                timeout: float = 5.0):
        logging.basicConfig(level=logging.INFO)

        assert not ros_connect or ros is None, "参数冲突：不能同时开启 ros_connect 并传入 ros 实例"
        assert ros_connect or ros is not None, "关闭 ros_connect 时必须传入有效 ros 实例"

        self.ros_host = ros_host
        self.ros_port = ros_port
        self.timeout = timeout

        self.client = roslibpy.Ros(host=ros_host, port=ros_port) if ros_connect else ros

        self.publishers: Dict[str, roslibpy.Topic] = {}
        self.subscribers: Dict[str, roslibpy.Topic] = {}
        self.services: Dict[str, roslibpy.Service] = {}
        self.actions: Dict[str, roslibpy.ActionClient] = {}

        self.connect_flag = self.connect()

    """ 建立ROS连接 """
    def connect(self):
        try:
            self.client.run()

            max_attempts = int(self.timeout / 0.1)
            for _ in range(max_attempts):
                if self.client.is_connected:
                    logging.info(f"ROS连接成功：{self.ros_host}:{self.ros_port}")
                    return True
                time.sleep(0.1)
            else:
                logging.error(f"ROS连接超时 {self.timeout} 秒")
                return False

        except Exception as e:
            logging.error(f"ROS连接失败：{e}")
            return False

    """ 创建发布者-topic """
    def create_publisher(self, topic: str, message_type: str) -> roslibpy.Topic:
        
        if topic in self.publishers:
            logging.warning(f"已存在话题 {topic} 的发布者")

            return 0
        
        try:
            publisher = roslibpy.Topic(self.client, topic, message_type)
            publisher.advertise()
            self.publishers[topic] = publisher
            logging.info(f"发布者创建成功: {topic}")
        except Exception as e:
            logging.error(f"发布者创建失败: {e}")
        
        return publisher

    """ 创建发布者-service客户端 """
    def create_service(self, topic: str, message_type: str) -> roslibpy.Service:
        
        if topic in self.services:
            logging.warning(f"已存在服务 {topic}")
            return 0

        try:
            service = roslibpy.Service(self.client, topic, message_type)
            self.services[topic] = service
            logging.info(f"服务创建成功: {topic}")
        except Exception as e:
            logging.error(f"服务创建失败: {e}")

        return service

    """ 创建发布者-action客户端 """
    def create_action(self, topic: str, message_type: str) -> roslibpy.ActionClient:

        if topic in self.actions:
            logging.warning(f"已存在动作 {topic}")
            return 0

        try:
            action = roslibpy.ActionClient(self.client, topic, message_type)
            self.actions[topic] = action
            logging.info(f"导航Action客户端创建成功: {topic}")
        except Exception as e:
            logging.error(f"导航Action客户端创建失败: {e}")

        return action

    """ 创建订阅者 """
    def create_subscriber(self, topic: str, message_type: str, callback: Callable[[dict], None]) -> roslibpy.Topic:
        
        # TODO 警惕时间不同步的问题出现
        if topic in self.subscribers:
            logging.warning(f"已存在名为 {topic} 的订阅者")
            return 0
        
        subscriber = roslibpy.Topic(self.client, topic, message_type)
        subscriber.subscribe(callback)
        self.subscribers[topic] = subscriber

        return subscriber

    """ 关闭ROS连接 """
    def close(self):
        self.close_all()

        try:
            if self.client and self.client.is_connected:
                self.client.terminate()
                logging.info("ROS连接已关闭")
                return True
            else:
                logging.warning("ROS连接未建立或已关闭")
                return False
            
        except Exception as e:
            logging.error(f"关闭ROS连接时发生错误：{e}")
            return False

    """ 取消所有订阅 """
    def unsubscribe_all(self):
        for subscriber in self.subscribers.values():
            try:
                subscriber.unsubscribe()
                logging.info(f"取消订阅 {subscriber.name}")
            except Exception as e:
                logging.warning(f"取消订阅时出错：{e}")

    """ 关闭所有话题 """
    def close_all(self):
        self.unsubscribe_all()
        self.publishers.clear()
        self.services.clear()
        self.actions.clear()
        self.subscribers.clear()
        logging.info("所有话题已关闭")