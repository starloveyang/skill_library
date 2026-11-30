#! /usr/bin/env python3
# -*- coding: utf-8 -*-

import logging, time, threading, sys, os
from typing import Dict, Optional, List, Tuple

# 导入
from math import pi

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..', '..', '..', 'Atom'))
from WooshMove.Galaxea_R1Pro.scripts.main import WooshMove

sys.modules.pop('Utils', None)

from Object_Detect_Yolo.Yolo_Seg.scripts.main import Object_Detect_Yolo_Seg

sys.modules.pop('Utils', None)

# 导入通用工具函数
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..', 'Utils'))
from Utils import Func

class SemanNav:
    """"""

    def __init__(self, ros_host: str = '192.168.1.86',
                 ros_port: int = 9091,
                 camera_intrinsics: dict = None,  # 内参字典
                 camera_extrinsics: dict = None,  # 外参字典
                 save_point_cloud: bool = False,
                 save_path: str = "point_cloud",
                 shrink_percent: float = 0.08,
                 model_path: str = None):

        # --------创建需要的实例函数----------
        self.Yolo_Seg: Object_Detect_Yolo_Seg = None
        self.WooshMove: WooshMove = None

        # ------------------创建相关实例化函数所需要的参数---------------------
        default_intrinsics = {"fx": 320.28, "fy": 320.82, "cx": 320.79, "cy": 241.47}

        self.camera_intrinsics = camera_intrinsics or default_intrinsics
        self.camera_extrinsics = camera_extrinsics
        self.shrink_percent = shrink_percent
        self.model_path = model_path
        self.save_path = save_path
        self.save_point_cloud = save_point_cloud
        self.ros_host, self.ros_port = ros_host, ros_port

        # -----------------------------定义动作延迟/等待常量------------
        self.ACTION_DELAYS = {
            'yolo_detect': 1.0,  # yolo检测能力延迟
            'chass_move': 1.0,  # 底盘相对移动延迟
        }

        # -----------------------------定义功能函数-------------------------------
        self.Func_tool = Func()
        self.Func_tool.setup_logging(log_level=logging.INFO, project_name='Seman_NaV')

        # -----------------------------定义状态变量-----------------------------------
        self.yolo_result: Optional[dict] = None
        self.reference_yolo_point: Optional[dict] = None

        # -----------------------------定义运行过程中的状态量-----------------------
        self.Sem_Nav_flag = False
        self.state_lock = threading.Lock()

        # 初始化话题和服务
        self._init_topics_and_services()

        logging.info("初始化成功")

    def _init_topics_and_services(self) -> None:
        """初始化原子技能对象"""

        # 1. 初始化底盘
        if self.WooshMove is None or not self.WooshMove.ros_connection.client.is_connected:
            self.WooshMove = WooshMove(ros_host=self.ros_host, ros_port=self.ros_port)

        # 2. 初始化yolo
        if self.Yolo_Seg is None:
  
            self.Yolo_Seg = Object_Detect_Yolo_Seg(
                camera_intrinsics=self.camera_intrinsics,
                camera_extrinsics=self.camera_extrinsics,
                shrink_percent=self.shrink_percent,
                save_path=self.save_path,
                model_path=self.model_path,
                save_point_cloud=self.save_point_cloud,
                ros_host=self.ros_host,
                ros_port=self.ros_port
            )

    def sem_nav(self, color_img_path: str, depth_img_path: str,
                        class_names: list = None,
                        conf_threshold: float = 0.75,
                        tol_x: float = 0.65,
                        tol_y: float = 0.05,
                        tol_yaw: float = 2,
                        iteration: float = 1,
                        speed: float = 0.1,
                        target_point: list or tuple = (781.25, 1.07, -296.79),
                        axis : str = "left",
                        axis_offset : float = 0.09,
                        sample_color_path: str = "/home/nvidia/EAP_v2/tool/Atom/Object_Detect_Yolo/Yolo_Seg/packages/zero_color_s_box.png",
                        sample_depth_path: str = "/home/nvidia/EAP_v2/tool/Atom/Object_Detect_Yolo/Yolo_Seg/packages/zero_depth_s_box.png",
                        sample_target_point: list or tuple = (781.25, 1.07, -296.79),
                        delta_threshold_x: float = 200,  # X轴偏移阈值，单位与点云单位保持一致
                        delta_threshold_y: float = 250,  # Y轴偏移阈值
                        delta_threshold_z: float = 200,  # Z轴偏移阈值
                        sem_flag : bool = False  # 当前是否使用语义导航模式
                        ):
        
        """语义导航，通过相对移动和yolo识别移动到抓取位置,首先检测当前是否有箱子"""

        success_move = False
        success_status = False
        self.Sem_Nav_flag = True  # 启动程序
        output = {}

        # Step1、检测当前是否有箱子
        current_result = self.Yolo_Seg.yolo_seg_with_match_target(
            color_img_path=color_img_path, 
            depth_img_path=depth_img_path, 
            class_names=class_names,
            target_point=target_point,
            conf_threshold=conf_threshold,
            delta_threshold_x = delta_threshold_x,
            delta_threshold_y = delta_threshold_y,
            delta_threshold_z = delta_threshold_z,
            device = 0
        )

        if current_result["match_result"]["success"]:
            logging.warning(f"当前位置有箱子存在")
            success_status = True
            output["object_status"] = "当前位置有箱子存在"
        else:
            logging.error(f"当前位置无箱子")
            output["object_status"] = "当前位置无箱子"

        # Step2、检测期望图像的位姿
        if sem_flag:
            logging.warning("当前正在进行yolo检测")
            
            # sample_result = self.yolo_seg_with_match_target(
            #     color_img_path=sample_color_path,
            #     depth_img_path=sample_depth_path,
            #     conf_threshold=conf_threshold,
            #     class_names=class_names,
            #     target_point=sample_target_point,
            #     device = 0,
            #     delta_threshold_x = delta_threshold_x,
            #     delta_threshold_y = delta_threshold_y,
            #     delta_threshold_z = delta_threshold_z,
            # )

            # Step1、根据当前获取的值进行语义精调
            for index in range(iteration):

                if self.Sem_Nav_flag == False:
                    logging.warning("语义导航功能已停止，退出循环")
                    break

                # final_result = self.Yolo_Seg.yolo_seg_with_target_rpy(infer_result = current_result, sample_result = sample_result)
                # best_obj = final_result["rotation_pose"]

                # if best_obj["success"]:
                #     # ========== 提取【目标3D空间坐标】(mm) ==========
                #     target_x = best_obj["target_center"][0]
                #     target_y = best_obj["target_center"][1]
                #     # ========== 提取【旋转姿态 RPY】(°) ==========
                #     yaw = best_obj["yaw_deg"]
                #     # 获取目标位姿结果
                #     current_pose = [target_x / 1000.0, target_y/ 1000.0, 0, 0, 0, yaw]
                #     time.sleep(self.ACTION_DELAYS["yolo_detect"])

                #     success, adjust_pose = self.Func_tool.check_stop(current_positions=current_pose, tolerances=[tol_x, tol_y, tol_yaw])

                #     if success:
                #         logging.warning(f"微调成功,迭代次数为{index}")
                #         success_move = True
                #         break

                #     for key, value in adjust_pose.items():
                #         logging.warning(f"需要调整: {key}: {value}")
                #         self.WooshMove.move_robot(axis=key, target_value=value, speed=10 if key == "z" else speed)
                #         while self.WooshMove._is_moving:
                #             time.sleep(0.1)

            logging.warning(f"当前微调结束")
            output["move_status"] = "当前微调成功" if success_move else "当前达到最大循环次数，微调失败"
            
            output["iteration"] = index       

        offset = axis_offset if axis == "left" else (-axis_offset if axis == "right" else 0)
        self.WooshMove.move_robot(axis=axis, target_value=offset, speed=10 if axis == "z" else speed)
        while self.WooshMove._is_moving:
            time.sleep(0.1)

        output["success_status"] = success_status
        output["success_move"] = success_move

        return output
    
    def close(self):
        """关闭连接"""
        with self.state_lock:
            self.Sem_Nav_flag = False

        self.Func_tool.safe_close(self.Yolo_Seg.CordinateTransformer_tf.ros_connection, 'close', "ROS连接")
        self.Func_tool.safe_close(self.WooshMove.ros_connection, 'close', "ROS连接")

        logging.info("控制器已关闭，ROS连接终止")


# 使用示例
if __name__ == '__main__':

    # 1. 配置核心路径参数
    MODEL_PATH = "/home/m9pro/LiuXin/Skill_Library/skill_library/Atom/Object_Detect_Yolo/Yolo_Seg/packages/yolo26l-seg.pt"
    COLOR_IMG_PATH = "/home/m9pro/wbq/output/dataset_20260512202049/color/color_0001_2026-05-12_202049_597.png"  # 彩色图路径
    DEPTH_IMG_PATH = "/home/m9pro/wbq/output/dataset_20260512202049/depth/depth_0001_2026-05-12_202049_597.png"  # 深度图路径
    SAVE_DIR = "/home/m9pro/LiuXin/Skill_Library/skill_library/Atom/Object_Detect_Yolo/Yolo_Seg/scripts/output"  # 结果保存总目录
    # 2. 自定义相机内参（按实际相机参数修改）
    CUSTOM_CAMERA_INTRINSICS = {
        "fx": 385.78,
        "fy": 385.22,
        "cx": 327.58,
        "cy": 238.69
    }

    # 3. 自定义相机外参（按实际机械臂/相机安装位置修改）
    CUSTOM_CAMERA_EXTRINSICS = {
        "camera_to_tcp": [0, 0, 0, -90 / 180 * pi, 0 / 180 * pi, -90 / 180 * pi],
        "tcp_to_base": [150, -50, 570, 0 / 180 * pi, 40 / 180 * pi, 0 / 180 * pi],
    }

    # 4. 配置掩码收缩比例，按需调整即可
    CUSTOM_MASK_SHRINK_PERCENT = 0.2  # 中度收缩，推荐值
    CUSTOM_CLASS_NAMES = ["red", "plant"]
    USE_MASK_FOR_PCD = True  # 建议开启，验证专属掩码效果
    IMAGE_SCALE = 1  # Intel相机推荐值
    CUSTOM_TARGET_COORD_SYSTEM = "base"  # 可改为 "camera" 或 "base" 或 "world"

    Controller = SemanNav(ros_host='192.168.1.233', ros_port=9091,
                          camera_intrinsics=CUSTOM_CAMERA_INTRINSICS, camera_extrinsics=CUSTOM_CAMERA_EXTRINSICS,
                          shrink_percent=CUSTOM_MASK_SHRINK_PERCENT, model_path=MODEL_PATH, save_path=SAVE_DIR,
                          save_point_cloud=USE_MASK_FOR_PCD)

    try:
        # TODO: 添加使用示例代码
        # Controller.seman_nav(color_img_path=COLOR_IMG_PATH, depth_img_path=DEPTH_IMG_PATH, 
        #                     reference_image_path=COLOR_IMG_PATH, reference_depth_path=DEPTH_IMG_PATH,
        #                     conf_threshold=0.5, class_names=CUSTOM_CLASS_NAMES, target_coordinate_system=CUSTOM_TARGET_COORD_SYSTEM,
        #                     tol_x=0.65, tol_y=0.05, tol_yaw=2, iteration=20)
        # logging.info("测试结束，正在关闭连接...")

        # TODO: 添加使用示例代码
        Controller.get_object_status(color_img_path=COLOR_IMG_PATH, depth_img_path=DEPTH_IMG_PATH,
                                     conf_threshold=0.5, class_names=CUSTOM_CLASS_NAMES, target_dict={"x": 2.7,
                                                                                                      "y": -1.3,
                                                                                                      "z": 0.161})
        logging.info("测试结束，正在关闭连接...")

    except KeyboardInterrupt:
        logging.info("\n用户中断程序")
    except Exception as e:
        logging.error(f"程序运行出错: {e}")
    finally:
        Controller.close()
        logging.info("连接已关闭")
