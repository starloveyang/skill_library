#! /usr/bin/env python3
# -*- coding: utf-8 -*-

import logging, time, roslibpy, threading, sys, os, copy, cv2, torch
import numpy as np
from typing import Optional, List
from math import pi

# 导入通用工具函数
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..', 'Utils'))
from Utils import Func


class CordinateTransformer_martix:

    def __init__(self, camera_intrinsics: dict = None,  # 内参字典
                 
            camera_extrinsics: dict = None):

        """
        初始化坐标转换器，创建外参矩阵
        camera_intrinsics: 包含相机内参的字典，格式如下
        {
            'fx': 435.07171630859375,
            'fy': 434.4504089355469,
            'cx': 324.8095397949219,
            'cy': 242.2665557861328,
        }
        camera_extrinsics: 包含相机外参的字典
        """
        # -------------------- 1. 初始化默认相机参数（如果未传入） --------------------
        # 默认内参
        default_intrinsics = {
            "fx": 320.28,
            "fy": 320.82,
            "cx": 320.79,
            "cy": 241.47
        }

        # 校验并解析相机内参
        required_intrinsics = ["fx", "fy", "cx", "cy"]
        self.camera_intrinsics = camera_intrinsics or default_intrinsics

        if not all(k in self.camera_intrinsics for k in required_intrinsics):
            raise ValueError(f"相机内参必须包含：{required_intrinsics}")

        self.fx = self.camera_intrinsics["fx"]
        self.fy = self.camera_intrinsics["fy"]
        self.cx = self.camera_intrinsics["cx"]
        self.cy = self.camera_intrinsics["cy"]

        # 先 pop 掉固定外参，再把剩余 key 添加到最终外参字典中【camera_to_tcp, camera_to_base】
        tcp_to_base = camera_extrinsics.pop("tcp_to_base", None)
        if tcp_to_base is None:
            tcp_to_base = [0, 0, 450, 0 / 180 * pi, 60 / 180 * pi, 0 / 180 * pi]

        base_to_world = camera_extrinsics.pop("base_to_world", None)
        if base_to_world is None:
            base_to_world = [0, 0, 0, 0, 0, 0]

        self.camera_extrinsics = {
            "tcp_to_base": tcp_to_base,
            "base_to_world": base_to_world,
        }

        # 校验剩余外参，必须至少包含 camera_to_tcp 或 camera_to_base
        required_choice = {"camera_to_tcp", "camera_to_base"}
        if not (set(camera_extrinsics.keys()) & required_choice):
            raise ValueError(
                f"相机外参必须至少包含以下两个参数中的一个：{sorted(required_choice)}"
            )

        for key, value in camera_extrinsics.items():
            self.camera_extrinsics[key] = value

        self.Func_tool = Func(log_level=logging.INFO)

        logging.info(f"相机内外参已配置")
    
    def get_pose_camera_3D(self, u, v, depth):
        
        """根据像素坐标和深度值获取相机坐标系下的3D坐标,TODO: 后续可能扩展为点云函数"""
        
        if depth <= 0:
            logging.error("深度值必须大于0")
            return None
        
        # 1. 相机坐标系下的点云计算
        x_cam = (u - self.cx) * depth / self.fx
        y_cam = (v - self.cy) * depth / self.fy
        z_cam = depth
        
        return x_cam, y_cam, z_cam

    def get_pose_source_from_target(self, u, v, depth, axis: str = "tcp", target_coordinate_system: str = "base"):
        """坐标系转换"""

        if axis not in ["tcp", "base"]:
            logging.error(f"无效的坐标系位置，只支持tcp或base")
            return None

        point_camera = self.get_pose_camera_3D(u, v, depth)
        if point_camera is None:

            logging.error(f"Point_Camera is None")
            return None
        
        if axis == "tcp":
            # 2. 相机→TCP
            camera_to_tcp_matrix = self.Func_tool.pose_to_matrix(self.camera_extrinsics["camera_to_tcp"])
            points_tcp = point_camera @ camera_to_tcp_matrix[:3, :3].T + camera_to_tcp_matrix[:3, 3]

            # 3. TCP→基坐标系
            tcp_to_base_matrix = self.Func_tool.pose_to_matrix(self.camera_extrinsics["tcp_to_base"])
            points_base = points_tcp @ tcp_to_base_matrix[:3, :3].T + tcp_to_base_matrix[:3, 3]

        else:
            # 2. 相机-> 基坐标系
            camera_to_base_matrix = self.Func_tool.pose_to_matrix(self.camera_extrinsics["camera_to_base"])
            points_base = point_camera @ camera_to_tcp_matrix[:3, :3].T + camera_to_base_matrix[:3, 3]

        # 4. 基坐标系→世界坐标系变换
        base_to_world_matrix = self.Func_tool.pose_to_matrix(self.base_to_world_pose)
        points_world = points_base @ base_to_world_matrix[:3, :3].T + base_to_world_matrix[:3, 3]

        # 缓存所有坐标系的点
        generated_point = {
            "camera": point_camera,
            "base": points_base,
            "world": points_world
        }

        # 选择目标坐标系的点
        return generated_point[target_coordinate_system]


# 主函数：测试
if __name__ == "__main__":

    print("=== 相机到末端坐标转换测试（使用外参矩阵）===")

    # 自定义相机内参（按实际相机参数修改）
    CUSTOM_CAMERA_INTRINSICS = {
        "fx": 385.78,
        "fy": 385.22,
        "cx": 327.58,
        "cy": 238.69
    }
    #  自定义相机外参（按实际机械臂/相机安装位置修改）
    CUSTOM_CAMERA_EXTRINSICS = {
        "camera_to_tcp": [0, 0, 0, -90 / 180 * pi, 0 / 180 * pi, -90 / 180 * pi],
        "tcp_to_base": [150, -50, 570, 0 / 180 * pi, 40 / 180 * pi, 0 / 180 * pi],
        "base_to_world": [-1500, -1000, 0, 0, 0, 0 / 180 * pi]
    }
    
    converter = CordinateTransformer_martix(camera_extrinsics=CUSTOM_CAMERA_EXTRINSICS, camera_intrinsics=CUSTOM_CAMERA_INTRINSICS)
    
    # 2. 测试坐标对齐
    print("\n测试3: 坐标对齐")

    u, v, depth = 0.1, 0.2, 0.5
    
    # 4. 测试完整坐标转换
    print("\n测试4: 完整坐标转换")
    end_coords = converter.get_pose_source_from_target(u=u, v=v, depth=depth, axis="tcp")
    
    if end_coords is not None:
        print(f"  输出末端坐标: ({end_coords[0]:.3f}, {end_coords[1]:.3f}, {end_coords[2]:.3f}")