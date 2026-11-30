#! /usr/bin/env python3
# -*- coding: utf-8 -*-

import logging, time, roslibpy, threading, sys, os, copy, cv2, torch
import numpy as np
from typing import Optional, List
from math import pi
from tkinter import N
from pathlib import Path
from ultralytics import YOLO

# 将当前的yolo设置为语义技能，调用坐标转换工具
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..', '..', 'Coordinate_transformation'))
from Galaxea_R1Pro.scripts.main import CordinateTransformer_tf
sys.modules.pop('Utils', None)

# 导入通用工具函数
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..', 'Utils'))
from Utils import Func, PointCloudRotationMatcher

class Object_Detect_Yolo_Seg:

    """
    彩色图像与深度图像转点云的工具类
    🔥 新增功能：支持选择camera/base/world三种坐标系输出点云
    🔥 核心修复：
    1. 移除内部图像二次缩放，仅接收外部已对齐的图像
    2. 优先使用传入的掩码数组，避免文件IO导致的掩码复用/读取错误
    3. 增加掩码唯一性和有效性校验
    """

    def __init__(
            self,
            camera_intrinsics: dict = None,  # 内参字典
            camera_extrinsics: dict = None,  # 外参字典
            visualize: bool = False,
            save_point_cloud: bool = False,
            save_path: str = "point_cloud",
            shrink_percent: float = 0.08,
            model_path: str = None,
            use_dbscan=True,
            dbscan_eps=150.0,
            dbscan_min_points=60,
            denoise_neighbors=10,
            denoise_std_ratio=5.0,

            # 控制是否使用掩码生成点云
            show_img_interaction: bool = False,
            use_mask_for_pcd: bool = True,
            save_result: bool = True,
            ros_host: str = '192.168.1.233', 
            ros_port: int = 9091

    ):
        """
        类初始化：配置相机内参、外参、可视化与保存选项 + 掩码收缩比例
        """
        # -------------------- 1. 初始化默认相机参数（如果未传入） --------------------
        # 默认内参
        default_intrinsics = {
            "fx": 320.28,
            "fy": 320.82,
            "cx": 320.79,
            "cy": 241.47
        }

        self.camera_intrinsics = camera_intrinsics or default_intrinsics
        
        self.fx = self.camera_intrinsics["fx"]
        self.fy = self.camera_intrinsics["fy"]
        self.cx = self.camera_intrinsics["cx"]
        self.cy = self.camera_intrinsics["cy"]

        # 校验外参
        tcp_pose = camera_extrinsics.pop("tcp_to_base")

        self.camera_extrinsics = {
            "tcp_to_base": tcp_pose,
        }

        if "camera_to_tcp" in camera_extrinsics:
            self.camera_extrinsics["camera_to_tcp"] = camera_extrinsics.pop("camera_to_tcp")
            
        elif "camera_to_base" in camera_extrinsics:
            self.camera_extrinsics["camera_to_base"] = camera_extrinsics.pop("camera_to_base")

        self.use_dbscan = use_dbscan
        self.dbscan_eps = dbscan_eps
        self.dbscan_min_points = dbscan_min_points
        self.denoise_neighbors = denoise_neighbors
        self.denoise_std_ratio = denoise_std_ratio

        # 可视化与保存配置
        self.visualize,self.save_point_cloud, self.save_path, self.shrink_percent= visualize, save_point_cloud, save_path, shrink_percent
        # 可视化窗口相关
        self.vis, self.visualization_thread = None, None
        self.show_img_interaction, self.use_mask_for_pcd = show_img_interaction, use_mask_for_pcd
        self.save_result = save_result

        self.mask_erode_iterations = 2
        self.mask_keep_fill_ratio = 0.5
        self.mask_keep_depth_ratio = 0.5
        self.depth_relax_fill_ratio = 0.62
        self.depth_relax_solidity = 0.90
        self.depth_relax_width_stability = 0.35
        self.depth_relax_multiplier = 3.0
        self.depth_band_tolerance = 200.0
        self.model_path = model_path
        self.ros_host, self.ros_port = ros_host, ros_port

        # -------------------- 加载YOLO模型并执行推理 --------------------
        self.model = None

        # -------------------- 加载坐标转换并执行 --------------------
        self.CordinateTransformer_tf = None

        # ===================== 1. 初始化点云旋转匹配器 =====================
        self.matcher = None

        # --------------------记载通用函数类----------------------------
        self.Func_tool = Func(log_level=logging.INFO, project_name='ObjectDetectYoloSeg')
        
        self._init_topics_and_services()

    def _init_topics_and_services(self) -> None:
         # -------------------- 加载YOLO模型并执行推理 --------------------
        if self.model is None:
            self.model = YOLO(self.model_path)

        # -------------------- 加载坐标转换并执行 --------------------
        if self.CordinateTransformer_tf is None or not self.CordinateTransformer_tf.ros_connection.client.is_connected:
            self.CordinateTransformer_tf = CordinateTransformer_tf(ros_host=self.ros_host,ros_port=self.ros_port)
        
         # ===================== 1. 初始化点云旋转匹配器 =====================
        if self.matcher is None:
            self.matcher = PointCloudRotationMatcher(
                yaw_range=(-90, 90),
                search_step=2.0,
                focus_step=0.5,
                max_icp_iter=300,
                down_sample_voxel_size=0.01,
                max_points=15000,
                parallel_axis_search=False,
                dist_threshold=0.05,
                enable_roll=False,
                enable_pitch=False,
                enable_yaw=True,
                save_result=True,
                visualize=False,
                save_dir="output/rotation_result"
            )


    def _generate_point_cloud(
            self,
            color_image_aligned: np.ndarray,  # 外部已对齐的彩色图
            depth_image_aligned: np.ndarray,  # 外部已对齐的深度图
            mask: np.ndarray = None,  # 🔥 优先使用掩码数组，不再依赖mask_path
            downsample_scale: float = 1.0,
            target_coordinate_system: str = "base",  # 🔥 新增：坐标系选择参数
            save_path: str = "xxx"
    ) -> dict:
        """
        核心方法：生成点云并转换到指定坐标系
        1. 支持选择camera/base/world三种坐标系输出点云
        2. 保存所有坐标系的点云数据，方便后续分析
        """

        if color_image_aligned is None or depth_image_aligned is None:
            return {"state": "fail", "info": "对齐后的图为空", "x": None, "y": None, "z": None,
                    "x_min": 0, "y_min": 0, "z_min": 0, "x_max": 0, "y_max": 0, "z_max": 0,
                    "target_coordinate_system": target_coordinate_system,
                    "all_point_clouds": None}

        # 标记当前处理模式
        processing_mode = "带掩码区域" if mask is not None else "完整图像"

        try:

            # 复制对齐后的图像，避免修改原始数据
            color_img = color_image_aligned.copy()
            depth_img = depth_image_aligned.copy()

            # 应用专属掩码（如果有）
            if mask is not None:

                refined_mask = self.Func_tool.refine_mask_by_depth(depth_img=depth_img, mask=mask,
                             mask_erode_iterations=self.mask_erode_iterations, depth_band_tolerance=self.depth_band_tolerance, 
                             mask_keep_fill_ratio=self.mask_keep_fill_ratio, mask_keep_depth_ratio=self.mask_keep_depth_ratio,
                             depth_relax_fill_ratio=self.depth_relax_fill_ratio, depth_relax_solidity=self.depth_relax_solidity,
                             depth_relax_width_stability=self.depth_relax_width_stability, depth_relax_multiplier=self.depth_relax_multiplier)

                if refined_mask.shape[:2] != color_img.shape[:2]:
                    refined_mask = cv2.resize(refined_mask, (color_img.shape[1], color_img.shape[0]), interpolation=cv2.INTER_NEAREST)
                color_img = color_img * np.stack([refined_mask] * 3, axis=-1)
                depth_img = depth_img * refined_mask

            # 仅做下采样（可选）
            color_down, depth_down = self.Func_tool.downsample_image(
                color_img, depth_img, scale_percent=downsample_scale
            )

            # 内参仅乘下采样比例
            scale = downsample_scale
            fx_f = self.fx * scale
            fy_f = self.fy * scale
            cx_f = self.cx * scale
            cy_f = self.cy * scale

            # 过滤无效深度值
            valid_mask = depth_down > 0

            if not np.any(valid_mask):
                return {"state": "fail", "info": f"{processing_mode}图像无有效深度数据",
                        "x": None, "y": None, "z": None,
                        "x_min": 0, "y_min": 0, "z_min": 0, "x_max": 0, "y_max": 0, "z_max": 0,
                        "target_coordinate_system": target_coordinate_system,
                        "all_point_clouds": None}

            valid_depth = depth_down[valid_mask]
            valid_color = color_down[valid_mask]
            coords = np.where(valid_mask)
            v, u = coords[0], coords[1]

            # 1. 相机坐标系下的点云计算
            x_cam = (u - cx_f) * valid_depth / fx_f
            y_cam = (v - cy_f) * valid_depth / fy_f
            z_cam = valid_depth
            points_camera = np.stack((x_cam, y_cam, z_cam), axis=1)

            # 2. 相机→基坐标系变换
            if "camera_to_tcp" in self.camera_extrinsics:
                logging.warning("当前使用camera_to_tcp")

                # 2. 相机→TCP→基坐标系变换
                camera_to_tcp_matrix = self.Func_tool.pose_to_matrix(self.camera_extrinsics["camera_to_tcp"])
                points_tcp = points_camera @ camera_to_tcp_matrix[:3, :3].T + camera_to_tcp_matrix[:3, 3]

                tcp_to_base_matrix = self.Func_tool.pose_to_matrix(self.camera_extrinsics["tcp_to_base"])
                points_base = points_tcp @ tcp_to_base_matrix[:3, :3].T + tcp_to_base_matrix[:3, 3]
            
            else:
                logging.warning("当前使用camera_to_base")
                camera_to_base_matrix = self.Func_tool.pose_to_matrix(self.camera_extrinsics["camera_to_base"])
                points_base = points_tcp @ camera_to_base_matrix[:3, :3].T + camera_to_base_matrix[:3, 3]

            # 3. 基坐标系→世界坐标系变换
            # base_to_world_matrix = self.Func_tool.pose_to_matrix(self.camera_extrinsics["base_to_world"])
            # points_world = points_base @ base_to_world_matrix[:3, :3].T + base_to_world_matrix[:3, 3]

            # 缓存所有坐标系的点云
            generated_point_clouds = {
                "camera": points_camera,
                "base": points_base,
            }

            # 选择目标坐标系的点云
            target_points = generated_point_clouds[target_coordinate_system]
            target_points, valid_color = self.Func_tool.remove_outliers(target_points, valid_color, self.denoise_neighbors, self.denoise_std_ratio,
                                                        use_dbscan=self.use_dbscan, dbscan_eps=self.dbscan_eps,dbscan_min_points=self.dbscan_min_points)

            x_min, y_min, z_min = np.min(target_points, axis=0)
            x_max, y_max, z_max = np.max(target_points, axis=0)
            center = np.array([(x_min + x_max) / 2.0, (y_min + y_max) / 2.0, (z_min + z_max) / 2.0])

            if self.save_point_cloud:
                os.makedirs(os.path.dirname(save_path), exist_ok=True)
                save_path_with_coord = save_path.replace(".npy", f"_{target_coordinate_system}.npy")
                np.save(save_path_with_coord, target_points)
                print(f"{target_coordinate_system}坐标系点云已保存至: {save_path_with_coord}")

            return {
                "state": "success",
                "info": f"point cloud generated: {len(target_points)} points",
                "x": center[0],
                "y": center[1],
                "z": center[2],
                "x_min": x_min,
                "y_min": y_min,
                "z_min": z_min,
                "x_max": x_max,
                "y_max": y_max,
                "z_max": z_max,
                "point_count": len(target_points),
                "point_cloud": target_points,
            }

        except Exception as e:

            return {"state": "fail", "info": f"Point cloud generation failed", "point_cloud": None}

    def generate_point_clouds(self, target_coordinate_system, infer_result, color_img_aligned, depth_img_aligned,
                              use_mask_for_pcd, pcd_downsample_scale):

        # -------------------- 为每个检测到的物体生成点云（传递专属掩码数组+指定坐标系） --------------------
        for obj_idx, obj in enumerate(infer_result["objects"]):
            if use_mask_for_pcd:
                current_mask = obj.get("mask")
                pcd_mode_tag = f"使用专属掩码（目标{obj_idx + 1}）生成局部点云"
                file_mode_tag = f"with_mask_obj{obj_idx + 1}"

            else:
                current_mask = None
                pcd_mode_tag = f"不使用掩码（目标{obj_idx + 1}），生成全局点云"
                file_mode_tag = f"no_mask_obj{obj_idx + 1}"

            print(f"\n=== 处理目标 {obj_idx + 1}：{obj['class_name']} (ID:{obj['class_id']}) - {pcd_mode_tag} ===")
            print(f"  目标坐标系：{target_coordinate_system}")

            pcd_save_path = os.path.join(self.save_path, "point_clouds",
                                         f"obj{obj_idx + 1}_{obj['class_name']}_id{obj['class_id']}_{file_mode_tag}_{target_coordinate_system}.npy")
            os.makedirs(os.path.dirname(pcd_save_path), exist_ok=True)

            pcd_result = self._generate_point_cloud(
                color_image_aligned=color_img_aligned,
                depth_image_aligned=depth_img_aligned,
                mask=current_mask,
                downsample_scale=pcd_downsample_scale,
                target_coordinate_system=target_coordinate_system,
                save_path=pcd_save_path
            )

            obj["point_cloud_info"] = pcd_result

            if pcd_result["state"] == "success":
                print(
                    f"  空间中心点（{target_coordinate_system}坐标系）：({pcd_result['x']:.2f}, {pcd_result['y']:.2f}, {pcd_result['z']:.2f}) mm")
            else:
                print(f"  点云生成失败：{pcd_result['info']}")

        if self.visualization_thread:
            self.visualization_thread.join(timeout=5.0)

        return infer_result

    def yolo_seg_with_point_cloud(
        self,
        color_img_path: str,
        depth_img_path: str = None,

        # YOLO相关参数
        conf_threshold: float = 0.5,
        iou_threshold: float = None,
        imgsz: tuple = None,
        device: int = 0,

        # 核心功能：外部传入YOLO类别标签，支持列表/字典格式
        class_names: list = None,

        # 点云相关配置
        pcd_downsample_scale: float = 1.0,

        # 图像放缩比例（控制彩色/深度图对齐）
        image_scale: float = 0.765,

        # 运行模式：det / seg / seg_with_pcd
        mode: str = "seg_with_pcd",

        # 坐标系选择参数
        target_coordinate_system: str = "base",
) -> dict:
        """
        整合YOLO分割与点云生成的核心函数
        🔥 新增功能：支持选择camera/base/world三种坐标系输出点云
        🔥 新增模式：det / seg / seg_with_pcd
        """
        valid_modes = ["seg", "seg_with_pcd"]
        
        if mode not in valid_modes:
            logging.error(f"无效的mode：{mode}，仅支持{valid_modes}")
            return {     
            "objects": [],
            "class_names": yolo_class_names,
            "use_mask_for_pcd": self.use_mask_for_pcd,
            "image_scale": image_scale,
            "target_coordinate_system": target_coordinate_system,
            "mode": mode
            }
            
        is_pcd = mode == "seg_with_pcd"

        # -------------------- 处理YOLO类别标签，自动兼容+容错 --------------------
        default_class_names = ['part1', 'part2', 'plant']
        yolo_class_names = class_names or default_class_names

        # 对传入的类别名进行格式处理和合法性校验
        if isinstance(yolo_class_names, dict):
            # 如果传入字典 {0:'cat',1:'dog'}，自动转为有序列表，适配cls_id索引
            max_cls_id = max(yolo_class_names.keys()) if yolo_class_names else 0
            temp_class_list = [f"unknown_class_{i}" for i in range(max_cls_id + 1)]
            for cls_id, cls_name in yolo_class_names.items():
                if isinstance(cls_id, int) and cls_id >= 0:
                    temp_class_list[cls_id] = cls_name
            yolo_class_names = temp_class_list

        elif not isinstance(yolo_class_names, list):
            # 既不是列表也不是字典，强制使用默认值
            logging.error(f"class_names仅支持列表/字典格式，当前传入：{type(yolo_class_names)}")
            return {     
                "objects": [],
                "class_names": yolo_class_names,
                "use_mask_for_pcd": self.use_mask_for_pcd,
                "image_scale": image_scale,
                "target_coordinate_system": target_coordinate_system,
                "mode": mode
                }

        # -------------------- 处理YOLO模型初始化的内容 --------------------
        curr_conf = conf_threshold if conf_threshold is not None else 0.5
        curr_iou = iou_threshold if iou_threshold is not None else 0.7
        curr_imgsz = imgsz if imgsz is not None else (640, 640)
        # 自动检测CUDA可用性,无GPU时使用CPU
        curr_device = device or ("cuda" if torch.cuda.is_available() else "cpu")

        # -------------------- 读取彩色图和深度图 --------------------
        color_img = self.Func_tool.read_image_safely(color_img_path, is_depth=False)
        depth_img = self.Func_tool.read_image_safely(depth_img_path, is_depth=True)
        if color_img is None:
            logging.error(f"无法读取彩色图片：{color_img_path}")
            return {     
            "objects": [],
            "class_names": yolo_class_names,
            "use_mask_for_pcd": self.use_mask_for_pcd,
            "image_scale": image_scale,
            "target_coordinate_system": target_coordinate_system,
            "mode": mode
            }

        color_img_aligned, depth_img_aligned = self.Func_tool.process_images(color_img, depth_img, color_scale=image_scale)

        h_aligned, w_aligned = color_img_aligned.shape[:2]
        logging.warning(f"图像对齐完成：彩色图尺寸{color_img_aligned.shape}，深度图尺寸{depth_img_aligned.shape}")

        # -------------------- 显示带鼠标交互的图像（可选，使用新的叠加显示函数） --------------------
        if self.show_img_interaction:
            print("\n--- 显示彩色-深度叠加图像 ---")
            self.Func_tool.show_overlay_image(color_img_aligned, depth_img_aligned, alpha=0.5)

        # -------------------- YOLO推理（使用对齐后的彩色图）以及后续的结果排序 --------------------
        model_kwargs = {
            "conf": curr_conf,
            "device": curr_device,
            "verbose": False,
            "imgsz":curr_imgsz,
            "iou": curr_iou
        }
        results = self.model(color_img_aligned, **model_kwargs)[0]
        
        # -------------------- 解析YOLO结果并执行排序（确保掩码与框一一对应） --------------------
        infer_result = {
            "img_shape": color_img_aligned.shape,
            "num_objects": len(results.boxes) if results.boxes is not None else 0,
            "objects": [],
            "camera_intrinsics": self.camera_intrinsics,
            "camera_extrinsics": self.camera_extrinsics,
            "mask_shrink_percent": self.shrink_percent,
            "class_names": yolo_class_names,
            "use_mask_for_pcd": self.use_mask_for_pcd,
            "image_scale": image_scale,
            "target_coordinate_system": target_coordinate_system,
            "mode": mode,
            "pt_config": {
                "imgsz": curr_imgsz,
                "device": curr_device,
                "conf_threshold": curr_conf,
                "iou_threshold": curr_iou,
            },
        }

        if results.masks is None or results.boxes is None:
            print("\n--- 未检测到目标 ---")
            return infer_result
        
        print("\n--- 检测到目标 ---")

        temp_objects = self.Func_tool.parse_yolo_results(results, yolo_class_names, w_aligned, h_aligned)

        if not temp_objects:
            return infer_result

        infer_result["objects"] = temp_objects

        # -------------------- 4. 保存YOLO可视化结果（可选） --------------------
        if self.save_result:
            self.Func_tool.save_inference_results(color_img_path = color_img_path, infer_result = infer_result, save_dir = self.save_path, color_img_aligned = color_img_aligned)

        # -------------------- 5. 点云生成（可选） --------------------

        if is_pcd:
            valid_coordinate_systems = ["camera", "base", "world"]
            if target_coordinate_system not in valid_coordinate_systems:
                logging.error(f"无效的目标坐标系：{target_coordinate_system}，仅支持{valid_coordinate_systems}")
                return {     
                    "objects": [],
                    "class_names": yolo_class_names,
                    "use_mask_for_pcd": self.use_mask_for_pcd,
                    "image_scale": image_scale,
                    "target_coordinate_system": target_coordinate_system,
                    "mode": mode
                    }
            # ------------------6. 拿取当前的实时base和world的坐标-----
            # self.camera_extrinsics["base_to_world"] = self.CordinateTransformer_tf.get_pose_robot_from_world(source_frame = "body",
            #                                                                                                  target_frame = "map")
            
            infer_result =self.generate_point_clouds(target_coordinate_system, infer_result, color_img_aligned, depth_img_aligned, self.use_mask_for_pcd, pcd_downsample_scale)

        return infer_result

    def yolo_detect(
        self,
        color_img_path: str,
        depth_img_path: str,

        # YOLO相关参数
        conf_threshold: float = 0.5,
        iou_threshold: float = None,
        imgsz: tuple = None,
        device: int = 0,

        # 核心功能：外部传入YOLO类别标签，支持列表/字典格式
        class_names: list  = None,

        # 图像放缩比例（控制彩色/深度图对齐）
        image_scale: float = 0.765
) -> dict:

        """仅执行YOLO分割/检测，不生成点云。"""
        return self.yolo_seg_with_point_cloud(
            color_img_path=color_img_path,
            depth_img_path=depth_img_path,
            conf_threshold=conf_threshold,
            class_names=class_names,
            image_scale=image_scale,
            mode="seg",
            iou_threshold = iou_threshold,
            imgsz=imgsz,
            device=device
        )

    def yolo_seg_with_match_target(
            self,
            color_img_path: str = None,
            depth_img_path: str = None,
            conf_threshold: float = 0.5,
            iou_threshold: float = None,
            imgsz: tuple = None,
            device: int = 0,
            class_names: list = None,
            image_scale: float = 1,
            target_point: list or tuple or np.ndarray = None,
            delta_threshold_x: float = 200,  # X轴偏移阈值，单位与点云单位保持一致
            delta_threshold_y: float = 250,  # Y轴偏移阈值
            delta_threshold_z: float = 200,  # Z轴偏移阈值
    ) -> dict:
        """
        【结构完全统一版】3D匹配结果注入标准infer_result
        match_result 包含完整的目标物体全部检测信息
        匹配规则：计算目标点与物体中心点的 delta_x, delta_y, delta_z
        只有 三个轴的绝对偏移 全部 ≤ 对应阈值，才判定匹配成功
        """
        # 自动执行检测
        infer_result = self.yolo_seg_with_point_cloud(
            color_img_path=color_img_path,
            depth_img_path=depth_img_path,
            conf_threshold=conf_threshold,
            iou_threshold=iou_threshold,
            imgsz=imgsz,
            device=device,
            class_names=class_names,
            image_scale=image_scale,
        )
        objects = infer_result.get("objects", [])
        used_coordinate = infer_result.get("target_coordinate_system", "world")

        if len(objects) == 0:
            logging.error(f"当前未检测到物体")
            match_result = {
                "success": False,
                "message": "未检测到物体",
            }
            infer_result["match_result"] = match_result
            return infer_result

        # 目标点格式校验
        if target_point is not None:
            target_point = np.array(target_point, dtype=np.float32)
            # map2body转换坐标的路线需要修改（map-odom-body）

            base_to_world_dict = self.CordinateTransformer_tf.get_transformer_martix( source_frame='map', target_frame='body')
            base_to_world_martix = self.Func_tool.pose_to_matrix([
                base_to_world_dict["x"], base_to_world_dict["y"], base_to_world_dict["z"],
                base_to_world_dict["roll"], base_to_world_dict["pitch"], base_to_world_dict["yaw"]
            ])
            torso_to_body_dict = self.CordinateTransformer_tf.get_transformer_martix(source_frame = 'torso_link4', target_frame = 'base_link')
            points_world = (target_point @ base_to_world_martix[:3, :3].T + base_to_world_martix[:3, 3]) * 1000.0
            points_world[2] = (target_point[2] - torso_to_body_dict["z"]) * 1000

        logging.warning(f"初始点和经过坐标系转换后的点分别是{target_point}, {points_world}")

        # ===================== 3D匹配核心：计算三轴偏移 =====================
        valid_objects = []

        for idx, obj in enumerate(objects):

            pcd_info = obj["point_cloud_info"]

            # 计算三个方向的绝对偏移量
            delta_x = abs(pcd_info["x"] - points_world[0])
            delta_y = abs(pcd_info["y"] - points_world[1])
            delta_z = abs(pcd_info["z"] - points_world[2])
            dist = np.linalg.norm([delta_x, delta_y, delta_z])
            valid_objects.append((idx, obj, dist, delta_x, delta_y, delta_z))

        # 仍然按空间距离排序（找最近的那个，再做阈值判断）
        valid_objects.sort(key=lambda x: x[2])

        # ===================== 构建匹配结果 =====================
        match_result = {
            "success": False,
            "message": "",
            "target_point": target_point.tolist() if target_point is not None else None,
            "coordinate_system": used_coordinate,
            "min_distance": None,
            "delta_x": None,  # 最终最佳匹配的X偏移
            "delta_y": None,  # 最终最佳匹配的Y偏移
            "delta_z": None,  # 最终最佳匹配的Z偏移
            "delta_threshold_x": delta_threshold_x,
            "delta_threshold_y": delta_threshold_y,
            "delta_threshold_z": delta_threshold_z,
            "best_match_index": -1,
            "best_object": None,
            "all_distances": []
        }

        if valid_objects:

            best_idx, best_obj, min_dist, dx, dy, dz = valid_objects[0]

            # ===================== 三轴阈值判断核心逻辑 =====================
            if (dx <= delta_threshold_x and dy <= delta_threshold_y and dz <= delta_threshold_z):
                # 三个方向都在阈值内 → 匹配成功
                logging.warning("匹配成功")
                match_result.update({
                    "success": True,
                    "message": f"三轴匹配成功 | dx={dx:.4f} dy={dy:.4f} dz={dz:.4f}",
                    "min_distance": round(float(min_dist), 4),
                    "delta_x": round(float(dx), 4),
                    "delta_y": round(float(dy), 4),
                    "delta_z": round(float(dz), 4),
                    "best_match_index": best_idx,
                    "best_object": best_obj,
                    "all_distances": [round(float(d), 4) for _, _, d, _, _, _ in valid_objects]
                })

            else:
                logging.warning(f"匹配失败, x,y,z分别是{dx}, {dy}, {dz}")
                # 任意一个方向超阈值 → 匹配失败
                match_result.update({
                    "success": False,
                    "message": f"三轴匹配失败 | dx={dx:.4f} dy={dy:.4f} dz={dz:.4f} 超出阈值限制",
                    "min_distance": round(float(min_dist), 4),
                    "delta_x": round(float(dx), 4),
                    "delta_y": round(float(dy), 4),
                    "delta_z": round(float(dz), 4),
                    "best_match_index": -1,
                    "best_object": None,
                    "all_distances": [round(float(d), 4) for _, _, d, _, _, _ in valid_objects]
                })

        else:
            match_result["message"] = "未检测到有效3D物体" if len(objects) else "未检测到任何物体"

        # 注入标准结构
        infer_result["match_result"] = match_result
        return infer_result

    def yolo_seg_with_target_rpy(
            self,
            color_img_path: str = None,
            depth_img_path: str = None,
            conf_threshold: float = 0.75,
            iou_threshold: float = None,
            imgsz: tuple = None,
            device: int = 0,
            class_names: list = None,
            image_scale: float = 1,
            infer_result: dict = None,
            sample_result: dict = None,
            target_point: list or tuple or np.ndarray = None,
            sample_color_path: str = "/home/nvidia/EAP_v2/tool/Atom/Object_Detect_Yolo/Yolo_Seg/packages/zero_color_s_box.png",
            sample_depth_path: str = "/home/nvidia/EAP_v2/tool/Atom/Object_Detect_Yolo/Yolo_Seg/packages/zero_depth_s_box.png",
            sample_target_point: list or tuple = (781.25, 1.07, -296.79)
    ) -> dict:
        """
        【最终稳定版】
        1. 调用匹配函数获取目标点最近的原始物体
        2. 提取匹配后的物体点云
        3. 与参照图点云做旋转匹配，计算RPY角
        4. 将旋转信息注入原始识别结果
        输出：包含检测、点云、3D位置、旋转角的完整结果
        """
        # ===================== 推理参照图 → 获取【标准姿态点云】 =====================
        logging.warning("\n==================== 【步骤1】参照图推理 + 目标匹配 ====================")
        if sample_result is None or len(sample_result.get("objects", [])) == 0:
            sample_result = self.yolo_seg_with_match_target(
                color_img_path=sample_color_path,
                depth_img_path=sample_depth_path,
                conf_threshold=conf_threshold,
                iou_threshold=iou_threshold,
                imgsz=imgsz,
                device=device,
                class_names=class_names,
                image_scale=image_scale,
                target_point=sample_target_point
            )

        # ===================== 推理当前图 → 获取【待匹配目标原始物体】 =====================
        logging.warning("\n==================== 【步骤2】当前图推理 + 目标匹配 ====================")
        if infer_result is None or len(infer_result.get("objects", [])) == 0:
            infer_result = self.yolo_seg_with_match_target(
                color_img_path=color_img_path,
                depth_img_path=depth_img_path,
                conf_threshold=conf_threshold,
                iou_threshold=iou_threshold,
                imgsz=imgsz,
                device=device,
                class_names=class_names,
                image_scale=image_scale,
                target_point=target_point
            )

        sample_match = sample_result["match_result"]
        current_match = infer_result["match_result"]

        if not sample_match["success"] and not current_match["success"]:
            logging.error(f"目标匹配失败：{sample_match['message']}")
            # ===================== 5. 将旋转结果注入原始识别结果 =====================
            rotation_pose = {
                "success": False,
                "message": "姿态匹配失败"
            }

        else:
            logging.warning(f"x,y,z匹配成功")

            # 【关键】获取参照图中匹配成功的原始物体 + 原始点云
            ref_object = sample_match["best_object"]
            ref_pcd = ref_object["point_cloud_info"]["point_cloud"]
            ref_center = np.array([
                ref_object["point_cloud_info"]["x"],
                ref_object["point_cloud_info"]["y"],
                ref_object["point_cloud_info"]["z"]
            ])
            ref_pcd_centered = ref_pcd - ref_center  # 中心化用于旋转匹配
        
            # 【核心】获取当前图匹配成功的原始物体（100%原始检测+点云数据）
            target_object = current_match["best_object"]
            target_idx = current_match["best_match_index"]
            tar_pcd = target_object["point_cloud_info"]["point_cloud"]
            tar_center = np.array([
                target_object["point_cloud_info"]["x"],
                target_object["point_cloud_info"]["y"],
                target_object["point_cloud_info"]["z"]
            ])
            tar_pcd_centered = tar_pcd - tar_center

            # ===================== 4. 旋转匹配计算RPY姿态角 =====================
            logging.warning("\n==================== 【步骤3】点云旋转姿态匹配 ====================")
            self.matcher.load_clouds(ref_cloud_mm=ref_pcd_centered, target_cloud_mm=tar_pcd_centered)
            rotation_result = self.matcher.estimate_pose()

            # 读取欧拉角
            roll = rotation_result["roll_angle"]
            pitch = rotation_result["pitch_angle"]
            yaw = rotation_result["yaw_angle"]
            best_angle = rotation_result["best_angle"]
            shape_similarity = rotation_result["best_rmse"]

            # 匹配判定
            match_success = shape_similarity > 0.02

            logging.warning(f"   外形相似度：{shape_similarity:.1%}")
            logging.warning(f"   旋转角 Yaw={yaw:.2f}° Roll={roll:.2f}° Pitch={pitch:.2f}°")

            # ===================== 5. 将旋转结果注入原始识别结果 =====================
            rotation_pose = {
                "success": match_success,
                "match_score": float(shape_similarity),
                "best_angle_deg": round(float(best_angle), 2),
                "roll_deg": round(float(roll), 2),
                "pitch_deg": round(float(pitch), 2),
                "yaw_deg": round(float(yaw), 2),
                "reference_center": ref_center.tolist(),
                "target_center": tar_center.tolist(),
                "message": "姿态匹配成功" if match_success else "姿态匹配失败"
            }

        # 注入总结果 + 目标物体原始数据
        infer_result["rotation_pose"] = rotation_pose
        infer_result["objects"][target_idx]["rotation_pose"] = rotation_pose
        return infer_result

# ====================== 测试主函数（新增坐标系选择配置） ======================
if __name__ == "__main__":

    # 1. 配置核心路径参数
    # MODEL_PATH = "/home/m9pro/LiuXin/Skill_Library/skill_library/Atom/Object_Detect_Yolo/Yolo_Seg/packages/yolo26l-seg.pt"
    # COLOR_IMG_PATH = "/home/m9pro/wbq/output/dataset_20260512202049/color/color_0001_2026-05-12_202049_597.png"  # 彩色图路径
    # DEPTH_IMG_PATH = "/home/m9pro/wbq/output/dataset_20260512202049/depth/depth_0001_2026-05-12_202049_597.png"  # 深度图路径
    # SAVE_DIR = "/home/m9pro/LiuXin/Skill_Library/skill_library/Atom/Object_Detect_Yolo/Yolo_Seg/scripts/output"  # 结果保存总目录
    MODEL_PATH = "../packages/yolo11x-seg_for_WAIC_0517.pt"
    COLOR_IMG_PATH = "../packages/test_color.png"  # 彩色图路径
    DEPTH_IMG_PATH = "../packages/test_depth.png"  # 深度图路径
    SAVE_DIR = "output"  # 结果保存总目录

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
        "tcp_to_base": [150, -50, 570, 0 / 180 * pi, 40 / 180 * pi, 0 / 180 * pi]
    }

    # 4. 配置掩码收缩比例，按需调整即可
    CUSTOM_MASK_SHRINK_PERCENT = 0.2  # 中度收缩，推荐值
    CUSTOM_CLASS_NAMES = ["red", "plant"]
    USE_MASK_FOR_PCD = True  # 建议开启，验证专属掩码效果
    IMAGE_SCALE = 1   # Intel相机推荐值
    CUSTOM_TARGET_COORD_SYSTEM = "base"  # 可改为 "camera" 或 "base" 或 "world"

    pcd_generator = Object_Detect_Yolo_Seg(camera_intrinsics=CUSTOM_CAMERA_INTRINSICS, camera_extrinsics=CUSTOM_CAMERA_EXTRINSICS,
                                        shrink_percent=CUSTOM_MASK_SHRINK_PERCENT,
                                        save_point_cloud=True, model_path=MODEL_PATH, save_path=SAVE_DIR)

    # # 5. 执行整合推理
    # final_result = pcd_generator.yolo_seg_with_point_cloud(
    #     color_img_path=COLOR_IMG_PATH,
    #     depth_img_path=DEPTH_IMG_PATH,
    #     conf_threshold=0.5,
    #     class_names=CUSTOM_CLASS_NAMES,
    #     image_scale=IMAGE_SCALE,
    # )

    # 7.增加目标点坐标输入target_point，用于在识别后与识别结果列表中的结果匹配获取最接近目标点的结果，实现检索功能。
    final_result = pcd_generator.yolo_seg_with_match_target(
        color_img_path=COLOR_IMG_PATH,
        depth_img_path=DEPTH_IMG_PATH,
        conf_threshold=0.5,
        class_names=CUSTOM_CLASS_NAMES,
        image_scale=IMAGE_SCALE,
        target_point=(2.7, -1.3, 0.161)
    )
    match = final_result["match_result"]
    print(match)
    if match["success"]:
        # 目标点存在目标 → 可以抓取/操作
        best_obj = match["best_object"]
        print("类别名称：", best_obj["class_name"])
        print("置信度：", best_obj["confidence"])
        print("图像中的定位框：", best_obj["box_xyxy"])
        print("3D空间中的坐标x：", best_obj["point_cloud_info"]["x"])
        print("3D空间中的坐标y：", best_obj["point_cloud_info"]["y"])
        print("3D空间中的坐标z：", best_obj["point_cloud_info"]["z"])
    else:
        # 目标点没有目标 → 跳过/报错
        print("目标位置无物体")

    # 8.增加姿态识别功能。
    final_result = pcd_generator.yolo_seg_with_target_rpy(
        color_img_path=COLOR_IMG_PATH,
        depth_img_path=DEPTH_IMG_PATH,
        conf_threshold=0.75,
        class_names=CUSTOM_CLASS_NAMES,
        image_scale=IMAGE_SCALE,
        target_point=(958.75, -16.97, -179.57)
    )
    # 1. 获取最优目标下标
    best_obj_idx = final_result["match_result"]["best_match_index"]

    # 2. ========== 提取【目标3D空间坐标】(mm) ==========
    obj_pcd_info = final_result["objects"][best_obj_idx]["point_cloud_info"]
    target_x = obj_pcd_info["x"]
    target_y = obj_pcd_info["y"]
    target_z = obj_pcd_info["z"]
    target_3d_center = [target_x, target_y, target_z]
    print(f"目标3D中心坐标(mm): X={target_x:.2f}, Y={target_y:.2f}, Z={target_z:.2f}")

    # 3. ========== 提取【旋转姿态 RPY】(°) ==========
    rot_pose = final_result["rotation_pose"]
    roll = rot_pose["roll_deg"]
    pitch = rot_pose["pitch_deg"]
    yaw = rot_pose["yaw_deg"]
    match_score = rot_pose["match_score"]
    is_match_ok = rot_pose["success"]

    print(f"旋转姿态(°): Roll={roll}, Pitch={pitch}, Yaw={yaw:.2f}")
    print(f"匹配得分: {match_score:.2f}, 匹配状态: {is_match_ok}")

    # 4. 提取目标原始点云
    target_pcd = obj_pcd_info["point_cloud"]
    print(f"目标点云点数: {len(target_pcd)}")
