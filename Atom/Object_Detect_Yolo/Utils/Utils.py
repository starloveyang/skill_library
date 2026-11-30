"""
躯干控制通用工具函数库
提供日志配置、单位转换、数据记录、连接管理等通用功能
"""

from fileinput import filename
import logging, csv, time, os
from pathlib import Path
import cv2
import numpy as np

from sklearn.cluster import DBSCAN
from sklearn.neighbors import NearestNeighbors
from typing import List, Dict, Any
import json
from datetime import datetime
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, as_completed
from scipy.optimize import minimize_scalar

class Func:
    """躯干控制工具类"""

    def __init__(self, log_level=logging.INFO, project_name=None):
        self.setup_logging(log_level, project_name=project_name)
        logging.warning("*************************当前是目标检测工具类*************************")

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

    @staticmethod
    def rotation_matrix(r_x: float, r_y: float, r_z: float) -> np.ndarray:
        """根据欧拉角（绕X、Y、Z轴的旋转）计算旋转矩阵（纯numpy实现）"""
        Rx = np.array([[1, 0, 0],
                       [0, np.cos(r_x), -np.sin(r_x)],
                       [0, np.sin(r_x), np.cos(r_x)]])
        Ry = np.array([[np.cos(r_y), 0, np.sin(r_y)],
                       [0, 1, 0],
                       [-np.sin(r_y), 0, np.cos(r_y)]])
        Rz = np.array([[np.cos(r_z), -np.sin(r_z), 0],
                       [np.sin(r_z), np.cos(r_z), 0],
                       [0, 0, 1]])
        return np.dot(Rz, np.dot(Ry, Rx))
    
    @staticmethod
    def downsample_image(color_img: np.ndarray,depth_img: np.ndarray,scale_percent: float = 1.0):
        """对彩色图和深度图进行均匀下采样"""
        if scale_percent <= 0 or scale_percent > 1:
            raise ValueError("下采样比例必须在(0, 1]范围内")
        if scale_percent == 1.0:
            return color_img.copy(), depth_img.copy()

        interval = int(1 / np.sqrt(scale_percent))
        if len(depth_img.shape) == 3:
            depth_img = cv2.cvtColor(depth_img, cv2.COLOR_BGR2GRAY)

        resized_color = np.zeros_like(color_img)
        resized_depth = np.zeros_like(depth_img)

        for i in range(0, color_img.shape[0], interval):
            for j in range(0, color_img.shape[1], interval):
                resized_color[i, j] = color_img[i, j]
                resized_depth[i, j] = depth_img[i, j]

        return resized_color, resized_depth
    
    @staticmethod
    def read_image_safely(path: str, is_depth: bool = False) -> np.ndarray:
        """安全读取图像的工具函数"""
        if not os.path.exists(path):
            raise FileNotFoundError(f"图像文件不存在：{path}")
        if is_depth:
            img = cv2.imread(path, cv2.IMREAD_UNCHANGED)
            if len(img.shape) == 3:
                img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        else:
            img = cv2.imread(path)
        if img is None:
            raise ValueError(f"图像读取失败：{path}")
        return img
      
    @staticmethod
    def analyze_mask_shape(mask_binary):
        ys, xs = np.where(mask_binary > 0)
        if len(xs) == 0:
            return None
        x_min, x_max = xs.min(), xs.max()
        y_min, y_max = ys.min(), ys.max()
        bbox_area = max(1, (x_max - x_min + 1) * (y_max - y_min + 1))
        area = float(len(xs))
        fill_ratio = area / float(bbox_area)
        contours, _ = cv2.findContours(mask_binary.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            return {"fill_ratio": fill_ratio, "solidity": 0.0, "width_cv": 1.0}
        main_contour = max(contours, key=cv2.contourArea)
        hull = cv2.convexHull(main_contour)
        hull_area = max(float(cv2.contourArea(hull)), 1.0)
        contour_area = max(float(cv2.contourArea(main_contour)), 1.0)
        row_widths = np.count_nonzero(mask_binary[y_min:y_max + 1, x_min:x_max + 1], axis=1).astype(np.float32)
        row_widths = row_widths[row_widths > 0]
        width_cv = float(np.std(row_widths) / max(np.mean(row_widths), 1.0)) if len(row_widths) > 0 else 1.0
        return {"fill_ratio": fill_ratio, "solidity": contour_area / hull_area, "width_cv": width_cv}

    @staticmethod
    def matrix_to_pose(matrix: np.ndarray) -> list:
        """将4x4变换矩阵转换为6D位姿 [x,y,z,rx,ry,rz]（纯numpy实现）"""
        if matrix.shape != (4, 4):
            raise ValueError("输入必须是4x4的变换矩阵")

        x, y, z = matrix[:3, 3]
        R = matrix[:3, :3]

        sy = np.sqrt(R[0, 0] ** 2 + R[1, 0] ** 2)
        singular = sy < 1e-6

        if not singular:
            rx = np.arctan2(R[2, 1], R[2, 2])
            ry = np.arctan2(-R[2, 0], sy)
            rz = np.arctan2(R[1, 0], R[0, 0])
        else:
            rx = np.arctan2(-R[1, 2], R[1, 1])
            ry = np.arctan2(-R[2, 0], sy)
            rz = 0.0

        return [x, y, z, rx, ry, rz]

    @staticmethod
    def shrink_mask_by_percent(mask: np.ndarray, shrink_percent: float) -> np.ndarray:
        """掩码核心优化：按百分比向内均匀收缩，彻底切除掩码边缘的背景像素"""
        if mask is None or len(mask.shape) != 2:
            return mask
        # 转为纯黑白二值掩码，过滤YOLO的0-255概率过渡值
        binary_mask = np.where(mask > 127, 255, 0).astype(np.uint8)
        # 查找掩码所有外轮廓，只保留最大的主体轮廓（过滤分割小噪点）
        contours, _ = cv2.findContours(binary_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if len(contours) == 0:
            return np.zeros_like(mask)
        main_contour = max(contours, key=cv2.contourArea)
        # 获取主体轮廓的外接矩形
        x, y, w, h = cv2.boundingRect(main_contour)
        # 计算宽高方向的收缩像素值
        shrink_w = int(w * shrink_percent)
        shrink_h = int(h * shrink_percent)
        # 向内收缩后的新坐标
        new_x = x + shrink_w
        new_y = y + shrink_h
        new_x2 = x + w - shrink_w
        new_y2 = y + h - shrink_h
        # 边界防越界保护
        new_x = max(0, new_x)
        new_y = max(0, new_y)
        new_x2 = min(mask.shape[1], new_x2)
        new_y2 = min(mask.shape[0], new_y2)
        # 生成纯净掩码
        shrinked_mask = np.zeros_like(binary_mask)
        shrinked_mask[new_y:new_y2, new_x:new_x2] = binary_mask[new_y:new_y2, new_x:new_x2]
        return shrinked_mask

    @staticmethod
    def overlay_color_depth(color_img, depth_img, alpha=0.5, colormap=cv2.COLORMAP_JET):
        """将彩色图像与深度图像进行叠加显示"""
        # 确保深度图是单通道
        if len(depth_img.shape) == 3:
            depth_img = cv2.cvtColor(depth_img, cv2.COLOR_BGR2GRAY)

        # 归一化深度图到0-255
        depth_normalized = np.zeros_like(depth_img, dtype=np.uint8)
        if np.max(depth_img) > 0:
            depth_normalized = (depth_img / np.max(depth_img) * 255).astype(np.uint8)

        # 将深度图转换为伪彩色图
        depth_colored = cv2.applyColorMap(depth_normalized, colormap)

        # 确保彩色图和深度图尺寸一致
        if color_img.shape[:2] != depth_colored.shape[:2]:
            depth_colored = cv2.resize(depth_colored, (color_img.shape[1], color_img.shape[0]),
                                    interpolation=cv2.INTER_LINEAR)

        # 图像叠加（加权融合）
        overlay_img = cv2.addWeighted(color_img, 1 - alpha, depth_colored, alpha, 0)
        return overlay_img, depth_colored
    
    @staticmethod
    def overlay_mouse_event_callback(event, x, y, flags, param):
        """叠加图像的鼠标事件回调函数：显示鼠标位置的像素坐标、彩色值、深度值、叠加值"""
        
        color_img, depth_img, overlay_img, window_name = param

        # 仅处理鼠标移动事件
        if event == cv2.EVENT_MOUSEMOVE:
            # 检查坐标是否在图像范围内
            if 0 <= x < color_img.shape[1] and 0 <= y < color_img.shape[0]:
                # 获取彩色值（BGR格式）
                b, g, r = color_img[y, x]
                # 获取深度值
                depth_val = depth_img[y, x] if len(depth_img.shape) == 2 else depth_img[y, x, 0]
                # 获取叠加图像值
                ob, og, or_ = overlay_img[y, x]

                # 复制图像避免重复绘制
                display_img = overlay_img.copy()
                # 绘制十字准星
                cv2.drawMarker(display_img, (x, y), (0, 255, 0), cv2.MARKER_CROSS, 20, 2)
                # 显示信息文本
                info_text = [
                    f"像素坐标: ({x}, {y})",
                    f"彩色值(BGR): ({b}, {g}, {r}) | (RGB): ({r}, {g}, {b})",
                    f"深度值: {depth_val} mm",
                    f"叠加值(BGR): ({ob}, {og}, {or_})"
                ]
                # 绘制文本背景（提高可读性）
                y0, dy = 30, 30
                for i, txt in enumerate(info_text):
                    y_pos = y0 + i * dy
                    cv2.rectangle(display_img, (10, y_pos - 25), (500, y_pos + 5), (0, 0, 0), -1)
                    cv2.putText(display_img, txt, (15, y_pos), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

                # 更新窗口显示
                cv2.imshow(window_name, display_img)

    @staticmethod
    def select_mask_erode_iterations(depth_img, mask_binary, mask_erode_iterations,
                                     depth_band_tolerance,
                                     mask_keep_fill_ratio,
                                     mask_keep_depth_ratio):
        
        """根据掩码的形状特征和深度一致性动态选择腐蚀迭代次数，确保在保持足够掩码区域的同时去除边缘噪点"""
        if mask_erode_iterations <= 0:
            return 0
        
        ys, xs = np.where(mask_binary > 0)

        if len(xs) == 0:
            return mask_erode_iterations
        
        x_min, x_max = xs.min(), xs.max()
        y_min, y_max = ys.min(), ys.max()
        bbox_area = max(1, (x_max - x_min + 1) * (y_max - y_min + 1))
        fill_ratio = float(mask_binary.sum()) / float(bbox_area)
        valid_pixels = (mask_binary > 0) & (depth_img > 0)

        if not np.any(valid_pixels):
            return mask_erode_iterations
        
        depth_values = depth_img[valid_pixels].astype(np.float32)
        median_depth = float(np.median(depth_values))
        inlier_ratio = float(np.mean(np.abs(depth_values - median_depth) <= depth_band_tolerance))

        if fill_ratio >= mask_keep_fill_ratio and inlier_ratio >= mask_keep_depth_ratio:
            return 0
        
        return mask_erode_iterations

    def show_overlay_image(self, color_img, depth_img, alpha=0.5, window_name="Color-Depth Overlay"):
        """显示彩色图与深度图的叠加图像，并提供鼠标交互功能"""
        # 生成叠加图像
        overlay_img, depth_colored = self.overlay_color_depth(color_img, depth_img, alpha)

        # 创建窗口
        cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
        cv2.namedWindow("Original Color", cv2.WINDOW_NORMAL)
        cv2.namedWindow("Colored Depth", cv2.WINDOW_NORMAL)

        # 显示图像
        cv2.imshow(window_name, overlay_img)
        cv2.imshow("Original Color", color_img)
        cv2.imshow("Colored Depth", depth_colored)

        # 绑定鼠标回调函数
        cv2.setMouseCallback(window_name, self.overlay_mouse_event_callback,
                            (color_img, depth_img, overlay_img, window_name))

        print("\n=== 彩色-深度叠加图像查看器 ===")
        print(f"当前叠加透明度：alpha={alpha} (深度图权重)")
        print("1. 移动鼠标查看像素坐标、彩色值、深度值、叠加值")
        print("2. 按 'q' 键关闭窗口")
        print("3. 按 '+' 键增加深度图透明度")
        print("4. 按 '-' 键减少深度图透明度")

        current_alpha = alpha
        while True:
            key = cv2.waitKey(1) & 0xFF

            # 退出
            if key == ord('q'):
                break

            # 调整透明度
            elif key == ord('+') or key == ord('='):
                current_alpha = min(1.0, current_alpha + 0.05)
                overlay_img, _ = self.overlay_color_depth(color_img, depth_img, current_alpha)
                cv2.imshow(window_name, overlay_img)
                print(f"调整透明度：alpha={current_alpha:.2f}")

            elif key == ord('-') or key == ord('_'):
                current_alpha = max(0.0, current_alpha - 0.05)
                overlay_img, _ = self.overlay_color_depth(color_img, depth_img, current_alpha)
                cv2.imshow(window_name, overlay_img)
                print(f"调整透明度：alpha={current_alpha:.2f}")

        # 关闭窗口
        cv2.destroyAllWindows()
        return overlay_img
    
    def process_images(self, color_img, depth_img, color_scale=1.0):
        """
        处理彩色图像和深度图像：
        1. 将彩色图像按比例缩小
        2. 裁剪深度图像以匹配彩色图像的尺寸
        """
        if color_img is None or depth_img is None:
            raise ValueError("无法读取图像，请检查文件路径")

        # 记录原始尺寸
        h_orig, w_orig = color_img.shape[:2]

        # 缩小彩色图像
        new_w = int(w_orig * color_scale)
        new_h = int(h_orig * color_scale)
        resized_color = cv2.resize(color_img, (new_w, new_h), interpolation=cv2.INTER_AREA)

        # 计算需要裁剪的深度图像区域（从中心裁剪）
        start_x = (w_orig - new_w) // 2
        start_y = (h_orig - new_h) // 2
        cropped_depth = depth_img[start_y:start_y + new_h, start_x:start_x + new_w]

        return resized_color, cropped_depth

    def save_inference_results(self, color_img_path, infer_result, save_dir, color_img_aligned):
        """保存推理结果：包括带有边界框的图像、掩码图像、以及每个物体的单独掩码"""

        os.makedirs(save_dir, exist_ok=True)
        single_mask_dir = os.path.join(save_dir, "single_object_masks")
        os.makedirs(single_mask_dir, exist_ok=True)
        img_filename = Path(color_img_path).name
        img_name_no_ext = Path(color_img_path).stem
        img_ext = Path(color_img_path).suffix

        colors = [(0, 0, 255), (0, 255, 0), (255, 0, 0), (0, 205, 205), (255, 0, 255),
                    (255, 255, 0), (128, 128, 0), (128, 0, 128), (0, 128, 128), (255, 165, 0),
                    (165, 42, 42), (128, 128, 128), (0, 255, 255), (255, 255, 255), (0, 0, 128)]

        vis_box_img = color_img_aligned.copy()
        for sorted_idx, obj in enumerate(infer_result["objects"]):
            cls_id = obj["class_id"]
            box_color = colors[cls_id % len(colors)]
            x1, y1, x2, y2 = np.array(obj["box_xyxy"]).astype(int)

            cv2.rectangle(vis_box_img, (x1, y1), (x2, y2), box_color, 2)
            seq_text = str(sorted_idx + 1)
            text_size, _ = cv2.getTextSize(seq_text, cv2.FONT_HERSHEY_SIMPLEX, 0.8, 2)
            text_w, text_h = text_size
            bg_x1 = max(0, x1)
            bg_y1 = max(0, y1 - text_h - 5)
            bg_x2 = bg_x1 + text_w + 4
            bg_y2 = bg_y1 + text_h + 4
            cv2.rectangle(vis_box_img, (bg_x1, bg_y1), (bg_x2, bg_y2), box_color, -1)
            cv2.putText(vis_box_img, seq_text, (bg_x1 + 2, bg_y2 - 2),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)

        cv2.imwrite(os.path.join(save_dir, f"pred_box_{img_filename}"), vis_box_img)

        mask_only_img = np.zeros_like(color_img_aligned)
        mask_overlay_img = color_img_aligned.copy()
        mask_layer = np.zeros_like(mask_overlay_img)
        for obj in infer_result["objects"]:
            cls_id = obj["class_id"]
            mask = obj["mask"]  # 使用专属掩码数组
            mask_only_img[mask > 0] = colors[cls_id % len(colors)]
            mask_layer[mask > 0] = colors[cls_id % len(colors)]

        cv2.addWeighted(mask_layer, 0.3, mask_overlay_img, 0.7, 0, mask_overlay_img)
        cv2.imwrite(os.path.join(save_dir, f"pred_mask_only_{img_name_no_ext}{img_ext}"), mask_only_img)
        cv2.imwrite(os.path.join(save_dir, f"pred_mask_overlay_{img_filename}"), mask_overlay_img)

        # 保存每个物体的单独掩码（仅用于可视化，点云生成不再依赖此文件）
        for sorted_idx, obj in enumerate(infer_result["objects"]):
            mask = obj["mask"]
            cls_id = obj["class_id"]
            conf = obj["confidence"]
            cls_name = obj["class_name"]

            # 黑白掩码
            single_mask_gray = mask.copy()  # 直接使用已生成的二值掩码

            # 彩色掩码
            single_mask_color = np.zeros_like(color_img_aligned)
            single_mask_color[mask > 0] = colors[cls_id % len(colors)]

            # 构造文件名
            conf_str = f"{conf:.2f}".replace(".", "_")
            file_prefix = f"{img_name_no_ext}_obj{sorted_idx + 1}_cls{cls_id}_{cls_name}_conf{conf_str}"

            # 保存掩码并记录路径（仅用于可视化）
            gray_path = os.path.join(single_mask_dir, f"{file_prefix}_gray_mask{img_ext}")
            color_path = os.path.join(single_mask_dir, f"{file_prefix}_color_mask{img_ext}")
            cv2.imwrite(gray_path, single_mask_gray)
            cv2.imwrite(color_path, single_mask_color)

            obj["single_mask_gray_path"] = gray_path
            obj["single_mask_color_path"] = color_path
            
    def parse_yolo_results(self, results, yolo_class_names, w_aligned, h_aligned):

        """解析YOLO推理结果，提取边界框、类别ID、置信度，并处理分割掩码（如果有）, 并进行排序"""

        boxes = results.boxes.xyxy.cpu().numpy()
        cls_ids = results.boxes.cls.cpu().numpy().astype(int)
        confs = results.boxes.conf.cpu().numpy()
        masks = results.masks.data.cpu().numpy()

        temp_objects = []
        for i in range(len(boxes)):
        
            cls_id = cls_ids[i]
            cls_name = yolo_class_names[cls_id] if 0 <= cls_id < len(yolo_class_names) else f"unknown_class_{cls_id}"

            obj = {
                "class_id": cls_id,
                "class_name": cls_name,
                "confidence": float(confs[i]),
                "box_xyxy": boxes[i].tolist(),
                "mask" :None,
                "mask_raw": None
            }

            if masks is not None:
                mask_resized = cv2.resize(masks[i], (w_aligned, h_aligned))
                mask_binary = np.where(mask_resized > 0.5, 255, 0).astype(np.uint8)

                obj["mask"] = mask_binary
                obj["mask_raw"] = masks[i]

            temp_objects.append(obj)

        for obj in temp_objects:
            moments = cv2.moments(obj["mask"])
            obj["cx"] = int(moments["m10"] / moments["m00"]) if moments["m00"] != 0 else 0
        temp_objects.sort(key=lambda item: item["cx"])

        return temp_objects
    
    def pose_to_matrix(self, pose: list) -> np.ndarray:
        """将6D位姿 [x,y,z,rx,ry,rz] 转换为4x4变换矩阵（纯numpy实现）"""

        if len(pose) != 6:
            raise ValueError("位姿必须是长度为6的列表：[x, y, z, rx, ry, rz]")

        x, y, z, rx, ry, rz = pose
        R = self.rotation_matrix(rx, ry, rz)
        T = np.eye(4)
        T[:3, :3] = R
        T[:3, 3] = [x, y, z]

        return T     
    
    def select_depth_band_tolerance(self, mask_binary, depth_values, median_depth, 
                                     depth_band_tolerance, 
                                     depth_relax_fill_ratio, 
                                     depth_relax_solidity,
                                     depth_relax_width_stability,
                                     depth_relax_multiplier) -> float:

        shape_stats = self.analyze_mask_shape(mask_binary)

        if shape_stats is None:
            return depth_band_tolerance
        
        base_tolerance = max(float(depth_band_tolerance), 1.0)
        inlier_ratio = float(np.mean(np.abs(depth_values - median_depth) <= base_tolerance))

        if (
                shape_stats["fill_ratio"] >= depth_relax_fill_ratio
                and shape_stats["solidity"] >= depth_relax_solidity
                and shape_stats["width_cv"] <= depth_relax_width_stability
        ):
            return base_tolerance * depth_relax_multiplier
        
        if inlier_ratio >= 0.85:
            return base_tolerance * 1.5
        
        return base_tolerance

    def refine_mask_by_depth(self, depth_img, mask, 
                             mask_erode_iterations=2, depth_band_tolerance=30, 
                             mask_keep_fill_ratio=0.5, mask_keep_depth_ratio=0.5,
                             depth_relax_fill_ratio=0.5, depth_relax_solidity=0.5,
                             depth_relax_width_stability=1.0, depth_relax_multiplier=1.5):
        
        """根据深度图对分割掩码进行优化：先根据掩码形状和深度一致性动态选择腐蚀迭代次数，然后根据深度值与中位数的偏差进行像素级过滤，最终得到更准确的掩码结果"""

        if mask.shape[:2] != depth_img.shape[:2]:
            mask = cv2.resize(mask, (depth_img.shape[1], depth_img.shape[0]), interpolation=cv2.INTER_NEAREST)

        mask_binary = (mask > 0).astype(np.uint8)
        erode_iterations = self.select_mask_erode_iterations(depth_img=depth_img, mask_binary=mask_binary,
                                                             mask_erode_iterations=mask_erode_iterations,
                                                             depth_band_tolerance=depth_band_tolerance,
                                                             mask_keep_fill_ratio=mask_keep_fill_ratio,
                                                             mask_keep_depth_ratio=mask_keep_depth_ratio)

        if erode_iterations > 0:
            kernel = np.ones((3, 3), np.uint8)
            mask_binary = cv2.erode(mask_binary, kernel, iterations=erode_iterations)

        valid_pixels = (mask_binary > 0) & (depth_img > 0)

        if not np.any(valid_pixels):
            return np.zeros_like(mask_binary, dtype=np.uint8)

        depth_values = depth_img[valid_pixels].astype(np.float32)
        median_depth = float(np.median(depth_values))

        tolerance = self.select_depth_band_tolerance(mask_binary=mask_binary, depth_values=depth_values, median_depth=median_depth, 
                                                    depth_band_tolerance=depth_band_tolerance, 
                                                    depth_relax_fill_ratio=depth_relax_fill_ratio, 
                                                    depth_relax_solidity=depth_relax_solidity, 
                                                    depth_relax_width_stability=depth_relax_width_stability, 
                                                    depth_relax_multiplier=depth_relax_multiplier)

        refined_mask = mask_binary & (np.abs(depth_img.astype(np.float32) - median_depth) <= tolerance).astype(np.uint8)

        return refined_mask.astype(np.uint8) if np.any(refined_mask) else mask_binary

    def remove_outliers(self, points, colors=None, nb_neighbors=20, std_ratio=2.0, use_dbscan=False, 
                        dbscan_eps=150.0,dbscan_min_points=60):
        try:
            if points.shape[0] < nb_neighbors:
                return points, colors
            nbrs = NearestNeighbors(n_neighbors=nb_neighbors + 1).fit(points)
            distances, _ = nbrs.kneighbors(points)
            distances = distances[:, 1:]
            mean_dist = distances.mean(axis=1)
            mask = mean_dist <= mean_dist.mean() + std_ratio * mean_dist.std()
            points = points[mask]
            colors = colors[mask] if colors is not None else None
            if use_dbscan and len(points) > 0:
                clustering = DBSCAN(eps=dbscan_eps, min_samples=dbscan_min_points).fit(points)
                labels = clustering.labels_
                counts = np.bincount(labels[labels >= 0]) if np.any(labels >= 0) else np.array([])
                if len(counts) > 0:
                    keep = labels == int(np.argmax(counts))
                    points = points[keep]
                    colors = colors[keep] if colors is not None else None
            return points, colors
        except Exception:
            return points, colors
        
    def sort_infer_result_by_confidence(self, infer_result):
        """根据置信度对推理结果中的物体进行排序"""

        result_objects = []

        for _, obj in enumerate(infer_result["objects"]):

            result_objects.append({
                "class_id": obj["class_id"],
                "class_name": obj["class_name"],
                "confidence": obj["confidence"],
                "box_xyxy": obj["box_xyxy"],
                "mask": obj["mask"],
                "mask_raw": obj["mask_raw"],
                "point_cloud_info": obj["point_cloud_info"]
                })
            
        result_objects.sort(key=lambda obj: -obj["confidence"])

        infer_result["objects"] = result_objects

        infer_result["num_objects"] = len(result_objects)

        return infer_result


class PointCloudRotationMatcher:
    """
    3D点云【外形 + 空间占据】旋转匹配（任意轴组合可控）
    支持：单轴 / 双轴 / 三轴 自由组合
    核心：匹配空间形状与占据体积，不受点数、远近、视角影响
    """

    def __init__(
            self,
            roll_range: tuple = (-90, 90),
            pitch_range: tuple = (-90, 90),
            yaw_range: tuple = (0, 360),
            search_step: float = 2.0,
            focus_step: float = 0.2,
            max_icp_iter: int = 200,
            icp_tolerance: float = 1e-8,
            dist_threshold: float = 0.01,
            save_result: bool = True,
            visualize: bool = True,
            save_dir: str = None,
            down_sample_voxel_size: float = 0.005,
            max_points: int = 2000,
            parallel_axis_search: bool = True,
            search_range_scale: float = 0.5,
            shape_bin_size: float = 0.01,

            # ===================== 【核心新增：旋转轴可控开关】 =====================
            enable_roll: bool = True,
            enable_pitch: bool = True,
            enable_yaw: bool = True,
    ):
        self.ROLL_RANGE = roll_range
        self.PITCH_RANGE = pitch_range
        self.YAW_RANGE = yaw_range
        self.SEARCH_STEP = search_step
        self.FOCUS_STEP = focus_step

        self.MAX_ICP_ITER = max_icp_iter
        self.ICP_TOLERANCE = icp_tolerance
        self.DIST_THRESHOLD = dist_threshold

        self.save_result = save_result
        self.visualize = visualize
        self.save_dir = save_dir if save_dir else f"output/PointCloudRotationMatcher/{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        self.save_dir_path = Path(self.save_dir)

        self.down_sample_voxel_size = down_sample_voxel_size
        self.max_points = max_points
        self.parallel_axis_search = parallel_axis_search
        self.search_range_scale = search_range_scale

        self.shape_bin_size = shape_bin_size
        self.target_voxel_set = None
        self.target_aabb = None

        # ===================== 【旋转轴使能】 =====================
        self.enable_roll = enable_roll
        self.enable_pitch = enable_pitch
        self.enable_yaw = enable_yaw
        # ==========================================================

        self.ref_cloud_m = None
        self.target_cloud_m = None
        self.ref_center_mm = None
        self.target_center_mm = None
        self.real_angles = None
        self.axis_results = {
            "roll": {"angle": 0.0, "rmse": float('inf')},
            "pitch": {"angle": 0.0, "rmse": float('inf')},
            "yaw": {"angle": 0.0, "rmse": float('inf')}
        }
        self.final_result = None
        self.target_kd_tree = None

    @staticmethod
    def euler_to_rot_mat(roll: float, pitch: float, yaw: float) -> np.ndarray:
        r = np.radians(roll)
        p = np.radians(pitch)
        y = np.radians(yaw)
        R_x = np.array([[1, 0, 0], [0, np.cos(r), -np.sin(r)], [0, np.sin(r), np.cos(r)]])
        R_y = np.array([[np.cos(p), 0, np.sin(p)], [0, 1, 0], [-np.sin(p), 0, np.cos(p)]])
        R_z = np.array([[np.cos(y), -np.sin(y), 0], [np.sin(y), np.cos(y), 0], [0, 0, 1]])
        return R_z @ R_y @ R_x

    @staticmethod
    def single_axis_rot_mat(angle: float, axis: str) -> np.ndarray:
        rad = np.radians(angle)
        if axis.lower() in ['roll', 'x']:
            return np.array([[1, 0, 0], [0, np.cos(rad), -np.sin(rad)], [0, np.sin(rad), np.cos(rad)]])
        elif axis.lower() in ['pitch', 'y']:
            return np.array([[np.cos(rad), 0, np.sin(rad)], [0, 1, 0], [-np.sin(rad), 0, np.cos(rad)]])
        elif axis.lower() in ['yaw', 'z']:
            return np.array([[np.cos(rad), -np.sin(rad), 0], [np.sin(rad), np.cos(rad), 0], [0, 0, 1]])
        else:
            raise ValueError(f"不支持的旋转轴：{axis}")

    def _point_cloud_to_voxel_set(self, cloud):
        voxels = np.round(cloud / self.shape_bin_size).astype(np.int32)
        return set(map(tuple, voxels))

    def _compute_shape_similarity(self, rotated_ref_cloud):
        ref_vox = self._point_cloud_to_voxel_set(rotated_ref_cloud)
        intersect = ref_vox & self.target_voxel_set
        union = ref_vox | self.target_voxel_set
        if len(union) == 0:
            return 0.0
        return len(intersect) / len(union)

    def _get_shape_score_for_angle(self, axis: str, angle: float) -> float:
        try:
            rot_mat = self.single_axis_rot_mat(angle, axis)
            ref_rotated = self.ref_cloud_m @ rot_mat.T
            similarity = self._compute_shape_similarity(ref_rotated)
            return 1.0 - similarity
        except Exception:
            return float('inf')

    def _voxel_down_sample_numpy(self, cloud_m: np.ndarray, voxel_size: float) -> np.ndarray:
        if len(cloud_m) == 0:
            return np.array([])
        voxel_indices = (cloud_m / voxel_size).astype(int)
        unique_indices, inverse = np.unique(voxel_indices, axis=0, return_inverse=True)
        down_sampled = []
        for i in range(len(unique_indices)):
            mask = inverse == i
            voxel_points = cloud_m[mask]
            down_sampled.append(voxel_points.mean(axis=0))
        return np.array(down_sampled)

    def _down_sample_cloud(self, cloud_m: np.ndarray) -> np.ndarray:
        cloud_down_m = self._voxel_down_sample_numpy(cloud_m, self.down_sample_voxel_size)
        if len(cloud_down_m) > self.max_points:
            np.random.seed(100)
            idx = np.random.choice(len(cloud_down_m), self.max_points, replace=False)
            cloud_down_m = cloud_down_m[idx]
        if len(cloud_down_m) < 500:
            if len(cloud_m) >= 500:
                np.random.seed(42)
                idx = np.random.choice(len(cloud_m), 500, replace=False)
                cloud_down_m = cloud_m[idx]
            else:
                np.random.seed(42)
                idx = np.random.choice(len(cloud_down_m), 500, replace=True)
                cloud_down_m = cloud_down_m[idx]
        return cloud_down_m

    def preprocess_cloud(self, cloud_mm: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        if not isinstance(cloud_mm, np.ndarray) or cloud_mm.shape[1] != 3:
            raise ValueError(f"点云格式错误！需为(N×3)，当前：{cloud_mm.shape}")
        if len(cloud_mm) < 100:
            raise ValueError(f"点云点数不足（{len(cloud_mm)}点）")

        cloud_m = cloud_mm / 1000.0
        center_m = np.mean(cloud_m, axis=0)
        normalized_cloud_m = cloud_m - center_m
        down_sampled_cloud_m = self._down_sample_cloud(normalized_cloud_m)
        center_mm = center_m * 1000.0
        return down_sampled_cloud_m, center_mm

    def load_clouds(
            self,
            ref_cloud_mm: np.ndarray,
            target_cloud_mm: np.ndarray,
            real_angles: dict = None
    ) -> "PointCloudRotationMatcher":
        try:
            self.ref_cloud_m, self.ref_center_mm = self.preprocess_cloud(ref_cloud_mm)
            self.target_cloud_m, self.target_center_mm = self.preprocess_cloud(target_cloud_mm)
            self.real_angles = real_angles if real_angles else {}
            self.target_voxel_set = self._point_cloud_to_voxel_set(self.target_cloud_m)

            self.final_result = {
                "best_axis": "",
                "best_angle": 0.0,
                "roll_angle": 0.0,
                "pitch_angle": 0.0,
                "yaw_angle": 0.0,
                "best_rmse": 0.0,
                "roll_rmse": 0.0,
                "pitch_rmse": 0.0,
                "yaw_rmse": 0.0,
                "best_angle_error": None,
                "enable_roll": self.enable_roll,
                "enable_pitch": self.enable_pitch,
                "enable_yaw": self.enable_yaw,
                "ref_center_mm": self.ref_center_mm.tolist(),
                "target_center_mm": self.target_center_mm.tolist(),
                "timestamp": datetime.now().strftime("%Y%m%d_%H%M%S"),
                "save_dir": self.save_dir,
                "down_sample_info": {
                    "ref_points": len(self.ref_cloud_m),
                    "target_points": len(self.target_cloud_m),
                    "voxel_size_mm": self.down_sample_voxel_size * 1000
                },
                "cost_time_seconds": 0.0
            }

            print(f"\n[点云加载完成]")
            print(f"  - 参考点云：{len(self.ref_cloud_m)}点")
            print(f"  - 待匹配点云：{len(self.target_cloud_m)}点")
            print(f"  - 旋转轴使能：Roll={self.enable_roll} Pitch={self.enable_pitch} Yaw={self.enable_yaw}")
            if self.real_angles:
                print(f"  - 真实角：Roll={self.real_angles.get('roll',0):.1f}° Pitch={self.real_angles.get('pitch',0):.1f}° Yaw={self.real_angles.get('yaw',0):.1f}°")
            return self

        except Exception as e:
            raise RuntimeError(f"点云加载失败：{str(e)}") from e

    def _search_initial_angle_single_axis(self, axis: str) -> tuple[float, float]:
        if axis == "roll":
            search_min, search_max = self.ROLL_RANGE
        elif axis == "pitch":
            search_min, search_max = self.PITCH_RANGE
        elif axis == "yaw":
            search_min, search_max = self.YAW_RANGE
        else:
            raise ValueError(f"不支持的旋转轴：{axis}")

        if axis in self.real_angles:
            real_angle = self.real_angles[axis]
            expand = (search_max - search_min) * self.search_range_scale
            search_min = max(search_min, real_angle - expand)
            search_max = min(search_max, real_angle + expand)

        search_angles = np.arange(search_min, search_max + self.SEARCH_STEP, self.SEARCH_STEP)
        search_angles = np.unique(search_angles)
        best_loss = float('inf')
        best_angle = 0.0

        for angle in search_angles:
            loss = self._get_shape_score_for_angle(axis, angle)
            if loss < best_loss:
                best_loss = loss
                best_angle = angle

        if best_loss == float('inf'):
            raise RuntimeError(f"{axis.upper()}初始角搜索失败！")

        sim = 1.0 - best_loss
        print(f"[{axis.upper()}初始角] {best_angle:.1f}° | 外形相似度={sim:.1%}")
        return best_angle, best_loss

    def _icp_refine_single_axis(self, axis: str, initial_angle: float) -> tuple[float, float]:
        def _objective(angle):
            return self._get_shape_score_for_angle(axis, angle)

        refine_min = initial_angle - 5
        refine_max = initial_angle + 5
        result = minimize_scalar(_objective, bounds=(refine_min, refine_max), method='bounded',
                                 tol=self.ICP_TOLERANCE, options={'maxiter': self.MAX_ICP_ITER})

        final_angle = result.x if result.success else initial_angle
        final_loss = self._get_shape_score_for_angle(axis, final_angle)
        sim = 1.0 - final_loss
        print(f"[{axis.upper()}精修] {final_angle:.2f}° | 外形相似度={sim:.1%}")
        return final_angle, final_loss

    def _match_single_axis(self, axis: str) -> dict:
        try:
            initial_angle, _ = self._search_initial_angle_single_axis(axis)
            final_angle, loss = self._icp_refine_single_axis(axis, initial_angle)
            sim = 1.0 - loss
            return {"axis": axis, "angle": final_angle, "rmse": sim}
        except Exception as e:
            print(f"[{axis.upper()}匹配失败] {str(e)}")
            return {"axis": axis, "angle": 0.0, "rmse": 0.0}

    # ===================== 【根据使能状态自动选择匹配轴】 =====================
    def _get_enabled_axes(self):
        axes = []
        if self.enable_roll: axes.append("roll")
        if self.enable_pitch: axes.append("pitch")
        if self.enable_yaw: axes.append("yaw")
        if not axes:
            raise ValueError("至少需要使能一个旋转轴！")
        return axes

    def _match_all_axes(self):
        axes = self._get_enabled_axes()
        axis_results = {}

        if self.parallel_axis_search and len(axes) > 1:
            print(f"\n[并行] 使能轴 {axes} 外形匹配...")
            with ProcessPoolExecutor(max_workers=3) as executor:
                future_to_axis = {executor.submit(self._match_single_axis, axis): axis for axis in axes}
                for future in as_completed(future_to_axis):
                    res = future.result()
                    axis_results[res["axis"]] = {"angle": res["angle"], "rmse": res["rmse"]}
        else:
            for axis in axes:
                res = self._match_single_axis(axis)
                axis_results[res["axis"]] = {"angle": res["angle"], "rmse": res["rmse"]}

        for axis in ["roll", "pitch", "yaw"]:
            if axis in axis_results:
                self.axis_results[axis]["angle"] = axis_results[axis]["angle"]
                self.axis_results[axis]["rmse"] = axis_results[axis]["rmse"]
                self.final_result[f"{axis}_angle"] = axis_results[axis]["angle"]
                self.final_result[f"{axis}_rmse"] = axis_results[axis]["rmse"]

        best_axis = max(axes, key=lambda x: self.axis_results[x]["rmse"])
        self.final_result["best_axis"] = best_axis
        self.final_result["best_angle"] = self.axis_results[best_axis]["angle"]
        self.final_result["best_rmse"] = self.axis_results[best_axis]["rmse"]

        if best_axis in self.real_angles:
            real_angle = self.real_angles[best_axis]
            angle_error = min(abs(self.final_result["best_angle"] - real_angle), 360 - abs(self.final_result["best_angle"] - real_angle))
            self.final_result["best_angle_error"] = angle_error
            sim = self.final_result['best_rmse']
            print(f"\n[结果] 最优轴：{best_axis.upper()} | 角度：{self.final_result['best_angle']:.2f}° | 外形相似度={sim:.1%}")
    # ========================================================================

    def _save_result(self):
        if not self.save_result:
            return
        self.save_dir_path.mkdir(parents=True, exist_ok=True)
        json_path = self.save_dir_path / "rotation_matching_result.json"
        with open(json_path, "w", encoding="utf-8") as f:
            json.dump(self.final_result, f, indent=4, ensure_ascii=False)
        self._visualize(save_only=True)
        print(f"\n[保存] JSON：{json_path}")

    def _visualize(self, save_only: bool = False):
        if not self.visualize and not save_only:
            return
        try:
            import open3d as o3d
        except ImportError:
            print("请安装 open3d：pip install open3d")
            return

        ref_cloud_m = self.ref_cloud_m + (self.ref_center_mm / 1000.0)
        target_cloud_m = self.target_cloud_m + (self.target_center_mm / 1000.0)
        best_axis = self.final_result["best_axis"]
        best_angle = self.final_result["best_angle"]
        rot_mat = self.single_axis_rot_mat(best_angle, best_axis)
        ref_rotated_m = (self.ref_cloud_m @ rot_mat.T) + (self.ref_center_mm / 1000.0)

        ref_cloud_mm = ref_cloud_m * 1000
        target_cloud_mm = target_cloud_m * 1000
        ref_rotated_mm = ref_rotated_m * 1000

        ref_pcd = o3d.geometry.PointCloud()
        ref_pcd.points = o3d.utility.Vector3dVector(ref_cloud_mm)
        ref_pcd.paint_uniform_color([0, 1, 0])

        target_pcd = o3d.geometry.PointCloud()
        target_pcd.points = o3d.utility.Vector3dVector(target_cloud_mm)
        target_pcd.paint_uniform_color([1, 1, 0])

        ref_rot_pcd = o3d.geometry.PointCloud()
        ref_rot_pcd.points = o3d.utility.Vector3dVector(ref_rotated_mm)
        ref_rot_pcd.paint_uniform_color([0, 0, 1])

        coord = o3d.geometry.TriangleMesh.create_coordinate_frame(
            size=20,
            origin=self.target_center_mm.tolist()
        )

        vis = o3d.visualization.Visualizer()
        vis.create_window(f"外形空间匹配 | {best_axis.upper()} {best_angle:.2f}°", 1200, 800)
        vis.add_geometry(ref_pcd)
        vis.add_geometry(target_pcd)
        vis.add_geometry(ref_rot_pcd)
        vis.add_geometry(coord)

        opt = vis.get_render_option()
        opt.point_size = 5
        opt.background_color = np.array([1, 1, 1])

        if self.save_result and save_only:
            vis.capture_screen_image(str(self.save_dir_path / "result.png"))
        if not save_only:
            vis.run()
        vis.destroy_window()

    def _print_final_result(self):
        print("\n" + "=" * 80)
        print("3D点云【外形 + 空间占据】旋转匹配 - 最终结果")
        print("=" * 80)
        sim = self.final_result['best_rmse']
        print(f"使能轴：Roll={self.enable_roll} Pitch={self.enable_pitch} Yaw={self.enable_yaw}")
        print(f"最优轴：{self.final_result['best_axis'].upper()}")
        print(f"最优角：{self.final_result['best_angle']:.2f}°")
        print(f"外形相似度：{sim:.1%}")
        if self.final_result["best_angle_error"] is not None:
            print(f"角度误差：{self.final_result['best_angle_error']:.2f}°")
        print(f"耗时：{self.final_result['cost_time_seconds']:.2f}s")
        print("=" * 80)

    def estimate_pose(self) -> dict:
        if self.ref_cloud_m is None or self.target_cloud_m is None:
            raise RuntimeError("先加载点云！")
        start_time = datetime.now()
        self._match_all_axes()
        cost_time = (datetime.now() - start_time).total_seconds()
        self.final_result["cost_time_seconds"] = cost_time
        if self.save_result:
            self._save_result()
        if self.visualize:
            self._visualize()
        self._print_final_result()
        return self.final_result

    def get_final_result(self) -> dict:
        return self.final_result
