import logging, os, sys, cv2, numpy as np
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple
from ultralytics import YOLO
from sklearn.neighbors import NearestNeighbors

logger = logging.getLogger(__name__)

@dataclass
class SceneBox:
    """场景箱体 OBB 描述。"""

    name: str
    center: np.ndarray
    axes: np.ndarray
    extents: np.ndarray

    def __post_init__(self):
        self.center = np.asarray(self.center, dtype=float)
        self.axes = np.asarray(self.axes, dtype=float)
        self.extents = np.asarray(self.extents, dtype=float)

        if self.center.shape != (3,):
            raise ValueError(f"center 维度错误，期望 (3,)，实际为 {self.center.shape}")

        if self.axes.shape != (3, 3):
            raise ValueError(f"axes 维度错误，期望 (3, 3)，实际为 {self.axes.shape}")

        if self.extents.shape != (3,):
            raise ValueError(f"extents 维度错误，期望 (3,)，实际为 {self.extents.shape}")

@dataclass
class AxisInfo:
    """箱体长短轴解析结果。"""

    long_idx: int
    short_idx: int
    long_half_len: float
    short_half_len: float
    long_axis_vec: np.ndarray
    short_axis_vec: np.ndarray

@dataclass
class BlockStatus:
    """四个方向的遮挡状态。"""

    short1_blocked: bool = False
    short2_blocked: bool = False
    long1_blocked: bool = False
    long2_blocked: bool = False

@dataclass
class GraspModeAnalysisResult:
    """抓取模式分析结果。"""

    box_name: str
    grasp_mode: str
    target_label: Optional[str]
    grasp_pos: Optional[np.ndarray]
    grasp_yaw: Optional[float]
    long_side_exposed: bool
    is_dual: bool
    is_single: bool
    block_status: BlockStatus
    axis_info: AxisInfo

@dataclass
class ImageProcessingConfig:
    """图像处理配置。"""

    fx: float = 385.78
    fy: float = 385.22
    cx: float = 327.58
    cy: float = 238.69

    yolo_model_path: str = "/home/jushi/lfm/jinengku/AtomAbility/yolo26l-seg.pt"
    yolo_conf_threshold: float = 0.25

    denoise: bool = True
    denoise_neighbors: int = 20
    denoise_std_ratio: float = 2.0
    min_points_threshold: int = 100

    clearance_margin: float = 60.0

class GraspModeAnalyzer:

    """
    从 grasp_planner.py 中提取的场景级抓取模式分析器。

    实现流程：
      1. 从箱体 OBB 中提取 center / axes / extents
      2. 根据 extents 判断长轴与短轴
      3. 对其他箱体逐个做射线检测，得到四向遮挡状态
      4. 根据遮挡状态判断 both / left / right / none
    """

    def __init__(self, clearance_margin: float = 60.0):

        self.logger = logging.getLogger(__name__)
        self.clearance_margin = clearance_margin

    def _extract_axis_info(self, box: SceneBox) -> AxisInfo:

        """根据 OBB 的 extents 和 axes 提取长轴/短轴信息。"""

        xy_extents = box.extents[:2]

        if xy_extents[0] > xy_extents[1]:
            long_idx = 0
            short_idx = 1
        else:
            long_idx = 1
            short_idx = 0

        return AxisInfo(
            long_idx=long_idx,
            short_idx=short_idx,
            long_half_len=float(box.extents[long_idx]),
            short_half_len=float(box.extents[short_idx]),
            long_axis_vec=box.axes[:, long_idx].copy(),
            short_axis_vec=box.axes[:, short_idx].copy(),
        )

    def _ray_intersects_obb(
        self,
        ray_origin: np.ndarray,
        ray_dir: np.ndarray,
        box: SceneBox,
    ) -> Optional[float]:

        """计算射线与 OBB 的交点距离；无交点时返回 None。"""

        local_origin = (ray_origin - box.center) @ box.axes
        local_dir = ray_dir @ box.axes

        t_min = -float("inf")
        t_max = float("inf")

        for i in range(3):
            axis_len = box.extents[i]

            if abs(local_dir[i]) < 1e-6:
                if local_origin[i] < -axis_len or local_origin[i] > axis_len:
                    return None
                continue

            t1 = (-axis_len - local_origin[i]) / local_dir[i]
            t2 = (axis_len - local_origin[i]) / local_dir[i]

            if t1 > t2:
                t1, t2 = t2, t1

            t_min = max(t_min, t1)
            t_max = min(t_max, t2)

            if t_min > t_max:
                return None

            if t_max < 0:
                return None

        return t_min if t_min > 0 else 0.0

    def _analyze_block_status(
        self,
        current_box: SceneBox,
        other_boxes: List[SceneBox],
    ) -> Tuple[AxisInfo, BlockStatus]:

        """分析目标箱体在四个方向上的遮挡状态。"""

        axis_info = self._extract_axis_info(current_box)
        block_status = BlockStatus()

        check_dist_long = axis_info.long_half_len + self.clearance_margin
        check_dist_short = axis_info.short_half_len + self.clearance_margin + 100.0

        for other in other_boxes:
            if other.name == current_box.name:
                continue

            if not block_status.short1_blocked:
                dist = self._ray_intersects_obb(current_box.center, axis_info.long_axis_vec, other)
                if dist is not None and dist < check_dist_long:
                    block_status.short1_blocked = True

            if not block_status.short2_blocked:
                dist = self._ray_intersects_obb(current_box.center, -axis_info.long_axis_vec, other)
                if dist is not None and dist < check_dist_long:
                    block_status.short2_blocked = True

            if not block_status.long1_blocked:
                dist = self._ray_intersects_obb(current_box.center, axis_info.short_axis_vec, other)
                if dist is not None and dist < check_dist_short:
                    block_status.long1_blocked = True

            if not block_status.long2_blocked:
                dist = self._ray_intersects_obb(current_box.center, -axis_info.short_axis_vec, other)
                if dist is not None and dist < check_dist_short:
                    block_status.long2_blocked = True

            if (
                block_status.short1_blocked
                and block_status.short2_blocked
                and block_status.long1_blocked
                and block_status.long2_blocked
            ):
                break

        return axis_info, block_status

    def _determine_grasp_mode(
        self,
        axis_info: AxisInfo,
        block_status: BlockStatus,
        y_vec: np.ndarray,
    ) -> Tuple[str, bool, bool]:

        """根据长短轴信息和遮挡状态判断抓取模式。"""

        long_side_exposed = (not block_status.long1_blocked) or (not block_status.long2_blocked)
        if not long_side_exposed:
            return "none", False, False

        is_dual = (not block_status.short1_blocked) and (not block_status.short2_blocked)
        is_single = ((not block_status.short1_blocked) and block_status.short2_blocked) or (
            block_status.short1_blocked and (not block_status.short2_blocked)
        )

        if is_dual:
            return "both", True, False

        if not is_single:
            return "none", False, False

        grasp_mode = self.determine_grasp_mode_from_block_status(
            short1_blocked=block_status.short1_blocked,
            short2_blocked=block_status.short2_blocked,
            long1_blocked=block_status.long1_blocked,
            long2_blocked=block_status.long2_blocked,
            long_axis_vec=axis_info.long_axis_vec,
            y_vec=y_vec,
        )
        return grasp_mode, False, True

    def _build_grasp_pose_candidates(
        self,
        current_box: SceneBox,
        axis_info: AxisInfo,
        block_status: BlockStatus,
    ) -> List[Tuple[str, np.ndarray]]:

        """根据长边可达方向生成抓取候选点。"""

        grasp_targets: List[Tuple[str, np.ndarray]] = []
        approach_dist = axis_info.short_half_len + 500.0

        if not block_status.long1_blocked:
            grasp_targets.append(("Front", current_box.center + axis_info.short_axis_vec * approach_dist))

        if not block_status.long2_blocked:
            grasp_targets.append(("Back", current_box.center - axis_info.short_axis_vec * approach_dist))

        grasp_targets.sort(key=lambda item: np.linalg.norm(item[1][:2]))
        return grasp_targets

    def analyze_box(
        self,
        current_box: SceneBox,
        other_boxes: List[SceneBox],
    ) -> GraspModeAnalysisResult:

        """对单个箱体完成完整抓取模式分析。"""

        axis_info, block_status = self._analyze_block_status(current_box, other_boxes)

        grasp_targets = self._build_grasp_pose_candidates(current_box, axis_info, block_status)
        if not grasp_targets:
            return GraspModeAnalysisResult(
                box_name=current_box.name,
                grasp_mode="none",
                target_label=None,
                grasp_pos=None,
                grasp_yaw=None,
                long_side_exposed=False,
                is_dual=False,
                is_single=False,
                block_status=block_status,
                axis_info=axis_info,
            )

        target_label, target_pos = grasp_targets[0]
        forward_vec = current_box.center - target_pos
        forward_vec[2] = 0.0

        norm = np.linalg.norm(forward_vec)
        if norm > 1e-6:
            forward_vec = forward_vec / norm
        else:
            forward_vec = np.array([1.0, 0.0, 0.0])

        z_vec = np.array([0.0, 0.0, 1.0])
        y_vec = np.cross(z_vec, forward_vec)

        grasp_mode, is_dual, is_single = self._determine_grasp_mode(axis_info, block_status, y_vec)
        long_side_exposed = (not block_status.long1_blocked) or (not block_status.long2_blocked)
        grasp_yaw = float(np.arctan2(forward_vec[1], forward_vec[0]) * 180.0 / np.pi)

        return GraspModeAnalysisResult(
            box_name=current_box.name,
            grasp_mode=grasp_mode,
            target_label=target_label,
            grasp_pos=target_pos,
            grasp_yaw=grasp_yaw,
            long_side_exposed=long_side_exposed,
            is_dual=is_dual,
            is_single=is_single,
            block_status=block_status,
            axis_info=axis_info,
        )
    
    def determine_grasp_mode_from_block_status(self,
        short1_blocked: bool,
        short2_blocked: bool,
        long1_blocked: bool,
        long2_blocked: bool,
        long_axis_vec: np.ndarray,
        y_vec: Optional[np.ndarray] = None,
    ) -> str:
        """
        根据四向遮挡状态直接判断抓取模式。

        Returns:
            "both" / "left" / "right" / "none"
        """

        if y_vec is None:
            y_vec = np.array([0.0, 1.0, 0.0])

        long_side_exposed = (not long1_blocked) or (not long2_blocked)
        if not long_side_exposed:
            logger.warning("长边完全被遮挡，无法抓取")
            return "none"

        is_dual = (not short1_blocked) and (not short2_blocked)
        is_single = ((not short1_blocked) and short2_blocked) or (
            short1_blocked and (not short2_blocked)
        )

        if not (is_dual or is_single):
            logger.warning("既不是双手也不是单手模式，无法抓取")
            return "none"

        if is_dual:
            logger.info("判断结果：双手模式 (both)")
            return "both"

        dot_product = np.dot(long_axis_vec[:2], y_vec[:2])

        if not short1_blocked:
            if dot_product > 0:
                logger.info(f"判断结果：左手模式 (left)，dot_product={dot_product:.4f}")
                return "left"
            logger.info(f"判断结果：右手模式 (right)，dot_product={dot_product:.4f}")
            return "right"

        if -dot_product > 0:
            logger.info(f"判断结果：左手模式 (left)，-dot_product={-dot_product:.4f}")
            return "left"

        logger.info(f"判断结果：右手模式 (right)，-dot_product={-dot_product:.4f}")
        return "right"

    def build_scene_box(self, name: str, center: List[float], axes: List[List[float]], extents: List[float]) -> SceneBox:
        """便捷函数：从基础字段构造 SceneBox。"""
        return SceneBox(name=name, center=np.array(center), axes=np.array(axes), extents=np.array(extents))

    def analyze_scene(
        self,
        boxes: List[SceneBox],
    ) -> List[GraspModeAnalysisResult]:

        """对整场景箱体逐个完成抓取模式分析。"""

        results: List[GraspModeAnalysisResult] = []

        for current_box in boxes:
            other_boxes = [box for box in boxes if box.name != current_box.name]
            results.append(self.analyze_box(current_box, other_boxes))

        return results

class GraspImageProcessor:
    """
    图像 -> 点云/OBB -> 抓取模式 的处理入口。

    对外保持 Galaxy_joint 风格：
      1. 从图像中得到掩码
      2. 从掩码与深度图生成点云
      3. 从点云生成 SceneBox
      4. 调用 GraspModeAnalyzer 输出抓取模式
    """

    def __init__(self, config: Optional[ImageProcessingConfig] = None):
        self.config = config or ImageProcessingConfig()
        self.analyzer = GraspModeAnalyzer(clearance_margin=self.config.clearance_margin)

    def _yolo_segment(self, color_img: np.ndarray) -> Dict[str, np.ndarray]:
        """使用 YOLO 分割图像，返回 mask 字典。"""

        if not os.path.exists(self.config.yolo_model_path):
            logger.error(f"模型文件不存在: {self.config.yolo_model_path}")
            return {}

        model = YOLO(self.config.yolo_model_path)
        results = model(color_img, conf=self.config.yolo_conf_threshold, verbose=False)[0]

        masks_dict: Dict[str, np.ndarray] = {}
        if results.masks is None:
            return masks_dict

        masks = results.masks.data.cpu().numpy()
        cls_ids = results.boxes.cls.cpu().numpy().astype(int)
        names = results.names
        h, w = color_img.shape[:2]

        for i in range(len(masks)):
            mask_resized = cv2.resize(masks[i], (w, h)).astype(np.uint8)
            mask_binary = (mask_resized > 0).astype(np.uint8) * 255
            label = names[cls_ids[i]]
            masks_dict[f"{label}_{i}"] = mask_binary

        return masks_dict

    def _generate_point_cloud(self, depth_img: np.ndarray, mask: np.ndarray) -> Optional[np.ndarray]:
        """由深度图与掩码反投影生成点云。"""

        y_coords, x_coords = np.where(mask > 0)
        if len(x_coords) == 0:
            return None

        depths = depth_img[y_coords, x_coords].astype(np.float32)
        valid_mask = (depths > 0) & (depths < 10000)
        x_coords = x_coords[valid_mask]
        y_coords = y_coords[valid_mask]
        depths = depths[valid_mask]

        if len(depths) == 0:
            return None

        x_3d = (x_coords - self.config.cx) * depths / self.config.fx
        y_3d = (y_coords - self.config.cy) * depths / self.config.fy
        z_3d = depths
        return np.column_stack([x_3d, y_3d, z_3d])
    
    @staticmethod
    def from_points(
        points: np.ndarray,
        denoise: bool = True,
        nb_neighbors: int = 20,
        std_ratio: float = 2.0,
    ) -> Optional[Tuple[np.ndarray, np.ndarray, np.ndarray]]:
        """从点云构建 center / axes / extents。"""

        if len(points) < 4:
            return None

        if denoise:
            points = GraspImageProcessor.denoise_points(points, nb_neighbors, std_ratio)
            if len(points) < 4:
                return None

        points_2d = points[:, :2].astype(np.float32)
        rect = cv2.minAreaRect(points_2d)
        (_, _), (_, _), _ = rect
        box_2d = cv2.boxPoints(rect)

        edge1 = box_2d[1] - box_2d[0]
        edge2 = box_2d[2] - box_2d[1]

        if np.linalg.norm(edge1) > np.linalg.norm(edge2):
            axis_x = edge1 / np.linalg.norm(edge1)
            axis_y = np.array([-axis_x[1], axis_x[0]])
            extents_x = np.linalg.norm(edge1) / 2.0
            extents_y = np.linalg.norm(edge2) / 2.0
        else:
            axis_x = edge2 / np.linalg.norm(edge2)
            axis_y = np.array([-axis_x[1], axis_x[0]])
            extents_x = np.linalg.norm(edge2) / 2.0
            extents_y = np.linalg.norm(edge1) / 2.0

        axes = np.eye(3)
        axes[0, 0], axes[1, 0] = axis_x[0], axis_x[1]
        axes[0, 1], axes[1, 1] = axis_y[0], axis_y[1]

        z_min = np.min(points[:, 2])
        z_max = np.max(points[:, 2])
        z_center = (z_min + z_max) / 2.0
        z_extent = (z_max - z_min) / 2.0

        center = np.array([rect[0][0], rect[0][1], z_center])
        extents = np.array([extents_x, extents_y, z_extent])
        return center, axes, extents

    @staticmethod
    def denoise_points(points: np.ndarray, nb_neighbors: int, std_ratio: float) -> np.ndarray:
        """使用统计滤波去除离群点。"""

        if len(points) < nb_neighbors:
            return points

        try:

            nbrs = NearestNeighbors(n_neighbors=nb_neighbors + 1).fit(points)
            distances, _ = nbrs.kneighbors(points)
            distances = distances[:, 1:]
            mean_dist = distances.mean(axis=1)

            global_mean = mean_dist.mean()
            global_std = mean_dist.std()
            thresh = global_mean + std_ratio * global_std
            return points[mean_dist < thresh]
        except ImportError:
            logger.warning("sklearn 不可用，跳过去噪")
            return points
        
    def grasp_mode_analysis(self, color_img: np.ndarray, depth_img: np.ndarray, masks: Optional[Dict[str, np.ndarray]] = None) -> Dict[str, GraspModeAnalysisResult]:
        
        """处理图像并输出每个目标的抓取模式分析结果。"""

        if len(depth_img.shape) == 3 and depth_img.shape[2] == 1:
            depth_img = depth_img.squeeze(axis=2)

        if masks is None:
            masks = self._yolo_segment(color_img)

        if not masks:
            logger.warning("未检测到任何目标")
            return {}

        scene_boxes: List[SceneBox] = []
        for box_name, mask in masks.items():
            points = self._generate_point_cloud(depth_img, mask)
            if points is None or len(points) < self.config.min_points_threshold:
                logger.warning(f"{box_name} 点云点数不足")
                continue

            obb_result = self.from_points(
                points,
                denoise=self.config.denoise,
                nb_neighbors=self.config.denoise_neighbors,
                std_ratio=self.config.denoise_std_ratio,
            )
            if obb_result is None:
                logger.warning(f"{box_name} OBB 构建失败")
                continue

            center, axes, extents = obb_result
            scene_boxes.append(
                SceneBox(
                    name=box_name,
                    center=center,
                    axes=axes,
                    extents=extents,
                )
            )

        results: Dict[str, GraspModeAnalysisResult] = {}
        for i, target_box in enumerate(scene_boxes):
            other_boxes = [box for j, box in enumerate(scene_boxes) if j != i]
            results[target_box.name] = self.analyzer.analyze_box(target_box, other_boxes)

        return results