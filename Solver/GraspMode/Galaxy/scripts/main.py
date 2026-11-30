"""
main.py  —  graspSequence 原子能力入口
从 flow_v6_3.py 中提取双手 / 左手 / 右手模式下的纯抓取序列。
对外提供统一的 GraspSolver 类（entry_point，与 yaml 对应），
内部逻辑全部委托给 utils_GraspSequence.GraspSequenceSolver。
"""

import logging, os, sys, cv2
import numpy as np
from typing import Any, Dict, List, Optional, Tuple

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..', 'Utils'))
from Utils import GraspImageProcessor, ImageProcessingConfig, GraspModeAnalyzer, build_scene_box

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class GraspMode:

    def __init__(self,debug: bool = False, fx=385.78, fy=385.22, cx=327.58, cy=238.69):

        if debug:
            logging.getLogger().setLevel(logging.DEBUG)

        self.analyzer = GraspModeAnalyzer()
        self.image_processor = GraspImageProcessor(config=ImageProcessingConfig(fx=fx,fy=fy,cx=cx,cy=cy))

    # 抓取序列提取入口
    def Get_Grasp_Mode(
        self,
        color_path: Optional[str] = None,
        depth_path: Optional[str] = None,
    ) -> Optional[Any]:

        """按抓取模式统一提取抓取序列。"""
        
        color_img = cv2.imread(color_path)
        depth_img = cv2.imread(depth_path, cv2.IMREAD_UNCHANGED)

        if color_img is not None and depth_img is not None:
            
            image_results = self.image_processor.grasp_mode_analysis(color_img, depth_img)

            grasp_mode = image_results.grasp_mode
            logger.info(f"从图像分析得到的抓取模式: {grasp_mode}")
            return grasp_mode
            
        else:
            logger.error("无法读取图像文件，无法分析抓取模式")
            return None

if __name__ == "__main__":

    # 示例 2：使用手工构造 SceneBox 演示判断逻辑
    # -----------------------------------------------------------------
    planner = GraspMode(debug=True)
    logger.info("\n【示例 2】手工构造场景进行模式分析")
    
    analyzer = planner.analyzer
    
    logger.info("\n【场景 1】双手模式 - 完全暴露")
    box_1 = build_scene_box(
        name="box_1",
        center=[0.65, 0.0, 0.36],
        axes=[[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
        extents=[0.2, 0.15, 0.1],
    )
    result_1 = analyzer.analyze_box(box_1, [])
    logger.info(f"  识别的抓取模式: {result_1.grasp_mode}")
    logger.info(
        f"  遮挡状态: short1={result_1.block_status.short1_blocked}, "
        f"short2={result_1.block_status.short2_blocked}, "
        f"long1={result_1.block_status.long1_blocked}, "
        f"long2={result_1.block_status.long2_blocked}"
    )
    
    logger.info("\n【场景 2】左手模式 - 部分遮挡")
    box_2_main = build_scene_box(
        name="box_2_main",
        center=[0.65, 0.0, 0.36],
        axes=[[0.0, 1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]],
        extents=[0.2, 0.15, 0.1],
    )
    box_2_obstacle = build_scene_box(
        name="box_2_obstacle",
        center=[0.65, -0.3, 0.36],
        axes=[[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
        extents=[0.2, 0.1, 0.1],
    )
    result_2 = analyzer.analyze_box(box_2_main, [box_2_obstacle])
    logger.info(f"  识别的抓取模式: {result_2.grasp_mode}")
    logger.info(
        f"  遮挡状态: short1={result_2.block_status.short1_blocked}, "
        f"short2={result_2.block_status.short2_blocked}, "
        f"long1={result_2.block_status.long1_blocked}, "
        f"long2={result_2.block_status.long2_blocked}"
    )