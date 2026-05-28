import logging
import os
import uuid
from datetime import datetime
from pathlib import Path
from typing import Dict, Tuple, Union

from qdrant_client.http.models import PointStruct

from client.adapters.model_client import MultimodalModelClient
from client.adapters.qdrant_manager import QdrantManager
from client.config import Config
from client.processing.cover_group_parser import build_group_bbox_map
from client.processing.image_processor import ImageProcessor

logger = logging.getLogger(__name__)


class ImageIndexer:
    """图片索引器，负责将图片提取特征并存储到向量数据库"""

    def __init__(self):
        self.image_processor = ImageProcessor()
        self.model_client = MultimodalModelClient()
        self.qdrant_manager = QdrantManager()

    @staticmethod
    def _resolve_covergroup_cfg_path(
        image_dir: str, covergroup_cfg_path: Union[str, Path, None] = None
    ) -> Path:
        """解析 CoverGroup.cfg 路径，优先显式传参，其次图片目录父目录，最后回退配置。"""
        if covergroup_cfg_path:
            return Path(covergroup_cfg_path)

        if image_dir:
            return Path(image_dir).parent / "CoverGroup.cfg"

        return Path(Config.COVERGROUP_CFG_PATH)

    def index_images(
        self,
        image_dir: str = None,
        batch_size: int = 50,
        covergroup_cfg_path: Union[str, Path, None] = None,
    ) -> Tuple[int, int]:
        """索引指定目录下的所有图片"""
        image_dir = image_dir or Config.IMAGE_DIR
        resolved_covergroup_cfg_path = self._resolve_covergroup_cfg_path(
            image_dir, covergroup_cfg_path
        )
        try:
            group_bbox_map = build_group_bbox_map(resolved_covergroup_cfg_path)
        except Exception as e:
            logger.warning(f"构建 bbox 映射失败 ({resolved_covergroup_cfg_path}): {e}，继续索引")
            group_bbox_map = {}
        print(f"开始索引目录: {image_dir}")

        # 测试模型连接
        if not self.model_client.test_connection():
            raise Exception("模型连接失败，请检查API服务是否正常运行")

        # 扫描图片文件
        image_files = self.image_processor.scan_image_directory(image_dir)
        if not image_files:
            print("未找到任何图片文件")
            return 0, 0

        # 验证图片文件
        valid_images = self.image_processor.batch_validate_images(image_files)
        if not valid_images:
            print("没有有效的图片文件")
            return 0, 0

        # 确保Qdrant集合存在
        if not self.qdrant_manager.ensure_collection_exists():
            raise Exception("创建Qdrant集合失败")

        # 批量处理和索引
        success_count = 0
        error_count = 0

        for i in range(0, len(valid_images), batch_size):
            batch = valid_images[i : i + batch_size]
            batch_number = i // batch_size + 1
            batch_count = (len(valid_images) + batch_size - 1) // batch_size
            print(f"正在处理批次 {batch_number}/{batch_count}")

            points = []
            for image_info in batch:
                try:
                    # 获取图片向量
                    embedding = self.model_client.encode_image(image_info["path"])

                    # 验证向量质量
                    if not self.model_client.validate_embedding(embedding):
                        print(f"跳过质量不佳的图片: {image_info['path']}")
                        error_count += 1
                        continue

                    # 计算 bbox 元数据
                    image_file_name = Path(image_info["path"]).stem
                    bbox_width, bbox_height = group_bbox_map.get(image_file_name, (0, 0))

                    bbox_area = (
                        bbox_width * bbox_height if bbox_width > 0 and bbox_height > 0 else 0
                    )
                    bbox_aspect_ratio = (bbox_width / bbox_height) if bbox_height > 0 else 0.0

                    # 创建向量点
                    point_id = str(uuid.uuid4())
                    point = PointStruct(
                        id=point_id,
                        vector=embedding,
                        payload={
                            "image_path": image_info["path"],
                            "image_name": image_info["name"],
                            "image_id": self.image_processor.create_image_id(
                                image_info["path"], base_dir=image_dir
                            ),
                            "file_size": image_info["size"],
                            "image_format": image_info["extension"],
                            "width": image_info.get("width"),
                            "height": image_info.get("height"),
                            "mode": image_info.get("mode"),
                            # 新增 bbox 字段
                            "cover_group_name": image_file_name,
                            "bbox_width": bbox_width,
                            "bbox_height": bbox_height,
                            "bbox_area": bbox_area,
                            "bbox_aspect_ratio": bbox_aspect_ratio,
                            "indexed_at": str(datetime.now()),
                        },
                    )
                    points.append(point)

                except Exception as e:
                    print(f"索引图片失败 {image_info['path']}: {e}")
                    logger.exception(f"索引图片异常: {image_info['path']}")
                    error_count += 1

            # 批量插入到Qdrant
            if points:
                if self.qdrant_manager.insert_points(points):
                    success_count += len(points)
                    print(f"成功插入 {len(points)} 个向量点")
                else:
                    error_count += len(points)

        print(f"索引完成! 成功: {success_count}, 失败: {error_count}")
        return success_count, error_count

    def index_single_image(self, image_path: str) -> bool:
        """索引单个图片"""
        try:
            # 获取图片向量
            embedding = self.model_client.encode_image(image_path)

            # 验证向量质量
            if not self.model_client.validate_embedding(embedding):
                print(f"图片向量质量不佳，跳过: {image_path}")
                return False

            # 创建向量点
            point_id = str(uuid.uuid4())
            point = PointStruct(
                id=point_id,
                vector=embedding,
                payload={
                    "image_path": image_path,
                    "image_name": os.path.basename(image_path),
                    "image_id": self.image_processor.create_image_id(image_path),
                    "indexed_at": str(datetime.now()),
                },
            )

            # 插入到数据库
            return self.qdrant_manager.insert_single_point(point)

        except Exception as e:
            print(f"索引单张图片失败 {image_path}: {e}")
            return False

    def reindex_all_images(
        self,
        image_dir: str = None,
        covergroup_cfg_path: Union[str, Path, None] = None,
    ) -> Tuple[int, int]:
        """重新索引所有图片（先清空数据库）"""
        print("开始重新索引所有图片...")

        # 清空数据库
        self.qdrant_manager.clear_collection()

        # 重新索引
        return self.index_images(image_dir, covergroup_cfg_path=covergroup_cfg_path)

    def get_indexing_progress(self) -> Dict:
        """获取索引进度信息"""
        collection_info = self.qdrant_manager.get_collection_info()

        if collection_info:
            return {
                "total_vectors": collection_info["vectors_count"],
                "collection_status": collection_info["status"],
                "vector_size": collection_info["vector_size"],
                "distance_metric": collection_info["distance"],
            }
        else:
            return {
                "total_vectors": 0,
                "collection_status": "unknown",
                "vector_size": Config.VECTOR_SIZE,
                "distance_metric": "COSINE",
            }
