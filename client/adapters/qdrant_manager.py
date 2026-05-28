from typing import Dict, List, Optional

from qdrant_client import QdrantClient
from qdrant_client.http import models
from qdrant_client.http.models import Distance, PointStruct, VectorParams

from client.config import Config


class QdrantManager:
    """Qdrant 数据库管理器"""

    def __init__(self):
        self.client = QdrantClient(host=Config.QDRANT_HOST, port=Config.QDRANT_PORT)
        self.collection_name = Config.COLLECTION_NAME
        self.vector_size = Config.VECTOR_SIZE

    def ensure_collection_exists(self) -> bool:
        """确保集合存在，如果不存在则自动创建"""
        try:
            # 检查集合是否已存在
            collections = self.client.get_collections()
            collection_names = [col.name for col in collections.collections]

            if self.collection_name in collection_names:
                return True

            # 集合不存在，创建新集合
            print(f"集合 '{self.collection_name}' 不存在，正在自动创建...")

            self.client.create_collection(
                collection_name=self.collection_name,
                vectors_config=VectorParams(size=self.vector_size, distance=Distance.COSINE),
            )
            print(f"成功创建集合 '{self.collection_name}'")
            return True

        except Exception as e:
            print(f"创建集合失败: {e}")
            return False

    def create_collection(self) -> bool:
        """创建向量集合（显式创建）"""
        return self.ensure_collection_exists()

    def delete_collection(self) -> bool:
        """删除向量集合"""
        try:
            self.client.delete_collection(self.collection_name)
            print(f"成功删除集合 '{self.collection_name}'")
            return True
        except Exception as e:
            print(f"删除集合失败: {e}")
            return False

    def insert_points(self, points: List[PointStruct]) -> bool:
        """批量插入向量点"""
        try:
            # 确保集合存在
            if not self.ensure_collection_exists():
                return False

            self.client.upsert(collection_name=self.collection_name, points=points)
            print(f"成功插入 {len(points)} 个向量点")
            return True
        except Exception as e:
            print(f"插入向量点失败: {e}")
            return False

    def insert_single_point(self, point: PointStruct) -> bool:
        """插入单个向量点"""
        try:
            # 确保集合存在
            if not self.ensure_collection_exists():
                return False

            self.client.upsert(collection_name=self.collection_name, points=[point])
            return True
        except Exception as e:
            print(f"插入向量点失败: {e}")
            return False

    def search_by_vector(
        self,
        vector: List[float],
        top_k: int = None,
        score_threshold: float = None,
        candidate_k: int = None,
    ) -> List[Dict]:
        """根据向量搜索相似图片"""
        try:
            # 确保集合存在
            if not self.ensure_collection_exists():
                print("集合不存在，无法进行搜索")
                return []

            search_params = models.SearchParams(hnsw_ef=128)
            limit = candidate_k or top_k or Config.DEFAULT_TOP_K

            # 使用正确的搜索方法
            try:
                # 方法1: query_points (推荐)
                try:
                    results = self.client.query_points(
                        collection_name=self.collection_name,
                        query=vector,
                        limit=limit,
                        with_payload=True,
                        with_vectors=False,
                        search_params=search_params,
                    )
                except TypeError:
                    results = self.client.query_points(
                        collection_name=self.collection_name,
                        query=vector,
                        limit=limit,
                        with_payload=True,
                        with_vectors=False,
                    )
            except AttributeError:
                try:
                    # 方法2: query (备用)
                    try:
                        results = self.client.query(
                            collection_name=self.collection_name,
                            query=vector,
                            limit=limit,
                            with_payload=True,
                            with_vectors=False,
                            search_params=search_params,
                        )
                    except TypeError:
                        results = self.client.query(
                            collection_name=self.collection_name,
                            query=vector,
                            limit=limit,
                            with_payload=True,
                            with_vectors=False,
                        )
                except AttributeError:
                    raise Exception("Qdrant客户端不支持搜索方法")

            # 转换为字典格式 (处理不同的返回格式)
            formatted_results = []

            # 检查返回结果的类型
            if hasattr(results, "points"):
                # 如果有points属性
                for result in results.points:
                    formatted_results.append(
                        {"id": result.id, "score": result.score, "payload": result.payload}
                    )
            elif isinstance(results, list):
                # 如果直接是列表
                for result in results:
                    if hasattr(result, "id"):
                        formatted_results.append(
                            {"id": result.id, "score": result.score, "payload": result.payload}
                        )
                    elif isinstance(result, tuple) and len(result) >= 2:
                        # 处理tuple格式 (id, score) 或 (id, score, payload)
                        formatted_results.append(
                            {
                                "id": result[0],
                                "score": result[1],
                                "payload": result[2] if len(result) > 2 else {},
                            }
                        )

            # 应用相似度阈值过滤（仅在指定时生效）
            if score_threshold is not None:
                formatted_results = [
                    item
                    for item in formatted_results
                    if float(item.get("score", 0.0)) >= float(score_threshold)
                ]

            return formatted_results

        except Exception as e:
            print(f"向量搜索失败: {e}")
            return []

    def get_collection_info(self) -> Optional[Dict]:
        """获取集合信息"""
        try:
            info = self.client.get_collection(self.collection_name)

            # 安全地获取属性，处理不同版本的可能差异
            vectors_count = getattr(info, "vectors_count", 0) or getattr(info, "points_count", 0)
            segments_count = getattr(info, "segments_count", 0) or getattr(info, "segment_count", 0)
            status = getattr(info, "status", "unknown") or "green"

            # 处理config属性
            config = getattr(info, "config", None)
            if config and hasattr(config, "params") and hasattr(config.params, "vectors"):
                vector_size = getattr(config.params.vectors, "size", self.vector_size)
                distance = getattr(config.params.vectors, "distance", "COSINE")
            else:
                vector_size = self.vector_size
                distance = "COSINE"

            return {
                "vectors_count": vectors_count,
                "segments_count": segments_count,
                "status": status,
                "vector_size": vector_size,
                "distance": distance,
            }
        except Exception as e:
            error_msg = str(e).lower()
            # 如果集合不存在，自动创建并返回信息
            if "doesn't exist" in error_msg or "not found" in error_msg:
                print(f"集合 '{self.collection_name}' 不存在，正在自动创建...")
                if self.ensure_collection_exists():
                    # 重新获取集合信息
                    return self.get_collection_info()
                else:
                    return None
            print(f"获取集合信息失败: {e}")
            return None

    def point_exists(self, point_id: str) -> bool:
        """检查向量点是否存在"""
        try:
            # 确保集合存在
            if not self.ensure_collection_exists():
                return False

            points = self.client.retrieve(collection_name=self.collection_name, ids=[point_id])
            return len(points) > 0
        except Exception:
            return False

    def delete_point(self, point_id: str) -> bool:
        """删除指定的向量点"""
        try:
            # 确保集合存在
            if not self.ensure_collection_exists():
                return False

            self.client.delete(
                collection_name=self.collection_name,
                points_selector=models.PointIdsList(points=[point_id]),
            )
            return True
        except Exception as e:
            print(f"删除向量点失败: {e}")
            return False

    def clear_collection(self) -> bool:
        """清空集合中的所有向量"""
        try:
            # 确保集合存在
            if not self.ensure_collection_exists():
                return False

            # 删除所有点
            self.client.delete(
                collection_name=self.collection_name,
                points_selector=models.FilterSelector(filter=models.Filter()),
            )
            print(f"成功清空集合 '{self.collection_name}'")
            return True
        except Exception as e:
            print(f"清空集合失败: {e}")
            return False
