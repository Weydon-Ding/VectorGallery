import io
from typing import Dict, List, Union

from PIL import Image

from client.adapters.model_client import MultimodalModelClient
from client.adapters.qdrant_manager import QdrantManager
from client.config import Config


class SearchEngine:
    """搜索引擎，支持文本搜图和图片搜图"""

    def __init__(self):
        self.model_client = MultimodalModelClient()
        self.qdrant_manager = QdrantManager()

    @staticmethod
    def _build_similarity_levels(calibrated_score: float) -> str:
        """将校准分映射到可读分档"""
        if calibrated_score >= 80:
            return "strong"
        if calibrated_score >= 50:
            return "medium"
        return "weak"

    def _apply_percentile_calibration(
        self, results: List[Dict], score_key: str = "score"
    ) -> List[Dict]:
        """对结果应用分位数校准，便于拉开可读分数"""
        if not results:
            return results

        sorted_with_idx = sorted(
            enumerate(results), key=lambda x: float(x[1].get(score_key, 0.0)), reverse=True
        )

        n = len(sorted_with_idx)
        calibrated_by_index = {}
        for rank, (original_idx, _) in enumerate(sorted_with_idx):
            if n == 1:
                percentile = 100.0
            else:
                percentile = 100.0 * (1.0 - rank / (n - 1))
            calibrated_by_index[original_idx] = round(percentile, 2)

        for idx, result in enumerate(results):
            raw_score = float(result.get(score_key, 0.0))
            calibrated_score = calibrated_by_index[idx]
            next_score = (
                float(results[idx + 1].get(score_key, 0.0)) if idx + 1 < len(results) else 0.0
            )
            result["raw_score"] = round(raw_score, 6)
            result["calibrated_score"] = calibrated_score
            result["similarity_level"] = self._build_similarity_levels(calibrated_score)
            result["score_gap"] = round(max(0.0, raw_score - next_score), 6)

        return results

    def _compute_size_score(
        self,
        candidate_width: int,
        candidate_height: int,
        target_width: int,
        target_height: int,
        alpha: float = 2.0,
        beta: float = 3.0,
    ) -> float:
        """
        计算尺寸匹配分。
        返回 0-1，越接近 1 表示尺寸越匹配。
        """
        import math

        if target_width <= 0 or target_height <= 0:
            return 0.0

        if candidate_width <= 0 or candidate_height <= 0:
            return 0.0

        candidate_area = candidate_width * candidate_height
        target_area = target_width * target_height

        delta_area = abs(candidate_area - target_area) / target_area

        candidate_ratio = candidate_width / candidate_height if candidate_height > 0 else 1.0
        target_ratio = target_width / target_height

        delta_ratio = (
            abs(candidate_ratio - target_ratio) / target_ratio if target_ratio > 0 else 0.0
        )

        size_score = 0.5 * (math.exp(-alpha * delta_area) + math.exp(-beta * delta_ratio))

        return max(0.0, min(1.0, size_score))

    def _apply_size_filter_and_rerank(
        self,
        results: list,
        target_width: int = 0,
        target_height: int = 0,
        size_tolerance: float = 50.0,
        semantic_weight: float = 0.7,
        size_weight: float = 0.3,
    ) -> list:
        """
        强约束过滤 + 综合分重排。

        流程：
        1. 若 size_weight<=0 或 size_tolerance<=0，关闭硬过滤并返回原结果
        2. 宽高独立启用过滤：width 条件与 height 条件互不依赖
        3. 强约束过滤：仅对启用的维度进行容差筛选
        4. 对剩余候选计算综合分：semantic + size
        5. 重排返回

        参数说明：
        - size_tolerance: 0=不限制, >0=允许的偏差像素数
          例如: size_tolerance=100 表示宽高分别在 [target_width-100, target_width+100] 范围内
        """
        # 关闭硬过滤：size_weight=0 或 size_tolerance=0
        if size_weight <= 0 or size_tolerance <= 0:
            return results

        enable_width_filter = target_width > 0
        enable_height_filter = target_height > 0

        # 两个维度都未启用时，直接返回
        if not enable_width_filter and not enable_height_filter:
            return results

        # 第 1 步：强约束过滤
        min_width = target_width - size_tolerance if enable_width_filter else None
        max_width = target_width + size_tolerance if enable_width_filter else None
        min_height = target_height - size_tolerance if enable_height_filter else None
        max_height = target_height + size_tolerance if enable_height_filter else None

        filtered = []
        for result in results:
            payload = result.get("payload", {}) or {}
            bbox_w = payload.get("bbox_width", 0)
            bbox_h = payload.get("bbox_height", 0)

            # 仅对启用过滤的维度进行校验
            if enable_width_filter:
                if bbox_w <= 0:
                    continue
                if bbox_w < min_width or bbox_w > max_width:
                    continue

            if enable_height_filter:
                if bbox_h <= 0:
                    continue
                if bbox_h < min_height or bbox_h > max_height:
                    continue

            filtered.append(result)

        if not filtered:
            return []

        # 第 2 步：计算综合分并重排
        size_score_enabled = target_width > 0 and target_height > 0
        effective_size_weight = size_weight if size_score_enabled else 0.0
        total_weight = semantic_weight + effective_size_weight
        if total_weight <= 0:
            semantic_weight, effective_size_weight = 1.0, 0.0
            total_weight = 1.0

        w_sem = semantic_weight / total_weight
        w_size = effective_size_weight / total_weight

        for result in filtered:
            payload = result.get("payload", {}) or {}
            semantic_score = result.get("score", 0.0)
            bbox_w = payload.get("bbox_width", 0)
            bbox_h = payload.get("bbox_height", 0)

            if size_score_enabled:
                size_score = self._compute_size_score(
                    bbox_w,
                    bbox_h,
                    target_width,
                    target_height,
                    alpha=Config.SIZE_SCORE_ALPHA,
                    beta=Config.SIZE_SCORE_BETA,
                )
            else:
                size_score = 0.0

            final_score = w_sem * semantic_score + w_size * size_score

            result["size_score"] = round(size_score, 4)
            result["final_score"] = round(final_score, 4)
            result["score"] = final_score

        # 按最终分重排
        filtered.sort(key=lambda x: x.get("final_score", 0.0), reverse=True)

        return filtered

    @staticmethod
    def _result_key(result: Dict) -> str:
        """生成用于聚合去重的key"""
        payload = result.get("payload", {}) or {}
        image_id = payload.get("image_id")
        if image_id:
            return f"id:{image_id}"
        image_path = payload.get("image_path")
        if image_path:
            return f"path:{image_path}"
        return f"point:{result.get('id', '')}"

    def _candidate_top_k(self, top_k: int = None, candidate_multiplier: int = None) -> int:
        """计算候选池大小"""
        final_top_k = top_k or Config.DEFAULT_TOP_K
        multiplier = candidate_multiplier or Config.SEARCH_CANDIDATE_MULTIPLIER
        return max(final_top_k * multiplier, Config.SEARCH_MIN_CANDIDATE_K)

    def search_by_text(
        self,
        query_text: str,
        top_k: int = None,
        score_threshold: float = None,
        candidate_top_k: int = None,
        target_width: int = 0,
        target_height: int = 0,
        size_tolerance: float = None,
        semantic_weight: float = None,
        size_weight: float = None,
    ) -> List[Dict]:
        """根据文本搜索相似图片"""
        try:
            final_top_k = top_k or Config.DEFAULT_TOP_K
            candidate_top_k = candidate_top_k or self._candidate_top_k(final_top_k)

            print(f"搜索查询: '{query_text}'")

            # 获取查询文本的向量表示
            query_embedding = self.model_client.encode_text(query_text)

            # 验证查询向量
            if not self.model_client.validate_embedding(query_embedding):
                print("警告: 查询向量质量不佳")

            # 在向量数据库中搜索
            results = self.qdrant_manager.search_by_vector(
                vector=query_embedding,
                top_k=final_top_k,
                score_threshold=score_threshold
                if score_threshold is not None
                else Config.SIMILARITY_THRESHOLD,
                candidate_k=candidate_top_k,
            )

            self._apply_percentile_calibration(results)

            # 应用尺寸过滤与重排
            results = self._apply_size_filter_and_rerank(
                results,
                target_width=target_width,
                target_height=target_height,
                size_tolerance=size_tolerance
                if size_tolerance is not None
                else Config.SIZE_TOLERANCE,
                semantic_weight=semantic_weight
                if semantic_weight is not None
                else Config.SEARCH_SEMANTIC_WEIGHT,
                size_weight=size_weight if size_weight is not None else Config.SEARCH_SIZE_WEIGHT,
            )
            results = results[:final_top_k]

            print(f"搜索结果: 找到 {len(results)} 个相似图片")

            return results

        except Exception as e:
            print(f"文本搜索失败: {e}")
            return []

    def search_by_image_path(
        self,
        image_path: str,
        top_k: int = None,
        score_threshold: float = None,
        candidate_top_k: int = None,
        target_width: int = 0,
        target_height: int = 0,
        size_tolerance: float = None,
        semantic_weight: float = None,
        size_weight: float = None,
    ) -> List[Dict]:
        """根据图片路径搜索相似图片"""
        try:
            final_top_k = top_k or Config.DEFAULT_TOP_K
            candidate_top_k = candidate_top_k or self._candidate_top_k(final_top_k)

            # 获取查询图片的向量表示
            query_embedding = self.model_client.encode_image(image_path)

            # 在向量数据库中搜索
            results = self.qdrant_manager.search_by_vector(
                vector=query_embedding,
                top_k=final_top_k,
                score_threshold=score_threshold
                if score_threshold is not None
                else Config.SIMILARITY_THRESHOLD,
                candidate_k=candidate_top_k,
            )

            self._apply_percentile_calibration(results)

            # 应用尺寸过滤与重排
            results = self._apply_size_filter_and_rerank(
                results,
                target_width=target_width,
                target_height=target_height,
                size_tolerance=size_tolerance
                if size_tolerance is not None
                else Config.SIZE_TOLERANCE,
                semantic_weight=semantic_weight
                if semantic_weight is not None
                else Config.SEARCH_SEMANTIC_WEIGHT,
                size_weight=size_weight if size_weight is not None else Config.SEARCH_SIZE_WEIGHT,
            )
            results = results[:final_top_k]

            return results

        except Exception as e:
            print(f"图片路径搜索失败: {e}")
            return []

    def search_by_image_data(
        self,
        image_data: Union[bytes, io.BytesIO],
        top_k: int = None,
        score_threshold: float = None,
        candidate_top_k: int = None,
        target_width: int = 0,
        target_height: int = 0,
        size_tolerance: float = None,
        semantic_weight: float = None,
        size_weight: float = None,
    ) -> List[Dict]:
        """根据图片数据搜索相似图片"""
        try:
            final_top_k = top_k or Config.DEFAULT_TOP_K
            candidate_top_k = candidate_top_k or self._candidate_top_k(final_top_k)

            # 获取查询图片的向量表示
            if isinstance(image_data, bytes):
                query_embedding = self.model_client.encode_image_from_bytes(image_data)
            else:
                query_embedding = self.model_client.encode_image_from_bytes(image_data.getvalue())

            # 在向量数据库中搜索
            results = self.qdrant_manager.search_by_vector(
                vector=query_embedding,
                top_k=final_top_k,
                score_threshold=score_threshold
                if score_threshold is not None
                else Config.SIMILARITY_THRESHOLD,
                candidate_k=candidate_top_k,
            )

            self._apply_percentile_calibration(results)

            # 应用尺寸过滤与重排
            results = self._apply_size_filter_and_rerank(
                results,
                target_width=target_width,
                target_height=target_height,
                size_tolerance=size_tolerance
                if size_tolerance is not None
                else Config.SIZE_TOLERANCE,
                semantic_weight=semantic_weight
                if semantic_weight is not None
                else Config.SEARCH_SEMANTIC_WEIGHT,
                size_weight=size_weight if size_weight is not None else Config.SEARCH_SIZE_WEIGHT,
            )
            results = results[:final_top_k]

            return results

        except Exception as e:
            print(f"图片数据搜索失败: {e}")
            return []

    def search_by_image_object(
        self,
        image_obj: Image.Image,
        top_k: int = None,
        score_threshold: float = None,
        candidate_top_k: int = None,
        target_width: int = 0,
        target_height: int = 0,
        size_tolerance: float = None,
        semantic_weight: float = None,
        size_weight: float = None,
    ) -> List[Dict]:
        """根据PIL Image对象搜索相似图片"""
        try:
            # 将PIL Image转换为字节数据
            img_byte_array = io.BytesIO()
            image_obj.save(img_byte_array, format="PNG")
            img_byte_array = img_byte_array.getvalue()

            # 使用字节数据进行搜索
            return self.search_by_image_data(
                img_byte_array,
                top_k,
                score_threshold,
                candidate_top_k,
                target_width,
                target_height,
                size_tolerance,
                semantic_weight,
                size_weight,
            )

        except Exception as e:
            print(f"PIL Image搜索失败: {e}")
            return []

    def format_search_results(self, results: List[Dict], include_score: bool = True) -> List[Dict]:
        """格式化搜索结果"""
        formatted_results = []

        for i, result in enumerate(results, 1):
            formatted_result = {
                "rank": i,
                "image_path": result["payload"]["image_path"],
                "image_name": result["payload"]["image_name"],
                "image_id": result["payload"]["image_id"],
            }

            if include_score:
                formatted_result["similarity_score"] = round(result["score"], 4)
                if "raw_score" in result:
                    formatted_result["raw_score"] = result["raw_score"]
                if "calibrated_score" in result:
                    formatted_result["calibrated_score"] = result["calibrated_score"]
                if "similarity_level" in result:
                    formatted_result["similarity_level"] = result["similarity_level"]
                if "score_gap" in result:
                    formatted_result["score_gap"] = result["score_gap"]

            # 添加其他有用信息
            if "width" in result["payload"]:
                formatted_result["image_size"] = (
                    f"{result['payload']['width']}x{result['payload']['height']}"
                )
            if "file_size" in result["payload"]:
                formatted_result["file_size"] = (
                    f"{result['payload']['file_size'] / 1024 / 1024:.2f} MB"
                )

            formatted_results.append(formatted_result)

        return formatted_results

    def search_multimodal_late_fusion(
        self,
        query_text: str = None,
        image_data: Union[bytes, io.BytesIO] = None,
        image_path: str = None,
        top_k: int = None,
        score_threshold: float = None,
        fusion_method: str = None,
        text_weight: float = None,
        image_weight: float = None,
        rrf_k: int = None,
        candidate_multiplier: int = None,
        target_width: int = 0,
        target_height: int = 0,
        size_tolerance: float = None,
        semantic_weight: float = None,
        size_weight: float = None,
    ) -> List[Dict]:
        """图文晚融合搜索：支持RRF与加权融合"""
        if not query_text and not image_data and not image_path:
            raise ValueError("图文融合至少需要文本或图片之一")

        final_top_k = top_k or Config.DEFAULT_TOP_K
        candidate_top_k = self._candidate_top_k(final_top_k, candidate_multiplier)
        threshold = score_threshold if score_threshold is not None else Config.SIMILARITY_THRESHOLD
        method = (fusion_method or Config.SEARCH_FUSION_METHOD).lower()

        text_results = []
        image_results = []

        if query_text:
            text_results = self.search_by_text(
                query_text=query_text,
                top_k=candidate_top_k,
                score_threshold=threshold,
                candidate_top_k=candidate_top_k,
                target_width=0,
                target_height=0,
            )

        if image_data is not None:
            image_results = self.search_by_image_data(
                image_data=image_data,
                top_k=candidate_top_k,
                score_threshold=threshold,
                candidate_top_k=candidate_top_k,
                target_width=0,
                target_height=0,
            )
        elif image_path:
            image_results = self.search_by_image_path(
                image_path=image_path,
                top_k=candidate_top_k,
                score_threshold=threshold,
                candidate_top_k=candidate_top_k,
                target_width=0,
                target_height=0,
            )

        if query_text and not image_data and not image_path:
            return text_results[:final_top_k]
        if not query_text and (image_data is not None or image_path):
            return image_results[:final_top_k]

        wt = float(text_weight if text_weight is not None else Config.SEARCH_TEXT_WEIGHT)
        wi = float(image_weight if image_weight is not None else Config.SEARCH_IMAGE_WEIGHT)
        total_weight = wt + wi
        if total_weight <= 0:
            wt, wi = 0.5, 0.5
        else:
            wt, wi = wt / total_weight, wi / total_weight

        agg: Dict[str, Dict] = {}
        for item in text_results:
            key = self._result_key(item)
            if key not in agg:
                agg[key] = {
                    "id": item.get("id"),
                    "payload": item.get("payload", {}),
                    "text_rank": None,
                    "image_rank": None,
                    "text_score": 0.0,
                    "image_score": 0.0,
                    "score": 0.0,
                }

        for item in image_results:
            key = self._result_key(item)
            if key not in agg:
                agg[key] = {
                    "id": item.get("id"),
                    "payload": item.get("payload", {}),
                    "text_rank": None,
                    "image_rank": None,
                    "text_score": 0.0,
                    "image_score": 0.0,
                    "score": 0.0,
                }

        for rank, item in enumerate(text_results, start=1):
            key = self._result_key(item)
            agg[key]["text_rank"] = rank
            agg[key]["text_score"] = float(item.get("score", 0.0))

        for rank, item in enumerate(image_results, start=1):
            key = self._result_key(item)
            agg[key]["image_rank"] = rank
            agg[key]["image_score"] = float(item.get("score", 0.0))

        if method == "weighted":
            for item in agg.values():
                item["score"] = wt * item["text_score"] + wi * item["image_score"]
        else:
            k_value = int(rrf_k if rrf_k is not None else Config.SEARCH_RRF_K)
            for item in agg.values():
                text_rank = item["text_rank"]
                image_rank = item["image_rank"]
                rrf_text = wt / (k_value + text_rank) if text_rank else 0.0
                rrf_image = wi / (k_value + image_rank) if image_rank else 0.0
                item["score"] = rrf_text + rrf_image

        fused_results = sorted(agg.values(), key=lambda x: float(x.get("score", 0.0)), reverse=True)

        for item in fused_results:
            item["raw_text_score"] = round(item.get("text_score", 0.0), 6)
            item["raw_image_score"] = round(item.get("image_score", 0.0), 6)

        self._apply_percentile_calibration(fused_results)

        # 应用尺寸过滤与重排
        fused_results = self._apply_size_filter_and_rerank(
            fused_results,
            target_width=target_width,
            target_height=target_height,
            size_tolerance=size_tolerance if size_tolerance is not None else Config.SIZE_TOLERANCE,
            semantic_weight=semantic_weight
            if semantic_weight is not None
            else Config.SEARCH_SEMANTIC_WEIGHT,
            size_weight=size_weight if size_weight is not None else Config.SEARCH_SIZE_WEIGHT,
        )

        return fused_results[:final_top_k]

    def advanced_search(
        self,
        query_text: str = None,
        image_path: str = None,
        image_data: bytes = None,
        image_obj: Image.Image = None,
        top_k: int = None,
        score_threshold: float = None,
        target_width: int = 0,
        target_height: int = 0,
        semantic_weight: float = None,
        size_weight: float = None,
    ) -> List[Dict]:
        """高级搜索接口，支持多种查询方式"""
        results = []

        # 确定搜索方式
        if query_text and (image_path or image_data):
            print("执行图文融合搜索")
            results = self.search_multimodal_late_fusion(
                query_text=query_text,
                image_path=image_path,
                image_data=image_data,
                top_k=top_k,
                score_threshold=score_threshold,
                target_width=target_width,
                target_height=target_height,
                semantic_weight=semantic_weight,
                size_weight=size_weight,
            )
        elif query_text:
            print(f"执行文本搜索: {query_text}")
            results = self.search_by_text(
                query_text,
                top_k,
                score_threshold,
                target_width=target_width,
                target_height=target_height,
                semantic_weight=semantic_weight,
                size_weight=size_weight,
            )
        elif image_path:
            print(f"执行图片路径搜索: {image_path}")
            results = self.search_by_image_path(
                image_path,
                top_k,
                score_threshold,
                target_width=target_width,
                target_height=target_height,
                semantic_weight=semantic_weight,
                size_weight=size_weight,
            )
        elif image_data:
            print("执行图片数据搜索")
            results = self.search_by_image_data(
                image_data,
                top_k,
                score_threshold,
                target_width=target_width,
                target_height=target_height,
                semantic_weight=semantic_weight,
                size_weight=size_weight,
            )
        elif image_obj:
            print("执行PIL Image对象搜索")
            results = self.search_by_image_object(
                image_obj,
                top_k,
                score_threshold,
                target_width=target_width,
                target_height=target_height,
                semantic_weight=semantic_weight,
                size_weight=size_weight,
            )
        else:
            raise ValueError("必须提供查询参数: query_text, image_path, image_data 或 image_obj")

        # 格式化结果
        return self.format_search_results(results)

    def get_database_stats(self) -> Dict:
        """获取数据库统计信息"""
        collection_info = self.qdrant_manager.get_collection_info()

        if collection_info:
            return {
                "total_images": collection_info["vectors_count"],
                "collection_status": collection_info["status"],
                "vector_dimension": collection_info["vector_size"],
                "distance_metric": collection_info["distance"],
                "search_config": {
                    "default_top_k": Config.DEFAULT_TOP_K,
                    "similarity_threshold": Config.SIMILARITY_THRESHOLD,
                },
            }
        else:
            return {
                "total_images": 0,
                "collection_status": "unknown",
                "vector_dimension": Config.VECTOR_SIZE,
                "distance_metric": "COSINE",
                "search_config": {
                    "default_top_k": Config.DEFAULT_TOP_K,
                    "similarity_threshold": Config.SIMILARITY_THRESHOLD,
                },
            }
