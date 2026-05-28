import os
from pathlib import Path


class Config:
    # Qdrant 配置
    QDRANT_HOST: str = os.getenv("QDRANT_HOST", "127.0.0.1")
    QDRANT_PORT: int = int(os.getenv("QDRANT_PORT", "6333"))
    COLLECTION_NAME: str = os.getenv("COLLECTION_NAME", "image_search")
    VECTOR_SIZE: int = int(os.getenv("VECTOR_SIZE", "512"))  # clips 向量维度

    # 本地多模态服务器配置
    MULTIMODAL_SERVER_URL: str = os.getenv(
        "MULTIMODAL_SERVER_URL", "http://127.0.0.1:8000"
    )

    # 图片目录
    IMAGE_DIR: str = os.getenv("IMAGE_DIR", "E:\\TEST")

    # 支持的图片格式
    SUPPORTED_IMAGE_FORMATS: set = {".jpg", ".jpeg", ".png", ".bmp", ".gif", ".webp", ".tiff"}

    # 搜索配置
    DEFAULT_TOP_K: int = 20  # 增加返回结果数量
    SIMILARITY_THRESHOLD: float = 0.4  # 降低阈值，获得更多候选结果

    # 图文融合检索配置
    SEARCH_FUSION_METHOD: str = "rrf"  # rrf 或 weighted
    SEARCH_RRF_K: int = 60
    SEARCH_TEXT_WEIGHT: float = 0.5
    SEARCH_IMAGE_WEIGHT: float = 0.5
    SEARCH_CANDIDATE_MULTIPLIER: int = 5
    SEARCH_MIN_CANDIDATE_K: int = 100

    # 尺寸匹配参数（新增）
    SIZE_TOLERANCE: float = 50.0  # 强约束容差（像素）：0=不限制, >0=允许的偏差像素数
    SEARCH_SEMANTIC_WEIGHT: float = 0.7  # 默认语义权重
    SEARCH_SIZE_WEIGHT: float = 0.3  # 默认尺寸权重
    SIZE_SCORE_ALPHA: float = 2.0  # 面积衰减系数
    SIZE_SCORE_BETA: float = 3.0  # 宽高比衰减系数

    # CoverGroup.cfg 路径（兜底路径；索引时优先使用传参或图片目录父目录下的 CoverGroup.cfg）
    COVERGROUP_CFG_PATH: Path = (
        Path(__file__).parent.parent.parent / "MapGen" / "map_data" / "CoverGroup.cfg"
    )

    @staticmethod
    def ensure_dirs():
        """确保必要的目录存在"""
        dirs = [Config.IMAGE_DIR]
        for dir_path in dirs:
            Path(dir_path).mkdir(parents=True, exist_ok=True)

    @staticmethod
    def get_api_key():
        """获取 API Key (如果需要)"""
        return os.getenv("OPENAI_API_KEY", "sk-dummy-key")  # 本地部署可能不需要真实密钥
