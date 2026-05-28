import os
import tempfile
import unittest
from unittest.mock import MagicMock, patch

from PIL import Image

from client.adapters.model_client import MultimodalModelClient
from client.adapters.qdrant_manager import QdrantManager
from client.app.main import create_parser
from client.config import Config
from client.core.search_engine import SearchEngine
from client.processing.image_processor import ImageProcessor


class TestMultimodalModelClient(unittest.TestCase):
    """测试多模态模型客户端"""

    def setUp(self):
        self.client = MultimodalModelClient()

    def test_client_initialization(self):
        """测试客户端初始化"""
        self.assertEqual(self.client.base_url, Config.MULTIMODAL_SERVER_URL)
        self.assertEqual(self.client.headers["Content-Type"], "application/json")

    @patch("requests.post")
    def test_encode_text_success(self, mock_post):
        """测试文本向量化成功"""
        # 模拟API响应
        mock_response = MagicMock()
        mock_response.status_code = 200
        mock_response.json.return_value = {"embeddings": [[0.1] * Config.VECTOR_SIZE]}
        mock_post.return_value = mock_response

        # 测试文本向量化
        result = self.client.encode_text("测试文本")
        self.assertEqual(len(result), Config.VECTOR_SIZE)

    @patch("requests.post")
    def test_encode_text_failure(self, mock_post):
        """测试文本向量化失败"""
        mock_response = MagicMock()
        mock_response.status_code = 500
        mock_response.text = "Internal Server Error"
        mock_post.return_value = mock_response

        # 应该抛出异常
        with self.assertRaises(Exception):
            self.client.encode_text("测试文本")

    @patch("requests.post")
    def test_connection_does_not_crash_on_gbk_stdout(self, mock_post):
        """GBK 控制台不能编码 emoji 时，连接检查不应崩溃。"""
        import sys

        class GbkOnlyStdout:
            encoding = "gbk"

            def __init__(self):
                self.messages = []

            def write(self, message):
                message.encode(self.encoding)
                self.messages.append(message)

            def flush(self):
                pass

        mock_response = MagicMock()
        mock_response.status_code = 200
        mock_response.json.return_value = {"embeddings": [[0.1] * Config.VECTOR_SIZE]}
        mock_post.return_value = mock_response

        fake_stdout = GbkOnlyStdout()
        original_stdout = sys.stdout
        try:
            sys.stdout = fake_stdout
            self.assertTrue(self.client.test_connection())
        finally:
            sys.stdout = original_stdout

        self.assertTrue(any("文本向量化测试成功" in message for message in fake_stdout.messages))


class TestImageProcessor(unittest.TestCase):
    """测试图片处理器"""

    def setUp(self):
        self.processor = ImageProcessor()
        self.temp_dir = tempfile.mkdtemp()
        self.temp_image_path = os.path.join(self.temp_dir, "test.jpg")

        # 创建一个测试图片
        test_image = Image.new("RGB", (100, 100), color="red")
        test_image.save(self.temp_image_path)

    def tearDown(self):
        # 清理临时文件
        import shutil

        shutil.rmtree(self.temp_dir, ignore_errors=True)

    def test_scan_image_directory(self):
        """测试扫描图片目录"""
        images = self.processor.scan_image_directory(self.temp_dir)
        self.assertEqual(len(images), 1)
        self.assertEqual(images[0]["name"], "test.jpg")

    def test_validate_image_success(self):
        """测试验证有效图片"""
        self.assertTrue(self.processor.validate_image(self.temp_image_path))

    def test_validate_image_failure(self):
        """测试验证无效图片"""
        invalid_path = os.path.join(self.temp_dir, "nonexistent.jpg")
        self.assertFalse(self.processor.validate_image(invalid_path))

    def test_create_image_id(self):
        """测试创建图片ID"""
        image_id = self.processor.create_image_id(self.temp_image_path, base_dir=self.temp_dir)
        self.assertEqual(image_id, "test.jpg")

    @patch("os.path.commonpath", side_effect=ValueError)
    def test_create_image_id_cross_drive_safe(self, _mock_commonpath):
        """测试跨盘符时不会因relpath抛异常"""
        image_id = self.processor.create_image_id(self.temp_image_path, base_dir="E:\\photos")
        self.assertTrue(image_id.lower().endswith("test.jpg"))


class TestQdrantManager(unittest.TestCase):
    """测试Qdrant管理器"""

    def setUp(self):
        self.manager = QdrantManager()
        # 在测试中使用内存Qdrant实例
        self.manager.client = MagicMock()

    def test_create_collection_success(self):
        """测试创建集合成功"""
        self.manager.client.get_collections.return_value = MagicMock(collections=[])
        self.manager.client.create_collection.return_value = True

        result = self.manager.create_collection()
        self.assertTrue(result)

    def test_create_collection_exists(self):
        """测试集合已存在"""
        self.manager.client.get_collections.return_value = MagicMock(
            collections=[MagicMock(name=Config.COLLECTION_NAME)]
        )

        result = self.manager.create_collection()
        self.assertTrue(result)

    @patch("qdrant_client.http.models.PointStruct")
    def test_insert_points_success(self, mock_point):
        """测试插入向量点成功"""
        points = [MagicMock()]
        self.manager.client.upsert.return_value = True

        result = self.manager.insert_points(points)
        self.assertTrue(result)

    def test_search_by_vector_keeps_candidate_pool_before_caller_filtering(self):
        """候选池应返回给上层过滤/重排，不能在 Qdrant 层按 top_k 提前截断。"""
        self.manager.ensure_collection_exists = MagicMock(return_value=True)
        self.manager.client.query_points.return_value = MagicMock(
            points=[
                MagicMock(id="semantic-1", score=0.99, payload={"bbox_width": 3000}),
                MagicMock(id="semantic-2", score=0.98, payload={"bbox_width": 2500}),
                MagicMock(id="size-match", score=0.50, payload={"bbox_width": 1000}),
            ]
        )

        results = self.manager.search_by_vector(
            vector=[0.1] * Config.VECTOR_SIZE,
            top_k=2,
            score_threshold=None,
            candidate_k=3,
        )

        self.assertEqual(self.manager.client.query_points.call_args.kwargs["limit"], 3)
        self.assertEqual(
            [item["id"] for item in results],
            ["semantic-1", "semantic-2", "size-match"],
        )


class TestSearchEngine(unittest.TestCase):
    """测试搜索引擎"""

    def setUp(self):
        self.search_engine = SearchEngine()
        # Mock依赖项
        self.search_engine.model_client = MagicMock()
        self.search_engine.qdrant_manager = MagicMock()

    def test_search_engine_initialization(self):
        """测试搜索引擎初始化"""
        search_engine = SearchEngine()
        self.assertIsInstance(search_engine.model_client, MultimodalModelClient)
        self.assertIsInstance(search_engine.qdrant_manager, QdrantManager)

    def test_search_by_text(self):
        """测试文本搜索"""
        # 模拟搜索结果
        mock_results = [
            {
                "id": "1",
                "score": 0.9,
                "payload": {
                    "image_path": "/path/to/image1.jpg",
                    "image_name": "image1.jpg",
                    "image_id": "image1.jpg",
                },
            }
        ]
        self.search_engine.model_client.encode_text.return_value = [0.1] * 512
        self.search_engine.qdrant_manager.search_by_vector.return_value = mock_results

        results = self.search_engine.search_by_text("猫咪")
        self.assertEqual(len(results), 1)
        self.assertEqual(results[0]["payload"]["image_name"], "image1.jpg")

    def test_format_search_results(self):
        """测试格式化搜索结果"""
        mock_results = [
            {
                "id": "1",
                "score": 0.9,
                "payload": {
                    "image_path": "/path/to/image1.jpg",
                    "image_name": "image1.jpg",
                    "image_id": "image1.jpg",
                    "width": 800,
                    "height": 600,
                    "file_size": 1024000,
                },
            }
        ]

        formatted = self.search_engine.format_search_results(mock_results)
        self.assertEqual(len(formatted), 1)
        self.assertEqual(formatted[0]["rank"], 1)
        self.assertEqual(formatted[0]["image_name"], "image1.jpg")
        self.assertEqual(formatted[0]["similarity_score"], 0.9)
        self.assertEqual(formatted[0]["image_size"], "800x600")
        self.assertEqual(formatted[0]["file_size"], "0.98 MB")


class TestCliParser(unittest.TestCase):
    """测试 CLI 解析器配置"""

    def test_help_examples_use_current_default_image_dir(self):
        """帮助示例中的默认路径应与 Config 保持一致。"""
        parser = create_parser()
        self.assertIn(f"--directory {Config.IMAGE_DIR}", parser.epilog)

    def test_print_header_does_not_crash_on_gbk_stdout(self):
        """Windows GBK 控制台输出 emoji 时应降级替换而不是崩溃。"""
        import sys

        from client.app.main import print_header

        class GbkOnlyStdout:
            encoding = "gbk"

            def __init__(self):
                self.messages = []

            def write(self, message):
                message.encode(self.encoding)
                self.messages.append(message)

            def flush(self):
                pass

        fake_stdout = GbkOnlyStdout()
        original_stdout = sys.stdout
        try:
            sys.stdout = fake_stdout
            print_header()
        finally:
            sys.stdout = original_stdout

        self.assertTrue(any("VectorGallery" in message for message in fake_stdout.messages))


class TestIntegration(unittest.TestCase):
    """集成测试"""

    def test_full_workflow_simulation(self):
        """测试完整工作流程的模拟"""
        # 这里可以模拟完整的索引和搜索流程
        # 实际测试需要真实的Qdrant实例和模型API
        pass


def run_performance_test():
    """运行性能测试"""
    print("\n=== 性能测试 ===")

    # 模拟搜索延迟测试
    import time

    # 模拟文本搜索延迟
    start_time = time.time()
    # 模拟文本搜索...
    text_search_time = time.time() - start_time

    # 模拟图片搜索延迟
    start_time = time.time()
    # 模拟图片搜索...
    image_search_time = time.time() - start_time

    print(f"文本搜索延迟: {text_search_time:.3f}秒")
    print(f"图片搜索延迟: {image_search_time:.3f}秒")


if __name__ == "__main__":
    print("运行多模态搜索系统测试...")

    # 运行单元测试
    unittest.main(verbosity=2, exit=False)

    # 运行性能测试
    run_performance_test()

    print("\n测试完成!")
