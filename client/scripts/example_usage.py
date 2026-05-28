#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
VectorGallery 多模态图片向量检索系统使用示例
演示如何以编程方式使用各个模块
"""

from pathlib import Path

from PIL import Image

from client.adapters.model_client import MultimodalModelClient
from client.config import Config
from client.core.indexer import ImageIndexer
from client.core.search_engine import SearchEngine
from client.processing.image_processor import ImageProcessor


def example_basic_usage():
    """基础使用示例"""
    print("=== 基础使用示例 ===")

    # 1. 检查配置
    print(f"📁 图片目录: {Config.IMAGE_DIR}")
    print(f"🗄️  Qdrant地址: {Config.QDRANT_HOST}:{Config.QDRANT_PORT}")
    print(f"🤖 模型API: {Config.MULTIMODAL_SERVER_URL}")

    # 2. 测试模型连接
    print("\n🔧 测试模型连接...")
    model_client = MultimodalModelClient()
    if model_client.test_connection():
        print("✅ 模型API连接成功")
    else:
        print("❌ 模型API连接失败")
        return

    # 3. 扫描图片
    print("\n📂 扫描图片目录...")
    processor = ImageProcessor()
    images = processor.scan_image_directory(Config.IMAGE_DIR)
    print(f"找到 {len(images)} 个图片文件")

    if not images:
        print("请确保 D:\\pic 目录中有图片文件")
        return

    # 4. 索引图片
    print("\n🔨 开始索引图片...")
    indexer = ImageIndexer()
    success, error = indexer.index_images()
    print(f"索引完成: 成功 {success}, 失败 {error}")

    # 5. 文本搜索示例
    print("\n🔤 文本搜索示例...")
    search_engine = SearchEngine()
    results = search_engine.search_by_text("猫咪", top_k=5)
    print(f"搜索'猫咪'找到 {len(results)} 张图片")
    for i, result in enumerate(results, 1):
        print(f"{i}. {result['payload']['image_name']} (相似度: {result['score']:.4f})")


def example_advanced_search():
    """高级搜索示例"""
    print("\n=== 高级搜索示例 ===")

    search_engine = SearchEngine()

    # 文本搜索
    print("🔤 文本搜索...")
    text_results = search_engine.advanced_search(
        query_text="美丽的风景", top_k=3, score_threshold=0.6
    )

    print(f"文本搜索结果: {len(text_results)} 张图片")
    for result in text_results:
        print(f"  - {result['image_name']} (相似度: {result['similarity_score']})")

    # 图片搜索（如果存在图片）
    processor = ImageProcessor()
    images = processor.scan_image_directory(Config.IMAGE_DIR)

    if images:
        print("\n🖼️  图片搜索示例...")
        test_image_path = images[0]["path"]
        print(f"使用图片进行搜索: {test_image_path}")

        image_results = search_engine.advanced_search(image_path=test_image_path, top_k=3)

        print(f"图片搜索结果: {len(image_results)} 张图片")
        for result in image_results:
            print(f"  - {result['image_name']} (相似度: {result['similarity_score']})")


def example_multimodal_search():
    """图文融合搜索示例"""
    print("\n=== 图文融合搜索示例 ===")

    processor = ImageProcessor()
    images = processor.scan_image_directory(Config.IMAGE_DIR)
    if not images:
        print("无可用图片，跳过图文融合示例")
        return

    search_engine = SearchEngine()
    image_path = images[0]["path"]
    query_text = "风景，色彩丰富"

    results = search_engine.search_multimodal_late_fusion(
        query_text=query_text, image_path=image_path, top_k=5, fusion_method="rrf"
    )

    formatted = search_engine.format_search_results(results)
    print(f"图文融合搜索结果: {len(formatted)} 张图片")
    for result in formatted:
        print(
            f"  - {result['image_name']} "
            f"(融合分: {result['similarity_score']}, 校准分: {result.get('calibrated_score', 0)})"
        )


def example_batch_processing():
    """批量处理示例"""
    print("\n=== 批量处理示例 ===")

    # 重新索引
    print("🔄 重新索引所有图片...")
    indexer = ImageIndexer()
    success, error = indexer.reindex_all_images()
    print(f"重新索引完成: 成功 {success}, 失败 {error}")

    # 获取统计信息
    print("\n📊 获取数据库统计...")
    search_engine = SearchEngine()
    stats = search_engine.get_database_stats()

    print(f"已索引图片: {stats['total_images']}")
    print(f"数据库状态: {stats['collection_status']}")
    print(f"向量维度: {stats['vector_dimension']}")
    print(f"距离度量: {stats['distance_metric']}")


def create_test_images():
    """创建测试图片（如果需要）"""
    test_dir = Config.IMAGE_DIR
    Path(test_dir).mkdir(parents=True, exist_ok=True)

    # 创建一些简单的测试图片
    colors = ["red", "green", "blue", "yellow", "purple"]

    for i, color in enumerate(colors, 1):
        test_image = Image.new("RGB", (200, 200), color=color)
        test_image.save(f"{test_dir}/test_{i}_{color}.jpg")

    print(f"✅ 在 {test_dir} 中创建了测试图片")


if __name__ == "__main__":
    print("🚀 VectorGallery 多模态图片向量检索系统使用示例")
    print("=" * 50)

    try:
        # 如果需要，创建测试图片
        # create_test_images()

        # 运行示例
        example_basic_usage()
        example_advanced_search()
        example_multimodal_search()
        example_batch_processing()

        print("\n✅ 所有示例运行完成!")

    except KeyboardInterrupt:
        print("\n👋 示例被用户中断")
    except Exception as e:
        print(f"\n💥 运行示例时出错: {e}")
        import traceback

        traceback.print_exc()
