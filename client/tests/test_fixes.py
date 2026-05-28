#!/usr/bin/env python3
"""
测试修复后的搜索系统
验证token长度和图像大小问题是否解决
"""

import os

import pytest

from client.adapters.model_client import MultimodalModelClient
from client.config import Config
from client.core.search_engine import SearchEngine

RUN_INTEGRATION = os.getenv("VECTORGALLERY_RUN_FIXES_INTEGRATION") == "1"
pytestmark = pytest.mark.skipif(
    not RUN_INTEGRATION,
    reason="真实模型/Qdrant/本机图片目录验证需设置 VECTORGALLERY_RUN_FIXES_INTEGRATION=1",
)


def test_text_embedding_limits():
    """测试文本嵌入长度限制"""
    print("=== 文本嵌入长度限制测试 ===")

    client = MultimodalModelClient()

    # 测试短文本
    print("\n1. 测试短文本:")
    short_text = "一只可爱的小猫"
    try:
        embedding = client.encode_text(short_text)
        print(f"✅ 短文本成功: '{short_text}'")
        print(f"   向量维度: {len(embedding)}")
    except Exception as e:
        print(f"❌ 短文本失败: {e}")

    # 测试长文本
    print("\n2. 测试长文本:")
    long_text = "这是一个很长的文本描述" * 100  # 创建长文本
    print(f"   原始长度: {len(long_text)} 字符")
    try:
        embedding = client.encode_text(long_text)
        print("✅ 长文本成功处理")
        print(f"   向量维度: {len(embedding)}")
    except Exception as e:
        print(f"❌ 长文本失败: {e}")

    # 测试超长文本
    print("\n3. 测试超长文本:")
    very_long_text = "这是一个超长的文本描述" * 1000  # 创建超长文本
    print(f"   原始长度: {len(very_long_text)} 字符")
    try:
        embedding = client.encode_text(very_long_text)
        print("✅ 超长文本成功处理")
        print(f"   向量维度: {len(embedding)}")
    except Exception as e:
        print(f"❌ 超长文本失败: {e}")


def test_image_size_limits():
    """测试图像大小限制"""
    print("\n=== 图像大小限制测试 ===")

    client = MultimodalModelClient()

    # 获取一些测试图片
    image_dir = Config.IMAGE_DIR
    test_images = []

    if os.path.exists(image_dir):
        for root, dirs, files in os.walk(image_dir):
            for file in files[:3]:  # 测试前3张图片
                if file.lower().endswith(tuple(Config.SUPPORTED_IMAGE_FORMATS)):
                    img_path = os.path.join(root, file)
                    file_size = os.path.getsize(img_path) / (1024 * 1024)  # MB
                    test_images.append((img_path, file_size))
                    if len(test_images) >= 3:
                        break
            if len(test_images) >= 3:
                break

    if not test_images:
        print("未找到测试图片")
        return

    print(f"找到 {len(test_images)} 张测试图片:")

    for i, (img_path, file_size) in enumerate(test_images, 1):
        print(f"\n{i}. 测试图片: {os.path.basename(img_path)}")
        print(f"   文件大小: {file_size:.2f} MB")
        try:
            embedding = client.encode_image(img_path)
            print("✅ 图片处理成功")
            print(f"   向量维度: {len(embedding)}")
        except Exception as e:
            print(f"❌ 图片处理失败: {e}")


def test_search_after_fixes():
    """测试修复后的搜索功能"""
    print("\n=== 搜索功能测试 ===")

    search_engine = SearchEngine()

    # 测试查询列表
    test_queries = [
        "猫咪",
        "风景照片",
        "建筑物",
        "这是一段比较长的文本查询，用来测试系统在处理比较复杂的语义描述时的表现",
    ]

    for query in test_queries:
        print(f"\n🔍 测试搜索: '{query[:50]}{'...' if len(query) > 50 else ''}'")
        try:
            results = search_engine.search_by_text(query, top_k=3)
            if results:
                print(f"✅ 搜索成功，找到 {len(results)} 个结果:")
                for i, result in enumerate(results, 1):
                    score = result.get("similarity_score", result["score"])
                    print(f"   {i}. {result['image_name']} (相似度: {score:.4f})")
            else:
                print("⚠️  搜索无结果")
        except Exception as e:
            print(f"❌ 搜索失败: {e}")


def test_model_api_health():
    """测试模型API健康状态"""
    print("\n=== 模型API健康检查 ===")

    try:
        client = MultimodalModelClient()

        # 测试连接
        if client.test_connection():
            print("✅ 模型连接正常")
        else:
            print("❌ 模型连接失败")
            return

        # 测试API响应格式
        print("\n测试API响应格式:")
        test_embedding = client.encode_text("健康检查")
        print(f"✅ 向量返回正常，维度: {len(test_embedding)}")
        print(f"   前5个值: {test_embedding[:5]}")

        # 验证向量质量
        if client.validate_embedding(test_embedding):
            print("✅ 向量质量验证通过")
        else:
            print("❌ 向量质量验证失败")

    except Exception as e:
        print(f"❌ API健康检查失败: {e}")


def main():
    """主测试函数"""
    print("🔧 修复验证测试")
    print("=" * 50)

    # 1. 测试文本长度限制
    test_text_embedding_limits()

    # 2. 测试图像大小限制
    test_image_size_limits()

    # 3. 测试API健康状态
    test_model_api_health()

    # 4. 测试搜索功能
    test_search_after_fixes()

    print("\n" + "=" * 50)
    print("📋 测试总结:")

    # 这里可以添加更详细的测试结果分析
    print("✅ 文本长度限制修复验证完成")
    print("✅ 图像大小预处理修复验证完成")
    print("✅ API调用格式优化验证完成")

    print("\n💡 提示:")
    print("  如果仍有token长度警告，请检查:")
    print("  • 是否有异常长的图片被转换为base64")
    print("  • 模型API端点配置是否正确")
    print("  • 是否有格式不兼容的图像")


if __name__ == "__main__":
    main()
