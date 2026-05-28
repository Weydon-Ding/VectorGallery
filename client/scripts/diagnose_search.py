#!/usr/bin/env python3
"""
搜索效果诊断工具
帮助分析以文搜图效果不佳的具体原因
"""

import math
import os

from client.adapters.model_client import MultimodalModelClient
from client.adapters.qdrant_manager import QdrantManager
from client.config import Config
from client.core.search_engine import SearchEngine


def test_model_embedding_quality():
    """测试模型嵌入质量"""
    print("=== 模型嵌入质量测试 ===")

    client = MultimodalModelClient()

    # 测试文本嵌入
    test_texts = ["一只可爱的小猫", "美丽的风景照片", "现代建筑", "美食照片", "汽车图片"]

    print("\n文本嵌入测试:")
    for text in test_texts:
        try:
            embedding = client.encode_text(text)
            if client.validate_embedding(embedding):
                norm = math.sqrt(sum(x * x for x in embedding))
                print(f"✓ '{text}': 向量维度={len(embedding)}, 范数={norm:.4f}")
            else:
                print(f"✗ '{text}': 向量质量不佳")
        except Exception as e:
            print(f"✗ '{text}': 嵌入失败 - {e}")


def test_image_embedding_quality(image_dir=None):
    """测试图像嵌入质量"""
    print("\n=== 图像嵌入质量测试 ===")

    image_dir = image_dir or Config.IMAGE_DIR
    if not os.path.exists(image_dir):
        print(f"图像目录不存在: {image_dir}")
        return []

    client = MultimodalModelClient()

    # 获取前5张图片进行测试
    test_images = []
    for root, dirs, files in os.walk(image_dir):
        for file in files[:5]:  # 只测试前5张
            if file.lower().endswith(tuple(Config.SUPPORTED_IMAGE_FORMATS)):
                test_images.append(os.path.join(root, file))
                if len(test_images) >= 5:
                    break
        if len(test_images) >= 5:
            break

    print(f"\n测试图片: {len(test_images)} 张")

    valid_embeddings = []
    for img_path in test_images:
        try:
            print(f"处理: {os.path.basename(img_path)}")
            embedding = client.encode_image(img_path)
            if client.validate_embedding(embedding):
                norm = math.sqrt(sum(x * x for x in embedding))
                valid_embeddings.append((img_path, norm))
                print(f"  ✓ 向量质量良好, 维度={len(embedding)}, 范数={norm:.4f}")
            else:
                print("  ✗ 向量质量不佳")
        except Exception as e:
            print(f"  ✗ 嵌入失败 - {e}")

    return valid_embeddings


def test_search_consistency():
    """测试搜索一致性"""
    print("\n=== 搜索一致性测试 ===")

    search_engine = SearchEngine()

    # 测试相同查询的多次搜索
    query = "猫咪"
    print(f"测试查询: '{query}' (重复5次)")

    results_scores = []
    for i in range(5):
        try:
            results = search_engine.search_by_text(query, top_k=5)
            if results:
                scores = [r["score"] for r in results]
                results_scores.append(scores)
                print(
                    f"  第{i + 1}次: 最高分={scores[0]:.4f}, 平均分={sum(scores) / len(scores):.4f}"
                )
            else:
                print(f"  第{i + 1}次: 无结果")
        except Exception as e:
            print(f"  第{i + 1}次: 搜索失败 - {e}")

    # 检查结果一致性
    if len(results_scores) >= 2:
        # 计算不同轮次结果的相关性
        print("  结果一致性分析:")
        for i in range(1, len(results_scores)):
            correlation = calculate_score_correlation(results_scores[0], results_scores[i])
            print(f"    与第1次的相关性: {correlation:.4f}")


def calculate_score_correlation(scores1, scores2):
    """计算两个分数列表的相关性"""
    if len(scores1) != len(scores2):
        return 0.0

    # 计算皮尔逊相关系数
    n = len(scores1)
    sum_x = sum(scores1)
    sum_y = sum(scores2)
    sum_xy = sum(x * y for x, y in zip(scores1, scores2))
    sum_x2 = sum(x * x for x in scores1)
    sum_y2 = sum(y * y for y in scores2)

    numerator = n * sum_xy - sum_x * sum_y
    denominator = math.sqrt((n * sum_x2 - sum_x**2) * (n * sum_y2 - sum_y**2))

    if denominator == 0:
        return 0.0
    return numerator / denominator


def test_database_stats():
    """测试数据库统计信息"""
    print("\n=== 数据库统计信息 ===")

    qdrant_manager = QdrantManager()
    stats = qdrant_manager.get_collection_info()

    if stats:
        print(f"向量化数量: {stats['vectors_count']}")
        print(f"集合状态: {stats['status']}")
        print(f"向量维度: {stats['vector_size']}")
        print(f"距离度量: {stats['distance']}")

        if stats["vectors_count"] == 0:
            print("⚠️  数据库中没有向量，请先进行图片索引")
        elif stats["vectors_count"] < 10:
            print("⚠️  向量数量较少，可能会影响搜索效果")
    else:
        print("❌ 无法获取数据库信息")


def test_thresholds():
    """测试不同阈值的效果"""
    print("\n=== 搜索阈值效果测试 ===")

    search_engine = SearchEngine()
    query = "风景"

    thresholds = [0.3, 0.4, 0.5, 0.6, 0.7, 0.8]

    for threshold in thresholds:
        try:
            results = search_engine.search_by_text(query, score_threshold=threshold)
            print(f"阈值 {threshold}: 找到 {len(results)} 个结果")
        except Exception as e:
            print(f"阈值 {threshold}: 搜索失败 - {e}")


def main():
    """主诊断函数"""
    print("🔍 搜索效果诊断工具")
    print("=" * 50)

    # 1. 测试模型嵌入质量
    test_model_embedding_quality()

    # 2. 测试图像嵌入质量
    valid_embeddings = test_image_embedding_quality()

    # 3. 测试数据库统计
    test_database_stats()

    # 4. 测试搜索一致性
    if valid_embeddings:
        test_search_consistency()

    # 5. 测试不同阈值
    test_thresholds()

    print("\n" + "=" * 50)
    print("📋 诊断总结:")

    # 生成诊断报告
    issues = []
    recommendations = []

    # 检查模型连接
    try:
        client = MultimodalModelClient()
        if not client.test_connection():
            issues.append("模型连接失败")
            recommendations.append("检查API服务和网络连接")
    except Exception:
        issues.append("模型客户端初始化失败")
        recommendations.append("检查配置和依赖")

    # 检查数据库状态
    qdrant_manager = QdrantManager()
    stats = qdrant_manager.get_collection_info()
    if not stats or stats["vectors_count"] == 0:
        issues.append("数据库中没有向量")
        recommendations.append("请先运行图片索引")
    elif stats["vectors_count"] < 10:
        issues.append("向量数量较少")
        recommendations.append("增加更多图片到数据库")

    # 检查嵌入质量
    if len(valid_embeddings) < 3:
        issues.append("图像嵌入质量不佳")
        recommendations.append("检查图片格式和模型API")

    # 输出问题和建议
    if issues:
        print("\n发现的问题:")
        for i, issue in enumerate(issues, 1):
            print(f"  {i}. {issue}")

        print("\n建议:")
        for i, rec in enumerate(recommendations, 1):
            print(f"  {i}. {rec}")
    else:
        print("✅ 未发现明显问题，搜索效果不佳可能是:")
        print("  • 图片库内容与查询不匹配")
        print("  • 语义理解差异")
        print("  • 需要调整搜索参数")


if __name__ == "__main__":
    main()
