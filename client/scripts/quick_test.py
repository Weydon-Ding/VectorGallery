#!/usr/bin/env python3
"""
快速搜索效果测试脚本
"""

from client.core.search_engine import SearchEngine


def test_search_performance():
    """测试搜索效果"""
    print("🔍 快速搜索效果测试")
    print("=" * 40)

    search_engine = SearchEngine()

    # 测试查询列表
    test_queries = [
        "猫咪",
        "风景",
        "汽车",
        "建筑物",
        "食物",
        "人物",
        "花朵",
        "动物",
        "自然",
        "城市",
    ]

    print("数据库统计:")
    stats = search_engine.get_database_stats()
    print(f"  图片数量: {stats['total_images']}")
    print(f"  向量维度: {stats['vector_dimension']}")
    print()

    for query in test_queries:
        print(f"🔍 搜索: '{query}'")
        try:
            results = search_engine.search_by_text(query, top_k=5)

            if results:
                print(f"  ✅ 找到 {len(results)} 个结果:")
                for i, result in enumerate(results[:3], 1):  # 只显示前3个
                    score = result.get("similarity_score", result["score"])
                    payload = result.get("payload", {}) or {}
                    img_name = (
                        result.get("image_name") or payload.get("image_name") or result.get("id")
                    )
                    print(f"    {i}. {img_name} (相似度: {score:.4f})")
            else:
                print("  ❌ 未找到结果")

        except Exception as e:
            print(f"  ❌ 搜索失败: {e}")

        print()


def interactive_test():
    """交互式搜索测试"""
    print("💡 交互式搜索测试")
    print("输入文字描述图片，输入 'quit' 退出")
    print("-" * 40)

    search_engine = SearchEngine()

    while True:
        try:
            query = input("请输入搜索内容: ").strip()
            if query.lower() in ["quit", "exit", "q", "退出"]:
                break

            if not query:
                continue

            print(f"🔍 正在搜索: '{query}'")
            results = search_engine.advanced_search(query_text=query, top_k=10)

            if results:
                print(f"找到 {len(results)} 个结果:")
                for result in results:
                    score = result["similarity_score"]
                    img_path = result["image_path"]
                    print(f"  📸 {result['image_name']} (相似度: {score:.4f})")
                    print(f"      路径: {img_path}")
            else:
                print("未找到相关图片")

            print("-" * 40)

        except KeyboardInterrupt:
            break
        except Exception as e:
            print(f"搜索出错: {e}")


def main():
    """主函数"""
    import sys

    if len(sys.argv) > 1 and sys.argv[1] == "interactive":
        interactive_test()
    else:
        test_search_performance()

        print("\n提示:")
        print("  运行 'python diagnose_search.py' 进行详细诊断")
        print("  运行 'python quick_test.py interactive' 进行交互式测试")


if __name__ == "__main__":
    main()
