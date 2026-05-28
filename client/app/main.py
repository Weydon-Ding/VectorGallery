#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import argparse
import os
import sys

from client.adapters.model_client import MultimodalModelClient
from client.adapters.qdrant_manager import QdrantManager
from client.config import Config
from client.core.indexer import ImageIndexer
from client.core.search_engine import SearchEngine
from client.processing.image_processor import ImageProcessor


def safe_print(message=""):
    """Print text safely when the console encoding cannot represent emoji."""
    try:
        print(message)
    except UnicodeEncodeError:
        encoding = sys.stdout.encoding or "utf-8"
        safe_message = str(message).encode(encoding, errors="replace").decode(encoding)
        print(safe_message)


def print_header():
    """打印程序头部信息"""
    safe_print("=" * 60)
    safe_print("🔍 VectorGallery 多模态图片向量检索系统")
    safe_print("📊 技术栈: Qdrant + clips")
    safe_print("🎯 功能: 以图搜图、以文搜图")
    safe_print("=" * 60)


def check_dependencies():
    """检查依赖服务是否可用"""
    safe_print("🔧 检查依赖服务...")

    # 检查Qdrant连接
    try:
        qdrant_manager = QdrantManager()
        info = qdrant_manager.get_collection_info()
        if info:
            safe_print(f"✅ Qdrant连接成功 (已索引: {info['vectors_count']} 张图片)")
        else:
            safe_print("⚠️  Qdrant连接异常")
            return False
    except Exception as e:
        safe_print(f"❌ Qdrant连接失败: {e}")
        return False

    # 检查模型API
    try:
        model_client = MultimodalModelClient()
        if model_client.test_connection():
            safe_print("✅ 模型API连接成功")
        else:
            safe_print("❌ 模型API连接失败")
            return False
    except Exception as e:
        safe_print(f"❌ 模型API连接失败: {e}")
        return False

    safe_print("✅ 所有依赖服务检查通过")
    return True


def cmd_index(args):
    """索引命令"""
    safe_print(f"🗂️  开始索引目录: {args.directory}")

    indexer = ImageIndexer()

    try:
        success_count, error_count = indexer.index_images(
            args.directory,
            covergroup_cfg_path=getattr(args, "covergroup_cfg", None),
        )
        safe_print(f"📊 索引完成! 成功: {success_count}, 失败: {error_count}")

        # 显示索引进度
        progress = indexer.get_indexing_progress()
        safe_print(f"📈 数据库状态: {progress['total_vectors']} 张图片已索引")

    except Exception as e:
        safe_print(f"❌ 索引失败: {e}")
        return 1

    return 0


def cmd_search_text(args):
    """文本搜索命令"""
    safe_print(f"🔤 文本搜索: '{args.query}'")

    search_engine = SearchEngine()

    try:
        results = search_engine.advanced_search(
            query_text=args.query, top_k=args.top_k, score_threshold=args.threshold
        )

        if results:
            safe_print(f"✅ 找到 {len(results)} 张相似图片:")
            for i, result in enumerate(results, 1):
                safe_print(
                    f"{i}. {result['image_name']} "
                    f"(相似度: {result['similarity_score']:.4f})"
                )
                safe_print(f"   路径: {result['image_path']}")
                if "image_size" in result:
                    safe_print(f"   尺寸: {result['image_size']}")
                safe_print()
        else:
            safe_print("❌ 未找到相似图片")

    except Exception as e:
        safe_print(f"❌ 搜索失败: {e}")
        return 1

    return 0


def cmd_search_image(args):
    """图片搜索命令"""
    safe_print(f"🖼️  图片搜索: {args.image}")

    if not os.path.exists(args.image):
        safe_print(f"❌ 图片文件不存在: {args.image}")
        return 1

    search_engine = SearchEngine()

    try:
        results = search_engine.advanced_search(
            image_path=args.image, top_k=args.top_k, score_threshold=args.threshold
        )

        if results:
            safe_print(f"✅ 找到 {len(results)} 张相似图片:")
            for i, result in enumerate(results, 1):
                safe_print(
                    f"{i}. {result['image_name']} "
                    f"(相似度: {result['similarity_score']:.4f})"
                )
                safe_print(f"   路径: {result['image_path']}")
                if "image_size" in result:
                    safe_print(f"   尺寸: {result['image_size']}")
                safe_print()
        else:
            safe_print("❌ 未找到相似图片")

    except Exception as e:
        safe_print(f"❌ 搜索失败: {e}")
        return 1

    return 0


def cmd_search_multimodal(args):
    """图文融合搜索命令"""
    safe_print(f"🧩 图文融合搜索: image={args.image}, query='{args.query or ''}'")

    if not os.path.exists(args.image):
        safe_print(f"❌ 图片文件不存在: {args.image}")
        return 1

    search_engine = SearchEngine()

    try:
        results = search_engine.search_multimodal_late_fusion(
            query_text=args.query.strip() if args.query else None,
            image_path=args.image,
            top_k=args.top_k,
            score_threshold=args.threshold,
            fusion_method=args.fusion_method,
            text_weight=args.text_weight,
            image_weight=args.image_weight,
            rrf_k=args.rrf_k,
            candidate_multiplier=args.candidate_multiplier,
        )

        formatted = search_engine.format_search_results(results)

        if formatted:
            safe_print(f"✅ 找到 {len(formatted)} 张相似图片:")
            for i, result in enumerate(formatted, 1):
                safe_print(
                    f"{i}. {result['image_name']} "
                    f"(融合分: {result['similarity_score']:.4f})"
                )
                if "calibrated_score" in result:
                    level = result.get("similarity_level", "unknown")
                    safe_print(f"   校准分: {result['calibrated_score']:.2f} ({level})")
                safe_print(f"   路径: {result['image_path']}")
                safe_print()
        else:
            safe_print("❌ 未找到相似图片")

    except Exception as e:
        safe_print(f"❌ 搜索失败: {e}")
        return 1

    return 0


def cmd_info(args):
    """信息命令"""
    safe_print("📊 系统信息:")

    search_engine = SearchEngine()
    stats = search_engine.get_database_stats()

    safe_print(f"📈 已索引图片数量: {stats['total_images']}")
    safe_print(f"🏗️  数据库状态: {stats['collection_status']}")
    safe_print(f"🔢 向量维度: {stats['vector_dimension']}")
    safe_print(f"📏 距离度量: {stats['distance_metric']}")
    safe_print(f"⚙️  默认搜索数量: {stats['search_config']['default_top_k']}")
    safe_print(f"🎯 相似度阈值: {stats['search_config']['similarity_threshold']}")

    # 显示图片目录信息
    processor = ImageProcessor()
    images = processor.scan_image_directory(Config.IMAGE_DIR)
    safe_print(f"📁 图片目录: {Config.IMAGE_DIR}")
    safe_print(f"🖼️  目录中图片数量: {len(images)}")

    return 0


def cmd_test(args):
    """测试命令"""
    safe_print("🧪 运行系统测试...")

    # 导入并运行测试
    try:
        from client.tests import test_search

        test_search.run_performance_test()
        safe_print("✅ 测试完成")
    except Exception as e:
        safe_print(f"❌ 测试失败: {e}")
        return 1

    return 0


def create_parser():
    """创建命令行参数解析器"""
    parser = argparse.ArgumentParser(
        description="VectorGallery 多模态图片向量检索系统 - 支持以图搜图和以文搜图",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=fr"""
示例用法:
    python -m client.app.main index                    # 索引默认目录的图片
    python -m client.app.main index --directory {Config.IMAGE_DIR}  # 索引指定目录
    python -m client.app.main search-text "猫咪"         # 文本搜索
    python -m client.app.main search-image img.jpg      # 图片搜索
    python -m client.app.main search-multimodal --image img.jpg --query "红色跑车"  # 图文融合
    python -m client.app.main info                     # 显示系统信息
    python -m client.app.main test                     # 运行测试
        """,
    )

    subparsers = parser.add_subparsers(dest="command", help="可用命令")

    # 索引命令
    index_parser = subparsers.add_parser("index", help="索引图片到向量数据库")
    index_parser.add_argument(
        "--directory",
        "-d",
        default=Config.IMAGE_DIR,
        help=f"图片目录路径 (默认: {Config.IMAGE_DIR})",
    )
    index_parser.add_argument(
        "--covergroup-cfg",
        default=None,
        help="显式指定 CoverGroup.cfg 路径；默认读取图片目录父目录下的 CoverGroup.cfg",
    )

    # 文本搜索命令
    search_text_parser = subparsers.add_parser("search-text", help="根据文本搜索图片")
    search_text_parser.add_argument("query", help="搜索查询文本")
    search_text_parser.add_argument(
        "--top-k",
        "-k",
        type=int,
        default=Config.DEFAULT_TOP_K,
        help=f"返回结果数量 (默认: {Config.DEFAULT_TOP_K})",
    )
    search_text_parser.add_argument(
        "--threshold",
        "-t",
        type=float,
        default=Config.SIMILARITY_THRESHOLD,
        help=f"相似度阈值 (默认: {Config.SIMILARITY_THRESHOLD})",
    )

    # 图片搜索命令
    search_image_parser = subparsers.add_parser("search-image", help="根据图片搜索相似图片")
    search_image_parser.add_argument("image", help="查询图片路径")
    search_image_parser.add_argument(
        "--top-k",
        "-k",
        type=int,
        default=Config.DEFAULT_TOP_K,
        help=f"返回结果数量 (默认: {Config.DEFAULT_TOP_K})",
    )
    search_image_parser.add_argument(
        "--threshold",
        "-t",
        type=float,
        default=Config.SIMILARITY_THRESHOLD,
        help=f"相似度阈值 (默认: {Config.SIMILARITY_THRESHOLD})",
    )

    # 图文融合搜索命令
    search_multimodal_parser = subparsers.add_parser(
        "search-multimodal", help="根据图片+文本进行融合搜索"
    )
    search_multimodal_parser.add_argument("--image", required=True, help="查询图片路径")
    search_multimodal_parser.add_argument("--query", default="", help="查询文本（可选）")
    search_multimodal_parser.add_argument(
        "--top-k",
        "-k",
        type=int,
        default=Config.DEFAULT_TOP_K,
        help=f"返回结果数量 (默认: {Config.DEFAULT_TOP_K})",
    )
    search_multimodal_parser.add_argument(
        "--threshold",
        "-t",
        type=float,
        default=Config.SIMILARITY_THRESHOLD,
        help=f"相似度阈值 (默认: {Config.SIMILARITY_THRESHOLD})",
    )
    search_multimodal_parser.add_argument(
        "--fusion-method",
        choices=["rrf", "weighted"],
        default=Config.SEARCH_FUSION_METHOD,
        help="融合策略，默认rrf",
    )
    search_multimodal_parser.add_argument(
        "--text-weight", type=float, default=Config.SEARCH_TEXT_WEIGHT, help="文本权重，默认0.5"
    )
    search_multimodal_parser.add_argument(
        "--image-weight", type=float, default=Config.SEARCH_IMAGE_WEIGHT, help="图片权重，默认0.5"
    )
    search_multimodal_parser.add_argument(
        "--rrf-k", type=int, default=Config.SEARCH_RRF_K, help="RRF参数k，默认60"
    )
    search_multimodal_parser.add_argument(
        "--candidate-multiplier",
        type=int,
        default=Config.SEARCH_CANDIDATE_MULTIPLIER,
        help="候选池倍数，默认5",
    )

    # 信息命令
    subparsers.add_parser("info", help="显示系统信息")

    # 测试命令
    subparsers.add_parser("test", help="运行系统测试")

    return parser


def main():
    """主函数"""
    print_header()

    # 检查依赖
    if not check_dependencies():
        safe_print("\n❌ 依赖服务检查失败，请确保:")
        safe_print("1. Qdrant服务正在运行 (127.0.0.1:6333)")
        safe_print("2. 模型API服务正在运行 (127.0.0.1:8000)")
        return 1

    # 解析命令行参数
    parser = create_parser()
    args = parser.parse_args()

    if not args.command:
        parser.print_help()
        return 0

    # 执行相应命令
    command_handlers = {
        "index": cmd_index,
        "search-text": cmd_search_text,
        "search-image": cmd_search_image,
        "search-multimodal": cmd_search_multimodal,
        "info": cmd_info,
        "test": cmd_test,
    }

    if args.command in command_handlers:
        return command_handlers[args.command](args)
    else:
        safe_print(f"❌ 未知命令: {args.command}")
        return 1


if __name__ == "__main__":
    try:
        exit_code = main()
        sys.exit(exit_code)
    except KeyboardInterrupt:
        safe_print("\n👋 程序被用户中断")
        sys.exit(0)
    except Exception as e:
        safe_print(f"\n💥 程序异常: {e}")
        sys.exit(1)
