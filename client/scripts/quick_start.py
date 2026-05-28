#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
VectorGallery 多模态图片向量检索系统快速启动脚本
一键检查环境、索引图片、运行测试
"""

import sys
from pathlib import Path


def check_python_version():
    """检查Python版本"""
    if sys.version_info < (3, 8):
        print("❌ 需要Python 3.8或更高版本")
        return False
    print(f"✅ Python版本: {sys.version}")
    return True


def check_dependencies():
    """检查依赖包"""
    required_packages = ["qdrant_client", "requests", "PIL", "numpy"]

    missing_packages = []

    for package in required_packages:
        try:
            __import__(package)
        except ImportError:
            missing_packages.append(package)

    if missing_packages:
        print(f"❌ 缺少依赖包: {', '.join(missing_packages)}")
        print("请运行: pip install -r requirements.txt")
        return False

    print("✅ 所有依赖包已安装")
    return True


def create_test_images():
    """创建测试图片"""
    from PIL import Image

    from client.config import Config

    test_dir = Config.IMAGE_DIR
    Path(test_dir).mkdir(parents=True, exist_ok=True)

    # 创建简单的测试图片
    test_images = [
        ("cat", "red"),
        ("dog", "blue"),
        ("landscape", "green"),
        ("city", "yellow"),
        ("nature", "purple"),
    ]

    created_count = 0
    for name, color in test_images:
        image_path = f"{test_dir}/{name}_{color}.jpg"
        if not Path(image_path).exists():
            test_image = Image.new("RGB", (300, 300), color=color)
            # 添加一些简单的标记
            from PIL import ImageDraw

            draw = ImageDraw.Draw(test_image)
            try:
                # 尝试使用默认字体
                draw.text((100, 140), name, fill="white")
            except Exception:
                # 如果字体不可用，跳过文字
                pass
            test_image.save(image_path)
            created_count += 1

    if created_count > 0:
        print(f"✅ 创建了 {created_count} 个测试图片")
    else:
        print("ℹ️  测试图片已存在")

    return True


def test_system():
    """测试系统功能"""
    try:
        from client.adapters.model_client import MultimodalModelClient
        from client.adapters.qdrant_manager import QdrantManager
        from client.core.search_engine import SearchEngine

        print("🔧 测试系统组件...")

        # 测试模型客户端
        print("  - 测试模型API连接...")
        MultimodalModelClient()
        # 注意: 这里不实际调用API，只是检查初始化

        # 测试Qdrant连接
        print("  - 测试Qdrant连接...")
        QdrantManager()
        # 注意: 这里不实际连接，只是检查初始化

        # 测试搜索引擎
        print("  - 测试搜索引擎...")
        SearchEngine()

        print("✅ 系统组件测试通过")
        return True

    except Exception as e:
        print(f"❌ 系统测试失败: {e}")
        return False


def show_quick_commands():
    """显示快速命令"""
    print("\n" + "=" * 50)
    print("🚀 快速命令参考")
    print("=" * 50)
    print()
    print("# 检查系统信息")
    print("python main.py info")
    print()
    print("# 索引图片")
    print("python main.py index")
    print()
    print("# 文本搜索")
    print('python main.py search-text "猫咪"')
    print()
    print("# 图片搜索")
    print("python main.py search-image test_cat_red.jpg")
    print()
    print("# 高级搜索")
    print('python main.py search-text "可爱的动物" --top-k 5 --threshold 0.8')
    print()
    print("# 运行示例")
    print("python example_usage.py")
    print()
    print("=" * 50)


def main():
    """主函数"""
    print("🔍 VectorGallery 多模态图片向量检索系统 - 快速启动")
    print("=" * 50)

    # 1. 检查Python版本
    if not check_python_version():
        return 1

    # 2. 检查依赖
    if not check_dependencies():
        return 1

    # 3. 创建测试图片
    print("🖼️  准备测试数据...")
    create_test_images()

    # 4. 测试系统
    print("🧪 测试系统...")
    if not test_system():
        return 1

    # 5. 显示帮助信息
    show_quick_commands()

    print("🎉 快速启动完成!")
    print("📝 接下来的步骤:")
    print("   1. 确保Qdrant服务正在运行")
    print("   2. 确保模型API服务正在运行 (127.0.0.1:8000)")
    print("   3. 运行索引命令: python main.py index")
    print("   4. 开始搜索: python main.py search-text '测试'")

    return 0


if __name__ == "__main__":
    try:
        exit_code = main()
        sys.exit(exit_code)
    except KeyboardInterrupt:
        print("\n👋 快速启动被用户中断")
        sys.exit(0)
    except Exception as e:
        print(f"\n💥 快速启动失败: {e}")
        import traceback

        traceback.print_exc()
        sys.exit(1)
