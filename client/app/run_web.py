#!/usr/bin/env python3
"""
图片搜索Web应用启动脚本
"""

import os
import sys
from pathlib import Path

# 添加仓库根目录到 Python 路径，兼容直接运行本文件
project_root = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(project_root))


def _load_app_and_config():
    from client.app.web_app import app
    from client.config import Config

    return app, Config


def main():
    """启动Web应用"""
    app, Config = _load_app_and_config()

    print("=" * 50)
    print("图片搜索引擎 Web 应用")
    print("=" * 50)

    # 检查配置
    print(f"图片目录: {Config.IMAGE_DIR}")
    print(f"多模态服务器: {Config.MULTIMODAL_SERVER_URL}")
    print(f"Qdrant服务: {Config.QDRANT_HOST}:{Config.QDRANT_PORT}")
    print(f"向量维度: {Config.VECTOR_SIZE}")

    # 确保缩略图缓存目录存在
    thumbnail_cache_dir = Path(__file__).resolve().parents[1] / "thumbnails"
    os.makedirs(thumbnail_cache_dir, exist_ok=True)
    print(f"缩略图缓存目录: {os.path.abspath(thumbnail_cache_dir)}")

    # 检查图片目录是否存在
    if not os.path.exists(Config.IMAGE_DIR):
        print(f"警告: 图片目录不存在: {Config.IMAGE_DIR}")
        print("请确保图片目录存在并包含要搜索的图片")

    print("\n" + "=" * 50)
    print("启动Web服务器...")
    print("访问地址: http://localhost:5000")
    print("按 Ctrl+C 停止服务")
    print("=" * 50)

    try:
        app.run(
            host="0.0.0.0",  # 允许外部访问
            port=5000,
            debug=False,  # 生产环境建议关闭debug
            threaded=True,  # 启用多线程
        )
    except KeyboardInterrupt:
        print("\n正在停止服务...")
    except Exception as e:
        print(f"启动失败: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()
