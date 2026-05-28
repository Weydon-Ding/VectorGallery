import os
from pathlib import Path
from typing import Dict, List, Optional

from PIL import Image

from client.config import Config


class ImageProcessor:
    """图片处理器，用于扫描和处理图片文件"""

    def __init__(self):
        self.supported_formats = Config.SUPPORTED_IMAGE_FORMATS

    def scan_image_directory(self, directory_path: str) -> List[Dict[str, str]]:
        """扫描目录中的所有图片文件"""
        image_files = []
        directory = Path(directory_path)

        if not directory.exists():
            print(f"警告: 目录 {directory_path} 不存在")
            return image_files

        # 递归扫描所有子目录
        for file_path in directory.rglob("*"):
            if file_path.is_file() and file_path.suffix.lower() in self.supported_formats:
                image_info = {
                    "path": str(file_path),
                    "name": file_path.name,
                    "size": file_path.stat().st_size,
                    "extension": file_path.suffix.lower(),
                }
                image_files.append(image_info)

        print(f"找到 {len(image_files)} 个图片文件")
        return image_files

    def validate_image(self, image_path: str) -> bool:
        """验证图片文件是否有效"""
        try:
            with Image.open(image_path) as img:
                img.verify()  # 验证图片完整性
            return True
        except Exception:
            return False

    def get_image_info(self, image_path: str) -> Optional[Dict[str, any]]:
        """获取图片的详细信息"""
        try:
            with Image.open(image_path) as img:
                return {
                    "width": img.width,
                    "height": img.height,
                    "mode": img.mode,
                    "format": img.format,
                }
        except Exception as e:
            print(f"获取图片信息失败 {image_path}: {e}")
            return None

    def create_image_id(self, image_path: str, base_dir: Optional[str] = None) -> str:
        """根据图片路径创建唯一ID。

        优先返回相对路径（便于阅读）；当跨盘符或不在基准目录下时，
        回退为规范化绝对路径，避免 Windows 上 relpath 跨盘异常。
        """
        base_dir = base_dir or Config.IMAGE_DIR

        image_abs = os.path.abspath(image_path)
        base_abs = os.path.abspath(base_dir)

        image_norm = os.path.normcase(image_abs)
        base_norm = os.path.normcase(base_abs)

        try:
            # 仅当图片位于基准目录内时才使用相对路径。
            in_base_dir = os.path.commonpath([image_norm, base_norm]) == base_norm
        except ValueError:
            # Windows 跨盘符（如 C: 与 E:）会触发 ValueError。
            in_base_dir = False

        if in_base_dir:
            rel_path = os.path.relpath(image_abs, base_abs)
            return rel_path.replace(os.sep, "/")

        # 回退为稳定的规范化绝对路径ID。
        return image_norm.replace("\\", "/")

    def batch_validate_images(self, image_files: List[Dict[str, str]]) -> List[Dict[str, str]]:
        """批量验证图片文件"""
        valid_images = []

        for i, image_info in enumerate(image_files, 1):
            print(f"正在验证图片 {i}/{len(image_files)}: {image_info['name']}")

            if self.validate_image(image_info["path"]):
                # 获取详细图片信息
                detailed_info = self.get_image_info(image_info["path"])
                if detailed_info:
                    image_info.update(detailed_info)
                    valid_images.append(image_info)
                else:
                    print(f"跳过无效图片: {image_info['path']}")
            else:
                print(f"跳过损坏的图片: {image_info['path']}")

        print(f"验证完成，有效图片: {len(valid_images)} 个")
        return valid_images
