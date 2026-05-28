import base64
import math
import os
from typing import List

import requests

from client.config import Config


class MultimodalModelClient:
    """多模态模型客户端，用于调用 clips 模型"""

    def __init__(self):
        self.base_url = Config.MULTIMODAL_SERVER_URL
        self.headers = {"Content-Type": "application/json"}

    def encode_text(self, text: str) -> List[float]:
        """获取文本的向量表示"""
        try:
            # 验证和截断输入文本
            if not text or not text.strip():
                raise ValueError("输入文本不能为空")

            # 简单估算token数量（中文约2字符=1token）
            estimated_tokens = len(text) // 2
            if estimated_tokens > 500:  # 留一点余量
                print(f"警告: 文本较长 ({estimated_tokens} tokens), 将截断")
                # 截断到约400字符
                text = text[:800]  # 约400tokens
                print(f"截断后文本: {text[:100]}...")

            payload = {"texts": [text.strip()]}

            response = requests.post(
                f"{self.base_url}/embedding/text", headers=self.headers, json=payload, timeout=30
            )

            if response.status_code == 200:
                result = response.json()
                return result["embeddings"][0]
            else:
                raise Exception(f"API调用失败: {response.status_code}, {response.text}")

        except Exception as e:
            print(f"文本向量化失败: {e}")
            raise

    def encode_image(self, image_path: str) -> List[float]:
        """获取图片的向量表示"""
        try:
            # 验证图片文件
            if not os.path.exists(image_path):
                raise ValueError(f"图片文件不存在: {image_path}")

            file_size = os.path.getsize(image_path)
            print(f"处理图片: {os.path.basename(image_path)} ({file_size / 1024 / 1024:.2f} MB)")

            # 直接上传文件到本地服务器
            with open(image_path, "rb") as image_file:
                files = {"file": image_file}
                response = requests.post(
                    f"{self.base_url}/embedding/image", files=files, timeout=60
                )

            if response.status_code == 200:
                result = response.json()
                return result["embedding"]
            else:
                raise Exception(f"API调用失败: {response.status_code}, {response.text}")

        except Exception as e:
            print(f"图片向量化失败: {e}")
            raise

    def encode_image_from_bytes(self, image_bytes: bytes) -> List[float]:
        """从字节数据获取图片的向量表示"""
        try:
            # 检查数据大小
            data_size_mb = len(image_bytes) / (1024 * 1024)
            print(f"处理图片数据: {data_size_mb:.2f} MB")

            # 直接上传字节数据到本地服务器
            files = {"file": ("image.jpg", image_bytes, "image/jpeg")}
            response = requests.post(f"{self.base_url}/embedding/image", files=files, timeout=60)

            if response.status_code == 200:
                result = response.json()
                return result["embedding"]
            else:
                raise Exception(f"API调用失败: {response.status_code}, {response.text}")

        except Exception as e:
            print(f"图片向量化失败: {e}")
            raise

    def test_connection(self) -> bool:
        """测试模型连接是否正常"""
        try:
            # 测试文本向量化
            test_embedding = self.encode_text("测试连接")
            if len(test_embedding) != Config.VECTOR_SIZE:
                print(
                    f"警告: 文本向量维度 {len(test_embedding)} 与期望 {Config.VECTOR_SIZE} 不匹配"
                )
                return False

            print(f"文本向量化测试成功，向量维度: {len(test_embedding)}")
            return True
        except Exception as e:
            print(f"连接测试失败: {e}")
            return False

    def validate_embedding(self, embedding: List[float]) -> bool:
        """验证向量是否有效"""
        if not embedding:
            return False

        # 检查是否为数值
        if not all(isinstance(x, (int, float)) for x in embedding):
            return False

        # 检查是否有无效值
        if any(math.isnan(x) or math.isinf(x) for x in embedding):
            return False

        # 检查向量维度
        if len(embedding) != Config.VECTOR_SIZE:
            print(f"警告: 向量维度 {len(embedding)} 与期望 {Config.VECTOR_SIZE} 不匹配")

        # 检查向量范数（避免全零向量）
        norm = math.sqrt(sum(x * x for x in embedding))
        if norm < 1e-10:
            print("警告: 向量范数过小，可能是无效向量")
            return False

        return True

    def estimate_base64_tokens(self, image_bytes: bytes) -> int:
        """直接计算base64编码后的token数量"""
        try:
            # 直接转换为base64计算长度（最准确）
            base64_data = base64.b64encode(image_bytes).decode("utf-8")
            return len(base64_data)

        except Exception as e:
            print(f"估算token数量失败: {e}")
            # 回退到基于原始大小的估算
            return len(image_bytes) * 4 // 3  # base64编码会增加约33%的大小
