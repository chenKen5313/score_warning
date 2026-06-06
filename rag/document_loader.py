"""
文档加载模块 - 从知识库加载文档
支持加载txt文件并转换为LangChain Document对象
"""

import sys
from pathlib import Path
from typing import List

# 添加项目根目录到路径
sys.path.append(str(Path(__file__).parent.parent))

from langchain_core.documents import Document
from config import KNOWLEDGE_BASE_PATH


class DocumentLoader:
    """文档加载器类"""

    def __init__(self, file_path: str = None):
        """
        初始化文档加载器

        Args:
            file_path: 文档路径，默认为配置文件中的知识库路径
        """
        self.file_path = Path(file_path) if file_path else KNOWLEDGE_BASE_PATH

    def load(self) -> List[Document]:
        """
        加载文档并转换为LangChain Document列表

        Returns:
            Document列表
        """
        if not self.file_path.exists():
            raise FileNotFoundError(f"知识库文件不存在: {self.file_path}")

        # 读取文本文件内容
        with open(self.file_path, "r", encoding="utf-8") as f:
            content = f.read()

        # 创建Document对象
        # 文本较小时可以作为一个document处理
        doc = Document(
            page_content=content,
            metadata={
                "source": str(self.file_path),
                "file_name": self.file_path.name,
            }
        )

        return [doc]

    def load_with_chunking(self) -> List[Document]:
        """
        加载文档并返回原始内容（用于后续分割）

        Returns:
            原始文本内容
        """
        if not self.file_path.exists():
            raise FileNotFoundError(f"知识库文件不存在: {self.file_path}")

        with open(self.file_path, "r", encoding="utf-8") as f:
            content = f.read()

        return content
