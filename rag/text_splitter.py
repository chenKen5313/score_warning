"""
文本分割模块 - 将长文档分割成小块
使用LangChain的文本分割器，支持重叠设置
"""

import sys
from pathlib import Path
from typing import List

sys.path.append(str(Path(__file__).parent.parent))

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from config import RAG_CONFIG


class TextSplitter:
    """文本分割器类"""

    def __init__(
        self,
        chunk_size: int = None,
        chunk_overlap: int = None,
    ):
        """
        初始化文本分割器

        Args:
            chunk_size: 每个文本块的最大字符数
            chunk_overlap: 相邻文本块之间的重叠字符数
        """
        self.chunk_size = chunk_size or RAG_CONFIG["chunk_size"]
        self.chunk_overlap = chunk_overlap or RAG_CONFIG["chunk_overlap"]

        # 初始化LangChain的RecursiveCharacterTextSplitter
        # 支持多种分割符，按优先级尝试
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=self.chunk_size,
            chunk_overlap=self.chunk_overlap,
            length_function=len,
            separators=["\n\n", "\n", "。", "！", "？", "，", " ", ""],
        )

    def split_text(self, text: str) -> List[str]:
        """
        将长文本分割成小块

        Args:
            text: 待分割的文本

        Returns:
            分割后的文本块列表
        """
        return self.text_splitter.split_text(text)

    def split_documents(self, documents: List[Document]) -> List[Document]:
        """
        将Document列表分割成更小的Document块

        Args:
            documents: Document列表

        Returns:
            分割后的Document列表
        """
        return self.text_splitter.split_documents(documents)
