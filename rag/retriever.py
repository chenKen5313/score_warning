"""
检索器模块 - 从向量存储中检索相关文档
封装检索功能，支持自定义检索参数
"""

import sys
from pathlib import Path
from typing import List, Dict, Any, Optional

sys.path.append(str(Path(__file__).parent.parent))

from langchain_core.documents import Document
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough
from langchain_core.prompts import PromptTemplate
from config import RAG_CONFIG


class Retriever:
    """检索器类"""

    def __init__(
        self,
        vectorstore_manager,
        top_k: int = None,
        score_threshold: float = None,
    ):
        """
        初始化检索器

        Args:
            vectorstore_manager: VectorStoreManager实例
            top_k: 检索返回的文档数量
            score_threshold: 相似度阈值
        """
        self.vectorstore_manager = vectorstore_manager
        self.top_k = top_k or RAG_CONFIG["top_k"]
        self.score_threshold = score_threshold or RAG_CONFIG["score_threshold"]

    def retrieve(self, query: str) -> List[Document]:
        """
        检索与查询相关的文档

        Args:
            query: 查询文本

        Returns:
            相关文档列表
        """
        results = self.vectorstore_manager.similarity_search(
            query=query,
            top_k=self.top_k,
            score_threshold=self.score_threshold,
        )
        return results

    def retrieve_with_scores(self, query: str) -> List[tuple]:
        """
        检索文档并返回相似度分数

        Args:
            query: 查询文本

        Returns:
            (文档, 分数)元组列表
        """
        return self.vectorstore_manager.similarity_search(
            query=query,
            top_k=self.top_k,
            score_threshold=self.score_threshold,
        )

    def format_docs(self, docs: List[Document]) -> str:
        """
        格式化文档列表为字符串，用于prompt构建

        Args:
            docs: Document列表

        Returns:
            格式化后的字符串
        """
        if not docs:
            return ""

        formatted = []
        for i, doc in enumerate(docs, 1):
            formatted.append(f"【文档{i}】\n{doc.page_content}")

        return "\n\n".join(formatted)

    def get_relevant_context(self, query: str) -> tuple[str, List[Document]]:
        """
        获取与查询相关的上下文信息

        Args:
            query: 查询文本

        Returns:
            (格式化后的上下文字符串, 原始文档列表)
        """
        docs = self.retrieve(query)
        context = self.format_docs(docs)
        return context, docs
