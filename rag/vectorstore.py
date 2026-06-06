"""
向量存储模块 - 管理文档的向量化和存储
使用FAISS作为向量数据库，Ollama作为Embedding服务
"""

import sys
import os
from pathlib import Path
from typing import List, Optional
import json
import urllib.request

sys.path.append(str(Path(__file__).parent.parent))

from langchain_core.documents import Document
from langchain_community.vectorstores import FAISS
from langchain.embeddings.base import Embeddings
from config import EMBEDDING_CONFIG, VECTORSTORE_PATH, RAG_CONFIG


class OllamaEmbeddings(Embeddings):
    """Ollama嵌入模型封装"""

    def __init__(
        self,
        model: str = "qwen3-embedding:0.6b",
        base_url: str = "http://localhost:11434",
    ):
        self.model = model
        self.base_url = base_url

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        """批量嵌入文档"""
        embeddings = []
        for text in texts:
            emb = self._embed(text)
            embeddings.append(emb)
        return embeddings

    def embed_query(self, text: str) -> List[float]:
        """嵌入单个查询"""
        return self._embed(text)

    def _embed(self, text: str) -> List[float]:
        """调用Ollama API获取嵌入"""
        url = f"{self.base_url}/api/embeddings"

        payload = {
            "model": self.model,
            "prompt": text,
        }

        data = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(
            url,
            data=data,
            headers={"Content-Type": "application/json"}
        )

        try:
            with urllib.request.urlopen(req, timeout=60) as response:
                result = json.loads(response.read().decode("utf-8"))
                return result.get("embedding", [])
        except Exception as e:
            raise Exception(f"Ollama Embedding API error: {str(e)}")

    def __call__(self, text: str) -> List[float]:
        """支持直接调用"""
        return self.embed_query(text)


class VectorStoreManager:
    """向量存储管理器类"""

    def __init__(
        self,
        embedding_model: str = None,
        api_key: str = None,
    ):
        """
        初始化向量存储管理器

        Args:
            embedding_model: Embedding模型名称
            api_key: API密钥（此参数为兼容保留）
        """
        self.embedding_model = embedding_model or EMBEDDING_CONFIG.get("model", "qwen3-embedding:0.6b")
        self.api_key = api_key

        # 初始化Embedding函数
        self.embeddings = OllamaEmbeddings(
            model=self.embedding_model,
            base_url=os.getenv("OLLAMA_BASE_URL", "http://localhost:11434"),
        )

        self.vectorstore: Optional[FAISS] = None

    def create_vectorstore(self, documents: List[Document]) -> FAISS:
        """
        从Document列表创建向量存储

        Args:
            documents: Document列表

        Returns:
            FAISS向量存储对象
        """
        # 提取文档内容
        texts = [doc.page_content for doc in documents]
        metadatas = [doc.metadata for doc in documents]

        # 创建向量存储
        self.vectorstore = FAISS.from_texts(
            texts=texts,
            embedding=self.embeddings,
            metadatas=metadatas,
        )
        return self.vectorstore

    def save_vectorstore(self, persist_directory: str = None) -> None:
        """
        保存向量存储到磁盘

        Args:
            persist_directory: 保存路径
        """
        if self.vectorstore is None:
            raise ValueError("向量存储未初始化，请先创建向量存储")

        save_path = Path(persist_directory) if persist_directory else VECTORSTORE_PATH
        save_path.mkdir(parents=True, exist_ok=True)

        self.vectorstore.save_local(str(save_path))
        print(f"向量存储已保存到: {save_path}")

    def load_vectorstore(self, persist_directory: str = None) -> FAISS:
        """
        从磁盘加载向量存储

        Args:
            persist_directory: 加载路径

        Returns:
            FAISS向量存储对象
        """
        load_path = Path(persist_directory) if persist_directory else VECTORSTORE_PATH

        if not load_path.exists():
            raise FileNotFoundError(f"向量存储路径不存在: {load_path}")

        self.vectorstore = FAISS.load_local(
            str(load_path),
            self.embeddings,
            allow_dangerous_deserialization=True,
        )
        return self.vectorstore

    def similarity_search(
        self,
        query: str,
        top_k: int = None,
        score_threshold: float = None,
    ) -> List[Document]:
        """
        执行相似度搜索

        Args:
            query: 查询文本
            top_k: 返回的最相似文档数量
            score_threshold: 相似度阈值（此参数暂未使用）

        Returns:
            最相似的Document列表
        """
        if self.vectorstore is None:
            raise ValueError("向量存储未初始化，请先创建或加载向量存储")

        k = top_k or RAG_CONFIG["top_k"]

        # 使用标准similarity_search
        docs = self.vectorstore.similarity_search(query=query, k=k)
        return docs

    def get_retriever(self):
        """
        获取检索器对象

        Returns:
            VectorStoreRetriever对象
        """
        if self.vectorstore is None:
            raise ValueError("向量存储未初始化，请先创建或加载向量存储")

        return self.vectorstore.as_retriever(
            search_kwargs={
                "k": RAG_CONFIG["top_k"],
            }
        )
