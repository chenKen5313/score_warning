"""
LangChain问答链模块 - 构建RAG问答系统
使用LangChain Expression Language (LCEL) 构建问答链
"""

import sys
from pathlib import Path
from typing import Dict, Any, Optional, List
import json
import urllib.request

sys.path.append(str(Path(__file__).parent.parent))

from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.documents import Document
from config import LLM_CONFIG
from .retriever import Retriever


class ChatOllama:
    """Ollama本地模型封装"""

    def __init__(
        self,
        model: str = "qwen3:0.6b",
        base_url: str = "http://localhost:11434",
        temperature: float = 0.7,
        **kwargs
    ):
        self.model = model
        self.base_url = base_url
        self.temperature = temperature

    def __call__(self, messages: List) -> str:
        """
        调用Ollama模型生成回复

        Args:
            messages: 消息列表

        Returns:
            生成的回复文本
        """
        # 将消息列表转换为Ollama格式
        ollama_messages = []
        for msg in messages:
            if hasattr(msg, "content"):
                content = msg.content
            elif isinstance(msg, dict):
                content = msg.get("content", "")
            else:
                content = str(msg)

            # 判断消息角色
            if "system" in msg.__class__.__name__.lower() or "system" in str(type(msg)).lower():
                role = "system"
            elif hasattr(msg, "type") and msg.type == "human":
                role = "user"
            else:
                role = "user"

            ollama_messages.append({
                "role": role,
                "content": content
            })

        # 调用Ollama API
        url = f"{self.base_url}/api/chat"

        payload = {
            "model": self.model,
            "messages": ollama_messages,
            "temperature": self.temperature,
            "stream": False
        }

        data = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(
            url,
            data=data,
            headers={"Content-Type": "application/json"}
        )

        try:
            with urllib.request.urlopen(req, timeout=120) as response:
                result = json.loads(response.read().decode("utf-8"))
                return result.get("message", {}).get("content", "")
        except Exception as e:
            raise Exception(f"Ollama API error: {str(e)}")


class QARetrievalChain:
    """问答检索链类"""

    # RAG系统提示词模板
    SYSTEM_PROMPT = """你是一个专业的学业预警政策问答助手，专注于回答关于广州软件学院软件与人工智能学院本科生学业预警实施办法的问题。

请根据以下检索到的上下文信息，准确、完整地回答用户的问题。如果上下文中没有相关信息，请基于你对学业预警政策的一般知识进行回答，同时说明这一点。

注意：
1. 回答要准确引用相关条款
2. 对于涉及具体数值（如课程门数、绩点等）的问题，要明确说明
3. 回答要条理清晰，便于理解
4. 如有需要，可以适当举例说明

上下文信息：
{context}

用户问题：{question}

请给出回答："""

    def __init__(
        self,
        retriever: Retriever,
        llm_config: dict = None,
    ):
        """
        初始化问答链

        Args:
            retriever: Retriever实例
            llm_config: LLM配置字典
        """
        self.retriever = retriever
        self.llm_config = llm_config or LLM_CONFIG

        # 初始化LLM (Ollama)
        self.llm = ChatOllama(
            model=self.llm_config.get("model", "qwen3:0.6b"),
            base_url=self.llm_config.get("base_url", "http://localhost:11434"),
            temperature=self.llm_config.get("temperature", 0.7),
        )

    def invoke(self, question: str, chat_history: list = None) -> Dict[str, Any]:
        """
        执行问答

        Args:
            question: 用户问题
            chat_history: 对话历史（可选）

        Returns:
            包含回答和来源信息的字典
        """
        # 检索相关文档
        docs = self.retriever.retrieve(question)

        # 获取上下文
        context = self.retriever.format_docs(docs)

        # 构建完整提示
        full_prompt = self.SYSTEM_PROMPT.format(context=context, question=question)

        # 调用LLM
        answer = self.llm([full_prompt])

        return {
            "answer": answer,
            "source_documents": docs,
            "question": question,
        }

    def ask(self, question: str) -> str:
        """
        简单问答接口

        Args:
            question: 用户问题

        Returns:
            回答文本
        """
        result = self.invoke(question)
        return result["answer"]

    def ask_with_sources(self, question: str) -> Dict[str, Any]:
        """
        带来源信息的问答接口

        Args:
            question: 用户问题

        Returns:
            包含回答和来源的字典
        """
        return self.invoke(question)
