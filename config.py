"""
配置文件 - 学业预警知识问答系统
包含RAG系统所需的各项配置参数
"""

import os
from pathlib import Path

# 加载.env环境变量
try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass  # 如果没有安装python-dotenv，继续使用系统环境变量

# 项目根目录
BASE_DIR = Path(__file__).parent

# 知识库路径
KNOWLEDGE_BASE_PATH = BASE_DIR / "knowledge_base" / "academic_warning.txt"

# 向量数据库路径
VECTORSTORE_PATH = BASE_DIR / "vectorstore" / "faiss_index"

# LLM配置 - 使用Ollama本地模型
LLM_CONFIG = {
    "base_url": os.getenv("OLLAMA_BASE_URL", "http://localhost:11434"),
    "model": os.getenv("OLLAMA_MODEL", "qwen3:0.6b"),  # Ollama模型名称
    "temperature": 0.7,
}

# Embedding配置 - 使用Ollama本地模型
EMBEDDING_CONFIG = {
    "model": os.getenv("OLLAMA_EMBEDDING_MODEL", "qwen3-embedding:0.6b"),
}

# RAG配置
RAG_CONFIG = {
    "chunk_size": 500,           # 文本分割块大小
    "chunk_overlap": 50,         # 块重叠大小
    "top_k": 3,                  # 检索返回的最相关文档数
    "score_threshold": 0.5,      # 相似度阈值
}

# 应用配置
APP_CONFIG = {
    "host": "0.0.0.0",
    "port": 5000,
    "debug": True,
    "title": "学业预警知识问答系统",
    "description": "基于RAG技术的广州软件学院学业预警政策问答助手",
}
