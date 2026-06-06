# 学业预警知识问答系统

基于LangChain和RAG（检索增强生成）技术的智能问答系统，专注于解答广州软件学院软件与人工智能学院本科生学业预警实施办法的相关问题。

## 功能特性

- **RAG检索增强**：使用向量数据库进行语义检索，提供准确的政策问答
- **本地LLM支持**：支持Ollama本地模型（qwen3:0.6b），保护隐私
- **本地Embedding**：使用qwen3-embedding:0.6b进行文本向量化
- **友好Web界面**：基于Flask的现代化问答界面
- **命令行模式**：支持CLI交互式问答

## 技术栈

- **框架**：LangChain + Flask
- **向量数据库**：FAISS
- **LLM**：Ollama (qwen3:0.6b)
- **Embedding**：qwen3-embedding:0.6b

## 项目结构

```
AcademicEarlyWarning_RAG/
├── app.py                      # 主应用（Web + CLI）
├── config.py                   # 配置文件
├── requirements.txt            # 依赖列表
├── test_ollama.py              # Ollama连接测试
├── rag/
│   ├── __init__.py           # RAG模块导出
│   ├── document_loader.py     # 文档加载器
│   ├── text_splitter.py      # 文本分割器
│   ├── vectorstore.py        # 向量存储管理
│   ├── retriever.py          # 检索器
│   └── chain.py              # LangChain问答链
└── knowledge_base/
    └── academic_warning.txt   # 学业预警政策知识库
```

## 安装部署

### 1. 安装依赖

```bash
pip install -r requirements.txt
```

### 2. 安装并启动Ollama

```bash
# 安装Ollama
# 参考 https://ollama.com/

# 拉取所需的模型
ollama pull qwen3:0.6b
ollama pull qwen3-embedding:0.6b

# 启动Ollama服务
ollama serve
```

### 3. 配置环境变量（可选）

创建 `.env` 文件：

```env
OLLAMA_BASE_URL=http://localhost:11434
OLLAMA_MODEL=qwen3:0.6b
OLLAMA_EMBEDDING_MODEL=qwen3-embedding:0.6b
```

### 4. 运行应用

```bash
# Web模式
python app.py --mode web

# 命令行模式
python app.py --mode cli
```

### 5. 访问服务

- Web界面：http://localhost:5000
- API接口：POST /api/ask

## 使用示例

### Web界面

启动后访问 http://localhost:5000 ，可输入以下问题进行测试：

- 学业预警分为几个等级？
- 红色预警的条件是什么？
- 黄色预警后学校会采取什么措施？
- 一学期不及格几门课会触发预警？

### API调用

```bash
curl -X POST http://localhost:5000/api/ask \
  -H "Content-Type: application/json" \
  -d '{"question": "学业预警分为几个等级？"}'
```

### 命令行模式

```bash
python app.py --mode cli
# 输入: 学业预警分为几个等级？
```

## 配置说明

可在 `config.py` 中修改以下配置：

| 配置项 | 说明 | 默认值 |
|--------|------|--------|
| `OLLAMA_BASE_URL` | Ollama服务地址 | http://localhost:11434 |
| `OLLAMA_MODEL` | LLM模型名称 | qwen3:0.6b |
| `OLLAMA_EMBEDDING_MODEL` | Embedding模型 | qwen3-embedding:0.6b |
| `chunk_size` | 文本分割块大小 | 500 |
| `chunk_overlap` | 块重叠大小 | 50 |
| `top_k` | 检索返回文档数 | 3 |

## 政策依据

本系统基于《广州软件学院软件与人工智能学院本科生学业预警实施办法》，包含：

- 学业预警的定义与等级（黄色、橙色、红色）
- 各等级预警的触发条件
- 预警后的处理措施
- 预警档案管理
- 责任分工

## 注意事项

- 确保Ollama服务正常运行后再启动应用
- 首次运行会自动创建向量索引，需要几分钟时间
- 如需重新创建向量索引，使用 `--recreate` 参数

## License

MIT License
