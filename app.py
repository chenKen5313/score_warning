"""
学业预警知识问答系统 - 主应用文件
基于LangChain和RAG技术的智能问答系统
提供Flask Web界面，支持命令行交互
"""

import sys
from pathlib import Path
from typing import Dict, Any, Optional

# 添加项目根目录到路径
sys.path.insert(0, str(Path(__file__).parent))

from flask import Flask, request, jsonify, render_template_string
from flask_cors import CORS

from config import APP_CONFIG, KNOWLEDGE_BASE_PATH, VECTORSTORE_PATH
from rag import (
    DocumentLoader,
    TextSplitter,
    VectorStoreManager,
    Retriever,
    QARetrievalChain,
)


class AcademicWarningQA:
    """学业预警问答系统主类"""

    def __init__(self):
        """初始化问答系统"""
        self.vectorstore_manager: Optional[VectorStoreManager] = None
        self.retriever: Optional[Retriever] = None
        self.qa_chain: Optional[QARetrievalChain] = None
        self._initialized = False

    def initialize(self, recreate_vectorstore: bool = False) -> bool:
        """
        初始化RAG系统组件

        Args:
            recreate_vectorstore: 是否重新创建向量存储

        Returns:
            初始化是否成功
        """
        try:
            print("正在初始化学业预警知识问答系统...")

            # 1. 加载文档
            print("1. 加载知识库文档...")
            doc_loader = DocumentLoader(str(KNOWLEDGE_BASE_PATH))
            raw_content = doc_loader.load_with_chunking()

            # 2. 分割文本
            print("2. 分割文档文本...")
            text_splitter = TextSplitter()
            chunks = text_splitter.split_text(raw_content)

            # 3. 创建文档对象
            documents = []
            for i, chunk in enumerate(chunks):
                from langchain_core.documents import Document
                doc = Document(
                    page_content=chunk,
                    metadata={"chunk_id": i, "source": str(KNOWLEDGE_BASE_PATH)}
                )
                documents.append(doc)

            # 4. 向量化并存储
            print("3. 创建向量索引...")
            self.vectorstore_manager = VectorStoreManager()

            # 检查是否需要重新创建向量存储
            vectorstore_exists = VECTORSTORE_PATH.exists()

            if vectorstore_exists:
                import shutil
                if recreate_vectorstore:
                    print("   删除旧向量存储...")
                    shutil.rmtree(str(VECTORSTORE_PATH))
                    vectorstore_exists = False

            if vectorstore_exists:
                print("   加载已有向量存储...")
                self.vectorstore_manager.load_vectorstore(str(VECTORSTORE_PATH))
            else:
                print("   创建新向量存储...")
                self.vectorstore_manager.create_vectorstore(documents)
                self.vectorstore_manager.save_vectorstore(str(VECTORSTORE_PATH))

            # 5. 创建检索器
            print("4. 初始化检索器...")
            self.retriever = Retriever(self.vectorstore_manager)

            # 6. 构建问答链
            print("5. 构建问答链...")
            self.qa_chain = QARetrievalChain(self.retriever)

            self._initialized = True
            print("初始化完成！")
            return True

        except Exception as e:
            print(f"初始化失败: {e}")
            import traceback
            traceback.print_exc()
            return False

    def ask(self, question: str) -> Dict[str, Any]:
        """
        问答接口

        Args:
            question: 用户问题

        Returns:
            包含回答和来源的字典
        """
        if not self._initialized:
            return {
                "answer": "系统未初始化，请先调用initialize()方法。",
                "source_documents": [],
                "question": question,
            }

        try:
            result = self.qa_chain.ask_with_sources(question)
            # 将Document对象转换为可序列化的字典
            if "source_documents" in result:
                result["source_documents"] = [
                    {
                        "content": doc.page_content[:200] + "..." if len(doc.page_content) > 200 else doc.page_content,
                        "metadata": doc.metadata
                    }
                    for doc in result["source_documents"]
                ]
            return result
        except Exception as e:
            import traceback
            traceback.print_exc()
            return {
                "answer": f"处理问题时出错: {str(e)}",
                "source_documents": [],
                "question": question,
            }


# Flask应用设置
app = Flask(__name__)
CORS(app)

# 初始化问答系统
qa_system = AcademicWarningQA()

# HTML模板
HTML_TEMPLATE = """
<!DOCTYPE html>
<html lang="zh-CN">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>{{ title }}</title>
    <style>
        * {
            margin: 0;
            padding: 0;
            box-sizing: border-box;
        }
        body {
            font-family: "Microsoft YaHei", "Segoe UI", Arial, sans-serif;
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            min-height: 100vh;
            padding: 20px;
        }
        .container {
            max-width: 900px;
            margin: 0 auto;
        }
        .header {
            text-align: center;
            color: white;
            margin-bottom: 30px;
        }
        .header h1 {
            font-size: 2em;
            margin-bottom: 10px;
        }
        .header p {
            opacity: 0.9;
        }
        .chat-container {
            background: white;
            border-radius: 15px;
            box-shadow: 0 10px 40px rgba(0,0,0,0.2);
            overflow: hidden;
        }
        .chat-box {
            height: 400px;
            overflow-y: auto;
            padding: 20px;
            background: #f5f7fa;
        }
        .message {
            margin-bottom: 15px;
            animation: fadeIn 0.3s ease;
        }
        @keyframes fadeIn {
            from { opacity: 0; transform: translateY(10px); }
            to { opacity: 1; transform: translateY(0); }
        }
        .user-message {
            text-align: right;
        }
        .user-message .content {
            background: #667eea;
            color: white;
            padding: 12px 18px;
            border-radius: 18px 18px 0 18px;
            display: inline-block;
            max-width: 80%;
            text-align: left;
        }
        .bot-message {
            text-align: left;
        }
        .bot-message .content {
            background: white;
            color: #333;
            padding: 12px 18px;
            border-radius: 18px 18px 18px 0;
            display: inline-block;
            max-width: 80%;
            box-shadow: 0 2px 5px rgba(0,0,0,0.1);
            white-space: pre-wrap;
            line-height: 1.6;
        }
        .input-area {
            display: flex;
            padding: 15px;
            background: white;
            border-top: 1px solid #eee;
        }
        .input-area input {
            flex: 1;
            padding: 12px 18px;
            border: 2px solid #e0e0e0;
            border-radius: 25px;
            font-size: 16px;
            outline: none;
            transition: border-color 0.3s;
        }
        .input-area input:focus {
            border-color: #667eea;
        }
        .input-area button {
            margin-left: 10px;
            padding: 12px 30px;
            background: #667eea;
            color: white;
            border: none;
            border-radius: 25px;
            font-size: 16px;
            cursor: pointer;
            transition: background 0.3s;
        }
        .input-area button:hover {
            background: #5568d3;
        }
        .input-area button:disabled {
            background: #ccc;
            cursor: not-allowed;
        }
        .loading {
            text-align: center;
            padding: 20px;
            color: #666;
        }
        .example-questions {
            padding: 15px 20px;
            background: #f0f4ff;
            border-top: 1px solid #e0e0e0;
        }
        .example-questions h4 {
            color: #667eea;
            margin-bottom: 10px;
            font-size: 14px;
        }
        .example-questions ul {
            list-style: none;
            display: flex;
            flex-wrap: wrap;
            gap: 8px;
        }
        .example-questions li {
            background: white;
            padding: 6px 14px;
            border-radius: 15px;
            font-size: 13px;
            color: #555;
            cursor: pointer;
            border: 1px solid #ddd;
            transition: all 0.2s;
        }
        .example-questions li:hover {
            background: #667eea;
            color: white;
            border-color: #667eea;
        }
        .sources {
            margin-top: 10px;
            padding-top: 10px;
            border-top: 1px dashed #ddd;
            font-size: 12px;
            color: #888;
        }
    </style>
</head>
<body>
    <div class="container">
        <div class="header">
            <h1>{{ title }}</h1>
            <p>{{ description }}</p>
        </div>
        <div class="chat-container">
            <div class="chat-box" id="chatBox">
                <div class="message bot-message">
                    <div class="content">您好！我是学业预警知识问答助手，可以帮您解答关于广州软件学院软件与人工智能学院本科生学业预警实施办法的相关问题。</div>
                </div>
            </div>
            <div class="example-questions">
                <h4>试试这样问：</h4>
                <ul>
                    <li onclick="askQuestion(this.textContent)">学业预警分为几个等级？</li>
                    <li onclick="askQuestion(this.textContent)">红色预警的条件是什么？</li>
                    <li onclick="askQuestion(this.textContent)">黄色预警后学校会采取什么措施？</li>
                    <li onclick="askQuestion(this.textContent)">一学期不及格几门课会触发预警？</li>
                </ul>
            </div>
            <div class="input-area">
                <input type="text" id="questionInput" placeholder="请输入您的问题..." onkeypress="handleKeyPress(event)">
                <button onclick="sendQuestion()" id="sendBtn">发送</button>
            </div>
        </div>
    </div>

    <script>
        function askQuestion(question) {
            document.getElementById('questionInput').value = question;
            sendQuestion();
        }

        function handleKeyPress(event) {
            if (event.key === 'Enter' && !event.shiftKey) {
                event.preventDefault();
                sendQuestion();
            }
        }

        async function sendQuestion() {
            const input = document.getElementById('questionInput');
            const btn = document.getElementById('sendBtn');
            const chatBox = document.getElementById('chatBox');
            const question = input.value.trim();

            if (!question) return;

            // 添加用户消息
            chatBox.innerHTML += `
                <div class="message user-message">
                    <div class="content">${escapeHtml(question)}</div>
                </div>
            `;

            input.value = '';
            btn.disabled = true;
            btn.textContent = '思考中...';

            // 添加加载提示
            const loadingDiv = document.createElement('div');
            loadingDiv.className = 'message bot-message';
            loadingDiv.innerHTML = '<div class="content loading">正在思考...</div>';
            chatBox.appendChild(loadingDiv);
            chatBox.scrollTop = chatBox.scrollHeight;

            try {
                const response = await fetch('/api/ask', {
                    method: 'POST',
                    headers: { 'Content-Type': 'application/json' },
                    body: JSON.stringify({ question: question })
                });

                const data = await response.json();

                // 移除加载提示
                chatBox.removeChild(loadingDiv);

                // 添加机器人回复
                const sourcesHtml = data.source_documents && data.source_documents.length > 0
                    ? `<div class="sources">参考了 ${data.source_documents.length} 个相关文档</div>`
                    : '';

                chatBox.innerHTML += `
                    <div class="message bot-message">
                        <div class="content">${escapeHtml(data.answer)}${sourcesHtml}</div>
                    </div>
                `;
            } catch (error) {
                chatBox.removeChild(loadingDiv);
                chatBox.innerHTML += `
                    <div class="message bot-message">
                        <div class="content">抱歉，服务出现错误，请稍后再试。</div>
                    </div>
                `;
            }

            btn.disabled = false;
            btn.textContent = '发送';
            chatBox.scrollTop = chatBox.scrollHeight;
        }

        function escapeHtml(text) {
            const div = document.createElement('div');
            div.textContent = text;
            return div.innerHTML;
        }
    </script>
</body>
</html>
"""


@app.route("/")
def index():
    """首页路由"""
    return render_template_string(
        HTML_TEMPLATE,
        title=APP_CONFIG["title"],
        description=APP_CONFIG["description"],
    )


@app.route("/api/ask", methods=["POST"])
def ask():
    """问答API接口"""
    data = request.get_json()
    question = data.get("question", "")

    if not question:
        return jsonify({"error": "问题不能为空"}), 400

    result = qa_system.ask(question)
    return jsonify(result)


def run_cli():
    """命令行交互模式"""
    print("\n" + "=" * 50)
    print("学业预警知识问答系统 - 命令行模式")
    print("=" * 50)
    print("输入您的问题，按回车发送。输入 'quit' 或 'exit' 退出。")
    print("-" * 50 + "\n")

    while True:
        try:
            question = input("您: ").strip()

            if question.lower() in ["quit", "exit", "q"]:
                print("\n感谢使用，再见！")
                break

            if not question:
                continue

            result = qa_system.ask(question)

            print("\n回答:")
            print("-" * 40)
            print(result["answer"])
            print("-" * 40)

            if result.get("source_documents"):
                print(f"\n参考了 {len(result['source_documents'])} 个相关文档")

            print()

        except KeyboardInterrupt:
            print("\n\n已退出问答系统。")
            break
        except Exception as e:
            print(f"\n错误: {e}\n")


def main():
    """主入口函数"""
    # 根据参数决定运行模式
    import argparse

    parser = argparse.ArgumentParser(description="学业预警知识问答系统")
    parser.add_argument(
        "--mode",
        choices=["web", "cli"],
        default="web",
        help="运行模式: web(网页) 或 cli(命令行)",
    )
    parser.add_argument(
        "--recreate",
        action="store_true",
        help="强制重新创建向量存储",
    )
    parser.add_argument(
        "--host",
        default=APP_CONFIG["host"],
        help="Web服务主机地址",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=APP_CONFIG["port"],
        help="Web服务端口",
    )

    args = parser.parse_args()

    # 初始化系统（根据recreate参数决定是否重建向量存储）
    init_ok = qa_system.initialize(recreate_vectorstore=args.recreate)

    if not init_ok:
        print("系统初始化失败，请检查配置和网络连接。")
        sys.exit(1)

    if args.mode == "web":
        print(f"\n启动Web服务: http://{args.host}:{args.port}")
        app.run(host=args.host, port=args.port, debug=APP_CONFIG["debug"])
    else:
        run_cli()


if __name__ == "__main__":
    main()
