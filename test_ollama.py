"""
Ollama连接测试脚本
"""
import json
import urllib.request

def test_embedding():
    """测试embedding模型"""
    print("测试Embedding API...")
    url = "http://localhost:11434/api/embeddings"
    payload = {
        "model": "qwen3-embedding:0.6b",
        "prompt": "这是一个测试",
    }
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=data,
        headers={"Content-Type": "application/json"}
    )
    try:
        with urllib.request.urlopen(req, timeout=30) as response:
            result = json.loads(response.read().decode("utf-8"))
            print(f"Embedding成功! 维度: {len(result.get('embedding', []))}")
            return True
    except Exception as e:
        print(f"Embedding失败: {e}")
        return False

def test_chat():
    """测试chat模型"""
    print("\n测试Chat API...")
    url = "http://localhost:11434/api/chat"
    payload = {
        "model": "qwen3:0.6b",
        "messages": [
            {"role": "user", "content": "你好，请回复'测试成功'"}
        ],
        "stream": False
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
            content = result.get("message", {}).get("content", "")
            print(f"Chat成功! 回复: {content[:100]}...")
            return True
    except Exception as e:
        print(f"Chat失败: {e}")
        return False

if __name__ == "__main__":
    emb_ok = test_embedding()
    chat_ok = test_chat()
    print("\n" + "="*50)
    if emb_ok and chat_ok:
        print("所有测试通过!")
    else:
        print("部分测试失败，请检查Ollama服务")
