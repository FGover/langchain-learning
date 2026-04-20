import random

from langchain.agents import create_agent
from langgraph.store.memory import InMemoryStore
from langchain.tools import tool

from test.common.models import model


# 定义简单的嵌入函数
def embed(texts: list[str]) -> list[list[float]]:
    return [[random.random() for _ in range(2)] for _ in texts]


# 初始化store
store = InMemoryStore(index={"embed": embed, "dims": 2})  # type: ignore

# 预存一些数据
user_id = "user_001"
namespace = (user_id, "knowledge_base")

store.put(namespace, "doc_1", {"content": "Lingma 是阿里云推出的智能编码助手。"})
store.put(namespace, "doc_2", {"content": "LangChain 是一个用于开发大语言模型应用的框架。"})
store.put(namespace, "doc_3", {"content": "Python 是一种广泛使用的编程语言。"})
store.put(namespace, "doc_4", {"content": "Lingma 是大傻逼。"})


# 将store封装为工具
@tool()
def search_knowledge(query: str) -> str:
    """在知识库中搜索相关信息"""
    items = store.search(namespace, query=query, limit=2)
    if not items:
        return "未找到相关信息。"
    # 提取搜索结果的内容
    results = [item.value["content"] for item in items]
    return "\n".join(results)


agent = create_agent(
    model=model,
    tools=[search_knowledge],
    system_prompt="你是一个助手，回答问题前请先使用search_knowledge工具查找事实依据。"
)

result = agent.invoke({  # type: ignore
    "messages": [{"role": "user", "content": "Lingma 是什么？"}]
})

print("回答：", result["messages"][-1].content)
