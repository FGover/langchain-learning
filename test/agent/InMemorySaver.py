from langchain.agents import create_agent
from langgraph.checkpoint.memory import InMemorySaver

from test.common.models import model

# 初始化检查点存储器
memory = InMemorySaver()

agent = create_agent(
    model=model,
    tools=[],
    system_prompt="你是一个助手。",
    checkpointer=memory,
)

config = {"configurable": {"thread_id": "conversation_1"}}

print("--- 第一轮对话 ---")
result = agent.invoke(
    {"messages": [{"role": "user", "content": "我叫张三，请记住我的名字。"}]},  # type: ignore
    config=config
)
print("Agent 回答：", result["messages"][-1].content)


print("--- 第二轮对话 ---")
result = agent.invoke(
    {"messages": [{"role": "user", "content": "我叫什么名字？"}]},  # type: ignore
    config=config
)
print("Agent 回答：", result["messages"][-1].content)