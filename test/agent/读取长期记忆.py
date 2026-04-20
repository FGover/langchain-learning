import random
from dataclasses import dataclass

from langchain.agents import create_agent
from langgraph.store.memory import InMemoryStore
from langchain.tools import tool, ToolRuntime
from typing import Annotated

from test.common.models import model


# 1. 定义上下文结构
@dataclass
class Context:
    user_id: str


# 2. 初始化 Store 并预存用户信息
store = InMemoryStore()
store.put(("users",), "user_001", {"name": "张三", "level": "VIP"})
store.put(("users",), "user_002", {"name": "李四", "level": "普通"})


# 3. 创建需要访问上下文的工具
@tool
def get_user_profile(runtime: ToolRuntime[Context]) -> str:
    """获取当前用户的个人资料"""
    # 从 runtime 中获取当前的用户 ID
    current_user_id = runtime.context.user_id
    # 从 runtime 中获取 store 实例并查询
    user_data = runtime.store.get(("users",), current_user_id)

    if user_data:
        return f"用户姓名: {user_data.value['name']}, 等级: {user_data.value['level']}"
    return "未找到该用户信息"


# 4. 创建 Agent，注入 store 和 context_schema
agent = create_agent(
    model=model,
    tools=[get_user_profile],
    system_prompt="你是一个助手。当用户询问个人信息时，请使用 get_user_profile 工具。",
    store=store,  # 关键：把 store 传给 Agent
    context_schema=Context  # type: ignore # 关键：告诉 Agent 上下文的格式
)

# 5. 测试：模拟 user_001 发起请求
print("=== 测试用户 001 ===")
result = agent.invoke(
    {"messages": [{"role": "user", "content": "我叫什么名字？"}]},
    context=Context(user_id="user_001")  # 传入具体的上下文
)
print("回答：", result["messages"][-1].content)

# 6. 测试：模拟 user_002 发起请求
print("\n=== 测试用户 002 ===")
result = agent.invoke(
    {"messages": [{"role": "user", "content": "我的等级是什么？"}]},
    context=Context(user_id="user_002")
)
print("回答：", result["messages"][-1].content)
