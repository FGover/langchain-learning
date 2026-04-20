from dataclasses import dataclass
from typing_extensions import TypedDict

from langchain.agents import create_agent
from langgraph.store.memory import InMemoryStore
from langchain.tools import tool, ToolRuntime

from test.common.models import model

# 1. 初始化 Store
store = InMemoryStore()


# 2. 定义上下文
@dataclass
class Context:
    user_id: str


# 3. 定义数据结构
class UserInfo(TypedDict):
    name: str


# 4. 创建“写”工具：保存用户信息
@tool
def save_user_info(user_info: UserInfo, runtime: ToolRuntime[Context]) -> str:
    """当用户告诉你他的名字或偏好时，调用此工具保存。"""
    store = runtime.store
    user_id = runtime.context.user_id
    # 存入数据库
    store.put(("users",), user_id, user_info)
    return f"已记住用户信息：{user_info}"


# 5. 创建“读”工具：获取用户信息
@tool
def get_user_info(runtime: ToolRuntime[Context]) -> str:
    """当需要称呼用户或确认用户身份时调用。"""
    store = runtime.store
    user_id = runtime.context.user_id
    data = store.get(("users",), user_id)
    return str(data.value) if data else "还不认识这位用户"


# 6. 创建 Agent
agent = create_agent(
    model=model,
    tools=[save_user_info, get_user_info],
    system_prompt="你是一个贴心的助手。如果用户介绍了自己，请调用 save_user_info 记住他。",
    store=store,
    context_schema=Context  # type: ignore
)

# 7. 测试第一步：让 Agent 学习
print("=== 第一步：告诉 Agent 我的名字 ===")
agent.invoke(
    {"messages": [{"role": "user", "content": "你好，我叫王五。"}]},
    context=Context(user_id="user_007")
)

# 8. 测试第二步：验证 Agent 是否真的记住了
print("\n=== 第二步：询问 Agent 我是谁 ===")
result = agent.invoke(
    {"messages": [{"role": "user", "content": "你还记得我叫什么吗？"}]},
    context=Context(user_id="user_007")
)
print("回答：", result["messages"][-1].content)

# 9. 直接检查数据库
print("\n=== 数据库里的原始数据 ===")
print(store.get(("users",), "user_007").value)
