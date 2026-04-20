import os
from typing import Any

from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langgraph.store.memory import InMemoryStore
from langchain.agents import create_agent
from langchain.tools import tool, ToolRuntime

load_dotenv()

api_key = os.getenv("DASHSCOPE_API_KEY")
base_url = os.getenv("DASHSCOPE_BASE_URL", "https://dashscope.aliyuncs.com/compatible-mode/v1")

model = ChatOpenAI(
    model="qwen3.6-plus",
    base_url=base_url,
    api_key=api_key
)


# Access memory
@tool
def get_user_info(user_id: str, runtime: ToolRuntime) -> str:
    """Look up user info."""
    store = runtime.store
    user_info = store.get(("users",), user_id)
    return str(user_info.value) if user_info else "Unknown user"


# Update memory
@tool
def save_user_info(user_id: str, user_info: dict[str, Any], runtime: ToolRuntime) -> str:
    """Save user info."""
    store = runtime.store
    store.put(("users",), user_id, user_info)
    return "Successfully saved user info."


store = InMemoryStore()
agent = create_agent(
    model,
    tools=[get_user_info, save_user_info],
    store=store
)

# First session: save user info
agent.invoke({
    "messages": [
        {"role": "user",
         "content": "Save the following user: userid: abc123, name: Foo, age: 25, email: foo@langchain.dev"}
    ]
})

# Second session: get user info
agent.invoke({
    "messages": [{"role": "user", "content": "Get user info for user with id 'abc123'"}]
})

# ... existing code ...

if __name__ == "__main__":
    print("=== 第一次会话：保存用户信息 ===")
    for chunk in agent.stream(
            {"messages": [
                ("user", "Save the following user: userid: abc123, name: Foo, age: 25, email: foo@langchain.dev")]},
            stream_mode="values"
    ):
        latest_message = chunk["messages"][-1]
        if latest_message.content:
            print(latest_message.content, end="", flush=True)
        elif hasattr(latest_message, 'tool_calls') and latest_message.tool_calls:
            print(f"\n[调用工具: {latest_message.tool_calls[0]['name']}]", end="", flush=True)
    print("\n")

    print("=== 第二次会话：查询用户信息 ===")
    for chunk in agent.stream(
            {"messages": [("user", "Get user info for user with id 'abc123'")]},
            stream_mode="values"
    ):
        latest_message = chunk["messages"][-1]
        if latest_message.content:
            print(latest_message.content, end="", flush=True)
        elif hasattr(latest_message, 'tool_calls') and latest_message.tool_calls:
            print(f"\n[调用工具: {latest_message.tool_calls[0]['name']}]", end="", flush=True)
    print()
