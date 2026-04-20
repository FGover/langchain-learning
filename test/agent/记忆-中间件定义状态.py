import os
from typing import Any
from dotenv import load_dotenv
from langchain.agents import AgentState, create_agent
from langchain.agents.middleware import AgentMiddleware
from langchain_openai import ChatOpenAI
from langchain.tools import tool

load_dotenv()

api_key = os.getenv("DASHSCOPE_API_KEY")
base_url = os.getenv("DASHSCOPE_BASE_URL", "https://dashscope.aliyuncs.com/compatible-mode/v1")


class CustomState(AgentState):
    user_preferences: dict


@tool
def tool1(query: str) -> str:
    """搜索工具1。"""
    return f"工具1结果：{query}"


@tool
def tool2(query: str) -> str:
    """搜索工具2。"""
    return f"工具2结果：{query}"


class CustomMiddleware(AgentMiddleware):
    state_schema = CustomState

    def before_model(self, state: CustomState, runtime) -> dict[str, Any] | None:
        prefs = state.get("user_preferences", {})
        if prefs:
            system_msg = {
                "role": "system",
                "content": f"用户偏好：风格={prefs.get('style', 'normal')}, 详细程度={prefs.get('verbosity', 'normal')}"
            }
            return {"messages": [system_msg]}
        return None


model = ChatOpenAI(
    model="qwen-plus",
    base_url=base_url,
    api_key=api_key,
    extra_body={"enable_thinking": False}
)

agent = create_agent(
    model=model,
    tools=[tool1, tool2],
    middleware=[CustomMiddleware()]
)


if __name__ == "__main__":
    for chunk in agent.stream({
        "messages": [("user", "我更喜欢技术性解释，请详细介绍Python装饰器")],
        "user_preferences": {"style": "technical", "verbosity": "detailed"},
    }, stream_mode="values"):
        latest_message = chunk["messages"][-1]
        if latest_message.content:
            print(f"智能体：{latest_message.content}")
        elif hasattr(latest_message, 'tool_calls') and latest_message.tool_calls:
            print(f"正在调用工具：{[tc['name'] for tc in latest_message.tool_calls]}")

