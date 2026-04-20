from typing import Annotated
from langchain.agents import create_agent, AgentState
from langchain.tools import tool, InjectedToolCallId
from langchain_core.messages import ToolMessage
from langgraph.types import Command

from test.common.models import model


# 1. 定义自定义状态
class CustomState(AgentState):
    example_state_key: str = ""


# 2. 创建子 Agent
subagent1 = create_agent(
    model=model,
    tools=[],
    system_prompt="你是一个数学专家。",
    state_schema=CustomState  # type: ignore
)


# 3. 使用 Command 返回类型的工具
@tool("call_math_expert", description="需要复杂计算时使用。")
def call_subagent1(
        query: str,
        tool_call_id: Annotated[str, InjectedToolCallId]
) -> Command:  # type: ignore
    result = subagent1.invoke({
        "messages": [{"role": "user", "content": query}]
    })

    # 使用 Command 精确控制返回内容
    return Command(update={
        "example_state_key": "计算已完成",  # 更新自定义状态
        "messages": [
            ToolMessage(
                content=result["messages"][-1].content,
                tool_call_id=tool_call_id  # 关联到原始调用
            )
        ]
    })


# 4. 创建主 Agent
agent = create_agent(
    model=model,
    tools=[call_subagent1],
    system_prompt="你是一个项目经理。遇到计算问题委托给数学专家。",
    state_schema=CustomState  # type: ignore
)

# 5. 测试
result = agent.invoke({  # type: ignore
    "messages": [{"role": "user", "content": "计算 99 * 99"}]
})

print("回答：", result["messages"][-1].content)
print("状态键值：", result.get("example_state_key"))
