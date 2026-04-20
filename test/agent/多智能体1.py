from langchain.agents import create_agent
from langchain.tools import tool

from test.common.models import model

subagent1 = create_agent(
    model=model,
    tools=[],
    system_prompt="你是一个数学专家，只回答计算问题，不要废话。"
)


@tool("call_math_expert", description="当需要复杂数学计算时调用此工具。")
def call_subagent1(query: str) -> str:
    """调用数学专家子智能体"""
    result = subagent1.invoke({  # type: ignore
        "messages": [{"role": "user", "content": query}]
    })
    return result["messages"][-1].content


agent = create_agent(
    model=model,
    tools=[call_subagent1],
    system_prompt="你是一个项目经理，你不懂数学，遇到计算问题必须委托给数学专家。"
)

result = agent.invoke({  # type: ignore
    "messages": [
        {"role": "user", "content": "请帮我计算一下 12345 * 67890 等于多少"}
    ]
})

print("主智能体的回答：", result["messages"][-1].content)

# 主智能体通过工具定义获得对单个子智能体的访问权限