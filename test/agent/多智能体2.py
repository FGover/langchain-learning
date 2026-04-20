from langchain.agents import create_agent, AgentState
from langchain.tools import tool, ToolRuntime

from test.common.models import model


# 1. 定义自定义状态（包含额外的键）
class CustomState(AgentState):
    project_context: str  # 例如：当前项目背景信息


# 2. 创建子 Agent，同样使用 CustomState
subagent1 = create_agent(
    model=model,
    tools=[],
    system_prompt="你是一个数学专家。你会收到来自项目经理的查询以及项目背景。",
    state_schema=CustomState  # type: ignore # 关键：让子 Agent 支持自定义状态
)


# 3. 将子 Agent 封装为工具，注入 runtime
@tool("call_math_expert", description="需要复杂计算时使用。")
def call_subagent1(query: str, runtime: ToolRuntime[None, CustomState]) -> str:
    # 获取主 Agent 传递过来的状态
    context = runtime.state.get("project_context", "无背景信息")

    # 可以在这里对输入进行包装
    enhanced_query = f"[项目背景: {context}]\n请计算: {query}"

    result = subagent1.invoke({
        "messages": [{"role": "user", "content": enhanced_query}],
        "project_context": context  # 将状态传递给子 Agent
    })
    return result["messages"][-1].content


# 4. 创建主 Agent，使用 CustomState
agent = create_agent(
    model=model,
    tools=[call_subagent1],
    system_prompt="你是一个项目经理。遇到计算问题委托给数学专家。",
    state_schema=CustomState  # type: ignore
)

# 5. 测试：传入自定义状态
result = agent.invoke({  # type: ignore
    "messages": [{"role": "user", "content": "帮我算一下 256 的平方是多少？"}],
    "project_context": "这是一个关于高性能计算的研究项目"  # 传入额外状态
})

print("主智能体回答：", result["messages"][-1].content)
print("传递的 project_context 是否生效：", result["project_context"])
