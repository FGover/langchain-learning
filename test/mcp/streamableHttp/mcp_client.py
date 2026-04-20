import asyncio
from langchain.agents import create_agent
from langchain_mcp_adapters.client import MultiServerMCPClient
from test.common.models import model


async def create_mcp_sse_agent():
    mcp_config = {
        "math_server": {
            "url": "http://localhost:8000/mcp",
            "transport": "streamable_http",
        }
    }

    # SSE 使用 MultiServerMCPClient
    client = MultiServerMCPClient(mcp_config)
    tools = await client.get_tools()

    agent = create_agent(
        model=model,
        tools=tools,
        system_prompt="你是一个数学计算助手。"
    )

    result = await agent.ainvoke({  # type: ignore
        "messages": [{"role": "user", "content": "请帮我计算 23 乘以 45。"}]
    })
    print(result["messages"][-1].content)


asyncio.run(create_mcp_sse_agent())
