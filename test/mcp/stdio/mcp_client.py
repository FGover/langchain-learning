import asyncio

from langchain.agents import create_agent
from langchain_mcp_adapters.tools import load_mcp_tools
from mcp import StdioServerParameters, stdio_client, ClientSession

from test.common.models import model


async def create_mcp_stdio_client():
    server_params = StdioServerParameters(
        command="python",
        args=["E:/javaLearning/Ai/langchain-learning/test/mcp/stdio/mcp_server.py"]
    )

    async with stdio_client(server_params) as (read, write):
        async with ClientSession(read, write) as session:
            await session.initialize()
            tools = await load_mcp_tools(session)

            agent = create_agent(
                model=model,
                tools=tools,
                system_prompt="你是一个数学计算和助手"
            )
            result = await agent.ainvoke({  # type: ignore
                "messages": [{"role": "user", "content": "请帮我计算 23 乘以 45 的结果。"}]
            })
            print(result["messages"][-1].content)


asyncio.run(create_mcp_stdio_client())
