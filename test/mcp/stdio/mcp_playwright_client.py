import asyncio

from langchain.agents import create_agent
from langchain_mcp_adapters.tools import load_mcp_tools
from mcp import StdioServerParameters, stdio_client, ClientSession

from test.common.models import model


# 获取 MCP Tools
async def mcp_playwright_client():
    # noinspection SpellCheckingInspection
    server_params = StdioServerParameters(
        command="npx",
        args=["-y", "@executeautomation/playwright-mcp-server"]
    )

    async with stdio_client(server_params) as (read, write):
        async with ClientSession(read, write) as session:
            await session.initialize()
            tools = await load_mcp_tools(session)
            agent = create_agent(
                model=model,
                tools=tools,
                system_prompt="你是一个浏览器自动化助手。"
            )
            # 使用 astream 查看执行过程
            async for chunk in agent.astream(
                    {"messages": [{"role": "user", "content": "请打开百度首页并搜索 LangChain"}]},  # type: ignore
                    stream_mode="messages"  # 关键参数：按消息流式输出
            ):
                msg, metadata = chunk
                # 打印每一步的内容
                if hasattr(msg, "content") and msg.content:
                    print(f"[{msg.type}] {msg.content[:100]}...")


asyncio.run(mcp_playwright_client())
