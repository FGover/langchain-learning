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
        args=["-y", "@modelcontextprotocol/server-github"],
        env={
            "GITHUB_PERSONAL_ACCESS_TOKEN": ""
        }
    )

    async with stdio_client(server_params) as (read, write):
        async with ClientSession(read, write) as session:
            await session.initialize()
            tools = await load_mcp_tools(session)
            agent = create_agent(
                model=model,
                tools=tools,
                system_prompt="你是一个 GitHub 助手，可以帮助用户操作仓库、搜索代码等。"
            )

            result = await agent.ainvoke({  # type: ignore
                "messages": [{"role": "user", "content": "请帮我搜索 langchain 相关的 Python 仓库，并列出前 3 个"}]
            })
            print(result["messages"][-1].content)


asyncio.run(mcp_playwright_client())
