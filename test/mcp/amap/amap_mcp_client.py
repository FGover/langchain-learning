import asyncio
import os

from langchain.agents import create_agent
from langchain.tools import tool
from langchain_mcp_adapters.client import MultiServerMCPClient

from test.common.models import model


@tool
def read_file(file_path: str) -> str:
    """读取指定路径的文件内容。"""
    try:
        with open(file_path, "r", encoding="utf-8") as f:
            return f.read()
    except Exception as e:
        return f"读取文件失败：{str(e)}"


@tool
def write_file(file_path: str, content: str) -> str:
    """将内容写入指定路径的文件，如果目录不存在会自动创建。"""
    try:
        os.makedirs(os.path.dirname(file_path), exist_ok=True)
        with open(file_path, "w", encoding="utf-8") as f:
            f.write(content)
        return f"文件已成功生成：{file_path}"
    except Exception as e:
        return f"文件生成失败：{str(e)}"


async def create_map_mcp_client():
    amap_key = ""
    mcp_config = {
        "amap-maps-streamableHTTP": {
            "url": f"https://mcp.amap.com/mcp?key={amap_key}",
            "transport": "streamable_http"
        }
    }
    client = MultiServerMCPClient(mcp_config)
    tools = await client.get_tools()
    return client, tools


async def create_and_run_agent():
    client, tools = await create_map_mcp_client()

    # 将文件操作工具与高德工具合并
    all_tools = tools + [read_file, write_file]

    agent = create_agent(
        model=model,
        tools=all_tools,
        system_prompt="你是一个智能助手，可以调用高德MCP工具。"
    )

    query = """
        - 我五一计划去昆明游玩4天的旅行攻略。
        - 帮制作旅行攻略，考虑出行时间和路线，以及天气状况路线规划。
        - 制作网页地图自定义绘制旅游路线和位置。
        - 网页使用简约美观页面风格，景区图片以卡片展示。
        - 行程规划结果在高德地图app展示，并集成到h5页面中。
        - 同一天行程景区之间我想打车前往。
        - 生成文件名 kmTravel.html，保存到 E:/javaLearning/Ai/langchain-learning/.temp 目录下。
        - 注意：请自己根据接口的需求，一次只调用一个高德接口，等待返回结果后再调用下一个，禁止并发查询。
    """

    # 增加重试逻辑
    for attempt in range(3):
        try:
            result = await agent.ainvoke({  # type: ignore
                "messages": [{"role": "user", "content": query}]
            })
            print(result["messages"][-1].content)
            break
        except Exception as e:
            if "CUQPS_HAS_EXCEEDED_THE_LIMIT" in str(e):
                print(f"接口限流，等待 5 秒后重试 (第 {attempt + 1} 次)...")
                await asyncio.sleep(5)
            else:
                raise


asyncio.run(create_and_run_agent())
