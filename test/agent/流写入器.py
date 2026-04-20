import os
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain.agents import create_agent
from langchain.tools import tool, ToolRuntime

load_dotenv()

api_key = os.getenv("DASHSCOPE_API_KEY")
base_url = os.getenv("DASHSCOPE_BASE_URL", "https://dashscope.aliyuncs.com/compatible-mode/v1")


@tool
def get_weather(city: str, runtime: ToolRuntime) -> str:
    """Get weather for a given city."""
    writer = runtime.stream_writer

    # 流式输出自定义进度
    writer({"type": "status", "content": f"正在查询 {city} 的天气数据..."})
    writer({"type": "status", "content": f"已获取 {city} 的数据"})

    return f"It's always sunny in {city}!"


model = ChatOpenAI(
    model="qwen3.6-plus",
    base_url=base_url,
    api_key=api_key,
    extra_body={"enable_thinking": False}
)

agent = create_agent(
    model=model,
    tools=[get_weather]
)

if __name__ == "__main__":
    print("=== 开始流式输出 ===")

    # 使用 stream_mode="custom" 接收 writer 发送的数据
    for chunk in agent.stream(
            {"messages": [("user", "What is the weather in Beijing?")]},
            stream_mode=["custom", "values"]
    ):
        # 捕获自定义流数据
        if chunk[0] == "custom":
            print(f"[实时进度] {chunk[1]['content']}")

        # 捕获最终回复
        if chunk[0] == "values":
            messages = chunk[1]["messages"]
            if messages:
                last_msg = messages[-1]
                if last_msg.content and not hasattr(last_msg, 'tool_calls'):
                    print(f"[最终结果] {last_msg.content}")
