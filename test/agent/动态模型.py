import os
from dotenv import load_dotenv
from langchain_core.messages import ToolMessage
from langchain_openai import ChatOpenAI
from langchain.agents import create_agent
from langchain.agents.middleware import wrap_model_call, ModelRequest, ModelResponse, wrap_tool_call

load_dotenv()

api_key = os.getenv("DASHSCOPE_API_KEY")
base_url = os.getenv("DASHSCOPE_BASE_URL", "https://dashscope.aliyuncs.com/compatible-mode/v1")

basic_model = ChatOpenAI(
    model="qwen3.6-plus",
    base_url=base_url,
    api_key=api_key
)
advanced_model = ChatOpenAI(
    model="qwen3.6-plus",
    base_url=base_url,
    api_key=api_key
)


def get_weather(location: str) -> str:
    """获取位置的天气信息"""
    return f"{location}的天气：晴朗，72°F"



@wrap_model_call
def dynamic_model_selection(request: ModelRequest, handler) -> ModelResponse:
    """根据对话复杂性选择模型。"""
    message_count = len(request.state["messages"])

    if message_count > 10:
        model = advanced_model
    else:
        model = basic_model

    return handler(request.override(model=model))


@wrap_tool_call
def handle_tool_errors(request, handler):
    """使用自定义消息处理工具执行错误。"""
    try:
        return handler(request)
    except Exception as e:
        # 向模型返回自定义错误消息
        return ToolMessage(
            content=f"工具错误：请检查您的输入并重试。({str(e)})",
            tool_call_id=request.tool_call["id"]
        )


agent = create_agent(
    model=basic_model,  # 默认模型
    tools=[get_weather],
    middleware=[dynamic_model_selection, handle_tool_errors]
)

if __name__ == "__main__":
    result = agent.invoke(
        {"messages": [{"role": "user", "content": "北京天气怎么样？"}]}
    )
    print(result["messages"][-1].content)
