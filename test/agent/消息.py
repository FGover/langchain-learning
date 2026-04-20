import os

from dotenv import load_dotenv
from langchain.chat_models import init_chat_model
from langchain_core.messages import SystemMessage, HumanMessage

load_dotenv()

model = init_chat_model(
    "qwen3.6-plus",
    model_provider="openai",
    api_key=os.getenv("DASHSCOPE_API_KEY"),
    base_url=os.getenv("DASHSCOPE_BASE_URL")

)

system_msg = SystemMessage("You are a helpful assistant.")
human_msg = HumanMessage("Hello, how are you?")

messages = [system_msg, human_msg]
response = model.invoke(messages)
print(response)


# 1）SystemMessage 表示一组初始指令，用于引导模型的行为。
# 您可以使用系统消息来设置语气、定义模型角色并建立响应指南。
# 2）HumanMessage 表示用户输入和交互。
# 它们可以包含文本、图像、音频、文件以及任何其他多模态内容。
# 3）AIMessage 表示模型调用的输出。
# 它们可以包含多模态数据、工具调用和提供商特定的元数据，您可以稍后访问。