import os
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI

load_dotenv()

api_key = os.getenv("DASHSCOPE_API_KEY")
base_url = os.getenv("DASHSCOPE_BASE_URL", "https://dashscope.aliyuncs.com/compatible-mode/v1")

model = ChatOpenAI(
    model="qwen3.6-plus",
    base_url=base_url,
    api_key=api_key
)

print("流式输出测试：\n")
print("=" * 50)

for chunk in model.stream("为什么鹦鹉有五颜六色的羽毛？"):
    print(chunk.content, end="", flush=True)

print("\n" + "=" * 50)
print("\n输出完成！")

# 与返回单个 AIMessage 的 invoke() 不同，stream() 返回多个 AIMessageChunk 对象，
# 每个对象包含一部分输出文本。重要的是，流中的每个块都设计为通过求和聚合成完整消息


# 将一组独立请求批量处理给模型可以显著提高性能并降低成本，因为处理可以并行进行：
responses = model.batch([
    "为什么鹦鹉有五颜六色的羽毛？",
    "飞机是如何飞行的？",
    "什么是量子计算？"
])
for response in responses:
    print(response)