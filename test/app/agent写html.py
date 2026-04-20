import os
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain.tools import tool
from langchain.agents import create_agent

load_dotenv()

api_key = os.getenv("DASHSCOPE_API_KEY")
base_url = os.getenv(
    "DASHSCOPE_BASE_URL", "https://dashscope.aliyuncs.com/compatible-mode/v1"
)


@tool
def write_file(content: str) -> str:
    """将内容写入 index.html"""
    base_dir = os.path.dirname(os.path.abspath(__file__))
    output_path = os.path.abspath(os.path.join(base_dir, "../../.temp/index.html"))

    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    with open(output_path, "w", encoding="utf-8") as f:
        f.write(content)

    return f"{output_path} 写入成功"


system_prompt = """
你是一个前端工程师。

你的任务：
- 生成一个企业官网首页 index.html

规则：
1. 必须调用 write_file 工具写入文件
2. 不要直接输出HTML代码
3. 页面风格：科技公司、现代简洁
"""
model = ChatOpenAI(model="qwen3.6-plus", base_url=base_url, api_key=api_key)

agent = create_agent(model=model, tools=[write_file], system_prompt=system_prompt)

# ===== 调用 =====
result = agent.invoke(
    {"messages": [{"role": "user", "content": "帮我生成一个科技公司官网首页"}]}
)

print(result)
