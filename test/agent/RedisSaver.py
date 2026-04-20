# 需安装 uv add langgraph-checkpoint-redis
import os

from langchain.agents import create_agent
from langgraph.checkpoint.redis import RedisSaver

from test.common.models import model

REDIS_URL = os.getenv("REDIS_URL", "redis://localhost:6379")

# 初始化 RedisSaver
# setup() 方法会自动在 Redis 中创建必要的索引和结构
with RedisSaver.from_conn_string(REDIS_URL) as checkpointer:
    checkpointer.setup()

    agent = create_agent(
        model=model,
        tools=[],
        system_prompt="你是一个助手。",
        checkpointer=checkpointer,
    )

    config = {"configurable": {"thread_id": "redis_test_001"}}

    print("=== 第一轮：存入信息 ===")
    result = agent.invoke(
        {"messages": [{"role": "user", "content": "我的工号是 9527。"}]},  # type: ignore
        config=config
    )
    print("Agent:", result["messages"][-1].content)

    # 6. 第二轮：从 Redis 读取记忆
    print("\n=== 第二轮：验证持久化 ===")
    result = agent.invoke(
        {"messages": [{"role": "user", "content": "我的工号是多少？"}]},  # type: ignore
        config=config
    )
    print("Agent:", result["messages"][-1].content)

