import os

from langchain.agents import create_agent
from langgraph.checkpoint.mongodb import MongoDBSaver

from test.common.models import model

MONGO_URI = os.getenv("MONGO_URI", "mongodb://localhost:27017")
MONGO_DB = "langchain_test_db"

with MongoDBSaver.from_conn_string(MONGO_URI, MONGO_DB) as checkpointer:
    agent = create_agent(
        model=model,
        tools=[],
        system_prompt="你是一个助手。",
        checkpointer=checkpointer,
    )

    config = {"configurable": {"thread_id": "mongo_test_001"}}

    print("=== 第一轮：存入信息 ===")
    result = agent.invoke(
        {"messages": [{"role": "user", "content": "我的名字是 MongoDB 用户。"}]},  # type: ignore
        config=config
    )
    print("Agent 回答：", result["messages"][-1].content)

    # 6. 第二轮：验证持久化
    print("\n=== 第二轮：验证持久化 ===")
    result = agent.invoke(
        {"messages": [{"role": "user", "content": "我叫什么名字？"}]},  # type: ignore
        config=config
    )
    print("Agent 回答：", result["messages"][-1].content)
