import os
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from pydantic import BaseModel, Field
from typing_extensions import TypedDict, Annotated

load_dotenv()

api_key = os.getenv("DASHSCOPE_API_KEY")
base_url = os.getenv("DASHSCOPE_BASE_URL", "https://dashscope.aliyuncs.com/compatible-mode/v1")


model = ChatOpenAI(
    model="qwen-plus",
    base_url=base_url,
    api_key=api_key
)


# Pydantic模型
# class Movie(BaseModel):
#     """一部带有详细信息的电影。"""
#     title: str = Field(..., description="电影标题")
#     year: int = Field(..., description="电影上映年份")
#     director: str = Field(..., description="电影导演")
#     rating: float = Field(..., description="电影评分，满分 10 分")


# model_with_structure = model.with_structured_output(Movie)
# response = model_with_structure.invoke("提供关于电影《盗梦空间》的详细信息")

# print(response)
# print(f"\n标题：{response.title}")
# print(f"年份：{response.year}")
# print(f"导演：{response.director}")
# print(f"评分：{response.rating}")


# TypedDict模型
class MovieDict(TypedDict):
    """一部带有详细信息的电影。"""
    title: Annotated[str, ..., "电影标题"]
    year: Annotated[int, ..., "电影上映年份"]
    director: Annotated[str, ..., "电影导演"]
    rating: Annotated[float, ..., "电影评分，满分 10 分"]

model_with_structure = model.with_structured_output(MovieDict)
response = model_with_structure.invoke("提供关于电影《盗梦空间》的详细信息")

print(response)
print(f"\n标题：{response['title']}")
print(f"年份：{response['year']}")
print(f"导演：{response['director']}")
print(f"评分：{response['rating']}")