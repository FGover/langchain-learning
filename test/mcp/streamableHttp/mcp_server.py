from mcp.server.fastmcp import FastMCP

mcp = FastMCP("Math")


@mcp.tool()
def add(a: int, b: int) -> int:
    """Adds two numbers."""
    return a + b


@mcp.tool()
def multiply(a: int, b: int) -> int:
    """Multiplies two numbers."""
    return a * b


if __name__ == "__main__":
    mcp.run(transport="streamable-http")

# stdio：客户端将服务器作为子进程启动，并通过标准输入/输出进行通信。最适合本地工具和简单的设置。
# Streamable HTTP：服务器作为独立进程运行，处理 HTTP 请求。支持远程连接和多个客户端。
# Server-Sent Events (SSE)：Streamable HTTP 的一个变体，针对实时流式通信进行了优化。
