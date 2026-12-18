from fastmcp import FastMCP


# 创建MCP服务端对象
mcp = FastMCP("MathServer")     #MathServer 是服务端的名称，可以自行定义。


@mcp.tool
def add(a: int, b: int) -> int:
    """计算两个整数的和"""
    return a + b


@mcp.tool
def multiply(a: int, b: int) -> int:
    """计算两个整数的乘积"""
    return a * b


@mcp.tool
def subtract(a: int, b: int) -> int:
    """计算两个整数的差"""
    return a - b


# 启动MCP服务端
if __name__ == "__main__":
    mcp.run(transport="stdio")