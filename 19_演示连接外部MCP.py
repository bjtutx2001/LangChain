"""
根据 LangChain 官方文档，新版 MCP 集成位于 langchain.mcp 模块中，底层基于 FastMCP 实现，要求 LangChain 版本至少为 1.4.0.
"""
import asyncio

from langchain.agents import create_agent
from langchain.mcp import MCPAdapter

from modelconfig import model

#演示连接LangChain 官方提供的公开 MCP Server，该服务提供 LangChain 官方文档的搜索、读取等工具，不需要额外的 MCP API Key。
# MCPAdapter 可以根据传入参数的类型自动判断通信方式。传入 HTTP 或 HTTPS 地址自动使用 Streamable HTTP 进行通信
# 连接本地 MCP Server传入 Path 对象自动启动对应的子进程，并使用 stdio 进行通信
# 定义一个异步主函数
# async def main():
#     async with MCPAdapter(      #MCPAdapter 是一个实现了异步上下文管理器的类，负责将 MCP 服务端提供的能力适配到 LangChain 中。
#         "https://docs.langchain.com/mcp"
#     ) as adapter:       #异步上下文管理器，管理的是MCP客户端的连接资源
#
#         # 获取服务端提供的所有工具
#         #list_tools() 返回的是已经适配好的LangChain工具列表，获取到的不是外部工具的源代码，而是能够远程调用这些工具的代理对象。
#         #这里的tools就可以直接接入agent了
#         tools = await adapter.list_tools()
#
#         print(tools)
#         #查看外部 MCP Server 提供的工具
#         for tool in tools:
#             print("工具名称：", tool.name)
#             print("工具描述：", tool.description)
#             print("工具参数：", tool.args)
#             print("工具类型：", type(tool))
#             print("-" * 50)

#同时连接多个MCP Service
config = {
    "mcpServers": {
        "docs": {
            "url": "https://docs.langchain.com/mcp"
        },
        "math": {
            "url": "http://localhost:8000/mcp"
        },
        "weather": {
            "url": "http://localhost:8001/mcp"
        }
    }
}
async def main():
    # MCPAdapter的上下文管理器管理的是连接的生命周期，而不是获取到的工具对象的生命周期。
    # MCPAdapter获取的并不是远程工具函数的源代码，而是一个具有远程调用能力的工具封装对象。
    async with MCPAdapter(config) as adapter:
        tools = await adapter.list_tools()
    #退出async with后，agent如果配置里了服务端的工具，依旧可以使用
    agent = create_agent(
        model=model,
        tools=tools
    )

if __name__ == "__main__":
    asyncio.run(main())