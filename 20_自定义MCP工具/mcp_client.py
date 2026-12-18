from modelconfig import model
from langchain.agents import create_agent
from langchain.messages import HumanMessage
import asyncio
from pathlib import Path
from langchain.mcp import MCPAdapter


# 获取MCP服务端脚本的绝对路径
SERVER_PATH = Path(__file__).resolve().parent / "math_service.py"


async def main():

    # 创建适配器并建立连接
    # MCPAdapter会自动启动本地服务端子进程，这里就是会自动运行math_server.py文件，启动服务端
    async with MCPAdapter(SERVER_PATH) as adapter:

        # 获取服务端提供的工具
        tools = await adapter.list_tools()

        # 查看工具信息
        for tool in tools:
            print("工具名称：", tool.name)
            print("工具描述：", tool.description)
            print("工具参数：", tool.args)
            print("工具类型：", type(tool))
            print("-" * 50)




async def main_1():

    async with MCPAdapter(SERVER_PATH) as adapter:

        # 获取工具列表
        tools = await adapter.list_tools()

        # 创建工具名称与工具对象的映射字典
        tools_dict = {
            tool.name: tool for tool in tools
        }

        # 获取加法工具
        add_tool = tools_dict["add"]

        # 调用加法工具
        result = await add_tool.ainvoke({
            "a": 10,
            "b": 20
        })

        print(result)


async def main_2():

    # 1. 连接MCP服务端
    async with MCPAdapter(SERVER_PATH) as adapter:

        # 2. 获取MCP工具
        tools = await adapter.list_tools()

        # 3. 创建Agent
        agent = create_agent(
            model=model,
            tools=tools,
            system_prompt="你是一名数学助手，请通过工具完成数学计算。"
        )

        # 4. 调用Agent
        response = await agent.ainvoke({
            "messages": [
                HumanMessage(
                    content="帮我计算10加20，再将结果乘以5"
                )
            ]
        })

        # 5. 打印完整消息记录
        for message in response["messages"]:
            message.pretty_print()


if __name__ == "__main__":
    asyncio.run(main())
    # asyncio.run(main_1())
    # asyncio.run(main_2())


