import os
from dotenv import load_dotenv
from langchain.chat_models import init_chat_model
from langchain_core.tools import tool
from langchain_core.messages import (
    SystemMessage,
    HumanMessage,
    ToolMessage
)

load_dotenv()

# 1. 初始化模型
model = init_chat_model(
    model="openai:qwen4-max",
    api_key=os.getenv("DASHSCOPE_API_KEY"),
    base_url=os.getenv("DASHSCOPE_API_BASE"),
    temperature=0
)


# 2. 定义工具
@tool
def add(a: int, b: int) -> int:
    """计算两个整数的和。"""
    return a + b


@tool
def multiply(a: int, b: int) -> int:
    """计算两个整数的乘积。"""
    return a * b


@tool
def subtract(a: int, b: int) -> int:
    """计算第一个整数减去第二个整数的差。"""
    return a - b


# 3. 管理工具
tools = [add, multiply, subtract]

tools_dict = {t.name: t for t in tools}

# 4. 绑定工具
model_with_tools = model.bind_tools(tools)

# 5. 初始化消息列表
messages = [
    SystemMessage(
        content="你是一名数学助手，进行数学计算时请使用工具。"
    ),
    HumanMessage(
        content="先计算123乘以456，再加上100"
    )
]

# 6. 循环调用模型
for i in range(10):

    print(f"\n第{i + 1}次调用模型")

    response = model_with_tools.invoke(messages)

    messages.append(response)

    # 判断是否需要继续调用工具
    if not response.tool_calls:
        print("最终回答：", response.content)
        break

    # 执行工具
    for tool_call in response.tool_calls:

        tool_name = tool_call["name"]

        print("调用工具：", tool_name)
        print("工具参数：", tool_call["args"])

        try:
            selected_tool = tools_dict[tool_name]
            tool_message = selected_tool.invoke(tool_call)

        except Exception as e:
            tool_message = ToolMessage(
                content=f"工具执行失败：{e}",
                tool_call_id=tool_call["id"],
                name=tool_name,
                status="error"
            )

        print("工具结果：", tool_message.content)

        messages.append(tool_message)

else:
    print("达到最大调用次数，结束运行")