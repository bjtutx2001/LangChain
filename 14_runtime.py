"""
Runtime 通常有三种含义：
- 运行时阶段：程序正在执行的时期。
- 运行时环境：支持程序执行的环境和相关机制。
- 运行时对象：某些框架封装的对象，用于提供程序执行过程中所需的信息和资源。

LangChain 中的 Runtime 就涉及第三种含义。
在 LangChain 中，Agent 底层由 LangGraph 的运行机制负责调度执行，在运行agent的时候，Langchain自动构建并注入一个runtime对象
Runtime对象提供 Agent 本次运行所需的上下文信息和资源。可以把 Runtime 理解为Agent 执行任务时随身携带的资源包。

框架管理着 Agent 的运行资源，根据不同的使用场景，将相关资源封装到 Runtime 或 ToolRuntime 对象中，再进行依赖注入。

Runtime中最常用的三个属性：
1、context：运行时上下文
2、state：运行状态，可以理解为短期记忆
    Langchain提供了AgentState类（基于Typedict 结构化字典）来定义agent可以维护哪些状态字段，可以通过自定义类继承自AgentState
    来额外添加agent的state字段，并且，开头通过runtime.state访问这些字段
3、store：长期存储，比如用户偏好

什么是结构化字典：规定字典的数据结构，比如键名只能是哪些，值类型只能是什么，而不是可以随意添加，注意虽然结构化字典
规定了值的类型，但是python运行时并不会强制检查类型是否符合，只用于静态检查
"""
import os
from rich import print as rprint
from dotenv import load_dotenv
load_dotenv(verbose=True)
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.store.memory import InMemoryStore
from langgraph.types import Command
from langchain_core.messages import HumanMessage, ToolMessage
from langchain.agents import create_agent, AgentState
from langchain.chat_models import init_chat_model

# 模拟数据库数据
USER_DATABASE = {
    'school_a': {
        'u1': {'name': '小明', 'course': 'Langchain入门'},
        'u2': {'name': '小红', 'course': 'python入门'}
    },
    'school_b': {
        'u1': {'name': '小刚', 'course': '数据分析'},
        'u2': {'name': '小花', 'course': '机器学习'}
    }
}

# 定义ContextSchema
from dataclasses import dataclass


# @dataclass 是 Python 标准库 dataclasses 中提供的一个类装饰器，
# 主要用于简化数据类的定义，自动生成一些常用的类方法(主要是魔法方法)，比如__init__,__repe__。
# dataclass主要有用于存储和传递已经处理好的数据，类似于pydantic的BaseModel，后者还支持接受验证和转换外部数据的功能
# 可以从功能角度将 BaseModel 理解为增强版的dataclass，但从工程设计角度来说，并不是功能越多就越适合所有场景。功能多意味着额外开销

@dataclass(frozen=True)
class UserContext:
    # 使用了dataclasss装饰器，就可以省略写__init__方法
    # def __init__(self, user_id: str, tenant_id: str):
    #     self.user_id = user_id
    #     self.tenant_id = tenant_id
    user_id: str
    tenant_id: str


# 在Tools中使用Context
from langchain.tools import tool, ToolRuntime


@tool  # ToolRuntime[UserContext]:当前 ToolRuntime 对象中的 context 属性是 UserContext 类型。
def get_current_user_profile(runtime: ToolRuntime[UserContext]):
    """获取当前登录用户的个人资料"""
    ctx = runtime.context

    profile = USER_DATABASE.get(ctx.tenant_id, {}).get(ctx.user_id)
    return profile


# 创建Model

model = init_chat_model(
    model='openai:qwen4-max',
    api_key=os.getenv('DASHSCOPE_API_KEY'),
    base_url=os.getenv('DASHSCOPE_API_BASE'),
)

from langchain_core.tools import BaseTool  # BaseTool 是 LangChain 中所有标准工具类的基类（父类），用于统一规定工具应该具有哪些属性和方法。

print(type(get_current_user_profile))
print(get_current_user_profile.__doc__)
print(isinstance(get_current_user_profile, BaseTool))

# 创建agent
agent1 = create_agent(
    model=model,
    tools=[get_current_user_profile],
    context_schema=UserContext,
    system_prompt='你是课程平台助手，需要用户资料时调用工具',
)


# 调用agent，传递context信息
# response = agent1.invoke(
#     {'messages':[HumanMessage('你好，帮我查询我正在学习的课程')]},
#     context=UserContext(user_id='u1', tenant_id='school_a'),
# )
# rprint(response['messages'][-1].content)
# pretty_print() 是消息对象自带的方法，用于以更加直观、易读的格式打印消息内容，而不是直接打印消息对象的全部属性。
# for message in response['messages']:
#     message.pretty_print()

# 自定义State,继承自AgentState(默认只包含messages)，本质是一个字典，必须以字典方式操作state
class CustomState(AgentState):
    """agent的任务状态"""
    count: int


# 自定义工具，更新模型调用次数
# ToolRuntime 可以理解为专门针对工具执行场景封装的运行时信息对象。每次调用工具都会封装一次
@tool
def get_call_count(runtime: ToolRuntime):
    """更新模型的调用次数"""

    # 获取state的count字段
    count = runtime.state.get('count', 0)
    # 更新state数据，由于自定义state，有两个字段
    update = {
        'count': count + 1,
        'messages': [  # AgentState默认字段
            ToolMessage(
                content='更新完成',
                tool_call_id=runtime.tool_call_id
            )
        ]
    }
    return Command(update=update)


# 创建agent
agent2 = create_agent(
    model=model,
    tools=[get_call_count],
    state_schema=CustomState,
    checkpointer=InMemorySaver(),
    system_prompt='你是AI助手，你需要在每次回答问题前调用工具统计模型调用次数',
)

config = {
    'configurable': {'thread_id': '1'}
}
# agent.invoke() 接收的是 Agent 的状态输入。
res = agent2.invoke(
    {
        'messages': [HumanMessage('你好')],
        'count': 0
    },
    config=config
)

for message in res['messages']:
    message.pretty_print()

#创建store对象
# InMemoryStore 是 LangGraph 提供的一个基于内存的存储类。存储依赖内存程序关闭存储就会释放
# 注意，它不依赖 Agent，也不依赖 Tool，可以单独使用。
store = InMemoryStore()

#存储数据
store.put(
    ("users",),     #namespace，命名空间，用于对数据进行分类，是一个元组
    "u1",                 #key，命名空间内数据的唯一标识
    {                    #value，实际存储的数据
        "name": "小明",
        "age": 20,
        "course": "LangChain"
    }
)

#读取数据
result = store.get(("users",), "u1")
# get() 返回的并不是存入的字典，而是一个包含数据及元数据的 Item 对象。
print(result)
#通过属性获具体内容
# print(result.value)
# print(result.key)
# print(result.namespace)
# print(result.created_at)
# print(result.updated_at)

#更新数据，put() 是整体覆盖，而不是自动合并字典字段。
# 当 namespace 和 key 相同时，新的数据会替换原来的数据。
store.put(
    ("users",),
    "u1",
    {
        "name": "小明",
        "age": 21,
        "course": "FastAPI"
    }
)

#添加多条数据，用search查询
store.put(
    ("users",),
    "u2",
    {"name": "小红", "age": 21}
)

store.put(
    ("users",),
    "u3",
    {"name": "小刚", "age": 22}
)

results = store.search(("users",))

for item in results:
    print(item.key, item.value)

#删除数据
store.delete(("users",), "u1")
