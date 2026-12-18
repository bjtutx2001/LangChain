"""
多智能体协作（Multi-Agent Collaboration）
是指将一个复杂任务交给多个具有不同职责、能力和工具的智能体，通过任务分配、信息传递和相互协作，共同完成任务。

LangChain 官方介绍了多种智能体组织方式:
    1、Subagents：子智能体模式，也被称为Supervisor（主管）架构
        特点：由多个下属agent和多个主管agent组成，主管agent负责与用户交互和决定调用哪个子agent，
            子agent负责执行任务、返回结果，不同的字agent具有不同的独立上下文
        这种模式最核心的实现思想是：将子 Agent 封装成主 Agent 的工具。
    2、Handoffs：控制权移交模式，一个 Agent 可以将后续任务的处理权移交给另一个 Agent。
        特点：Handoffs 强调的是当前任务处理角色的切换，而不是简单地调用一个子 Agent 获取结果。
            也可以通过修改 State 中的当前角色字段，动态切换单个 Agent 的提示词和工具来实现。
    3、Router：路由模式，通过路由器分析用户需求，将任务分配给合适的 Agent。
        特点：Router 可以使用大模型进行分类，也可以使用规则或者普通 Python 函数进行分类。
            对于涉及多个领域的任务，也可以将请求分配给多个 Agent 并汇总结果。
    4、Skills：技能模式，强调根据当前任务动态加载专业知识、指令和相关能力。
        特点：不一定需要创建多个 Agent，而是可以让同一个 Agent 根据任务动态获得不同的能力。
            例如用户要求编写 SQL 时，Agent 才加载 SQL 相关的专业指令。
            这种模式可以减少一次性提供给模型的上下文内容。
除此之外，还可以自定义工作流模式Custom Workflow
"""
import asyncio
import sys
from urllib import response

from langchain.agents import create_agent, AgentState
from langchain.mcp import MCPAdapter
from langchain_core.messages import ToolMessage, HumanMessage
from langchain.tools import tool,ToolRuntime
from langchain_tavily import TavilySearch
from langgraph.types import Command

from modelconfig import model

#演示Subagents实现婚礼策划agent

#创建旅行agent
config = {
    'mcpServers':{
        'travel_server':{
            'transport':'http',
            'url':'https://mcp.kiwi.com'
        },
        "time": {
            "transport": "stdio",
            "command": sys.executable,
            "args": [
                '-m',
                "mcp_server_time",
                "--local-timezone=Asia/Shanghai"
            ]
        }
    }
}

async def get_MCP():
    async with MCPAdapter(config) as adapter:
        tools = await adapter.list_tools()
    return tools

tools = asyncio.run(get_MCP())

travel_agent = create_agent(
        model=model,
        tools=tools,
        system_prompt="""
        你是一个旅行助手Agent。你为用户搜索到达婚礼地点的理想航班，您不能再追问任何后续问题。
    您必须根据以下标准找到最佳航班选择：
        - 价格（最低，经济舱）
        - 持续时间（最短）
        - 日期（您认为在该地点举行婚礼的最佳时间）
        为了使事情变得简单，只寻找一张票，单程。
        你不会得到额外的信息，只有出发地和目的地。你的工作是批判性地思考最佳选择。
        一旦你找到了最好的选项，让用户知道你的候选列表。
        调用搜索航班工具时，如果是地点在中国，需要使用zh-cn作为Locale参数。
        """
    )

#创建场地agent

# 定义Tavily web_search工具
web_search = TavilySearch(
    max_results=5,
    topic="general",
)

# 创建 Venue agent
venue_agent = create_agent(
    model=model,
    tools=[web_search],
    system_prompt="""
    你是场地专家，你在指定的位置搜索满足要求的场地。
    你不能再追问任何后续问题，你必须根据以下标准找到最佳的场地选择：
    - 价格（最低）
    - 容量（完全匹配）
    - 评价（最高）
    您可能需要进行多次搜索以迭代地找到最佳选项。
    """
)

#婚礼歌单agent

@tool
def query_playlist(style:str) -> str:
    """根据风格选择合适的歌曲"""
    if style == "1":
        return '古典音乐'
    if style == "2":
        return '流行音乐'
    if style == "3":
        return '爵士音乐'
    else:
        return '随便放'

playlist_agent = create_agent(
    model=model,
    tools=[query_playlist],
    system_prompt="你是要一名播放列表专家，请根据用户指定的风格类型，查找需要播放的音乐类型，用户指定的风格类型可能是数字"
)

#主管agent

#定义state
class WeddingState(AgentState):
    origin: str         # 起点
    destination: str    # 目的地
    guest_count: str    # 宾客数量
    genre: str          # 婚礼风格

#更新state的工具
@tool
def update_state(origin: str, destination: str, guest_count: str, genre: str, runtime: ToolRuntime) -> str:
    """当你询问用户，知道下列所有值时更新State：origin、destination、guest_count、genre"""
    return Command(update={
        "origin": origin,
        "destination": destination,
        "guest_count": guest_count,
        "genre": genre,
        "messages": [ToolMessage("Successfully updated state", tool_call_id=runtime.tool_call_id)]}
        )

#按照Subagent模式，主Agent需要把Subagents当做一个个Tool来协调使用。所以，我们接下来就先定义3个Tool，分别对应3个Subagent.
@tool
async def search_flights(runtime: ToolRuntime) -> str:
    """旅行Agent搜索飞往理想婚礼地点的航班."""
    origin = runtime.state["origin"]
    destination = runtime.state["destination"]

    content = f"查询从{origin}到{destination}的航班"
    response = await travel_agent.ainvoke({"messages": [HumanMessage(content)]})
    return response['messages'][-1].content

@tool
def search_venues(runtime: ToolRuntime) -> str:
    """场地Agent根据给定的地点和宾客数量寻找最佳的婚礼场地."""
    destination = runtime.state["destination"]
    capacity = runtime.state["guest_count"]

    content = f"在{destination}寻找适合{capacity}宾客的婚礼场地"
    response = venue_agent.invoke({"messages": [HumanMessage(content)]})
    return response['messages'][-1].content

@tool
def suggest_playlist(runtime: ToolRuntime) -> str:
    """播放列表Agent根据类型风格策划完美的播放列表."""
    genre = runtime.state["genre"]

    content = f"用户指定风格{genre}，请选择合适的音乐类型"
    response = playlist_agent.invoke({"messages": [HumanMessage(content)]})
    return response['messages'][-1].content


coordinator = create_agent(
    model=model,
    tools=[search_flights, search_venues, suggest_playlist, update_state],
    state_schema=WeddingState,
    system_prompt="""
    你是婚礼协调员。你负责与用户沟通，找到更新状态所需的所有信息，并更新到state。
    一旦完成，你就可以委派任务了。将查找航班、搜索场地和策划播放音乐的任务委派给您的专家Agent。
    当你收到他们的答案，为我设计一场完美的婚礼方案。
    """
)

async def run_agent():
    response = await coordinator.ainvoke(
        {
            "messages": [HumanMessage(content="我来自北京，我想在上海举办一场100人的婚礼，风格选择为1。")],
        }
    )
    return response

res = asyncio.run(run_agent())

for message in res['messages']:
    message.pretty_print()