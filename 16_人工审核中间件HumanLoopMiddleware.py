"""
人工审核中间件HumanLoopMiddleware
在执行特性工具调用前暂停，等待人工确认，可以用于控制敏感操作，比如发送邮件、转账

command是 LangGraph 提供的一个用于控制状态更新和工作流执行的类。主要包含四个参数
Command(
    update=None,        更新 Agent 或 Graph 的 state
    resume=None,        向中断位置提交数据，恢复执行
    goto=(),            指定接下来执行哪个节点
    graph=None          指定 Command 作用于哪个图
)
"""
from langchain.agents import create_agent
from langchain.agents.middleware import HumanInTheLoopMiddleware
from langchain.tools import tool
from langchain_core.messages import HumanMessage
from langgraph.checkpoint.memory import InMemorySaver

from modelconfig import model

emails = [
        {
            "subject": "周末见个面？",
            "content": """
                嗨 虎哥，  
                我下周会去城里，不知道我们有没有机会一起喝杯咖啡？

                祝好，简
            """,
            "from": "jane@itcast.cn",
            "status": "unread"
        },
        {
            "subject": "周五会议",
            "content": """
                嗨 虎哥，
                非常抱歉，我周五的会议无法准时参加了，能不能重新安排个时间？

                祝好，小李
            """,
            "from": "lixiaolong@itcast.cn",
            "status": "checked"
        }
    ]

#定义工具，读取和发送邮件
@tool
def check_email():
    """查看收件箱的邮件"""
    return str(emails)

@tool
def send_email(to: str, subject: str, body: str) -> str:
    """发送回复邮件"""
    return f"邮件已发送至 {to} , 主题： {subject} , 内容： {body}"


# 创建人工审核中间件
human_in_loop_middleware = HumanInTheLoopMiddleware(
    interrupt_on={
        "send_email": {         #要人工确认的工具的名字
            "description": "请确认邮件内容",
            "allowed_decisions": ["approve", "reject", "edit"]      #人工确认时的可选操作，包括三种（可选）：允许、拒绝、修改tool参数后执行
        }
    }
)

#创建智能体
agent_with_hitl = create_agent(
    model=model,
    tools=[check_email, send_email],
    middleware=[human_in_loop_middleware],
    checkpointer=InMemorySaver(),
    system_prompt="你是一个邮件助手"
)
config = {"configurable": {"thread_id": "1"}}
response1 = agent_with_hitl.invoke(
    {"messages": [HumanMessage("帮我查看邮件")]},
    config=config
)

# for message in response1['messages']:
#     message.pretty_print()

response2 = agent_with_hitl.invoke(
    {"messages": [HumanMessage("帮我回复Jane，很高兴她能来，问问她具体见面时间")]},
    config=config # 注意使用同一个config，也就是thread_id
)

for message in response2['messages']:
    message.pretty_print()

print(response2)
print(response2['__interrupt__'][0].value)

from langgraph.types import Command

response = agent_with_hitl.invoke(
    Command(        #command表示向 Agent 发送控制指令。
        resume={    #恢复之前被中断的运行流程，并传入人工审核结果。
            "decisions": [
                {
                    "type": "reject",            # 人工确认的决定，是reject
                    "message": "语气太书面了，Jane是我的女朋友！" # 请求被拒绝的原因
                }
            ]
        }
    ),
    config=config  # 相同的thread_id以恢复暂停的对话
)

for message in response['messages']:
    message.pretty_print()

result = agent_with_hitl.invoke(
    Command(
        resume={
            "decisions": [
                {
                    "type": "approve"
                }
            ]
        }
    ),
    config=config
)
