"""
在 LangChain 中，中间件是一种允许开发者在 Agent 运行过程中的特定阶段，自动插入自定义代码，从而监控、修改或者控制 Agent 执行流程的机制。
因此，中间件的核心作用就是让开发者能够干预 Agent 的内部执行过程。
工具是大模型可以选择使用的能力，而中间件是开发者为 Agent 制定的运行规则。
LangChain 提供了多个可以插入中间件的位置，这些位置被称为 Hook（钩子）。
钩子的分类：
类型	                中文理解	    作用
Node-style hooks	节点式钩子	在指定阶段执行代码
Wrap-style hooks	包装式钩子	包裹并控制某个调用过程
节点式中间件只能在特定阶段执行代码，而包装式中间件可以直接控制被包装的调用，例如决定是否执行、执行多少次以及如何处理返回结果。

Hook	            执行时机
before_agent	    Agent 开始执行之前
after_agent	        Agent 正常执行结束之后
before_model	    每次调用大模型之前
after_model	        每次大模型返回结果之后
wrap_model_call	    包裹大模型的调用过程
wrap_tool_call	    包裹工具的调用过程
前四种属于节点式钩子，后两种属于包装式钩子
langchain提供了很多自定义和预定义的中间件供使用
"""
from langchain.agents import create_agent
from langchain.agents.middleware import PIIMiddleware
from langchain_core.messages import HumanMessage

from modelconfig import model

#演示PIIMiddleware中间件。用于个人信息脱敏

pii_middleware_email = PIIMiddleware(
    'email',            #处理邮箱信息
    strategy='redact',          #处理方式，redact表示修改
    apply_to_input=False,       #默认True
    apply_to_output=True        #默认False
)

pii_middleware_phone = PIIMiddleware(
    'phone_number',     #处理电话
    detector=r"^1[3-9]\d{9}$",
    strategy='mask',            #用*覆盖
    apply_to_input=False,       #默认True
    apply_to_output=True        #默认False
)

#创建agent
agent = create_agent(
    model=model,
    middleware=[pii_middleware_email, pii_middleware_phone],
)

res = agent.invoke({
    'messages':[HumanMessage('我的电话是17626356378，邮箱是1148114606@qq.com，你要记住这些信息，后续对话要用到')]
})
for message in res['messages']:
    message.pretty_print()