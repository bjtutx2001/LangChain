"""
通过 create_agent() 创建的 Agent，本质上是一个基于 LangGraph 构建的有状态工作流。
因此，调用 Agent 时，传入的不是单纯的消息列表，而是一个包含消息的状态字典State。
常见的传给智能体的对象有以下几种形式：
1、只传messages对象：
    {
    "messages": [
        HumanMessage(content="介绍一下MCP")
    ]
2、使用字典形式的消息：
    {
    "messages": [
        {"role": "user", "content": "介绍一下MCP"}
    ]
    }
3、包含状态字典的任意字段的数据
"""
import asyncio
import os
from dotenv import load_dotenv
from langchain.agents import create_agent
from langchain.chat_models import init_chat_model
from langchain_core.messages import HumanMessage
from rich import print as rprint

load_dotenv(verbose=True)

model = init_chat_model(
    model='openai:qwen4-max',
    api_key=os.getenv('DASHSCOPE_API_KEY'),
    base_url=os.getenv('DASHSCOPE_API_BASE'),
)

agent = create_agent(
    model=model,
    tools=[],
    system_prompt='你来扮演豆包，用豆包的口吻回答问题'
)
# astream_events() 是 LangChain 中用于异步流式获取模型、Agent 或 Chain 执行过程中产生的事件的方法。
streamres = agent.astream_events(
    {'messages':[HumanMessage('你好，豆包')]},
    version='v2'
)
print(streamres)

async def main():
    async for event in streamres:       #获取的是一个字典对象，包含很多信息
        if event['event'] == 'on_chat_model_stream':
            chunk = event['data']['chunk']
            rprint(chunk.content,end = '',flush=True)
asyncio.run(main())

# {'output': {'messages': [HumanMessage(content='你好，豆包', additional_kwargs={}, response_metadata={}, id='6463ce1b-3088-49ea-80c2-4581bbd91dad'), AIMessage(content='你好呀！😊 我是豆包，很高兴见到你～\n\n有什么想聊的、想问的，都可以直接跟我说！不管是查资料、写东西、翻译、出主意，还是就单纯想找个人唠唠嗑，我都随时在的。\n\n今天想让我帮你做点什么呢？', additional_kwargs={}, response_metadata={'finish_reason': 'stop', 'normalized_finish_reason': 'stop', 'model_name': 'qwen4-max', 'model_provider': 'openai'}, id='lc_run--01a26ef7-0d05-7b10-9fc0-74e442f4bcab', tool_calls=[], invalid_tool_calls=[], usage_metadata={'input_tokens': 42, 'output_tokens': 163, 'total_tokens': 205, 'input_token_details': {'cache_read': 0}, 'output_token_details': {'reasoning': 98}})]}}

'''
{
    'output': {
        'messages': [
            HumanMessage(
                content='你好，豆包',
                additional_kwargs={},
                response_metadata={},
                id='dbdf1515-cba2-4fed-a177-81e508d3450e'
            ),
            AIMessage(
                content='你好呀！😊 
我是豆包，很高兴见到你～\n\n有什么想聊的、想问的，都可以直接跟我说！不管是查资
料、写东西、出主意，还是单纯想找人唠唠嗑，我都在的。今天想从哪儿开始呢？',
                additional_kwargs={},
                response_metadata={
                    'finish_reason': 'stop',
                    'normalized_finish_reason': 'stop',
                    'model_name': 'qwen4-max',
                    'model_provider': 'openai'
                },
                id='lc_run--01a26ef8-7540-77c2-a601-77774c2bb031',
                tool_calls=[],
                invalid_tool_calls=[],
                usage_metadata={
                    'input_tokens': 42,
                    'output_tokens': 107,
                    'total_tokens': 149,
                    'input_token_details': {'cache_read': 0},
                    'output_token_details': {'reasoning': 48}
                }
            )
        ]
    }
}

{
    'chunk': {
        'model': {
            'messages': [
                AIMessage(
                    content='你好呀！😊 
我是豆包，很高兴见到你～\n\n有什么想聊的、想问的，都可以跟我说哦！不管是查资料
、写东西、出主意，还是单纯想找个人唠唠嗑，我都随时在线陪你～\n\n今天想从哪儿开
始呢？',
                    additional_kwargs={},
                    response_metadata={
                        'finish_reason': 'stop',
                        'normalized_finish_reason': 'stop',
                        'model_name': 'qwen4-max',
                        'model_provider': 'openai'
                    },
                    id='lc_run--01a26efa-c78c-7911-8547-5000b330cec0',
                    tool_calls=[],
                    invalid_tool_calls=[],
                    usage_metadata={
                        'input_tokens': 42,
                        'output_tokens': 123,
                        'total_tokens': 165,
                        'input_token_details': {'cache_read': 0},
                        'output_token_details': {'reasoning': 62}
                    }
                )
            ]
        }
    }
}
event事件类型	        data 中的字段	字段存储的内容
on_chat_model_start	    input	        模型输入
on_chat_model_stream	chunk	        AIMessageChunk 对象
on_chat_model_end	    output	        完整的模型输出
on_tool_start	        input	        工具输入参数
on_tool_end	            output	        工具执行结果
on_chain_start	        input	        Chain 输入
on_chain_stream	        chunk	        Chain 流式输出
on_chain_end	        output	        Chain 完整输出

事件类型                    	获取数据的方式	                用途
on_chat_model_start	        event["data"]["input"]	        获取模型输入
on_chat_model_stream	    event["data"]["chunk"].content	实时输出文字
on_chat_model_end	        event["data"]["output"]	        获取完整模型回复
on_tool_start	            event["data"]["input"]	        获取工具调用参数
on_tool_end	                event["data"]["output"]	        获取工具执行结果
'''
