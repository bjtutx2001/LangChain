"""
在 LangChain 中，向大模型传入图片，可以通过 HumanMessage 的 content 属性构造多模态消息（Multimodal Message）。
一个 HumanMessage 对象可以同时包含多种类型的内容，而不是必须为图片和文本分别创建消息对象。

Content Block 是一种用于表示消息中不同类型内容的结构化数据格式，主要用于统一处理文本、图片、音频、模型推理内容和工具调用等信息。
content_blocks 是在 content 基础上提供的一种标准化、结构化的内容访问接口,支持给各种模型输入多模特信息
还有一个值得注意的地方：即使你通过 content_blocks 创建消息，消息内容仍然会存储在 content 属性中。
"""
from langchain_core.messages import HumanMessage

# 使用conten输入图片（openai格式）
message = HumanMessage(
    content=[
        {
            "type": "text",
            "text": "请描述这张图片"
        },
        {
            "type": "image_url",
            "image_url": {
                "url": "https://example.com/test.png"
            }
        }
    ]
)

response = model.invoke([message])

print(response.content)

#使用langchain标准格式
message = HumanMessage(
    content_blocks=[
        {
            "type": "text",
            "text": "请描述这张图片"
        },
        {
            "type": "image",
            "url": "https://example.com/test.png"
        }
    ]
)

response = model.invoke([message])

print(response.content)

# 获取输出时的content
for block in response.content_blocks:

    if block["type"] == "text":
        print(block["text"])

    elif block["type"] == "reasoning":
        print("推理内容：", block["reasoning"])

    elif block["type"] == "tool_call":
        print("工具名称：", block["name"])
        print("工具参数：", block["args"])

message = HumanMessage(
    content_blocks=[
        {"type": "text", "text": "你好"}
    ]
)

print(message.content)
print(message.content_blocks)

print(message.model_dump())     #Pydantic 中 BaseModel 类提供的一个方法，用于将模型对象中的字段及其数据转换为 Python 字典（dict）。