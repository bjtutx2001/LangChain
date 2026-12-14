"""
MCP（Model Context Protocol，模型上下文协议） 是一种开放的标准协议，
由 Anthropic 于 2024 年 11 月推出，主要用于规范 AI 应用与外部工具、数据源以及服务之间的通信方式。
可以把 MCP 理解为 AI 应用与外部世界交互的统一接口标准。MCP 经常被比喻为 AI 领域的 USB 接口。
就像 HTTP 规定了客户端和服务器如何进行网络通信，MCP 则规定了 AI 应用如何发现外部工具、获取外部数据以及调用外部工具。
比如定义一个智能体通过工具实现访问数据库，访问某个网站，每次定义一个新的智能体都要重新定义这些工具，而MCP就是把这些工具定义成
单独的服务，在通过统一的协议让不同的agent进行发现和调用

组成部分	    中文名称	    主要作用
MCP Host	MCP 宿主	    负责运行 AI 应用、管理模型和客户端
MCP Client	MCP 客户端	负责与 MCP Server 进行协议通信
MCP Server	MCP 服务端	负责提供工具、资源和提示词
1、MCP Host:
MCP Host 就是承载 AI 应用的宿主程序。例如 ChatGPT、Claude Desktop、支持 MCP 的 IDE，以及你自己通过 LangChain 开发并集成 MCP 客户端的 Agent 应用。
它主要负责管理大模型、处理用户输入、管理 MCP Client、控制工具调用权限，以及将工具执行结果交给大模型。
2、MCP Client：
MCP Client 是 Host 内部负责 MCP 通信的组件。
它主要负责：
- 连接 MCP Server；
- 发现 Server 提供的工具；
- 获取工具名称、描述及参数结构；
- 向 Server 发送工具调用请求；
- 接收 Server 返回的执行结果。
注意，MCP Client 并不是大模型本身，而是 AI 应用中负责协议通信的程序组件。
3、MCP Server
MCP Server 是实际提供外部能力的程序。通常由各个应用的厂商提供，原来访问各家的应用
例如，你可以开发一个专门操作 MySQL 的 MCP Server，在其中提供：query_user()create_user()delete_user()update_user()
其他 AI 应用通过 MCP Client 就可以发现这些工具，并在权限允许的情况下进行调用。

MCP 底层主要使用 JSON-RPC 2.0 消息格式，并支持两种标准传输方式。（客户端与服务端的交互格式）
传输方式	        说明
stdio	        通过标准输入输出通信，常用于本地进程
Streamable      HTTP	通过 HTTP 通信，适合独立部署的服务

获取MCP服务：
1、通过MCP.so网站获取国际的MCP服务
2、通过魔塔获取国内的MCP服务
"""