"""
自定义中间件只需要使用装饰器装饰函数即可
langchain提供了中间件装饰器：
节点式中间件：
  - before_agent
  - before_model
  - after_model
  - after_agent
包装式中间件：
  - wrap_model_call
  - wrap_tool_call

中间件的参数和返回值格式有严格要求，
节点式中间件返回None（表示不修改state，即不更新agent状态）或字典（表示更新agent状态，返回的不是完整state，要更新什么字段就返回什么字段），
这里与工具不同，工具像跟新state需要使用Commad指令
包装式中间件返回模型或者agent的调用结果

此外还可以通过类方式实现自定义中间件，基于类的中间件需要继承 AgentMiddleware 类。
"""
import time
from typing import Callable
from langchain.agents import AgentState
from langchain.agents.middleware import after_model, wrap_model_call, ModelRequest, ModelResponse, AgentMiddleware, \
    before_model
from langchain_core.messages import AIMessage
from langgraph.runtime import Runtime

#自定义state
class CustomState(AgentState):
    """扩展agent状态，添加自定义状态字段"""
    num_call:int

#自定义节点式中间件
#state_schema=CustomState表示注册自定义State，这样在创建agent的时候就不同注册了，当agent使用多个注册了多种state的中间件时，会自动合并state schema
# 注意：这里并不是每个中间件都有一份独立的 State，而是声明自己需要什么字段,由框架统一负责创建state结构,并且所有中间件共享同一个 Agent State。
@after_model(state_schema=CustomState)
def increment_counter(state:CustomState,runtime:Runtime):   #实际传入中间件的state是完整的agent的state
    #读取state中的count
    num_call = state.get('num_call',0)
    return {'num_call':num_call+1}

#自定义包装式中间件，可以控制模型/agent调用过程
@wrap_model_call
def retry_mdoel(request:ModelRequest,handler:Callable[[ModelRequest],ModelResponse])->ModelResponse:
    """
    这是一个模型调用重试中间件
    Callable[[ModelRequest],ModelResponse]这是 Python 中用于描述可调用对象的类型注解，基本格式为：
    Callable[[参数类型1, 参数类型2, ...], 返回值类型]
    :param request: 本次模型调用的请求对象
    :param handler:	接收 ModelRequest、返回 ModelResponse 的可调用对象，通常是一个可执行函数
    :return:当前中间件预期返回 ModelResponse 对象
    """
    for attempt in range(3):
        try:
            return handler(request)
        except Exception as e:
            print(f'Retry {attempt+1}/3 after error: {e}')
            if attempt == 2:
                raise   #标准写法，抛出当前异常
    raise RuntimeError("模型重试流程异常结束")

#自定义类实现中间件，包裹agent的中间件

class CustomState(AgentState):
    start_time: float
    elapsed_time: float

class TimerMiddleware(AgentMiddleware):
    """
    负责定义Agent 运行前应该做什么，而 LangChain 负责决定什么时候执行、传入什么参数、如何处理返回值。
    这种设计也属于控制反转：原本由开发者主动调用函数，现在将函数的调用权交给框架。
    """

    # 注册自定义 State
    state_schema = CustomState

    #这里的自定义类方法其实就是之前的几种中间件，不需要写装饰器，也不能改名字，可以在同一个类自定义中间件中实现多个钩子，方便管理复杂逻辑
    #框架会自动识别类方法，并根据时机正确执行
    def before_agent(self, state: CustomState, runtime: Runtime):
        """Agent 开始运行前执行"""

        print("Agent 开始运行")

        return {
            "start_time": time.perf_counter()
        }

    def after_agent(self, state: CustomState, runtime: Runtime):
        """Agent 运行结束后执行"""

        end_time = time.perf_counter()

        elapsed_time = end_time - state["start_time"]

        print(f"Agent 运行结束，总耗时：{elapsed_time:.2f} 秒")

        return {
            "elapsed_time": elapsed_time
        }

#在使用包装式中间件的时候，还可以再中间件内部对模型/工具的请求参数进行任意修改，修改方式：request.override()
#
@wrap_model_call
def modify_request(
    request: ModelRequest,
    handler: Callable[[ModelRequest], ModelResponse]
) -> ModelResponse:
    """
    自定义修改请求参数中间件
    :param request: request 是框架自动注入的模型请求对象，它封装了本次模型调用所需要的信息。这些属性中，大部分都可以通过 request.override() 进行替换。
    :param handler:
    :return:
    """
    new_request = request.override(
        model_settings={        #override() 不会直接修改原来的请求对象，而是创建一个替换了指定属性的新请求对象。相当于追加
            **request.model_settings,
            "temperature": 0.8      #将模型的温度参数修改为 0.8。
        }
    )
    #修改发送给模型的消息
    # new_request = request.override(
    #     system_message=SystemMessage(
    #         content="你是一名Python教师，请使用通俗易懂的方式回答问题。"
    #     )
    # )

    return handler(new_request)

# 在 LangChain 中，可以通过中间件返回特殊字段 jump_to，改变 Agent 原本的执行流程。这种跳转主要用于节点式中间件

# can_jump_to：提前向框架声明当前中间件允许跳转到哪些位置。支持三种跳转目标；end对应提前结束agent的执行流程，model对应返回模型调用阶段，tools对应跳转到工具执行阶段
@before_model(can_jump_to=["end"])
def my_middleware(state: AgentState, runtime: Runtime):

    return {"jump_to": "end"}

#演示：假设我们希望 Agent 在用户没有权限时，直接结束运行，而不调用大模型。

class My_State(AgentState):
    is_admin: bool

@before_model(
    state_schema=My_State,
    can_jump_to=["end"]
)
def check_permission(state: My_State, runtime: Runtime):
    """
    这里的My_State只是类型注解，主要用于静态类型检查、IDE 代码提示和描述中间件所依赖的状态结构，并不会限制实际传入的数据。
    虽然没有使用runtime，但是必须传入，这是LangChain 的节点式中间件标准的的函数签名
    :param state:
    :param runtime:
    :return:
    """
    if not state.get("is_admin", False):

        print("权限检查失败，结束 Agent")

        return {
            "messages": [
                AIMessage(content="您没有使用该智能体的权限")
            ],
            "jump_to": "end"        #can_jump_to 是静态声明，jump_to 是动态决策。
        }

    print("权限检查通过")

    return None

"""
总结：
包裹式中间件实际上赋予了开发者三种控制权：
- 请求控制权：决定传入什么参数。
- 执行控制权：决定是否执行、执行几次。
- 响应控制权：决定如何处理执行结果
"""