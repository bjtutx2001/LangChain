"""
LLM的上下文窗口是有限的，不能将整个知识库都给大模型解析，需要对文档进行切分，成大小合适的chunk
切割好的chunk需要用向量模型转换成向量，后续与用户输入转成的向量进行相似度比较
切割的chunk越小，向量语义越精准，反之语义越泛化
并不是越小越好，需要考虑语义的完整度，要能完全匹配用户的输入，因此，有着不同的切分策略：
1、语义切分             根据文本语义变化切分	    适合复杂文本，通常由模型实现
2、固定长度切分         按字符数量切分           适合入门
6、字符切分            按指定分隔符切分	        适合简单文本
3、递归切分            按照多个分隔符逐级切分    通用场景推荐
4、滑动窗口切分         固定窗口，切分块之间重叠
5、结构感知节分         按照文档元数据的结构切分

递归切分：按照分隔符的优先级切分，比如先按照段落切，切完后还是大，就按照行切，还是大，就按照句子切，逐级递归分割，直到满足大小要求
滑动窗口切分：每段之间重叠，可以设置重叠率，块与块之间更加平滑
机构感知：比如MarkDowm的结构表示符，HTML 文档具有标签结构，Python 代码具有类和函数结构。

Langchain的切分的基本接口：TextSplitter
常用的切分器对象：CharacterTextSplitter，RecursiveCharacterTextSplitter等等
常见的结构感知切分器
切分器	                                        适用文档	    切分依据
MarkdownHeaderTextSplitter	                    Markdown	标题层级
HTMLHeaderTextSplitter	                        HTML	    h1、h2、h3 等标签
HTMLSectionSplitter	                            HTML	    页面章节结构
RecursiveJsonSplitter	                        JSON	    JSON 嵌套结构
RecursiveCharacterTextSplitter.from_language()	源代码	    类、函数等语言结构相关的分隔符
LatexTextSplitter	                            LaTeX	    章节、数学环境等分隔符
常用的切分方法：
    1、split_text：输入字符串，返回字符串列表
    2、create_documents：接收多个字符串，将它们分别切分，并将切分结果封装为 Document 对象。
    3、split_documents：用于切分已经存在的 Document 对象。将一个Document对象切分成多个Document
"""
from langchain_text_splitters import CharacterTextSplitter,RecursiveCharacterTextSplitter

#演示字符切分
text = "苹果。香蕉。西瓜。葡萄。橘子。草莓。"
splitter = CharacterTextSplitter(       #CharacterTextSplitter继承于TextSplitter
    separator="。",      #文本分隔符
    chunk_size=8,        #块的大小
    chunk_overlap=2      #目标重叠长度,2个字符
)       #知识创建了切分器对象

chunks = splitter.split_text(text)      #split_text方法才是实现切分

for chunk in chunks:
    print(chunk)

# splitter = RecursiveCharacterTextSplitter.from_tiktoken_encoder()     #使用指定分词器进行token切分

#演示递归切分         Recursion

text = """
RAG是一种检索增强生成技术。
它通过检索外部知识增强大语言模型的回答能力。

LangChain是一个大语言模型应用开发框架。
它提供了模型调用、工具调用和Agent开发等功能。

FastAPI是一个Python后端开发框架。
它可以用于构建高性能的Web API服务。
"""

splitter = RecursiveCharacterTextSplitter(
    chunk_size=50,
    chunk_overlap=10,
    length_function=len,     #文本长度计算方式
    # separators = ["\n\n", "\n", " ", ""],       #递归切分符列表
    # keep_separator=True,                    #是否保留分隔符
)

chunks = splitter.split_text(text)

for index, chunk in enumerate(chunks):

    print(f"文本块：{index + 1}")
    print(f"文本长度：{len(chunk)}")
    print(chunk)
    print("-" * 40)