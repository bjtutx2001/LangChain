"""
在 LangChain 中,不同格式的外部文件会转换成 LangChain 统一的 Document 对象。

文档的加载有四种方法：
正常加载load、惰性加载lazy_load返回加载器
异步加载aload、异步惰性加载alazy_load返回异步加载器

实际开发中，知识库源数据的格式非常复杂，包含了多模态内容（PDF、Word、PPT、图片等）
针对这些情况，有一些常用的多模态文档记加载工具
1、Docling：IBM苏黎世研究院开发，文档是英文的，不方便
2、Marker：专门处理PDF
3、MinerU：上海人工智能实验室开发，可以本地部署，也可以用API访问，推荐
4、Unstructured
"""

#演示Document对象的属性
from langchain_core.documents import Document
from langchain_community.document_loaders import TextLoader

doc = Document(
    page_content="LangChain 是一个用于开发大语言模型应用的框架。",        #存储文档的文本内容
    metadata={          #存储文档的元数据，就是一些文档的描述信息，与文档内容无关
        "source": "test.txt",
        "author": "小明"
    }       #还有个id字段，可以为空，表示文档的唯一标识
)

# print(doc)      #文档加载的本质，就是将外部数据封装成 Document 对象。

#加载txt文档

# 创建文档加载器
loader = TextLoader(
    file_path="./data/1.txt",
    encoding="utf-8"
)

# 加载文档
docs = loader.load()
print(docs)     #是一个列表

# 加载txt文档其实可以直接使用python原生加载
from pathlib import Path
from langchain_core.documents import Document

file_path = Path("./data/1.txt")

docs = [
    Document(
        page_content=file_path.read_text(encoding="utf-8"),
        metadata={"source": str(file_path)}
    )
]

print(docs)

#加载PDF文档
from langchain_community.document_loaders import PyPDFLoader

loader = PyPDFLoader(
    file_path="./data/2.pdf",
    mode="page"     #mode表示加载的方式，有两种，page（按照pdf原本的分页加载），single（整个文件作为一页文档）
)

docs = loader.load()    #如果pdf有多页，就会有多个元素，每个元素都是一个document对象
print(docs)
print(len(docs))

#演示MinerU

#langchain封装后的使用
# from langchain_mineru import MinerULoader
# loader = MinerULoader(source="demo.pdf")
# docs = loader.load()
# print(docs[0].page_content[:500])
# print(docs[0].metadata)

#使用官方SDK使用
from mineru import MinerU
from dotenv import load_dotenv
load_dotenv()
import os
client = MinerU(os.getenv('MINERU_TOKEN'))

result_1 = client.flash_extract(       #flash是轻量模式
    './data/[43]无人机集群组网下的通信仿真研究_章铭泽.pdf',
)

result_2 = client.extract(              #精准解析模式
    './data/[43]无人机集群组网下的通信仿真研究_章铭泽.pdf',
    pages='1-10',       #只解析1-10页
    #ocr=True            #还支持ocr解析
)
# print(result_2)
print(result_2.markdown)      #可以转换多种格式的结果
print(result_2.images)        #获取提取出的图片信息

result_2.save_all("./data/output")   #保存所有的解析内容