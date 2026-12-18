"""
在langchain中向量数据库VectorStore是向量数据库和向量模型的结合体
也就是说langchain已经把文本向量化和存成数据库这个操作都封装在了向量数据库里
基本的向量数据库接口：VectorStore：
三个常用方法：
1、add_documents
2、delete
3、similarity_search
"""
from langchain_chroma import Chroma
from langchain_core.documents import Document
from modelconfig import embeddings

#准备切分好的文档
documents = [
    Document(
        page_content="FastAPI 是一个用于构建 Python Web API 的高性能框架。",
        metadata={"source": "FastAPI教程"},
        id='1'
    ),
    Document(
        page_content="LangChain 是一个用于开发大语言模型应用的框架。",
        metadata={"source": "LangChain教程"},
        id='2'
    ),
    Document(
        page_content="PyTorch 是一个开源深度学习框架，支持自动求导。",
        metadata={"source": "PyTorch教程"},
        id='3'
    ),
    Document(
        page_content="MySQL 是一种关系型数据库管理系统。",
        metadata={"source": "MySQL教程"},
        id='4'
    )
]

# #只需要运行一次，多次运行会生成重复文档
# vector_store = Chroma.from_documents(
#     documents=documents,
#     embedding=embeddings,
#     collection_name="example_collection",
#     persist_directory="./data/chroma_db"    	#数据库在本地磁盘上的存储路径
# )

#加载向量数据库
vector_store = Chroma(
    collection_name="example_collection",       #collection_name可以理解为向量检索空间，指定向量检索的空间
    embedding_function=embeddings,
    persist_directory="./data/chroma_db"             #指向数据库所在的目录
)

results = vector_store.similarity_search(       #检索最相关的两条文档
    query="如何使用 Python 开发后端接口？",
    k=2
)

for doc in results:
    print(doc.page_content)
    print(doc.metadata)

vector_store.delete(ids=['2'])          #删除文档