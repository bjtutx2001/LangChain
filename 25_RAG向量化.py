"""
文档切分后，下一步就是向量化
已经在modelconfig配置好了向量化模型
langchain封装好了多种向量化模型的调用和使用，这里以千问的向量模型为例
embed_documents用于将知识库文档向量化，可处理多条文本数据
embed_query用于将用户的提问内容进行向量化，只能处理单条文本
"""
from modelconfig import embeddings

text = '我好饿，想吃东西'
vector = embeddings.embed_query(text)       #  embed_query用于将用户的提问内容进行向量化
print(vector)
print(len(vector))      #1024维