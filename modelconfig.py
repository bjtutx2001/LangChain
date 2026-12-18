#配置模型
from dotenv import load_dotenv
load_dotenv(verbose=True)
import os
from langchain.chat_models import init_chat_model
from langchain.embeddings import init_embeddings

model = init_chat_model(
    model = 'openai:qwen4-max',
    api_key = os.getenv("DASHSCOPE_API_KEY"),
    base_url = os.getenv("DASHSCOPE_API_BASE"),
)



embeddings = init_embeddings(
    model="openai:qwen3.7-text-embedding-flash",
    api_key=os.getenv("DASHSCOPE_API_KEY"),
    base_url=os.getenv("DASHSCOPE_API_BASE"),
    check_embedding_ctx_length=False,   #这里使用的是OpenAI接口，OpenAIEmbeddings 默认会在发送请求之前，
                                        # 使用分词器对文本进行 Token 化，并检查文本长度，必要时进行切分。这里另check=False是为了发送原始字符串
    chunk_size=20           #每批 API 请求最多包含多少条文本
)