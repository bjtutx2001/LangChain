#配置模型
from dotenv import load_dotenv
load_dotenv(verbose=True)
import os
from langchain.chat_models import init_chat_model

model = init_chat_model(
    model = 'openai:qwen4-max',
    api_key = os.getenv("DASHSCOPE_API_KEY"),
    base_url = os.getenv("DASHSCOPE_API_BASE"),
)