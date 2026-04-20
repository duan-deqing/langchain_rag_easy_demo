import os
from dotenv import load_dotenv
from langchain_community.embeddings import DashScopeEmbeddings
from langchain_community.llms import Tongyi

def load_environment():
    """加载环境变量，处理加载失败异常"""
    try:
        load_dotenv(".env")
        api_key = os.getenv("DASHSCOPE_API_KEY")
        if not api_key:
            raise ValueError("DASHSCOPE_API_KEY 未在.env文件中配置")
        return api_key
    except Exception as e:
        raise RuntimeError(f"环境变量加载失败: {str(e)}") from e

def init_embedding(api_key):
    """初始化嵌入模型，添加异常处理"""
    try:
        embedding = DashScopeEmbeddings(
            model="text-embedding-v1",
            dashscope_api_key=api_key
        )
        return embedding
    except Exception as e:
        raise RuntimeError(f"嵌入模型初始化失败: {str(e)}") from e

def init_llm(api_key):
    """初始化大模型，添加异常处理"""
    try:
        llm = Tongyi(
            model_name="qwen3.6-plus",
            dashscope_api_key=api_key,
            temperature=0.01
        )
        return llm
    except Exception as e:
        raise RuntimeError(f"大模型初始化失败: {str(e)}") from e

# 统一初始化配置
def init_config():
    """统一初始化所有配置项"""
    try:
        api_key = load_environment()
        embedding = init_embedding(api_key)
        llm = init_llm(api_key)
        return {
            "api_key": api_key,
            "embedding": embedding,
            "llm": llm,
            "chroma_path": "./chroma_db",
            "doc_path": "./knowledge.txt",
            "chunk_size": 500,
            "chunk_overlap": 50,
            "retrieval_k": 3
        }
    except Exception as e:
        raise RuntimeError(f"配置初始化失败: {str(e)}") from e