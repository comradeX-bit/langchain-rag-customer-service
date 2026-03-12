import os
from dotenv import load_dotenv
from typing import Optional

# 加载环境变量
load_dotenv()

class Config:
    """LangChain RAG客服机器人配置类"""
    
    # OpenAI配置
    OPENAI_API_KEY = os.getenv('OPENAI_API_KEY', '')
    OPENAI_BASE_URL = os.getenv('OPENAI_BASE_URL', 'https://api.openai.com/v1')
    
    # 本地模型配置
    LOCAL_MODEL_ENDPOINT = os.getenv('LOCAL_MODEL_ENDPOINT', '')
    LOCAL_MODEL_NAME = os.getenv('LOCAL_MODEL_NAME', 'llama2:7b')
    
    # 向量数据库配置
    VECTOR_DB_PATH = os.getenv('VECTOR_DB_PATH', './data/vector_store')
    DOCUMENTS_PATH = os.getenv('DOCUMENTS_PATH', './data/documents')
    
    # 客服配置
    CUSTOMER_SERVICE_NAME = os.getenv('CUSTOMER_SERVICE_NAME', '智能客服助手')
    COMPANY_NAME = os.getenv('COMPANY_NAME', '您的公司')
    
    # 文档处理配置
    CHUNK_SIZE = int(os.getenv('CHUNK_SIZE', '1000'))
    CHUNK_OVERLAP = int(os.getenv('CHUNK_OVERLAP', '200'))
    SIMILARITY_TOP_K = int(os.getenv('SIMILARITY_TOP_K', '3'))
    TEMPERATURE = float(os.getenv('TEMPERATURE', '0.1'))
    
    # 支持的文档类型
    SUPPORTED_EXTENSIONS = {
        '.pdf', '.txt', '.md', '.docx', '.doc',
        '.html', '.htm', '.csv', '.json'
    }
    
    @classmethod
    def validate_config(cls) -> bool:
        """验证配置是否完整"""
        # 检查必要的目录
        os.makedirs(cls.DOCUMENTS_PATH, exist_ok=True)
        os.makedirs(cls.VECTOR_DB_PATH, exist_ok=True)
        
        # 检查API密钥
        if not cls.OPENAI_API_KEY and not cls.LOCAL_MODEL_ENDPOINT:
            raise ValueError("需要配置OPENAI_API_KEY或LOCAL_MODEL_ENDPOINT")
        
        return True
    
    @classmethod
    def get_model_config(cls) -> dict:
        """获取模型配置"""
        if cls.OPENAI_API_KEY:
            return {
                'type': 'openai',
                'api_key': cls.OPENAI_API_KEY,
                'base_url': cls.OPENAI_BASE_URL,
                'model_name': 'gpt-3.5-turbo'
            }
        else:
            return {
                'type': 'local',
                'base_url': cls.LOCAL_MODEL_ENDPOINT,
                'model_name': cls.LOCAL_MODEL_NAME
            }