import os
import logging
from typing import List
from langchain.schema import Document
from langchain_community.document_loaders import (
    PyPDFLoader,
    TextLoader,
    UnstructuredMarkdownLoader,
    UnstructuredWordDocumentLoader,
)
from config import Config

# 配置日志
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class DocumentLoader:
    """文档加载器"""
    
    def __init__(self):
        self.config = Config
    
    def load_documents(self) -> List[Document]:
        """加载所有文档"""
        documents = []
        
        if not os.path.exists(self.config.DOCUMENTS_PATH):
            logger.warning(f"文档目录不存在: {self.config.DOCUMENTS_PATH}")
            return documents
        
        # 遍历文档目录
        for filename in os.listdir(self.config.DOCUMENTS_PATH):
            file_path = os.path.join(self.config.DOCUMENTS_PATH, filename)
            
            if os.path.isfile(file_path):
                file_ext = os.path.splitext(filename)[1].lower()
                
                if file_ext in self.config.SUPPORTED_EXTENSIONS:
                    try:
                        loaded_docs = self._load_single_document(file_path, file_ext)
                        documents.extend(loaded_docs)
                        logger.info(f"成功加载文档: {filename} ({len(loaded_docs)}个片段)")
                    except Exception as e:
                        logger.error(f"加载文档失败 {filename}: {e}")
                else:
                    logger.warning(f"跳过不支持的文件类型: {filename}")
        
        return documents
    
    def _load_single_document(self, file_path: str, file_ext: str) -> List[Document]:
        """加载单个文档"""
        
        if file_ext == '.pdf':
            loader = PyPDFLoader(file_path)
        elif file_ext == '.txt':
            loader = TextLoader(file_path, encoding='utf-8')
        elif file_ext == '.md':
            loader = UnstructuredMarkdownLoader(file_path)
        elif file_ext in ['.docx', '.doc']:
            loader = UnstructuredWordDocumentLoader(file_path)
        else:
            # 对于其他文件类型，使用文本加载器
            loader = TextLoader(file_path, encoding='utf-8')
        
        return loader.load()
    
    def get_document_count(self) -> int:
        """获取文档数量"""
        if not os.path.exists(self.config.DOCUMENTS_PATH):
            return 0
        
        count = 0
        for filename in os.listdir(self.config.DOCUMENTS_PATH):
            file_ext = os.path.splitext(filename)[1].lower()
            if file_ext in self.config.SUPPORTED_EXTENSIONS:
                count += 1
        
        return count
    
    def get_document_info(self) -> dict:
        """获取文档信息"""
        info = {
            'total_documents': 0,
            'supported_extensions': list(self.config.SUPPORTED_EXTENSIONS),
            'documents_path': self.config.DOCUMENTS_PATH,
            'files': []
        }
        
        if not os.path.exists(self.config.DOCUMENTS_PATH):
            return info
        
        for filename in os.listdir(self.config.DOCUMENTS_PATH):
            file_path = os.path.join(self.config.DOCUMENTS_PATH, filename)
            
            if os.path.isfile(file_path):
                file_ext = os.path.splitext(filename)[1].lower()
                
                file_info = {
                    'name': filename,
                    'extension': file_ext,
                    'size': os.path.getsize(file_path),
                    'supported': file_ext in self.config.SUPPORTED_EXTENSIONS
                }
                
                if file_info['supported']:
                    info['total_documents'] += 1
                
                info['files'].append(file_info)
        
        return info