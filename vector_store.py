import os
import logging
from typing import List
from langchain.schema import Document
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma
from config import Config

# 配置日志
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class VectorStoreManager:
    """向量存储管理器"""
    
    def __init__(self):
        self.config = Config
        self.embeddings = self._initialize_embeddings()
        self.text_splitter = self._initialize_text_splitter()
        self.vector_store = None
    
    def _initialize_embeddings(self):
        """初始化嵌入模型"""
        try:
            # 使用HuggingFace的句子嵌入模型
            embeddings = HuggingFaceEmbeddings(
                model_name="sentence-transformers/all-MiniLM-L6-v2",
                model_kwargs={'device': 'cpu'},
                encode_kwargs={'normalize_embeddings': True}
            )
            logger.info("嵌入模型初始化成功")
            return embeddings
        except Exception as e:
            logger.error(f"嵌入模型初始化失败: {e}")
            raise
    
    def _initialize_text_splitter(self):
        """初始化文本分割器"""
        return RecursiveCharacterTextSplitter(
            chunk_size=self.config.CHUNK_SIZE,
            chunk_overlap=self.config.CHUNK_OVERLAP,
            length_function=len,
            separators=["\n\n", "\n", ".", "!", "?", ",", " ", ""]
        )
    
    def create_vector_store(self, documents: List[Document]) -> Chroma:
        """创建向量存储"""
        try:
            # 分割文档
            logger.info(f"开始分割文档，共{len(documents)}个文档")
            chunks = self.text_splitter.split_documents(documents)
            logger.info(f"文档分割完成，共{len(chunks)}个片段")
            
            # 创建向量存储
            logger.info("开始创建向量存储...")
            vector_store = Chroma.from_documents(
                documents=chunks,
                embedding=self.embeddings,
                persist_directory=self.config.VECTOR_DB_PATH
            )
            
            # 保存向量存储
            vector_store.persist()
            logger.info(f"向量存储创建完成，保存到: {self.config.VECTOR_DB_PATH}")
            
            self.vector_store = vector_store
            return vector_store
            
        except Exception as e:
            logger.error(f"创建向量存储失败: {e}")
            raise
    
    def load_vector_store(self) -> Chroma:
        """加载现有的向量存储"""
        try:
            if not os.path.exists(self.config.VECTOR_DB_PATH):
                logger.warning(f"向量存储目录不存在: {self.config.VECTOR_DB_PATH}")
                return None
            
            # 检查向量存储是否有效
            if not os.listdir(self.config.VECTOR_DB_PATH):
                logger.warning("向量存储目录为空")
                return None
            
            logger.info("加载向量存储...")
            vector_store = Chroma(
                persist_directory=self.config.VECTOR_DB_PATH,
                embedding_function=self.embeddings
            )
            
            # 检查向量存储是否有效
            collection_count = vector_store._collection.count()
            if collection_count == 0:
                logger.warning("向量存储为空")
                return None
            
            logger.info(f"向量存储加载成功，包含{collection_count}个向量")
            self.vector_store = vector_store
            return vector_store
            
        except Exception as e:
            logger.error(f"加载向量存储失败: {e}")
            return None
    
    def get_vector_store(self) -> Chroma:
        """获取向量存储（如果不存在则创建）"""
        if self.vector_store is not None:
            return self.vector_store
        
        # 尝试加载现有向量存储
        vector_store = self.load_vector_store()
        if vector_store is not None:
            return vector_store
        
        # 如果不存在，需要先创建
        logger.warning("向量存储不存在，需要先创建")
        return None
    
    def search_similar_documents(self, query: str, k: int = None) -> List[Document]:
        """搜索相似文档"""
        if k is None:
            k = self.config.SIMILARITY_TOP_K
        
        vector_store = self.get_vector_store()
        if vector_store is None:
            logger.error("向量存储未初始化")
            return []
        
        try:
            results = vector_store.similarity_search(query, k=k)
            logger.info(f"搜索完成，找到{len(results)}个相关文档")
            return results
        except Exception as e:
            logger.error(f"搜索相似文档失败: {e}")
            return []
    
    def search_with_scores(self, query: str, k: int = None) -> List[tuple]:
        """搜索相似文档并返回分数"""
        if k is None:
            k = self.config.SIMILARITY_TOP_K
        
        vector_store = self.get_vector_store()
        if vector_store is None:
            logger.error("向量存储未初始化")
            return []
        
        try:
            results = vector_store.similarity_search_with_score(query, k=k)
            logger.info(f"带分数搜索完成，找到{len(results)}个相关文档")
            return results
        except Exception as e:
            logger.error(f"带分数搜索失败: {e}")
            return []
    
    def get_system_info(self) -> dict:
        """获取系统信息"""
        info = {
            'vector_db_path': self.config.VECTOR_DB_PATH,
            'embeddings_model': 'sentence-transformers/all-MiniLM-L6-v2',
            'chunk_size': self.config.CHUNK_SIZE,
            'chunk_overlap': self.config.CHUNK_OVERLAP,
            'similarity_top_k': self.config.SIMILARITY_TOP_K
        }
        
        vector_store = self.get_vector_store()
        if vector_store:
            try:
                collection_count = vector_store._collection.count()
                info['vector_count'] = collection_count
                info['vector_store_status'] = 'loaded'
            except:
                info['vector_store_status'] = 'error'
        else:
            info['vector_store_status'] = 'not_loaded'
        
        return info