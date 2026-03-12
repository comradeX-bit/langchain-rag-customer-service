import logging
from typing import List, Dict, Any, Optional

from langchain.chains import RetrievalQA
from langchain.prompts import PromptTemplate
from langchain_openai import ChatOpenAI
from langchain_community.llms import Ollama
from langchain.schema import Document

from config import Config
from vector_store import VectorStoreManager

# 配置日志
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class RAGSystem:
    """RAG系统核心类"""
    
    def __init__(self):
        self.config = Config
        self.vector_store_manager = VectorStoreManager()
        self.llm = self._initialize_llm()
        self.qa_chain = self._create_qa_chain()
    
    def _initialize_llm(self):
        """初始化语言模型"""
        model_config = self.config.get_model_config()
        
        try:
            if model_config['type'] == 'openai':
                llm = ChatOpenAI(
                    openai_api_key=model_config['api_key'],
                    openai_api_base=model_config['base_url'],
                    model_name=model_config['model_name'],
                    temperature=self.config.TEMPERATURE
                )
                logger.info("OpenAI语言模型初始化成功")
            else:
                llm = Ollama(
                    base_url=model_config['base_url'],
                    model=model_config['model_name'],
                    temperature=self.config.TEMPERATURE
                )
                logger.info("本地语言模型初始化成功")
            
            return llm
            
        except Exception as e:
            logger.error(f"语言模型初始化失败: {e}")
            raise
    
    def _create_qa_chain(self):
        """创建问答链"""
        # 定义提示词模板
        prompt_template = """基于以下上下文信息，请用中文回答用户的问题。
如果上下文信息不足以回答问题，请如实告知用户你不知道答案。

上下文信息:
{context}

问题: {question}

请用友好、专业的语气回答，回答时要考虑对话的连贯性。
回答:"""

        prompt = PromptTemplate(
            template=prompt_template,
            input_variables=["context", "question"]
        )
        
        # 获取向量存储
        vector_store = self.vector_store_manager.get_vector_store()
        if vector_store is None:
            logger.warning("向量存储未初始化，问答链将无法使用")
            return None
        
        # 创建检索器
        retriever = vector_store.as_retriever(
            search_type="similarity",
            search_kwargs={"k": self.config.SIMILARITY_TOP_K}
        )
        
        # 创建问答链
        qa_chain = RetrievalQA.from_chain_type(
            llm=self.llm,
            chain_type="stuff",
            retriever=retriever,
            return_source_documents=True,
            chain_type_kwargs={"prompt": prompt}
        )
        
        logger.info("问答链创建成功")
        return qa_chain
    
    def query(self, question: str) -> Dict[str, Any]:
        """查询问题"""
        if self.qa_chain is None:
            return {
                'answer': '系统尚未初始化，请先加载文档并构建知识库。',
                'sources': [],
                'confidence': 0.0,
                'error': '系统未初始化'
            }
        
        try:
            # 执行查询
            result = self.qa_chain({"query": question})
            
            # 提取源文档信息
            sources = []
            if 'source_documents' in result:
                for doc in result['source_documents']:
                    source_info = {
                        'content': doc.page_content[:200] + '...' if len(doc.page_content) > 200 else doc.page_content,
                        'metadata': doc.metadata
                    }
                    sources.append(source_info)
            
            # 计算置信度（基于源文档的数量和质量）
            confidence = self._calculate_confidence(sources, result['result'])
            
            return {
                'answer': result['result'],
                'sources': sources,
                'confidence': confidence,
                'error': None
            }
            
        except Exception as e:
            logger.error(f"查询失败: {e}")
            return {
                'answer': '抱歉，处理您的问题时出现了错误。',
                'sources': [],
                'confidence': 0.0,
                'error': str(e)
            }
    
    def _calculate_confidence(self, sources: List[Dict], answer: str) -> float:
        """计算回答的置信度"""
        if not sources:
            return 0.0
        
        # 基础置信度
        base_confidence = 0.3
        
        # 根据源文档数量增加置信度
        source_bonus = min(len(sources) * 0.2, 0.4)
        
        # 根据回答质量增加置信度
        answer_quality = self._evaluate_answer_quality(answer)
        
        # 总置信度
        total_confidence = base_confidence + source_bonus + answer_quality
        
        # 限制在0-1之间
        return min(max(total_confidence, 0.0), 1.0)
    
    def _evaluate_answer_quality(self, answer: str) -> float:
        """评估回答质量"""
        # 简单的质量评估逻辑
        quality_score = 0.0
        
        # 回答长度适中
        if 50 <= len(answer) <= 500:
            quality_score += 0.1
        
        # 包含具体信息（避免泛泛而谈）
        specific_indicators = ['具体', '例如', '比如', '步骤', '方法', '建议']
        if any(indicator in answer for indicator in specific_indicators):
            quality_score += 0.1
        
        # 不包含不确定的表述
        uncertain_indicators = ['不确定', '不清楚', '不知道', '可能', '大概']
        if not any(indicator in answer for indicator in uncertain_indicators):
            quality_score += 0.1
        
        return quality_score
    
    def get_system_info(self) -> Dict[str, Any]:
        """获取系统信息"""
        info = {
            'model_config': self.config.get_model_config(),
            'vector_store_info': self.vector_store_manager.get_system_info(),
            'qa_chain_ready': self.qa_chain is not None,
            'temperature': self.config.TEMPERATURE,
            'similarity_top_k': self.config.SIMILARITY_TOP_K
        }
        
        return info
    
    def validate_input(self, text: str) -> Dict[str, Any]:
        """验证用户输入"""
        if not text or text.strip() == '':
            return {
                'valid': False,
                'error': '输入不能为空'
            }
        
        if len(text.strip()) > 1000:
            return {
                'valid': False,
                'error': '输入过长，请控制在1000字符以内'
            }
        
        # 检查是否包含不适当的内容
        inappropriate_words = ['暴力', '色情', '违法', '诈骗']
        if any(word in text for word in inappropriate_words):
            return {
                'valid': False,
                'error': '输入包含不适当内容'
            }
        
        return {
            'valid': True,
            'error': None
        }