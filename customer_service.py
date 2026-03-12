import uuid
import time
import logging
from typing import Dict, List, Any, Optional
from datetime import datetime

from rag_system import RAGSystem
from config import Config

# 配置日志
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class CustomerServiceAgent:
    """客服代理类"""
    
    def __init__(self):
        self.config = Config
        self.rag_system = RAGSystem()
        self.conversations: Dict[str, Dict[str, Any]] = {}
        self.active_sessions = 0
        self.total_sessions_today = 0
        self.last_reset_date = datetime.now().date()
    
    def _reset_daily_stats(self):
        """重置每日统计"""
        current_date = datetime.now().date()
        if current_date != self.last_reset_date:
            self.total_sessions_today = 0
            self.last_reset_date = current_date
    
    def start_conversation(self, user_id: Optional[str] = None, user_info: Dict[str, Any] = None) -> str:
        """开始新的对话"""
        self._reset_daily_stats()
        
        # 生成会话ID
        session_id = str(uuid.uuid4())
        
        # 创建会话记录
        self.conversations[session_id] = {
            'session_id': session_id,
            'user_id': user_id,
            'user_info': user_info or {},
            'start_time': datetime.now(),
            'last_activity': datetime.now(),
            'messages': [],
            'turn_count': 0,
            'status': 'active'
        }
        
        self.active_sessions += 1
        self.total_sessions_today += 1
        
        logger.info(f"新对话开始: {session_id}, 用户: {user_id}")
        return session_id
    
    def process_message(self, session_id: str, message: str) -> Dict[str, Any]:
        """处理用户消息"""
        # 验证会话是否存在
        if session_id not in self.conversations:
            return {
                'session_id': session_id,
                'answer': '会话不存在或已过期，请开始新的对话。',
                'sources': [],
                'confidence': 0.0,
                'turn_count': 0,
                'conversation_history': [],
                'error': '会话不存在'
            }
        
        conversation = self.conversations[session_id]
        
        # 更新活动时间
        conversation['last_activity'] = datetime.now()
        conversation['turn_count'] += 1
        
        # 验证用户输入
        validation_result = self.rag_system.validate_input(message)
        if not validation_result['valid']:
            return {
                'session_id': session_id,
                'answer': f"输入验证失败: {validation_result['error']}",
                'sources': [],
                'confidence': 0.0,
                'turn_count': conversation['turn_count'],
                'conversation_history': conversation['messages'],
                'error': validation_result['error']
            }
        
        # 构建上下文增强的问题
        enhanced_question = self._enhance_question_with_context(message, conversation['messages'])
        
        # 使用RAG系统查询答案
        rag_result = self.rag_system.query(enhanced_question)
        
        # 记录对话历史
        user_message = {
            'role': 'user',
            'content': message,
            'timestamp': datetime.now()
        }
        
        assistant_message = {
            'role': 'assistant',
            'content': rag_result['answer'],
            'sources': rag_result['sources'],
            'confidence': rag_result['confidence'],
            'timestamp': datetime.now()
        }
        
        conversation['messages'].extend([user_message, assistant_message])
        
        # 限制对话历史长度
        if len(conversation['messages']) > 20:
            conversation['messages'] = conversation['messages'][-20:]
        
        return {
            'session_id': session_id,
            'answer': rag_result['answer'],
            'sources': rag_result['sources'],
            'confidence': rag_result['confidence'],
            'turn_count': conversation['turn_count'],
            'conversation_history': conversation['messages'],
            'error': rag_result['error']
        }
    
    def _enhance_question_with_context(self, question: str, conversation_history: List[Dict]) -> str:
        """使用对话上下文增强问题"""
        if not conversation_history:
            return question
        
        # 提取最近的对话历史
        recent_history = conversation_history[-6:]  # 最近3轮对话
        
        context_parts = []
        for msg in recent_history:
            if msg['role'] == 'user':
                context_parts.append(f"用户: {msg['content']}")
            else:
                context_parts.append(f"助手: {msg['content']}")
        
        if context_parts:
            context = "\n".join(context_parts)
            enhanced_question = f"""对话历史:
{context}

当前问题: {question}

请根据对话历史理解当前问题的上下文，给出连贯的回答。"""
            return enhanced_question
        
        return question
    
    def end_conversation(self, session_id: str) -> Dict[str, Any]:
        """结束对话"""
        if session_id not in self.conversations:
            return {
                'status': 'error',
                'session_stats': {},
                'error': '会话不存在'
            }
        
        conversation = self.conversations[session_id]
        conversation['status'] = 'ended'
        conversation['end_time'] = datetime.now()
        
        # 计算会话统计
        duration = (conversation['end_time'] - conversation['start_time']).total_seconds()
        
        session_stats = {
            'session_id': session_id,
            'duration_seconds': int(duration),
            'turn_count': conversation['turn_count'],
            'start_time': conversation['start_time'].isoformat(),
            'end_time': conversation['end_time'].isoformat(),
            'user_id': conversation['user_id']
        }
        
        self.active_sessions -= 1
        
        logger.info(f"对话结束: {session_id}, 时长: {duration:.1f}秒, 轮次: {conversation['turn_count']}")
        
        return {
            'status': 'success',
            'session_stats': session_stats
        }
    
    def get_conversation_stats(self, session_id: str) -> Dict[str, Any]:
        """获取对话统计信息"""
        if session_id not in self.conversations:
            return {'error': '会话不存在'}
        
        conversation = self.conversations[session_id]
        
        current_time = datetime.now()
        duration = (current_time - conversation['start_time']).total_seconds()
        
        return {
            'session_id': session_id,
            'status': conversation['status'],
            'duration_seconds': int(duration),
            'turn_count': conversation['turn_count'],
            'start_time': conversation['start_time'].isoformat(),
            'last_activity': conversation['last_activity'].isoformat(),
            'message_count': len(conversation['messages'])
        }
    
    def get_system_status(self) -> Dict[str, Any]:
        """获取系统状态"""
        self._reset_daily_stats()
        
        return {
            'rag_system': self.rag_system.get_system_info(),
            'active_sessions': self.active_sessions,
            'total_sessions_today': self.total_sessions_today,
            'total_conversations': len(self.conversations),
            'system_time': datetime.now().isoformat()
        }
    
    def validate_user_input(self, message: str) -> Dict[str, Any]:
        """验证用户输入"""
        return self.rag_system.validate_input(message)
    
    def cleanup_inactive_sessions(self, timeout_minutes: int = 30):
        """清理超时会话"""
        current_time = datetime.now()
        inactive_sessions = []
        
        for session_id, conversation in self.conversations.items():
            if conversation['status'] == 'active':
                inactive_time = (current_time - conversation['last_activity']).total_seconds() / 60
                if inactive_time > timeout_minutes:
                    inactive_sessions.append(session_id)
        
        for session_id in inactive_sessions:
            self.end_conversation(session_id)
            logger.info(f"清理超时会话: {session_id}")

# 创建全局客服代理实例
customer_service_agent = CustomerServiceAgent()