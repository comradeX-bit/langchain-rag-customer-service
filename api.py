from fastapi import FastAPI, HTTPException, Depends
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel
from typing import List, Optional, Dict, Any
import uvicorn

from customer_service import customer_service_agent
from config import Config

# 创建FastAPI应用
app = FastAPI(
    title="LangChain RAG客服机器人API",
    description="基于LangChain和RAG技术的智能客服系统",
    version="1.0.0"
)

# 添加CORS中间件
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # 生产环境中应该限制具体域名
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# 请求/响应模型
class StartConversationRequest(BaseModel):
    user_id: Optional[str] = None
    user_info: Optional[Dict[str, Any]] = None

class StartConversationResponse(BaseModel):
    session_id: str
    welcome_message: str
    system_info: Dict[str, Any]

class MessageRequest(BaseModel):
    message: str
    session_id: str

class MessageResponse(BaseModel):
    session_id: str
    answer: str
    sources: List[Dict[str, Any]]
    confidence: float
    turn_count: int
    conversation_history: List[Dict[str, Any]]
    error: Optional[str] = None

class EndConversationResponse(BaseModel):
    status: str
    session_stats: Dict[str, Any]

class SystemStatusResponse(BaseModel):
    rag_system: Dict[str, Any]
    active_sessions: int
    total_sessions_today: int
    system_time: str

class ValidationRequest(BaseModel):
    message: str

class ValidationResponse(BaseModel):
    valid: bool
    error: Optional[str] = None

# API路由
@app.get("/")
async def root():
    """API根路径"""
    return {
        "message": "LangChain RAG客服机器人API",
        "version": "1.0.0",
        "status": "运行中"
    }

@app.post("/conversation/start", response_model=StartConversationResponse)
async def start_conversation(request: StartConversationRequest):
    """开始新的对话"""
    try:
        session_id = customer_service_agent.start_conversation(
            user_id=request.user_id,
            user_info=request.user_info or {}
        )
        
        welcome_message = f"欢迎使用{Config.CUSTOMER_SERVICE_NAME}！我是{Config.CUSTOMER_SERVICE_NAME}，很高兴为您服务。请问有什么可以帮助您的？"
        
        return StartConversationResponse(
            session_id=session_id,
            welcome_message=welcome_message,
            system_info=customer_service_agent.get_system_status()
        )
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"开始对话失败: {str(e)}")

@app.post("/conversation/message", response_model=MessageResponse)
async def send_message(request: MessageRequest):
    """发送消息并获取回复"""
    try:
        # 验证消息
        validation_result = customer_service_agent.validate_user_input(request.message)
        if not validation_result['valid']:
            raise HTTPException(status_code=400, detail=validation_result['error'])
        
        # 处理消息
        response = customer_service_agent.process_message(
            session_id=request.session_id,
            message=request.message
        )
        
        return MessageResponse(**response)
        
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"处理消息失败: {str(e)}")

@app.post("/conversation/{session_id}/end", response_model=EndConversationResponse)
async def end_conversation(session_id: str):
    """结束对话"""
    try:
        result = customer_service_agent.end_conversation(session_id)
        
        if 'error' in result:
            raise HTTPException(status_code=404, detail=result['error'])
        
        return EndConversationResponse(**result)
        
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"结束对话失败: {str(e)}")

@app.get("/conversation/{session_id}/stats")
async def get_conversation_stats(session_id: str):
    """获取对话统计信息"""
    try:
        stats = customer_service_agent.get_conversation_stats(session_id)
        
        if 'error' in stats:
            raise HTTPException(status_code=404, detail=stats['error'])
        
        return stats
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"获取统计信息失败: {str(e)}")

@app.get("/system/status", response_model=SystemStatusResponse)
async def get_system_status():
    """获取系统状态"""
    try:
        status = customer_service_agent.get_system_status()
        return SystemStatusResponse(**status)
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"获取系统状态失败: {str(e)}")

@app.post("/validate/message", response_model=ValidationResponse)
async def validate_message(request: ValidationRequest):
    """验证消息内容"""
    try:
        result = customer_service_agent.validate_user_input(request.message)
        return ValidationResponse(**result)
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"验证消息失败: {str(e)}")

@app.get("/system/info")
async def get_system_info():
    """获取系统信息"""
    try:
        return customer_service_agent.rag_system.get_system_info()
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"获取系统信息失败: {str(e)}")

@app.post("/system/reload")
async def reload_system():
    """重新加载系统（重新构建向量存储）"""
    try:
        # 在实际应用中，这里应该实现重新加载逻辑
        return {"message": "系统重新加载功能待实现", "status": "success"}
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"重新加载系统失败: {str(e)}")

# 错误处理
@app.exception_handler(Exception)
async def global_exception_handler(request, exc):
    """全局异常处理"""
    return JSONResponse(
        status_code=500,
        content={"detail": "服务器内部错误", "error": str(exc)}
    )

# 启动服务器
if __name__ == "__main__":
    uvicorn.run(
        "api:app",
        host="0.0.0.0",
        port=8000,
        reload=True,
        log_level="info"
    )