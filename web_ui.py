import streamlit as st
import requests
import json
from datetime import datetime

# 页面配置
st.set_page_config(
    page_title="智能客服助手",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded"
)

# API配置
API_BASE_URL = "http://localhost:8000"

# 初始化会话状态
if 'session_id' not in st.session_state:
    st.session_state.session_id = None
if 'conversation_history' not in st.session_state:
    st.session_state.conversation_history = []
if 'system_status' not in st.session_state:
    st.session_state.system_status = {}

def start_conversation():
    """开始新的对话"""
    try:
        response = requests.post(f"{API_BASE_URL}/conversation/start")
        if response.status_code == 200:
            data = response.json()
            st.session_state.session_id = data['session_id']
            st.session_state.conversation_history = []
            
            # 添加欢迎消息
            welcome_msg = {
                'role': 'assistant',
                'content': data['welcome_message'],
                'timestamp': datetime.now().isoformat()
            }
            st.session_state.conversation_history.append(welcome_msg)
            
            st.success("对话已开始！")
            return True
        else:
            st.error(f"开始对话失败: {response.text}")
            return False
    except Exception as e:
        st.error(f"连接API失败: {e}")
        return False

def send_message(message):
    """发送消息并获取回复"""
    if not st.session_state.session_id:
        st.error("请先开始对话")
        return False
    
    try:
        payload = {
            "message": message,
            "session_id": st.session_state.session_id
        }
        
        response = requests.post(f"{API_BASE_URL}/conversation/message", json=payload)
        
        if response.status_code == 200:
            data = response.json()
            
            # 添加用户消息
            user_msg = {
                'role': 'user',
                'content': message,
                'timestamp': datetime.now().isoformat()
            }
            st.session_state.conversation_history.append(user_msg)
            
            # 添加助手回复
            assistant_msg = {
                'role': 'assistant',
                'content': data['answer'],
                'sources': data['sources'],
                'confidence': data['confidence'],
                'timestamp': datetime.now().isoformat()
            }
            st.session_state.conversation_history.append(assistant_msg)
            
            return True
        else:
            st.error(f"发送消息失败: {response.text}")
            return False
    except Exception as e:
        st.error(f"连接API失败: {e}")
        return False

def get_system_status():
    """获取系统状态"""
    try:
        response = requests.get(f"{API_BASE_URL}/system/status")
        if response.status_code == 200:
            st.session_state.system_status = response.json()
            return True
        else:
            st.session_state.system_status = {}
            return False
    except Exception as e:
        st.session_state.system_status = {}
        return False

def display_conversation():
    """显示对话内容"""
    if not st.session_state.conversation_history:
        st.info("👋 欢迎使用智能客服助手！请开始对话或查看系统状态。")
        return
    
    # 创建对话容器
    chat_container = st.container()
    
    with chat_container:
        for msg in st.session_state.conversation_history:
            if msg['role'] == 'user':
                with st.chat_message("user"):
                    st.write(msg['content'])
                    if 'timestamp' in msg:
                        st.caption(f"用户 • {msg['timestamp'][11:19]}")
            else:
                with st.chat_message("assistant"):
                    st.write(msg['content'])
                    
                    # 显示置信度
                    if 'confidence' in msg and msg['confidence'] > 0:
                        confidence_color = "green" if msg['confidence'] > 0.7 else "orange" if msg['confidence'] > 0.4 else "red"
                        st.markdown(f"<span style='color: {confidence_color}; font-size: 0.8em;'>置信度: {msg['confidence']:.2f}</span>", unsafe_allow_html=True)
                    
                    # 显示源文档
                    if 'sources' in msg and msg['sources']:
                        with st.expander("💡 相关信息来源"):
                            for i, source in enumerate(msg['sources']):
                                st.write(f"**来源 {i+1}:**")
                                st.write(source['content'])
                                if source.get('metadata'):
                                    st.caption(f"文件: {source['metadata'].get('source', '未知')}")
                    
                    if 'timestamp' in msg:
                        st.caption(f"助手 • {msg['timestamp'][11:19]}")

def main():
    """主函数"""
    # 侧边栏
    with st.sidebar:
        st.title("🤖 智能客服助手")
        st.markdown("---")
        
        # 对话控制
        col1, col2 = st.columns(2)
        with col1:
            if st.button("🔄 开始对话", use_container_width=True):
                if start_conversation():
                    st.rerun()
        with col2:
            if st.session_state.session_id:
                if st.button("⏹️ 结束对话", use_container_width=True):
                    st.session_state.session_id = None
                    st.session_state.conversation_history = []
                    st.rerun()
        
        st.markdown("---")
        
        # 系统状态
        if st.button("📊 刷新状态"):
            get_system_status()
        
        if st.session_state.system_status:
            status = st.session_state.system_status
            st.subheader("系统状态")
            
            st.metric("活跃会话", status.get('active_sessions', 0))
            st.metric("今日总会话", status.get('total_sessions_today', 0))
            
            if 'rag_system' in status:
                rag_info = status['rag_system']
                st.write("**RAG系统:**")
                st.write(f"状态: {'✅ 就绪' if rag_info.get('qa_chain_ready') else '❌ 未就绪'}")
                if rag_info.get('vector_store_info', {}).get('vector_count'):
                    st.write(f"知识库: {rag_info['vector_store_info']['vector_count']} 个文档片段")
        
        st.markdown("---")
        st.markdown("### 使用说明")
        st.markdown("""
        1. 点击"开始对话"开始新的会话
        2. 在下方输入框输入您的问题
        3. 系统会基于知识库给出回答
        4. 点击"结束对话"可以结束当前会话
        """)
    
    # 主内容区域
    st.title("💬 智能客服对话")
    
    # 显示对话
    display_conversation()
    
    # 输入区域
    if st.session_state.session_id:
        with st.form(key="chat_form", clear_on_submit=True):
            user_input = st.text_area(
                "💭 请输入您的问题:",
                placeholder="例如：如何重置密码？",
                height=80
            )
            
            submit_button = st.form_submit_button("📤 发送")
            
            if submit_button and user_input.strip():
                if send_message(user_input.strip()):
                    st.rerun()
    else:
        st.info("💡 请先点击侧边栏的'开始对话'按钮来开始会话。")
    
    # 底部信息
    st.markdown("---")
    col1, col2, col3 = st.columns(3)
    with col1:
        st.markdown("**技术支持**")
        st.write("基于 LangChain + RAG")
    with col2:
        st.markdown("**功能特性**")
        st.write("• 智能问答\n• 文档检索\n• 多轮对话")
    with col3:
        st.markdown("**系统信息**")
        if st.session_state.session_id:
            st.write(f"会话ID: {st.session_state.session_id[:8]}...")
        st.write(f"更新时间: {datetime.now().strftime('%H:%M:%S')}")

if __name__ == "__main__":
    main()