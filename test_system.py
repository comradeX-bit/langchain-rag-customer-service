#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
LangChain RAG客服机器人系统测试脚本
"""

import sys
import os

# 添加当前目录到Python路径
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from document_loader import DocumentLoader
from vector_store import VectorStoreManager
from rag_system import RAGSystem
from customer_service import CustomerServiceAgent
from config import Config

def test_config():
    """测试配置"""
    print("=== 测试配置 ===")
    
    try:
        Config.validate_config()
        print("✓ 配置验证通过")
        
        model_config = Config.get_model_config()
        print(f"模型类型: {model_config['type']}")
        print(f"文档路径: {Config.DOCUMENTS_PATH}")
        print(f"向量存储路径: {Config.VECTOR_DB_PATH}")
        
        return True
        
    except Exception as e:
        print(f"✗ 配置验证失败: {e}")
        return False

def test_document_loader():
    """测试文档加载器"""
    print("\n=== 测试文档加载器 ===")
    
    loader = DocumentLoader()
    
    # 获取文档信息
    doc_info = loader.get_document_info()
    print(f"文档目录: {doc_info['documents_path']}")
    print(f"支持的文件类型: {', '.join(doc_info['supported_extensions'])}")
    print(f"文档总数: {doc_info['total_documents']}")
    
    # 加载文档
    documents = loader.load_documents()
    print(f"成功加载文档: {len(documents)} 个")
    
    if documents:
        # 显示前几个文档的信息
        for i, doc in enumerate(documents[:3]):
            print(f"文档 {i+1}: {len(doc.page_content)} 字符")
            if doc.metadata:
                print(f"  元数据: {doc.metadata}")
    
    return len(documents) > 0

def test_vector_store():
    """测试向量存储"""
    print("\n=== 测试向量存储 ===")
    
    vector_manager = VectorStoreManager()
    
    # 获取系统信息
    system_info = vector_manager.get_system_info()
    print(f"向量存储状态: {system_info['vector_store_status']}")
    
    if system_info['vector_store_status'] == 'loaded':
        print(f"向量数量: {system_info.get('vector_count', 0)}")
        
        # 测试搜索功能
        test_query = "如何重置密码"
        results = vector_manager.search_similar_documents(test_query)
        print(f"搜索 '{test_query}' 找到 {len(results)} 个相关文档")
        
        if results:
            for i, doc in enumerate(results[:2]):
                print(f"相关文档 {i+1}: {len(doc.page_content)} 字符")
    
    return True

def test_rag_system():
    """测试RAG系统"""
    print("\n=== 测试RAG系统 ===")
    
    rag_system = RAGSystem()
    
    # 获取系统信息
    system_info = rag_system.get_system_info()
    print(f"问答链状态: {'就绪' if system_info['qa_chain_ready'] else '未就绪'}")
    
    if system_info['qa_chain_ready']:
        # 测试问答功能
        test_questions = [
            "如何重置密码？",
            "你们的服务时间是什么？",
            "如何联系客服？"
        ]
        
        for question in test_questions:
            print(f"\n测试问题: {question}")
            result = rag_system.query(question)
            
            if result['error']:
                print(f"✗ 查询失败: {result['error']}")
            else:
                print(f"✓ 回答: {result['answer'][:100]}...")
                print(f"   置信度: {result['confidence']:.2f}")
                print(f"   相关文档: {len(result['sources'])} 个")
    
    return system_info['qa_chain_ready']

def test_customer_service():
    """测试客服系统"""
    print("\n=== 测试客服系统 ===")
    
    agent = CustomerServiceAgent()
    
    # 开始对话
    session_id = agent.start_conversation(user_id="test_user")
    print(f"✓ 对话开始，会话ID: {session_id}")
    
    # 测试消息处理
    test_messages = [
        "你好，我想咨询一下密码重置的问题",
        "你们的服务时间是多久？",
        "谢谢你的帮助"
    ]
    
    for message in test_messages:
        print(f"\n用户消息: {message}")
        response = agent.process_message(session_id, message)
        
        if response['error']:
            print(f"✗ 处理失败: {response['error']}")
        else:
            print(f"✓ 助手回复: {response['answer'][:80]}...")
            print(f"   轮次: {response['turn_count']}")
            print(f"   置信度: {response['confidence']:.2f}")
    
    # 结束对话
    end_result = agent.end_conversation(session_id)
    print(f"✓ 对话结束，时长: {end_result['session_stats']['duration_seconds']}秒")
    
    # 获取系统状态
    status = agent.get_system_status()
    print(f"系统状态: {status['active_sessions']} 个活跃会话")
    
    return True

def main():
    """主测试函数"""
    print("LangChain RAG客服机器人 - 系统测试")
    print("=" * 60)
    
    # 测试配置
    if not test_config():
        print("\n配置测试失败，请先配置环境变量")
        return
    
    # 测试文档加载器
    if not test_document_loader():
        print("\n文档加载测试失败，请检查文档目录")
        return
    
    # 测试向量存储
    test_vector_store()
    
    # 测试RAG系统
    if not test_rag_system():
        print("\nRAG系统测试失败，可能需要先构建向量存储")
        return
    
    # 测试客服系统
    test_customer_service()
    
    print("\n" + "=" * 60)
    print("🎉 所有测试完成！")
    print("\n下一步：")
    print("1. 运行 'python run_server.py' 启动API服务")
    print("2. 运行 'streamlit run web_ui.py' 启动Web界面")
    print("3. 访问 http://localhost:8501 使用客服系统")

if __name__ == "__main__":
    main()