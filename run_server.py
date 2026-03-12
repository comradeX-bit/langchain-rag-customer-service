#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
LangChain RAG客服机器人服务器启动脚本
"""

import os
import sys
import subprocess
import time
import threading
from datetime import datetime

# 添加当前目录到Python路径
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

def start_api_server():
    """启动FastAPI服务器"""
    print("🚀 启动FastAPI服务器...")
    
    try:
        # 使用uvicorn启动API服务器
        api_process = subprocess.Popen([
            sys.executable, "-m", "uvicorn", "api:app", 
            "--host", "0.0.0.0", 
            "--port", "8000",
            "--reload"
        ], cwd=os.path.dirname(__file__))
        
        print("✅ FastAPI服务器启动成功")
        print("   📍 API文档: http://localhost:8000/docs")
        print("   📍 接口地址: http://localhost:8000")
        
        return api_process
        
    except Exception as e:
        print(f"❌ FastAPI服务器启动失败: {e}")
        return None

def start_web_ui():
    """启动Streamlit Web界面"""
    print("🌐 启动Streamlit Web界面...")
    
    try:
        # 使用streamlit启动Web界面
        web_process = subprocess.Popen([
            sys.executable, "-m", "streamlit", "run", "web_ui.py",
            "--server.port", "8501",
            "--server.address", "0.0.0.0",
            "--server.headless", "true"
        ], cwd=os.path.dirname(__file__))
        
        print("✅ Streamlit Web界面启动成功")
        print("   📍 访问地址: http://localhost:8501")
        
        return web_process
        
    except Exception as e:
        print(f"❌ Streamlit Web界面启动失败: {e}")
        return None

def check_services():
    """检查服务状态"""
    print("\n🔍 检查服务状态...")
    
    import requests
    
    # 检查API服务
    try:
        response = requests.get("http://localhost:8000/", timeout=5)
        if response.status_code == 200:
            print("✅ API服务运行正常")
        else:
            print("❌ API服务异常")
    except:
        print("❌ API服务未响应")
    
    # 检查Web界面
    try:
        response = requests.get("http://localhost:8501/", timeout=5)
        if response.status_code == 200:
            print("✅ Web界面运行正常")
        else:
            print("❌ Web界面异常")
    except:
        print("❌ Web界面未响应")

def monitor_processes(api_process, web_process):
    """监控进程状态"""
    def monitor():
        while True:
            time.sleep(10)
            
            # 检查API进程
            if api_process and api_process.poll() is not None:
                print("⚠️  API服务已停止，正在重启...")
                api_process = start_api_server()
            
            # 检查Web进程
            if web_process and web_process.poll() is not None:
                print("⚠️  Web界面已停止，正在重启...")
                web_process = start_web_ui()
    
    monitor_thread = threading.Thread(target=monitor, daemon=True)
    monitor_thread.start()

def main():
    """主函数"""
    print("=" * 60)
    print("🤖 LangChain RAG客服机器人 - 服务器启动")
    print("=" * 60)
    print(f"启动时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print()
    
    # 启动API服务器
    api_process = start_api_server()
    if not api_process:
        print("\n❌ 无法启动API服务器，程序退出")
        return
    
    # 等待API服务器启动
    time.sleep(3)
    
    # 启动Web界面
    web_process = start_web_ui()
    if not web_process:
        print("\n⚠️  无法启动Web界面，仅API服务可用")
    
    # 等待Web界面启动
    time.sleep(5)
    
    # 检查服务状态
    check_services()
    
    # 启动进程监控
    monitor_processes(api_process, web_process)
    
    print("\n" + "=" * 60)
    print("🎉 服务启动完成！")
    print("\n📍 访问地址:")
    print("   • Web界面: http://localhost:8501")
    print("   • API文档: http://localhost:8000/docs")
    print("   • API接口: http://localhost:8000")
    print("\n💡 使用说明:")
    print("   • 在Web界面与客服机器人对话")
    print("   • 通过API接口集成到其他系统")
    print("   • 按 Ctrl+C 停止所有服务")
    print("\n" + "=" * 60)
    
    try:
        # 等待进程结束
        while True:
            time.sleep(1)
            
    except KeyboardInterrupt:
        print("\n\n收到停止信号，正在关闭服务...")
        
        # 终止进程
        if api_process:
            api_process.terminate()
            print("✅ API服务已停止")
        
        if web_process:
            web_process.terminate()
            print("✅ Web界面已停止")
        
        print("👋 所有服务已关闭")

if __name__ == "__main__":
    main()