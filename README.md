# LangChain RAG 客服机器人

基于LangChain和检索增强生成(RAG)技术的智能客服系统。

## 功能特性

- 🤖 基于FAQ文档的智能问答
- 🔍 语义检索和文档匹配
- 💬 自然语言对话交互
- 📊 置信度评估和来源追踪
- 🌐 Web界面和API接口
- 🐳 容器化部署支持

## 快速开始

### 1. 安装依赖
```bash
pip install -r requirements.txt
```

### 2. 配置环境
```bash
cp .env.example .env
# 编辑 .env 文件，设置OpenAI API密钥
```

### 3. 准备FAQ文档
将你的FAQ文档放入 `data/documents/` 目录

### 4. 启动服务
```bash
python run_server.py
```

### 5. 访问使用
- **Web界面**: http://localhost:8501
- **API文档**: http://localhost:8000/docs

## 项目结构
```
langchain-rag-customer-service/
├── api.py                 # FastAPI接口服务
├── web_ui.py              # Streamlit Web界面
├── config.py              # 配置管理
├── document_loader.py     # 文档加载处理
├── vector_store.py        # 向量存储管理
├── rag_system.py          # RAG系统核心
├── customer_service.py    # 客服代理逻辑
├── test_system.py         # 系统测试脚本
├── run_server.py          # 服务启动脚本
├── requirements.txt        # Python依赖
├── Dockerfile             # Docker镜像配置
└── README.md              # 说明文档
```

## 技术架构

- **前端**: Streamlit Web界面
- **后端**: FastAPI RESTful API
- **AI引擎**: LangChain + OpenAI
- **向量存储**: ChromaDB
- **文档处理**: 支持多种格式

## 使用说明

### API接口
```bash
# 查询问答
curl -X POST "http://localhost:8000/api/query" \
  -H "Content-Type: application/json" \
  -d '{"question": "如何重置密码？"}'

# 获取对话历史
curl -X GET "http://localhost:8000/api/history"
```

### Web界面
访问 http://localhost:8501 使用聊天界面

### 部署选项
- **开发环境**: 直接运行Python脚本
- **生产环境**: 使用Docker部署
- **云平台**: 支持主流云服务商