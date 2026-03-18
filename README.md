# 基于向量知识库的师德教育智能问答系统

基于向量检索的师德教育领域智能问答系统，支持本地模型与远程 API 双模式接入。

## 特性

- 双模式架构：Ollama 本地模型 + API 远程模型
- 可视化界面：Streamlit Web UI
- 多策略文本切片：Markdown 结构化 / 固定长度 / 自动检测
- 向量知识库：ChromaDB + SentenceTransformer

## 环境配置

```bash
# 创建并激活虚拟环境
conda create -n teacher_kb python=3.10
conda activate teacher_kb

# 安装依赖
pip install -r requirements.txt
```

## 运行

```bash
cd teacher_kb
streamlit run app.py
```

浏览器打开 http://localhost:8501

## 配置

启动后在左侧边栏配置：
- 运行模式（API / Ollama）
- API 地址与 Key
- 模型选择

## 目录结构

```
teacher_kb/
├── app.py                 # Web 界面
├── main.py                # 命令行入口
├── config.py              # 配置文件
├── requirements.txt       # 依赖
├── text_slicer.py         # 文本切片
├── knowledge_base.py      # 向量知识库
├── model_loader.py        # 模型加载
├── rag_engine.py          # 问答引擎
├── evaluator.py           # 评测模块
├── data/                  # 数据目录
└── tests/                 # 测试数据
```

## 依赖

- chromadb
- sentence-transformers
- streamlit
- python-dotenv
- requests
- tqdm
- ollama
