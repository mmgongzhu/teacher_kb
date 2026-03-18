# 🚀 师德教育智能问答系统 - 快速启动

## 环境准备

```bash
# 创建虚拟环境
conda create -n teacher_agent python=3.10
conda activate teacher_agent

# 安装依赖
pip install -r requirements.txt
```

## 启动

```bash
cd xxx/teacher_kb
streamlit run app.py
```

浏览器打开 http://localhost:8501

## 配置

启动后在左侧边栏配置：
- 运行模式：API 或 Ollama
- API Key（API 模式需要）
- API 地址与模型选择

默认使用 API 模式，无需 Ollama。