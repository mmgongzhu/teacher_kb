"""
师德教育 RAG 评测系统 - 配置模块
支持本地 Ollama 模型和 API 模型切换
"""
import os
from pathlib import Path

# ========== 基础路径配置 ==========
BASE_DIR = Path(__file__).parent.parent
DATA_DIR = BASE_DIR / "data"
MODEL_DIR = BASE_DIR / "models"
LOG_DIR = BASE_DIR / "logs"
TEST_DIR = BASE_DIR / "tests"

# 确保目录存在
for dir_path in [DATA_DIR, MODEL_DIR, LOG_DIR, TEST_DIR]:
    dir_path.mkdir(parents=True, exist_ok=True)

# ========== 文本切片策略 ==========
CHUNK_SIZE = 1500       # 目标切片大小
CHUNK_OVERLAP = 50      # 重叠字符数（固定长度模式）
MAX_CHUNK_SIZE = 3000   # 单个切片最大长度限制
SLICE_MODE = "markdown" # 切片模式：markdown / fixed / auto

# ========== 向量数据库配置 ==========
VECTOR_STORE_PATH = DATA_DIR / "chroma_db"
EMBEDDING_MODEL = "paraphrase-multilingual-MiniLM-L12-v2"  # 轻量多语言嵌入模型

# ========== LLM 模型配置 ==========
# 模式选择: 'ollama' (本地) | 'api' (远程 API)
LLM_MODE = "api"

# Ollama 本地模型配置
OLLAMA_BASE_URL = "http://localhost:11434"
OLLAMA_EMBED_MODEL = "nomic-embed-text"  # 嵌入模型
OLLAMA_LLM_MODEL = "qwen2.5:0.5b"        # 生成模型 (0.5B 小模型)

# API 模式配置 (请在此处填入你的 API Key)
API_BASE_URL = "https://dashscope.aliyuncs.com/compatible-mode/v1"
API_KEY = ""  # 请在 Web 界面侧边栏中输入 API Key
API_LLM_MODEL = "qwen-plus"    # 云模型

# ========== RAG 参数配置 ==========
TOP_K = 3                   # 召回 Top-K 文档
RELEVANCE_THRESHOLD = 0.3   # 相关度阈值 (0-1)

# ========== 评测配置 ==========
EVAL_BATCH_SIZE = 10        # 评测批次大小
MAX_RETRIES = 3             # 最大重试次数

# ========== 环境变量加载 ==========
env_file = BASE_DIR / ".env"
if env_file.exists():
    from dotenv import load_dotenv
    load_dotenv(env_file)
