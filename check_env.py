"""
系统健康检查脚本 - 验证配置和环境是否正常
"""
import sys
from pathlib import Path

# 添加项目路径
sys.path.insert(0, str(Path(__file__).parent))

print("="*60)
print("师德教育 RAG 系统 - 健康检查")
print("="*60)

checks = []

# Check 1: Python 版本
python_ok = sys.version_info >= (3, 8)
checks.append(("Python 版本 >= 3.8", python_ok, f"v{sys.version_info.major}.{sys.version_info.minor}"))

# Check 2: 核心包导入
try:
    import chromadb
    checks.append(("ChromaDB", True, f"v{chromadb.__version__}"))
except Exception as e:
    checks.append(("ChromaDB", False, str(e)))

try:
    from sentence_transformers import SentenceTransformer
    checks.append(("SentenceTransformer", True, "OK"))
except Exception as e:
    checks.append(("SentenceTransformer", False, str(e)))

try:
    import streamlit
    checks.append(("Streamlit", True, f"v{streamlit.__version__}"))
except Exception as e:
    checks.append(("Streamlit", False, str(e)))

# Check 3: 配置文件
config_path = Path(__file__).parent / "config.py"
config_ok = config_path.exists()
checks.append(("配置文件 config.py", config_ok, "存在" if config_ok else "缺失"))

# Check 4: 读取配置并检查 API Key
if config_ok:
    try:
        # 动态导入配置
        import importlib.util
        spec = importlib.util.spec_from_file_location("config", config_path)
        config = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(config)
        
        mode = config.LLM_MODE
        checks.append(("LLM 模式", True, mode))
        
        if mode == "api":
            api_key_ok = config.API_KEY and config.API_KEY != "your-api-key-here"
            checks.append(("API Key 配置", api_key_ok, "已配置" if api_key_ok else "需要填入"))
        elif mode == "ollama":
            checks.append(("Ollama URL", True, config.OLLAMA_BASE_URL))
            
    except Exception as e:
        checks.append(("配置读取", False, str(e)))

# 打印结果
print("\n检查结果:\n")
all_pass = True
for name, ok, info in checks:
    status = "[PASS]" if ok else "[FAIL]"
    print(f"{status} {name:25s} {info}")
    if not ok:
        all_pass = False

print("\n" + "="*60)
if all_pass:
    print("所有检查通过！可以启动系统了")
    print("\n运行命令:")
    print("  Web 界面: streamlit run app.py")
    print("  命令行 : python main.py")
else:
    print("部分检查未通过，请修复后再继续")
    
print("="*60)
