"""
师德教育 RAG 评测系统 - 命令行入口
支持快速问答和批量评测
"""
import sys
from pathlib import Path

# 确保使用项目目录下的模块
PROJECT_ROOT = Path(__file__).parent.resolve()
sys.path.insert(0, str(PROJECT_ROOT))

from config import (
    VECTOR_STORE_PATH, EMBEDDING_MODEL, LLM_MODE,
    OLLAMA_BASE_URL, OLLAMA_LLM_MODEL, TOP_K,
    API_BASE_URL, API_KEY, API_LLM_MODEL
)
from text_slicer import TextSlicer
from knowledge_base import KnowledgeBase
from model_loader import ModelLoader
from rag_engine import RAGEngine


def main():
    """主函数"""
    print("=" * 60)
    print("师德教育 RAG 评测系统 (命令行版)")
    print("=" * 60)
    
    # 初始化系统
    print("\n正在初始化系统组件...")
    kb = KnowledgeBase(
        store_path=str(VECTOR_STORE_PATH),
        embedding_model=EMBEDDING_MODEL
    )
    
    # 初始化 LLM (根据模式选择配置)
    if LLM_MODE == "api":
        llm = ModelLoader(
            mode="api",
            base_url=API_BASE_URL,
            api_key=API_KEY,
            model_name=API_LLM_MODEL
        )
    else:
        llm = ModelLoader(
            mode="ollama",
            base_url=OLLAMA_BASE_URL,
            model_name=OLLAMA_LLM_MODEL
        )
    
    rag = RAGEngine(kb=kb, llm=llm, top_k=TOP_K)
    
    print("\n[OK] 系统就绪！输入问题开始问答 (输入 quit 退出)\n")
    
    # 交互式问答
    while True:
        try:
            question = input("你：").strip()
            
            if not question:
                continue
            
            if question.lower() in ['quit', 'exit', 'q']:
                print("再见!")
                break
            
            # 执行问答
            result = rag.query(question)
            
            print(f"\n答案：{result['answer']}")
            print(f"\n参考了 {len(result['retrieved_docs'])} 个文档")
            
            if result['retrieved_docs']:
                show_docs = input("\n是否查看参考文档？(y/n): ").strip().lower()
                if show_docs == 'y':
                    for i, doc in enumerate(result['retrieved_docs'], 1):
                        print(f"\n[参考 {i}] 相似度：{doc['score']:.3f}")
                        content = doc['text'][:200] + "..." if len(doc['text']) > 200 else doc['text']
                        print(content)
            
            print("\n" + "-"*60 + "\n")
            
        except KeyboardInterrupt:
            print("\n\n再见!")
            break
        except Exception as e:
            print(f"\n[错误] {str(e)}\n")


if __name__ == "__main__":
    main()
