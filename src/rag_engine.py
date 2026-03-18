"""
RAG (Retrieval-Augmented Generation) 引擎
结合知识检索和语言生成，实现精准问答
"""
from typing import List, Dict, Optional
import sys
from pathlib import Path

# 导入本地模块
sys.path.insert(0, str(Path(__file__).parent))
from knowledge_base import KnowledgeBase
from model_loader import ModelLoader


class RAGEngine:
    """RAG 推理引擎"""
    
    def __init__(self, kb: KnowledgeBase, llm: ModelLoader, top_k: int = 3):
        """
        初始化 RAG 引擎
        
        Args:
            kb: 向量知识库实例
            llm: LLM 模型加载器实例
            top_k: 检索时返回的相关文档数量
        """
        self.kb = kb
        self.llm = llm
        self.top_k = top_k
        
        print("✅ RAG 引擎初始化完成")
    
    def query(self, question: str, use_retrieval: bool = True) -> Dict:
        """
        执行 RAG 问答
        
        Args:
            question: 用户问题
            use_retrieval: 是否使用知识检索 (False 则直接问答)
            
        Returns:
            包含回答和相关信息的字典
        """
        result = {
            "question": question,
            "answer": "",
            "retrieved_docs": [],
            "usage": {}
        }
        
        if use_retrieval:
            # Step 1: 检索相关知识
            retrieved_docs = self.kb.search(question, top_k=self.top_k)
            result["retrieved_docs"] = retrieved_docs
            
            if retrieved_docs:
                # Step 2: 构建上下文
                context = self._build_context(retrieved_docs)
                
                # Step 3: 生成答案
                answer = self._generate_answer(question, context)
                result["answer"] = answer
            else:
                # 没有检索到相关知识，直接问答
                result["answer"] = self.llm.chat(
                    prompt=question,
                    system_prompt="你是一个师德教育助手。如果不知道答案，请诚实告知。"
                )
        else:
            # 不使用检索，直接问答
            result["answer"] = self.llm.chat(
                prompt=question,
                system_prompt="你是一个师德教育专家。请专业、准确地回答问题。"
            )
        
        return result
    
    def _build_context(self, docs: List[Dict]) -> str:
        """
        从检索到的文档中构建上下文
        
        Args:
            docs: 相关文档列表
            
        Returns:
            格式化的上下文文本
        """
        context_parts = []
        for i, doc in enumerate(docs, 1):
            score = doc.get('score', 0)
            text = doc.get('text', '')
            context_parts.append(f"[参考 {i}] (相似度: {score:.3f})\n{text}")
        
        return "\n\n".join(context_parts)
    
    def _generate_answer(self, question: str, context: str) -> str:
        """
        基于上下文生成答案
        
        Args:
            question: 用户问题
            context: 检索到的相关知识
            
        Returns:
            生成的答案
        """
        system_prompt = """你是师德教育领域的专业助手。请根据以下参考资料回答用户的问题。
要求：
1. 优先使用参考资料中的信息
2. 如果资料不足，可以补充你的专业知识
3. 回答要准确、简洁、有逻辑
4. 引用资料时用 [参考 X] 标注

参考资料：
{context}
""".format(context=context)
        
        user_prompt = f"问题：{question}\n\n请回答："
        
        full_prompt = system_prompt + "\n\n" + user_prompt
        
        return self.llm.chat(prompt=user_prompt, system_prompt=system_prompt)
    
    def batch_query(self, questions: List[str], show_progress: bool = False) -> List[Dict]:
        """
        批量问答
        
        Args:
            questions: 问题列表
            show_progress: 是否显示进度
            
        Returns:
            答案列表
        """
        results = []
        
        if show_progress:
            from tqdm import tqdm
            questions = tqdm(questions, desc="处理中")
        
        for question in questions:
            try:
                result = self.query(question)
                results.append(result)
            except Exception as e:
                results.append({
                    "question": question,
                    "answer": f"[错误] {str(e)}",
                    "retrieved_docs": [],
                    "usage": {}
                })
        
        return results


def demo():
    """演示 RAG 引擎"""
    from config import CONFIG
    
    # 初始化组件
    print("正在初始化 RAG 系统...")
    kb = KnowledgeBase(
        store_path=str(CONFIG.VECTOR_STORE_PATH),
        embedding_model=CONFIG.EMBEDDING_MODEL
    )
    
    llm = ModelLoader(
        mode=CONFIG.LLM_MODE,
        base_url=CONFIG.OLLAMA_BASE_URL,
        model_name=CONFIG.OLLAMA_LLM_MODEL
    )
    
    rag = RAGEngine(kb=kb, llm=llm, top_k=CONFIG.TOP_K)
    
    # 测试问答
    print("\n=== 测试问答 ===")
    test_questions = [
        "什么是师德?",
        "新时代教师应具备哪些素养?"
    ]
    
    for question in test_questions:
        print(f"\nQ: {question}")
        result = rag.query(question)
        print(f"A: {result['answer'][:200]}...")
        print(f"📚 参考了 {len(result['retrieved_docs'])} 个文档")


if __name__ == "__main__":
    demo()
