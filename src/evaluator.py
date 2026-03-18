"""
RAG 评测模块 - 自动化评估 RAG 系统质量
包括检索质量、回答质量等指标
"""
from typing import List, Dict, Optional
import json
from pathlib import Path
from tqdm import tqdm


class Evaluator:
    """RAG 系统评测器"""
    
    def __init__(self, rag_engine, reference_answers: Dict = None):
        """
        初始化评测器
        
        Args:
            rag_engine: RAG 引擎实例
            reference_answers: 参考答案字典 {问题: 答案}
        """
        self.rag = rag_engine
        self.reference_answers = reference_answers or {}
        
        print("✅ 评测器初始化完成")
    
    def evaluate(self, test_data: List[Dict], verbose: bool = False) -> Dict:
        """
        执行完整评测
        
        Args:
            test_data: 测试数据集，每条数据包含:
                - question: 问题
                - expected_answer: 参考答案 (可选)
            verbose: 是否显示详细过程
            
        Returns:
            评测结果统计
        """
        results = []
        metrics = {
            'total': len(test_data),
            'success_count': 0,
            'retrieval_success': 0,
            'answer_length_avg': 0,
            'detail_results': []
        }
        
        total_length = 0
        
        for item in tqdm(test_data, desc="评测中", disable=not verbose):
            question = item.get('question', '')
            expected = item.get('expected_answer', '')
            
            # 执行问答
            result = self.rag.query(question)
            
            # 计算指标
            doc_count = len(result.get('retrieved_docs', []))
            answer = result.get('answer', '')
            answer_len = len(answer)
            total_length += answer_len
            
            success = bool(answer and not answer.startswith('[错误]'))
            
            record = {
                'question': question,
                'expected_answer': expected,
                'generated_answer': answer,
                'retrieved_doc_count': doc_count,
                'success': success
            }
            
            if success:
                metrics['success_count'] += 1
            
            if doc_count > 0:
                metrics['retrieval_success'] += 1
            
            results.append(record)
            metrics['detail_results'] = results
        
        # 计算平均值
        metrics['answer_length_avg'] = round(total_length / len(test_data), 2) if test_data else 0
        metrics['success_rate'] = round(metrics['success_count'] / len(test_data) * 100, 2) if test_data else 0
        metrics['retrieval_rate'] = round(metrics['retrieval_success'] / len(test_data) * 100, 2) if test_data else 0
        
        return metrics
    
    def save_results(self, results: Dict, output_path: str):
        """保存评测结果到文件"""
        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(results, f, ensure_ascii=False, indent=2)
        print(f"📊 评测结果已保存到：{output_path}")
    
    def print_summary(self, metrics: Dict):
        """打印评测摘要"""
        print("\n" + "="*50)
        print("📊 RAG 系统评测报告")
        print("="*50)
        print(f"总测试数：{metrics['total']}")
        print(f"回答成功率：{metrics['success_rate']}%")
        print(f"检索成功率：{metrics['retrieval_rate']}%")
        print(f"平均回答长度：{metrics['answer_length_avg']} 字")
        print("="*50)


def load_test_data(file_path: str) -> List[Dict]:
    """
    加载测试数据
    
    Args:
        file_path: JSON 文件路径
        
    Returns:
        测试数据列表
    """
    with open(file_path, 'r', encoding='utf-8') as f:
        data = json.load(f)
    return data


def demo():
    """演示评测功能"""
    from config import CONFIG
    from knowledge_base import KnowledgeBase
    from model_loader import ModelLoader
    from rag_engine import RAGEngine
    
    # 初始化系统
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
    evaluator = Evaluator(rag)
    
    # 加载测试数据
    test_file = Path(__file__).parent.parent / "tests" / "demo_questions.json"
    
    if test_file.exists():
        test_data = load_test_data(str(test_file))
        print(f" loaded {len(test_data)} 条测试数据")
        
        # 执行评测
        metrics = evaluator.evaluate(test_data[:5])  # 先测试前 5 条
        
        # 打印结果
        evaluator.print_summary(metrics)
    else:
        print(f"⚠️ 未找到测试文件：{test_file}")


if __name__ == "__main__":
    demo()
