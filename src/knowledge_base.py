"""
向量知识库 - 基于 ChromaDB 实现
支持文档导入、向量检索和相似度评分
"""
from typing import List, Dict, Optional, Tuple
import chromadb
from chromadb.config import Settings
from sentence_transformers import SentenceTransformer
from pathlib import Path
import json


class KnowledgeBase:
    """基于 ChromaDB 的向量知识库"""
    
    def __init__(self, store_path: str, embedding_model: str = "paraphrase-multilingual-MiniLM-L12-v2"):
        """
        初始化向量知识库
        
        Args:
            store_path: 向量数据库存储路径
            embedding_model: 嵌入模型名称
        """
        self.store_path = Path(store_path)
        self.store_path.mkdir(parents=True, exist_ok=True)
        
        # 初始化 ChromaDB 客户端 (持久化模式)
        self.client = chromadb.PersistentClient(
            path=str(self.store_path),
            settings=Settings(anonymized_telemetry=False)
        )
        
        # 初始化嵌入模型
        print(f"正在加载嵌入模型：{embedding_model} ...")
        self.embedding_model = SentenceTransformer(embedding_model)
        print("✅ 嵌入模型加载完成")
        
        # 创建或获取集合 (collection)
        self.collection = self.client.get_or_create_collection(
            name="teacher_ethics_kb",
            metadata={"hnsw:space": "cosine"}  # 使用余弦相似度
        )
        
        print(f"📚 知识库已就绪，当前文档数: {self.collection.count()}")
    
    def add_documents(self, documents: List[Dict], use_chroma_add: bool = True) -> int:
        """
        批量添加文档到知识库
        
        Args:
            documents: 文档列表，每个文档包含:
                - id: 唯一标识符 (字符串)
                - text: 文档文本内容
                - metadata: 可选的元数据字典
            use_chroma_add: 是否使用 ChromaDB 原生批量添加 (性能更优)
            
        Returns:
            成功添加的文档数量
        """
        if not documents:
            return 0
        
        # 准备数据
        ids = []
        texts = []
        metadatas = []
        embeddings = []
        
        for doc in documents:
            doc_id = str(doc.get('id', f'doc_{len(ids)}'))
            text = doc.get('text', '')
            metadata = doc.get('metadata', {})
            
            ids.append(doc_id)
            texts.append(text)
            metadatas.append(metadata)
        
        # 批量生成嵌入向量
        print(f"正在向量化 {len(texts)} 个文档...")
        embeddings = self.embedding_model.encode(texts, show_progress_bar=True)
        
        # 转换为 ChromaDB 格式
        chroma_embeddings = [emb.tolist() for emb in embeddings]
        
        try:
            # 尝试批量添加
            self.collection.add(
                ids=ids,
                documents=texts,
                embeddings=chroma_embeddings,
                metadatas=metadatas
            )
            added_count = len(ids)
        except Exception as e:
            # 如果批量添加失败 (可能 ID 重复),逐个添加
            print(f"批量添加失败，切换为逐个添加: {e}")
            added_count = 0
            for i, (doc_id, text, meta) in enumerate(zip(ids, texts, metadatas)):
                try:
                    embedding = self.embedding_model.encode([text])[0].tolist()
                    self.collection.add(
                        ids=[doc_id],
                        documents=[text],
                        embeddings=[embedding],
                        metadatas=[meta]
                    )
                    added_count += 1
                    if (i + 1) % 10 == 0:
                        print(f"  已添加 {i+1}/{len(ids)} 个文档")
                except Exception as e2:
                    print(f"  ⚠️  跳过重复文档 {doc_id}: {e2}")
        
        print(f"✅ 成功添加 {added_count} 个文档到知识库")
        return added_count
    
    def search(self, query: str, top_k: int = 3, score_threshold: float = 0.3) -> List[Tuple[Dict, float]]:
        """
        语义搜索相似文档
        
        Args:
            query: 查询文本
            top_k: 返回前 K 个最相关的文档
            score_threshold: 相似度阈值 (0-1),低于此值的结果会被过滤
            
        Returns:
            (文档, 相似度分数) 列表，按相似度降序排列
        """
        # 生成查询向量
        query_embedding = self.embedding_model.encode([query])[0].tolist()
        
        # 执行搜索
        results = self.collection.query(
            query_embeddings=[query_embedding],
            n_results=top_k * 2,  # 多召回一些以便过滤
            include=["documents", "distances", "metadatas"]
        )
        
        # 处理结果
        formatted_results = []
        if results['ids'] and len(results['ids']) > 0:
            for doc_id, doc_text, distance, metadata in zip(
                results['ids'][0],
                results['documents'][0],
                results['distances'][0],
                results['metadatas'][0]
            ):
                # ChromaDB 的距离是欧式距离，需要转换为相似度
                # 余弦相似度 = 1 - 归一化距离
                similarity = 1 - distance
                
                if similarity >= score_threshold:
                    formatted_results.append({
                        'id': doc_id,
                        'text': doc_text,
                        'score': round(similarity, 4),
                        'metadata': metadata or {}
                    })
        
        # 按相似度排序并截取 top_k
        formatted_results.sort(key=lambda x: x['score'], reverse=True)
        return formatted_results[:top_k]
    
    def get_stats(self) -> Dict:
        """获取知识库统计信息"""
        count = self.collection.count()
        return {
            'total_documents': count,
            'storage_path': str(self.store_path),
            'embedding_model': self.embedding_model.model_name
        }
    
    def clear(self):
        """清空知识库"""
        # 删除集合并重建
        self.client.delete_collection("teacher_ethics_kb")
        self.collection = self.client.create_collection(
            name="teacher_ethics_kb",
            metadata={"hnsw:space": "cosine"}
        )
        print("🗑️ 知识库已清空")
    
    def export_to_json(self, output_path: str):
        """导出知识库内容为 JSON"""
        all_docs = self.collection.get(include=['documents', 'metadatas'])
        
        data = []
        if all_docs['ids']:
            for i in range(len(all_docs['ids'])):
                data.append({
                    'id': all_docs['ids'][i],
                    'text': all_docs['documents'][i],
                    'metadata': all_docs['metadatas'][i] if all_docs['metadatas'] else {}
                })
        
        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(data, f, ensure_ascii=False, indent=2)
        
        print(f"📤 知识库已导出到：{output_path}")


def demo():
    """演示知识库功能"""
    # 初始化
    kb = KnowledgeBase(
        store_path="data/chroma_db",
        embedding_model="paraphrase-multilingual-MiniLM-L12-v2"
    )
    
    # 添加测试文档
    test_docs = [
        {"id": "doc_1", "text": "师德是教师职业的灵魂，体现在对教育事业的忠诚和对学生的关爱。"},
        {"id": "doc_2", "text": "新时代教师应弘扬教育家精神，以高尚的道德情操成为学生引路人。"},
        {"id": "doc_3", "text": "教师的言传身教对学生的品德形成有着深远的影响。"},
    ]
    
    kb.add_documents(test_docs)
    
    # 搜索测试
    print("\n=== 搜索测试 ===")
    results = kb.search("什么是师德？", top_k=2)
    for i, doc in enumerate(results, 1):
        print(f"{i}. 相似度: {doc['score']}")
        print(f"   内容: {doc['text'][:50]}...")
    
    # 统计
    print(f"\n📊 知识库状态: {kb.get_stats()}")


if __name__ == "__main__":
    demo()
