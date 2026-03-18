"""
 -  ChromaDB 

"""
from typing import List, Dict, Optional, Tuple
import chromadb
from chromadb.config import Settings
from sentence_transformers import SentenceTransformer
from pathlib import Path
import json


class KnowledgeBase:
    """ ChromaDB """
    
    def __init__(self, store_path: str, embedding_model: str = "paraphrase-multilingual-MiniLM-L12-v2"):
        """
        
        
        Args:
            store_path: 
            embedding_model: 
        """
        self.store_path = Path(store_path)
        self.store_path.mkdir(parents=True, exist_ok=True)
        
        #  ChromaDB  ()
        self.client = chromadb.PersistentClient(
            path=str(self.store_path),
            settings=Settings(
                anonymized_telemetry=False,
                allow_reset=True
            )
        )
        
        # 
        print(f"{embedding_model} ...")
        self.embedding_model = SentenceTransformer(embedding_model)
        print("[OK] ")
        
        #  (collection)
        self.collection = self.client.get_or_create_collection(
            name="teacher_ethics_kb",
            metadata={"hnsw:space": "cosine"}  # 
        )
        
        print(f" : {self.collection.count()}")
    
    def add_documents(self, documents: List[Dict], use_chroma_add: bool = True) -> int:
        """
        
        
        Args:
            documents: :
                - id:  ()
                - text: 
                - metadata: 
            use_chroma_add:  ChromaDB  ()
            
        Returns:
            
        """
        if not documents:
            return 0
        
        # 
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
        
        # 
        print(f" {len(texts)} ...")
        embeddings = self.embedding_model.encode(texts, show_progress_bar=True)
        
        #  ChromaDB 
        chroma_embeddings = [emb.tolist() for emb in embeddings]
        
        try:
            # 
            self.collection.add(
                ids=ids,
                documents=texts,
                embeddings=chroma_embeddings,
                metadatas=metadatas
            )
            added_count = len(ids)
        except Exception as e:
            #  ( ID ),
            print(f": {e}")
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
                        print(f"   {i+1}/{len(ids)} ")
                except Exception as e2:
                    print(f"     {doc_id}: {e2}")
        
        print(f"  {added_count} ")
        return added_count
    
    def search(self, query: str, top_k: int = 3, score_threshold: float = 0.3) -> List[Tuple[Dict, float]]:
        """
        
        
        Args:
            query: 
            top_k:  K 
            score_threshold:  (0-1),
            
        Returns:
            (, ) 
        """
        # 
        query_embedding = self.embedding_model.encode([query])[0].tolist()
        
        # 
        results = self.collection.query(
            query_embeddings=[query_embedding],
            n_results=top_k * 2,  # 
            include=["documents", "distances", "metadatas"]
        )
        
        # 
        formatted_results = []
        if results['ids'] and len(results['ids']) > 0:
            for doc_id, doc_text, distance, metadata in zip(
                results['ids'][0],
                results['documents'][0],
                results['distances'][0],
                results['metadatas'][0]
            ):
                # ChromaDB 
                #  = 1 - 
                similarity = 1 - distance
                
                if similarity >= score_threshold:
                    formatted_results.append({
                        'id': doc_id,
                        'text': doc_text,
                        'score': round(similarity, 4),
                        'metadata': metadata or {}
                    })
        
        #  top_k
        formatted_results.sort(key=lambda x: x['score'], reverse=True)
        return formatted_results[:top_k]
    
    def get_stats(self) -> Dict:
        """"""
        count = self.collection.count()
        return {
            'total_documents': count,
            'storage_path': str(self.store_path),
            'embedding_model': self.embedding_model.model_name
        }
    
    def clear(self):
        """"""
        # 
        self.client.delete_collection("teacher_ethics_kb")
        self.collection = self.client.create_collection(
            name="teacher_ethics_kb",
            metadata={"hnsw:space": "cosine"}
        )
        print(" ")
    
    def export_to_json(self, output_path: str):
        """ JSON"""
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
        
        print(f" {output_path}")


def demo():
    """"""
    # 
    kb = KnowledgeBase(
        store_path="data/chroma_db",
        embedding_model="paraphrase-multilingual-MiniLM-L12-v2"
    )
    
    # 
    test_docs = [
        {"id": "doc_1", "text": ""},
        {"id": "doc_2", "text": ""},
        {"id": "doc_3", "text": ""},
    ]
    
    kb.add_documents(test_docs)
    
    # 
    print("\n===  ===")
    results = kb.search("", top_k=2)
    for i, doc in enumerate(results, 1):
        print(f"{i}. : {doc['score']}")
        print(f"   : {doc['text'][:50]}...")
    
    # 
    print(f"\n : {kb.get_stats()}")


if __name__ == "__main__":
    demo()

