"""
文本切片器 - 固定长度 + 重叠滑动窗口策略
支持中文文本的精确字符切片
"""
from typing import List
import re


class TextSlicer:
    """基于固定长度和重叠窗口的文本切片器"""
    
    def __init__(self, chunk_size: int = 500, chunk_overlap: int = 50):
        """
        初始化切片器
        
        Args:
            chunk_size: 每个切片的最大字符数
            chunk_overlap: 相邻切片的重叠字符数
        """
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        
    def slice(self, text: str) -> List[dict]:
        """
        将文本切片为带元数据的文档块
        
        Args:
            text: 原始文本
            
        Returns:
            切片列表，每个元素包含:
            - text: 切片内容
            - start_idx: 起始位置
            - end_idx: 结束位置
            - index: 切片序号
        """
        # 清理文本：去除多余空白但保留段落结构
        text = self._clean_text(text)
        
        if len(text) <= self.chunk_size:
            return [{
                "text": text,
                "start_idx": 0,
                "end_idx": len(text),
                "index": 0
            }]
        
        chunks = []
        start = 0
        index = 0
        
        while start < len(text):
            # 计算切片结束位置
            end = min(start + self.chunk_size, len(text))
            
            # 如果不是最后一段且有重叠空间，尝试找到合适的切分点
            if end < len(text) and self.chunk_overlap > 0:
                # 优先在句号/问号/感叹号处切分
                cut_pos = self._find_best_cut_point(text, start, end)
                if cut_pos:
                    end = cut_pos
            
            chunk_text = text[start:end]
            
            chunks.append({
                "text": chunk_text,
                "start_idx": start,
                "end_idx": end,
                "index": index
            })
            
            # 移动起始位置 (考虑重叠)
            if end >= len(text):
                break
            start = end - self.chunk_overlap
            index += 1
            
        return chunks
    
    def _clean_text(self, text: str) -> str:
        """清理文本：规范化空白字符"""
        # 替换多个空格/制表符为单个空格
        text = re.sub(r'[ \t]+', ' ', text)
        # 保留换行符但清理空行
        text = re.sub(r'\n\s*\n', '\n\n', text)
        return text.strip()
    
    def _find_best_cut_point(self, text: str, start: int, end: int) -> int:
        """
        在切片范围内寻找最佳切分点
        
        优先级：
        1. 句号 (.!?) 
        2. 逗号 (,)
        3. 任意位置
        
        Returns:
            最佳切分位置，或 None
        """
        segment = text[start:end]
        
        # 查找句子结束标点
        for punct in ['。', '!', '！', '?', '？', '.']:
            last_pos = segment.rfind(punct)
            if last_pos > len(segment) * 0.3:  # 至少超过 30% 的位置
                return start + last_pos + 1
        
        # 查找逗号
        for punct in ['，', ',']:
            last_pos = segment.rfind(punct)
            if last_pos > len(segment) * 0.5:
                return start + last_pos + 1
                
        return None  # 没有合适的切分点


def demo():
    """演示切片功能"""
    sample_text = """
    师德是教师职业的灵魂。它体现在对教育事业的忠诚、对学生的关爱、对知识的追求以及对社会的责任。新时代教师应弘扬教育家精神，以高尚的道德情操和扎实的学识修养，成为学生成长路上的引路人。
    """ * 10  # 复制多份增加长度
    
    slicer = TextSlicer(chunk_size=500, chunk_overlap=50)
    chunks = slicer.slice(sample_text)
    
    print(f"原文长度：{len(sample_text)}")
    print(f"切片数量：{len(chunks)}")
    for i, chunk in enumerate(chunks[:3]):  # 只显示前 3 个
        print(f"\n切片 {i}:")
        print(f"  长度: {len(chunk['text'])}")
        print(f"  内容: {chunk['text'][:100]}...")


if __name__ == "__main__":
    demo()
