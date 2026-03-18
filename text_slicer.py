"""
文本切片器 - 支持多种切片策略
包括：固定长度切片、Markdown 结构化切片、智能优化切片
"""
from typing import List, Dict, Optional, Literal
import re


class TextSlicer:
    """多策略文本切片器"""
    
    def __init__(
        self, 
        chunk_size: int = 500, 
        chunk_overlap: int = 50,
        max_chunk_size: int = 1000,
        slice_mode: Literal["fixed", "markdown", "auto"] = "markdown"
    ):
        """
        初始化切片器
        
        Args:
            chunk_size: 目标切片大小（字符数）
            chunk_overlap: 切片间重叠大小（固定长度模式使用）
            max_chunk_size: 单个切片最大长度限制
            slice_mode: 切片模式
                - "fixed": 固定长度切片
                - "markdown": Markdown 结构化切片
                - "auto": 自动识别格式选择最佳切片方式
        """
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.max_chunk_size = max_chunk_size
        self.slice_mode = slice_mode
        
    def slice(self, text: str, source_file: str = "unknown") -> List[dict]:
        """
        根据设定的模式切片文本
        
        Args:
            text: 原始文本
            source_file: 来源文件名
            
        Returns:
            切片列表
        """
        # 自动检测模式
        if self.slice_mode == "auto":
            if self._is_markdown(text):
                return self.slice_by_markdown(text, source_file)
            else:
                return self.slice_by_length(text, source_file)
        elif self.slice_mode == "markdown":
            return self.slice_by_markdown(text, source_file)
        else:
            return self.slice_by_length(text, source_file)
    
    def _is_markdown(self, text: str) -> bool:
        """检测文本是否为 Markdown 格式"""
        md_patterns = [
            r'^#{1,6}\s',  # 标题
            r'^\*\s',      # 无序列表
            r'^\d+\.\s',   # 有序列表
            r'^```',       # 代码块
            r'\[.*\]\(.*\)',  # 链接
            r'\*\*.*\*\*',    # 加粗
        ]
        
        lines = text.split('\n')
        md_count = 0
        
        for line in lines[:50]:  # 检查前 50 行
            for pattern in md_patterns:
                if re.search(pattern, line):
                    md_count += 1
                    break
        
        # 如果超过 20% 的行符合 Markdown 特征，则认为是 Markdown
        return md_count / min(len(lines), 50) > 0.2 if lines else False
    
    # ========================
    # Markdown 结构化切片
    # ========================
    def slice_by_markdown(self, text: str, source_file: str = "unknown") -> List[dict]:
        """
        基于 Markdown 结构切片
        
        切片规则：
        1. 优先按一级标题（#）切分
        2. 如果段落过长，按二级标题（##）切分
        3. 单个段落不超过 max_chunk_size
        4. 避免在句子中间截断
        5. 合并过小的片段
        
        Args:
            text: Markdown 文本
            source_file: 来源文件名
            
        Returns:
            切片列表
        """
        # 预处理：规范化换行符
        text = text.replace('\r\n', '\n').replace('\r', '\n')
        
        # 解析文档结构
        sections = self._parse_markdown_structure(text)
        
        # 根据结构生成切片
        chunks = []
        chunk_id = 0
        current_section_title = ""
        
        for section in sections:
            level, title, content = section
            section_title = f"{'#' * level} {title}" if title else ""
            
            # 如果内容为空，跳过
            if not content.strip():
                continue
            
            # 检查内容长度
            if len(content) <= self.max_chunk_size:
                # 直接作为一个切片
                chunk_text = f"{section_title}\n\n{content}".strip()
                chunks.append({
                    "text": chunk_text,
                    "start_idx": 0,
                    "end_idx": len(chunk_text),
                    "index": chunk_id,
                    "metadata": {
                        "source": source_file,
                        "section_title": title,
                        "level": level
                    }
                })
                chunk_id += 1
            else:
                # 内容过长，需要进一步切分
                sub_chunks = self._split_long_content(
                    content, 
                    section_title, 
                    source_file,
                    chunk_id
                )
                chunks.extend(sub_chunks)
                chunk_id += len(sub_chunks)
        
        # 合并过小的片段
        chunks = self._merge_small_chunks(chunks)
        
        print(f"[TextSlicer] Markdown 切片完成，共生成 {len(chunks)} 个片段")
        return chunks
    
    def _parse_markdown_structure(self, text: str) -> List[tuple]:
        """
        解析 Markdown 文档结构
        
        Returns:
            [(level, title, content), ...]
        """
        sections = []
        lines = text.split('\n')
        
        current_level = 0
        current_title = ""
        current_content = []
        
        for line in lines:
            # 检测标题
            header_match = re.match(r'^(#{1,6})\s+(.+)$', line)
            
            if header_match:
                # 保存上一个 section
                if current_content or current_title:
                    sections.append((
                        current_level,
                        current_title,
                        '\n'.join(current_content).strip()
                    ))
                
                # 开始新的 section
                current_level = len(header_match.group(1))
                current_title = header_match.group(2).strip()
                current_content = []
            else:
                current_content.append(line)
        
        # 保存最后一个 section
        if current_content or current_title:
            sections.append((
                current_level,
                current_title,
                '\n'.join(current_content).strip()
            ))
        
        return sections
    
    def _split_long_content(
        self, 
        content: str, 
        section_title: str,
        source_file: str,
        start_id: int
    ) -> List[dict]:
        """
        将过长的内容进一步切分
        
        优先级：
        1. 按段落切分（空行分隔）
        2. 按列表块切分（连续的列表项）
        3. 按句子切分（句号、问号、感叹号）
        """
        chunks = []
        chunk_id = start_id
        
        # 按段落切分
        paragraphs = re.split(r'\n\s*\n', content)
        
        current_chunk = ""
        
        for para in paragraphs:
            para = para.strip()
            if not para:
                continue
            
            # 如果当前块 + 新段落 不超限，则合并
            if len(current_chunk) + len(para) + 2 <= self.max_chunk_size:
                current_chunk += "\n\n" + para if current_chunk else para
            else:
                # 保存当前块
                if current_chunk:
                    chunk_text = f"{section_title}\n\n{current_chunk}".strip()
                    chunks.append({
                        "text": chunk_text,
                        "start_idx": 0,
                        "end_idx": len(chunk_text),
                        "index": chunk_id,
                        "metadata": {
                            "source": source_file,
                            "section_title": section_title.replace('#', '').strip(),
                            "level": 0
                        }
                    })
                    chunk_id += 1
                
                # 如果单个段落就超限，按句子切分
                if len(para) > self.max_chunk_size:
                    sentence_chunks = self._split_by_sentences(
                        para, section_title, source_file, chunk_id
                    )
                    chunks.extend(sentence_chunks)
                    chunk_id += len(sentence_chunks)
                    current_chunk = ""
                else:
                    current_chunk = para
        
        # 保存最后一块
        if current_chunk:
            chunk_text = f"{section_title}\n\n{current_chunk}".strip()
            chunks.append({
                "text": chunk_text,
                "start_idx": 0,
                "end_idx": len(chunk_text),
                "index": chunk_id,
                "metadata": {
                    "source": source_file,
                    "section_title": section_title.replace('#', '').strip(),
                    "level": 0
                }
            })
        
        return chunks
    
    def _split_by_sentences(
        self, 
        text: str, 
        section_title: str,
        source_file: str,
        start_id: int
    ) -> List[dict]:
        """按句子切分超长段落"""
        # 使用正则识别句子边界
        sentences = re.split(r'([。！？\n])', text)
        
        # 重新组合句子和标点
        combined = []
        for i in range(0, len(sentences) - 1, 2):
            if i + 1 < len(sentences):
                combined.append(sentences[i] + sentences[i + 1])
            else:
                combined.append(sentences[i])
        
        chunks = []
        current_chunk = ""
        chunk_id = start_id
        
        for sentence in combined:
            if len(current_chunk) + len(sentence) <= self.max_chunk_size:
                current_chunk += sentence
            else:
                if current_chunk:
                    chunk_text = f"{section_title}\n\n{current_chunk}".strip()
                    chunks.append({
                        "text": chunk_text,
                        "start_idx": 0,
                        "end_idx": len(chunk_text),
                        "index": chunk_id,
                        "metadata": {
                            "source": source_file,
                            "section_title": section_title.replace('#', '').strip()
                        }
                    })
                    chunk_id += 1
                current_chunk = sentence
        
        if current_chunk:
            chunks.append({
                "text": f"{section_title}\n\n{current_chunk}".strip(),
                "start_idx": 0,
                "end_idx": len(current_chunk),
                "index": chunk_id,
                "metadata": {
                    "source": source_file,
                    "section_title": section_title.replace('#', '').strip()
                }
            })
        
        return chunks
    
    def _merge_small_chunks(self, chunks: List[dict], min_size: int = 100) -> List[dict]:
        """合并过小的片段（小于 min_size）"""
        if len(chunks) <= 1:
            return chunks
        
        merged = []
        i = 0
        
        while i < len(chunks):
            current = chunks[i]
            
            # 如果当前片段太小且还有下一个片段，尝试合并
            if (len(current['text']) < min_size and 
                i + 1 < len(chunks) and 
                len(current['text']) + len(chunks[i + 1]['text']) <= self.max_chunk_size):
                
                # 合并
                merged_chunk = {
                    "text": current['text'] + "\n\n" + chunks[i + 1]['text'],
                    "start_idx": current['start_idx'],
                    "end_idx": chunks[i + 1]['end_idx'],
                    "index": current['index'],
                    "metadata": current.get('metadata', {})
                }
                merged.append(merged_chunk)
                i += 2
            else:
                merged.append(current)
                i += 1
        
        # 重新编号
        for idx, chunk in enumerate(merged):
            chunk['index'] = idx
        
        return merged
    
    # ========================
    # 固定长度切片（保留原方法）
    # ========================
    def slice_by_length(self, text: str, source_file: str = "unknown") -> List[dict]:
        """
        使用固定长度的滑动窗口进行切片
        """
        text = self._clean_text(text)
        
        if len(text) <= self.chunk_size:
            return [{
                "text": text,
                "start_idx": 0,
                "end_idx": len(text),
                "index": 0,
                "metadata": {"source": source_file}
            }]
        
        chunks = []
        start = 0
        index = 0
        
        while start < len(text):
            end = min(start + self.chunk_size, len(text))
            
            # 尝试找到最佳切分点
            if end < len(text) and self.chunk_overlap > 0:
                cut_pos = self._find_best_cut_point(text, start, end)
                if cut_pos:
                    end = cut_pos
            
            chunk_text = text[start:end].strip()
            
            if chunk_text:
                chunks.append({
                    "text": chunk_text,
                    "start_idx": start,
                    "end_idx": end,
                    "index": index,
                    "metadata": {"source": source_file}
                })
                index += 1
            
            if end >= len(text):
                break
            start = end - self.chunk_overlap
        
        print(f"[TextSlicer] 固定长度切片完成，共生成 {len(chunks)} 个片段")
        return chunks
    
    def _clean_text(self, text: str) -> str:
        """清理文本"""
        text = re.sub(r'[ \t]+', ' ', text)
        text = re.sub(r'\n\s*\n', '\n\n', text)
        return text.strip()
    
    def _find_best_cut_point(self, text: str, start: int, end: int) -> Optional[int]:
        """寻找最佳切分点（优先在句子结束处切分）"""
        segment = text[start:end]
        
        # 查找句子结束标点
        for punct in ['。', '！', '？', '!', '?', '\n']:
            last_pos = segment.rfind(punct)
            if last_pos > len(segment) * 0.3:
                return start + last_pos + 1
        
        # 查找逗号
        for punct in ['，', ',']:
            last_pos = segment.rfind(punct)
            if last_pos > len(segment) * 0.5:
                return start + last_pos + 1
        
        return None