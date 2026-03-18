"""
师德教育智能问答系统 - Web 可视化界面
基于 Streamlit 构建
"""
import os
os.environ['HF_HUB_OFFLINE'] = '1'  # 强制使用本地缓存，不检查远程

import streamlit as st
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
from evaluator import Evaluator, load_test_data


# ========== 页面配置 ==========
st.set_page_config(
    page_title="基于向量知识库的师德教育智能问答系统",
    page_icon="🎓",
    layout="wide"
)

# ========== 全局状态管理 ==========
if 'rag_engine' not in st.session_state:
    st.session_state.rag_engine = None
if 'knowledge_base' not in st.session_state:
    st.session_state.knowledge_base = None
if 'initialized' not in st.session_state:
    st.session_state.initialized = False


# ========== 初始化函数 ==========
def init_system():
    """初始化 RAG 系统组件"""
    with st.spinner("正在加载系统组件..."):
        try:
            # 1. 初始化向量知识库
            kb = KnowledgeBase(
                store_path=str(VECTOR_STORE_PATH),
                embedding_model=EMBEDDING_MODEL
            )
            
            # 2. 初始化 LLM (优先使用侧边栏配置，否则用 config.py 默认值)
            api_config = st.session_state.get('api_config', {})
            mode = api_config.get('mode', LLM_MODE)
            
            if mode == "api":
                api_key = api_config.get('api_key', API_KEY)
                if not api_key or api_key == "your-api-key-here":
                    raise ValueError("请先在左侧配置 API Key")
                base_url = api_config.get('base_url', API_BASE_URL)
                llm = ModelLoader(
                    mode="api",
                    base_url=base_url,
                    api_key=api_key,
                    model_name=api_config.get('model_name', API_LLM_MODEL)
                )
            else:
                base_url = api_config.get('base_url', OLLAMA_BASE_URL)
                llm = ModelLoader(
                    mode="ollama",
                    base_url=base_url,
                    model_name=api_config.get('model_name', OLLAMA_LLM_MODEL)
                )
            
            # 3. 初始化 RAG 引擎
            rag = RAGEngine(kb=kb, llm=llm, top_k=TOP_K)
            
            return kb, rag
        except Exception as e:
            st.error(f"初始化失败: {str(e)}")
            return None, None


def initialize():
    """初始化主函数"""
    if not st.session_state.initialized:
        kb, rag = init_system()
        if kb and rag:
            st.session_state.knowledge_base = kb
            st.session_state.rag_engine = rag
            st.session_state.initialized = True
            st.success("✅ 系统初始化完成!")
            return True
        else:
            return False
    return True


# ========== 侧边栏配置 ==========
with st.sidebar:
    st.title("🎓 基于向量知识库的师德教育智能问答系统")
    st.markdown("---")
    
    # API 配置（如果使用 API 模式）
    with st.expander("🔑 API 配置", expanded=True):
        llm_mode_input = st.selectbox(
            "运行模式",
            options=["api", "ollama"],
            index=0 if LLM_MODE == "api" else 1,
            help="选择使用本地 Ollama 还是远程 API"
        )
        
        if llm_mode_input == "api":
            api_base_url_input = st.text_input(
                "API Base URL",
                value=API_BASE_URL,
                help="API 服务地址，如需更换平台请修改此项"
            )
            api_key_input = st.text_input(
                "API Key",
                type="password",
                value=API_KEY if API_KEY != "your-api-key-here" else "",
                help="输入你的 API Key（不会保存到代码中）"
            )
            api_model_input = st.selectbox(
                "API 模型",
                options=["qwen-plus", "qwen-turbo", "qwen-max", "qwen-long"],
                index=0,
                help="选择通义千问模型"
            )
            # 保存到 session state
            st.session_state.api_config = {
                "mode": "api",
                "base_url": api_base_url_input,
                "api_key": api_key_input,
                "model_name": api_model_input
            }
        else:
            ollama_url_input = st.text_input(
                "Ollama 地址",
                value=OLLAMA_BASE_URL,
                help="Ollama 服务地址"
            )
            ollama_model = st.selectbox(
                "Ollama 模型",
                options=["qwen2.5:0.5b", "qwen2.5:1.5b", "qwen2.5:3b", "qwen2.5:7b"],
                index=0
            )
            st.session_state.api_config = {
                "mode": "ollama",
                "base_url": ollama_url_input,
                "model_name": ollama_model
            }
        
        if st.button("保存配置"):
            st.success("✅ 配置已保存，需要重启系统生效")
    
    st.markdown("---")
    
    # 系统状态
    st.subheader("系统状态")
    
    if st.button("🔄 重新初始化系统"):
        st.session_state.initialized = False
        st.session_state.rag_engine = None
        st.session_state.knowledge_base = None
        st.rerun()
    
    if st.session_state.initialized:
        st.success("✅ 系统运行中")
        
        # 显示知识库统计
        kb_stats = st.session_state.knowledge_base.get_stats()
        st.info(f"📚 文档数: {kb_stats['total_documents']}")
    else:
        st.warning("⚠️ 系统未初始化")
        if st.button("启动系统"):
            if initialize():
                st.rerun()
    
    st.markdown("---")
    
    # 模式信息
    st.subheader("配置信息")
    st.text(f"模式: {LLM_MODE}")
    st.text(f"模型: {OLLAMA_LLM_MODEL}")
    st.text(f"召回数: {TOP_K}")


# ========== 主界面 ==========
st.title("🎓 基于向量知识库的师德教育智能问答系统")

# 检查是否初始化
if not st.session_state.initialized:
    st.info("请先点击左侧「启动系统」按钮")
    st.stop()

# 获取 RAG 引擎
rag = st.session_state.rag_engine
kb = st.session_state.knowledge_base

# ========== 功能选项卡 ==========
tab1, tab2, tab3 = st.tabs(["💬 单问问答", "📊 批量评测", "📚 知识库管理"])

# ====== Tab1: 单问问答 ======
with tab1:
    st.header("💬 单轮问答")
    
    # 问题输入
    question = st.text_area(
        "请输入问题:",
        height=100,
        placeholder="例如: 什么是新时代教师的师德师风要求?"
    )
    
    col1, col2 = st.columns([1, 4])
    with col1:
        submit_btn = st.button("🔍 提问", type="primary", use_container_width=True)
    with col2:
        clear_btn = st.button("🗑️ 清空", use_container_width=True)
    
    if clear_btn:
        st.session_state.question = ""
        st.rerun()
    
    if question:
        st.session_state.question = question
    
    if st.session_state.get('question') and submit_btn:
        with st.spinner("思考中..."):
            result = rag.query(st.session_state.question)
        
        # 显示结果
        st.subheader("回答:")
        st.write(result['answer'])
        
        # 显示参考文档
        if result['retrieved_docs']:
            with st.expander(f"📚 参考了 {len(result['retrieved_docs'])} 个文档", expanded=False):
                for i, doc in enumerate(result['retrieved_docs'], 1):
                    st.markdown(f"**参考 {i}** (相似度: {doc['score']:.3f})")
                    st.write(doc['text'][:300] + "..." if len(doc['text']) > 300 else doc['text'])
                    st.divider()

# ====== Tab2: 批量评测 ======
with tab2:
    st.header("批量评测")
    
    # 测试文件上传
    uploaded_file = st.file_uploader(
        "上传测试数据 (JSON 格式)",
        type=['json'],
        help="JSON 格式: [{'question': '问题 1', 'expected_answer': '参考答案 1'}, ...]"
    )
    
    if uploaded_file:
        try:
            import json
            
            # 尝试多种编码读取文件
            content = None
            encodings = ['utf-8', 'utf-8-sig', 'gbk', 'gb2312', 'gb18030', 'latin1']
            
            raw_bytes = uploaded_file.read()
            
            for encoding in encodings:
                try:
                    content = raw_bytes.decode(encoding)
                    st.info(f"检测到文件编码：{encoding}")
                    break
                except (UnicodeDecodeError, LookupError):
                    continue
            
            if content is None:
                st.error("无法识别文件编码，请将文件转换为 UTF-8 格式后重试")
            else:
                test_data = json.loads(content)
                
                # 处理不同的 JSON 格式
                if isinstance(test_data, dict):
                    # 如果是字典，尝试提取 questions 列表
                    if 'questions' in test_data:
                        test_data = test_data['questions']
                    elif 'data' in test_data:
                        test_data = test_data['data']
                    else:
                        st.error("JSON 格式不正确，需要包含 'questions' 列表")
                        test_data = None
                
                if test_data and isinstance(test_data, list):
                    st.success(f"成功加载 {len(test_data)} 条测试数据")
                    
                    # 预览数据
                    with st.expander("预览测试数据", expanded=False):
                        for i, item in enumerate(test_data[:3], 1):
                            st.write(f"**{i}.** {item.get('question', 'N/A')[:50]}...")
                        if len(test_data) > 3:
                            st.write(f"... 共 {len(test_data)} 条")
                
                if st.button("开始评测", type="primary"):
                    with st.spinner("评测进行中..."):
                        evaluator = Evaluator(rag)
                        metrics = evaluator.evaluate(test_data)
                    
                    # 显示结果
                    st.subheader("评测报告")
                    
                    col1, col2, col3 = st.columns(3)
                    col1.metric("总测试数", metrics['total'])
                    col2.metric("成功率", f"{metrics['success_rate']}%")
                    col3.metric("检索率", f"{metrics['retrieval_rate']}%")
                    
                    col4, col5 = st.columns(2)
                    col4.metric("平均回答长度", f"{metrics['answer_length_avg']} 字")
                    
                    # 详细结果
                    with st.expander("查看详细结果"):
                        for i, record in enumerate(metrics['detail_results'], 1):
                            st.markdown(f"**测试 {i}:** {record['question']}")
                            st.write("**生成答案:** ", record['generated_answer'][:300] + "..." if len(record['generated_answer']) > 300 else record['generated_answer'])
                            if record.get('expected_answer'):
                                st.write("**参考答案:** ", record['expected_answer'][:200])
                            st.divider()
                    
                    # 导出结果
                    import tempfile
                    import os
                    temp_file = tempfile.NamedTemporaryFile(mode='w', suffix='.json', delete=False, encoding='utf-8')
                    json.dump(metrics, temp_file, ensure_ascii=False, indent=2)
                    temp_file.close()
                    
                    with open(temp_file.name, 'r', encoding='utf-8') as f:
                        st.download_button(
                            label="下载评测报告 (JSON)",
                            data=f.read(),
                            file_name="evaluation_report.json",
                            mime="application/json"
                        )
                    os.unlink(temp_file.name)
                    
        except json.JSONDecodeError as e:
            st.error(f"JSON 格式错误: {str(e)}")
            st.info("请检查文件格式是否正确，确保是有效的 JSON 文件")
        except Exception as e:
            st.error(f"处理文件失败: {str(e)}")
    else:
        st.info("请上传测试数据文件")
        
        # 显示示例格式
        with st.expander("查看 JSON 格式示例"):
            st.code("""[
    {
        "question": "什么是师德?",
        "expected_answer": "师德是教师职业道德的简称..."
    },
    {
        "question": "新时代教师应具备哪些素养?",
        "expected_answer": "新时代教师应具备四大素养..."
    }
]""", language="json")

# ====== Tab3: 知识库管理 ======
with tab3:
    st.header("知识库管理")
    
    # 知识库状态概览
    stats = kb.get_stats()
    col_stat1, col_stat2, col_stat3 = st.columns(3)
    with col_stat1:
        st.metric("文档总数", stats['total_documents'])
    with col_stat2:
        st.metric("嵌入模型", "MiniLM-L12-v2")
    with col_stat3:
        if st.button("清空知识库", type="secondary"):
            kb.clear()
            st.success("知识库已清空！")
            st.rerun()
    
    st.markdown("---")
    
    # 功能区
    tab3_1, tab3_2, tab3_3 = st.tabs(["导入文档", "上传文件", "预览知识库"])
    
    # --- 导入文档（文本输入）---
    with tab3_1:
        st.subheader("粘贴文本导入")
        
        # 切片设置
        col_set1, col_set2, col_set3 = st.columns(3)
        with col_set1:
            slice_mode = st.selectbox(
                "切片方式",
                options=["markdown", "fixed", "auto"],
                index=0,
                help="markdown: 按 Markdown 结构切片\nfixed: 固定长度切片\nauto: 自动检测格式"
            )
        with col_set2:
            chunk_size = st.number_input(
                "目标切片大小",
                min_value=200,
                max_value=2000,
                value=500,
                step=100,
                help="每个切片的目标字符数"
            )
        with col_set3:
            max_chunk_size = st.number_input(
                "最大切片大小",
                min_value=500,
                max_value=3000,
                value=1000,
                step=100,
                help="单个切片的最大字符数限制"
            )
        
        docs_input = st.text_area(
            "粘贴师德教育相关文本内容：",
            height=250,
            placeholder="在此粘贴师德教育相关的文档内容...\n\n例如：\n师德是教师职业道德的简称，是教师在教育教学活动中应当遵循的道德规范和行为准则..."
        )
        
        col_btn1, col_btn2 = st.columns([1, 4])
        with col_btn1:
            if st.button("添加到知识库", type="primary"):
                if docs_input.strip():
                    with st.spinner("正在处理文档..."):
                        # 使用选择的切片方式
                        slicer = TextSlicer(
                            chunk_size=chunk_size,
                            max_chunk_size=max_chunk_size,
                            slice_mode=slice_mode
                        )
                        chunks = slicer.slice(docs_input)
                        
                        # 格式化文档
                        documents = [
                            {
                                "id": f"doc_{i}", 
                                "text": chunk['text'],
                                "metadata": chunk.get('metadata', {"source": "手动输入"})
                            }
                            for i, chunk in enumerate(chunks)
                        ]
                        
                        added = kb.add_documents(documents)
                        if added > 0:
                            st.success(f"成功添加 {added} 个片段到知识库！")
                            st.rerun()
                        else:
                            st.warning("添加失败，请检查文档内容")
                else:
                    st.warning("请先输入文本内容")
        
        with col_btn2:
            st.info(f"当前切片模式：**{slice_mode}** - {'按 Markdown 标题/段落结构智能切片' if slice_mode == 'markdown' else '固定长度切片' if slice_mode == 'fixed' else '自动识别格式'}")
    
    # --- 上传文件 ---
    with tab3_2:
        st.subheader("上传文档文件")
        
        # 切片设置
        col_set1, col_set2, col_set3 = st.columns(3)
        with col_set1:
            file_slice_mode = st.selectbox(
                "切片方式",
                options=["markdown", "fixed", "auto"],
                index=0,
                key="file_slice_mode",
                help="markdown: 按 Markdown 结构切片\nfixed: 固定长度切片\nauto: 自动检测格式"
            )
        with col_set2:
            file_chunk_size = st.number_input(
                "目标切片大小",
                min_value=200,
                max_value=2000,
                value=500,
                step=100,
                key="file_chunk_size"
            )
        with col_set3:
            file_max_chunk = st.number_input(
                "最大切片大小",
                min_value=500,
                max_value=3000,
                value=1000,
                step=100,
                key="file_max_chunk"
            )
        
        uploaded_files = st.file_uploader(
            "支持格式：TXT, MD, JSON",
            type=['txt', 'md', 'json'],
            accept_multiple_files=True,
            help="可以一次上传多个文件"
        )
        
        if uploaded_files:
            st.write(f"已选择 {len(uploaded_files)} 个文件：")
            for f in uploaded_files:
                st.write(f"- {f.name}")
            
            if st.button("导入文件", type="primary"):
                with st.spinner("正在处理文件..."):
                    total_added = 0
                    slicer = TextSlicer(
                        chunk_size=file_chunk_size,
                        max_chunk_size=file_max_chunk,
                        slice_mode=file_slice_mode
                    )
                    
                    for uploaded_file in uploaded_files:
                        try:
                            # 读取文件内容（支持多种编码）
                            raw_bytes = uploaded_file.read()
                            content = None
                            encodings = ['utf-8', 'utf-8-sig', 'gbk', 'gb2312', 'gb18030', 'latin1']
                            
                            for encoding in encodings:
                                try:
                                    content = raw_bytes.decode(encoding)
                                    break
                                except (UnicodeDecodeError, LookupError):
                                    continue
                            
                            if content is None:
                                st.warning(f"无法识别文件 {uploaded_file.name} 的编码，已跳过")
                                continue
                            
                            # 根据文件类型处理
                            if uploaded_file.name.endswith('.json'):
                                import json
                                data = json.loads(content)
                                # 如果是问答对格式
                                if isinstance(data, list):
                                    texts = []
                                    for item in data:
                                        if 'question' in item and 'expected_answer' in item:
                                            text = f"问：{item['question']}\n答：{item['expected_answer']}"
                                            texts.append(text)
                                        elif 'text' in item:
                                            texts.append(item['text'])
                                    content = "\n\n".join(texts)
                            
                            # 使用智能切片
                            chunks = slicer.slice(content, source_file=uploaded_file.name)
                            
                            documents = [
                                {
                                    "id": f"{uploaded_file.name}_chunk_{i}", 
                                    "text": chunk['text'],
                                    "metadata": chunk.get('metadata', {"source": uploaded_file.name})
                                }
                                for i, chunk in enumerate(chunks)
                            ]
                            
                            added = kb.add_documents(documents)
                            total_added += added
                            
                        except Exception as e:
                            st.error(f"处理文件 {uploaded_file.name} 失败：{str(e)}")
                    
                    if total_added > 0:
                        st.success(f"成功导入 {total_added} 个片段！")
                        st.rerun()
                    else:
                        st.warning("没有成功导入任何内容")
    
    # --- 预览知识库 ---
    with tab3_3:
        st.subheader("知识库内容预览")
        
        if stats['total_documents'] > 0:
            # 分页控制
            page_size = 10
            current_page = st.number_input("页码", min_value=1, value=1, step=1)
            
            # 获取所有文档
            all_docs = kb.collection.get(
                limit=page_size,
                offset=(current_page - 1) * page_size,
                include=['documents', 'metadatas']
            )
            
            total_pages = (stats['total_documents'] + page_size - 1) // page_size
            st.write(f"共 {stats['total_documents']} 个片段，第 {current_page}/{total_pages} 页")
            
            # 显示文档列表
            if all_docs['ids']:
                for i, (doc_id, text, metadata) in enumerate(zip(
                    all_docs['ids'],
                    all_docs['documents'],
                    all_docs['metadatas']
                ), 1):
                    with st.expander(f"[{i}] {doc_id[:30]}...", expanded=False):
                        st.write(f"**来源：** {metadata.get('source', '未知') if metadata else '未知'}")
                        st.write(f"**内容预览：**")
                        st.text(text[:500] + "..." if len(text) > 500 else text)
            
            # 导出功能
            st.markdown("---")
            if st.button("导出知识库为 JSON"):
                import tempfile
                import os
                temp_dir = tempfile.gettempdir()
                export_path = os.path.join(temp_dir, "knowledge_base_export.json")
                kb.export_to_json(export_path)
                with open(export_path, 'r', encoding='utf-8') as f:
                    st.download_button(
                        label="下载 JSON 文件",
                        data=f.read(),
                        file_name="knowledge_base.json",
                        mime="application/json"
                    )
        else:
            st.info("知识库为空，请先导入文档")

# ========== 页脚 ==========
st.markdown("---")
st.markdown(
    """
    <div style='text-align: center; color: #666;'>
    师德教育智能问答系统 | 基于 ChromaDB + 向量检索
    </div>
    """,
    unsafe_allow_html=True
)


if __name__ == "__main__":
    # 自动尝试初始化
    if not st.session_state.initialized:
        initialize()
