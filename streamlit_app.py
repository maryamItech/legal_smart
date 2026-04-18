"""
Streamlit ChatGPT-style interface for the Arabic Legal RAG system.
Features: Chat history, Pipeline trace, Query refiner, Legal sources display, RTL support.
Run: streamlit run legal_rag/streamlit_app.py (from project root)
     or: cd legal_rag && streamlit run streamlit_app.py
"""

import streamlit as st
from pathlib import Path

from config import TOP_K_RERANK
from rag_pipeline import RAGPipeline, refine_query, create_rag_pipeline
from ingest import load_bm25_index
from retriever import HybridRetriever
from reranker import LegalReranker
from embeddings import ArabicEmbedder
from bm25_search import BM25Index


def apply_rtl_styles():
    """Apply RTL and Arabic-friendly styles."""
    st.markdown("""
    <style>
    /* RTL support */
    [data-testid="stAppViewContainer"] {
        direction: rtl;
        text-align: right;
    }
    [data-testid="stChatMessage"] {
        direction: rtl;
        text-align: right;
    }
    .stChatInput {
        direction: rtl;
    }
    /* Arabic font */
    html, body, [class*="css"] {
        font-family: 'Segoe UI', 'Arial', 'Tahoma', sans-serif;
    }
    /* Header styling */
    .main-header {
        text-align: center;
        padding: 1rem 0;
        border-bottom: 1px solid #e0e0e0;
        margin-bottom: 1rem;
    }
    .legal-icon {
        font-size: 2rem;
    }
    </style>
    """, unsafe_allow_html=True)


def create_pipeline():
    """Create RAG pipeline with persisted BM25 index."""
    embedder = ArabicEmbedder()
    bm25 = BM25Index()
    load_bm25_index(bm25)
    retriever = HybridRetriever(embedder, bm25)
    reranker = LegalReranker()
    return RAGPipeline(retriever, reranker)


@st.cache_resource
def get_pipeline():
    """Cached pipeline instance."""
    return create_pipeline()


def format_citations(citations: list[int]) -> str:
    """Format citations as (المادة N) for display."""
    return "، ".join(f"(المادة {n})" for n in sorted(citations))


def render_legal_sources(articles: list[dict], top_k: int = TOP_K_RERANK):
    if not articles:
        return
    display = articles[:top_k]
    with st.expander("📚 المواد القانونية المسترجعة", expanded=True):
        for i, art in enumerate(display, start=1):
            meta = art.get("metadata", {})
            article_num = meta.get("article_number", "?")
            law_name = meta.get("law_name_ar") or meta.get("law") or "قانون سوري"
            source_file = meta.get("source_file")
            st.markdown(f"### 📜 المادة {article_num} — {law_name}")
            if source_file:
                st.caption(f"المصدر: {source_file}")

            text = art.get("text", "")
            preview = text[:500] + "..." if len(text) > 500 else text
            st.write(preview)
            st.divider()


def main():
    st.set_page_config(
        page_title="المستشار القانوني الذكي",
        page_icon="⚖️",
        layout="centered",
        initial_sidebar_state="collapsed",
    )
    apply_rtl_styles()

    st.markdown("""
    <div class="main-header">
        <h1 class="legal-icon">⚖️ المستشار القانوني الذكي</h1>
        <p style="color: #666;">اسأل عن القانون السوري</p>
    </div>
    """, unsafe_allow_html=True)

    if "messages" not in st.session_state:
        st.session_state.messages = []

    # Sidebar: clear chat
    with st.sidebar:
        st.markdown("### ⚙️ الإعدادات")
        if st.button("🗑️ مسح سجل المحادثة", use_container_width=True):
            st.session_state.messages = []
            st.rerun()

    # Chat history: render previous messages
    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            if msg["role"] == "assistant":
                if msg.get("refined_question") and msg["refined_question"] != msg.get("original_question", ""):
                    st.caption(f"السؤال المُصحَّح: {msg['refined_question']}")
                if msg.get("relevant_articles"):
                    render_legal_sources(msg["relevant_articles"])
                if msg.get("citations"):
                    st.markdown(f"**الاستشهادات:** {format_citations(msg['citations'])}")

    bm25_path = Path(__file__).resolve().parent / "bm25_index.pkl"
    if not bm25_path.exists():
        st.error(
            "يرجى تشغيل السكربت ingest.py أولاً لوضع البيانات في قاعدة المعرفة.\n"
            "Run: cd legal_rag && python ingest.py"
        )
        st.stop()

    if prompt := st.chat_input("اطرح سؤالك هنا..."):
        st.session_state.messages.append({"role": "user", "content": prompt})

        with st.chat_message("user"):
            st.markdown(prompt)

        with st.chat_message("assistant"):
            refined_question = prompt
            candidates = []
            relevant = []
            citations = []
            answer = ""
            try:
                pipeline = get_pipeline()

                # Pipeline Trace with st.status
                with st.status("جاري معالجة سؤالك...", expanded=True) as status:
                    # Step 1: Query refinement
                    step1 = st.container()
                    with step1:
                        st.markdown("**1️⃣ تصحيح السؤال لغوياً وقانونياً...**")
                    status.update(label="يتم الآن تصحيح السؤال لغوياً وقانونياً...", state="running")
                    refined_question = refine_query(prompt)
                    with step1:
                        if refined_question != prompt:
                            st.success(f"السؤال المُصحَّح: {refined_question}")
                        else:
                            st.info("السؤال الأصلي واضح ولا يحتاج تصحيح.")
                    status.update(label="تم تصحيح السؤال ✓", state="complete")

                    # Step 2: Hybrid search
                    step2 = st.container()
                    with step2:
                        st.markdown("**2️⃣ البحث في قاعدة البيانات الهجينة (Vector + BM25)...**")
                    status.update(label="يتم البحث في قاعدة البيانات الهجينة (Vector + BM25)...", state="running")
                    candidates = pipeline.step_retrieve(refined_question)
                    with step2:
                        st.success(f"تم استرجاع {len(candidates)} مادة مرشحة.")
                        st.markdown("### 🔍 المواد المسترجعة قبل إعادة الترتيب")
                        for i, c in enumerate(candidates[:5]):
                            meta = c.get("metadata", {})
                            st.write(f"📄 مادة {meta.get('article_number')}")
                    status.update(label="تم البحث ✓", state="complete")

                    # Step 3: Rerank
                    step3 = st.container()
                    with step3:
                        st.markdown("**3️⃣ إعادة ترتيب النتائج باستخدام Cross-Encoder...**")
                    status.update(label="يتم إعادة ترتيب النتائج باستخدام Cross-Encoder...", state="running")
                    relevant = pipeline.step_rerank(refined_question, candidates)
                    with step3:
                        st.success(f"تم اختيار أفضل {len(relevant)} مواد (Top-{TOP_K_RERANK}).")
                        st.markdown("### ⭐ المواد بعد إعادة الترتيب (Top Results)")
                        for i, c in enumerate(relevant):
                            meta = c.get("metadata", {})
                            st.write(f"🏆 مادة {meta.get('article_number')}")
                    status.update(label="تم إعادة الترتيب ✓", state="complete")

                    # Step 4: Generate answer
                    step4 = st.container()
                    with step4:
                        st.markdown("**4️⃣ توليد الإجابة...**")
                    status.update(label="جاري توليد الإجابة...", state="running")
                    answer, citations = pipeline.step_generate(refined_question, relevant)
                    with step4:
                        st.success("تم.")
                    status.update(label="اكتملت المعالجة ✓", state="complete", expanded=False)

            except Exception as e:
                answer = f"حدث خطأ: {str(e)}"
                candidates = []
                relevant = []
                citations = []

            st.markdown("**الإجابة:**")
            st.markdown(answer)
            if citations:
                st.markdown(f"**الاستشهادات:** {format_citations(citations)}")

            render_legal_sources(relevant)

            st.session_state.messages.append({
                "role": "assistant",
                "content": answer,
                "original_question": prompt,
                "refined_question": refined_question,
                "retrieved_articles": candidates,
                "relevant_articles": relevant,
                "citations": citations,
            })


if __name__ == "__main__":
    main()
