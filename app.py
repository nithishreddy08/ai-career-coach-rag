from __future__ import annotations

import os
import tempfile

import streamlit as st

from src.file_utils import read_uploaded_file
from src.rag_engine import (
    build_vectorstore,
    compute_match_score,
    create_documents,
    split_documents,
    stream_career_coach,
    stream_complete_report,
)

# Make Streamlit Cloud secrets available through environment variables.
try:
    if "GROQ_API_KEY" in st.secrets:
        os.environ.setdefault("GROQ_API_KEY", str(st.secrets["GROQ_API_KEY"]))
except Exception:
    pass

st.set_page_config(
    page_title="AI Career Coach - RAG Project",
    page_icon="🎯",
    layout="wide",
)

st.markdown(
    """
    <style>
    .main-title {font-size: 42px; font-weight: 800; margin-bottom: 0px;}
    .subtitle {font-size: 18px; color: #666; margin-bottom: 25px;}
    .stage-box {padding: 14px; border-radius: 12px; background: #f7f7f7; border: 1px solid #e8e8e8; margin-bottom: 10px;}
    .success-box {padding: 12px; border-radius: 10px; background: #eaffea; border: 1px solid #8de28d;}
    </style>
    """,
    unsafe_allow_html=True,
)

st.markdown('<div class="main-title">🎯 AI Career Coach using Traditional RAG</div>', unsafe_allow_html=True)
st.markdown(
    '<div class="subtitle">Resume + Job Description → RAG Pipeline → Skill Gap Analysis, Resume Suggestions & Interview Prep</div>',
    unsafe_allow_html=True,
)

QUICK_QUESTIONS = [
    "How well does this resume match the job description?",
    "What are the missing skills for this role?",
    "How can I improve this resume?",
    "Suggest 3 projects to become suitable for this role.",
    "Generate interview questions based on the skill gaps.",
]

with st.sidebar:
    st.header("⚙️ RAG Settings")
    chunk_size = st.slider("Chunk size", 300, 1500, 800, 100)
    chunk_overlap = st.slider("Chunk overlap", 0, 400, 150, 50)
    st.divider()
    st.markdown("### 🔑 Configuration")
    if (os.getenv("GROQ_API_KEY") or "").strip():
        st.success("Groq API key detected")
    else:
        st.warning("GROQ_API_KEY not set. Add it to `.env` (local) or Streamlit secrets (cloud) to get answers.")
    st.caption("LLM: openai/gpt-oss-20b on Groq (temperature 0.2)")
    st.caption("Embeddings: all-MiniLM-L6-v2")
    st.divider()
    st.markdown("### RAG Stages")
    st.markdown("1. Load Resume & JD")
    st.markdown("2. Split into Chunks")
    st.markdown("3. Convert to Embeddings")
    st.markdown("4. Store in ChromaDB")
    st.markdown("5. Retrieve Relevant Context")
    st.markdown("6. Generate Career Advice")

col1, col2 = st.columns(2)

with col1:
    st.subheader("📄 Upload Resume")
    resume_file = st.file_uploader("Upload resume (.txt, .pdf, .docx)", type=["txt", "pdf", "docx"], key="resume")
    resume_text_input = st.text_area("Or paste resume text", height=220, key="resume_text")

with col2:
    st.subheader("💼 Upload Job Description")
    jd_file = st.file_uploader("Upload JD (.txt, .pdf, .docx)", type=["txt", "pdf", "docx"], key="jd")
    jd_text_input = st.text_area("Or paste job description", height=220, key="jd_text")


def _extract_text(uploaded_file, fallback_text: str, label: str) -> str:
    if uploaded_file is None:
        return fallback_text
    try:
        text = read_uploaded_file(uploaded_file)
        if not text.strip():
            st.warning(f"No readable text could be extracted from the uploaded {label}. Try pasting the text instead.")
        return text
    except Exception as exc:  # noqa: BLE001 - show a friendly message to the user
        st.error(f"Could not read the {label} file: {exc}")
        return ""


resume_text = _extract_text(resume_file, resume_text_input, "resume")
jd_text = _extract_text(jd_file, jd_text_input, "job description")

st.divider()

if st.button("🚀 Build Career Coach RAG Index", type="primary"):
    if not resume_text.strip() or not jd_text.strip():
        st.error("Please upload or paste both Resume and Job Description.")
    else:
        try:
            with st.spinner("Running RAG stages: loading → chunking → embeddings → vector database..."):
                docs = create_documents(resume_text, jd_text)
                chunks = split_documents(docs, chunk_size=chunk_size, chunk_overlap=chunk_overlap)
                if "db_dir" not in st.session_state:
                    st.session_state.db_dir = tempfile.mkdtemp(prefix="career_coach_chroma_")
                vectorstore = build_vectorstore(chunks, persist_directory=st.session_state.db_dir)
                ats_score = compute_match_score(resume_text, jd_text)

            st.session_state.vectorstore = vectorstore
            st.session_state.chunks = chunks
            st.session_state.ats_score = ats_score
            # Reset previous results whenever the index is rebuilt.
            for key in ("last_answer", "last_sources", "last_question", "last_report", "report_sources"):
                st.session_state.pop(key, None)

            st.success("RAG index created successfully!")
        except Exception as exc:  # noqa: BLE001
            st.session_state.vectorstore = None
            st.error(f"Could not build the RAG index: {exc}")

if st.session_state.get("vectorstore") is not None:
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Documents", "2")
    c2.metric("Chunks", len(st.session_state.chunks))
    c3.metric("Vector DB", "ChromaDB")
    c4.metric("Indicative Match Score", f"{st.session_state.ats_score}/100")
    st.caption(
        "The match score is an indicative ATS-style score based on the semantic similarity "
        "(cosine similarity of embeddings) between your resume and the job description."
    )

    st.markdown("### ✅ Ask Career Questions")

    selected = st.selectbox("Choose a question", QUICK_QUESTIONS)
    custom_question = st.text_input("Or ask your own question")
    final_question = custom_question.strip() if custom_question.strip() else selected

    ask_clicked = st.button("🤖 Get Career Coach Answer")

    if ask_clicked:
        try:
            stream, sources = stream_career_coach(st.session_state.vectorstore, final_question)
            with st.spinner("Retrieving context and generating answer..."):
                answer = st.write_stream(stream)
            st.session_state.last_answer = answer
            st.session_state.last_sources = sources
            st.session_state.last_question = final_question
        except Exception as exc:  # noqa: BLE001
            st.error(f"Could not generate the career coach answer: {exc}")

    if st.session_state.get("last_answer"):
        if not ask_clicked:
            st.markdown("## 🎯 Career Coach Response")
            st.caption(f"Question: {st.session_state.get('last_question', '')}")
            st.markdown(st.session_state.last_answer)
        if st.session_state.get("last_sources"):
            with st.expander("🔍 Retrieved Context Used by RAG"):
                for i, doc in enumerate(st.session_state.last_sources, 1):
                    st.markdown(f"#### Source Chunk {i}")
                    st.caption(str(doc.metadata))
                    st.write(doc.page_content[:1200])

    st.divider()

    report_clicked = st.button("📊 Generate Complete Career Report")
    if report_clicked:
        try:
            stream, sources = stream_complete_report(
                st.session_state.vectorstore, st.session_state.ats_score
            )
            with st.spinner("Generating complete RAG-based career report..."):
                report = st.write_stream(stream)
            st.session_state.last_report = report
            st.session_state.report_sources = sources
        except Exception as exc:  # noqa: BLE001
            st.error(f"Could not generate the career report: {exc}")

    if st.session_state.get("last_report"):
        if not report_clicked:
            st.markdown("## 📊 Complete Career Report")
            st.markdown(st.session_state.last_report)
        st.download_button(
            "⬇️ Download Career Report (Markdown)",
            data=st.session_state.last_report,
            file_name="career_coach_report.md",
            mime="text/markdown",
        )
        if st.session_state.get("report_sources"):
            with st.expander("🔍 Sources Used for the Report"):
                for i, doc in enumerate(st.session_state.report_sources, 1):
                    st.markdown(f"#### Source Chunk {i}")
                    st.caption(str(doc.metadata))
                    st.write(doc.page_content[:1200])

else:
    st.info("Upload/paste Resume and Job Description, then click 'Build Career Coach RAG Index'.")

st.divider()
st.markdown("### 🧠 How this Traditional RAG Project Works")
st.markdown(
    """
1. **Load documents:** Resume and Job Description are converted into LangChain `Document` objects.  
2. **Chunking:** Large text is split using `RecursiveCharacterTextSplitter`.  
3. **Embeddings:** Each chunk is converted into a numerical vector using HuggingFace embeddings.  
4. **Vector Database:** Chunks and embeddings are stored inside ChromaDB.  
5. **Query Embedding:** User question is also converted into an embedding.  
6. **Similarity Search:** ChromaDB finds the most relevant resume/JD chunks.  
7. **LLM Generation:** Groq-hosted model generates the final career guidance using only retrieved context.  
"""
)
