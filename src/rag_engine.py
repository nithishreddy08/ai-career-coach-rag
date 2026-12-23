"""Core RAG pipeline for the AI Career Coach application.

Stages covered:
    1. Document creation (resume + job description)
    2. Text chunking (RecursiveCharacterTextSplitter)
    3. Embedding generation (HuggingFace MiniLM)
    4. Vector storage (ChromaDB)
    5. Similarity-based context retrieval
    6. Context-grounded LLM generation (Groq-hosted GPT-OSS 20B)
"""

from __future__ import annotations

import math
import os
import shutil
from functools import lru_cache
from pathlib import Path
from typing import Iterator, List, Tuple

from dotenv import load_dotenv
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_groq import ChatGroq
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

load_dotenv()

DEFAULT_DB_DIR = "career_coach_chroma_db"
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
DEFAULT_MODEL = "openai/gpt-oss-20b"
DEFAULT_TEMPERATURE = 0.2
DEFAULT_MAX_TOKENS = 2000
DEFAULT_REASONING_EFFORT = "low"
COLLECTION_NAME = "career_coach_rag"
DEFAULT_CHUNK_SIZE = 800
DEFAULT_CHUNK_OVERLAP = 150
DEFAULT_TOP_K = 6


# ---------------------------------------------------------------------------
# Shared components
# ---------------------------------------------------------------------------
def get_llm(
    model: str = DEFAULT_MODEL,
    temperature: float = DEFAULT_TEMPERATURE,
    max_tokens: int = DEFAULT_MAX_TOKENS,
    reasoning_effort: str | None = DEFAULT_REASONING_EFFORT,
) -> ChatGroq:
    """Create the Groq chat model. Raises a helpful error if the API key is missing."""
    api_key = (os.getenv("GROQ_API_KEY") or "").strip()
    if not api_key:
        raise ValueError(
            "GROQ_API_KEY not found. Add it to your .env file "
            "(GROQ_API_KEY=your_key) or to Streamlit secrets before asking questions."
        )
    kwargs = {
        "model": model,
        "temperature": temperature,
        "max_tokens": max_tokens,
        "api_key": api_key,
    }
    if reasoning_effort:
        kwargs["reasoning_effort"] = reasoning_effort
    return ChatGroq(**kwargs)


@lru_cache(maxsize=1)
def get_embeddings() -> HuggingFaceEmbeddings:
    """Load the HuggingFace embedding model once per process."""
    return HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL)


# ---------------------------------------------------------------------------
# Stage 1: Load Documents
# ---------------------------------------------------------------------------
def load_text_file(file_path: str, source_name: str, doc_type: str) -> List[Document]:
    path = Path(file_path)
    text = path.read_text(encoding="utf-8", errors="ignore")
    return [Document(page_content=text, metadata={"source": source_name, "doc_type": doc_type})]


def create_documents(resume_text: str, jd_text: str) -> List[Document]:
    """Wrap resume and job description text as LangChain documents with metadata."""
    return [
        Document(page_content=resume_text, metadata={"source": "uploaded_resume", "doc_type": "resume"}),
        Document(
            page_content=jd_text,
            metadata={"source": "uploaded_job_description", "doc_type": "job_description"},
        ),
    ]


# ---------------------------------------------------------------------------
# Stage 2: Split Documents
# ---------------------------------------------------------------------------
def split_documents(
    docs: List[Document],
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
) -> List[Document]:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", ".", " ", ""],
    )
    return splitter.split_documents(docs)


# ---------------------------------------------------------------------------
# Stage 3 + 4: Embeddings + Vector DB
# ---------------------------------------------------------------------------
def build_vectorstore(chunks: List[Document], persist_directory: str = DEFAULT_DB_DIR) -> Chroma:
    """Embed chunks and store them in a fresh ChromaDB collection."""
    if Path(persist_directory).exists():
        shutil.rmtree(persist_directory, ignore_errors=True)

    vectorstore = Chroma.from_documents(
        documents=chunks,
        embedding=get_embeddings(),
        persist_directory=persist_directory,
        collection_name=COLLECTION_NAME,
    )
    return vectorstore


# ---------------------------------------------------------------------------
# Stage 5: Retrieve Context
# ---------------------------------------------------------------------------
def retrieve_context(vectorstore: Chroma, query: str, k: int = DEFAULT_TOP_K) -> Tuple[str, List[Document]]:
    retriever = vectorstore.as_retriever(search_kwargs={"k": k})
    docs = retriever.invoke(query)
    context = "\n\n".join(f"SOURCE: {d.metadata}\nCONTENT:\n{d.page_content}" for d in docs)
    return context, docs


# ---------------------------------------------------------------------------
# Indicative ATS-style match score
# ---------------------------------------------------------------------------
def _cosine_similarity(a: List[float], b: List[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    norm_a = math.sqrt(sum(x * x for x in a))
    norm_b = math.sqrt(sum(y * y for y in b))
    if norm_a == 0 or norm_b == 0:
        return 0.0
    return dot / (norm_a * norm_b)


def compute_match_score(resume_text: str, jd_text: str) -> int:
    """Return an indicative 0-100 ATS-style match score.

    Methodology: cosine similarity between the resume embedding and the job
    description embedding (sentence-transformers/all-MiniLM-L6-v2), mapped to a
    0-100 scale. This is a semantic similarity indicator, not a full ATS engine.
    """
    if not resume_text.strip() or not jd_text.strip():
        return 0

    resume_vec, jd_vec = get_embeddings().embed_documents([resume_text, jd_text])
    similarity = _cosine_similarity(resume_vec, jd_vec)
    # MiniLM cosine similarity for two related documents typically falls in
    # ~0.15 (unrelated) to ~0.85 (near duplicate). Map that range to 0-100.
    normalized = (similarity - 0.15) / (0.85 - 0.15)
    score = max(0.0, min(1.0, normalized)) * 100
    return int(round(score))


# ---------------------------------------------------------------------------
# Stage 6: Generate Answer
# ---------------------------------------------------------------------------
CAREER_COACH_PROMPT = ChatPromptTemplate.from_template(
    """
You are an expert AI Career Coach for students, freshers and working professionals.
Use ONLY the given context from the resume and job description.
Do not invent skills, experience or job requirements.

CONTEXT:
{context}

USER QUESTION:
{question}

Give a clear, practical answer with these sections when relevant:
1. Current Match Summary
2. Strengths
3. Missing Skills / Gaps
4. Recommended Improvements
5. Suggested Projects
6. Interview Preparation Tips

Keep the answer simple, actionable and beginner-friendly.
"""
)

REPORT_PROMPT = ChatPromptTemplate.from_template(
    """
You are an expert AI Career Coach. Using ONLY the resume and job description context below,
produce a structured career analysis report with these sections:

1. ATS-style Score Summary (semantic match score provided below: {ats_score}/100 - explain it briefly, do not change the number)
2. Skill Match Analysis (matched skills vs required skills)
3. Missing Skills / Gaps
4. Resume Improvement Suggestions
5. Recommended Projects (3 practical projects)
6. Interview Preparation Questions (at least 6 questions based on the gaps)

Do not invent skills, experience or job requirements that are not present in the context.
Keep the report clear, practical and beginner-friendly.

CONTEXT:
{context}
"""
)


def _retrieval_query(question: str) -> str:
    return f"Resume content and job description content relevant to this career coaching question:\n{question}"


def _generate(vectorstore: Chroma, question: str, prompt: ChatPromptTemplate = CAREER_COACH_PROMPT,
              variables: dict | None = None, k: int = DEFAULT_TOP_K):
    context, source_docs = retrieve_context(vectorstore, _retrieval_query(question), k=k)
    llm = get_llm()
    chain = prompt | llm | StrOutputParser()
    inputs = {"context": context, "question": question, **(variables or {})}
    return chain, inputs, source_docs


def run_career_coach(vectorstore: Chroma, question: str, k: int = DEFAULT_TOP_K):
    """Answer a career coaching question using retrieved context. Returns (answer, sources)."""
    chain, inputs, source_docs = _generate(vectorstore, question, k=k)
    answer = chain.invoke(inputs)
    return answer, source_docs


def stream_career_coach(vectorstore: Chroma, question: str, k: int = DEFAULT_TOP_K):
    """Streaming variant of run_career_coach. Returns (token_iterator, sources)."""
    chain, inputs, source_docs = _generate(vectorstore, question, k=k)
    return chain.stream(inputs), source_docs


def stream_complete_report(vectorstore: Chroma, ats_score: int, k: int = DEFAULT_TOP_K):
    """Stream the consolidated career report. Returns (token_iterator, sources)."""
    question = (
        "Analyze this resume against this job description. Provide ATS-style score summary, "
        "skill match analysis, missing skills, resume improvement suggestions, project "
        "recommendations and interview questions."
    )
    chain, inputs, source_docs = _generate(
        vectorstore, question, prompt=REPORT_PROMPT, variables={"ats_score": ats_score}, k=k
    )
    return chain.stream(inputs), source_docs


def generate_complete_report(vectorstore: Chroma, ats_score: int, k: int = DEFAULT_TOP_K):
    """Non-streaming variant of stream_complete_report. Returns (report, sources)."""
    stream, source_docs = stream_complete_report(vectorstore, ats_score, k=k)
    return "".join(stream), source_docs
