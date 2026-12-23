# 🎯 AI Career Coach using Traditional RAG

An end-to-end **Retrieval-Augmented Generation (RAG)** application that compares your **resume** against a **target job description** and generates personalized career guidance — skill gap analysis, resume improvement tips, project recommendations and interview preparation questions.

Built with **LangChain · Groq (GPT-OSS 20B) · HuggingFace Embeddings · ChromaDB · Streamlit**.

---

## 🚀 Live Demo

**👉 [ai-career-coach-rag.streamlit.app](https://ai-career-coach-rag-dj7slh62zwcimk2bxwkn4f.streamlit.app)**

Hosted on Streamlit Community Cloud · GitHub: [nithishreddy08/ai-career-coach-rag](https://github.com/nithishreddy08/ai-career-coach-rag)

---

## ✨ Features

- 📄 Upload Resume as `.txt`, `.pdf`, or `.docx` (or paste the text)
- 💼 Upload Job Description as `.txt`, `.pdf`, or `.docx` (or paste the text)
- 🔎 Build a RAG index from both documents
- 📊 Indicative **ATS-style match score** (embedding similarity between resume and JD)
- 🧠 Generate:
  - Resume–Job match summary
  - Skill gap analysis
  - Resume improvement suggestions
  - Project recommendations
  - Interview preparation questions
- 📝 Consolidated career report with one-click **Markdown download**
- 🔍 Inspect the exact retrieved chunks used by the RAG pipeline
- ⚙️ Configurable chunk size & overlap from the sidebar
- 🛡️ Graceful error handling for unreadable files, missing documents and missing API keys

---

## 🧭 How It Works (RAG Pipeline)

```mermaid
flowchart LR
    A[Resume + Job Description] --> B[Document Loading]
    B --> C[Text Chunking]
    C --> D[HuggingFace Embeddings]
    D --> E[(ChromaDB Vector Store)]
    F[User Question] --> G[Query Embedding]
    G --> H[Similarity Retrieval]
    E --> H
    H --> I[Groq LLM]
    I --> J[Grounded Career Guidance]
```

| Stage | Description |
|-------|-------------|
| 1. Document Loading | Resume & JD text wrapped as LangChain `Document` objects with metadata (`source`, `doc_type`) |
| 2. Chunking | `RecursiveCharacterTextSplitter` (default: chunk size **800**, overlap **150**) |
| 3. Embeddings | `sentence-transformers/all-MiniLM-L6-v2` via `langchain-huggingface` |
| 4. Vector Store | `ChromaDB` with a fresh `career_coach_rag` collection on every index build |
| 5. Retrieval | Top-6 most relevant chunks for the user's question |
| 6. Generation | `Groq · openai/gpt-oss-20b` at temperature `0.2`, `reasoning_effort=low`, grounded strictly in retrieved context |

> **Model note:** The original PRD specified Groq's `llama-3.1-8b-instant`, but that model is no longer served on Groq. It was replaced with Groq-hosted `openai/gpt-oss-20b` (131K context, fast, strong instruction-following, friendly to free-tier limits). The model is configurable in `src/rag_engine.py`.

### About the ATS-style Match Score

The score is computed from the **cosine similarity** between the resume embedding and the job description embedding, mapped onto a 0–100 scale. It is a fast, transparent *indicative* semantic match metric — not a full applicant tracking system. The LLM explains the score in the report without inventing skills.

---

## 🛠️ Tech Stack

| Layer | Technology |
|-------|------------|
| Frontend | Streamlit |
| Language | Python |
| LLM | Groq – `openai/gpt-oss-20b` |
| LLM Framework | LangChain |
| Embeddings | HuggingFace Sentence Transformers (`all-MiniLM-L6-v2`) |
| Vector Database | ChromaDB |
| PDF Processing | `pypdf` |
| DOCX Processing | `docx2txt` |
| Config | `python-dotenv` |

---

## 📂 Project Structure

```
ai_career_coach_rag/
├── app.py                    # Streamlit UI & user flow
├── src/
│   ├── __init__.py
│   ├── file_utils.py         # TXT / PDF / DOCX text extraction
│   └── rag_engine.py         # Chunking, embeddings, ChromaDB, retrieval, Groq chain
├── data/
│   ├── sample_resume.txt     # Sample resume for quick testing
│   └── sample_job_description.txt
├── .streamlit/
│   └── config.toml           # Theme & upload settings
├── .env.example              # Environment variable template
├── requirements.txt
├── runtime.txt               # Python version for Streamlit Cloud
├── LICENSE
└── README.md
```

---

## ⚙️ Local Setup

### 1. Clone the repository

```bash
git clone https://github.com/nithishreddy08/ai-career-coach-rag.git
cd ai-career-coach-rag
```

### 2. Create and activate a virtual environment

```bash
python -m venv .venv
```

Windows (PowerShell):

```powershell
.venv\Scripts\activate
```

Mac / Linux:

```bash
source .venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Add your Groq API key

Get a free key from [console.groq.com/keys](https://console.groq.com/keys), then create a `.env` file (copy `.env.example`):

```env
GROQ_API_KEY=your_groq_api_key_here
```

### 5. Run the app

```bash
streamlit run app.py
```

Open `http://localhost:8501`, upload/paste a resume and job description, click **Build Career Coach RAG Index**, then ask questions or generate the complete report.

---

## ☁️ Deploy on Streamlit Community Cloud

1. Push this project to a **public GitHub repository**.
2. Go to [share.streamlit.io](https://share.streamlit.io) and sign in with GitHub.
3. Click **Create app** → **Deploy a public app from GitHub**.
4. Fill in:
   - **Repository:** `nithishreddy08/ai-career-coach-rag`
   - **Branch:** `main`
   - **Main file path:** `app.py`
5. Open **Advanced settings → Secrets** and add:

   ```toml
   GROQ_API_KEY = "your_groq_api_key_here"
   ```

6. Click **Deploy**. The app is usually live in 3–5 minutes.

> `runtime.txt` pins Python 3.12 for package compatibility. The vector DB is created inside a temporary directory per session, so multiple users on the cloud deployment do not clash.

---

## 🧪 Sample Inputs

Use `data/sample_resume.txt` and `data/sample_job_description.txt` to test the app quickly.

---

## 📌 Out of Scope (Current Version)

- User accounts / authentication
- Multi-user profiles & career history
- Live job search or direct applications
- Automated resume rewriting / PDF report export
- Multi-language coaching

---

## 🔮 Future Enhancements

- Defined, explainable ATS scoring rubric (keyword + section + formatting checks)
- Downloadable PDF career report
- Resume rewriting & optimization
- Multiple JD comparison
- AI interview simulation
- Feedback-based recommendation improvement

---

## 👤 Author

**Nithish Reddy Sandhi**

- GitHub: [github.com/nithishreddy08](https://github.com/nithishreddy08)
- LinkedIn: [linkedin.com/in/nithish-reddy-sandhi-11581b2a3](https://www.linkedin.com/in/nithish-reddy-sandhi-11581b2a3)

---

## 📜 License

This project is licensed under the MIT License — see [LICENSE](LICENSE).
