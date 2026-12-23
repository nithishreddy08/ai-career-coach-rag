from __future__ import annotations

import os
import tempfile
from pathlib import Path

import docx2txt
from pypdf import PdfReader

SUPPORTED_EXTENSIONS = {".txt", ".pdf", ".docx"}


def read_uploaded_file(uploaded_file) -> str:
    """Extract text from a Streamlit UploadedFile (.txt, .pdf or .docx)."""
    if uploaded_file is None:
        return ""

    suffix = Path(uploaded_file.name).suffix.lower()
    if suffix not in SUPPORTED_EXTENSIONS:
        raise ValueError("Unsupported file type. Please upload .txt, .pdf, or .docx")

    if suffix == ".txt":
        return uploaded_file.getvalue().decode("utf-8", errors="ignore")

    tmp_path = None
    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
            tmp.write(uploaded_file.getvalue())
            tmp_path = tmp.name

        if suffix == ".pdf":
            reader = PdfReader(tmp_path)
            if reader.is_encrypted:
                raise ValueError("This PDF is password protected. Please upload an unlocked PDF.")
            return "\n".join((page.extract_text() or "") for page in reader.pages)

        return docx2txt.process(tmp_path) or ""
    finally:
        if tmp_path and os.path.exists(tmp_path):
            try:
                os.remove(tmp_path)
            except OSError:
                pass
