import os
from PyPDF2 import PdfReader
from sentence_transformers import util

from preprocess import preprocess_text
from embedding_model import get_embeddings


def read_file(path):
    ext = os.path.splitext(path)[1].lower()

    if ext == ".txt":
        return open(path, "r", encoding="utf-8", errors="ignore").read()

    if ext == ".pdf":
        text = ""
        reader = PdfReader(open(path, "rb"))
        for page in reader.pages:
            try:
                text += page.extract_text() or ""
            except:
                pass
        return text

    return ""


def compute_similarity_scores(job_description, resume_paths):
    job_clean = preprocess_text(job_description)

    resume_clean_texts = [preprocess_text(read_file(p)) for p in resume_paths]

    job_emb = get_embeddings([job_clean])[0]
    resume_embs = get_embeddings(resume_clean_texts)

    sims = util.cos_sim(job_emb, resume_embs)[0]

    results = []

    for i, score in enumerate(sims):
        value = score.item()  # FIXED!
        results.append({
            "name": os.path.basename(resume_paths[i]),
            "score": value,
            "percent": round(value * 100, 2)
        })

    return sorted(results, key=lambda x: x["score"], reverse=True)
