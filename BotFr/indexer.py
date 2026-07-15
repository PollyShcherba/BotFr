# indexer.py (FAISS-версия)
"""Эмбеддинг чанков и индексация в FAISS."""
import json
import pickle
from pathlib import Path

import faiss
import numpy as np
from sentence_transformers import SentenceTransformer

from config import CHUNKS_PATH, EMBEDDING_MODEL

BASE_DIR = Path(__file__).parent
FAISS_INDEX_PATH = BASE_DIR / "faiss_index.bin"
FAISS_META_PATH = BASE_DIR / "faiss_meta.pkl"


def load_encoder() -> SentenceTransformer:
    print(f"Загружаем модель: {EMBEDDING_MODEL}")
    return SentenceTransformer(EMBEDDING_MODEL)


def embed_passages(encoder: SentenceTransformer, texts: list[str]) -> np.ndarray:
    # E5 требует префикс "passage: " для документов
    prefixed = [f"passage: {t}" for t in texts]
    vecs = encoder.encode(prefixed, normalize_embeddings=True, show_progress_bar=True)
    return vecs.astype("float32")


def build_index() -> None:
    with open(CHUNKS_PATH, encoding="utf-8") as f:
        chunks = json.load(f)

    if not chunks:
        raise RuntimeError("Нет чанков. Сначала запустите chunker.py")

    encoder = load_encoder()
    texts = [c["text"] for c in chunks]
    vecs = embed_passages(encoder, texts)

    # Создаём FAISS-индекс (IndexFlatIP = косинусное сходство для нормализованных векторов)
    dimension = vecs.shape[1]
    index = faiss.IndexFlatIP(dimension)
    index.add(vecs)

    # Сохраняем индекс
    faiss.write_index(index, str(FAISS_INDEX_PATH))

    # Сохраняем метаданные (тексты, URL, заголовки)
    meta = [
        {
            "id": c["id"],
            "text": c["text"],
            "url": c["source_url"],
            "title": c["title"],
            "section": c["section"],
        }
        for c in chunks
    ]
    with open(FAISS_META_PATH, "wb") as f:
        pickle.dump(meta, f)

    print(f"Проиндексировано чанков: {len(chunks)} → {FAISS_INDEX_PATH}")


if __name__ == "__main__":
    build_index()