"""Сравнительный анализ мер семантической близости.

Сравниваем cosine, L2 и dot product на размеченных парах
(запрос, релевантный чанк).
"""
import json

import numpy as np
from sklearn.metrics.pairwise import cosine_similarity, euclidean_distances
from sentence_transformers import SentenceTransformer

from config import EMBEDDING_MODEL, CHUNKS_PATH


def load_data():
    encoder = SentenceTransformer(EMBEDDING_MODEL)
    with open(CHUNKS_PATH, encoding="utf-8") as f:
        chunks = json.load(f)
    texts = [c["text"] for c in chunks]
    vecs = encoder.encode(
        [f"passage: {t}" for t in texts],
        normalize_embeddings=True,
        show_progress_bar=True,
    )
    return texts, vecs


def encode_queries(encoder: SentenceTransformer, queries: list[str]) -> np.ndarray:
    return encoder.encode(
        [f"query: {q}" for q in queries],
        normalize_embeddings=True,
    )


def hit_at_k(scores: np.ndarray, gold_idx: int, k: int = 5) -> int:
    top = np.argsort(-scores)[:k]
    return int(gold_idx in top)


def mrr_at_k(scores: np.ndarray, gold_idx: int, k: int = 5) -> float:
    top = np.argsort(-scores)[:k]
    for r, i in enumerate(top, 1):
        if i == gold_idx:
            return 1.0 / r
    return 0.0


def compare_metrics(
    q_emb: np.ndarray,
    corpus_emb: np.ndarray,
    gold_idx: int,
) -> dict:
    cos = cosine_similarity([q_emb], corpus_emb)[0]
    l2 = -euclidean_distances([q_emb], corpus_emb)[0]
    ip = corpus_emb @ q_emb
    return {
        "cosine": (hit_at_k(cos, gold_idx), mrr_at_k(cos, gold_idx)),
        "l2": (hit_at_k(l2, gold_idx), mrr_at_k(l2, gold_idx)),
        "ip": (hit_at_k(ip, gold_idx), mrr_at_k(ip, gold_idx)),
    }


def run_eval(queries: list[str], gold_indices: list[int]) -> None:
    texts, corpus_emb = load_data()
    encoder = SentenceTransformer(EMBEDDING_MODEL)
    q_embs = encode_queries(encoder, queries)

    agg = {"cosine": [0.0, 0.0], "l2": [0.0, 0.0], "ip": [0.0, 0.0]}
    for q_emb, gold in zip(q_embs, gold_indices):
        res = compare_metrics(q_emb, corpus_emb, gold)
        for metric, (h, m) in res.items():
            agg[metric][0] += h
            agg[metric][1] += m

    n = len(queries)
    print(f"\n=== Результаты на {n} запросах ===")
    for metric, (h, m) in agg.items():
        print(f"{metric:>8}: Hit@5={h/n:.3f}  MRR@5={m/n:.3f}")


if __name__ == "__main__":
    # Пример: 3 запроса с известными релевантными индексами
    demo_queries = [
        "что предлагает компания",
        "как связаться с поддержкой",
        "стоимость лицензии",
    ]
    demo_gold = [0, 1, 2]  # подставить реальные индексы из базы
    run_eval(demo_queries, demo_gold)