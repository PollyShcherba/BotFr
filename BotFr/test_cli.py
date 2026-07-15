# test_cli.py (FAISS-версия)
import asyncio
import base64
import os
import pickle
from pathlib import Path

import faiss
import numpy as np
from gigachat import GigaChat
from sentence_transformers import CrossEncoder, SentenceTransformer

from config import (
    EMBEDDING_MODEL,
    RELEVANCE_THRESHOLD,
    RERANKER_MODEL,
    TOP_K_RETRIEVAL,
    TOP_N_RERANK,
)

BASE_DIR = Path(__file__).parent
FAISS_INDEX_PATH = BASE_DIR / "faiss_index.bin"
FAISS_META_PATH = BASE_DIR / "faiss_meta.pkl"

# 1. Инициализация моделей
print("Загрузка моделей...")
encoder = SentenceTransformer(EMBEDDING_MODEL)
reranker = CrossEncoder(RERANKER_MODEL)

# 2. Загрузка FAISS-индекса
if not FAISS_INDEX_PATH.exists():
    raise RuntimeError("FAISS-индекс не найден. Запустите 'python indexer.py'")

index = faiss.read_index(str(FAISS_INDEX_PATH))
with open(FAISS_META_PATH, "rb") as f:
    meta_list = pickle.load(f)

print(f"Загружено чанков: {len(meta_list)}")

# 3. GigaChat
client_id = os.getenv("GIGACHAT_CLIENT_ID", "")
secret = os.getenv("GIGACHAT_SECRET", "")
if not client_id or not secret:
    raise RuntimeError("Не заданы GIGACHAT_CLIENT_ID или GIGACHAT_SECRET в .env")

credentials = base64.b64encode(f"{client_id}:{secret}".encode("utf-8")).decode("utf-8")
llm_client = GigaChat(credentials=credentials, model="GigaChat", verify_ssl_certs=False)

SYSTEM_PROMPT = """Ты — ассистент корпоративной базы знаний.
СТРОГИЕ ПРАВИЛА:
1. Отвечай ТОЛЬКО на основе предоставленного КОНТЕКСТА.
2. Если в контексте нет ответа — напиши ровно: "Не нашёл информации в базе знаний."
3. В конце ответа укажи источники в формате [1], [2] со ссылкой на URL.

КОНТЕКСТ:
{context}
"""


def retrieve(query: str):
    q_emb = encoder.encode(
        [f"query: {query.strip().replace('ё', 'е')}"],
        normalize_embeddings=True,
    ).astype("float32")

    # FAISS поиск (cosine similarity = dot product для нормализованных векторов)
    scores, indices = index.search(q_emb, TOP_K_RETRIEVAL)
    scores = scores[0]
    indices = indices[0]

    docs = [meta_list[i]["text"] for i in indices if i != -1]
    metas = [meta_list[i] for i in indices if i != -1]
    sims = [float(s) for s, i in zip(scores, indices) if i != -1]

    # Reranker
    pairs = [(query, d) for d in docs]
    rr_scores = reranker.predict(pairs).tolist()

    ranked = sorted(
        zip(docs, metas, sims, rr_scores),
        key=lambda x: -x[3],
    )[:TOP_N_RERANK]
    return ranked


def format_context(ranked):
    parts = []
    for i, (doc, meta, _, _) in enumerate(ranked, 1):
        parts.append(
            f"[{i}] {meta.get('title')} — {meta.get('section')}\n"
            f"URL: {meta.get('url')}\n{doc}"
        )
    return "\n\n---\n\n".join(parts)


async def main():
    print("\n🤖 Консольный тест RAG-системы (введите 'выход' для завершения)")
    while True:
        query = input("\n❓ Ваш вопрос: ").strip()
        if query.lower() in ["выход", "exit", "q"]:
            break

        ranked = retrieve(query)
        if not ranked:
            print("❌ Ничего не найдено в базе.")
            continue

        max_score = max(score for *_, score, _ in ranked)
        print(f"🔍 Найдено совпадений. Лучший score: {max_score:.3f}")

        if max_score < RELEVANCE_THRESHOLD:
            print("⚠️ Релевантность ниже порога. Бот бы ответил: 'Не нашёл информации...'")
            continue

        context = format_context(ranked)

        # Синхронный вызов GigaChat
        response = llm_client.chat(
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT.format(context=context)},
                {"role": "user", "content": query},
            ]
        )
        print("\n✅ Ответ GigaChat:")
        print(response.choices[0].message.content)
        print("-" * 50)


if __name__ == "__main__":
    asyncio.run(main())