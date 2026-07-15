import asyncio
import base64
import logging
import os
import pickle
from pathlib import Path

import faiss
import numpy as np
from aiogram import Bot, Dispatcher, types
from aiogram.filters import Command
from gigachat import GigaChat
from sentence_transformers import CrossEncoder, SentenceTransformer

from config import (
    EMBEDDING_MODEL,
    RELEVANCE_THRESHOLD,
    RERANKER_MODEL,
    TELEGRAM_TOKEN,
    TOP_K_RETRIEVAL,
    TOP_N_RERANK,
)

logging.basicConfig(level=logging.INFO)
log = logging.getLogger("bot")

# Пути к FAISS
BASE_DIR = Path(__file__).parent
FAISS_INDEX_PATH = BASE_DIR / "faiss_index.bin"
FAISS_META_PATH = BASE_DIR / "faiss_meta.pkl"

# Инициализация моделей
log.info("Загружаем encoder: %s", EMBEDDING_MODEL)
encoder = SentenceTransformer(EMBEDDING_MODEL)

log.info("Загружаем reranker: %s", RERANKER_MODEL)
reranker = CrossEncoder(RERANKER_MODEL)

# Загрузка FAISS-индекса
if not FAISS_INDEX_PATH.exists():
    raise RuntimeError(
        f"FAISS-индекс не найден: {FAISS_INDEX_PATH}\n"
        "Запустите 'python indexer.py' для создания индекса."
    )

log.info("Загружаем FAISS-индекс...")
index = faiss.read_index(str(FAISS_INDEX_PATH))
with open(FAISS_META_PATH, "rb") as f:
    meta_list = pickle.load(f)
log.info("Загружено чанков: %d", len(meta_list))

# GigaChat (синхронный клиент)
client_id = os.getenv("GIGACHAT_CLIENT_ID", "")
secret = os.getenv("GIGACHAT_SECRET", "")
giga_model = os.getenv("GIGACHAT_MODEL", "GigaChat")

if not client_id or not secret:
    raise RuntimeError("Не заданы GIGACHAT_CLIENT_ID или GIGACHAT_SECRET в .env")

credentials = base64.b64encode(f"{client_id}:{secret}".encode("utf-8")).decode("utf-8")

llm_client = GigaChat(
    credentials=credentials,
    model=giga_model,
    verify_ssl_certs=False,
)
log.info("GigaChat инициализирован (модель: %s)", giga_model)

dp = Dispatcher()
bot = Bot(TELEGRAM_TOKEN)

SYSTEM_PROMPT = """Ты — ассистент корпоративной базы знаний.
СТРОГИЕ ПРАВИЛА:
1. Отвечай ТОЛЬКО на основе предоставленного КОНТЕКСТА.
2. Если в контексте нет ответа — напиши ровно: "Не нашёл информации в базе знаний."
3. Не выдумывай факты, цифры, названия продуктов или цены.
4. В конце ответа укажи источники в формате [1], [2] со ссылкой на URL.
5. Язык ответа — русский, деловой стиль.

КОНТЕКСТ:
{context}
"""


# Утилиты поиска
def normalize_query(q: str) -> str:
    return q.strip().replace("ё", "е").replace("Ё", "Е")


def retrieve(query: str) -> list[tuple[str, dict, float, float]]:
    """Поиск в FAISS + реранкинг. Возвращает (doc, meta, cosine, rerank_score)."""
    q_emb = encoder.encode(
        [f"query: {normalize_query(query)}"],
        normalize_embeddings=True,
    ).astype("float32")

    # FAISS поиск
    scores, indices = index.search(q_emb, TOP_K_RETRIEVAL)
    scores = scores[0]
    indices = indices[0]

    # Фильтруем валидные результаты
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


def format_context(ranked: list[tuple]) -> str:
    parts = []
    for i, (doc, meta, _, _) in enumerate(ranked, 1):
        title = meta.get("title") or ""
        section = meta.get("section") or ""
        url = meta.get("url") or ""
        parts.append(f"[{i}] {title} — {section}\nURL: {url}\n{doc}")
    return "\n\n---\n\n".join(parts)


# Обёртка для синхронного GigaChat
def _call_gigachat_sync(messages: list[dict]) -> str:
    """Синхронный вызов GigaChat (выполняется в отдельном потоке)."""
    response = llm_client.chat(messages=messages)
    return response.choices[0].message.content


async def get_gigachat_response(system_prompt: str, user_query: str) -> str:
    """Асинхронная обёртка: запускает синхронный GigaChat в отдельном потоке."""
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_query},
    ]
    return await asyncio.to_thread(_call_gigachat_sync, messages)


async def hallucination_check(answer: str, context: str) -> bool:
    """NLI-проверка: следует ли ответ строго из контекста."""
    try:
        check_prompt = (
            "Определи, следует ли ОТВЕТ строго из КОНТЕКСТА. "
            "Ответь одним словом: YES или NO."
        )
        user_content = f"КОНТЕКСТ:\n{context}\n\nОТВЕТ:\n{answer}"
        result = await get_gigachat_response(check_prompt, user_content)
        return "YES" in result.upper()
    except Exception as e:
        log.warning("NLI-check failed: %s", e)
        return True


# Обработчики сообщений
@dp.message(Command("start"))
async def cmd_start(m: types.Message) -> None:
    await m.answer(
        "👋 Здравствуйте! Я — ассистент по базе знаний компании.\n"
        "Задайте вопрос, и я найду ответ в корпоративных документах."
    )


@dp.message()
async def on_message(m: types.Message) -> None:
    if not m.text:
        return

    query = m.text.strip()
    if not query:
        return

    ranked = retrieve(query)
    if not ranked:
        await m.answer("❓ Не нашёл информации в базе знаний.")
        return

    max_score = max(score for *_, score, _ in ranked)
    log.info("Query=%r | max_cosine=%.3f", query, max_score)

    # Защита №1: порог релевантности
    if max_score < RELEVANCE_THRESHOLD:
        await m.answer(
            "❓ Не нашёл информации в базе знаний по вашему запросу. "
            "Попробуйте переформулировать или уточнить вопрос."
        )
        return

    context = format_context(ranked)
    system_prompt = SYSTEM_PROMPT.format(context=context)

    # Генерация ответа через GigaChat
    try:
        answer = await get_gigachat_response(system_prompt, query)
        answer = answer.strip()
    except Exception as e:
        log.error("GigaChat error: %s", e)
        await m.answer("⚠️ Сервис временно недоступен. Попробуйте позже.")
        return

    # Защита №2: NLI-валидация
    if "не нашёл" not in answer.lower():
        ok = await hallucination_check(answer, context)
        if not ok:
            sources = "\n".join(
                f"• {meta.get('url', '')}" for _, meta, _, _ in ranked
            )
            answer = (
                "⚠️ Я не смог уверенно подтвердить ответ данными базы знаний. "
                "Рекомендую обратиться к специалисту.\n\n"
                f"Возможные источники:\n{sources}"
            )

    await m.answer(answer, disable_web_page_preview=False)


async def main() -> None:
    if not TELEGRAM_TOKEN:
        raise RuntimeError("TELEGRAM_TOKEN не задан в .env")
    log.info("Бот запущен")
    await dp.start_polling(bot)


if __name__ == "__main__":
    asyncio.run(main())