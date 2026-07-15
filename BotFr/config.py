"""Централизованная конфигурация проекта."""
import os
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

# Telegram
TELEGRAM_TOKEN = os.getenv("TELEGRAM_TOKEN", "")

# LLM
GIGACHAT_CLIENT_ID=""
GIGACHAT_SECRET=""
GIGACHAT_MODEL=""
# Эмбеддинги и реранкер
EMBEDDING_MODEL = "intfloat/multilingual-e5-large"
RERANKER_MODEL = "BAAI/bge-reranker-v2-m3"

# Параметры поиска
TOP_K_RETRIEVAL = 5          # сколько чанков достаём из векторного хранилища
TOP_N_RERANK = 3             # сколько оставляем после реранкинга
RELEVANCE_THRESHOLD = 0.55   # порог cosine-сходства для ответа

# Параметры чанкинга
CHUNK_SIZE_WORDS = 512
CHUNK_OVERLAP_WORDS = 64
MIN_CHUNK_WORDS = 20

# Пути
BASE_DIR = Path(__file__).parent
RAW_DOCS_PATH = BASE_DIR / "kb_raw.json"
CHUNKS_PATH = BASE_DIR / "kb_chunks.json"
CHROMA_DIR = BASE_DIR / "chroma_kb"
TEST_QUERIES_PATH = BASE_DIR / "test_queries.jsonl"

# Парсинг
SITE_BASE = "https://ifrigate.ru"
SEED_PATHS = ["/products/", "/company/", "/about/", "/solutions/"]