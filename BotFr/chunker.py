"""Очистка текста и разбиение на семантические блоки (чанки).

Стратегия:
1. Нормализация (Ё→Е, удаление мусора).
2. Структурное разбиение по заголовкам.
3. Sliding window по предложениям с перекрытием.
"""
import hashlib
import json
import re
from dataclasses import asdict, dataclass

from config import (
    RAW_DOCS_PATH,
    CHUNKS_PATH,
    CHUNK_SIZE_WORDS,
    CHUNK_OVERLAP_WORDS,
    MIN_CHUNK_WORDS,
)


@dataclass
class Chunk:
    id: str
    source_url: str
    title: str
    section: str
    text: str
    metadata: dict


def normalize(text: str) -> str:
    """Приведение к единому виду: Ё→Е, удаление спецсимволов."""
    text = text.replace("Ё", "Е").replace("ё", "е")
    text = re.sub(r"[^\w\s\.,!?;:()\-–—]", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def split_by_headings(text: str) -> list[str]:
    """Разбиение по заголовкам (# / ## / ### или CAPS-строки)."""
    pattern = r"(?m)^(?:#{1,3}\s+.+|[A-ZА-ЯЁ\s]{5,80})$"
    parts = re.split(pattern, text)
    return [p.strip() for p in parts if p and len(p.strip()) > 30]


def sliding_window(text: str, size: int, overlap: int) -> list[str]:
    """Sliding window по предложениям с перекрытием."""
    sents = re.split(r"(?<=[.!?])\s+", text)
    chunks: list[str] = []
    buf: list[str] = []
    buf_len = 0

    for s in sents:
        n = len(s.split())
        if buf_len + n > size and buf:
            chunks.append(" ".join(buf))
            # Оставляем хвост для перекрытия
            keep: list[str] = []
            kl = 0
            for x in reversed(buf):
                if kl + len(x.split()) > overlap:
                    break
                keep.insert(0, x)
                kl += len(x.split())
            buf, buf_len = keep, kl
        buf.append(s)
        buf_len += n

    if buf:
        chunks.append(" ".join(buf))
    return chunks


def chunk_document(doc: dict) -> list[Chunk]:
    text = normalize(doc["text"])
    sections = split_by_headings(text) or [text]
    out: list[Chunk] = []

    for sec in sections:
        for piece in sliding_window(sec, CHUNK_SIZE_WORDS, CHUNK_OVERLAP_WORDS):
            if len(piece.split()) < MIN_CHUNK_WORDS:
                continue
            cid = hashlib.sha1(f"{doc['url']}|{piece[:80]}".encode()).hexdigest()[:12]
            out.append(Chunk(
                id=cid,
                source_url=doc["url"],
                title=doc.get("title", ""),
                section=sec[:80],
                text=piece,
                metadata={"chars": len(piece), "words": len(piece.split())},
            ))
    return out


def build_chunks() -> list[Chunk]:
    with open(RAW_DOCS_PATH, encoding="utf-8") as f:
        docs = json.load(f)

    all_chunks: list[Chunk] = []
    for d in docs:
        all_chunks.extend(chunk_document(d))

    with open(CHUNKS_PATH, "w", encoding="utf-8") as f:
        json.dump([asdict(c) for c in all_chunks], f, ensure_ascii=False, indent=2)

    print(f"Сформировано чанков: {len(all_chunks)} → {CHUNKS_PATH}")
    return all_chunks


if __name__ == "__main__":
    build_chunks()