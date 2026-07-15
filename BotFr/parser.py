
import asyncio
import json
import re
from urllib.parse import urljoin, urlparse

import aiohttp
from bs4 import BeautifulSoup

from config import SITE_BASE, SEED_PATHS, RAW_DOCS_PATH


HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/120.0.0.0 Safari/537.36"
    )
}
TIMEOUT = aiohttp.ClientTimeout(total=20)


def clean_text(text: str) -> str:
    """Нормализация пробелов и управляющих символов."""
    text = re.sub(r"[\x00-\x1f\x7f]", "", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def is_internal(url: str) -> bool:
    return urlparse(url).netloc == urlparse(SITE_BASE).netloc


async def fetch(session: aiohttp.ClientSession, url: str) -> tuple[str, str] | None:
    try:
        async with session.get(url, headers=HEADERS, timeout=TIMEOUT) as resp:
            if resp.status != 200:
                return None
            return url, await resp.text()
    except Exception as e:
        print(f"[!] Ошибка загрузки {url}: {e}")
        return None


async def crawl() -> list[dict]:
    visited: set[str] = set()
    queue: list[str] = [SITE_BASE + p for p in SEED_PATHS]
    docs: list[dict] = []

    async with aiohttp.ClientSession() as session:
        while queue:
            url = queue.pop(0)
            if url in visited:
                continue
            visited.add(url)

            result = await fetch(session, url)
            if not result:
                continue
            u, html = result

            soup = BeautifulSoup(html, "lxml")
            # Удаляем служебные блоки
            for tag in soup(["script", "style", "nav", "footer", "header", "aside"]):
                tag.decompose()

            title = soup.title.string.strip() if soup.title and soup.title.string else ""
            body = clean_text(soup.get_text(" ", strip=True))

            if len(body) > 150:
                docs.append({"url": u, "title": title, "text": body})
                print(f"[+] {u} ({len(body)} симв.)")

            # Добавляем внутренние ссылки
            for a in soup.find_all("a", href=True):
                href = urljoin(u, a["href"])
                if is_internal(href) and href not in visited:
                    queue.append(href)

            # Небольшая пауза, чтобы не нагружать сайт
            await asyncio.sleep(0.3)

    return docs


async def main():
    print(f"Начинаем парсинг {SITE_BASE} ...")
    docs = await crawl()
    with open(RAW_DOCS_PATH, "w", encoding="utf-8") as f:
        json.dump(docs, f, ensure_ascii=False, indent=2)
    print(f"Спарсено документов: {len(docs)} → {RAW_DOCS_PATH}")


if __name__ == "__main__":
    asyncio.run(main())