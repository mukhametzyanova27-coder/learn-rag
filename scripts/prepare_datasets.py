"""Сбор сырых данных: метаданные пакетов PyPI → data/raw/datasets.json.

Источник:
1. Список топовых пакетов PyPI (download-rank) — hugovk/top-pypi-packages на GitHub.
2. Для каждого пакета — метаданные с публичного JSON API PyPI
   (https://pypi.org/pypi/<name>/json): summary + description.

В RAG идёт ТЕКСТ описания, а не код или дистрибутивы. CSV/архивы не трогаем.
Запуск (опционально, датасет уже закоммичен):
    uv run python scripts/prepare_datasets.py --limit 400
"""

import argparse
import json
import re
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parent.parent
RAW_DATASETS = ROOT / "data" / "raw" / "datasets.json"

TOP_LIST_URL = (
    "https://raw.githubusercontent.com/hugovk/top-pypi-packages/main/"
    "top-pypi-packages.min.json"
)
PYPI_JSON_URL = "https://pypi.org/pypi/{name}/json"

# Сколько символов описания максимум берём в текст документа (чистим «простыни»).
MAX_DESC_CHARS = 1500


def fetch_top_projects(limit: int) -> list[str]:
    """Имена топовых пакетов по числу загрузок."""
    rows = requests.get(TOP_LIST_URL, timeout=60).json()["rows"]
    return [row["project"] for row in rows[:limit]]


def clean_description(text: str) -> str:
    """Убирает markdown/rst-шум: бейджи, картинки, html-теги, ссылки."""
    if not text:
        return ""
    text = re.sub(r"!\[[^\]]*\]\([^)]*\)", " ", text)          # ![img](url)
    text = re.sub(r"\[([^\]]*)\]\([^)]*\)", r"\1", text)        # [text](url) -> text
    text = re.sub(r"<[^>]+>", " ", text)                        # html-теги
    text = re.sub(r"https?://\S+", " ", text)                   # голые ссылки
    text = re.sub(r"[`*#>_=~|-]{2,}", " ", text)                # рамки таблиц/линии
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def fetch_package(name: str) -> dict | None:
    """Один пакет → запись датасета или None при ошибке/пустом описании."""
    try:
        info = requests.get(PYPI_JSON_URL.format(name=name), timeout=30).json()["info"]
    except Exception:
        return None

    summary = (info.get("summary") or "").strip()
    description = clean_description(info.get("description") or "")[:MAX_DESC_CHARS]
    body = "\n\n".join(part for part in (summary, description) if part)
    if len(body) < 40:  # слишком пусто, чтобы что-то найти
        return None

    return {
        "id": name,
        "name": f"{name} — {summary}" if summary else name,
        "text": f"Пакет PyPI: {name}.\n\n{body}",
    }


def build(limit: int, workers: int) -> list[dict]:
    names = fetch_top_projects(limit)
    print(f"Получен список из {len(names)} пакетов, тянем метаданные...")
    items: list[dict] = []
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(fetch_package, n): n for n in names}
        for i, fut in enumerate(as_completed(futures), 1):
            rec = fut.result()
            if rec:
                items.append(rec)
            if i % 50 == 0:
                print(f"  обработано {i}/{len(names)}, валидных {len(items)}")
    # стабильный порядок по числовому id вместо хаоса от потоков
    items.sort(key=lambda r: r["id"])
    # перенумеруем id в целые для читаемых doc_id
    for new_id, rec in enumerate(items):
        rec["id"] = new_id
    return items


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=450,
                        help="сколько пакетов из топа запросить")
    parser.add_argument("--workers", type=int, default=16)
    args = parser.parse_args()

    items = build(args.limit, args.workers)
    if not items:
        print("Ничего не собрано — проверьте сеть.", file=sys.stderr)
        sys.exit(1)

    RAW_DATASETS.parent.mkdir(parents=True, exist_ok=True)
    RAW_DATASETS.write_text(
        json.dumps({"datasets": items}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(f"Записано {len(items)} датасетов -> {RAW_DATASETS}")


if __name__ == "__main__":
    main()
