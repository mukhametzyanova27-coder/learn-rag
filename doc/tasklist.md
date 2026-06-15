# Tasklist — план реализации по итерациям

Каждая итерация — рабочий шаг pipeline. Статус на момент сдачи: все ✅.

| # | Итерация | Файлы | Готово |
|---|----------|-------|--------|
| 0 | Скелет проекта, конфиг, окружение | `app/config.py`, `pyproject.toml`, `.gitignore` | ✅ |
| 1 | Сбор данных с PyPI → `datasets.json` | `scripts/prepare_datasets.py` | ✅ |
| 2 | Ingestion: `datasets.json` → `documents.jsonl` | `scripts/ingest.py` | ✅ |
| 3 | Chunking: `documents.jsonl` → `chunks.jsonl` | `app/chunker.py` | ✅ |
| 4 | Index: TF-IDF (биграммы) → `vectorizer.pkl` + `matrix.npz` | `scripts/build_index.py` | ✅ |
| 5 | Retrieval: cosine top-k | `app/retriever.py`, `scripts/check_retrieval.py` | ✅ |
| 6 | Demo-answer + отказ | `app/generator.py`, `app/prompts.py`, `scripts/check_generator.py` | ✅ |
| 7 | Streamlit UI | `app/main.py` | ✅ |
| 8 | Тесты + README | `tests/`, `README.md` | ✅ |

## Артефакты pipeline
`data/raw/datasets.json` (448 записей) → `documents.jsonl` (448) →
`chunks.jsonl` (1920 чанков) → индекс `data/index/` → ответ с источниками.
