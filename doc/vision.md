# Vision — техническое видение

> Идея продукта: [00_project_idea.md](00_project_idea.md)

**Учебный RAG** на описаниях пакетов PyPI: локально, просто, ответ с источниками.

## 1. Технологии

| Слой | Выбор | Комментарий |
|------|-------|-------------|
| Язык | **Python 3.10+** | — |
| Окружение | **uv** + `.venv` | локально, не коммитим |
| UI | **Streamlit** | один entry point: чанки, score, источники |
| Поиск | **TF-IDF + cosine** (`scikit-learn`) | по словам, не по «смыслу» |
| Индекс | **Локальные файлы** (`data/index/`) | `vectorizer.pkl` + `matrix.npz` + `chunks.jsonl` |
| LLM | **Только demo-режим** | ответ из найденных чанков; внешний API не нужен |
| Данные | **Описания пакетов PyPI** → `data/raw/datasets.json` | summary + description; в RAG идёт текст |
| Тесты | **pytest** | chunking, retrieval, источники, отказ, биграммы |
| Зависимости | **`pyproject.toml`** + uv | `uv sync` |

## 2. Данные (как устроено)
1. Берём список топовых пакетов PyPI (по числу загрузок).
2. Через публичный JSON API PyPI тянем `summary` + `description`.
3. Чистим markdown/rst-шум, складываем в `datasets.json` (`id`, `name`, `text`).
4. Сбор воспроизводим: `scripts/prepare_datasets.py`. Готовый файл закоммичен.

## 3. Ограничение TF-IDF (осознанно)
Поиск лексический: синонимы и перефразировки могут не находиться, а
запрос лучше формулировать словами из описаний (англ.). Для учебного MVP это
приемлемо — pipeline тот же, что и с embeddings.

## 4. Не используем в MVP
ChromaDB, sentence-transformers, torch, LangChain/LlamaIndex, FastAPI, Docker,
reranking, OpenAI, pip/poetry/conda (только **uv**).
