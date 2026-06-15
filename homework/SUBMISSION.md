# Submission

## Ссылка на репозиторий с заданием
- Repo URL: `<ВСТАВЬТЕ ССЫЛКУ НА ВАШ РЕПОЗИТОРИЙ>`

## Автор
- ФИО / ник: `<укажите>`

## Комментарий
RAG повторён на собственных данных — описаниях пакетов **PyPI** (вместо жалоб
потребителей из эталона). Источник: список топ-пакетов `hugovk/top-pypi-packages`
+ публичный JSON API PyPI; сбор воспроизводим (`scripts/prepare_datasets.py`).

- **448 записей** в `datasets.json` → **1920 чанков** после нарезки (уровень «отлично»).
- Полный pipeline: ingest → chunking → TF-IDF index → retrieval → demo-answer → Streamlit UI.
- **3 demo-вопроса** с ответами и источниками + **1 negative** с корректным отказом.
- **12 тестов** pytest (green), включая собственный тест на биграммы.
- Улучшение **реализовано**: TF-IDF `ngram_range=(1,2)` + `sublinear_tf` + `min_df=2`
  (см. `homework/IMPROVEMENTS.md`).
