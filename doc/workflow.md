# Workflow — как запускать и проверять

## Установка
```bash
uv venv
uv sync
```

## Полный прогон
```bash
# 1. (опционально) пересобрать датасет с PyPI
uv run python scripts/prepare_datasets.py --limit 450

# 2. собрать индекс: ingest + chunk + TF-IDF
uv run python scripts/build_index.py

# 3. UI
uv run streamlit run app/main.py    # http://localhost:8501
```

## Проверка из консоли
```bash
uv run pytest tests/ -v              # тесты
uv run python scripts/check_retrieval.py   # итерация 5: поиск
uv run python scripts/check_generator.py   # итерация 6: ответ + отказ
```

## Цикл изменения данных
Изменили `data/raw/datasets.json` → снова `build_index.py` → перезапуск UI.
`data/processed/` и `data/index/` пересобираются и не коммитятся.
