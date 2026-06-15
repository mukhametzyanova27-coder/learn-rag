"""Единая точка конфигурации: пути, top_k, размеры чанков, имена файлов индекса."""

from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

DATA_RAW = ROOT / "data" / "raw"
DATA_PROCESSED = ROOT / "data" / "processed"
DATA_INDEX = ROOT / "data" / "index"

RAW_DATASETS = DATA_RAW / "datasets.json"
DOCUMENTS_JSONL = DATA_PROCESSED / "documents.jsonl"
CHUNKS_JSONL = DATA_PROCESSED / "chunks.jsonl"

VECTORIZER_PKL = DATA_INDEX / "vectorizer.pkl"
MATRIX_NPZ = DATA_INDEX / "matrix.npz"
INDEX_CHUNKS_JSONL = DATA_INDEX / "chunks.jsonl"

# Поиск
TOP_K = 3

# Нарезка
CHUNK_MAX_CHARS = 400
CHUNK_OVERLAP = 50
