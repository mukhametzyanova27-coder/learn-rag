"""Проверка demo-ответа (итерация 6)."""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app.generator import ask


def show(label: str, question: str) -> None:
    print(f"\n--- {label}: «{question}» ---")
    result = ask(question)
    print(f"Ответ:\n{result['answer']}\n")
    print(f"Источников: {len(result['sources'])}")
    for i, src in enumerate(result["sources"], 1):
        print(f"  [{i}] doc_id={src['doc_id']}, score={src['score']:.4f}, name={src['name'][:50]}...")


if __name__ == "__main__":
    show("Есть контекст", "pandas dataframe data analysis")
    show("Есть контекст", "sqlalchemy database orm")
    show("Есть контекст", "requests http library")
    show("Negative", "как приготовить борщ")
