# -*- coding: utf-8 -*-
"""
Пример запроса к индексу: кодирует поисковый запрос, ищет топ-N совпадений,
печатает найденные чанки с источниками и позициями.

Использование:
    python query_index.py "ваш поисковый запрос" 5
"""

import sys
from pathlib import Path
import faiss
import orjson
from sentence_transformers import SentenceTransformer

INDEX_PATH = Path("faiss.index")
META_PATH = Path("metadata.jsonl")
MODEL_NAME = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"

DEFAULT_TOP_K = 5


def load_metadata(meta_path: Path):
    """Грузим metadata.jsonl в список; порядок важен (id в FAISS == индекс в этом списке)."""
    metas = []
    with meta_path.open("rb") as f:
        for line in f:
            if not line.strip():
                continue
            metas.append(orjson.loads(line))
    return metas


def main():
    if not INDEX_PATH.exists() or not META_PATH.exists():
        raise SystemExit("Не найдены faiss.index и/или metadata.jsonl. Сначала запустите build_index.py")

    # 1) читаем аргументы
    if len(sys.argv) < 2:
        raise SystemExit("Укажите поисковый запрос аргументом. Пример:\n  python query_index.py \"как настроить X\" 5")

    query_text = sys.argv[1].strip()
    try:
        top_k = int(sys.argv[2]) if len(sys.argv) >= 3 else DEFAULT_TOP_K
    except ValueError:
        top_k = DEFAULT_TOP_K

    # 2) грузим индекс и метаданные
    print("Загружаем индекс и метаданные...")
    index = faiss.read_index(str(INDEX_PATH))
    metas = load_metadata(META_PATH)

    # 3) грузим ту же модель эмбеддингов
    print(f"Загружаем модель эмбеддингов: {MODEL_NAME}")
    model = SentenceTransformer(MODEL_NAME)

    # 4) кодируем запрос (нормализуем — как при построении индекса)
    print(f"Кодируем запрос: «{query_text}»")
    q_emb = model.encode([query_text], normalize_embeddings=True)
    q_emb = q_emb.astype("float32")

    # 5) ищем top_k (cosine similarity через inner product)
    print("Ищем в индексе...")
    scores, idxs = index.search(q_emb, top_k)   # scores.shape = (1, top_k)
    scores = scores[0]
    idxs = idxs[0]

    # 6) печатаем результаты
    print("\n=== РЕЗУЛЬТАТЫ ===")
    for rank, (score, idx) in enumerate(zip(scores, idxs), start=1):
        if idx < 0:
            continue  # если FAISS вернул «пустой» слот
        meta = metas[idx]
        # аккуратно обрезаем текст для предпросмотра
        preview = meta.get("text", "")
        preview = (preview[:400] + "…") if len(preview) > 420 else preview

        print(f"\n[{rank}] score(cosine)≈{float(score):.4f}")
        print(f"Источник: {meta['source_path']}")
        print(f"Заголовок: {meta['title']}")
        print(f"Chunk ID: {meta['chunk_id']}")
        print(f"Диапазон слов: {meta['word_start']}–{meta['word_end']}")
        print(f"Текст чанка:\n{preview}")

    print("\nГотово ✅")


if __name__ == "__main__":
    main()
