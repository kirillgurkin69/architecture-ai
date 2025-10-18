# -*- coding: utf-8 -*-
"""
Надёжный RAG MVP:
- Явные логи каждого шага.
- Проверка доступности Ollama по /api/tags перед генерацией.
- Понятные таймауты (быстрый connect timeout и щедрый read timeout).
- Аргументы командной строки (--question, --model, --host, --top-k и пр.).
- Опция --dry-run, чтобы увидеть собранный промпт без запроса к LLM.

Примеры:
  python rag_qa.py --question "Что такое RAG?" --model qwen2.5:3b-instruct
  python rag_qa.py --dry-run --question "Как настроить компонент X?"

Если не указать --question, скрипт спросит его в консоли.
"""

import os
import sys
import time
import argparse
from pathlib import Path
from typing import List, Dict, Any, Tuple

import requests
import orjson
import faiss
from sentence_transformers import SentenceTransformer

# ------------------------
# Пути и дефолты
# ------------------------
INDEX_PATH = Path("faiss.index")
META_PATH = Path("metadata.jsonl")
EMBED_MODEL_NAME = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"

DEFAULT_TOP_K = 5
DEFAULT_MIN_SCORE = 0.2
DEFAULT_MAX_CHARS_PER_CHUNK = 800

DEFAULT_OLLAMA_HOST = os.getenv("OLLAMA_HOST", "http://localhost:11434")
DEFAULT_OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "qwen2.5:3b-instruct")
LLM_TEMPERATURE = 0.2
LLM_MAX_TOKENS = 768

CONNECT_TIMEOUT_SEC = 5      # таймаут установления TCP-соединения
READ_TIMEOUT_SEC = 600       # таймаут чтения ответа (CPU-инференс может быть долгим)

# ------------------------
# Утилиты
# ------------------------
def log(msg: str) -> None:
    print(msg, flush=True)

def load_metadata(meta_path: Path) -> List[Dict[str, Any]]:
    metas: List[Dict[str, Any]] = []
    with meta_path.open("rb") as f:
        for line in f:
            s = line.strip()
            if not s:
                continue
            metas.append(orjson.loads(s))
    return metas

def ensure_index_files() -> None:
    if not INDEX_PATH.exists():
        raise SystemExit("❌ Не найден faiss.index. Сначала запустите build_index.py")
    if not META_PATH.exists():
        raise SystemExit("❌ Не найден metadata.jsonl. Сначала запустите build_index.py")

def embed_query(model: SentenceTransformer, text: str):
    vec = model.encode([text], normalize_embeddings=True)
    return vec.astype("float32")

def search_top_k(index: faiss.Index, query_vec, k: int) -> Tuple[List[float], List[int]]:
    scores, idxs = index.search(query_vec, k)
    return list(map(float, scores[0])), list(map(int, idxs[0]))

def shorten(text: str, limit: int) -> str:
    if len(text) <= limit:
        return text
    return text[:limit].rstrip() + "…"

def build_prompt(question: str, contexts: List[Dict[str, Any]]) -> str:
    header = (
        "Ты — помощник по базе знаний, который сначала размышляет, а потом отвечает. Всегда пиши свои шаги. Отвечай на русском.\n"
        "Используй только приведённые ниже фрагменты (КОНТЕКСТ), не придумывай фактов.\n"
        "Если ответа нет в контексте — честно скажи «Я не знаю».\n"
        "В конце приведи список источников в формате: [chunk_id] (файл, диапазон слов).\n"
        "Будь краток и по делу.Пример:\n"
        "Q: Кто такая Циклопендра?\n"
        "A: Циклопендра - это инопланетянка, дочь Фантазера.\n"
        "kb-2__6 (knowledge_base/kb-2.txt, 840-1040)\n"
    )
    ctx_lines = []
    for i, c in enumerate(contexts, start=1):
        ctx_lines.append(
            f"[{i}] CHUNK_ID: {c['chunk_id']}\n"
            f"SOURCE: {c['source_path']}\n"
            f"RANGE(words): {c['word_start']}-{c['word_end']}\n"
            f"TEXT:\n{c['text_clean']}\n"
        )
    context_block = "\n".join(ctx_lines)
    user_block = (
        f"ВОПРОС ПОЛЬЗОВАТЕЛЯ:\n{question}\n\n"
        f"ТВОЯ ЗАДАЧА:\n"
        f"- Дай точный и короткий ответ по КОНТЕКСТУ выше.\n"
        f"- Если ответа нет — скажи «Я не знаю».\n"
        f"- В конце обязательно укажи использованные [chunk_id].\n"
    )
    return header + "\nКОНТЕКСТ:\n" + context_block + "\n" + user_block

def check_ollama_ready(host: str, max_wait_sec: int = 60) -> bool:
    """
    Пингуем /api/tags до готовности или истечения таймаута.
    Возвращает True, если API отвечает.
    """
    url = host.rstrip("/") + "/api/tags"
    start = time.time()
    while True:
        try:
            r = requests.get(url, timeout=(CONNECT_TIMEOUT_SEC, 10))
            if r.ok:
                return True
        except requests.RequestException:
            pass
        if time.time() - start > max_wait_sec:
            return False
        time.sleep(1)

def call_ollama(model: str, prompt: str, host: str) -> str:
    """
    Генерация через Ollama /api/generate (без стриминга, с явными таймаутами).
    """
    url = host.rstrip("/") + "/api/generate"
    payload = {
        "model": model,
        "prompt": prompt,
        "stream": False,
        "options": {
            "temperature": LLM_TEMPERATURE,
            "num_predict": LLM_MAX_TOKENS
        }
    }
    r = requests.post(url, json=payload, timeout=(CONNECT_TIMEOUT_SEC, READ_TIMEOUT_SEC))
    r.raise_for_status()
    data = r.json()
    return data.get("response", "").strip()

# ------------------------
# Основной сценарий
# ------------------------
def main():
    parser = argparse.ArgumentParser(description="RAG QA (FAISS + Ollama)")
    parser.add_argument("--question", "-q", type=str, help="Вопрос пользователя")
    parser.add_argument("--top-k", type=int, default=DEFAULT_TOP_K, help="Сколько чанков брать в контекст")
    parser.add_argument("--min-score", type=float, default=DEFAULT_MIN_SCORE, help="Порог косинусной близости")
    parser.add_argument("--max-chars", type=int, default=DEFAULT_MAX_CHARS_PER_CHUNK, help="Обрезка текста чанка")
    parser.add_argument("--model", type=str, default=DEFAULT_OLLAMA_MODEL, help="Имя модели Ollama")
    parser.add_argument("--host", type=str, default=DEFAULT_OLLAMA_HOST, help="Хост Ollama, напр. http://localhost:11434")
    parser.add_argument("--dry-run", action="store_true", help="Только собрать и вывести промпт, без вызова LLM")
    args = parser.parse_args()

    # 0) Вопрос
    question = args.question
    if not question:
        # Если не передали флагом — спросим у пользователя (чтобы не «висело молча»).
        log("Введите ваш вопрос (и нажмите Enter): ")
        question = sys.stdin.readline().strip()

    if not question:
        raise SystemExit("❌ Пустой вопрос. Пример: python rag_qa.py --question \"Как установить компонент X?\"")

    # 1) Проверка файлов индекса
    ensure_index_files()

    # 2) Загрузка индекса/метаданных
    log("📦 Загружаем индекс и метаданные…")
    index = faiss.read_index(str(INDEX_PATH))
    metas = load_metadata(META_PATH)
    log(f"   Индекс: {INDEX_PATH} | Метаданные: {len(metas)} записей")

    # 3) Модель эмбеддингов
    log(f"🧠 Загружаем эмбеддер: {EMBED_MODEL_NAME}")
    embedder = SentenceTransformer(EMBED_MODEL_NAME)

    # 4) Поиск релевантных чанков
    log(f"🔎 Кодируем запрос и ищем top-{args.top_k} (min_score={args.min_score})…")
    q_vec = embed_query(embedder, question)
    scores, idxs = search_top_k(index, q_vec, args.top_k)

    contexts: List[Dict[str, Any]] = []
    for score, idx in zip(scores, idxs):
        if idx < 0 or score < args.min_score:
            continue
        m = metas[idx]
        text_clean = m.get("text", "").replace("\n", " ").strip()
        text_clean = shorten(text_clean, args.max_chars)
        contexts.append({**m, "score": score, "text_clean": text_clean})

    if not contexts:
        log("⚠️  Не найдено релевантных фрагментов (все ниже порога). Попробуйте переформулировать вопрос.")
        return

    # 5) Сборка промпта
    log("🧩 Формируем промпт…")
    prompt = build_prompt(question, contexts)

    if args.dry_run:
        log("\n===== DRY RUN: СФОРМИРОВАННЫЙ ПРОМПТ =====\n")
        print(prompt)
        log("\n===== КОНЕЦ DRY RUN =====")
        return

    # 6) Проверка доступности Ollama
    log(f"🔌 Проверяем доступность Ollama на {args.host} …")
    if not check_ollama_ready(args.host, max_wait_sec=30):
        raise SystemExit(f"❌ Ollama API недоступно на {args.host}. Проверь, запущен ли контейнер и порт 11434.")

    # 7) Вызов LLM
    log(f"🤖 Вызываем модель '{args.model}' (это может занять время на CPU)…")
    try:
        answer = call_ollama(args.model, prompt, args.host)
    except requests.RequestException as e:
        raise SystemExit(f"❌ Ошибка вызова Ollama: {e}")

    # 8) Вывод ответа и источников
    log("\n=== ОТВЕТ МОДЕЛИ ===\n")
    print(answer)

    log("\n=== ИСПОЛЬЗОВАННЫЕ ИСТОЧНИКИ ===")
    for c in contexts:
        log(f"- [{c['chunk_id']}] {c['source_path']} (слова {c['word_start']}-{c['word_end']}), score≈{c['score']:.3f}")


if __name__ == "__main__":
    main()
