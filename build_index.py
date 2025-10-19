# -*- coding: utf-8 -*-
"""
Собираем векторный индекс FAISS для локального RAG.
Модель эмбеддингов: sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2 (384-мерные векторы).

Что делает скрипт:
1) Загружает все .txt из папки knowledge_base/
2) Режет тексты на логически связанные чанки по предложениям (~100–300 слов) с перекрытием
3) Векторизует чанки выбранной моделью
4) Создаёт FAISS-индекс (cosine similarity через inner product + нормализация)
5) Сохраняет:
   - faiss.index         — сам индекс
   - metadata.jsonl      — метаданные по каждому вектору (источник, позиция, текст чанка, пр.)
   - index_info.json     — служебная инфа об индексе/модели/параметрах
"""

import os
import re
from pathlib import Path
from typing import List, Dict, Any, Tuple
import faiss
import orjson
from tqdm import tqdm

from sentence_transformers import SentenceTransformer
from razdel import sentenize

# ------------------------
# ПАРАМЕТРЫ ИНДЕКСА/ЧАНКИНГА
# ------------------------
KB_DIR = Path("knowledge_base")   # откуда берём .txt документы
MODEL_NAME = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"

# Цель по словам в чанке + границы и перекрытие
CHUNK_WORDS_TARGET = 200         # целимся сюда
CHUNK_WORDS_MIN = 100            # минимум, если получается меньше — пробуем допаковать
CHUNK_WORDS_MAX = 300            # максимум, не превышаем
OVERLAP_WORDS = 40               # перекрытие между соседними чанками (для контекста)

# Куда сохраняем артефакты
INDEX_PATH = Path("faiss.index")
META_PATH = Path("metadata.jsonl")  # JSONL: по одной записи на строку; порядок соответствует порядку векторов
INFO_PATH = Path("index_info.json")


# ------------------------
# УТИЛИТЫ
# ------------------------
def read_txt(path: Path) -> str:
    """Считываем текст, пытаясь быть устойчивыми к кодировкам."""
    for enc in ("utf-8", "utf-8-sig", "cp1251"):
        try:
            return path.read_text(encoding=enc)
        except Exception:
            continue
    # если всё плохо, читаем как бинарь и декодируем «как получится»
    return path.read_bytes().decode(errors="ignore")


def normalize_spaces(text: str) -> str:
    """Аккуратно приводим пробелы/переводы строк к «нормальному» виду."""
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    # убираем тройные/длинные переносы, лишние пробелы
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def split_sentences_ru(text: str) -> List[str]:
    """
    Режем по предложениям: razdel даёт хорошие границы для русского.
    Возвращаем список предложений (строк).
    """
    return [s.text.strip() for s in sentenize(text) if s.text.strip()]


def count_words(s: str) -> int:
    """Грубый подсчёт слов (разделяем по whitespace). Достаточно для целеполагания по размеру чанка."""
    return len(s.split())


def chunk_by_sentences(
    sentences: List[str],
    target_words: int = CHUNK_WORDS_TARGET,
    min_words: int = CHUNK_WORDS_MIN,
    max_words: int = CHUNK_WORDS_MAX,
    overlap_words: int = OVERLAP_WORDS
) -> List[Dict[str, Any]]:
    """
    Склеиваем соседние предложения, пока не наберём ~target_words (но не превышая max_words).
    Делаем перекрытие по словам между чанками (overlap_words), чтобы сохранять контекст на границах.

    Возвращает список чанков:
    {
      "text": str,
      "sent_start": int,   # индекс первого предложения чанка
      "sent_end": int,     # индекс ПОСЛЕДНЕГО предложения чанка (включительно)
      "word_start": int,   # порядковый номер первого слова в документе
      "word_end": int      # порядковый номер последнего слова (включительно)
    }
    """
    chunks = []
    i = 0
    total_word_offset = 0  # глобальный счётчик слов по документу
    # заранее посчитаем длины предложений
    sent_word_lens = [count_words(s) for s in sentences]

    # Преобразуем список предложений в плоский список «слов», чтобы правильно считать word_start/word_end
    # (упрощённо — считаем только по split(), без точного учёта пунктуации)
    doc_words = " ".join(sentences).split()

    # Маппинг из индекса предложения -> глобальный word_start для этого предложения
    word_start_for_sent = []
    w_cum = 0
    for wlen in sent_word_lens:
        word_start_for_sent.append(w_cum)
        w_cum += wlen

    while i < len(sentences):
        # Старт нового чанка
        cur_sents = []
        cur_words = 0
        start_sent_idx = i

        # Наращиваем предложения, пока не добьёмся target/min/max
        while i < len(sentences):
            s = sentences[i]
            s_words = sent_word_lens[i]
            # если вообще пусто и это первая, всё равно добавим
            if cur_words == 0:
                cur_sents.append(s)
                cur_words += s_words
                i += 1
                # если сразу перебор — завершаем (редко)
                if cur_words >= min_words and cur_words >= target_words:
                    break
                continue

            # если добавление ещё одного предложения не превышает max — добавляем
            if cur_words + s_words <= max_words:
                cur_sents.append(s)
                cur_words += s_words
                i += 1
                # если уже добрали до target — можно завершать
                if cur_words >= target_words:
                    break
            else:
                # если перебор по max — останавливаемся, чтобы не раздувать чанки
                break

        if not cur_sents:
            # на всякий случай (не должно происходить)
            break

        end_sent_idx = start_sent_idx + len(cur_sents) - 1
        chunk_text = " ".join(cur_sents).strip()

        # Вычислим word_start/word_end по документу
        word_start = word_start_for_sent[start_sent_idx] if start_sent_idx < len(word_start_for_sent) else 0
        # end_sent_idx указывает на последнюю фразу; word_end = старт последнего предложения + его длина - 1
        last_sent_len = sent_word_lens[end_sent_idx] if end_sent_idx < len(sent_word_lens) else 0
        word_end = (word_start_for_sent[end_sent_idx] + last_sent_len - 1) if end_sent_idx < len(word_start_for_sent) else word_start

        chunks.append({
            "text": chunk_text,
            "sent_start": start_sent_idx,
            "sent_end": end_sent_idx,
            "word_start": word_start,
            "word_end": word_end
        })

        # Перекрытие: откатываемся по словам назад примерно на overlap_words
        if overlap_words > 0 and i < len(sentences):
            # сдвигаем i (индекс предложения) назад настолько, чтобы перекрытие по словам было ~ overlap_words
            # находим такой j < i, чтобы разница word_start_for_sent[i] - word_start_for_sent[j] ~ overlap_words
            target_overlap_start_words = max(0, word_start_for_sent[i-1] - overlap_words) if i-1 < len(word_start_for_sent) else 0
            # двигаем j назад, пока не достигнем желаемого перекрытия
            j = i - 1
            while j > 0 and word_start_for_sent[j] > target_overlap_start_words:
                j -= 1
            # новый старт — j (или 0)
            i = max(0, j)
        # иначе продолжаем с текущего i

    return chunks


def iter_txt_files(kb_dir: Path) -> List[Path]:
    """Список всех .txt в папке (рекурсивно)."""
    return sorted([p for p in kb_dir.rglob("*.txt") if p.is_file()])


def guess_title(text: str, fallback: str) -> str:
    """
    Заголовок для документа: первая непустая строка длиной >= 3 символа,
    иначе имя файла без расширения.
    """
    for line in text.splitlines():
        line = line.strip()
        if len(line) >= 3:
            return line[:200]  # ограничим длину заголовка
    return fallback


# ------------------------
# ОСНОВНАЯ ЛОГИКА
# ------------------------
def main():
    assert KB_DIR.exists(), f"Папка {KB_DIR} не найдена"

    # 1) Сканируем базу знаний
    files = iter_txt_files(KB_DIR)
    if not files:
        raise SystemExit("В папке knowledge_base не найдено ни одного .txt")

    print(f"Найдено файлов: {len(files)}")
    data_rows: List[Dict[str, Any]] = []  # будущие записи metadata.jsonl (по порядку = по id вектора)

    # 2) Готовим модель эмбеддингов
    print(f"Загружаем модель эмбеддингов: {MODEL_NAME}")
    model = SentenceTransformer(MODEL_NAME)
    dim = model.get_sentence_embedding_dimension()  # для этой модели: 384
    print(f"Размерность эмбеддингов: {dim}")

    # 3) Режем на чанки и накапливаем тексты чанков
    all_chunks_texts: List[str] = []
    chunk_meta: List[Dict[str, Any]] = []

    print("Чанкуем документы...")
    for fpath in tqdm(files):
        raw = read_txt(fpath)
        text = normalize_spaces(raw)
        title = guess_title(text, fallback=fpath.stem)

        sentences = split_sentences_ru(text)
        if not sentences:
            continue

        chunks = chunk_by_sentences(sentences)
        for local_idx, ch in enumerate(chunks):
            # Подготовим метаинформацию о чанке — пригодится для цитирования
            meta = {
                "source_path": str(fpath.as_posix()),
                "title": title,
                "chunk_id": f"{fpath.stem}__{local_idx}",  # уникальный id внутри файла
                "sent_start": ch["sent_start"],
                "sent_end": ch["sent_end"],
                "word_start": ch["word_start"],
                "word_end": ch["word_end"],
                "text": ch["text"],  # сам текст чанка (чтобы можно было сразу показывать без повторного чтения файла)
            }
            chunk_meta.append(meta)
            all_chunks_texts.append(ch["text"])

    if not all_chunks_texts:
        raise SystemExit("Не удалось сформировать ни одного чанка. Проверьте содержимое текстов.")

    print(f"Всего чанков: {len(all_chunks_texts)}")

    # 4) Считаем эмбеддинги (батчами) и нормализуем для cosine similarity
    print("Считаем эмбеддинги...")
    embeddings = model.encode(
        all_chunks_texts,
        batch_size=64,
        show_progress_bar=True,
        normalize_embeddings=True  # критично: нормализуем, тогда IP = cosine similarity
    )

    # 5) Создаём FAISS-индекс под inner product (так как векторы нормализованы)
    print("Строим FAISS-индекс...")
    index = faiss.IndexFlatIP(dim)
    index.add(embeddings.astype("float32"))

    # 6) Сохраняем индекс и метаданные
    print(f"Сохраняем индекс в {INDEX_PATH} и метаданные в {META_PATH} ...")
    faiss.write_index(index, str(INDEX_PATH))

    # metadata.jsonl: одна строка = один JSON-объект, порядок соответствует порядку векторов
    with META_PATH.open("wb") as f:
        for meta in chunk_meta:
            f.write(orjson.dumps(meta, option=orjson.OPT_APPEND_NEWLINE))

    # service info: чтобы потом не забыть, чем и как строили
    info = {
        "model_name": MODEL_NAME,
        "embedding_dim": dim,
        "similarity": "cosine (через inner product на нормализованных векторах)",
        "chunking": {
            "type": "by_sentences_word_budget",
            "target_words": CHUNK_WORDS_TARGET,
            "min_words": CHUNK_WORDS_MIN,
            "max_words": CHUNK_WORDS_MAX,
            "overlap_words": OVERLAP_WORDS
        },
        "files_indexed": len(files),
        "chunks_total": len(all_chunks_texts)
    }
    INFO_PATH.write_bytes(orjson.dumps(info, option=orjson.OPT_INDENT_2))

    print("Готово ✅")
    print(f"- Индекс: {INDEX_PATH.resolve()}")
    print(f"- Метаданные: {META_PATH.resolve()}")
    print(f"- Инфо: {INFO_PATH.resolve()}")


if __name__ == "__main__":
    main()
