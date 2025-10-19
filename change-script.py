import os
import json
import re
import pymorphy3

morph = pymorphy3.MorphAnalyzer()

# Загрузка мэппинга терминов
with open('terms_map.json', 'r', encoding='utf-8') as f:
    terms_map = json.load(f)

# Приведение слов к нормальной форме
def normalize_word(word):
    return morph.parse(word)[0].normal_form

# Подготовим словарь с нормализованными ключами
normalized_map = {}
for term, replacement in terms_map.items():
    norm = ' '.join(normalize_word(w) for w in term.split())
    normalized_map[norm] = replacement

# Получаем список txt-файлов
txt_files = [f for f in os.listdir('./fs') if f.endswith('.txt')]

for filename in txt_files:
    with open(filename, 'r', encoding='utf-8') as f:
        text = f.read()

    # Разбиваем на токены (слова + пробелы/пунктуация)
    tokens = re.findall(r'\w+|\s+|[^\w\s]', text, flags=re.UNICODE)

    new_tokens = []
    i = 0
    while i < len(tokens):
        token = tokens[i]

        # Проверяем только слова
        if token.isalpha():
            replaced = False

            # Пробуем фразы из 3, 2 и 1 слов (например "Питер Квилл")
            for n in [3, 2, 1]:
                if i + n * 2 - 1 <= len(tokens):  # Учитываем пробелы между словами
                    # Берем только слова
                    word_tokens = []
                    j = i
                    while j < len(tokens) and len(word_tokens) < n:
                        if tokens[j].isalpha():
                            word_tokens.append(tokens[j])
                        j += 1

                    norm_phrase = ' '.join(normalize_word(w) for w in word_tokens)

                    if norm_phrase in normalized_map:
                        new_tokens.append(normalized_map[norm_phrase])
                        # Перескакиваем на конец заменённого блока
                        i = j
                        replaced = True
                        break

            if not replaced:
                new_tokens.append(token)
                i += 1
        else:
            # Просто переносим разделители (пробелы, пунктуацию и т.п.)
            new_tokens.append(token)
            i += 1

    new_text = ''.join(new_tokens)

    with open(filename, 'w', encoding='utf-8') as f:
        f.write(new_text)

print("✅ Морфологическая замена завершена. Пробелы сохранены.")
