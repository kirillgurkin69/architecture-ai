# architecture-ai

активация виртуального окружения
```
source .venv/bin/activate
```

запуск модели:

```
cd ./lama
docker compose up -d
```

запуск консольного бота

```
python3 rag_qa.py --question "Что такое RAG?" --model qwen2.5:3b-instruct
```

[Решение заданий](./Project_template.md)
