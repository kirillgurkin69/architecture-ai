chmod +x entrypoint.sh
docker compose up -d

curl http://localhost:11434/api/generate -d '{
  "model": "qwen2.5:3b-instruct",
  "prompt": "Привет! Кто такая Циклопендра?"
}'


docker compose down
