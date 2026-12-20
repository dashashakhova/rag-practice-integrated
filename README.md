# RAG · кейс 4

Интегрированная версия проекта по поиску и ответам по базе знаний. Основа — [RAG-Practice v1.0.0](https://github.com/ivanchiginev3/rag-practice/tree/v1.0.0), дополнения — из EvidenceRAG. Сохранены поиск, FastAPI, веб-интерфейс и генерация Qwen3. Добавлены контроль целостности корпуса, проверка явных числовых фактов, скрипт проверки цитат и манифест исходников.

## Запуск

Python 3.11–3.14 для основного режима. Исходная проверка полной модели Qwen3 8B проводилась на RTX 5070 Ti (16 ГБ VRAM) через Ollama. Скорость полной генерации на CPU не подтверждена; можно использовать согласованный OpenAI-совместимый сервер. Для локального стенда исходной версии рекомендованы 16 ГБ RAM и от 8 ГБ свободной VRAM.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
if (-not (Test-Path .env)) { Copy-Item .env.example .env }
ollama pull qwen3:8b
```

Распаковать предоставленный организаторами корпус; пример:

```dotenv
DATA_DIR=./Dataset_A/documents
INDEX_DIR=./index/A
PORT=8000
EXTERNAL_ENABLED=true
EXTERNAL_BASE_URL=https://ru.wikipedia.org/w/api.php
EXTERNAL_TIMEOUT_SEC=5
WIKIMEDIA_CONTACT=
LLM_BACKEND=openai
LLM_BASE_URL=http://127.0.0.1:11434/v1
LLM_MODEL=qwen3:8b
LLM_REASONING_EFFORT=none
LLM_API_KEY=
```

Указать публичный контакт проекта в WIKIMEDIA_CONTACT для Википедии. Для согласованного API задать его URL до /v1, имя модели и ключ; оставить LLM_REASONING_EFFORT пустым. Ключи остаются в .env. Для удалённой LLM используется текст контекста, поэтому допустим только согласованный сервер. Локальные документы не передаются Википедии.

Запуск Ollama (если ещё не запущена), затем:

```powershell
.\.venv\Scripts\python.exe app.py
```

На Linux: `.venv/bin/python app.py`. В другом терминале:

```bash
curl -X POST http://127.0.0.1:8000/index
curl http://127.0.0.1:8000/health
```

[Веб-интерфейс](http://127.0.0.1:8000/) · [Swagger](http://127.0.0.1:8000/docs). Для C можно использовать `start_demo.cmd` с основной локальной Ollama.

## Смена корпуса

`DATA_DIR=./Dataset_B_CLOSED/documents` и новый `INDEX_DIR=./index/B`, затем POST /index. Без перезапуска допускается `{"data_dir":"/path/to/documents"}` в теле POST /index. При следующем старте DATA_DIR должен указывать на этот же корпус. Предыдущий индекс сохраняется при неудачной полной сборке.

При наличии manifest.jsonl в documents/ или рядом проверяются ID и SHA-256. Отсутствие manifest допустимо. Повреждённые или отсутствующие документы отражаются в errors. Снимок сохраняет отпечаток корпуса; старый снимок без отпечатка или изменённый корпус требует переиндексации. Для B ожидается 30 документов за ≤300 с; реальный закрытый B не предоставлен.

## API

- GET /health — статус, готовность индекса, количество документов, режим модели.
- POST /index — синхронное построение, опциональный data_dir.
- POST /ask:

```json
{"question":"Сколько человек вмещает зал «Маяк»?","mode":"local_only","top_k":5}
```

Ответ по контракту: status, answer, sources, retrieved, external_source. Документ — имя DOCX без расширения. retrieved содержит уникальные документы даже при отказе. Необязательное поле grounding_status отражает результат проверки явных чисел и дат, но не гарантирует смысловую корректность ответа. Ошибки модели возвращаются отдельно (HTTP 503/status=error); неподтверждённое значение блокируется.

## Поиск и генерация

Baseline — словарный TF-IDF. Итоговый поиск: взвешенные слова, символьные n-граммы и заголовки (0,52/0,40/0,08), затем отбор фрагментов по пунктам и объектам. Qwen3 формирует ответ с ID предоставленных фрагментов. Ссылки и явные даты проверяются; дополнительный валидатор проверяет числа с распознаваемыми единицами (человек, дни, время, суммы и др.) в процитированном контексте. Он не проверяет все смысловые связи и полноту ответа. Промпт основной модели и параметры поиска исходной версии не менялись.

### Экспериментальный CPU-selector

Опциональный режим из EvidenceRAG: Qwen2.5-0.5B-Instruct на CPU, зафиксированная ревизия `7ae557604adf67be50417f59c2c2f167def9a775`. Выбирает одну точную выдержку, а не генерирует многочастный ответ. Более консервативен; результаты интеграции с реальными весами пока не измерены. Использовать на финале только после проверки качества/таймаутов и согласования конфигурации до freeze.

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-cpu.txt
```

```dotenv
LLM_BACKEND=cpu_selector
MODELS_DIR=./models/hf
```

Предварительная загрузка публичной модели (нужен Интернет; веса в Git не входят):

```powershell
.\.venv\Scripts\python.exe -c "from huggingface_hub import snapshot_download; snapshot_download('Qwen/Qwen2.5-0.5B-Instruct', revision='7ae557604adf67be50417f59c2c2f167def9a775', cache_dir='./models/hf')"
```

Затем запуск app.py, POST /index, проверка `model_ready=true` и `answer_engine=cpu_selector` в /health. Для CPU рекомендуется начать с 8+ ГБ RAM; это ориентир, не измеренный минимальный порог. GPU не требуется. При отсутствии модели — технический сбой, а не молчаливый переход в другой режим. Для основного решения вернуть `LLM_BACKEND=openai`; при пустых LLM_BASE_URL/LLM_MODEL доступен прежний экстрактивный режим без LLM.

## Внешний источник

Wikipedia Action API, только публичная поисковая фраза, выделенная из вопроса. В режиме local_only не вызывается. Для сбоя: EXTERNAL_ENABLED=true и EXTERNAL_BASE_URL=http://127.0.0.1:1, затем перезапуск. При EXTERNAL_ENABLED=false внешний адаптер выключен. Проверить локальный ответ HTTP 200 и external_source.status. Таймаут ограничен пятью секундами. Эвристика фильтра не заменяет DLP; для внешнего поиска вводятся только публичные сведения.

## Оценка и воспроизводимость

Оригинальные метрики Qwen3 [отчёт исходной версии](reports/results.md); результаты интеграции и границы проверок — [integration_audit.md](reports/integration_audit.md). Разметку Dataset A предоставляет заказчик, её и закрытые документы не включаем в этот репозиторий.

```bash
python -m unittest -v test_external
python -m unittest discover -s tests -v
python check_checkpoint.py /path/to/Dataset_A.zip /path/to/eval_questions_A.zip
python release.py --verify
# На запущенном A, после индексации:
python evaluate.py eval_questions_A.jsonl --strategy both --output evaluation/A
python evaluate.py reports/paraphrases.jsonl --strategy final --output evaluation/paraphrases
python scripts/verify_citations.py --data-dir Dataset_A/documents --results evaluation/A/final.jsonl
# На C:
python evaluate.py reports/demo.jsonl --strategy final --repeat 3 --output evaluation/C
```

`evaluate.py` сохраняет JSONL с retrieved, sources, status и временем. `verify_citations.py` сверяет локальные ссылки с исходными DOCX; внешние цитаты не проверяются этим способом. `release.py` фиксирует хеши исходников и версии пакетов. Точная сборка Qwen3/Ollama должна быть зафиксирована на реальном стенде до официального freeze (например, digest из `http://127.0.0.1:11434/api/tags` в configs/model_revisions.json, затем повторно `python release.py`); исходный tag v1.0.0 и его метрики сохранены. После freeze изменяются только разрешённые параметры окружения.

### Ответ и источники

В интерфейсе сначала показываем краткий ответ, затем пояснение и цитаты. Номер в квадратных скобках открывает источник. Для локального документа можно скачать исходный DOCX из активного индекса, для статьи — перейти по ссылке. После смены корпуса старый файл может стать недоступен.

В ответе /ask сохранены answer, sources, retrieved и external_source. Дополнительно возвращаем short_answer и detailed_answer. В sources поле quote содержит выбранный отрывок, если он короче excerpt. Локальная ссылка передаётся в download_url, поле url остаётся null. Для внешних источников используем url. При отказе интерфейс показывает сообщение из answer без блока цитат.

В режиме LLM первое предложение служит кратким ответом. На CPU выбираем предложение из выдержки, для однозначных настроек формата «раздел — пункт» выделяем значение. Для составных вопросов одной выдержки может не хватить. Дополнительного вызова модели нет. Запускаем сервис локально, поскольку он отдаёт документы без авторизации.
