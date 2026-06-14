# KazRAG

![Python 3.11](https://img.shields.io/badge/python-3.11-blue?logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-async-009688?logo=fastapi&logoColor=white)
![Qdrant](https://img.shields.io/badge/vector%20db-Qdrant-DC244C?logo=qdrant&logoColor=white)
![License](https://img.shields.io/badge/license-MIT-green)
![Tests](https://img.shields.io/badge/tests-passing-brightgreen)

Retrieval-Augmented Generation for Kazakh and Russian documents — ask a question, get an answer with citations, not guesses.

- [🇰🇿 Қазақша](#kk)
- [🇷🇺 Русский](#ru)
- [🇬🇧 English](#en)

---

<a name="kk"></a>
## 🇰🇿 Қазақша

### KazRAG деген не?

Қолыңызда қазақша және орысша құжаттар бар делік — PDF, Word файлдары: нұсқаулықтар,
есептер, келісімшарттар, ережелер. Сұрағыңызды қойғанда LLM-нің "ойдан құрастырған"
жауабын емес, дәл сол құжаттардан алынған, қайдан алынғаны көрсетілген жауапты алғыңыз
келеді. KazRAG дәл осыны істейді: құжаттарды бөлікке бөліп, bge-m3 арқылы ендіріп,
Qdrant деректер қорына индекстейді; сұрау келгенде сәйкес бөліктерді тауып, қажет
болса қайта реттейді (rerank) және LLM-ге тек сол контекст негізінде, дереккөзге
сілтеме қойып жауап беруді тапсырады.

### Мүмкіндіктер

- **bge-m3 арқылы көптілді іздеу** — бұл модель қазақ тілін шынымен түсінеді, басқа
  көп "multilingual" модельдер сияқты қазақшаны жай тізімге қосып қойған емес.
- **DOCX кестелерін бұзбай оқитын парсер** — әдеттегі жүктеуіштер бүкіл кестені бір
  мәтін блогына біріктіреді, сондықтан "Қала: Алматы, Халық саны: 2 000 000" деген
  жол басқа жиырма жолмен араласып, ендіру моделі үшін пайдасыз массаға айналады.
  KazRAG-тың жүктеуіші әр кесте жолын жеке құжат ретінде алады және `тақырып: мән`
  жұптарын сақтап қалады (қараңыз: [app/ingestion/loaders.py](app/ingestion/loaders.py)).
- **Ауыстырылатын LLM бэкенді** — әдепкі бойынша Ollama (`qwen2.5`), немесе
  OpenAI-мен үйлесімді кез келген vLLM сервер, соның ішінде қазақша генерация үшін
  KazLLM (төменде "LLM бэкендтері және KazLLM" бөлімін қараңыз).
- **Әр жауап дәйексөзбен келеді** — файл аты, бөлік (chunk) нөмірі, бет нөмірі
  (PDF үшін) және ұқсастық баллы (score).
- **Қосымша cross-encoder reranking** (`bge-reranker-v2-m3`) — бір env айнымалысымен
  қосылады/өшіріледі.
- **Нақты сандары бар бағалау скрипті** — 4 құжаттық ойыншық корпус емес, sKQuAD
  негізінде құрылған 400 үзінді / 120 сұрақтық қазақша QA benchmark-та өлшенген
  hit@k және MRR.

### Архитектура

#### Индекстеу (offline)

```
 PDF / DOCX / TXT
        │
        ▼
 ┌─────────────┐     ┌──────────────────────┐     ┌──────────────┐
 │ Жүктеуіштер │ ──▶ │      Бөліктеу         │ ──▶ │    bge-m3     │
 │ (LangChain) │     │ (chunk_size/overlap)  │     │  ендірулері   │
 └─────────────┘     └──────────────────────┘     └──────┬───────┘
                                                           ▼
                                                     ┌───────────┐
                                                     │  Qdrant   │
                                                     │(векторлар │
                                                     │+ мета-    │
                                                     │деректер)  │
                                                     └───────────┘
```

#### Сұрау (online)

```
   Сұрақ (kk/ru)
        │
        ▼
  bge-m3 ендіру
        │
        ▼
 Qdrant top-k іздеу ──▶ (қосымша) cross-encoder
        │                    қайта реттеу
        │                          │
        └────────────┬─────────────┘
                      ▼
         Алынған контекстпен prompt
                      │
                      ▼
            LLM (Ollama / vLLM)
                      │
                      ▼
   { answer, sources[] } ──▶ FastAPI жауабы
```

### Технологиялар стегі

| Қабат              | Таңдау                                              |
|--------------------|-----------------------------------------------------|
| API                | FastAPI (async), Uvicorn                            |
| Вектор деректер қоры | Qdrant                                             |
| Ендірулер          | `BAAI/bge-m3` (`sentence-transformers` арқылы)      |
| Reranker           | `BAAI/bge-reranker-v2-m3` (cross-encoder, қосымша)  |
| Құжат жүктеу       | LangChain community loaders (PDF, DOCX, TXT)        |
| Бөліктеу           | LangChain `RecursiveCharacterTextSplitter`          |
| LLM беру           | Ollama (әдепкі) немесе vLLM (OpenAI-үйлесімді)       |
| Орналастыру        | Docker Compose                                       |

### Жоба құрылымы

```
kazRag/
├── app/
│   ├── main.py              # FastAPI қосымшасы және маршруттар
│   ├── config.py            # Орта айнымалылары арқылы баптаулар
│   ├── schemas.py            # Pydantic сұрау/жауап модельдері
│   ├── logging_config.py     # Логтау баптаулары
│   ├── ingestion/
│   │   ├── loaders.py         # PDF / DOCX / TXT жүктеуіштер
│   │   ├── chunking.py        # Рекурсивті бөліктеу
│   │   └── pipeline.py        # жүктеу -> бөліктеу -> ендіру -> Qdrant-қа жазу
│   ├── embeddings/
│   │   └── bge_m3.py          # bge-m3 ендіру моделінің оралымы (singleton)
│   ├── retrieval/
│   │   ├── qdrant_store.py     # Qdrant коллекциясын басқару және іздеу
│   │   ├── reranker.py         # Cross-encoder арқылы қайта реттеу
│   │   └── pipeline.py         # ендіру -> іздеу -> (қосымша) reranking
│   ├── llm/
│   │   ├── base.py             # LLMClient интерфейсі
│   │   ├── ollama_client.py    # Ollama бэкенді
│   │   ├── vllm_client.py      # vLLM (OpenAI-үйлесімді) бэкенді
│   │   ├── factory.py          # баптаулар бойынша бэкенд таңдау
│   │   └── prompts.py          # RAG промпт үлгілері (kk/ru/en)
│   └── rag/
│       └── pipeline.py          # толық RAG орекстрациясы
├── scripts/
│   ├── evaluate.py              # retrieval бағалау: hit@k, MRR, reranker қосулы/өшірулі
│   └── download_dataset.py      # eval/corpus + eval/dataset.json құрастыру (нақты қазақша QA жинағынан)
├── eval/
│   ├── corpus/                  # генерацияланған benchmark корпусы (gitignore, download_dataset.py қараңыз)
│   ├── dataset.json             # генерацияланған белгіленген сұрақтар (gitignore)
│   └── quickstart/               # шағын kk/ru демо-корпус + dataset
│       ├── corpus/
│       └── dataset.json
├── tests/
│   ├── test_chunking.py
│   └── test_retrieval.py
├── data/uploads/                # жүктелген құжаттар (volume)
├── docker/Dockerfile
├── docker-compose.yml
├── requirements.txt
├── requirements-dev.txt
├── .env.example
└── README.md
```

### Жылдам бастау

#### Қажеттіліктер

- Docker + Docker Compose
- Хост машинада [Ollama](https://ollama.com) іске қосылған болуы керек
  (әдепкі модельді жүктеу үшін `ollama pull qwen2.5`)
- Python 3.11 (тестілер мен бағалауды Docker-сіз жүргізу үшін ғана қажет)

#### Docker Compose арқылы

```bash
cp .env.example .env
# қажет болса .env файлын өзгертіңіз (модель аттары, chunk size, т.б.)

docker compose up --build
```

Бұл екі контейнерді қосады:

- `qdrant` — вектор деректер қоры, `http://localhost:6333`
- `api` — FastAPI қосымшасы, `http://localhost:8000`

API хосттағы Ollama-ға `http://host.docker.internal:11434` арқылы жетеді
(`docker-compose.yml`-де орнатылған). **Бірінші сұрау** кезінде bge-m3 моделі
(~2 ГБ) контейнер ішіне жүктеледі, сондықтан алғашқы `/ingest` немесе `/query`
сұрауы бір-екі минутқа созылуы мүмкін — одан кейін ол кэште қалады.

#### Жергілікті дамыту (Docker-сіз)

```bash
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate

pip install -r requirements-dev.txt
cp .env.example .env

# Qdrant-ты бөлек қосыңыз, мысалы:
docker run -p 6333:6333 qdrant/qdrant

uvicorn app.main:app --reload
```

`http://localhost:8000/docs` мекенжайында интерактивті API құжаттамасы (Swagger UI)
ашылады.

### Баптаулар

Барлық баптаулар орта айнымалылары арқылы беріледі (қараңыз: `.env.example`).

| Айнымалы              | Әдепкі мәні                   | Сипаттама                                                  |
|-----------------------|--------------------------------|--------------------------------------------------------------|
| `QDRANT_URL`          | `http://localhost:6333`        | Qdrant мекенжайы                                              |
| `QDRANT_COLLECTION`   | `kazrag_documents`              | Коллекция аты                                                 |
| `EMBEDDING_MODEL`     | `BAAI/bge-m3`                   | sentence-transformers ендіру моделі                          |
| `EMBEDDING_DEVICE`    | `cpu`                           | `cpu` немесе `cuda`                                           |
| `CHUNK_SIZE`          | `512`                           | Бөлік өлшемі (таңбамен)                                       |
| `CHUNK_OVERLAP`       | `64`                            | Бөліктер арасындағы қабат (overlap)                          |
| `TOP_K`               | `5`                             | Qdrant-тан алынатын бөліктер саны                            |
| `USE_RERANKER`        | `false`                         | Cross-encoder reranking қосу                                  |
| `RERANKER_MODEL`      | `BAAI/bge-reranker-v2-m3`       | Cross-encoder моделі                                          |
| `RERANK_TOP_N`        | `3`                             | Reranking-тен кейін қалатын бөліктер саны                    |
| `LLM_BACKEND`         | `ollama`                        | `ollama` немесе `vllm`                                        |
| `LLM_MODEL`           | `qwen2.5`                       | Бэкенд беретін модель аты                                     |
| `OLLAMA_BASE_URL`     | `http://localhost:11434`        | Ollama REST мекенжайы                                         |
| `VLLM_BASE_URL`       | `http://localhost:8001/v1`      | vLLM (OpenAI-үйлесімді) мекенжайы                            |
| `LLM_TEMPERATURE`     | `0.1`                           | Генерация температурасы                                       |
| `LLM_MAX_TOKENS`      | `1024`                          | Генерацияланатын токендердің шегі                             |
| `LLM_REQUEST_TIMEOUT` | `120`                           | LLM сұрауының timeout мәні (секунд)                          |
| `UPLOAD_DIR`          | `./data/uploads`                | Жүктелген құжаттар сақталатын жер                            |

### API

#### `POST /ingest`

Құжатты жүктеу және индекстеу (PDF, DOCX немесе TXT).

```bash
curl -X POST http://localhost:8000/ingest \
  -F "file=@/path/to/document.pdf"
```

```json
{
  "filename": "document.pdf",
  "chunks_indexed": 42
}
```

#### `POST /query`

Қазақша немесе орысша сұрақ қою.

```bash
curl -X POST http://localhost:8000/query \
  -H "Content-Type: application/json" \
  -d '{"question": "Қазақстанның астанасы қай қала?"}'
```

```json
{
  "answer": "Қазақстанның астанасы — Астана қаласы [1].",
  "sources": [
    {
      "source": "document.pdf",
      "chunk_index": 3,
      "page": 1,
      "text": "Астана — Қазақстан Республикасының астанасы...",
      "score": 0.87
    }
  ]
}
```

`top_k` параметрін (1-50) сұрау денесіне қосып, әдепкі `TOP_K`-ты үстінен жаза
аласыз: `{"question": "...", "top_k": 10}`.

#### `GET /health`

```bash
curl http://localhost:8000/health
```

```json
{
  "status": "ok",
  "qdrant": "ok",
  "llm": "ok"
}
```

### LLM бэкендтері және KazLLM

LLM қадамы `LLM_BACKEND` арқылы ауыстырылады:

#### A нұсқасы — Ollama (әдепкі)

```bash
ollama pull qwen2.5
```

`.env`:
```
LLM_BACKEND=ollama
LLM_MODEL=qwen2.5
OLLAMA_BASE_URL=http://localhost:11434
```

**KazLLM-ді Ollama арқылы қосу**: ISSAI KazLLM-нің GGUF нұсқасын жариялаған
([`issai/LLama-3.1-KazLLM-1.0-8B-GGUF4`](https://huggingface.co/issai/LLama-3.1-KazLLM-1.0-8B-GGUF4),
**CC BY-NC 4.0** — коммерциялық емес лицензия). Ollama-да қосу үшін:

```bash
# жоғарыдағы реподан .gguf файлын жүктеп алыңыз, содан кейін:
cat > Modelfile <<'EOF'
FROM ./llama-3.1-kazllm-1.0-8b-q4_k_m.gguf
EOF

ollama create kazllm-8b -f Modelfile
ollama run kazllm-8b
```

Содан кейін `.env`-де `LLM_MODEL=kazllm-8b` орнатыңыз. Ollama GGUF метадеректерінен
chat үлгісін (template) автоматты анықтай алмаса, `Modelfile`-ге Llama-3.1
instruct форматына сай `TEMPLATE` блогын қосыңыз.

#### B нұсқасы — vLLM (OpenAI-үйлесімді)

Түпнұсқа HF салмақтарын (мысалы, `issai/LLama-3.1-KazLLM-1.0-8B`) GGUF-ке
түрлендірудің орнына vLLM арқылы беруге болады:

```bash
pip install vllm
vllm serve issai/LLama-3.1-KazLLM-1.0-8B --port 8001
```

`.env`:
```
LLM_BACKEND=vllm
LLM_MODEL=issai/LLama-3.1-KazLLM-1.0-8B
VLLM_BASE_URL=http://localhost:8001/v1
```

> bge-m3 ендірулері LLM бэкендіне қарамастан іздеу үшін бірдей қолданылады —
> тек соңғы, жауап генерациялау қадамы өзгереді.

**Адал ескерту**: KazLLM қазақша грамматика мен сөз қолданысын `qwen2.5` немесе
`llama3.2` сияқты жалпы модельдерден жақсырақ ұстайды, бірақ ол үлкенірек модель
және CPU-де баяуырақ жұмыс істейді. Сонымен қатар, `[1]`, `[2]` түріндегі
дәйексөз форматын промпт арнайы KazLLM үшін бапталмаған, сондықтан production-ға
қоспас бұрын тексеріп алыңыз.

### Бағалау (іздеу метрикалары)

`scripts/evaluate.py` белгіленген корпусты индекстейді және `CHUNK_SIZE ∈ {256,
512, 1024}` үшін **hit@k** пен **MRR** есептейді, қосымша cross-encoder
reranking-пен де.

`hit@k` — дұрыс дереккөз құжатынан алынған **және** күтілетін жауап кілт
сөзін(дерін) қамтитын бөлік top-k нәтижеде кездесетін сұрақтардың үлесі;
`MRR` — сол бөліктің орташа кері рангі; `chunks` — сол chunk size үшін
индекстелген барлық бөліктер саны.

#### Benchmark деректері

Әдепкі бойынша скрипт [`Kyrmasch/sKQuAD`](https://huggingface.co/datasets/Kyrmasch/sKQuAD)
негізінде құрылған **нақты қазақша QA benchmark-ты** қолданады. Оны жергілікті
түрде жасау үшін:

```bash
pip install -r requirements-dev.txt   # `datasets` кітапханасын қосады
python scripts/download_dataset.py    # -> eval/corpus/ + eval/dataset.json
```

Бұл 400 бірегей үзінді (~58 мың таңба) алып, оларды тақырып бойынша 11 құжатқа
топтайды (`eval/corpus/<topic>.txt`), және 120 белгіленген сұрақ
(`eval/dataset.json`) жазады — жауап кілт сөздері sKQuAD-тың (парафразаланған)
жауаптарынан шығарылған. sKQuAD картасында лицензия көрсетілмеген, сондықтан
генерацияланған корпус/dataset **gitignore-ге қосылған** — тек жүктеу скрипті
ғана committed. Кез келген уақытта қайта жасай аласыз (`--seed` арқылы
детерминирленген).

Жүктеуді істемей жылдам тексеру үшін шағын **quickstart** корпус та бар (4 kk/ru
құжат, 12 сұрақ):

```bash
python scripts/evaluate.py --corpus eval/quickstart/corpus --dataset eval/quickstart/dataset.json --skip-reranker
```

#### Бөлік өлшемі (chunk size)

```bash
python scripts/evaluate.py --skip-reranker
```

```
Without reranker (plain vector search, top-5)
chunk_size |      hit@1 |      hit@3 |      hit@5 |        MRR |     chunks
-----------+------------+------------+------------+------------+-----------
       256 |       0.95 |       0.99 |       0.99 |       0.97 |        336
       512 |       0.88 |       0.97 |       0.99 |       0.92 |        156
      1024 |       0.77 |       0.91 |       0.97 |       0.84 |         78
```

Бұл жерде **кішірек бөліктер жақсырақ табылады**: hit@1 256-да 0.95-тен
1024-те 0.77-ге дейін, MRR 0.97-ден 0.84-ке дейін түседі. 11 тақырыптық
құжаттың әрқайсысы орташа ~5.3 мың таңба, сондықтан `chunk_size=1024` бірнеше
бөлек тақырыпты бір ендіруге сыйғызып жібереді (тақырыптар араласады), ал
`chunk_size=256` әр бөлікті бір үзіндіге жақын ұстап, сұраққа дәлірек сәйкес
келеді. Бірақ hit@5-те айырмашылық азаяды (барлық өлшемдерде 0.97-0.99) —
яғни дұрыс бөлік top-5-те бар, тек жоғары емес — мұны reranker түзетуге
арналған.

#### Reranker: қосулы/өшірулі

`--skip-reranker` болмаса, скрипт `RERANK_CANDIDATES=20` кандидат алып,
оларды `BAAI/bge-reranker-v2-m3` арқылы top-5-ке дейін қайта реттейді және
екінші кестені шығарады:

```bash
python scripts/evaluate.py
```

Жоғарыдағы сандар үшін бұл салыстыру **кейінге қалдырылды** — жергілікті
дискідегі орын тапшылығынан (reranker checkpoint-і ~2.3 ГБ). Модель салмақтары
қазір кэште бар, сондықтан дискіде орын босаған соң жоғарыдағы команда
қалған токенайзер файлдарын жүктеп алып, reranker кестесін шығарады. Chunk
size нәтижелеріне қарап, reranker `chunk_size=1024`-те ең көп пайда береді деп
күтуге болады — онда дұрыс бөлік жиі табылады (hit@5 = 0.97), бірақ top-3-тен
тыс жатады (hit@3 = 0.91), ал бұл дәл cross-encoder түзететін аралық.

#### Кесте құжаттары үшін бөлік өлшемі

DOCX жүктеуіші кесте жолдарын бөлек құжаттарға бөліп жатыр, сондықтан көп
бөлігі құрылымдалған кестелерден тұратын құжаттарды индекстесеңіз,
`CHUNK_SIZE=128-256` қойыңыз. Кестенің әр жолы (`тақырып: мән`) әдетте
30-150 таңба ғана — chunk_size үлкен болғанымен жолдар бір-біріне
қосылмайды, оның пайдасы аз. Бірақ кейбір жол ерекше ұзын болса, кішірек
chunk_size бөлгіш (splitter) `тақырып: мән` жұбын чанк шекарасынан бөліп
тастамайтынына көмектеседі — әйтпесе сұрақ нақ сол санға қатысты болғанда,
"мән" өзінің "тақырыбынсыз" қалып қояды. Прозаға бай құжаттар (есептер,
мақалалар, нұсқаулықтар) үшін `chunk_size=512` (әдепкі) жақсы баланс береді:
жоғарыдағы benchmark hit@1-дің 256-да 0.95-тен 512-де 0.88-ге дейін
түсетінін көрсетеді, бірақ 512 LLM-ге әр дәйексөз үшін көбірек контекст
береді — ал дұрыс бөлік top-5-те қалай болғанда да бар (hit@5 ≥ 0.99).

### Үлес қосу / Дамыту

```bash
pip install -r requirements-dev.txt
pytest
```

Бағалауды толық қайта жүргізу:

```bash
python scripts/download_dataset.py
python scripts/evaluate.py --skip-reranker   # дискіде орын аз болса
```

Жаңа LLM бэкенді қосу үшін `app/llm/base.py`-дегі `LLMClient` интерфейсін
(`generate()` және `health()`) іске асырып, `app/llm/<backend>_client.py`
файлын жасаңыз және оны `app/llm/factory.py`-де жаңа `LLM_BACKEND` мәніне
тіркеңіз.

### Лицензия

MIT (осы жоба). `KazLLM` модельдерін ISSAI **CC BY-NC 4.0** (коммерциялық
емес) лицензиясымен таратады. `eval/` benchmark-ы [`Kyrmasch/sKQuAD`](https://huggingface.co/datasets/Kyrmasch/sKQuAD)
негізінде құрылған; оның лицензиясы көрсетілмеген, сондықтан генерацияланған
деректер репозиторийге қосылмаған.

---

<a name="ru"></a>
## 🇷🇺 Русский

### Что такое KazRAG?

У вас есть документы на казахском и русском — PDF, Word: инструкции, отчёты,
договоры, регламенты. Вы задаёте вопрос и хотите получить ответ, собранный из
этих документов, с указанием, откуда именно он взят — а не то, что модель
придумала сама. KazRAG делает именно это: разбивает документы на чанки,
кодирует их через bge-m3 и индексирует в Qdrant; при запросе находит
релевантные чанки, при необходимости переранжирует их и просит LLM ответить
только на основе этого контекста, с указанием источников.

### Возможности

- **Многоязычный поиск через bge-m3** — модель реально понимает казахский,
  а не просто помечена как "multilingual" с казахским языком для галочки.
- **Парсер таблиц DOCX, который не уничтожает структуру** — большинство
  загрузчиков сливают всю таблицу в один текстовый блок, и строка вида
  "Город: Алматы, Население: 2 000 000" оказывается перемешана с двадцатью
  другими строками, а эмбеддинг становится бесполезным. Загрузчик KazRAG
  индексирует каждую строку таблицы как отдельный документ и сохраняет пары
  `заголовок: значение` (см. [app/ingestion/loaders.py](app/ingestion/loaders.py)).
- **Подключаемый LLM-бэкенд** — Ollama по умолчанию (`qwen2.5`), либо любой
  OpenAI-совместимый сервер vLLM, включая KazLLM для генерации на казахском
  (см. раздел "LLM-бэкенды и KazLLM" ниже).
- **Цитаты в каждом ответе** — имя файла, индекс чанка, номер страницы (для
  PDF) и score близости.
- **Опциональный cross-encoder reranking** (`bge-reranker-v2-m3`) —
  включается/выключается одной переменной окружения.
- **Скрипт оценки с реальными цифрами** — не игрушечный корпус из 4
  документов, а hit@k и MRR на бенчмарке из 400 отрывков / 120 вопросов на
  казахском, собранном из sKQuAD.

### Архитектура

#### Индексация (offline)

```
 PDF / DOCX / TXT
        │
        ▼
 ┌─────────────┐     ┌──────────────────────┐     ┌──────────────┐
 │  Загрузчики │ ──▶ │       Чанкер          │ ──▶ │    bge-m3     │
 │ (LangChain) │     │ (chunk_size/overlap)  │     │  эмбеддинги   │
 └─────────────┘     └──────────────────────┘     └──────┬───────┘
                                                           ▼
                                                     ┌───────────┐
                                                     │  Qdrant   │
                                                     │ (векторы  │
                                                     │ + мета-   │
                                                     │  данные)  │
                                                     └───────────┘
```

#### Запрос (online)

```
   Вопрос (kk/ru)
        │
        ▼
  bge-m3 эмбеддинг
        │
        ▼
 Qdrant top-k поиск ──▶ (опционально) cross-encoder
        │                       rerank
        │                          │
        └────────────┬─────────────┘
                      ▼
        Промпт с найденным контекстом
                      │
                      ▼
            LLM (Ollama / vLLM)
                      │
                      ▼
   { answer, sources[] } ──▶ ответ FastAPI
```

### Стек технологий

| Слой              | Решение                                              |
|-------------------|-------------------------------------------------------|
| API               | FastAPI (async), Uvicorn                              |
| Векторная БД      | Qdrant                                                 |
| Эмбеддинги        | `BAAI/bge-m3` через `sentence-transformers`           |
| Reranker          | `BAAI/bge-reranker-v2-m3` (cross-encoder, опционально)|
| Загрузка документов | LangChain community loaders (PDF, DOCX, TXT)        |
| Чанкинг           | LangChain `RecursiveCharacterTextSplitter`            |
| LLM               | Ollama (по умолчанию) или vLLM (OpenAI-совместимый)   |
| Оркестрация       | Docker Compose                                         |

### Структура проекта

```
kazRag/
├── app/
│   ├── main.py              # FastAPI-приложение и роуты
│   ├── config.py            # Настройки через переменные окружения
│   ├── schemas.py            # Pydantic-модели запросов/ответов
│   ├── logging_config.py     # Настройка логирования
│   ├── ingestion/
│   │   ├── loaders.py         # Загрузчики PDF / DOCX / TXT
│   │   ├── chunking.py        # Рекурсивный разбиватель текста
│   │   └── pipeline.py        # загрузка -> чанкинг -> эмбеддинг -> запись в Qdrant
│   ├── embeddings/
│   │   └── bge_m3.py          # обёртка над bge-m3 (singleton)
│   ├── retrieval/
│   │   ├── qdrant_store.py     # управление коллекцией Qdrant и поиск
│   │   ├── reranker.py         # cross-encoder reranking
│   │   └── pipeline.py         # эмбеддинг -> поиск -> (опционально) rerank
│   ├── llm/
│   │   ├── base.py             # интерфейс LLMClient
│   │   ├── ollama_client.py    # бэкенд Ollama
│   │   ├── vllm_client.py      # бэкенд vLLM (OpenAI-совместимый)
│   │   ├── factory.py          # выбор бэкенда из настроек
│   │   └── prompts.py          # шаблоны промптов (kk/ru/en)
│   └── rag/
│       └── pipeline.py          # полная RAG-оркестрация
├── scripts/
│   ├── evaluate.py              # оценка retrieval: hit@k, MRR, reranker on/off
│   └── download_dataset.py      # сборка eval/corpus + eval/dataset.json из реального казахского QA-датасета
├── eval/
│   ├── corpus/                  # сгенерированный benchmark-корпус (gitignore, см. download_dataset.py)
│   ├── dataset.json             # сгенерированные размеченные вопросы (gitignore)
│   └── quickstart/               # маленький демо-корпус kk/ru + dataset
│       ├── corpus/
│       └── dataset.json
├── tests/
│   ├── test_chunking.py
│   └── test_retrieval.py
├── data/uploads/                # загруженные документы (volume)
├── docker/Dockerfile
├── docker-compose.yml
├── requirements.txt
├── requirements-dev.txt
├── .env.example
└── README.md
```

### Быстрый старт

#### Требования

- Docker + Docker Compose
- [Ollama](https://ollama.com), запущенная на хост-машине
  (`ollama pull qwen2.5` для модели по умолчанию)
- Python 3.11 (нужен только для запуска тестов/eval без Docker)

#### Через Docker Compose

```bash
cp .env.example .env
# при необходимости поправьте .env (имена моделей, chunk size и т.д.)

docker compose up --build
```

Поднимутся два контейнера:

- `qdrant` — векторная БД, `http://localhost:6333`
- `api` — FastAPI-приложение, `http://localhost:8000`

API обращается к Ollama на хосте через `http://host.docker.internal:11434`
(уже прописано в `docker-compose.yml`). **На первый запрос** bge-m3 (~2 ГБ)
скачается внутрь контейнера, поэтому первый `/ingest` или `/query` займёт
минуту-другую — дальше модель остаётся в кэше контейнера.

#### Локальная разработка (без Docker)

```bash
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate

pip install -r requirements-dev.txt
cp .env.example .env

# Поднимите Qdrant отдельно, например:
docker run -p 6333:6333 qdrant/qdrant

uvicorn app.main:app --reload
```

Интерактивная документация API (Swagger UI) — `http://localhost:8000/docs`.

### Конфигурация

Вся конфигурация — через переменные окружения (см. `.env.example`).

| Переменная            | По умолчанию                  | Описание                                                  |
|-----------------------|--------------------------------|--------------------------------------------------------------|
| `QDRANT_URL`          | `http://localhost:6333`        | Адрес Qdrant                                                  |
| `QDRANT_COLLECTION`   | `kazrag_documents`              | Имя коллекции                                                 |
| `EMBEDDING_MODEL`     | `BAAI/bge-m3`                   | Модель эмбеддингов (sentence-transformers)                   |
| `EMBEDDING_DEVICE`    | `cpu`                           | `cpu` или `cuda`                                              |
| `CHUNK_SIZE`          | `512`                           | Размер чанка в символах                                       |
| `CHUNK_OVERLAP`       | `64`                            | Перекрытие между чанками                                      |
| `TOP_K`               | `5`                             | Сколько чанков забирать из Qdrant                            |
| `USE_RERANKER`        | `false`                         | Включить cross-encoder reranking                              |
| `RERANKER_MODEL`      | `BAAI/bge-reranker-v2-m3`       | Модель reranker'а                                             |
| `RERANK_TOP_N`        | `3`                             | Сколько чанков оставлять после reranking                     |
| `LLM_BACKEND`         | `ollama`                        | `ollama` или `vllm`                                           |
| `LLM_MODEL`           | `qwen2.5`                       | Имя модели для выбранного бэкенда                            |
| `OLLAMA_BASE_URL`     | `http://localhost:11434`        | REST-адрес Ollama                                             |
| `VLLM_BASE_URL`       | `http://localhost:8001/v1`      | Адрес vLLM (OpenAI-совместимый)                              |
| `LLM_TEMPERATURE`     | `0.1`                           | Температура генерации                                         |
| `LLM_MAX_TOKENS`      | `1024`                          | Максимум токенов в ответе                                     |
| `LLM_REQUEST_TIMEOUT` | `120`                           | Таймаут запроса к LLM (секунды)                              |
| `UPLOAD_DIR`          | `./data/uploads`                | Куда сохраняются загруженные документы                        |

### API

#### `POST /ingest`

Загрузка и индексация документа (PDF, DOCX или TXT).

```bash
curl -X POST http://localhost:8000/ingest \
  -F "file=@/path/to/document.pdf"
```

```json
{
  "filename": "document.pdf",
  "chunks_indexed": 42
}
```

#### `POST /query`

Вопрос на казахском или русском.

```bash
curl -X POST http://localhost:8000/query \
  -H "Content-Type: application/json" \
  -d '{"question": "Қазақстанның астанасы қай қала?"}'
```

```json
{
  "answer": "Қазақстанның астанасы — Астана қаласы [1].",
  "sources": [
    {
      "source": "document.pdf",
      "chunk_index": 3,
      "page": 1,
      "text": "Астана — Қазақстан Республикасының астанасы...",
      "score": 0.87
    }
  ]
}
```

В теле запроса можно передать `top_k` (1-50), чтобы переопределить `TOP_K`
по умолчанию: `{"question": "...", "top_k": 10}`.

#### `GET /health`

```bash
curl http://localhost:8000/health
```

```json
{
  "status": "ok",
  "qdrant": "ok",
  "llm": "ok"
}
```

### LLM-бэкенды и KazLLM

LLM-шаг переключается через `LLM_BACKEND`:

#### Вариант A — Ollama (по умолчанию)

```bash
ollama pull qwen2.5
```

`.env`:
```
LLM_BACKEND=ollama
LLM_MODEL=qwen2.5
OLLAMA_BASE_URL=http://localhost:11434
```

**KazLLM через Ollama**: ISSAI публикует GGUF-сборку KazLLM
([`issai/LLama-3.1-KazLLM-1.0-8B-GGUF4`](https://huggingface.co/issai/LLama-3.1-KazLLM-1.0-8B-GGUF4),
**CC BY-NC 4.0** — некоммерческая лицензия). Чтобы запустить её в Ollama:

```bash
# скачайте .gguf-файл из репозитория выше, затем:
cat > Modelfile <<'EOF'
FROM ./llama-3.1-kazllm-1.0-8b-q4_k_m.gguf
EOF

ollama create kazllm-8b -f Modelfile
ollama run kazllm-8b
```

Затем укажите `LLM_MODEL=kazllm-8b` в `.env`. Если Ollama не может определить
chat-шаблон из метаданных GGUF, добавьте в `Modelfile` блок `TEMPLATE` по
формату Llama-3.1 instruct.

#### Вариант B — vLLM (OpenAI-совместимый)

Оригинальные веса HF (например, `issai/LLama-3.1-KazLLM-1.0-8B`) можно
запускать через vLLM без конвертации в GGUF:

```bash
pip install vllm
vllm serve issai/LLama-3.1-KazLLM-1.0-8B --port 8001
```

`.env`:
```
LLM_BACKEND=vllm
LLM_MODEL=issai/LLama-3.1-KazLLM-1.0-8B
VLLM_BASE_URL=http://localhost:8001/v1
```

> Эмбеддинги bge-m3 используются для поиска независимо от LLM-бэкенда —
> меняется только финальный шаг генерации ответа.

**Честно о минусах**: KazLLM на казахском действительно даёт более естественную
грамматику и формулировки, чем общие модели типа `qwen2.5` или `llama3.2`, но
это более крупная модель и на CPU она заметно медленнее. Промпт с форматом
цитирования (`[1]`, `[2]`) не тестировался специально под KazLLM — перед
продакшеном проверьте, что модель его соблюдает.

### Оценка качества (метрики retrieval)

`scripts/evaluate.py` индексирует размеченный корпус и считает **hit@k** и
**MRR** для `CHUNK_SIZE ∈ {256, 512, 1024}`, опционально с cross-encoder
reranking.

`hit@k` — доля вопросов, для которых чанк из правильного исходного документа
**и** содержащий нужное ключевое слово(а) ответа попадает в top-k результатов;
`MRR` — средний обратный ранг такого чанка; `chunks` — общее число чанков,
проиндексированных для данного размера.

#### Данные бенчмарка

По умолчанию скрипт использует **реальный казахский QA-бенчмарк**, собранный
из [`Kyrmasch/sKQuAD`](https://huggingface.co/datasets/Kyrmasch/sKQuAD).
Сгенерировать его локально:

```bash
pip install -r requirements-dev.txt   # добавляет `datasets`
python scripts/download_dataset.py    # -> eval/corpus/ + eval/dataset.json
```

Скрипт берёт 400 уникальных отрывков (~58 тыс. символов), группирует их по
темам в 11 документов (`eval/corpus/<topic>.txt`) и пишет 120 размеченных
вопросов (`eval/dataset.json`) — ключевые слова ответа извлечены из
(перефразированных) ответов sKQuAD. В карточке датасета лицензия не указана,
поэтому сгенерированные корпус и dataset **в gitignore** — в репозиторий
попадает только скрипт загрузки. Запускайте его повторно для воспроизводимой
(`--seed`) регенерации.

Для быстрой проверки без скачивания есть маленький **quickstart**-корпус
(4 документа kk/ru, 12 вопросов):

```bash
python scripts/evaluate.py --corpus eval/quickstart/corpus --dataset eval/quickstart/dataset.json --skip-reranker
```

#### Размер чанка

```bash
python scripts/evaluate.py --skip-reranker
```

```
Without reranker (plain vector search, top-5)
chunk_size |      hit@1 |      hit@3 |      hit@5 |        MRR |     chunks
-----------+------------+------------+------------+------------+-----------
       256 |       0.95 |       0.99 |       0.99 |       0.97 |        336
       512 |       0.88 |       0.97 |       0.99 |       0.92 |        156
      1024 |       0.77 |       0.91 |       0.97 |       0.84 |         78
```

**Чем меньше чанк, тем лучше поиск** на этом бенчмарке: hit@1 падает с 0.95
(256) до 0.77 (1024), MRR — с 0.97 до 0.84. В среднем документ по теме — это
~5.3 тыс. символов; при `chunk_size=1024` в один эмбеддинг попадает сразу
несколько разных отрывков (темы перемешиваются), а при `chunk_size=256` чанк
ближе к одному конкретному отрывку и точнее соответствует вопросу. Разница
почти исчезает к hit@5 (0.97-0.99 везде) — нужный чанк почти всегда есть в
топ-5, просто стоит ниже, и именно для этого нужен reranker.

#### Reranker: включен/выключен

Без `--skip-reranker` скрипт также забирает `RERANK_CANDIDATES=20`
кандидатов и переранжирует их через `BAAI/bge-reranker-v2-m3` до top-5,
выводя вторую таблицу рядом с первой:

```bash
python scripts/evaluate.py
```

Для цифр выше это сравнение **отложено** — на диске не было места под
reranker-чекпоинт (~2.3 ГБ). Веса модели уже в кэше, так что как только
освободится немного места, эта же команда докачает оставшиеся файлы
токенизатора и выведет таблицу с reranker'ом. Судя по результатам по
размеру чанка, больше всего reranker должен помочь на `chunk_size=1024`,
где нужный чанк находится часто (hit@5 = 0.97), но часто за пределами топ-3
(hit@3 = 0.91) — это ровно тот диапазон, который перестраивает cross-encoder.

#### Размер чанка для документов с таблицами

Загрузчик DOCX уже разбивает каждую строку таблицы на отдельный документ,
поэтому если вы индексируете в основном таблицы (прайс-листы, графики,
параметры), ставьте `CHUNK_SIZE=128-256`. Строка таблицы (`заголовок:
значение`) обычно занимает 30-150 символов — большой chunk_size не помогает,
строки всё равно не склеиваются друг с другом. Но если какая-то строка
неожиданно длинная, маленький chunk_size не даст сплиттеру разрезать пару
`заголовок: значение` посередине — иначе вопрос про конкретное число
останется без своего "заголовка". Для текстовых документов (отчёты, статьи,
инструкции) `chunk_size=512` (по умолчанию) — лучший баланс: бенчмарк выше
показывает падение hit@1 с 0.95 (256) до 0.88 (512), но 512 даёт LLM больше
контекста на каждую цитату, а нужный чанк всё равно почти всегда в топ-5
(hit@5 ≥ 0.99).

### Разработка

```bash
pip install -r requirements-dev.txt
pytest
```

Полный прогон оценки:

```bash
python scripts/download_dataset.py
python scripts/evaluate.py --skip-reranker   # если мало места на диске
```

Чтобы добавить новый LLM-бэкенд: реализуйте интерфейс `LLMClient`
(`app/llm/base.py` — методы `generate()` и `health()`), создайте
`app/llm/<backend>_client.py` и зарегистрируйте его в `app/llm/factory.py`
под новым значением `LLM_BACKEND`.

### Лицензия

MIT (этот проект). Модели `KazLLM` от ISSAI распространяются по лицензии
**CC BY-NC 4.0** (некоммерческая). Бенчмарк в `eval/` собран из
[`Kyrmasch/sKQuAD`](https://huggingface.co/datasets/Kyrmasch/sKQuAD) — его
лицензия не указана, поэтому сгенерированные данные не включены в репозиторий.

---

<a name="en"></a>
## 🇬🇧 English

### What is KazRAG?

Say you've got a pile of PDFs and Word docs in Kazakh and Russian — manuals,
reports, contracts, policies. You ask a question and want an answer pulled
from those actual files, with a pointer to where it came from — not an LLM's
best guess. That's what KazRAG does: it chunks and embeds your documents with
bge-m3 into Qdrant, and at query time retrieves the relevant chunks, optionally
reranks them, and asks an LLM to answer using only that context, citing its
sources.

### Features

- **Multilingual retrieval via bge-m3** — embeddings that actually work on
  Kazakh, not an English model with "multilingual" stamped on the box.
- **A DOCX table parser that doesn't destroy tables** — most loaders flatten
  a whole table into one text blob, so "City: Almaty, Population: 2,000,000"
  ends up mashed together with twenty other rows and the embedding is
  useless. KazRAG's loader treats each table row as its own document and
  keeps `header: value` pairs intact (see
  [app/ingestion/loaders.py](app/ingestion/loaders.py)).
- **Pluggable LLM backend** — Ollama by default (`qwen2.5`), or any
  OpenAI-compatible vLLM server, including KazLLM for native Kazakh
  generation (see "LLM backends & KazLLM" below).
- **Citations on every answer** — source filename, chunk index, page number
  (for PDFs), and the retrieval score.
- **Optional cross-encoder reranking** (`bge-reranker-v2-m3`) — one env var
  to turn on or off.
- **An evaluation script with real numbers** — hit@k and MRR on a
  400-passage / 120-question Kazakh QA benchmark built from sKQuAD, not a
  4-document toy corpus.

### Architecture

#### Ingestion (offline)

```
 PDF / DOCX / TXT
        │
        ▼
  ┌────────────┐     ┌──────────────────┐     ┌─────────────┐
  │  Loaders   │ ──▶ │  Recursive chunker │ ──▶ │   bge-m3     │
  │ (LangChain)│     │ (chunk_size/overlap)│    │  embeddings  │
  └────────────┘     └──────────────────┘     └──────┬──────┘
                                                       ▼
                                                  ┌─────────┐
                                                  │ Qdrant  │
                                                  │ (vectors│
                                                  │ + meta) │
                                                  └─────────┘
```

#### Query (online)

```
  Question (kk/ru)
        │
        ▼
   bge-m3 embed
        │
        ▼
  Qdrant top-k search ──▶ (optional) cross-encoder rerank
        │                                  │
        └──────────────┬───────────────────┘
                        ▼
              Prompt with retrieved context
                        │
                        ▼
                  LLM (Ollama / vLLM)
                        │
                        ▼
            { answer, sources[] }  ──▶ FastAPI response
```

### Tech stack

| Layer            | Choice                                              |
|------------------|-----------------------------------------------------|
| API              | FastAPI (async), Uvicorn                            |
| Vector DB        | Qdrant                                               |
| Embeddings       | `BAAI/bge-m3` via `sentence-transformers`           |
| Reranker         | `BAAI/bge-reranker-v2-m3` (cross-encoder, optional) |
| Document loading | LangChain community loaders (PDF, DOCX, TXT)        |
| Chunking         | LangChain `RecursiveCharacterTextSplitter`          |
| LLM serving      | Ollama (default) or vLLM (OpenAI-compatible)        |
| Orchestration    | Docker Compose                                       |

### Project structure

```
kazRag/
├── app/
│   ├── main.py              # FastAPI app & routes
│   ├── config.py            # Settings via environment variables
│   ├── schemas.py            # Pydantic request/response models
│   ├── logging_config.py     # Logging setup
│   ├── ingestion/
│   │   ├── loaders.py         # PDF / DOCX / TXT loaders
│   │   ├── chunking.py        # Recursive text splitter wrapper
│   │   └── pipeline.py        # load -> chunk -> embed -> upsert into Qdrant
│   ├── embeddings/
│   │   └── bge_m3.py          # bge-m3 embedding model wrapper (singleton)
│   ├── retrieval/
│   │   ├── qdrant_store.py     # Qdrant collection management & search
│   │   ├── reranker.py         # Cross-encoder reranking
│   │   └── pipeline.py         # embed -> search -> (optional) rerank
│   ├── llm/
│   │   ├── base.py             # LLMClient interface
│   │   ├── ollama_client.py    # Ollama backend
│   │   ├── vllm_client.py      # vLLM (OpenAI-compatible) backend
│   │   ├── factory.py          # backend selection from config
│   │   └── prompts.py          # RAG prompt templates (kk/ru/en)
│   └── rag/
│       └── pipeline.py          # full RAG orchestration
├── scripts/
│   ├── evaluate.py              # retrieval eval: hit@k, MRR, reranker on/off
│   └── download_dataset.py      # build eval/corpus + eval/dataset.json from a real Kazakh QA dataset
├── eval/
│   ├── corpus/                  # generated benchmark corpus (gitignored, see download_dataset.py)
│   ├── dataset.json             # generated labeled questions (gitignored)
│   └── quickstart/               # tiny bundled kk/ru demo corpus + dataset
│       ├── corpus/
│       └── dataset.json
├── tests/
│   ├── test_chunking.py
│   └── test_retrieval.py
├── data/uploads/                # uploaded documents (mounted volume)
├── docker/Dockerfile
├── docker-compose.yml
├── requirements.txt
├── requirements-dev.txt
├── .env.example
└── README.md
```

### Quick start

#### Prerequisites

- Docker + Docker Compose
- [Ollama](https://ollama.com) running on the **host** machine
  (`ollama pull qwen2.5` for the default model)
- Python 3.11 (only needed for running things outside Docker, e.g. tests/eval)

#### Docker Compose

```bash
cp .env.example .env
# edit .env if needed (model names, chunk size, etc.)

docker compose up --build
```

This starts two containers:

- `qdrant` — vector DB on `http://localhost:6333`
- `api` — the FastAPI app on `http://localhost:8000`

The API talks to Ollama on the host via `http://host.docker.internal:11434`
(already set in `docker-compose.yml`). **On the first request**, bge-m3
(~2GB) gets downloaded into the container, so the first `/ingest` or `/query`
call will take a minute or two — after that it's cached for the life of the
container.

#### Local development (without Docker)

```bash
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate

pip install -r requirements-dev.txt
cp .env.example .env

# Start Qdrant separately, e.g.:
docker run -p 6333:6333 qdrant/qdrant

uvicorn app.main:app --reload
```

Interactive API docs (Swagger UI) at `http://localhost:8000/docs`.

### Configuration

All configuration is via environment variables (see `.env.example`).

| Variable              | Default                     | Description                                             |
|-----------------------|------------------------------|------------------------------------------------------------|
| `QDRANT_URL`          | `http://localhost:6333`      | Qdrant endpoint                                          |
| `QDRANT_COLLECTION`   | `kazrag_documents`            | Collection name                                          |
| `EMBEDDING_MODEL`     | `BAAI/bge-m3`                  | Sentence-transformers embedding model                   |
| `EMBEDDING_DEVICE`    | `cpu`                          | `cpu` or `cuda`                                          |
| `CHUNK_SIZE`          | `512`                          | Chunk size in characters                                 |
| `CHUNK_OVERLAP`       | `64`                           | Overlap between chunks                                   |
| `TOP_K`               | `5`                            | Number of chunks retrieved from Qdrant                   |
| `USE_RERANKER`        | `false`                        | Enable cross-encoder reranking                           |
| `RERANKER_MODEL`      | `BAAI/bge-reranker-v2-m3`      | Cross-encoder model                                       |
| `RERANK_TOP_N`        | `3`                            | Number of chunks kept after reranking                    |
| `LLM_BACKEND`         | `ollama`                       | `ollama` or `vllm`                                       |
| `LLM_MODEL`           | `qwen2.5`                      | Model name served by the backend                         |
| `OLLAMA_BASE_URL`     | `http://localhost:11434`       | Ollama REST endpoint                                      |
| `VLLM_BASE_URL`       | `http://localhost:8001/v1`     | vLLM OpenAI-compatible endpoint                           |
| `LLM_TEMPERATURE`     | `0.1`                          | Sampling temperature                                      |
| `LLM_MAX_TOKENS`      | `1024`                         | Max tokens generated                                      |
| `LLM_REQUEST_TIMEOUT` | `120`                          | LLM request timeout (seconds)                            |
| `UPLOAD_DIR`          | `./data/uploads`               | Where uploaded documents are stored                       |

### API reference

#### `POST /ingest`

Upload and index a document (PDF, DOCX or TXT).

```bash
curl -X POST http://localhost:8000/ingest \
  -F "file=@/path/to/document.pdf"
```

```json
{
  "filename": "document.pdf",
  "chunks_indexed": 42
}
```

#### `POST /query`

Ask a question in Kazakh or Russian.

```bash
curl -X POST http://localhost:8000/query \
  -H "Content-Type: application/json" \
  -d '{"question": "Қазақстанның астанасы қай қала?"}'
```

```json
{
  "answer": "Қазақстанның астанасы — Астана қаласы [1].",
  "sources": [
    {
      "source": "document.pdf",
      "chunk_index": 3,
      "page": 1,
      "text": "Астана — Қазақстан Республикасының астанасы...",
      "score": 0.87
    }
  ]
}
```

You can pass `top_k` (1-50) in the request body to override the default
`TOP_K`: `{"question": "...", "top_k": 10}`.

#### `GET /health`

```bash
curl http://localhost:8000/health
```

```json
{
  "status": "ok",
  "qdrant": "ok",
  "llm": "ok"
}
```

### LLM backends & KazLLM

The LLM step is pluggable via `LLM_BACKEND`:

#### Option A — Ollama (default)

```bash
ollama pull qwen2.5
```

`.env`:
```
LLM_BACKEND=ollama
LLM_MODEL=qwen2.5
OLLAMA_BASE_URL=http://localhost:11434
```

**Using KazLLM via Ollama**: ISSAI publishes a GGUF build of KazLLM
([`issai/LLama-3.1-KazLLM-1.0-8B-GGUF4`](https://huggingface.co/issai/LLama-3.1-KazLLM-1.0-8B-GGUF4),
**CC BY-NC 4.0** — non-commercial). To run it with Ollama:

```bash
# download a .gguf file from the repo above, then:
cat > Modelfile <<'EOF'
FROM ./llama-3.1-kazllm-1.0-8b-q4_k_m.gguf
EOF

ollama create kazllm-8b -f Modelfile
ollama run kazllm-8b
```

Then set `LLM_MODEL=kazllm-8b` in `.env`. If Ollama can't infer the chat
template from the GGUF metadata, add a `TEMPLATE` block to the `Modelfile`
following the Llama-3.1 instruct format.

#### Option B — vLLM (OpenAI-compatible)

For the original HF weights (e.g. `issai/LLama-3.1-KazLLM-1.0-8B`), serve
them with vLLM instead of converting to GGUF:

```bash
pip install vllm
vllm serve issai/LLama-3.1-KazLLM-1.0-8B --port 8001
```

`.env`:
```
LLM_BACKEND=vllm
LLM_MODEL=issai/LLama-3.1-KazLLM-1.0-8B
VLLM_BASE_URL=http://localhost:8001/v1
```

> `bge-m3` embeddings are used for retrieval regardless of the LLM backend —
> only the final answer-generation step changes.

**Honest trade-off**: KazLLM produces noticeably more natural Kazakh grammar
and phrasing than general models like `qwen2.5` or `llama3.2`, but it's a
larger model and runs slower on CPU. The `[1]`/`[2]` citation format in the
prompt wasn't tuned specifically for KazLLM, so check that it actually
follows it before relying on it in production.

### Evaluation

`scripts/evaluate.py` ingests a labeled corpus and reports **hit@k** and
**MRR** for `CHUNK_SIZE ∈ {256, 512, 1024}`, optionally with cross-encoder
reranking.

`hit@k` = fraction of questions where a chunk from the correct source
document **and** containing the expected answer keyword(s) appears in the
top-k results; `MRR` = mean reciprocal rank of that chunk; `chunks` = total
chunks indexed for that chunk size.

#### Benchmark data

By default it targets a **real Kazakh QA benchmark** derived from
[`Kyrmasch/sKQuAD`](https://huggingface.co/datasets/Kyrmasch/sKQuAD), a Kazakh
reading-comprehension dataset. Generate it locally:

```bash
pip install -r requirements-dev.txt   # adds `datasets`
python scripts/download_dataset.py    # -> eval/corpus/ + eval/dataset.json
```

This picks 400 unique passages (~58k chars), groups them by topic into 11
documents (`eval/corpus/<topic>.txt`), and writes 120 labeled questions
(`eval/dataset.json`) with answer keywords extracted from the (paraphrased)
sKQuAD answers. The sKQuAD card doesn't state a license, so the generated
corpus/dataset are **gitignored** — only the download script is committed.
Re-run it anytime to regenerate deterministically (`--seed`).

A tiny bundled **quickstart** corpus (4 kk/ru docs, 12 questions) is also
available for a fast smoke test without the download:

```bash
python scripts/evaluate.py --corpus eval/quickstart/corpus --dataset eval/quickstart/dataset.json --skip-reranker
```

#### Chunk size

```bash
python scripts/evaluate.py --skip-reranker
```

```
Without reranker (plain vector search, top-5)
chunk_size |      hit@1 |      hit@3 |      hit@5 |        MRR |     chunks
-----------+------------+------------+------------+------------+-----------
       256 |       0.95 |       0.99 |       0.99 |       0.97 |        336
       512 |       0.88 |       0.97 |       0.99 |       0.92 |        156
      1024 |       0.77 |       0.91 |       0.97 |       0.84 |         78
```

**Smaller chunks retrieve better here**: hit@1 drops from 0.95 (256) to 0.77
(1024), and MRR from 0.97 to 0.84, as chunk size grows. The 11 topic documents
average ~5.3k chars each, so `chunk_size=1024` packs several unrelated
passages into a single embedding (topic dilution), while `chunk_size=256`
keeps each chunk close to one passage's content — a sharper match to the
question. The gap mostly closes by hit@5 (0.97-0.99 across all sizes): the
right chunk is usually *somewhere* in the top 5, just ranked lower at larger
chunk sizes, which is exactly the gap reranking is meant to close.

#### Reranker on/off

Without `--skip-reranker`, the script also retrieves `RERANK_CANDIDATES=20`
candidates and reranks them with `BAAI/bge-reranker-v2-m3` down to top-5,
printing a second table next to the plain-vector-search one:

```bash
python scripts/evaluate.py
```

This comparison was **deferred** for the numbers above due to local disk
space (the reranker checkpoint is ~2.3GB). The model weights are already
cached, so once a bit more disk is free, the command above will fetch the
remaining tokenizer files and print the reranker table. Based on the
chunk-size results, expect reranking to help most at `chunk_size=1024`, where
the correct chunk is retrieved often (hit@5 = 0.97) but ranked outside the
top 3 (hit@3 = 0.91) — exactly the rank-1-3 region a cross-encoder reorders.

#### Chunk size for table-heavy documents

The DOCX loader already splits each table row into its own document, so if
most of what you're indexing is structured tables (price lists, schedules,
spec sheets), set `CHUNK_SIZE=128-256`. A table row (`header: value` lines) is
usually 30-150 characters — a larger chunk_size doesn't help, rows don't get
merged across chunks either way. But if some row is unusually long, a smaller
chunk_size keeps the splitter from cutting a `header: value` pair across a
chunk boundary, which would leave a question about that specific number
without its label. For prose-heavy documents (reports, articles, manuals),
`chunk_size=512` (the default) is the better trade-off: the benchmark above
shows hit@1 dropping from 0.95 (256) to 0.88 (512), but 512 gives the LLM more
context per citation, and the right chunk is still almost always in the top 5
either way (hit@5 ≥ 0.99).

### Development

```bash
pip install -r requirements-dev.txt
pytest
```

Re-run the full evaluation:

```bash
python scripts/download_dataset.py
python scripts/evaluate.py --skip-reranker   # if disk space is tight
```

To add a new LLM backend: implement the `LLMClient` interface
(`app/llm/base.py` — `generate()` and `health()`), add
`app/llm/<backend>_client.py`, and register it in `app/llm/factory.py` under
a new `LLM_BACKEND` value.

### License

MIT (this project). `KazLLM` models from ISSAI are distributed under
**CC BY-NC 4.0** (non-commercial). The `eval/` benchmark is derived from
[`Kyrmasch/sKQuAD`](https://huggingface.co/datasets/Kyrmasch/sKQuAD) — its
license isn't stated, so the generated data isn't included in this
repository.
