# KazRAG

A multilingual Retrieval-Augmented Generation (RAG) service for **Kazakh and
Russian** documents. Upload PDFs/DOCX, ask questions in Kazakh or Russian,
get answers grounded in the source documents with citations.

## Features

- **Multilingual retrieval** via [`BAAI/bge-m3`](https://huggingface.co/BAAI/bge-m3)
  dense embeddings (strong on Kazakh, Russian and English).
- **Optional cross-encoder reranking** (`BAAI/bge-reranker-v2-m3`) toggled via env var.
- **Pluggable LLM backend**: [Ollama](https://ollama.com) (default, e.g. `qwen2.5`)
  or an OpenAI-compatible [vLLM](https://github.com/vllm-project/vllm) server —
  including [KazLLM](https://huggingface.co/collections/issai/issai-kazllm-10)
  for native Kazakh generation. See [LLM backends](#llm-backends--kazllm).
- **Citations**: every answer is returned together with the source chunks
  (filename, chunk index, page) used to generate it.
- **Qdrant** as the vector store, **Docker Compose** for one-command local deployment.
- **Retrieval evaluation script** (`scripts/evaluate.py`) computing hit@k and MRR
  across different chunk sizes, with/without reranking, on a real Kazakh QA
  benchmark (`scripts/download_dataset.py`).

## Architecture

### Ingestion (offline)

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

### Query (online)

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

## Tech stack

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

## Project structure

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
│   └── quickstart/              # tiny bundled kk/ru demo corpus + dataset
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

## Setup

### Prerequisites

- Docker + Docker Compose
- [Ollama](https://ollama.com) running on the **host** machine
  (`ollama pull qwen2.5` for the default model)
- Python 3.11 (only needed for running things outside Docker, e.g. tests/eval)

### Quick start (Docker Compose)

```bash
cp .env.example .env
# edit .env if needed (model names, chunk size, etc.)

docker compose up --build
```

This starts:

- `api` — the FastAPI app on `http://localhost:8000`
- `qdrant` — vector DB on `http://localhost:6333`

The API talks to Ollama on the host via `http://host.docker.internal:11434`
(already set in `docker-compose.yml`).

### Local development (without Docker)

```bash
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate

pip install -r requirements-dev.txt
cp .env.example .env

# Start Qdrant separately, e.g.:
docker run -p 6333:6333 qdrant/qdrant

uvicorn app.main:app --reload
```

## Configuration

All configuration is via environment variables (see `.env.example`).

| Variable              | Default                     | Description                                             |
|-----------------------|------------------------------|----------------------------------------------------------|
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
| `UPLOAD_DIR`          | `./data/uploads`               | Where uploaded documents are stored                       |

## API

### `POST /ingest`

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

### `POST /query`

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

### `GET /health`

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

## LLM backends & KazLLM

The LLM step is pluggable via `LLM_BACKEND`:

### Option A — Ollama (default)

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
CC BY-NC 4.0). To run it with Ollama:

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

### Option B — vLLM (OpenAI-compatible)

For the original HF weights (e.g. `issai/LLama-3.1-KazLLM-1.0-8B`), serve them
with vLLM instead of converting to GGUF:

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

> Note: `bge-m3` embeddings are used for retrieval regardless of the LLM
> backend — only the final answer-generation step changes.

## Evaluation (retrieval metrics)

`scripts/evaluate.py` ingests a labeled corpus and reports **hit@k** and
**MRR** for `CHUNK_SIZE ∈ {256, 512, 1024}`, optionally with cross-encoder
reranking.

`hit@k` = fraction of questions where a chunk from the correct source
document **and** containing the expected answer keyword(s) appears in the
top-k results; `MRR` = mean reciprocal rank of that chunk; `chunks` = total
chunks indexed for that chunk size.

### Benchmark data

By default it targets a **real Kazakh QA benchmark** derived from
[`Kyrmasch/sKQuAD`](https://huggingface.co/datasets/Kyrmasch/sKQuAD), a
Kazakh reading-comprehension dataset. Generate it locally:

```bash
pip install -r requirements-dev.txt   # adds `datasets`
python scripts/download_dataset.py    # -> eval/corpus/ + eval/dataset.json
```

This picks 400 unique passages (~58k chars) grouped by topic into 11
documents (`eval/corpus/<topic>.txt`), and 120 labeled questions
(`eval/dataset.json`) with answer keywords extracted from the (paraphrased)
sKQuAD answers. The sKQuAD card doesn't state a license, so the generated
corpus/dataset are **gitignored** — only the download script is committed.
Re-run it anytime to regenerate deterministically (`--seed`).

A tiny bundled **quickstart** corpus (4 kk/ru docs, 12 questions) is also
available for a fast smoke test without the download:

```bash
python scripts/evaluate.py --corpus eval/quickstart/corpus --dataset eval/quickstart/dataset.json --skip-reranker
```

### Chunk size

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
(1024), and MRR from 0.97 to 0.84, as chunk size grows. With 11 topic
documents averaging ~5.3k chars each, `chunk_size=1024` packs several
unrelated passages into a single embedding (topic dilution), while
`chunk_size=256` keeps each chunk close to one passage's content, giving a
sharper match to the question. The gap mostly closes by `hit@5` (0.97-0.99
across all sizes) — the right chunk is usually *somewhere* in the top 5,
just ranked lower at larger chunk sizes, which is exactly the gap reranking
is meant to close.

### Reranker on/off

Without `--skip-reranker`, the script also retrieves `RERANK_CANDIDATES=20`
candidates and reranks them with `BAAI/bge-reranker-v2-m3` down to top-5,
printing a second table next to the plain-vector-search one:

```bash
python scripts/evaluate.py
```

This comparison was **deferred** for the numbers above due to local disk
space (the reranker checkpoint is ~2.3 GB and was still downloading). The
model weights are already cached, so once a bit more disk is free, the
command above will fetch the remaining tokenizer files and print the
reranker table. Based on the chunk-size results, expect reranking to help
most at `chunk_size=1024`, where the correct chunk is retrieved often
(hit@5 = 0.97) but ranked outside the top 3 more often (hit@3 = 0.91) —
exactly the rank-1-3 region a cross-encoder reorders.

## Testing

```bash
pip install -r requirements-dev.txt
pytest
```

## License

MIT (this project). Note that `KazLLM` models from ISSAI are distributed
under **CC BY-NC 4.0** (non-commercial).
