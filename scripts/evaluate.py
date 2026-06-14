import argparse
import asyncio
import json
import sys
from pathlib import Path

from qdrant_client import AsyncQdrantClient
from qdrant_client.models import Distance, PointStruct, VectorParams

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))

from app.config import get_settings  # noqa: E402
from app.embeddings.bge_m3 import get_embedder  # noqa: E402
from app.ingestion.chunking import split_documents  # noqa: E402
from app.ingestion.loaders import load_document  # noqa: E402
from app.retrieval.reranker import CrossEncoderReranker  # noqa: E402

DEFAULT_CORPUS_DIR = ROOT_DIR / "eval" / "corpus"
DEFAULT_DATASET_PATH = ROOT_DIR / "eval" / "dataset.json"
CHUNK_SIZES = (256, 512, 1024)
SEARCH_LIMIT = 5
RERANK_CANDIDATES = 20
HIT_AT = (1, 3, 5)
RERANKER_MODEL = "BAAI/bge-reranker-v2-m3"


async def build_collection(client: AsyncQdrantClient, collection_name: str, corpus_dir: Path, chunk_size: int, embedder) -> int:
    """(Re)build a Qdrant collection from corpus_dir using the given chunk size."""
    overlap = chunk_size // 4

    if await client.collection_exists(collection_name):
        await client.delete_collection(collection_name)

    await client.create_collection(
        collection_name=collection_name,
        vectors_config=VectorParams(size=embedder.dimension, distance=Distance.COSINE),
    )

    points = []
    point_id = 0
    for file_path in sorted(corpus_dir.glob("*.txt")):
        documents = load_document(file_path)
        chunks = split_documents(documents, chunk_size, overlap)
        vectors = embedder.embed_documents([chunk.page_content for chunk in chunks])
        for i, (chunk, vector) in enumerate(zip(chunks, vectors)):
            points.append(
                PointStruct(
                    id=point_id,
                    vector=vector,
                    payload={"source": file_path.name, "chunk_index": i, "text": chunk.page_content},
                )
            )
            point_id += 1

    await client.upsert(collection_name=collection_name, points=points)
    return len(points)


def _first_relevant_rank(points, item: dict) -> int | None:
    """Rank (1-based) of the first retrieved chunk that answers `item`, or None."""
    for rank, point in enumerate(points, start=1):
        payload = point.payload or {}
        if payload.get("source") != item["relevant_source"]:
            continue
        text = payload.get("text", "").lower()
        if any(keyword.lower() in text for keyword in item["answer_keywords"]):
            return rank
    return None


async def evaluate_chunk_size(
    client: AsyncQdrantClient,
    collection_name: str,
    dataset: list[dict],
    embedder,
    reranker: CrossEncoderReranker | None,
) -> dict:
    reciprocal_ranks = []
    hits = {k: 0 for k in HIT_AT}

    search_limit = RERANK_CANDIDATES if reranker is not None else SEARCH_LIMIT

    for item in dataset:
        query_vector = embedder.embed_query(item["question"])
        result = await client.query_points(
            collection_name=collection_name,
            query=query_vector,
            limit=search_limit,
            with_payload=True,
        )
        points = result.points

        if reranker is not None and points:
            texts = [p.payload.get("text", "") for p in points]
            order = reranker.rerank(item["question"], texts, top_n=SEARCH_LIMIT)
            points = [points[i] for i in order]

        rank = _first_relevant_rank(points, item)
        reciprocal_ranks.append(1.0 / rank if rank else 0.0)
        for k in HIT_AT:
            if rank is not None and rank <= k:
                hits[k] += 1

    n = len(dataset)
    metrics = {f"hit@{k}": hits[k] / n for k in HIT_AT}
    metrics["mrr"] = sum(reciprocal_ranks) / n
    return metrics


def print_table(title: str, rows: list[list[str]]) -> None:
    columns = ["chunk_size", *(f"hit@{k}" for k in HIT_AT), "MRR", "chunks"]
    print(f"\n{title}")
    print(" | ".join(f"{c:>10}" for c in columns))
    print("-+-".join("-" * 10 for _ in columns))
    for row in rows:
        print(" | ".join(f"{v:>10}" for v in row))


async def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", type=Path, default=DEFAULT_CORPUS_DIR, help="Directory of .txt documents")
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET_PATH, help="Labeled questions JSON file")
    parser.add_argument("--skip-reranker", action="store_true", help="Only run the plain vector-search table")
    args = parser.parse_args()

    if not args.corpus.exists() or not args.dataset.exists():
        print(f"Corpus ({args.corpus}) or dataset ({args.dataset}) not found.")
        print("Run `python scripts/download_dataset.py` to generate the real benchmark,")
        print("or pass --corpus eval/quickstart/corpus --dataset eval/quickstart/dataset.json for the demo corpus.")
        sys.exit(1)

    settings = get_settings()
    embedder = get_embedder()
    reranker = None if args.skip_reranker else CrossEncoderReranker(RERANKER_MODEL)
    client = AsyncQdrantClient(url=settings.qdrant_url)

    dataset = json.loads(args.dataset.read_text(encoding="utf-8"))
    print(f"Corpus: {args.corpus} | Questions: {len(dataset)}")

    base_rows = []
    rerank_rows = []

    try:
        for chunk_size in CHUNK_SIZES:
            collection_name = f"kazrag_eval_{chunk_size}"
            n_chunks = await build_collection(client, collection_name, args.corpus, chunk_size, embedder)

            metrics = await evaluate_chunk_size(client, collection_name, dataset, embedder, reranker=None)
            base_rows.append(
                [str(chunk_size), *(f"{metrics[f'hit@{k}']:.2f}" for k in HIT_AT), f"{metrics['mrr']:.2f}", str(n_chunks)]
            )

            if reranker is not None:
                metrics_r = await evaluate_chunk_size(client, collection_name, dataset, embedder, reranker=reranker)
                rerank_rows.append(
                    [str(chunk_size), *(f"{metrics_r[f'hit@{k}']:.2f}" for k in HIT_AT), f"{metrics_r['mrr']:.2f}", str(n_chunks)]
                )

            await client.delete_collection(collection_name)
    finally:
        await client.close()

    print_table("Without reranker (plain vector search, top-5)", base_rows)
    if rerank_rows:
        print_table(f"With reranker ({RERANKER_MODEL}, top-{RERANK_CANDIDATES} -> rerank -> top-5)", rerank_rows)


if __name__ == "__main__":
    asyncio.run(main())
