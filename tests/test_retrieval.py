from app.retrieval.pipeline import RetrievedChunk, retrieve


class FakePoint:
    def __init__(self, payload, score):
        self.payload = payload
        self.score = score


class FakeEmbedder:
    def embed_query(self, text):
        return [0.0, 0.0, 0.0]


class FakeStore:
    def __init__(self, points):
        self._points = points

    async def search(self, vector, limit):
        return self._points[:limit]


class FakeReranker:
    def __init__(self, order):
        self._order = order

    def rerank(self, query, passages, top_n):
        return self._order[:top_n]


def _make_points():
    return [
        FakePoint({"source": "a.pdf", "chunk_index": 0, "page": 1, "text": "first chunk"}, 0.9),
        FakePoint({"source": "a.pdf", "chunk_index": 1, "page": 1, "text": "second chunk"}, 0.8),
        FakePoint({"source": "b.pdf", "chunk_index": 0, "page": None, "text": "third chunk"}, 0.7),
    ]


async def test_retrieve_without_reranker_returns_top_k_in_order():
    store = FakeStore(_make_points())
    embedder = FakeEmbedder()

    chunks = await retrieve("question", top_k=2, embedder=embedder, store=store, reranker=None)

    assert [c.text for c in chunks] == ["first chunk", "second chunk"]
    assert chunks[0].source == "a.pdf"
    assert chunks[0].score == 0.9


async def test_retrieve_with_reranker_reorders_and_limits():
    store = FakeStore(_make_points())
    embedder = FakeEmbedder()
    # Reranker ranks candidate 2 ("third chunk") first, then candidate 0 ("first chunk").
    reranker = FakeReranker(order=[2, 0])

    chunks = await retrieve("question", top_k=5, embedder=embedder, store=store, reranker=reranker)

    assert [c.text for c in chunks] == ["third chunk", "first chunk"]


async def test_to_chunk_handles_missing_payload_fields():
    store = FakeStore([FakePoint({}, 0.5)])
    embedder = FakeEmbedder()

    chunks = await retrieve("question", top_k=1, embedder=embedder, store=store, reranker=None)

    assert chunks == [RetrievedChunk(source="unknown", chunk_index=-1, page=None, text="", score=0.5)]
