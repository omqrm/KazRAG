"""End-to-end RAG orchestration: retrieve -> prompt -> generate."""

import logging

from app.llm.factory import get_llm_client
from app.llm.prompts import SYSTEM_PROMPT, build_user_prompt
from app.retrieval.pipeline import retrieve
from app.schemas import QueryResponse, SourceChunk

logger = logging.getLogger(__name__)

NO_CONTEXT_ANSWER = (
    "No relevant documents were found for this question. / "
    "Бұл сұрақ бойынша сәйкес құжаттар табылмады. / "
    "По данному вопросу не найдено релевантных документов."
)


async def answer_question(question: str, top_k: int | None = None) -> QueryResponse:
    chunks = await retrieve(question, top_k=top_k)

    if not chunks:
        return QueryResponse(answer=NO_CONTEXT_ANSWER, sources=[])

    llm = get_llm_client()
    user_prompt = build_user_prompt(question, chunks)
    answer = await llm.generate(SYSTEM_PROMPT, user_prompt)

    sources = [
        SourceChunk(
            source=chunk.source,
            chunk_index=chunk.chunk_index,
            page=chunk.page,
            text=chunk.text,
            score=chunk.score,
        )
        for chunk in chunks
    ]
    return QueryResponse(answer=answer, sources=sources)
