from langchain_core.documents import Document

from app.ingestion.chunking import split_documents


def test_split_documents_respects_chunk_size():
    text = "A" * 1000
    documents = [Document(page_content=text, metadata={"source": "test.txt"})]

    chunks = split_documents(documents, chunk_size=256, chunk_overlap=32)

    assert len(chunks) > 1
    assert all(len(chunk.page_content) <= 256 for chunk in chunks)
    assert all(chunk.metadata["source"] == "test.txt" for chunk in chunks)


def test_split_documents_overlap_between_consecutive_chunks():
    text = "0123456789" * 50  # 500 chars, no separators for the splitter to use
    documents = [Document(page_content=text, metadata={})]

    chunks = split_documents(documents, chunk_size=100, chunk_overlap=20)

    assert len(chunks) > 1
    assert chunks[0].page_content[-20:] == chunks[1].page_content[:20]


def test_split_documents_smaller_chunk_size_yields_more_chunks():
    text = "word " * 400  # 2000 chars
    documents = [Document(page_content=text, metadata={"source": "doc.txt"})]

    small_chunks = split_documents(documents, chunk_size=256, chunk_overlap=0)
    large_chunks = split_documents(documents, chunk_size=1024, chunk_overlap=0)

    assert len(small_chunks) > len(large_chunks)
