from transformers import AutoTokenizer

from app.ingestion import PageDocument
from app.chunking import chunk_documents, MODEL_NAME


def test_chunking():

    documents = [
        PageDocument(
            text="Employee leave policy information. " * 300,
            source="test_policy.pdf",
            page=5
        )
    ]

    chunks = chunk_documents(documents)

    assert len(chunks) > 1

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

    for chunk in chunks:
        assert chunk.text.strip()
        assert chunk.source == "test_policy.pdf"
        assert chunk.page == 5
        assert len(tokenizer.encode(chunk.text)) <= 256


def test_unique_chunk_ids():

    documents = [
        PageDocument(
            text="Employee leave policy information. " * 300,
            source="test_policy.pdf",
            page=5
        )
    ]

    chunks = chunk_documents(documents)

    chunk_ids = [chunk.chunk_id for chunk in chunks]

    assert len(chunk_ids) == len(set(chunk_ids))