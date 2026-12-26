import numpy as np
import pytest

from app.chunking import Chunk
from app.vector_store import VectorStore


@pytest.fixture
def sample_chunk():

    return Chunk(
        chunk_id="test_policy_p1_c1",
        text="Employees must follow the sickness policy.",
        source="test_policy.pdf",
        page=1,
        token_count=10,
    )


@pytest.fixture
def sample_embeddings():

    embeddings = np.zeros(
        (1, 384),
        dtype=np.float32,
    )

    embeddings[0, 0] = 1.0

    return embeddings


def test_vector_store_initialization(tmp_path):

    store = VectorStore(db_path=tmp_path)

    assert store.count() == 0


def test_add_chunks(
    tmp_path,
    sample_chunk,
    sample_embeddings,
):

    store = VectorStore(db_path=tmp_path)

    store.add_chunks(
        [sample_chunk],
        sample_embeddings,
    )

    assert store.count() == 1


def test_duplicate_prevention(
    tmp_path,
    sample_chunk,
    sample_embeddings,
):

    store = VectorStore(db_path=tmp_path)

    store.add_chunks([sample_chunk], sample_embeddings)

    store.add_chunks([sample_chunk], sample_embeddings)

    assert store.count() == 1


def test_metadata_storage(
    tmp_path,
    sample_chunk,
    sample_embeddings,
):

    store = VectorStore(db_path=tmp_path)

    store.add_chunks([sample_chunk], sample_embeddings)

    result = store.get_chunk(sample_chunk.chunk_id)

    assert result["ids"][0] == sample_chunk.chunk_id

    assert result["documents"][0] == sample_chunk.text

    metadata = result["metadatas"][0]

    assert metadata["source"] == "test_policy.pdf"
    assert metadata["page"] == 1
    assert metadata["token_count"] == 10


def test_database_persistence(
    tmp_path,
    sample_chunk,
    sample_embeddings,
):

    store = VectorStore(db_path=tmp_path)

    store.add_chunks([sample_chunk], sample_embeddings)

    reopened_store = VectorStore(db_path=tmp_path)

    assert reopened_store.count() == 1


def test_mismatched_embeddings(
    tmp_path,
    sample_chunk,
):

    store = VectorStore(db_path=tmp_path)

    embeddings = np.zeros(
        (2, 384),
        dtype=np.float32,
    )

    with pytest.raises(ValueError):

        store.add_chunks(
            [sample_chunk],
            embeddings,
        )

def test_keyword_snapshot_from_chromadb(tmp_path, sample_chunk, sample_embeddings):
    from app.bm25_retriever import BM25Retriever

    store = VectorStore(db_path=tmp_path)
    assert store.get_all_chunks() == []
    store.add_chunks([sample_chunk], sample_embeddings)
    results = BM25Retriever.from_vector_store(store).retrieve("sickness")
    assert len(results) == 1
    assert results[0]["chunk_id"] == sample_chunk.chunk_id
    assert results[0]["source"] == sample_chunk.source
    assert results[0]["page"] == sample_chunk.page
    assert results[0]["token_count"] == sample_chunk.token_count


def test_score_chunks_cosine(tmp_path, sample_chunk, sample_embeddings):
    store = VectorStore(db_path=tmp_path)
    store.add_chunks([sample_chunk], sample_embeddings)
    scores = store.score_chunks(sample_embeddings[0], [sample_chunk.chunk_id])
    assert scores[sample_chunk.chunk_id] == pytest.approx(1.0)
    scores = store.score_chunks(-sample_embeddings[0], [sample_chunk.chunk_id])
    assert scores[sample_chunk.chunk_id] == pytest.approx(-1.0)
