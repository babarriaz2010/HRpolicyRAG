from app.bm25_retriever import BM25Retriever, tokenize
import pytest


def chunk(id, text, page=1):
    return {"chunk_id": id, "text": text, "source": "policy.pdf", "page": page, "token_count": len(text.split())}


def test_tokenization():
    assert tokenize("How should I REPORT sickness-absence?") == ["report", "sickness", "absence"]


def test_exact_keyword_match_ranks_first_and_preserves_metadata():
    retriever = BM25Retriever([
        chunk("review", "sickness absence review meeting", 16),
        chunk("report", "report sickness absence notification", 7),
        chunk("appeal", "disciplinary appeal procedure", 14),
    ])
    results = retriever.retrieve("How should I report sickness absence?", top_k=3)
    assert results[0]["chunk_id"] == "report"
    assert results[0]["page"] == 7
    assert results[0]["bm25_score"] > results[1]["bm25_score"] > 0
    assert len(results) == 2
    assert "similarity" not in results[0]


def test_no_matching_terms_returns_empty():
    retriever = BM25Retriever([chunk("1", "absence policy")])
    assert retriever.retrieve("configure router") == []
    assert retriever.retrieve("what is it") == []
    assert BM25Retriever([]).retrieve("absence") == []


def test_top_k_and_invalid_queries():
    retriever = BM25Retriever([chunk("a", "leave policy"), chunk("b", "leave policy")])
    assert len(retriever.retrieve("leave", top_k=1)) == 1
    assert retriever.retrieve("leave", top_k=5)[0]["chunk_id"] == "a"
    with pytest.raises(ValueError):
        retriever.retrieve(" ")
    with pytest.raises(ValueError):
        retriever.retrieve("leave", top_k=0)


def test_reads_vector_store_snapshot():
    class Store:
        def get_all_chunks(self):
            return [chunk("1", "grievance companion", 10)]
    retriever = BM25Retriever.from_vector_store(Store())
    assert retriever.retrieve("companion")[0]["page"] == 10
