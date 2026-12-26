import numpy as np
import pytest
from unittest.mock import Mock

from app.hybrid_retriever import HybridRetriever, reciprocal_rank_fusion


def record(id, **extras):
    return {"chunk_id": id, "text": id, "source": "policy.pdf", "page": 1, "token_count": 1, **extras}


def test_rrf_rewards_overlap_and_preserves_separate_scores():
    semantic = [record("a", similarity=0.9), record("b", similarity=0.8)]
    lexical = [record("c", bm25_score=100), record("b", bm25_score=2)]
    result = reciprocal_rank_fusion(semantic, lexical)
    assert result[0]["chunk_id"] == "b"
    assert result[0]["rrf_score"] == pytest.approx(2 / 62)
    assert result[0]["similarity"] == 0.8
    assert result[0]["bm25_score"] == 2
    assert len(result) == 3
    assert "rrf_score" not in semantic[0]


def test_rrf_deduplication():
    result = reciprocal_rank_fusion([record("a"), record("a")], [])
    assert result[0]["rrf_score"] == pytest.approx(1 / 61)
    assert len(result) == 1


def test_lexical_only_result_has_real_cosine_score():
    model, store, bm25 = Mock(), Mock(), Mock()
    model.embed_query.return_value = np.array([1.0, 0.0])
    store.search.return_value = [record("z", similarity=0.8, distance=0.2)]
    bm25.retrieve.return_value = [record("a", bm25_score=9)]
    store.score_chunks.return_value = {"a": 0.4}
    retriever = HybridRetriever(model, store, bm25, candidate_k=2)
    results = retriever.retrieve("question", top_k=2)
    lexical = next(row for row in results if row["chunk_id"] == "a")
    assert lexical["similarity"] == 0.4
    assert lexical["distance"] == pytest.approx(0.6)
    assert lexical["semantic_rank"] is None
    assert lexical["bm25_rank"] == 1
    model.embed_query.assert_called_once()


def test_semantic_gate_keeps_unrelated_lexical_matches_out():
    model, store, bm25 = Mock(), Mock(), Mock()
    store.search.return_value = [record("a", similarity=0.15)]
    retriever = HybridRetriever(model, store, bm25)
    assert retriever.retrieve("unrelated query") == []
    bm25.retrieve.assert_not_called()


def test_raw_evaluation_bypasses_threshold_and_handles_no_keywords():
    model, store, bm25 = Mock(), Mock(), Mock()
    store.search.return_value = [record("a", similarity=0.15)]
    bm25.retrieve.return_value = []
    retriever = HybridRetriever(model, store, bm25)
    assert retriever.retrieve("unrelated query", min_similarity=None)[0]["chunk_id"] == "a"
    with pytest.raises(ValueError):
        retriever.retrieve(" ")
    with pytest.raises(ValueError):
        retriever.retrieve("question", top_k=0)
