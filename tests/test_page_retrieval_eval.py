import pytest

from evaluation.page_retrieval_eval import calculate_page_metrics


def test_correct_document_wrong_page():
    results = [{"source": "policy.pdf", "page": 2}]
    expected = [{"source": "policy.pdf", "page": 7}]
    assert calculate_page_metrics(results, expected, 1) == {
        "hit": 0, "recall": 0, "reciprocal_rank": 0,
    }


def test_duplicate_pages_do_not_inflate_recall():
    results = [{"source": "policy.pdf", "page": 7}] * 3
    expected = [{"source": "policy.pdf", "page": 7}, {"source": "policy.pdf", "page": 8}]
    assert calculate_page_metrics(results, expected, 3) == {
        "hit": 1, "recall": 0.5, "reciprocal_rank": 1.0,
    }


def test_page_rank_counts_original_chunks():
    results = [{"source": "policy.pdf", "page": 3}, {"source": "policy.pdf", "page": 3}, {"source": "policy.pdf", "page": 7}]
    expected = [{"source": "policy.pdf", "page": 7}]
    assert calculate_page_metrics(results, expected, 2)["hit"] == 0
    assert calculate_page_metrics(results, expected, 3)["reciprocal_rank"] == pytest.approx(1/3)


def test_same_page_number_different_document_does_not_match():
    results = [{"source": "other.pdf", "page": 7}]
    expected = [{"source": "policy.pdf", "page": 7}]
    assert calculate_page_metrics(results, expected, 1)["hit"] == 0
