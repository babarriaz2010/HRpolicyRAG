"""Evaluate document and physical PDF-page retrieval against reviewed labels."""
import argparse
import json
from pathlib import Path
from statistics import mean

from app.retriever import Retriever
from evaluation.retrieval_eval import calculate_metrics

DATASET_PATH = Path(__file__).with_name("page_retrieval_dataset.json")
TOP_K_VALUES = (1, 3, 5, 10)


def calculate_page_metrics(results: list[dict], expected_pages: list[dict], top_k: int) -> dict:
    """Score distinct source/page pairs while keeping the original chunk ranks."""
    expected = {(item["source"], item["page"]) for item in expected_pages}
    if not expected:
        raise ValueError("Positive evaluation requires expected pages")
    if top_k <= 0:
        raise ValueError("top_k must be positive")

    retrieved = [(item["source"], item["page"]) for item in results[:top_k]]
    matched = expected.intersection(retrieved)
    first_rank = next(
        (rank for rank, key in enumerate(retrieved, start=1) if key in expected),
        None,
    )
    return {
        "hit": int(bool(matched)),
        "recall": len(matched) / len(expected),
        "reciprocal_rank": 1 / first_rank if first_rank is not None else 0.0,
    }


def evaluate_page_retrieval(method: str = "semantic") -> None:
    dataset = json.loads(DATASET_PATH.read_text(encoding="utf-8"))
    if method == "semantic":
        retriever = Retriever()
        retrieve = lambda question: retriever.retrieve(query=question, top_k=max(TOP_K_VALUES), min_similarity=None)
        score_field = "similarity"
    elif method == "bm25":
        from app.bm25_retriever import BM25Retriever
        from app.vector_store import VectorStore
        retriever = BM25Retriever.from_vector_store(VectorStore())
        retrieve = lambda question: retriever.retrieve(query=question, top_k=max(TOP_K_VALUES))
        score_field = "bm25_score"
    elif method == "hybrid":
        from app.hybrid_retriever import HybridRetriever
        retriever = HybridRetriever()
        retrieve = lambda question: retriever.retrieve(query=question, top_k=max(TOP_K_VALUES), min_similarity=None)
        score_field = "rrf_score"
    else:
        raise ValueError(f"Unsupported retrieval method: {method}")
    print(f"Retrieval method: {method}")
    document_scores = {k: [] for k in TOP_K_VALUES}
    page_scores = {k: [] for k in TOP_K_VALUES}
    negative_scores = []
    negative_rejections = []
    misses = []

    for item in dataset:
        results = retrieve(item["question"])
        print(f"\n{item['id']}: {item['question']}")
        print("Expected pages:", [(p["source"], p["page"]) for p in item["expected_pages"]])
        print("Top 5 chunks:", [(r["source"], r["page"]) for r in results[:5]])

        if not item["expected_pages"]:
            score = results[0][score_field] if results else None
            if score is not None:
                negative_scores.append(score)
            print("Negative query; excluded from positive metrics. Top score:", score)
            if method == "hybrid":
                rejected = not retriever.retrieve(query=item["question"], top_k=max(TOP_K_VALUES))
                negative_rejections.append(rejected)
                print("Existing cosine gate rejected query:", rejected)
            continue

        for k in TOP_K_VALUES:
            document_scores[k].append(calculate_metrics(results, item["expected_sources"], k))
            page_scores[k].append(calculate_page_metrics(results, item["expected_pages"], k))

        doc_hit = document_scores[3][-1]["hit"]
        page_hit = page_scores[3][-1]["hit"]
        print(f"Document Hit@3: {'PASS' if doc_hit else 'FAIL'}")
        print(f"Page Hit@3: {'PASS' if page_hit else 'FAIL'}")
        if not page_hit:
            misses.append(item["id"])

    def print_summary(label, scores):
        print(f"\n--- {label} ---")
        print("Top-K | Hit Rate | Recall | MRR")
        for k, rows in scores.items():
            if rows:
                print(f"{k:<5} | {mean(r['hit'] for r in rows):>8.2%} | "
                      f"{mean(r['recall'] for r in rows):>6.2%} | "
                      f"{mean(r['reciprocal_rank'] for r in rows):.3f}")

    print_summary("Document-level evaluation", document_scores)
    print_summary("Page-level evaluation", page_scores)
    print(f"\nPositive cases: {len(page_scores[3])}; negative cases: {len(dataset) - len(page_scores[3])}")
    print("Page misses at Top-3:", ", ".join(misses) or "None")
    if negative_rejections:
        print(f"Negative queries rejected by existing gate: {sum(negative_rejections)}/{len(negative_rejections)}")
    if negative_scores:
        print(f"Mean negative top {score_field} (unfiltered; matching queries only): {mean(negative_scores):.4f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--method", choices=["semantic", "bm25", "hybrid"], default="semantic")
    evaluate_page_retrieval(parser.parse_args().method)
