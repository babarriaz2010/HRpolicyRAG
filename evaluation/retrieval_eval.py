import json

from pathlib import Path
from statistics import mean
from time import perf_counter

from app.retriever import Retriever


DATASET_PATH = (
    Path(__file__).resolve().parent
    / "retrieval_dataset.json"
)

TOP_K_VALUES = [1, 3, 5, 10]


def load_dataset() -> list[dict]:

    with open(DATASET_PATH, "r", encoding="utf-8") as file:

        return json.load(file)


def calculate_metrics(
    results: list[dict],
    expected_sources: list[str],
    top_k: int,
) -> dict:

    expected = set(expected_sources)

    if not expected:
        raise ValueError(
            "Positive evaluation requires expected sources"
        )

    retrieved_sources = [
        result["source"]
        for result in results[:top_k]
    ]

    matched_sources = (
        expected.intersection(retrieved_sources)
    )

    hit = int(bool(matched_sources))

    recall = len(matched_sources) / len(expected)

    reciprocal_rank = 0.0

    for rank, source in enumerate(
        retrieved_sources,
        start=1,
    ):

        if source in expected:

            reciprocal_rank = 1 / rank
            break

    return {
        "hit": hit,
        "recall": recall,
        "reciprocal_rank": reciprocal_rank,
    }


def evaluate_retrieval() -> None:

    dataset = load_dataset()

    retriever = Retriever()

    metrics = {
        k: {
            "hits": [],
            "recalls": [],
            "reciprocal_ranks": [],
        }
        for k in TOP_K_VALUES
    }

    latencies = []

    positive_scores = []
    negative_scores = []

    print("\n--- HR Policy Retrieval Evaluation ---")

    # Warm up the embedding model
    retriever.retrieve(
        "Employee policy",
        top_k=1,
    )

    for item in dataset:

        question = item["question"]
        expected_sources = item["expected_sources"]

        start_time = perf_counter()

        results = retriever.retrieve(
            query=question,
            top_k=max(TOP_K_VALUES),
        )

        elapsed_time = (
            perf_counter() - start_time
        )

        latencies.append(elapsed_time)

        top_score = (
            results[0]["similarity"]
            if results
            else None
        )

        print(f"\n{item['id']}: {question}")

        print("Expected:", expected_sources)

        print(
            "Retrieved:",
            [
                result["source"]
                for result in results[:5]
            ],
        )

        if top_score is not None:

            print(
                f"Top similarity: {top_score:.4f}"
            )

        print(
            f"Latency: {elapsed_time:.4f}s"
        )

        # Negative questions
        if not expected_sources:

            if top_score is not None:

                negative_scores.append(top_score)

            print("Type: Out-of-domain query")

            continue

        # Positive questions
        if top_score is not None:

            positive_scores.append(top_score)

        for k in TOP_K_VALUES:

            result_metrics = calculate_metrics(
                results=results,
                expected_sources=expected_sources,
                top_k=k,
            )

            metrics[k]["hits"].append(
                result_metrics["hit"]
            )

            metrics[k]["recalls"].append(
                result_metrics["recall"]
            )

            metrics[k]["reciprocal_ranks"].append(
                result_metrics["reciprocal_rank"]
            )

        hit_at_5 = calculate_metrics(
            results,
            expected_sources,
            top_k=5,
        )["hit"]

        print(
            "Hit@5:",
            "PASS" if hit_at_5 else "FAIL",
        )

    # Print overall metrics
    print("\n--- Evaluation Summary ---")

    print(f"Total questions: {len(dataset)}")

    print(
        "\nTop-K | Hit Rate | Recall | MRR"
    )

    print("-" * 40)

    for k in TOP_K_VALUES:

        hit_rate = mean(metrics[k]["hits"])

        recall = mean(metrics[k]["recalls"])

        mrr = mean(
            metrics[k]["reciprocal_ranks"]
        )

        print(
            f"{k:<5} | "
            f"{hit_rate:>8.2%} | "
            f"{recall:>6.2%} | "
            f"{mrr:>5.3f}"
        )

    print(
        f"\nAverage latency: "
        f"{mean(latencies):.4f}s"
    )

    if positive_scores:

        print(
            f"Average positive top similarity: "
            f"{mean(positive_scores):.4f}"
        )

    if negative_scores:

        print(
            f"Average negative top similarity: "
            f"{mean(negative_scores):.4f}"
        )


if __name__ == "__main__":

    evaluate_retrieval()