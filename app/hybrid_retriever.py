"""Hybrid retrieval with reciprocal rank fusion (RRF)."""
from app.bm25_retriever import BM25Retriever
from app.retriever import Retriever, DEFAULT_TOP_K, MIN_SIMILARITY

RRF_K = 60
CANDIDATE_K = 20


def reciprocal_rank_fusion(semantic: list[dict], lexical: list[dict], rrf_k: int = RRF_K) -> list[dict]:
    """Fuse chunk ranks, not incompatible cosine/BM25 score scales."""
    if rrf_k <= 0:
        raise ValueError("rrf_k must be positive")
    fused = {}
    for method, ranking in (("semantic", semantic), ("bm25", lexical)):
        seen = set()
        for rank, result in enumerate(ranking, 1):
            chunk_id = result["chunk_id"]
            if chunk_id in seen:
                continue
            seen.add(chunk_id)
            row = fused.setdefault(chunk_id, {**result, "rrf_score": 0.0, "semantic_rank": None, "bm25_rank": None})
            row.update(result)
            row[f"{method}_rank"] = rank
            row["rrf_score"] += 1 / (rrf_k + rank)
    return sorted(fused.values(), key=lambda row: (-row["rrf_score"], row["chunk_id"]))


class HybridRetriever(Retriever):
    """Semantic and lexical retrieval over a shared snapshot of indexed chunks."""

    def __init__(self, embedding_service=None, vector_store=None, bm25_retriever=None, candidate_k: int = CANDIDATE_K, rrf_k: int = RRF_K):
        super().__init__(embedding_service=embedding_service, vector_store=vector_store)
        if candidate_k <= 0 or rrf_k <= 0:
            raise ValueError("candidate_k and rrf_k must be positive")
        self.candidate_k = candidate_k
        self.rrf_k = rrf_k
        self.bm25_retriever = bm25_retriever if bm25_retriever is not None else BM25Retriever.from_vector_store(self.vector_store)

    def retrieve(self, query: str, top_k: int = DEFAULT_TOP_K, min_similarity: float | None = MIN_SIMILARITY) -> list[dict]:
        query = query.strip()
        if not query:
            raise ValueError("Query cannot be empty")
        if top_k <= 0:
            raise ValueError("top_k must be greater than zero")
        depth = max(top_k, self.candidate_k)
        query_embedding = self.embedding_service.embed_query(query)
        semantic = self.vector_store.search(query_embedding=query_embedding, top_k=depth)
        # Preserve the existing query-level relevance gate. An RRF score is NOT a cosine score.
        if not semantic or (min_similarity is not None and semantic[0]["similarity"] < min_similarity):
            return []
        lexical = self.bm25_retriever.retrieve(query=query, top_k=depth)
        results = reciprocal_rank_fusion(semantic, lexical, self.rrf_k)[:top_k]
        # BM25-only candidates need their actual cosine similarity for existing RAG/API metadata.
        lexical_only_ids = [row["chunk_id"] for row in results if row["semantic_rank"] is None]
        if lexical_only_ids:
            similarities = self.vector_store.score_chunks(query_embedding, lexical_only_ids)
            for row in results:
                if row["semantic_rank"] is None:
                    row["similarity"] = similarities[row["chunk_id"]]
                    row["distance"] = 1 - row["similarity"]
        return results


if __name__ == "__main__":
    retriever = HybridRetriever()
    while True:
        question = input("\nHybrid query (exit to quit): ").strip()
        if question.lower() in {"exit", "quit"}:
            break
        if not question:
            continue
        for rank, result in enumerate(retriever.retrieve(question, top_k=5), 1):
            print(f"\n{rank}. {result['source']} | PDF page {result['page']} | RRF {result['rrf_score']:.5f} | cosine {result['similarity']:.4f}")
            print(f"Semantic rank: {result['semantic_rank']} | BM25 rank: {result['bm25_rank']}")
            print(result["text"][:500])
