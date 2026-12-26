from app.embeddings import EmbeddingService
from app.vector_store import VectorStore


DEFAULT_TOP_K = 5
DEFAULT_TOP_K = 3
MIN_SIMILARITY = 0.35

class Retriever:

    def __init__(
        self,
        embedding_service: EmbeddingService | None = None,
        vector_store: VectorStore | None = None,
    ):

        self.embedding_service = (
            embedding_service
            if embedding_service is not None
            else EmbeddingService()
        )

        self.vector_store = (
            vector_store
            if vector_store is not None
            else VectorStore()
        )

    def retrieve(
    self,
    query: str,
    top_k: int = DEFAULT_TOP_K,
    min_similarity: float | None = MIN_SIMILARITY,
    ) -> list[dict]:

        query = query.strip()

        if not query:
            raise ValueError("Query cannot be empty")

        if top_k <= 0:
            raise ValueError("top_k must be greater than zero")

        query_embedding = (
            self.embedding_service.embed_query(query)
        )

        results = self.vector_store.search(
            query_embedding=query_embedding,
            top_k=top_k,
        )

        if not results:
            return []

        if min_similarity is not None:

            if results[0]["similarity"] < min_similarity:

                return []

        return results


if __name__ == "__main__":

    retriever = Retriever()

    print("HR Policy Retrieval System")
    print("-" * 40)

    while True:

        query = input("\nEnter your question: ").strip()

        if query.lower() in ["exit", "quit"]:
            print("Exiting retrieval system")
            break

        if not query:
            print("Please enter a valid question")
            continue

        results = retriever.retrieve(
            query=query,
            top_k=5,
        )

        print(f"\nRetrieved chunks: {len(results)}")

        for index, result in enumerate(results, start=1):

            print(f"\n--- Result {index} ---")

            print("Source:", result["source"])
            print("Page:", result["page"])

            print(
                f"Similarity: {result['similarity']:.4f}"
            )

            print("Text:", result["text"][:500])