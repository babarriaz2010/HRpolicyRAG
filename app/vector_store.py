from pathlib import Path

import chromadb
import numpy as np

from app.chunking import Chunk, MODEL_NAME


BASE_DIR = Path(__file__).resolve().parents[1]

CHROMA_DIR = BASE_DIR / "data" / "chroma"

COLLECTION_NAME = "hr_policies"


class VectorStore:

    def __init__(self, db_path: Path = CHROMA_DIR):

        self.client = chromadb.PersistentClient(
            path=str(db_path)
        )

        self.collection = self.client.get_or_create_collection(
            name=COLLECTION_NAME,
            embedding_function=None,
            metadata={
                "hnsw:space": "cosine",
                "embedding_model": MODEL_NAME,
            },
        )

    def add_chunks(
        self,
        chunks: list[Chunk],
        embeddings: np.ndarray,
    ) -> None:

        if len(chunks) != len(embeddings):
            raise ValueError(
                "Number of chunks and embeddings must match"
            )

        if not chunks:
            return

        ids = [chunk.chunk_id for chunk in chunks]

        documents = [chunk.text for chunk in chunks]

        metadatas = [
            {
                "source": chunk.source,
                "page": chunk.page,
                "token_count": chunk.token_count,
            }
            for chunk in chunks
        ]

        self.collection.upsert(
            ids=ids,
            documents=documents,
            embeddings=embeddings.tolist(),
            metadatas=metadatas,
        )

    def count(self) -> int:

        return self.collection.count()

    def get_chunk(self, chunk_id: str):

        return self.collection.get(
            ids=[chunk_id],
            include=["documents", "metadatas"],
        )




    def get_all_chunks(self) -> list[dict]:
        """Return indexed text and metadata for lexical retrieval."""
        records = self.collection.get(include=["documents", "metadatas"])
        return [
            {
                "chunk_id": chunk_id,
                "text": text,
                "source": metadata["source"],
                "page": metadata["page"],
                "token_count": metadata["token_count"],
            }
            for chunk_id, text, metadata in zip(
                records["ids"], records["documents"], records["metadatas"], strict=True
            )
        ]

    def score_chunks(self, query_embedding: np.ndarray, chunk_ids: list[str]) -> dict[str, float]:
        """Calculate real cosine similarity for chunks outside the semantic candidate list."""
        if not chunk_ids:
            return {}
        query = np.asarray(query_embedding, dtype=float)
        query_norm = np.linalg.norm(query)
        if query.ndim != 1 or not query_norm:
            raise ValueError("Expected a non-zero one-dimensional query embedding")
        records = self.collection.get(ids=chunk_ids, include=["embeddings"])
        if set(records["ids"]) != set(chunk_ids):
            raise ValueError("Indexed chunks changed; refresh the keyword index")
        output = {}
        for chunk_id, vector in zip(records["ids"], records["embeddings"], strict=True):
            vector = np.asarray(vector, dtype=float)
            norm = np.linalg.norm(vector)
            if not norm:
                raise ValueError("Stored embedding has zero magnitude")
            output[chunk_id] = float(np.clip(np.dot(query, vector) / (query_norm * norm), -1, 1))
        return output

    def search(self,query_embedding: np.ndarray,top_k: int = 5,) -> list[dict]:
        if query_embedding.ndim != 1:
            raise ValueError("Query embedding must be one-dimensional")

        if top_k <= 0:
            raise ValueError("top_k must be greater than zero")

        total_chunks = self.count()

        if total_chunks == 0:
            return []

        results = self.collection.query(
            query_embeddings=[query_embedding.tolist()],
            n_results=min(top_k, total_chunks),
            include=[
                "documents",
                "metadatas",
                "distances",
            ],
        )

        retrieved_chunks = []

        for index, chunk_id in enumerate(results["ids"][0]):

            metadata = results["metadatas"][0][index]

            distance = float(results["distances"][0][index])

            retrieved_chunks.append(
                {
                    "chunk_id": chunk_id,
                    "text": results["documents"][0][index],
                    "source": metadata["source"],
                    "page": metadata["page"],
                    "token_count": metadata["token_count"],
                    "distance": distance,
                    "similarity": 1 - distance,
                }
            )

        return retrieved_chunks

if __name__ == "__main__":

    from app.embeddings import EmbeddingService

    vector_store = VectorStore()

    print("ChromaDB initialized successfully")
    print("Collection:", COLLECTION_NAME)
    print("Stored chunks:", vector_store.count())

    embedding_service = EmbeddingService()

    query = "What is the sickness absence policy?"

    query_embedding = embedding_service.embed_query(query)

    results = vector_store.search(
        query_embedding=query_embedding,
        top_k=5,
    )

    print(f"\nQuery: {query}")
    print(f"Retrieved chunks: {len(results)}")

    for index, result in enumerate(results, start=1):

        print(f"\n--- Result {index} ---")

        print("Chunk ID:", result["chunk_id"])
        print("Source:", result["source"])
        print("Page:", result["page"])

        print(f"Distance: {result['distance']:.4f}")
        print(f"Similarity: {result['similarity']:.4f}")

        print("Text:", result["text"][:300])



