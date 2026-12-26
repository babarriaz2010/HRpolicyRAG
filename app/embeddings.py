import numpy as np

from sentence_transformers import SentenceTransformer

from app.ingestion import load_pdfs
from app.chunking import chunk_documents, Chunk, MODEL_NAME


BATCH_SIZE = 32
EMBEDDING_DIMENSION = 384


class EmbeddingService:

    def __init__(self):
        self.model = SentenceTransformer(MODEL_NAME)

    def embed_texts(
        self,
        texts: list[str],
    ) -> np.ndarray:

        if not texts:
            return np.empty(
                (0, EMBEDDING_DIMENSION),
                dtype=np.float32,
            )

        return self.model.encode(
            texts,
            batch_size=BATCH_SIZE,
            show_progress_bar=False,
            convert_to_numpy=True,
            normalize_embeddings=True,
        )

    def embed_chunks(
        self,
        chunks: list[Chunk],
    ) -> np.ndarray:

        texts = [chunk.text for chunk in chunks]

        return self.embed_texts(texts)

    def embed_query(
        self,
        query: str,
    ) -> np.ndarray:

        if not query.strip():
            raise ValueError("Query cannot be empty")

        return self.embed_texts([query])[0]


if __name__ == "__main__":

    documents = load_pdfs()
    chunks = chunk_documents(documents)

    embedding_service = EmbeddingService()

    embeddings = embedding_service.embed_chunks(chunks)

    print(f"\nTotal chunks: {len(chunks)}")
    print(f"Total embeddings: {len(embeddings)}")
    print(f"Embedding shape: {embeddings.shape}")
    print(f"Embedding data type: {embeddings.dtype}")

    if len(embeddings) > 0:

        print("\nSample embedding:")
        print(embeddings[0][:10])

        print(
            "\nVector magnitude:",
            np.linalg.norm(embeddings[0]),
        )

    query = "What is the company sickness absence policy?"

    query_embedding = embedding_service.embed_query(query)

    print("\nSample query:", query)
    print("Query embedding shape:", query_embedding.shape)