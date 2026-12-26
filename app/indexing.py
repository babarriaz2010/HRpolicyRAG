from time import perf_counter

from app.ingestion import load_pdfs
from app.chunking import chunk_documents
from app.embeddings import EmbeddingService
from app.vector_store import VectorStore


def run_indexing() -> None:

    start_time = perf_counter()

    print("\nStarting HR Policy Indexing Pipeline")

    # Step 1: Load documents
    print("\n[1/4] Loading PDF documents...")

    documents = load_pdfs()

    print(f"Total pages: {len(documents)}")

    # Step 2: Generate chunks
    print("\n[2/4] Generating text chunks...")

    chunks = chunk_documents(documents)

    print(f"Total chunks: {len(chunks)}")

    if not chunks:
        print("No chunks available for indexing")
        return

    # Step 3: Generate embeddings
    print("\n[3/4] Generating embeddings...")

    embedding_service = EmbeddingService()

    embeddings = embedding_service.embed_chunks(chunks)

    print(f"Embedding shape: {embeddings.shape}")

    # Step 4: Store embeddings
    print("\n[4/4] Storing chunks in ChromaDB...")

    vector_store = VectorStore()

    previous_count = vector_store.count()

    vector_store.add_chunks(
        chunks=chunks,
        embeddings=embeddings,
    )

    current_count = vector_store.count()

    elapsed_time = perf_counter() - start_time

    print("\n--- Indexing Summary ---")

    print(f"Total pages: {len(documents)}")
    print(f"Processed chunks: {len(chunks)}")
    print(f"Generated embeddings: {len(embeddings)}")
    print(f"Previous stored chunks: {previous_count}")
    print(f"Current stored chunks: {current_count}")
    print(f"Net new records: {current_count - previous_count}")
    print(f"Execution time: {elapsed_time:.2f} seconds")

    print("\nIndexing completed successfully")


if __name__ == "__main__":

    run_indexing()