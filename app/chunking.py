from dataclasses import dataclass

from langchain_text_splitters import RecursiveCharacterTextSplitter
from transformers import AutoTokenizer

from app.ingestion import PageDocument, load_pdfs


MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
CHUNK_SIZE = 220
CHUNK_OVERLAP = 40
MAX_TOKENS = 256


@dataclass
class Chunk:
    chunk_id: str
    text: str
    source: str
    page: int
    token_count: int


def chunk_documents(documents: list[PageDocument]) -> list[Chunk]:

    if not documents:
        return []

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

    def count_tokens(text: str) -> int:
        return len(
            tokenizer.encode(
                text,
                add_special_tokens=False,
                verbose=False,
            )
        )

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        length_function=count_tokens,
        separators=["\n\n", "\n", ". ", " ", ""],
    )

    chunks = []

    for document in documents:

        text_chunks = splitter.split_text(document.text)

        for index, text in enumerate(text_chunks, start=1):

            text = text.strip()

            if not text:
                continue

            token_count = len(
                tokenizer.encode(
                    text,
                    add_special_tokens=True,
                    verbose=False,
                )
            )

            if token_count > MAX_TOKENS:
                raise ValueError(
                    f"Chunk exceeds token limit: "
                    f"{document.source}, "
                    f"page {document.page}, "
                    f"tokens {token_count}"
                )

            chunk = Chunk(
                chunk_id=f"{document.source}_p{document.page}_c{index}",
                text=text,
                source=document.source,
                page=document.page,
                token_count=token_count,
            )

            chunks.append(chunk)

    return chunks


if __name__ == "__main__":

    documents = load_pdfs()
    chunks = chunk_documents(documents)

    print(f"\nTotal pages: {len(documents)}")
    print(f"Total chunks: {len(chunks)}")

    if chunks:

        token_counts = [chunk.token_count for chunk in chunks]

        print(f"Minimum tokens: {min(token_counts)}")
        print(f"Maximum tokens: {max(token_counts)}")
        print(f"Average tokens: {sum(token_counts) / len(token_counts):.2f}")

        print("\nSample chunk:")
        print("ID:", chunks[0].chunk_id)
        print("Source:", chunks[0].source)
        print("Page:", chunks[0].page)
        print("Tokens:", chunks[0].token_count)
        print("Text:", chunks[0].text)