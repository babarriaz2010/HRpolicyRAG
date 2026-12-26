"""BM25 keyword retrieval over the same chunk records used by ChromaDB."""
from collections import Counter
from math import log1p
import re
from typing import TYPE_CHECKING, Iterable

if TYPE_CHECKING:
    from app.vector_store import VectorStore

# Small, explicit list of non-informative English query words.
STOP_WORDS = frozenset(
    "a an and are as at be been but by can could did do does for from had has have "
    "how i if in is it its may me my of on or our should so than that the their "
    "them then there these they this to up was were what when where which who "
    "will with would you your".split()
)
TOKEN_PATTERN = re.compile(r"[a-z0-9]+")


def tokenize(text: str) -> list[str]:
    return [token for token in TOKEN_PATTERN.findall(text.casefold()) if token not in STOP_WORDS]


class BM25Retriever:
    """Rank exact lexical matches; scores are not cosine similarities."""

    def __init__(self, chunks: Iterable[dict], k1: float = 1.5, b: float = 0.75):
        if k1 <= 0 or not 0 <= b <= 1:
            raise ValueError("k1 must be positive and b must be between 0 and 1")
        self.chunks = sorted((dict(chunk) for chunk in chunks), key=lambda c: c["chunk_id"])
        if len({c["chunk_id"] for c in self.chunks}) != len(self.chunks):
            raise ValueError("Chunk IDs must be unique")
        self.k1, self.b = k1, b
        self.term_counts = [Counter(tokenize(c["text"])) for c in self.chunks]
        self.lengths = [sum(counts.values()) for counts in self.term_counts]
        self.avg_length = sum(self.lengths) / len(self.lengths) if self.lengths else 0.0
        document_frequency = Counter(term for counts in self.term_counts for term in counts)
        n = len(self.chunks)
        self.idf = {
            term: log1p((n - frequency + 0.5) / (frequency + 0.5))
            for term, frequency in document_frequency.items()
        }

    @classmethod
    def from_vector_store(cls, vector_store: "VectorStore") -> "BM25Retriever":
        return cls(vector_store.get_all_chunks())

    def retrieve(self, query: str, top_k: int = 5) -> list[dict]:
        if not query.strip():
            raise ValueError("Query cannot be empty")
        if top_k <= 0:
            raise ValueError("top_k must be greater than zero")
        terms = set(tokenize(query))
        if not terms or not self.avg_length:
            return []
        ranked = []
        for chunk, counts, length in zip(self.chunks, self.term_counts, self.lengths):
            norm = self.k1 * (1 - self.b + self.b * length / self.avg_length)
            score = sum(
                self.idf[term] * counts[term] * (self.k1 + 1) / (counts[term] + norm)
                for term in sorted(terms) if counts[term] > 0
            )
            if score > 0:
                ranked.append({**chunk, "bm25_score": score})
        ranked.sort(key=lambda item: (-item["bm25_score"], item["chunk_id"]))
        return ranked[:top_k]


if __name__ == "__main__":
    from app.vector_store import VectorStore

    retriever = BM25Retriever.from_vector_store(VectorStore())
    print(f"BM25 indexed chunks: {len(retriever.chunks)}")
    while True:
        question = input("\nKeyword query (exit to quit): ").strip()
        if question.lower() in {"exit", "quit"}:
            break
        if not question:
            continue
        for rank, result in enumerate(retriever.retrieve(question), start=1):
            print(f"\n{rank}. {result['source']} | PDF page {result['page']} | BM25 {result['bm25_score']:.4f}")
            print(result["text"][:500])
