import os
from dataclasses import dataclass
from time import perf_counter

from app.guardrails import AnswerGuardrail
from app.citations import validate_citations
from app.retriever import Retriever
from app.llm import LLMService

from app.prompts import (
    SYSTEM_PROMPT,
    INSUFFICIENT_CONTEXT_RESPONSE,
    build_prompt,
)


@dataclass
class RAGResponse:

    question: str
    answer: str
    sources: list[dict]
    retrieved_chunks: int
    response_time: float


class RAGService:

    def __init__(
        self,
        retriever: Retriever | None = None,
        llm_service: LLMService | None = None,
    ):

        if retriever is not None:
            self.retriever = retriever
        else:
            mode = os.getenv("HR_RETRIEVAL_MODE", "semantic").strip().lower()
            if mode == "semantic":
                self.retriever = Retriever()
            elif mode == "hybrid":
                from app.hybrid_retriever import HybridRetriever
                self.retriever = HybridRetriever()
            else:
                raise ValueError(f"Unsupported HR_RETRIEVAL_MODE: {mode}")

        self.llm = (
            llm_service
            if llm_service is not None
            else LLMService()
        )

        self.guardrail = AnswerGuardrail(
            llm_service=self.llm
        )

    def ask(
        self,
        question: str,
        top_k: int = 3,
    ) -> RAGResponse:

        start_time = perf_counter()

        question = question.strip()

        if not question:
            raise ValueError("Question cannot be empty")

        # Step 1: Retrieve relevant chunks
        chunks = self.retriever.retrieve(
            query=question,
            top_k=top_k,
        )

        # Step 2: Handle insufficient context
        if not chunks:

            return RAGResponse(
                question=question,
                answer=INSUFFICIENT_CONTEXT_RESPONSE,
                sources=[],
                retrieved_chunks=0,
                response_time=perf_counter() - start_time,
            )

        # Step 3: Construct prompt
        prompt = build_prompt(
            question=question,
            chunks=chunks,
        )

        # Step 4: Generate answer
        answer = self.llm.generate(
            prompt=prompt,
            system_instruction=SYSTEM_PROMPT,
        )

        # Step 5: Prepare retrieved source metadata
        sources = []

        for index, chunk in enumerate(chunks, start=1):

            sources.append(
                {
                    "source_id": f"S{index}",
                    "document": chunk["source"],
                    "page": chunk["page"],
                    "chunk_id": chunk["chunk_id"],
                    "similarity": chunk["similarity"],
                }
            )

        # Step 6: Citation and grounding validation
        if answer.strip() == INSUFFICIENT_CONTEXT_RESPONSE:

            sources = []

        else:

            citation_result = validate_citations(
                answer=answer,
                sources=sources,
            )

            # Step 6.1: Reject invalid citations
            if not citation_result.is_valid:

                answer = (
                    "I could not generate a reliably cited "
                    "answer from the available HR policies."
                )

                sources = []

            else:

                # Step 6.2: Validate factual grounding
                grounding_result = self.guardrail.validate(
                    question=question,
                    answer=answer,
                    chunks=chunks,
                )

                # Step 6.3: Reject unsupported answers
                if not grounding_result.supported:

                    answer = (
                        "I could not verify the generated "
                        "answer against the available HR policies."
                    )

                    sources = []

                else:

                    # Return only cited sources
                    sources = citation_result.cited_sources

        # Step 7: Return structured response
        return RAGResponse(
            question=question,
            answer=answer,
            sources=sources,
            retrieved_chunks=len(chunks),
            response_time=perf_counter() - start_time,
        )


if __name__ == "__main__":

    rag = RAGService()

    print("HR Policy RAG Assistant")
    print("-" * 40)

    while True:

        question = input(
            "\nEnter your HR question: "
        ).strip()

        if question.lower() in ["exit", "quit"]:

            print("Exiting HR assistant")
            break

        if not question:

            print("Please enter a question")
            continue

        try:

            response = rag.ask(question)

            print("\n--- Answer ---\n")

            print(response.answer)

            print("\n--- Cited Sources ---")

            for source in response.sources:

                print(
                    f"[{source['source_id']}] "
                    f"{source['document']} "
                    f"| Page: {source['page']} "
                    f"| Similarity: "
                    f"{source['similarity']:.4f}"
                )

            print(
                f"\nRetrieved chunks: "
                f"{response.retrieved_chunks}"
            )

            print(
                f"Response time: "
                f"{response.response_time:.2f}s"
            )

        except Exception as error:

            print(
                f"Request failed: "
                f"{type(error).__name__}"
            )