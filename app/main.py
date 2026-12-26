import logging

from contextlib import asynccontextmanager
from dataclasses import asdict

from fastapi import FastAPI, HTTPException, Request

from app.rag import RAGService

from app.schemas import (
    ChatRequest,
    ChatResponse,
    HealthResponse,
)


logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):

    print("Initializing HR Policy RAG System...")

    app.state.rag_service = RAGService()

    print("RAG services initialized successfully")

    yield

    print("Shutting down HR Policy API")


app = FastAPI(
    title="HR Policy RAG API",
    description=(
        "AI-powered HR policy assistant "
        "using retrieval-augmented generation"
    ),
    version="1.0.0",
    lifespan=lifespan,
)


@app.get("/")
def root():

    return {
        "message": "HR Policy RAG API",
        "version": "1.0.0",
        "documentation": "/docs",
    }


@app.get(
    "/health",
    response_model=HealthResponse,
)
def health(request: Request):

    rag_service = request.app.state.rag_service

    indexed_chunks = (
        rag_service.retriever.vector_store.count()
    )

    return HealthResponse(
        status=(
            "healthy"
            if indexed_chunks > 0
            else "empty_index"
        ),
        indexed_chunks=indexed_chunks,
        model=rag_service.llm.model_name,
    )


@app.post(
    "/chat",
    response_model=ChatResponse,
)
def chat(
    payload: ChatRequest,
    request: Request,
):

    question = payload.question.strip()

    if not question:

        raise HTTPException(
            status_code=422,
            detail="Question cannot be empty",
        )

    rag_service = request.app.state.rag_service

    try:

        response = rag_service.ask(
            question=question,
            top_k=payload.top_k,
        )

        return ChatResponse(**asdict(response))

    except Exception as error:

        logger.error(
            "Chat processing failed: %s",
            type(error).__name__,
        )

        raise HTTPException(
            status_code=503,
            detail="Unable to process your request",
        ) from error