from pydantic import BaseModel, Field


class ChatRequest(BaseModel):

    question: str = Field(
        min_length=1,
        max_length=2000,
    )

    top_k: int = Field(
        default=3,
        ge=1,
        le=10,
    )


class SourceResponse(BaseModel):

    source_id: str
    document: str
    page: int
    chunk_id: str
    similarity: float


class ChatResponse(BaseModel):

    question: str
    answer: str
    sources: list[SourceResponse]
    retrieved_chunks: int
    response_time: float


class HealthResponse(BaseModel):

    status: str
    indexed_chunks: int
    model: str