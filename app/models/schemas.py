
from typing import Literal

from pydantic import BaseModel, Field


class ChatRequest(BaseModel):
    prompt: str = Field(
        min_length=1,
        description="The question or instruction for the AI.",
    )
    model: str = Field(
        default="qwen3:4b-instruct",
        description="The Ollama model used for generation.",
    )


class ChatResponse(BaseModel):
    answer: str
    model: str


class AskRequest(BaseModel):
    question: str = Field(
        min_length=1,
        description="Question about uploaded research documents.",
    )
    mode: Literal["semantic", "keyword", "hybrid"] = Field(
        default="semantic",
        description="Retrieval strategy.",
    )
    top_k: int = Field(
        default=3,
        ge=1,
        le=20,
        description="Number of document chunks to retrieve.",
    )
    rerank: bool = Field(
        default=False,
        description="Whether to rerank retrieved chunks.",
    )


class AskResponse(BaseModel):
    answer: str
    sources: list[dict]
