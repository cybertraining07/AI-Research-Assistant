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


class AskResponse(BaseModel):
    answer: str
    sources: list[dict]
