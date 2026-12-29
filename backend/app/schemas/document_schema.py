from pydantic import BaseModel, Field


class DocumentResponse(BaseModel):
    status: str
    message: str
    filename: str
    total_chunks: int = Field(ge=0)


class DocumentInfo(BaseModel):
    filename: str
    total_chunks: int = Field(ge=0)


class DocumentListResponse(BaseModel):
    status: str
    documents: list[DocumentInfo]