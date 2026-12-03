from pydantic import BaseModel, Field


class ImageDimensions(BaseModel):
    width: int
    height: int


class ImageValidationResponse(BaseModel):
    """Result of technical file checks only. This is not an image-quality or medical assessment."""

    filename: str
    format: str = Field(description="Image format detected by Pillow, e.g. JPEG, PNG, WEBP")
    dimensions: ImageDimensions
    size_bytes: int
    valid: bool
    message: str


class ErrorDetail(BaseModel):
    code: str
    message: str


class ErrorResponse(BaseModel):
    detail: ErrorDetail
