from fastapi import APIRouter, File, HTTPException, UploadFile

from app.config import settings
from app.schemas.upload import ErrorResponse, ImageValidationResponse
from app.services.image_validation import ImageValidationError, validate_image

router = APIRouter(prefix="/upload", tags=["upload"])


@router.post(
    "/validate",
    response_model=ImageValidationResponse,
    responses={
        413: {"model": ErrorResponse, "description": "File too large"},
        415: {"model": ErrorResponse, "description": "Unsupported file type"},
        422: {"model": ErrorResponse, "description": "Corrupted, empty or too small image"},
    },
    summary="Validate an uploaded image (technical checks only)",
)
async def validate_upload(file: UploadFile = File(..., description="JPG, JPEG, PNG or WEBP image")):
    """Checks type, size, readability (Pillow) and minimum dimensions.
    The image is processed in memory and is not saved."""
    # Read at most limit + 1 bytes so an oversized upload is never fully loaded into memory.
    data = await file.read(settings.max_upload_bytes + 1)
    await file.close()

    try:
        return validate_image(file.filename, data)
    except ImageValidationError as exc:
        raise HTTPException(
            status_code=exc.status_code,
            detail={"code": exc.code, "message": exc.message},
        ) from exc
