import io
import os
import warnings

from PIL import Image, UnidentifiedImageError

from app.config import settings
from app.schemas.upload import ImageDimensions, ImageValidationResponse

ALLOWED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}
ALLOWED_FORMATS = {"JPEG", "PNG", "WEBP"}

# Guard against decompression bombs (tiny files that expand to huge images).
Image.MAX_IMAGE_PIXELS = 50_000_000


class ImageValidationError(Exception):
    """Raised when an upload fails validation. Carries an HTTP status and a machine-readable code."""

    def __init__(self, status_code: int, code: str, message: str):
        super().__init__(message)
        self.status_code = status_code
        self.code = code
        self.message = message


def _safe_filename(filename: str | None) -> str:
    # Keep only the base name so a client-supplied path never reaches responses or logs.
    return os.path.basename((filename or "").replace("\\", "/")) or "unnamed"


def validate_image(filename: str | None, data: bytes) -> ImageValidationResponse:
    """Validate an uploaded image held in memory. Nothing is written to disk."""
    name = _safe_filename(filename)

    if len(data) == 0:
        raise ImageValidationError(422, "empty_file", "The uploaded file is empty.")

    if len(data) > settings.max_upload_bytes:
        raise ImageValidationError(
            413, "file_too_large", f"The file exceeds the {settings.max_upload_mb} MB limit."
        )

    if os.path.splitext(name)[1].lower() not in ALLOWED_EXTENSIONS:
        raise ImageValidationError(
            415, "unsupported_type", "Unsupported file type. Use JPG, JPEG, PNG or WEBP."
        )

    corrupt = ImageValidationError(
        422, "invalid_image", "The file is not a valid image or is corrupted."
    )

    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", Image.DecompressionBombWarning)

            # verify() checks file structure but invalidates the object, so reopen to decode.
            with Image.open(io.BytesIO(data)) as probe:
                probe.verify()

            with Image.open(io.BytesIO(data)) as img:
                img_format = img.format
                width, height = img.size
                img.load()  # full decode catches truncated data
    except Image.DecompressionBombError as exc:
        raise ImageValidationError(422, "image_too_large", "The image has too many pixels.") from exc
    except Image.DecompressionBombWarning as exc:
        raise ImageValidationError(422, "image_too_large", "The image has too many pixels.") from exc
    except (UnidentifiedImageError, OSError, SyntaxError, ValueError, EOFError) as exc:
        raise corrupt from exc

    # Extension and content must both be an allowed type; the content is what counts.
    if img_format not in ALLOWED_FORMATS:
        raise ImageValidationError(
            415, "unsupported_type", "Unsupported image format. Use JPG, JPEG, PNG or WEBP."
        )

    if width < settings.min_image_width or height < settings.min_image_height:
        raise ImageValidationError(
            422,
            "image_too_small",
            f"The image is {width} x {height} px. The minimum is "
            f"{settings.min_image_width} x {settings.min_image_height} px.",
        )

    return ImageValidationResponse(
        filename=name,
        format=img_format,
        dimensions=ImageDimensions(width=width, height=height),
        size_bytes=len(data),
        valid=True,
        message="File passed technical checks (type, size, readability, dimensions). "
        "This does not assess image quality for screening.",
    )
