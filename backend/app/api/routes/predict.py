import logging

from fastapi import APIRouter, Depends, File, HTTPException, UploadFile
from fastapi.concurrency import run_in_threadpool

from app.config import settings
from app.schemas.predict import ClassScore, ModelInfo, SkinPredictionResponse
from app.schemas.upload import ErrorResponse
from app.services.image_validation import ImageValidationError, validate_image
from app.services.skin_prediction import (
    ModelUnavailableError,
    PredictionError,
    SkinPredictor,
    get_skin_predictor,
)

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/predict", tags=["predict"])


def _error(status: int, code: str, message: str) -> HTTPException:
    return HTTPException(status_code=status, detail={"code": code, "message": message})


@router.post(
    "/skin",
    response_model=SkinPredictionResponse,
    responses={
        413: {"model": ErrorResponse, "description": "File too large"},
        415: {"model": ErrorResponse, "description": "Unsupported file type"},
        422: {"model": ErrorResponse, "description": "Corrupted, empty or too small image"},
        500: {"model": ErrorResponse, "description": "Prediction failed"},
        503: {"model": ErrorResponse, "description": "Model not available"},
    },
    summary="Experimental skin-lesion screening (not a diagnosis)",
)
async def predict_skin(
    file: UploadFile = File(..., description="JPG, JPEG, PNG or WEBP image"),
    predictor: SkinPredictor = Depends(get_skin_predictor),
):
    """Runs the trained EfficientNet-B0 on one image and returns the top predictions with raw model scores.
    The image is processed in memory and is not saved. This is an experimental screening aid, not a diagnosis."""
    # Read at most limit + 1 bytes so an oversized upload is never fully held in memory.
    data = await file.read(settings.max_upload_bytes + 1)
    await file.close()

    try:
        info = validate_image(file.filename, data)
    except ImageValidationError as exc:
        raise _error(exc.status_code, exc.code, exc.message) from exc

    try:
        result = await run_in_threadpool(predictor.predict, data)
    except ModelUnavailableError as exc:
        logger.error("Skin model unavailable: %s", exc)
        raise _error(503, "model_unavailable", ModelUnavailableError.public_message) from exc
    except PredictionError as exc:
        raise _error(500, "prediction_failed", "The image could not be analysed. Please try another image.") from exc

    def score(code: str, value: float) -> ClassScore:
        return ClassScore(class_code=code, label=result.labels[code], confidence=round(value, 6))

    top = [score(c, v) for c, v in result.top]
    return SkinPredictionResponse(
        filename=info.filename,
        predicted_class=top[0],
        top_predictions=top,
        all_scores={c: round(v, 6) for c, v in result.scores.items()},
        model=ModelInfo(
            architecture=result.architecture,
            classes=result.classes,
            trained_epoch=result.trained_epoch,
        ),
    )
