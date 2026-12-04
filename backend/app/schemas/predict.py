from pydantic import BaseModel, Field

DISCLAIMER = (
    "Experimental AI screening result. This is not a medical diagnosis and must not be used to decide "
    "on treatment. Scores are the model's raw output, not calibrated probabilities. The model was "
    "trained only on dermoscopic images of 7 lesion types and cannot recognise other conditions or "
    "tell when an image is outside what it was trained on. See a qualified healthcare professional "
    "about any skin concern."
)


class ClassScore(BaseModel):
    class_code: str = Field(description="Model class code, e.g. NV")
    label: str = Field(description="Human-readable class name")
    confidence: float = Field(ge=0, le=1, description="Softmax score (not a calibrated probability)")


class ModelInfo(BaseModel):
    architecture: str
    classes: list[str]
    trained_epoch: int | None = None


class SkinPredictionResponse(BaseModel):
    filename: str
    experimental: bool = True
    predicted_class: ClassScore
    top_predictions: list[ClassScore]
    all_scores: dict[str, float]
    model: ModelInfo
    disclaimer: str = DISCLAIMER
