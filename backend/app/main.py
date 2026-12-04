import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.api.router import api_router
from app.config import settings
from app.services.skin_prediction import ModelUnavailableError, get_skin_predictor

logger = logging.getLogger("uvicorn.error")


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Load the trained model once at startup. A missing model is not fatal: the rest of the API still works
    # and /api/predict/skin answers 503 until a checkpoint exists. Nothing is trained or downloaded here.
    try:
        get_skin_predictor().ensure_loaded()
    except ModelUnavailableError as exc:
        logger.warning("Skin model not loaded at startup: %s", exc)
    yield


app = FastAPI(
    title=f"{settings.app_name} API",
    description="Preliminary screening and self-care assistant. Not a medical diagnosis tool.",
    version="0.1.0",
    lifespan=lifespan,
)

# Explicit origins only (never "*"). Configure via CORS_ORIGINS.
app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origin_list,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["*"],
)

app.include_router(api_router)
