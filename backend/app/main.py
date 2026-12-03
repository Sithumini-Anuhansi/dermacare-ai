from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.api.router import api_router
from app.config import settings

app = FastAPI(
    title=f"{settings.app_name} API",
    description="Preliminary screening and self-care assistant. Not a medical diagnosis tool.",
    version="0.1.0",
)

# Explicit origins only (never "*"). Configure via CORS_ORIGINS.
app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origin_list,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["*"],
)

app.include_router(api_router)
