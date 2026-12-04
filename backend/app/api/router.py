from fastapi import APIRouter

from app.api.routes import health, predict, upload

api_router = APIRouter(prefix="/api")
api_router.include_router(health.router)
api_router.include_router(upload.router)
api_router.include_router(predict.router)
