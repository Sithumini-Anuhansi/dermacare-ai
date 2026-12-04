from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

REPO_ROOT = Path(__file__).resolve().parents[2]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    app_name: str = "DermaCare AI"
    cors_origins: str = "http://localhost:5173,http://127.0.0.1:5173"
    database_url: str = ""

    max_upload_mb: int = 10
    min_image_width: int = 224
    min_image_height: int = 224

    # Trained skin model. Defaults point at the repo's ml/ folder; override with env vars if deployed elsewhere.
    ml_dir: Path = REPO_ROOT / "ml"
    skin_model_dir: Path = REPO_ROOT / "ml" / "models" / "skin"

    @property
    def cors_origin_list(self) -> list[str]:
        return [o.strip() for o in self.cors_origins.split(",") if o.strip() and o.strip() != "*"]

    @property
    def max_upload_bytes(self) -> int:
        return self.max_upload_mb * 1024 * 1024


settings = Settings()
