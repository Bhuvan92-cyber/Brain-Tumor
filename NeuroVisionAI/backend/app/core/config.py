from pathlib import Path
from urllib.parse import parse_qsl, urlencode, urlparse, urlunparse
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    app_name: str = "NeuroVision AI API"
    app_version: str = "0.1.0"
    database_url: str = "sqlite:///./neurovision.db"
    storage_dir: Path = Path(__file__).resolve().parents[3] / "storage"
    max_upload_bytes: int = 500 * 1024 * 1024  # 500 MB
    cors_origins: str = "http://localhost:5173,http://127.0.0.1:5173"
    cors_origin_regex: str | None = r"https://.*\.vercel\.app"

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    @property
    def normalized_database_url(self) -> str:
        url = self.database_url.strip()
        if url.startswith("postgres://"):
            url = url.replace("postgres://", "postgresql+pg8000://", 1)
        elif url.startswith("postgresql+psycopg://"):
            url = url.replace("postgresql+psycopg://", "postgresql+pg8000://", 1)
        elif url.startswith("postgresql://"):
            url = url.replace("postgresql://", "postgresql+pg8000://", 1)

        if url.startswith("postgresql+pg8000://"):
            parsed = urlparse(url)
            filtered_qs = [(k, v) for k, v in parse_qsl(parsed.query) if k.lower() != "sslmode"]
            url = urlunparse(parsed._replace(query=urlencode(filtered_qs)))
        return url

    @property
    def requires_ssl(self) -> bool:
        raw = self.database_url.lower()
        return "sslmode=require" in raw or "supabase" in raw or "neon.tech" in raw

    @property
    def cors_origin_list(self) -> list[str]:
        return [origin.strip() for origin in self.cors_origins.split(",") if origin.strip()]


settings = Settings()
