from functools import lru_cache
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    # Upstream providers
    gemini_api_key: str = ""
    openai_api_key: str = ""
    anthropic_api_key: str = ""
    azure_openai_api_key: str = ""
    azure_openai_endpoint: str = ""
    azure_openai_api_version: str = "2024-10-21"
    aws_access_key_id: str = ""
    aws_secret_access_key: str = ""
    aws_region: str = "us-east-1"

    # Infrastructure
    redis_url: str = "redis://localhost:6379/0"
    database_url: str = "postgresql+asyncpg://aegisops:aegisops@localhost:5432/aegisops"

    # Auth & JWT
    jwt_secret: str = "aegisops-local-dev-jwt-secret-9f8e7d6c5b4a3210"
    jwt_algorithm: str = "HS256"
    jwt_expire_minutes: int = 1440

    # Gateway tuning
    default_fast_model: str = "gemini-3.5-flash-lite"
    default_balanced_model: str = "gemini-3.8-flash"
    default_frontier_model: str = "gemini-4-argon"
    default_embedding_model: str = "gemini-embedding-001"
    semantic_cache_threshold: float = 0.88
    semantic_cache_ttl_seconds: int = 900
    circuit_failure_threshold: int = 3
    circuit_cooldown_seconds: int = 30
    hedge_delay_seconds: float = 1.5
    budget_flush_interval_seconds: float = 0.5
    otel_flush_interval_seconds: float = 0.5


@lru_cache
def get_settings() -> Settings:
    return Settings()
