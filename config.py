from functools import lru_cache

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    APP_NAME: str = "Talent Market Scout"
    APP_ENV: str = "development"

    # LLM configuration
    GEMINI_API_KEY: str | None = None
    GEMINI_MODEL: str = "gemini-3.1-flash-lite"
    EVAL_JUDGE_MODEL: str | None = None

    # Adzuna configuration
    ADZUNA_APP_ID: str | None = None
    ADZUNA_APP_KEY: str | None = None
    ADZUNA_BASE_URL: str = "https://api.adzuna.com/v1/api"
    ADZUNA_COUNTRY: str = "in"
    ADZUNA_MAX_RETRIES: int = 2
    ADZUNA_RETRY_BASE_SECONDS: float = 1.0

    # Agent configuration
    DEFAULT_TARGET_POSTINGS: int = 100
    MIN_RELEVANT_POSTINGS: int = 25
    MAX_SEARCH_RETRIES: int = 2

    # Processing configuration
    ANALYSIS_BATCH_SIZE: int = 50
    REQUEST_TIMEOUT_SECONDS: int = 20

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=True,
    )


@lru_cache
def get_settings() -> Settings:
    return Settings()