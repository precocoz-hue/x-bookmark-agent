# .env를 읽고, REMINDER_DAYS_THRESHOLD(예: 기본 3일 또는 7일), MAX_REMIND_COUNT(예: 3회), 
# 데이터 파일 경로를 상수로 관리

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    DATABASE_URL: str
    OPENAI_API_KEY: str
    LLM_MODEL: str = "gpt-6-luna"
    EMBEDDING_MODEL: str = "text-embedding-3-small"
    EMBEDDING_DIM: int = 1536

    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8")


settings = Settings()