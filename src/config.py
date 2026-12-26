# .env를 읽고, REMINDER_DAYS_THRESHOLD(예: 기본 3일 또는 7일), MAX_REMIND_COUNT(예: 3회), 
# 데이터 파일 경로를 상수로 관리

from pydantic import SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    DATABASE_URL: str
    OPENAI_API_KEY: str
    LLM_MODEL: str = "gpt-6-luna"
    EMBEDDING_MODEL: str = "text-embedding-3-small"
    EMBEDDING_DIM: int = 1536

    # 텔레그램 리마인드 (값은 .env에 적는다)
    TELEGRAM_BOT_TOKEN: SecretStr = SecretStr("")  # SecretStr = 출력해도 ****로 보임
    TELEGRAM_CHAT_ID: str = ""  # 내 채팅 번호. 이 채팅으로만 보내고, 여기서 누른 버튼만 처리

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",  # .env에 모르는 이름이 있어도 멈추지 않음
        hide_input_in_errors=True,  # 설정 오류가 나도 토큰 같은 값은 화면에 안 보임
    )


settings = Settings()