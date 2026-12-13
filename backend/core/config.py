
import os
from functools import lru_cache
from pathlib import Path
from typing import Literal

from dotenv import load_dotenv
from pydantic import BaseModel, Field, SecretStr


# Project root directory
BASE_DIR = Path(__file__).resolve().parents[2]

# Load environment variables
load_dotenv(BASE_DIR / ".env")


class Settings(BaseModel):

    # Application settings
    app_name: str = "Retrivo"
    app_version: str = "0.1.0"

    app_env: Literal[
        "development", "testing", "production"
    ] = "development"

    debug: bool = False

    # AI provider credentials
    gemini_api_key: SecretStr = SecretStr("")
    groq_api_key: SecretStr = SecretStr("")

    # Agent settings
    max_agent_steps: int = Field(default=10, ge=1, le=50)
    max_retries: int = Field(default=3, ge=0, le=5)
    request_timeout: int = Field(default=60, ge=5, le=300)

    # Privacy and security
    max_upload_size_mb: int = Field(default=10, ge=1, le=50)
    store_user_documents: bool = False
    require_human_approval: Literal[True] = True

    # Observability
    langsmith_tracing: bool = False

    @property
    def gemini_configured(self) -> bool:
        return bool(
            self.gemini_api_key.get_secret_value().strip()
        )

    @property
    def groq_configured(self) -> bool:
        return bool(
            self.groq_api_key.get_secret_value().strip()
        )


@lru_cache(maxsize=1)
def get_settings() -> Settings:

    return Settings(
        app_name=os.getenv("APP_NAME", "Retrivo"),
        app_version=os.getenv("APP_VERSION", "0.1.0"),
        app_env=os.getenv("APP_ENV", "development"),
        debug=os.getenv("DEBUG", "false"),

        gemini_api_key=os.getenv("GEMINI_API_KEY", ""),
        groq_api_key=os.getenv("GROQ_API_KEY", ""),

        max_agent_steps=os.getenv("MAX_AGENT_STEPS", "10"),
        max_retries=os.getenv("MAX_RETRIES", "3"),
        request_timeout=os.getenv("REQUEST_TIMEOUT", "60"),

        max_upload_size_mb=os.getenv(
            "MAX_UPLOAD_SIZE_MB", "10"
        ),

        store_user_documents=os.getenv(
            "STORE_USER_DOCUMENTS", "false"
        ),

        require_human_approval=os.getenv(
            "REQUIRE_HUMAN_APPROVAL", "true"
        ).strip().lower() == "true",

        langsmith_tracing=os.getenv(
            "LANGSMITH_TRACING", "false"
        ),
    )


settings = get_settings()
