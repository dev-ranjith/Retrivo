
from functools import lru_cache

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_groq import ChatGroq

from backend.core.config import settings

from backend.core.model_registry import (
    Provider,
    ModelConfig,
    get_model_by_id,
)


class ProviderFactoryError(Exception):
    """Base exception for provider factory errors."""


class ProviderConfigurationError(ProviderFactoryError):
    """Raised when provider credentials are missing."""


class ModelInitializationError(ProviderFactoryError):
    """Raised when an AI model cannot be initialized."""


class UnsupportedModelError(ProviderFactoryError):
    """Raised when a model is unavailable in the registry."""


def is_provider_configured(provider: Provider) -> bool:

    if provider == Provider.GEMINI:
        return settings.gemini_configured

    if provider == Provider.GROQ:
        return settings.groq_configured

    return False


def create_gemini_model(
    model_config: ModelConfig,
) -> BaseChatModel:

    if not settings.gemini_configured:

        raise ProviderConfigurationError(
            "Gemini API key is not configured."
        )

    return ChatGoogleGenerativeAI(
        model=model_config.model_name,
        google_api_key=(
            settings.gemini_api_key.get_secret_value()
        ),
        vertexai=False,
        timeout=settings.request_timeout,
        max_retries=0,
    )


def create_groq_model(
    model_config: ModelConfig,
) -> BaseChatModel:

    if not settings.groq_configured:

        raise ProviderConfigurationError(
            "Groq API key is not configured."
        )

    return ChatGroq(
        model=model_config.model_name,
        api_key=(
            settings.groq_api_key.get_secret_value()
        ),
        temperature=0,
        timeout=settings.request_timeout,
        max_retries=0,
    )


@lru_cache(maxsize=16)
def get_model(
    model_id: str,
    *,
    require_verified_free_tier: bool = True,
) -> BaseChatModel:

    model_config = get_model_by_id(model_id)

    if model_config is None:

        raise UnsupportedModelError(
            f"Model is not registered: {model_id}"
        )

    if not model_config.enabled:

        raise UnsupportedModelError(
            f"Model is disabled: {model_id}"
        )

    if (
        require_verified_free_tier
        and not model_config.free_tier_verified
    ):

        raise UnsupportedModelError(
            f"Free-tier eligibility is not verified: "
            f"{model_id}"
        )

    if not is_provider_configured(
        model_config.provider
    ):

        raise ProviderConfigurationError(
            f"Provider is not configured: "
            f"{model_config.provider.value}"
        )

    try:

        if model_config.provider == Provider.GEMINI:

            return create_gemini_model(
                model_config
            )

        if model_config.provider == Provider.GROQ:

            return create_groq_model(
                model_config
            )

        raise UnsupportedModelError(
            "Unsupported AI provider."
        )

    except ProviderFactoryError:
        raise

    except Exception as error:

        raise ModelInitializationError(
            f"Failed to initialize {model_id}: "
            f"{type(error).__name__}"
        ) from None


def get_provider_status() -> dict:

    return {
        "gemini": {
            "configured": settings.gemini_configured,
        },
        "groq": {
            "configured": settings.groq_configured,
        },
    }


def get_factory_cache_info() -> dict:

    cache = get_model.cache_info()

    return {
        "hits": cache.hits,
        "misses": cache.misses,
        "max_size": cache.maxsize,
        "current_size": cache.currsize,
    }


def clear_model_cache() -> None:

    get_model.cache_clear()
