
import time
import logging

# RETRIVO_ROUTER_DIAGNOSTICS
logger = logging.getLogger("uvicorn.error")

from dataclasses import dataclass, field
from typing import Any

from backend.core.model_registry import (
    TaskType,
    get_models_for_task,
)

from backend.core.provider_factory import (
    get_model,
    is_provider_configured,
    ProviderFactoryError,
)

from backend.core.model_health import (
    health_monitor,
)

from backend.core.quota_manager import (
    quota_manager,
    QuotaExceededError,
)

from backend.core.circuit_breaker import (
    circuit_breaker,
    CircuitOpenError,
)

from backend.core.retry_engine import (
    retry_engine,
    ErrorCategory,
    RecoveryAction,
)


class RouterError(Exception):
    """Base exception for model routing errors."""


class NoAvailableModelError(RouterError):
    """Raised when no eligible model is available."""


class AIRequestFailedError(RouterError):
    """Raised when an AI request cannot be completed."""


@dataclass(frozen=True)
class RouterConfig:

    max_total_attempts: int = 6

    max_elapsed_seconds: float = 120.0

    default_estimated_tokens: int = 1500

    def __post_init__(self):

        if (
            type(self.max_total_attempts) is not int
            or self.max_total_attempts < 1
        ):

            raise ValueError(
                "Maximum attempts must be positive."
            )

        if (
            type(self.default_estimated_tokens) is not int
            or self.default_estimated_tokens < 1
        ):

            raise ValueError(
                "Estimated tokens must be positive."
            )

        import math

        if (
            not math.isfinite(self.max_elapsed_seconds)
            or self.max_elapsed_seconds <= 0
        ):

            raise ValueError(
                "Maximum elapsed time must be finite and positive."
            )


@dataclass
class AttemptRecord:

    model_id: str

    provider: str

    attempt_number: int

    status: str

    latency: float = 0.0

    error_category: str | None = None

    recovery_action: str | None = None

    reason: str | None = None


@dataclass
class RouterResponse:

    content: str

    model_id: str

    model_name: str

    provider: str

    task_type: str

    latency: float

    total_latency: float

    total_attempts: int

    fallback_used: bool

    usage_metadata: dict = field(
        default_factory=dict
    )

    attempts: list[AttemptRecord] = field(
        default_factory=list
    )

    raw_response: Any = field(
        default=None,
        repr=False,
    )

    def to_dict(self) -> dict:

        return {
            "content": self.content,

            "model_id": self.model_id,

            "model_name": self.model_name,

            "provider": self.provider,

            "task_type": self.task_type,

            "latency": self.latency,

            "total_latency": self.total_latency,

            "total_attempts": self.total_attempts,

            "fallback_used": self.fallback_used,

            "usage_metadata": self.usage_metadata,

            "attempts": [
                {
                    "model_id": item.model_id,
                    "provider": item.provider,
                    "attempt_number": item.attempt_number,
                    "status": item.status,
                    "latency": item.latency,
                    "error_category": item.error_category,
                    "recovery_action": item.recovery_action,
                    "reason": item.reason,
                }
                for item in self.attempts
            ],
        }


class ModelRouter:

    def __init__(
        self,
        config: RouterConfig | None = None,
        model_loader=None,
        model_selector=None,
        provider_checker=None,
        health=None,
        quota=None,
        breaker=None,
        retry=None,
        clock=None,
        sleeper=None,
    ):

        self.config = config or RouterConfig()

        self._model_loader = (
            model_loader or get_model
        )

        self._model_selector = (
            model_selector or get_models_for_task
        )

        self._provider_checker = (
            provider_checker or is_provider_configured
        )

        self.health = health or health_monitor

        self.quota = quota or quota_manager

        self.breaker = breaker or circuit_breaker

        self.retry = retry or retry_engine

        self._clock = clock or time.monotonic

        self._sleep = sleeper or time.sleep

    @staticmethod
    def extract_content(response) -> str:

        content = getattr(
            response,
            "content",
            "",
        )

        if isinstance(content, str):

            return content

        if isinstance(content, list):

            parts = []

            for item in content:

                if isinstance(item, str):

                    parts.append(item)

                elif isinstance(item, dict):

                    if item.get("type") == "text":

                        value = item.get("text", "")

                        if isinstance(value, str):

                            parts.append(value)

            return "\n".join(parts)

        return ""

    @staticmethod
    def extract_usage(response) -> dict:

        usage = getattr(
            response,
            "usage_metadata",
            None,
        )

        if isinstance(usage, dict):

            return dict(usage)

        return {}

    def get_candidates(
        self,
        task_type: TaskType,
    ) -> list:

        candidates = self._model_selector(
            task_type,
            require_verified_free_tier=True,
        )

        return [
            model
            for model in candidates
            if (
                model.enabled
                and model.free_tier_verified
                and self._provider_checker(
                    model.provider
                )
            )
        ]

    def _time_remaining(
        self,
        started_at: float,
    ) -> float:

        return (
            self.config.max_elapsed_seconds
            - (self._clock() - started_at)
        )

    def invoke(
        self,
        messages,
        task_type: TaskType = TaskType.GENERAL,
        estimated_tokens: int | None = None,
        tools: list | None = None,
    ) -> RouterResponse:

        task_type = TaskType(task_type)

        if not messages:

            raise ValueError(
                "Messages cannot be empty."
            )

        if tools and task_type != TaskType.TOOL_EXECUTION:

            raise ValueError(
                "Tool binding requires TOOL_EXECUTION task type."
            )

        if estimated_tokens is None:

            estimated_tokens = (
                self.config.default_estimated_tokens
            )

        if (
            type(estimated_tokens) is not int
            or estimated_tokens <= 0
        ):

            raise ValueError(
                "Estimated tokens must be positive."
            )

        started_at = self._clock()

        candidates = self.get_candidates(task_type)

        logger.info(
            "AI routing: task=%s candidates=%s",
            task_type.value,
            [item.model_id for item in candidates],
        )

        if not candidates:

            raise NoAvailableModelError(
                "No configured, verified free-tier model "
                "supports this task."
            )

        attempts = []

        blocked_providers = set()

        total_attempts = 0

        for candidate in candidates:

            model_id = candidate.model_id

            provider = candidate.provider.value

            if provider in blocked_providers:

                continue

            model_attempt = 0

            while (
                total_attempts
                < self.config.max_total_attempts
                and self._time_remaining(started_at) > 0
            ):

                if not self.health.is_available(
                    model_id
                ):

                    break

                if not self.breaker.can_request(
                    model_id
                ):

                    break

                allowed, _ = self.quota.can_request(
                    model_id,
                    estimated_tokens,
                )

                if not allowed:

                    logger.warning(
                        "AI model skipped: model=%s reason=local_quota",
                        model_id,
                    )

                    break

                try:

                    model = self._model_loader(
                        model_id,
                        require_verified_free_tier=True,
                    )

                    if tools:

                        model = model.bind_tools(tools)

                except ProviderFactoryError:

                    logger.warning(
                        "AI model skipped: model=%s reason=provider_initialization",
                        model_id,
                    )

                    break

                try:

                    permit = (
                        self.breaker.acquire_request(
                            model_id
                        )
                    )

                except CircuitOpenError:

                    break

                finalized = False

                try:

                    try:

                        self.quota.reserve_request(
                            model_id,
                            estimated_tokens,
                        )

                    except QuotaExceededError:

                        break

                    total_attempts += 1

                    request_started = self._clock()

                    try:

                        response = model.invoke(
                            messages
                        )

                    except Exception as error:

                        latency = round(
                            self._clock()
                            - request_started,
                            3,
                        )

                        decision = self.retry.decide(
                            error,
                            attempt=model_attempt,
                        )

                        self.health.record_failure(
                            model_id,
                            type(error).__name__,
                            cooldown_seconds=(
                                decision.cooldown_seconds
                            ),
                        )

                        if decision.record_circuit_failure:

                            self.breaker.record_failure(
                                permit,
                                type(error).__name__,
                            )

                        else:

                            self.breaker.release_request(
                                permit
                            )

                        finalized = True

                        attempts.append(
                            AttemptRecord(
                                model_id=model_id,
                                provider=provider,
                                attempt_number=total_attempts,
                                status="failed",
                                latency=latency,
                                error_category=(
                                    decision.category.value
                                ),
                                recovery_action=(
                                    decision.action.value
                                ),
                                reason=decision.reason,
                            )
                        )

                        status_code = getattr(
                            error, "status_code", None
                        )

                        if not isinstance(status_code, int):
                            status_code = None

                        logger.warning(
                            "AI failure: model=%s provider=%s error=%s "
                            "http_status=%s category=%s action=%s cooldown=%s",
                            model_id,
                            provider,
                            type(error).__name__,
                            status_code,
                            decision.category.value,
                            decision.action.value,
                            decision.cooldown_seconds,
                        )

                        if decision.block_provider:

                            blocked_providers.add(
                                provider
                            )

                        if decision.cooldown_seconds > 0:

                            self.quota.set_cooldown(
                                model_id,
                                decision.cooldown_seconds,
                            )

                            if decision.category in (
                                ErrorCategory.RATE_LIMIT,
                                ErrorCategory.QUOTA_EXHAUSTED,
                            ):

                                # Conservative provider-wide
                                # cooldown for this request.

                                blocked_providers.add(
                                    provider
                                )

                                for other in candidates:

                                    if other.provider == candidate.provider:

                                        self.quota.set_cooldown(
                                            other.model_id,
                                            decision.cooldown_seconds,
                                        )

                        if decision.action == RecoveryAction.STOP:

                            raise AIRequestFailedError(
                                decision.reason
                            ) from None

                        if decision.action == RecoveryAction.RETRY:

                            if (
                                total_attempts
                                >= self.config.max_total_attempts
                            ):

                                break

                            if not self.breaker.can_request(
                                model_id
                            ):

                                break

                            if (
                                decision.delay_seconds
                                >= self._time_remaining(
                                    started_at
                                )
                            ):

                                break

                            model_attempt += 1

                            self._sleep(
                                decision.delay_seconds
                            )

                            continue

                        # FALLBACK or COOLDOWN

                        break

                    latency = round(
                        self._clock()
                        - request_started,
                        3,
                    )

                    self.breaker.record_success(
                        permit
                    )

                    finalized = True

                    self.health.record_success(
                        model_id,
                        latency,
                    )

                    attempts.append(
                        AttemptRecord(
                            model_id=model_id,
                            provider=provider,
                            attempt_number=total_attempts,
                            status="success",
                            latency=latency,
                        )
                    )

                    return RouterResponse(
                        content=self.extract_content(
                            response
                        ),

                        model_id=model_id,

                        model_name=candidate.model_name,

                        provider=provider,

                        task_type=task_type.value,

                        latency=latency,

                        total_latency=round(
                            self._clock()
                            - started_at,
                            3,
                        ),

                        total_attempts=total_attempts,

                        fallback_used=(
                            model_id
                            != candidates[0].model_id
                        ),

                        usage_metadata=(
                            self.extract_usage(response)
                        ),

                        attempts=attempts,

                        raw_response=response,
                    )

                finally:

                    if not finalized:

                        self.breaker.release_request(
                            permit
                        )

            if (
                total_attempts
                >= self.config.max_total_attempts
                or self._time_remaining(started_at) <= 0
            ):

                break

        if total_attempts == 0:

            raise NoAvailableModelError(
                "Eligible models are currently unavailable "
                "or have insufficient quota."
            )

        raise AIRequestFailedError(
            f"AI request failed after "
            f"{total_attempts} attempt(s)."
        )

    def get_system_status(self) -> dict:

        return {
            "router": {
                "max_total_attempts": (
                    self.config.max_total_attempts
                ),

                "max_elapsed_seconds": (
                    self.config.max_elapsed_seconds
                ),

                "verified_free_tier_required": True,
            },

            "health": self.health.get_summary(),

            "quota": self.quota.get_summary(),

            "circuit_breaker": (
                self.breaker.get_summary()
            ),

            "available_models_by_task": {
                task.value: [
                    model.model_id
                    for model in self.get_candidates(task)
                ]
                for task in TaskType
            },
        }


# Shared application-level AI router
model_router = ModelRouter()
