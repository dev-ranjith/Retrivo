
import math
import time

from collections import deque
from dataclasses import dataclass, field
from threading import RLock

from backend.core.model_registry import get_all_models


class QuotaExceededError(Exception):
    """Raised when a model has insufficient quota."""


@dataclass(frozen=True)
class QuotaLimits:

    requests_per_minute: int
    requests_per_day: int
    tokens_per_minute: int

    def __post_init__(self):

        values = (
            self.requests_per_minute,
            self.requests_per_day,
            self.tokens_per_minute,
        )

        if any(
            type(value) is not int or value <= 0
            for value in values
        ):

            raise ValueError(
                "Quota limits must be positive integers."
            )


@dataclass
class RequestRecord:

    timestamp: float
    estimated_tokens: int


@dataclass
class ModelQuota:

    limits: QuotaLimits

    requests: deque[RequestRecord] = field(
        default_factory=deque
    )

    cooldown_until: float = 0.0

    total_requests: int = 0
    total_estimated_tokens: int = 0
    blocked_requests: int = 0


# Conservative LOCAL development limits.
# These are not official provider quotas.
DEFAULT_LIMITS = QuotaLimits(
    requests_per_minute=3,
    requests_per_day=50,
    tokens_per_minute=6000,
)


class QuotaManager:

    def __init__(self, clock=None):

        self._lock = RLock()

        self._clock = clock or time.monotonic

        self._models = {
            model.model_id: ModelQuota(
                limits=DEFAULT_LIMITS
            )
            for model in get_all_models()
        }

    def _get_model(
        self,
        model_id: str,
    ) -> ModelQuota:

        if model_id not in self._models:

            raise ValueError(
                f"Unknown model: {model_id}"
            )

        return self._models[model_id]

    def _cleanup(
        self,
        quota: ModelQuota,
        now: float,
    ) -> None:

        day_cutoff = now - 86400

        while (
            quota.requests
            and quota.requests[0].timestamp <= day_cutoff
        ):

            quota.requests.popleft()

    def _get_usage(
        self,
        quota: ModelQuota,
        now: float,
    ) -> dict:

        self._cleanup(quota, now)

        minute_cutoff = now - 60

        minute_requests = [
            request
            for request in quota.requests
            if request.timestamp > minute_cutoff
        ]

        return {
            "requests_per_minute": len(
                minute_requests
            ),

            "requests_per_day": len(
                quota.requests
            ),

            "tokens_per_minute": sum(
                request.estimated_tokens
                for request in minute_requests
            ),
        }

    @staticmethod
    def _validate_tokens(
        estimated_tokens: int,
    ) -> None:

        if (
            type(estimated_tokens) is not int
            or estimated_tokens <= 0
        ):

            raise ValueError(
                "Estimated tokens must be a positive integer."
            )

    def configure_limits(
        self,
        model_id: str,
        limits: QuotaLimits,
    ) -> None:

        with self._lock:

            quota = self._get_model(model_id)

            quota.limits = limits

    def _check_quota(
        self,
        quota: ModelQuota,
        estimated_tokens: int,
        now: float,
    ) -> tuple[bool, str]:

        if now < quota.cooldown_until:

            return False, "Model is in cooldown."

        usage = self._get_usage(quota, now)

        limits = quota.limits

        if (
            usage["requests_per_minute"]
            >= limits.requests_per_minute
        ):

            return False, "RPM limit reached."

        if (
            usage["requests_per_day"]
            >= limits.requests_per_day
        ):

            return False, "RPD limit reached."

        if (
            usage["tokens_per_minute"]
            + estimated_tokens
            > limits.tokens_per_minute
        ):

            return False, "TPM limit reached."

        return True, "Quota available."

    def can_request(
        self,
        model_id: str,
        estimated_tokens: int = 1000,
    ) -> tuple[bool, str]:

        self._validate_tokens(
            estimated_tokens
        )

        with self._lock:

            quota = self._get_model(model_id)

            return self._check_quota(
                quota,
                estimated_tokens,
                self._clock(),
            )

    def reserve_request(
        self,
        model_id: str,
        estimated_tokens: int = 1000,
    ) -> None:

        self._validate_tokens(
            estimated_tokens
        )

        with self._lock:

            quota = self._get_model(model_id)

            now = self._clock()

            allowed, reason = self._check_quota(
                quota,
                estimated_tokens,
                now,
            )

            if not allowed:

                quota.blocked_requests += 1

                raise QuotaExceededError(
                    f"{model_id}: {reason}"
                )

            quota.requests.append(
                RequestRecord(
                    timestamp=now,
                    estimated_tokens=estimated_tokens,
                )
            )

            quota.total_requests += 1

            quota.total_estimated_tokens += (
                estimated_tokens
            )

    def set_cooldown(
        self,
        model_id: str,
        seconds: float,
    ) -> None:

        if not math.isfinite(seconds) or seconds < 0:

            raise ValueError(
                "Cooldown must be finite and non-negative."
            )

        with self._lock:

            quota = self._get_model(model_id)

            quota.cooldown_until = max(
                quota.cooldown_until,
                self._clock() + seconds,
            )

    def clear_cooldown(
        self,
        model_id: str,
    ) -> None:

        with self._lock:

            quota = self._get_model(model_id)

            quota.cooldown_until = 0.0

    def get_quota_status(
        self,
        model_id: str,
    ) -> dict:

        with self._lock:

            quota = self._get_model(model_id)

            now = self._clock()

            usage = self._get_usage(
                quota,
                now,
            )

            limits = quota.limits

            return {
                "model_id": model_id,

                "limits": {
                    "rpm": limits.requests_per_minute,
                    "rpd": limits.requests_per_day,
                    "tpm": limits.tokens_per_minute,
                },

                "usage": {
                    "rpm": usage["requests_per_minute"],
                    "rpd": usage["requests_per_day"],
                    "tpm": usage["tokens_per_minute"],
                },

                "remaining": {
                    "rpm": max(
                        0,
                        limits.requests_per_minute
                        - usage["requests_per_minute"],
                    ),

                    "rpd": max(
                        0,
                        limits.requests_per_day
                        - usage["requests_per_day"],
                    ),

                    "tpm": max(
                        0,
                        limits.tokens_per_minute
                        - usage["tokens_per_minute"],
                    ),
                },

                "cooldown_remaining": round(
                    max(
                        0,
                        quota.cooldown_until - now,
                    ),
                    2,
                ),

                "total_requests": quota.total_requests,

                "total_estimated_tokens": (
                    quota.total_estimated_tokens
                ),

                "blocked_requests": (
                    quota.blocked_requests
                ),
            }

    def get_all_status(self) -> list[dict]:

        with self._lock:

            return [
                self.get_quota_status(model_id)
                for model_id in self._models
            ]

    def get_summary(self) -> dict:

        with self._lock:

            models = self.get_all_status()

            return {
                "total_models": len(models),

                "total_requests": sum(
                    model["total_requests"]
                    for model in models
                ),

                "total_estimated_tokens": sum(
                    model["total_estimated_tokens"]
                    for model in models
                ),

                "blocked_requests": sum(
                    model["blocked_requests"]
                    for model in models
                ),

                "models_in_cooldown": sum(
                    model["cooldown_remaining"] > 0
                    for model in models
                ),
            }


# Shared application-level quota manager
quota_manager = QuotaManager()
