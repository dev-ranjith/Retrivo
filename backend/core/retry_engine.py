
import math
import random

from dataclasses import dataclass
from enum import Enum
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime

from backend.core.config import settings


class ErrorCategory(str, Enum):

    RATE_LIMIT = "rate_limit"
    QUOTA_EXHAUSTED = "quota_exhausted"
    AUTHENTICATION = "authentication"
    PERMISSION = "permission"
    MODEL_NOT_FOUND = "model_not_found"
    SERVER_ERROR = "server_error"
    TIMEOUT = "timeout"
    CONNECTION = "connection"
    INVALID_REQUEST = "invalid_request"
    CONTENT_BLOCKED = "content_blocked"
    UNKNOWN = "unknown"


class RecoveryAction(str, Enum):

    RETRY = "retry"
    FALLBACK = "fallback"
    COOLDOWN = "cooldown"
    STOP = "stop"


@dataclass(frozen=True)
class ErrorInfo:

    category: ErrorCategory
    error_type: str
    status_code: int | None = None
    retry_after: float | None = None


@dataclass(frozen=True)
class RetryDecision:

    action: RecoveryAction

    category: ErrorCategory

    delay_seconds: float = 0.0

    cooldown_seconds: float = 0.0

    record_circuit_failure: bool = False

    block_provider: bool = False

    reason: str = ""


@dataclass(frozen=True)
class RetryConfig:

    max_retries: int = settings.max_retries

    base_delay: float = 1.0

    max_delay: float = 15.0

    jitter: float = 0.25

    rate_limit_cooldown: float = 60.0

    quota_cooldown: float = 3600.0

    unavailable_model_cooldown: float = 3600.0

    def __post_init__(self):

        if (
            type(self.max_retries) is not int
            or self.max_retries < 0
        ):

            raise ValueError(
                "Max retries must be a non-negative integer."
            )

        values = (
            self.base_delay,
            self.max_delay,
            self.rate_limit_cooldown,
            self.quota_cooldown,
            self.unavailable_model_cooldown,
        )

        if any(
            not math.isfinite(value) or value <= 0
            for value in values
        ):

            raise ValueError(
                "Retry delays must be finite and positive."
            )

        if self.base_delay > self.max_delay:

            raise ValueError(
                "Base delay cannot exceed maximum delay."
            )

        if not 0 <= self.jitter <= 1:

            raise ValueError(
                "Jitter must be between zero and one."
            )


class ErrorClassifier:

    @staticmethod
    def get_status_code(error):

        response = getattr(
            error, "response", None
        )

        candidates = (
            getattr(error, "status_code", None),
            getattr(error, "code", None),
            getattr(response, "status_code", None),
        )

        for candidate in candidates:

            try:

                if candidate is None:
                    continue

                status = int(candidate)

                if 100 <= status <= 599:

                    return status

            except (TypeError, ValueError):

                continue

        return None

    @staticmethod
    def get_retry_after(error):

        response = getattr(
            error, "response", None
        )

        headers = getattr(
            response, "headers", None
        )

        if headers is None:

            headers = getattr(
                error, "headers", None
            )

        if not headers:

            return None

        value = (
            headers.get("retry-after")
            or headers.get("Retry-After")
        )

        if value is None:

            return None

        try:

            seconds = float(value)

            if math.isfinite(seconds) and seconds >= 0:

                return seconds

            return None

        except (TypeError, ValueError):

            pass

        try:

            retry_time = parsedate_to_datetime(
                str(value)
            )

            if retry_time.tzinfo is None:

                retry_time = retry_time.replace(
                    tzinfo=timezone.utc
                )

            return max(
                0.0,
                (
                    retry_time
                    - datetime.now(timezone.utc)
                ).total_seconds(),
            )

        except (TypeError, ValueError, OverflowError):

            return None

    def classify(self, error: Exception) -> ErrorInfo:

        error_type = type(error).__name__

        name = error_type.lower()

        message = str(error).lower()

        status = self.get_status_code(error)

        retry_after = self.get_retry_after(error)

        category = ErrorCategory.UNKNOWN

        if (
            "safety" in name
            or "contentfilter" in name
            or "content_policy_violation" in message
            or "blocked by safety" in message
        ):

            category = ErrorCategory.CONTENT_BLOCKED

        elif (
            status == 401
            or "authentication" in name
            or "unauthenticated" in name
        ):

            category = ErrorCategory.AUTHENTICATION

        elif (
            status == 403
            or "permissiondenied" in name
        ):

            category = ErrorCategory.PERMISSION

        elif (
            status == 404
            or "modelnotfound" in name
        ):

            category = ErrorCategory.MODEL_NOT_FOUND

        elif (
            status == 429
            or "ratelimit" in name
            or "resourceexhausted" in name
        ):

            if any(
                phrase in message
                for phrase in (
                    "daily quota",
                    "per day",
                    "requests per day",
                    "insufficient_quota",
                    "billing quota",
                )
            ):

                category = ErrorCategory.QUOTA_EXHAUSTED

            else:

                category = ErrorCategory.RATE_LIMIT

        elif (
            status in (408, 504)
            or "timeout" in name
        ):

            category = ErrorCategory.TIMEOUT

        elif (
            status is not None
            and 500 <= status <= 599
        ):

            category = ErrorCategory.SERVER_ERROR

        elif (
            "serviceunavailable" in name
            or "internalservererror" in name
        ):

            category = ErrorCategory.SERVER_ERROR

        elif (
            "connection" in name
            or "connecterror" in name
            or "networkerror" in name
        ):

            category = ErrorCategory.CONNECTION

        elif (
            status in (400, 413, 422)
            or "badrequest" in name
            or "invalidargument" in name
        ):

            category = ErrorCategory.INVALID_REQUEST

        return ErrorInfo(
            category=category,
            error_type=error_type,
            status_code=status,
            retry_after=retry_after,
        )


class RetryEngine:

    def __init__(
        self,
        config: RetryConfig | None = None,
    ):

        self.config = config or RetryConfig()

        self.classifier = ErrorClassifier()

    def calculate_backoff(
        self,
        attempt: int,
    ) -> float:

        if type(attempt) is not int or attempt < 0:

            raise ValueError(
                "Attempt must be a non-negative integer."
            )

        delay = min(
            self.config.max_delay,
            self.config.base_delay
            * (2 ** min(attempt, 30)),
        )

        jitter = random.uniform(
            0,
            delay * self.config.jitter,
        )

        return round(
            min(
                self.config.max_delay,
                delay + jitter,
            ),
            3,
        )

    def decide(
        self,
        error: Exception,
        attempt: int = 0,
    ) -> RetryDecision:

        if type(attempt) is not int or attempt < 0:

            raise ValueError(
                "Attempt must be a non-negative integer."
            )

        info = self.classifier.classify(error)

        category = info.category

        if category == ErrorCategory.RATE_LIMIT:

            cooldown = max(
                self.config.rate_limit_cooldown,
                info.retry_after or 0,
            )

            return RetryDecision(
                action=RecoveryAction.COOLDOWN,
                category=category,
                cooldown_seconds=cooldown,
                reason="Rate limit reached.",
            )

        if category == ErrorCategory.QUOTA_EXHAUSTED:

            cooldown = max(
                self.config.quota_cooldown,
                info.retry_after or 0,
            )

            return RetryDecision(
                action=RecoveryAction.COOLDOWN,
                category=category,
                cooldown_seconds=cooldown,
                reason="Provider quota exhausted.",
            )

        if category == ErrorCategory.MODEL_NOT_FOUND:

            return RetryDecision(
                action=RecoveryAction.FALLBACK,
                category=category,
                cooldown_seconds=(
                    self.config.unavailable_model_cooldown
                ),
                reason="Model is unavailable.",
            )

        if category == ErrorCategory.AUTHENTICATION:

            return RetryDecision(
                action=RecoveryAction.FALLBACK,
                category=category,
                block_provider=True,
                reason="Provider authentication failed.",
            )

        if category == ErrorCategory.PERMISSION:

            return RetryDecision(
                action=RecoveryAction.FALLBACK,
                category=category,
                cooldown_seconds=(
                    self.config.unavailable_model_cooldown
                ),
                reason="Model access denied.",
            )

        if category == ErrorCategory.CONTENT_BLOCKED:

            return RetryDecision(
                action=RecoveryAction.STOP,
                category=category,
                reason="Request blocked by content policy.",
            )

        if category == ErrorCategory.INVALID_REQUEST:

            return RetryDecision(
                action=RecoveryAction.STOP,
                category=category,
                reason="Request requires correction.",
            )

        if category in (
            ErrorCategory.SERVER_ERROR,
            ErrorCategory.TIMEOUT,
            ErrorCategory.CONNECTION,
        ):

            if attempt < self.config.max_retries:

                delay = max(
                    self.calculate_backoff(attempt),
                    info.retry_after or 0,
                )

                if delay > self.config.max_delay:

                    return RetryDecision(
                        action=RecoveryAction.COOLDOWN,
                        category=category,
                        cooldown_seconds=delay,
                        record_circuit_failure=True,
                        reason="Provider requested longer wait.",
                    )

                return RetryDecision(
                    action=RecoveryAction.RETRY,
                    category=category,
                    delay_seconds=delay,
                    record_circuit_failure=True,
                    reason="Temporary provider failure.",
                )

            return RetryDecision(
                action=RecoveryAction.FALLBACK,
                category=category,
                record_circuit_failure=True,
                reason="Retry limit reached.",
            )

        return RetryDecision(
            action=RecoveryAction.STOP,
            category=category,
            reason="Unclassified error requires investigation.",
        )


# Shared application-level retry engine
retry_engine = RetryEngine()
