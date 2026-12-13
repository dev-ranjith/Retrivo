
import pytest

from backend.core.retry_engine import (
    ErrorCategory,
    RecoveryAction,
    ErrorClassifier,
    RetryConfig,
    RetryEngine,
)


class MockAPIError(Exception):

    def __init__(
        self,
        message,
        status_code,
        headers=None,
    ):

        super().__init__(message)

        self.status_code = status_code

        self.headers = headers or {}


def create_engine():

    return RetryEngine(
        RetryConfig(
            max_retries=3,
            base_delay=1,
            max_delay=15,
            jitter=0,
        )
    )


def test_rate_limit():

    engine = create_engine()

    error = MockAPIError(
        "Too many requests",
        429,
    )

    decision = engine.decide(error)

    assert decision.category == ErrorCategory.RATE_LIMIT

    assert decision.action == RecoveryAction.COOLDOWN

    assert decision.cooldown_seconds == 60

    assert not decision.record_circuit_failure


def test_retry_after_header():

    engine = create_engine()

    error = MockAPIError(
        "Rate limit exceeded",
        429,
        {"Retry-After": "120"},
    )

    decision = engine.decide(error)

    assert decision.cooldown_seconds == 120


def test_daily_quota_exhausted():

    engine = create_engine()

    error = MockAPIError(
        "Daily quota exceeded",
        429,
    )

    decision = engine.decide(error)

    assert decision.category == ErrorCategory.QUOTA_EXHAUSTED

    assert decision.action == RecoveryAction.COOLDOWN

    assert decision.cooldown_seconds == 3600


def test_authentication_failure():

    engine = create_engine()

    error = MockAPIError(
        "Invalid API key",
        401,
    )

    decision = engine.decide(error)

    assert decision.category == ErrorCategory.AUTHENTICATION

    assert decision.action == RecoveryAction.FALLBACK

    assert decision.block_provider


def test_permission_denied():

    engine = create_engine()

    error = MockAPIError(
        "Permission denied",
        403,
    )

    decision = engine.decide(error)

    assert decision.category == ErrorCategory.PERMISSION

    assert decision.action == RecoveryAction.FALLBACK


def test_model_not_found():

    engine = create_engine()

    error = MockAPIError(
        "Model no longer available",
        404,
    )

    decision = engine.decide(error)

    assert decision.category == ErrorCategory.MODEL_NOT_FOUND

    assert decision.action == RecoveryAction.FALLBACK

    assert decision.cooldown_seconds == 3600


def test_server_error():

    engine = create_engine()

    error = MockAPIError(
        "Internal server error",
        500,
    )

    decision = engine.decide(
        error,
        attempt=0,
    )

    assert decision.category == ErrorCategory.SERVER_ERROR

    assert decision.action == RecoveryAction.RETRY

    assert decision.record_circuit_failure


def test_service_unavailable():

    engine = create_engine()

    error = MockAPIError(
        "Service unavailable",
        503,
    )

    decision = engine.decide(error)

    assert decision.action == RecoveryAction.RETRY


def test_timeout():

    engine = create_engine()

    decision = engine.decide(
        TimeoutError("Request timed out")
    )

    assert decision.category == ErrorCategory.TIMEOUT

    assert decision.action == RecoveryAction.RETRY


def test_connection_error():

    engine = create_engine()

    decision = engine.decide(
        ConnectionError("Network unavailable")
    )

    assert decision.category == ErrorCategory.CONNECTION

    assert decision.action == RecoveryAction.RETRY


def test_invalid_request():

    engine = create_engine()

    error = MockAPIError(
        "Invalid request parameters",
        400,
    )

    decision = engine.decide(error)

    assert decision.category == ErrorCategory.INVALID_REQUEST

    assert decision.action == RecoveryAction.STOP


def test_content_policy():

    engine = create_engine()

    error = MockAPIError(
        "content_policy_violation",
        400,
    )

    decision = engine.decide(error)

    assert decision.category == ErrorCategory.CONTENT_BLOCKED

    assert decision.action == RecoveryAction.STOP


def test_unknown_error():

    engine = create_engine()

    decision = engine.decide(
        RuntimeError("Unexpected application error")
    )

    assert decision.category == ErrorCategory.UNKNOWN

    assert decision.action == RecoveryAction.STOP


def test_retry_limit():

    engine = create_engine()

    error = MockAPIError(
        "Service unavailable",
        503,
    )

    decision = engine.decide(
        error,
        attempt=3,
    )

    assert decision.action == RecoveryAction.FALLBACK


def test_exponential_backoff():

    engine = create_engine()

    assert engine.calculate_backoff(0) == 1

    assert engine.calculate_backoff(1) == 2

    assert engine.calculate_backoff(2) == 4

    assert engine.calculate_backoff(3) == 8


def test_maximum_backoff():

    engine = create_engine()

    assert engine.calculate_backoff(20) == 15


def test_jitter():

    engine = RetryEngine(
        RetryConfig(
            base_delay=1,
            max_delay=15,
            jitter=0.25,
        )
    )

    delay = engine.calculate_backoff(1)

    assert 2 <= delay <= 2.5


def test_long_provider_wait():

    engine = create_engine()

    error = MockAPIError(
        "Service unavailable",
        503,
        {"Retry-After": "120"},
    )

    decision = engine.decide(error)

    assert decision.action == RecoveryAction.COOLDOWN

    assert decision.cooldown_seconds == 120


def test_invalid_attempt():

    engine = create_engine()

    with pytest.raises(ValueError):

        engine.calculate_backoff(-1)


def test_invalid_configuration():

    with pytest.raises(ValueError):

        RetryConfig(max_retries=-1)


def test_invalid_retry_header():

    classifier = ErrorClassifier()

    error = MockAPIError(
        "Rate limit",
        429,
        {"Retry-After": "invalid"},
    )

    info = classifier.classify(error)

    assert info.retry_after is None
