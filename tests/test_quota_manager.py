
import json

import pytest

from backend.core.quota_manager import (
    QuotaManager,
    QuotaLimits,
    QuotaExceededError,
)


MODEL_ID = "groq:openai/gpt-oss-120b"

SECOND_MODEL_ID = "groq:openai/gpt-oss-20b"


class FakeClock:

    def __init__(self):

        self.current_time = 100000.0

    def __call__(self):

        return self.current_time

    def advance(self, seconds):

        self.current_time += seconds


def test_initial_quota():

    manager = QuotaManager()

    allowed, reason = manager.can_request(
        MODEL_ID
    )

    assert allowed
    assert reason == "Quota available."


def test_request_reservation():

    manager = QuotaManager()

    manager.reserve_request(
        MODEL_ID,
        estimated_tokens=500,
    )

    status = manager.get_quota_status(
        MODEL_ID
    )

    assert status["usage"]["rpm"] == 1
    assert status["usage"]["rpd"] == 1
    assert status["usage"]["tpm"] == 500
    assert status["total_requests"] == 1


def test_rpm_limit():

    manager = QuotaManager()

    manager.configure_limits(
        MODEL_ID,
        QuotaLimits(2, 100, 10000),
    )

    manager.reserve_request(MODEL_ID)
    manager.reserve_request(MODEL_ID)

    allowed, reason = manager.can_request(
        MODEL_ID
    )

    assert not allowed
    assert reason == "RPM limit reached."

    with pytest.raises(QuotaExceededError):

        manager.reserve_request(MODEL_ID)


def test_rpd_limit():

    manager = QuotaManager()

    manager.configure_limits(
        MODEL_ID,
        QuotaLimits(10, 2, 10000),
    )

    manager.reserve_request(MODEL_ID)
    manager.reserve_request(MODEL_ID)

    allowed, reason = manager.can_request(
        MODEL_ID
    )

    assert not allowed
    assert reason == "RPD limit reached."


def test_tpm_limit():

    manager = QuotaManager()

    manager.configure_limits(
        MODEL_ID,
        QuotaLimits(10, 100, 1000),
    )

    manager.reserve_request(
        MODEL_ID,
        estimated_tokens=800,
    )

    allowed, reason = manager.can_request(
        MODEL_ID,
        estimated_tokens=300,
    )

    assert not allowed
    assert reason == "TPM limit reached."


def test_minute_window_recovery():

    clock = FakeClock()

    manager = QuotaManager(clock=clock)

    manager.configure_limits(
        MODEL_ID,
        QuotaLimits(1, 100, 10000),
    )

    manager.reserve_request(MODEL_ID)

    assert not manager.can_request(
        MODEL_ID
    )[0]

    clock.advance(61)

    assert manager.can_request(
        MODEL_ID
    )[0]

    status = manager.get_quota_status(
        MODEL_ID
    )

    assert status["usage"]["rpm"] == 0
    assert status["usage"]["rpd"] == 1


def test_daily_window_recovery():

    clock = FakeClock()

    manager = QuotaManager(clock=clock)

    manager.configure_limits(
        MODEL_ID,
        QuotaLimits(10, 1, 10000),
    )

    manager.reserve_request(MODEL_ID)

    clock.advance(86401)

    assert manager.can_request(
        MODEL_ID
    )[0]

    status = manager.get_quota_status(
        MODEL_ID
    )

    assert status["usage"]["rpd"] == 0


def test_cooldown():

    clock = FakeClock()

    manager = QuotaManager(clock=clock)

    manager.set_cooldown(
        MODEL_ID,
        seconds=60,
    )

    allowed, reason = manager.can_request(
        MODEL_ID
    )

    assert not allowed
    assert reason == "Model is in cooldown."

    clock.advance(61)

    assert manager.can_request(
        MODEL_ID
    )[0]


def test_model_isolation():

    manager = QuotaManager()

    manager.configure_limits(
        MODEL_ID,
        QuotaLimits(1, 100, 10000),
    )

    manager.reserve_request(MODEL_ID)

    assert not manager.can_request(
        MODEL_ID
    )[0]

    assert manager.can_request(
        SECOND_MODEL_ID
    )[0]


def test_invalid_model():

    manager = QuotaManager()

    with pytest.raises(ValueError):

        manager.can_request(
            "invalid:unknown-model"
        )


def test_invalid_tokens():

    manager = QuotaManager()

    with pytest.raises(ValueError):

        manager.reserve_request(
            MODEL_ID,
            estimated_tokens=-100,
        )


def test_invalid_limits():

    with pytest.raises(ValueError):

        QuotaLimits(0, 100, 1000)


def test_blocked_request_tracking():

    manager = QuotaManager()

    manager.configure_limits(
        MODEL_ID,
        QuotaLimits(1, 100, 10000),
    )

    manager.reserve_request(MODEL_ID)

    with pytest.raises(QuotaExceededError):

        manager.reserve_request(MODEL_ID)

    status = manager.get_quota_status(
        MODEL_ID
    )

    assert status["blocked_requests"] == 1
    assert status["total_requests"] == 1


def test_quota_summary():

    manager = QuotaManager()

    manager.reserve_request(
        MODEL_ID,
        estimated_tokens=500,
    )

    manager.reserve_request(
        SECOND_MODEL_ID,
        estimated_tokens=700,
    )

    manager.set_cooldown(
        SECOND_MODEL_ID,
        seconds=60,
    )

    summary = manager.get_summary()

    print("\nQUOTA MANAGEMENT SUMMARY")

    print(json.dumps(summary, indent=4))

    assert summary["total_models"] == 4
    assert summary["total_requests"] == 2
    assert summary["total_estimated_tokens"] == 1200
    assert summary["blocked_requests"] == 0
    assert summary["models_in_cooldown"] == 1
