
import json

import pytest

from backend.core.model_health import ModelHealthMonitor


MODEL_ID = "groq:openai/gpt-oss-120b"


def test_initial_state():

    monitor = ModelHealthMonitor()

    health = monitor.get_model_health(MODEL_ID)

    assert health["status"] == "unknown"
    assert health["total_requests"] == 0

    assert monitor.is_available(MODEL_ID)


def test_success_tracking():

    monitor = ModelHealthMonitor()

    monitor.record_success(MODEL_ID, 0.8)
    monitor.record_success(MODEL_ID, 1.2)

    health = monitor.get_model_health(MODEL_ID)

    assert health["status"] == "healthy"
    assert health["successful_requests"] == 2
    assert health["success_rate"] == 100.0
    assert health["average_latency"] == 1.0


def test_failure_tracking():

    monitor = ModelHealthMonitor()

    monitor.record_success(MODEL_ID, 1.0)

    monitor.record_failure(
        MODEL_ID,
        "RateLimitError",
    )

    health = monitor.get_model_health(MODEL_ID)

    assert health["status"] == "degraded"
    assert health["failed_requests"] == 1
    assert health["consecutive_failures"] == 1
    assert health["success_rate"] == 50.0


def test_cooldown():

    monitor = ModelHealthMonitor()

    monitor.record_failure(
        MODEL_ID,
        "RateLimitError",
        cooldown_seconds=60,
    )

    health = monitor.get_model_health(MODEL_ID)

    assert health["status"] == "unavailable"
    assert health["cooldown_remaining"] > 0

    assert not monitor.is_available(MODEL_ID)


def test_model_recovery():

    monitor = ModelHealthMonitor()

    monitor.record_failure(
        MODEL_ID,
        "ServiceUnavailable",
        cooldown_seconds=60,
    )

    monitor.clear_cooldown(MODEL_ID)

    assert monitor.is_available(MODEL_ID)

    monitor.record_success(MODEL_ID, 0.9)

    health = monitor.get_model_health(MODEL_ID)

    assert health["status"] == "healthy"
    assert health["consecutive_failures"] == 0
    assert health["cooldown_remaining"] == 0


def test_invalid_model():

    monitor = ModelHealthMonitor()

    with pytest.raises(ValueError):

        monitor.get_model_health(
            "invalid:unknown-model"
        )


def test_invalid_latency():

    monitor = ModelHealthMonitor()

    with pytest.raises(ValueError):

        monitor.record_success(MODEL_ID, -1)


def test_invalid_cooldown():

    monitor = ModelHealthMonitor()

    with pytest.raises(ValueError):

        monitor.set_cooldown(MODEL_ID, -10)


def test_reset():

    monitor = ModelHealthMonitor()

    monitor.record_success(MODEL_ID, 1.0)

    monitor.reset_all()

    summary = monitor.get_summary()

    assert summary["total_requests"] == 0
    assert summary["unknown_models"] == 4


def test_health_summary():

    monitor = ModelHealthMonitor()

    monitor.record_success(
        "groq:openai/gpt-oss-120b",
        0.99,
    )

    monitor.record_success(
        "groq:openai/gpt-oss-20b",
        0.68,
    )

    monitor.record_failure(
        "gemini:gemini-3.5-flash-lite",
        "RateLimitError",
        cooldown_seconds=60,
    )

    summary = monitor.get_summary()

    print("\nMODEL HEALTH SUMMARY")

    print(json.dumps(summary, indent=4))

    assert summary["total_models"] == 4
    assert summary["healthy_models"] == 2
    assert summary["unavailable_models"] == 1
    assert summary["unknown_models"] == 1
    assert summary["total_requests"] == 3
    assert summary["successful_requests"] == 2
    assert summary["failed_requests"] == 1
