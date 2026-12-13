
import json

import pytest

from backend.core.circuit_breaker import (
    CircuitBreaker,
    CircuitConfig,
    CircuitOpenError,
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


def create_breaker():

    clock = FakeClock()

    breaker = CircuitBreaker(clock=clock)

    breaker.configure(
        MODEL_ID,
        CircuitConfig(
            failure_threshold=3,
            recovery_timeout=60,
        ),
    )

    return breaker, clock


def simulate_failure(breaker):

    permit = breaker.acquire_request(MODEL_ID)

    breaker.record_failure(
        permit,
        "ServiceUnavailable",
    )


def open_circuit(breaker):

    for _ in range(3):

        simulate_failure(breaker)


def test_initial_state():

    breaker, _ = create_breaker()

    status = breaker.get_status(MODEL_ID)

    assert status["state"] == "closed"

    assert breaker.can_request(MODEL_ID)


def test_successful_request():

    breaker, _ = create_breaker()

    permit = breaker.acquire_request(MODEL_ID)

    breaker.record_success(permit)

    status = breaker.get_status(MODEL_ID)

    assert status["total_successes"] == 1
    assert status["state"] == "closed"


def test_failure_below_threshold():

    breaker, _ = create_breaker()

    simulate_failure(breaker)
    simulate_failure(breaker)

    status = breaker.get_status(MODEL_ID)

    assert status["state"] == "closed"
    assert status["consecutive_failures"] == 2


def test_circuit_opens():

    breaker, _ = create_breaker()

    open_circuit(breaker)

    status = breaker.get_status(MODEL_ID)

    assert status["state"] == "open"
    assert status["times_opened"] == 1

    assert not breaker.can_request(MODEL_ID)


def test_open_circuit_rejects_request():

    breaker, _ = create_breaker()

    open_circuit(breaker)

    with pytest.raises(CircuitOpenError):

        breaker.acquire_request(MODEL_ID)

    status = breaker.get_status(MODEL_ID)

    assert status["total_rejections"] == 1


def test_half_open_transition():

    breaker, clock = create_breaker()

    open_circuit(breaker)

    clock.advance(61)

    status = breaker.get_status(MODEL_ID)

    assert status["state"] == "half_open"

    assert breaker.can_request(MODEL_ID)


def test_single_recovery_probe():

    breaker, clock = create_breaker()

    open_circuit(breaker)

    clock.advance(61)

    permit = breaker.acquire_request(MODEL_ID)

    assert permit.is_probe

    assert not breaker.can_request(MODEL_ID)

    with pytest.raises(CircuitOpenError):

        breaker.acquire_request(MODEL_ID)


def test_successful_recovery():

    breaker, clock = create_breaker()

    open_circuit(breaker)

    clock.advance(61)

    permit = breaker.acquire_request(MODEL_ID)

    breaker.record_success(permit)

    status = breaker.get_status(MODEL_ID)

    assert status["state"] == "closed"
    assert status["consecutive_failures"] == 0
    assert status["times_recovered"] == 1


def test_failed_recovery():

    breaker, clock = create_breaker()

    open_circuit(breaker)

    clock.advance(61)

    permit = breaker.acquire_request(MODEL_ID)

    breaker.record_failure(
        permit,
        "ServiceUnavailable",
    )

    status = breaker.get_status(MODEL_ID)

    assert status["state"] == "open"
    assert status["times_opened"] == 2
    assert status["recovery_remaining"] == 60


def test_success_resets_failures():

    breaker, _ = create_breaker()

    simulate_failure(breaker)
    simulate_failure(breaker)

    permit = breaker.acquire_request(MODEL_ID)

    breaker.record_success(permit)

    status = breaker.get_status(MODEL_ID)

    assert status["consecutive_failures"] == 0


def test_model_isolation():

    breaker, _ = create_breaker()

    open_circuit(breaker)

    assert not breaker.can_request(MODEL_ID)

    assert breaker.can_request(SECOND_MODEL_ID)


def test_stale_success_does_not_close_circuit():

    breaker, _ = create_breaker()

    old_permit = breaker.acquire_request(MODEL_ID)

    open_circuit(breaker)

    breaker.record_success(old_permit)

    status = breaker.get_status(MODEL_ID)

    assert status["state"] == "open"


def test_release_recovery_probe():

    breaker, clock = create_breaker()

    open_circuit(breaker)

    clock.advance(61)

    permit = breaker.acquire_request(MODEL_ID)

    breaker.release_request(permit)

    assert breaker.can_request(MODEL_ID)

    new_permit = breaker.acquire_request(MODEL_ID)

    assert new_permit.is_probe

    assert new_permit.generation != permit.generation


def test_invalid_model():

    breaker, _ = create_breaker()

    with pytest.raises(ValueError):

        breaker.get_status("invalid:model")


def test_invalid_configuration():

    with pytest.raises(ValueError):

        CircuitConfig(failure_threshold=0)

    with pytest.raises(ValueError):

        CircuitConfig(recovery_timeout=-1)


def test_reset():

    breaker, _ = create_breaker()

    open_circuit(breaker)

    breaker.reset(MODEL_ID)

    status = breaker.get_status(MODEL_ID)

    assert status["state"] == "closed"
    assert status["total_failures"] == 0


def test_circuit_summary():

    breaker, _ = create_breaker()

    open_circuit(breaker)

    summary = breaker.get_summary()

    print("\nCIRCUIT BREAKER SUMMARY")

    print(json.dumps(summary, indent=4))

    assert summary["total_models"] == 4
    assert summary["closed_circuits"] == 3
    assert summary["open_circuits"] == 1
    assert summary["half_open_circuits"] == 0
