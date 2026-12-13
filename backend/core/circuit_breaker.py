
import math
import time

from dataclasses import dataclass
from enum import Enum
from threading import RLock

from backend.core.model_registry import get_all_models


class CircuitState(str, Enum):

    CLOSED = "closed"
    OPEN = "open"
    HALF_OPEN = "half_open"


class CircuitOpenError(Exception):
    """Raised when a circuit blocks a request."""


@dataclass(frozen=True)
class CircuitConfig:

    failure_threshold: int = 3
    recovery_timeout: float = 60.0

    def __post_init__(self):

        if (
            type(self.failure_threshold) is not int
            or self.failure_threshold < 1
        ):

            raise ValueError(
                "Failure threshold must be a positive integer."
            )

        if (
            not math.isfinite(self.recovery_timeout)
            or self.recovery_timeout <= 0
        ):

            raise ValueError(
                "Recovery timeout must be finite and positive."
            )


@dataclass
class ModelCircuit:

    model_id: str

    config: CircuitConfig

    state: CircuitState = CircuitState.CLOSED

    consecutive_failures: int = 0

    opened_at: float | None = None

    probe_in_progress: bool = False

    generation: int = 0

    total_successes: int = 0
    total_failures: int = 0
    total_rejections: int = 0

    times_opened: int = 0
    times_recovered: int = 0

    last_error_type: str | None = None


@dataclass(frozen=True)
class CircuitPermit:

    model_id: str
    generation: int
    is_probe: bool


class CircuitBreaker:

    def __init__(self, clock=None):

        self._lock = RLock()

        self._clock = clock or time.monotonic

        self._circuits = {
            model.model_id: ModelCircuit(
                model_id=model.model_id,
                config=CircuitConfig(),
            )
            for model in get_all_models()
        }

    def _get_circuit(
        self,
        model_id: str,
    ) -> ModelCircuit:

        if model_id not in self._circuits:

            raise ValueError(
                f"Unknown model: {model_id}"
            )

        return self._circuits[model_id]

    def configure(
        self,
        model_id: str,
        config: CircuitConfig,
    ) -> None:

        with self._lock:

            circuit = self._get_circuit(model_id)

            circuit.config = config

    def _refresh_state(
        self,
        circuit: ModelCircuit,
    ) -> None:

        if (
            circuit.state == CircuitState.OPEN
            and circuit.opened_at is not None
        ):

            elapsed = (
                self._clock() - circuit.opened_at
            )

            if elapsed >= circuit.config.recovery_timeout:

                circuit.state = CircuitState.HALF_OPEN

                circuit.probe_in_progress = False

    def _open_circuit(
        self,
        circuit: ModelCircuit,
    ) -> None:

        circuit.state = CircuitState.OPEN

        circuit.opened_at = self._clock()

        circuit.probe_in_progress = False

        circuit.generation += 1

        circuit.times_opened += 1

    def _close_circuit(
        self,
        circuit: ModelCircuit,
    ) -> None:

        if circuit.state != CircuitState.CLOSED:

            circuit.times_recovered += 1

            circuit.generation += 1

        circuit.state = CircuitState.CLOSED

        circuit.consecutive_failures = 0

        circuit.opened_at = None

        circuit.probe_in_progress = False

        circuit.last_error_type = None

    def can_request(
        self,
        model_id: str,
    ) -> bool:

        with self._lock:

            circuit = self._get_circuit(model_id)

            self._refresh_state(circuit)

            if circuit.state == CircuitState.OPEN:

                return False

            if circuit.state == CircuitState.HALF_OPEN:

                return not circuit.probe_in_progress

            return True

    def acquire_request(
        self,
        model_id: str,
    ) -> CircuitPermit:

        with self._lock:

            circuit = self._get_circuit(model_id)

            self._refresh_state(circuit)

            if circuit.state == CircuitState.OPEN:

                circuit.total_rejections += 1

                raise CircuitOpenError(
                    f"Circuit is open: {model_id}"
                )

            if circuit.state == CircuitState.HALF_OPEN:

                if circuit.probe_in_progress:

                    circuit.total_rejections += 1

                    raise CircuitOpenError(
                        f"Recovery probe already running: "
                        f"{model_id}"
                    )

                circuit.probe_in_progress = True

            return CircuitPermit(
                model_id=model_id,
                generation=circuit.generation,
                is_probe=(
                    circuit.state == CircuitState.HALF_OPEN
                ),
            )

    def record_success(
        self,
        permit: CircuitPermit,
    ) -> None:

        with self._lock:

            circuit = self._get_circuit(
                permit.model_id
            )

            circuit.total_successes += 1

            # Ignore stale requests for state transitions.
            if permit.generation != circuit.generation:

                return

            if permit.is_probe:

                if (
                    circuit.state == CircuitState.HALF_OPEN
                    and circuit.probe_in_progress
                ):

                    self._close_circuit(circuit)

                return

            if circuit.state == CircuitState.CLOSED:

                circuit.consecutive_failures = 0

                circuit.last_error_type = None

    def record_failure(
        self,
        permit: CircuitPermit,
        error_type: str,
    ) -> None:

        with self._lock:

            circuit = self._get_circuit(
                permit.model_id
            )

            circuit.total_failures += 1

            if permit.generation != circuit.generation:

                return

            circuit.last_error_type = error_type

            if permit.is_probe:

                if (
                    circuit.state == CircuitState.HALF_OPEN
                    and circuit.probe_in_progress
                ):

                    circuit.consecutive_failures += 1

                    self._open_circuit(circuit)

                return

            if circuit.state == CircuitState.CLOSED:

                circuit.consecutive_failures += 1

                if (
                    circuit.consecutive_failures
                    >= circuit.config.failure_threshold
                ):

                    self._open_circuit(circuit)

    def release_request(
        self,
        permit: CircuitPermit,
    ) -> None:

        # Release a probe if no API request was made.

        with self._lock:

            circuit = self._get_circuit(
                permit.model_id
            )

            if permit.generation != circuit.generation:

                return

            if (
                permit.is_probe
                and circuit.state == CircuitState.HALF_OPEN
                and circuit.probe_in_progress
            ):

                circuit.probe_in_progress = False

                circuit.generation += 1

    def get_status(
        self,
        model_id: str,
    ) -> dict:

        with self._lock:

            circuit = self._get_circuit(model_id)

            self._refresh_state(circuit)

            recovery_remaining = 0.0

            if (
                circuit.state == CircuitState.OPEN
                and circuit.opened_at is not None
            ):

                recovery_remaining = max(
                    0.0,
                    circuit.config.recovery_timeout
                    - (
                        self._clock()
                        - circuit.opened_at
                    ),
                )

            return {
                "model_id": model_id,

                "state": circuit.state.value,

                "consecutive_failures": (
                    circuit.consecutive_failures
                ),

                "failure_threshold": (
                    circuit.config.failure_threshold
                ),

                "recovery_timeout": (
                    circuit.config.recovery_timeout
                ),

                "recovery_remaining": round(
                    recovery_remaining,
                    2,
                ),

                "probe_in_progress": (
                    circuit.probe_in_progress
                ),

                "total_successes": (
                    circuit.total_successes
                ),

                "total_failures": (
                    circuit.total_failures
                ),

                "total_rejections": (
                    circuit.total_rejections
                ),

                "times_opened": circuit.times_opened,

                "times_recovered": (
                    circuit.times_recovered
                ),

                "last_error_type": (
                    circuit.last_error_type
                ),
            }

    def get_all_status(self) -> list[dict]:

        with self._lock:

            return [
                self.get_status(model_id)
                for model_id in self._circuits
            ]

    def get_summary(self) -> dict:

        with self._lock:

            circuits = self.get_all_status()

            return {
                "total_models": len(circuits),

                "closed_circuits": sum(
                    item["state"] == "closed"
                    for item in circuits
                ),

                "open_circuits": sum(
                    item["state"] == "open"
                    for item in circuits
                ),

                "half_open_circuits": sum(
                    item["state"] == "half_open"
                    for item in circuits
                ),

                "total_rejections": sum(
                    item["total_rejections"]
                    for item in circuits
                ),

                "total_recoveries": sum(
                    item["times_recovered"]
                    for item in circuits
                ),
            }

    def reset(
        self,
        model_id: str,
    ) -> None:

        with self._lock:

            circuit = self._get_circuit(model_id)

            self._circuits[model_id] = ModelCircuit(
                model_id=model_id,
                config=circuit.config,
                generation=circuit.generation + 1,
            )


# Shared application-level circuit breaker
circuit_breaker = CircuitBreaker()
