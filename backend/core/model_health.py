
import math
import time

from dataclasses import dataclass
from enum import Enum
from threading import RLock

from backend.core.model_registry import get_all_models


class HealthStatus(str, Enum):

    UNKNOWN = "unknown"
    HEALTHY = "healthy"
    DEGRADED = "degraded"
    UNAVAILABLE = "unavailable"


@dataclass
class ModelHealth:

    model_id: str

    total_requests: int = 0
    successful_requests: int = 0
    failed_requests: int = 0

    consecutive_failures: int = 0

    total_latency: float = 0.0
    last_latency: float = 0.0

    last_success_at: float | None = None
    last_failure_at: float | None = None

    last_error_type: str | None = None

    cooldown_until: float = 0.0

    @property
    def success_rate(self) -> float:

        if self.total_requests == 0:
            return 0.0

        return round(
            (
                self.successful_requests
                / self.total_requests
            ) * 100,
            2,
        )

    @property
    def average_latency(self) -> float:

        if self.successful_requests == 0:
            return 0.0

        return round(
            self.total_latency
            / self.successful_requests,
            3,
        )

    @property
    def cooldown_remaining(self) -> float:

        return round(
            max(
                0.0,
                self.cooldown_until - time.monotonic(),
            ),
            2,
        )

    @property
    def status(self) -> HealthStatus:

        if time.monotonic() < self.cooldown_until:

            return HealthStatus.UNAVAILABLE

        if self.total_requests == 0:

            return HealthStatus.UNKNOWN

        if self.consecutive_failures > 0:

            return HealthStatus.DEGRADED

        return HealthStatus.HEALTHY

    def to_dict(self) -> dict:

        return {
            "model_id": self.model_id,
            "status": self.status.value,
            "total_requests": self.total_requests,
            "successful_requests": self.successful_requests,
            "failed_requests": self.failed_requests,
            "consecutive_failures": self.consecutive_failures,
            "success_rate": self.success_rate,
            "average_latency": self.average_latency,
            "last_latency": round(self.last_latency, 3),
            "last_success_at": self.last_success_at,
            "last_failure_at": self.last_failure_at,
            "last_error_type": self.last_error_type,
            "cooldown_remaining": self.cooldown_remaining,
        }


class ModelHealthMonitor:

    def __init__(self):

        self._lock = RLock()

        self._models = {
            model.model_id: ModelHealth(
                model_id=model.model_id
            )
            for model in get_all_models()
        }

    def _get_model(
        self,
        model_id: str,
    ) -> ModelHealth:

        if model_id not in self._models:

            raise ValueError(
                f"Unknown model: {model_id}"
            )

        return self._models[model_id]

    def record_success(
        self,
        model_id: str,
        latency: float,
    ) -> None:

        if not math.isfinite(latency) or latency < 0:

            raise ValueError(
                "Latency must be finite and non-negative."
            )

        with self._lock:

            health = self._get_model(model_id)

            health.total_requests += 1
            health.successful_requests += 1

            health.consecutive_failures = 0

            health.total_latency += latency
            health.last_latency = latency

            health.last_success_at = time.time()

            health.last_error_type = None
            health.cooldown_until = 0.0

    def record_failure(
        self,
        model_id: str,
        error_type: str,
        cooldown_seconds: float = 0,
    ) -> None:

        if (
            not math.isfinite(cooldown_seconds)
            or cooldown_seconds < 0
        ):

            raise ValueError(
                "Cooldown must be finite and non-negative."
            )

        with self._lock:

            health = self._get_model(model_id)

            health.total_requests += 1
            health.failed_requests += 1

            health.consecutive_failures += 1

            health.last_failure_at = time.time()

            health.last_error_type = error_type

            if cooldown_seconds > 0:

                health.cooldown_until = max(
                    health.cooldown_until,
                    time.monotonic() + cooldown_seconds,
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

            health = self._get_model(model_id)

            health.cooldown_until = max(
                health.cooldown_until,
                time.monotonic() + seconds,
            )

    def clear_cooldown(
        self,
        model_id: str,
    ) -> None:

        with self._lock:

            health = self._get_model(model_id)

            health.cooldown_until = 0.0

    def is_available(
        self,
        model_id: str,
    ) -> bool:

        with self._lock:

            health = self._get_model(model_id)

            return (
                health.status
                != HealthStatus.UNAVAILABLE
            )

    def get_model_health(
        self,
        model_id: str,
    ) -> dict:

        with self._lock:

            return self._get_model(
                model_id
            ).to_dict()

    def get_all_health(self) -> list[dict]:

        with self._lock:

            return [
                health.to_dict()
                for health in self._models.values()
            ]

    def get_summary(self) -> dict:

        with self._lock:

            models = self.get_all_health()

            return {
                "total_models": len(models),

                "healthy_models": sum(
                    model["status"] == "healthy"
                    for model in models
                ),

                "degraded_models": sum(
                    model["status"] == "degraded"
                    for model in models
                ),

                "unavailable_models": sum(
                    model["status"] == "unavailable"
                    for model in models
                ),

                "unknown_models": sum(
                    model["status"] == "unknown"
                    for model in models
                ),

                "total_requests": sum(
                    model["total_requests"]
                    for model in models
                ),

                "successful_requests": sum(
                    model["successful_requests"]
                    for model in models
                ),

                "failed_requests": sum(
                    model["failed_requests"]
                    for model in models
                ),
            }

    def reset_model(
        self,
        model_id: str,
    ) -> None:

        with self._lock:

            self._get_model(model_id)

            self._models[model_id] = ModelHealth(
                model_id=model_id
            )

    def reset_all(self) -> None:

        with self._lock:

            self._models = {
                model.model_id: ModelHealth(
                    model_id=model.model_id
                )
                for model in get_all_models()
            }


# Shared application-level health monitor
health_monitor = ModelHealthMonitor()
