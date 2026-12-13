
import json

from collections import deque
from types import SimpleNamespace

import pytest

from backend.core.model_registry import (
    Capability,
    TaskType,
    get_models_for_task,
)

from backend.core.model_router import (
    ModelRouter,
    RouterConfig,
    NoAvailableModelError,
    AIRequestFailedError,
)

from backend.core.model_health import ModelHealthMonitor

from backend.core.quota_manager import (
    QuotaManager,
    QuotaLimits,
)

from backend.core.circuit_breaker import CircuitBreaker

from backend.core.retry_engine import (
    RetryEngine,
    RetryConfig,
)


PRIMARY = "groq:openai/gpt-oss-120b"
SECONDARY = "groq:openai/gpt-oss-20b"
GEMINI = "gemini:gemini-3.5-flash-lite"
QWEN = "groq:qwen/qwen3.8-27b"


# ============================================================
# MOCK INFRASTRUCTURE
# ============================================================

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


class FakeClock:

    def __init__(self):
        self.current_time = 100000.0

    def __call__(self):
        return self.current_time

    def advance(self, seconds):
        self.current_time += seconds


class MockModel:

    def __init__(
        self,
        responses=None,
        clock=None,
    ):
        self.responses = deque(responses or [])
        self.clock = clock
        self.calls = 0
        self.bound_tools = []

    def bind_tools(self, tools):
        self.bound_tools = tools
        return self

    def invoke(self, messages):

        self.calls += 1

        if self.clock:
            self.clock.advance(0.5)

        if self.responses:
            response = self.responses.popleft()
        else:
            response = "RETRIVO_READY"

        if isinstance(response, Exception):
            raise response

        return SimpleNamespace(
            content=response,
            usage_metadata={
                "input_tokens": 100,
                "output_tokens": 50,
                "total_tokens": 150,
            },
            tool_calls=[],
        )


def mock_model_selector(
    task_type,
    require_verified_free_tier=True,
):

    models = get_models_for_task(
        task_type,
        require_verified_free_tier=False,
    )

    return [
        model.model_copy(
            update={
                "free_tier_verified": True
            }
        )
        for model in models
    ]


def create_router(
    responses=None,
    max_attempts=6,
    max_elapsed_seconds=120,
    selector=None,
):

    clock = FakeClock()

    responses = responses or {}

    models = {
        model_id: MockModel(
            responses=responses.get(model_id),
            clock=clock,
        )
        for model_id in (
            PRIMARY,
            SECONDARY,
            GEMINI,
            QWEN,
        )
    }

    def mock_loader(
        model_id,
        require_verified_free_tier=True,
    ):
        assert require_verified_free_tier

        return models[model_id]

    router = ModelRouter(
        config=RouterConfig(
            max_total_attempts=max_attempts,
            max_elapsed_seconds=max_elapsed_seconds,
            default_estimated_tokens=1500,
        ),
        model_loader=mock_loader,
        model_selector=(
            selector or mock_model_selector
        ),
        provider_checker=lambda provider: True,
        health=ModelHealthMonitor(),
        quota=QuotaManager(clock=clock),
        breaker=CircuitBreaker(clock=clock),
        retry=RetryEngine(
            RetryConfig(
                max_retries=3,
                base_delay=1,
                max_delay=15,
                jitter=0,
            )
        ),
        clock=clock,
        sleeper=clock.advance,
    )

    return router, models, clock


# ============================================================
# TEST 01: SUCCESSFUL ROUTING
# ============================================================

def test_successful_routing():

    router, models, _ = create_router()

    result = router.invoke("Test Retrivo")

    assert result.content == "RETRIVO_READY"
    assert result.model_id == PRIMARY
    assert result.provider == "groq"
    assert result.total_attempts == 1
    assert not result.fallback_used
    assert models[PRIMARY].calls == 1


# ============================================================
# TEST 02: RESPONSE METADATA
# ============================================================

def test_response_metadata():

    router, _, _ = create_router()

    result = router.invoke("Test metadata")

    assert result.latency == 0.5

    assert result.usage_metadata[
        "total_tokens"
    ] == 150

    assert len(result.attempts) == 1
    assert result.attempts[0].status == "success"


# ============================================================
# TEST 03: RETRY SUCCESS
# ============================================================

def test_retry_success():

    router, models, _ = create_router(
        responses={
            PRIMARY: [
                MockAPIError(
                    "Service unavailable",
                    503,
                ),
                "Recovered successfully",
            ]
        }
    )

    result = router.invoke("Test retry")

    assert result.content == "Recovered successfully"
    assert result.model_id == PRIMARY
    assert result.total_attempts == 2
    assert models[PRIMARY].calls == 2

    assert result.attempts[0].status == "failed"
    assert result.attempts[1].status == "success"


# ============================================================
# TEST 04: CIRCUIT BREAKER FALLBACK
# ============================================================

def test_circuit_breaker_fallback():

    router, models, _ = create_router(
        responses={
            PRIMARY: [
                MockAPIError("Unavailable", 503),
                MockAPIError("Unavailable", 503),
                MockAPIError("Unavailable", 503),
            ]
        }
    )

    result = router.invoke("Test circuit breaker")

    assert result.model_id == SECONDARY
    assert result.fallback_used
    assert result.total_attempts == 4
    assert models[PRIMARY].calls == 3

    status = router.breaker.get_status(PRIMARY)

    assert status["state"] == "open"


# ============================================================
# TEST 05: CROSS-PROVIDER RATE LIMIT FALLBACK
# ============================================================

def test_rate_limit_model_specific_fallback():

    router, models, _ = create_router(
        responses={
            PRIMARY: [
                MockAPIError(
                    "Rate limit exceeded",
                    429,
                )
            ]
        }
    )

    result = router.invoke("Test rate limit")

    assert result.model_id == SECONDARY
    assert result.provider == "groq"
    assert result.fallback_used
    assert result.total_attempts == 2

    assert models[SECONDARY].calls == 1
    assert models[QWEN].calls == 0

    assert models[GEMINI].calls == 0

    assert router.quota.get_quota_status(
        SECONDARY
    )["cooldown_remaining"] == 0

    status = router.quota.get_quota_status(PRIMARY)

    assert status["cooldown_remaining"] > 0


# ============================================================
# TEST 06: DAILY QUOTA FALLBACK
# ============================================================

def test_daily_quota_fallback():

    router, _, _ = create_router(
        responses={
            PRIMARY: [
                MockAPIError(
                    "Daily quota exhausted",
                    429,
                )
            ]
        }
    )

    result = router.invoke("Test daily quota")

    assert result.model_id == GEMINI

    assert result.attempts[0].error_category == (
        "quota_exhausted"
    )


# ============================================================
# TEST 07: AUTHENTICATION FALLBACK
# ============================================================

def test_authentication_fallback():

    router, models, _ = create_router(
        responses={
            PRIMARY: [
                MockAPIError(
                    "Invalid API key",
                    401,
                )
            ]
        }
    )

    result = router.invoke("Test authentication")

    assert result.model_id == GEMINI

    assert models[SECONDARY].calls == 0
    assert models[QWEN].calls == 0


# ============================================================
# TEST 08: MODEL NOT FOUND FALLBACK
# ============================================================

def test_model_not_found_fallback():

    router, _, _ = create_router(
        responses={
            PRIMARY: [
                MockAPIError(
                    "Model unavailable",
                    404,
                )
            ]
        }
    )

    result = router.invoke("Test missing model")

    assert result.model_id == SECONDARY
    assert result.fallback_used


# ============================================================
# TEST 09: LOCAL QUOTA FALLBACK
# ============================================================

def test_local_quota_fallback():

    router, models, _ = create_router()

    router.quota.configure_limits(
        PRIMARY,
        QuotaLimits(
            requests_per_minute=1,
            requests_per_day=100,
            tokens_per_minute=10000,
        ),
    )

    router.quota.reserve_request(
        PRIMARY,
        estimated_tokens=1000,
    )

    result = router.invoke("Test local quota")

    assert result.model_id == SECONDARY
    assert models[PRIMARY].calls == 0
    assert result.total_attempts == 1


# ============================================================
# TEST 10: INVALID REQUEST PROTECTION
# ============================================================

def test_invalid_request_stops():

    router, models, _ = create_router(
        responses={
            PRIMARY: [
                MockAPIError(
                    "Invalid request",
                    400,
                )
            ]
        }
    )

    with pytest.raises(AIRequestFailedError):
        router.invoke("Test invalid request")

    assert models[PRIMARY].calls == 1
    assert models[SECONDARY].calls == 0
    assert models[GEMINI].calls == 0


# ============================================================
# TEST 11: CONTENT POLICY PROTECTION
# ============================================================

def test_content_policy_stops():

    router, models, _ = create_router(
        responses={
            PRIMARY: [
                MockAPIError(
                    "content_policy_violation",
                    400,
                )
            ]
        }
    )

    with pytest.raises(AIRequestFailedError):
        router.invoke("Test content policy")

    assert models[PRIMARY].calls == 1
    assert models[SECONDARY].calls == 0
    assert models[GEMINI].calls == 0


# ============================================================
# TEST 12: TOOL BINDING
# ============================================================

def test_tool_binding():

    router, models, _ = create_router()

    tools = [
        {
            "name": "calculate_refund",
            "description": "Calculate pending refund",
        }
    ]

    result = router.invoke(
        "Calculate refund",
        task_type=TaskType.TOOL_EXECUTION,
        tools=tools,
    )

    assert result.model_id == PRIMARY
    assert models[PRIMARY].bound_tools == tools


# ============================================================
# TEST 13: TOOL CAPABILITY FILTER
# ============================================================

def test_tool_capability_filter():

    router, _, _ = create_router()

    candidates = router.get_candidates(
        TaskType.TOOL_EXECUTION
    )

    model_ids = [
        model.model_id
        for model in candidates
    ]

    assert PRIMARY in model_ids
    assert SECONDARY in model_ids
    assert GEMINI in model_ids
    assert QWEN not in model_ids


# ============================================================
# TEST 14: VISION CAPABILITY FILTER
# ============================================================

def test_vision_capability_filter():

    router, models, _ = create_router(
        responses={
            GEMINI: [
                "SYNTHETIC_VISION_RESPONSE"
            ]
        }
    )

    candidates = router.get_candidates(
        TaskType.EVIDENCE_ANALYSIS
    )

    model_ids = [
        model.model_id
        for model in candidates
    ]

    assert GEMINI in model_ids

    assert PRIMARY not in model_ids
    assert SECONDARY not in model_ids
    assert QWEN not in model_ids

    assert all(
        Capability.VISION in model.capabilities
        and Capability.JSON_OUTPUT in model.capabilities
        for model in candidates
    )

    result = router.invoke(
        "Analyze synthetic image evidence",
        task_type=TaskType.EVIDENCE_ANALYSIS,
    )

    assert result.model_id == GEMINI
    assert result.provider == "gemini"

    assert result.content == (
        "SYNTHETIC_VISION_RESPONSE"
    )

    assert result.total_attempts == 1
    assert not result.fallback_used

    assert models[GEMINI].calls == 1
    assert models[PRIMARY].calls == 0
    assert models[SECONDARY].calls == 0
    assert models[QWEN].calls == 0


# ============================================================
# TEST 15: UNVERIFIED FREE-TIER MODEL PROTECTION
# ============================================================

def test_unverified_models_blocked():

    def unverified_selector(
        task_type,
        require_verified_free_tier=True,
    ):

        models = get_models_for_task(
            task_type,
            require_verified_free_tier=False,
        )

        return [
            model.model_copy(
                update={
                    "free_tier_verified": False
                }
            )
            for model in models
        ]

    router, models, _ = create_router(
        selector=unverified_selector
    )

    assert unverified_selector(TaskType.GENERAL)

    assert router.get_candidates(
        TaskType.GENERAL
    ) == []

    with pytest.raises(NoAvailableModelError):
        router.invoke(
            "Test free-tier protection"
        )

    assert sum(
        model.calls
        for model in models.values()
    ) == 0


# ============================================================
# TEST 16: ALL MODELS UNAVAILABLE
# ============================================================

def test_all_models_unavailable():

    router, models, _ = create_router()

    for model_id in models:

        router.quota.set_cooldown(
            model_id,
            seconds=60,
        )

    with pytest.raises(NoAvailableModelError):
        router.invoke("Test unavailable models")

    assert sum(
        model.calls
        for model in models.values()
    ) == 0


# ============================================================
# TEST 17: MAXIMUM ATTEMPTS
# ============================================================

def test_maximum_attempts():

    router, models, _ = create_router(
        responses={
            PRIMARY: [
                MockAPIError("Unavailable", 503),
                MockAPIError("Unavailable", 503),
                MockAPIError("Unavailable", 503),
            ]
        },
        max_attempts=2,
    )

    with pytest.raises(AIRequestFailedError):
        router.invoke("Test maximum attempts")

    assert models[PRIMARY].calls == 2
    assert models[SECONDARY].calls == 0


# ============================================================
# TEST 18: ELAPSED TIME BUDGET
# ============================================================

def test_elapsed_time_budget():

    router, models, _ = create_router(
        responses={
            PRIMARY: [
                MockAPIError(
                    "Unavailable",
                    503,
                )
            ]
        },
        max_elapsed_seconds=0.5,
    )

    with pytest.raises(AIRequestFailedError):
        router.invoke("Test time budget")

    assert models[PRIMARY].calls == 1
    assert models[SECONDARY].calls == 0


# ============================================================
# TEST 19: HEALTH MONITOR INTEGRATION
# ============================================================

def test_health_monitor_integration():

    router, _, _ = create_router(
        responses={
            PRIMARY: [
                MockAPIError("Unavailable", 503),
                "Success",
            ]
        }
    )

    router.invoke("Test health monitoring")

    status = router.health.get_model_health(PRIMARY)

    assert status["total_requests"] == 2
    assert status["successful_requests"] == 1
    assert status["failed_requests"] == 1
    assert status["status"] == "healthy"


# ============================================================
# TEST 20: QUOTA TRACKING INTEGRATION
# ============================================================

def test_quota_tracking_integration():

    router, _, _ = create_router()

    router.invoke(
        "Test quota tracking",
        estimated_tokens=800,
    )

    status = router.quota.get_quota_status(PRIMARY)

    assert status["total_requests"] == 1
    assert status["total_estimated_tokens"] == 800


# ============================================================
# TEST 21: AUTOMATIC MODEL RECOVERY
# ============================================================

def test_model_recovery():

    router, _, clock = create_router()

    for _ in range(3):

        permit = router.breaker.acquire_request(
            PRIMARY
        )

        router.breaker.record_failure(
            permit,
            "ServiceUnavailable",
        )

    assert not router.breaker.can_request(PRIMARY)

    clock.advance(61)

    result = router.invoke("Test model recovery")

    assert result.model_id == PRIMARY

    status = router.breaker.get_status(PRIMARY)

    assert status["state"] == "closed"
    assert status["times_recovered"] == 1


# ============================================================
# TEST 22: EMPTY MESSAGE VALIDATION
# ============================================================

def test_empty_messages():

    router, _, _ = create_router()

    with pytest.raises(ValueError):
        router.invoke("")


# ============================================================
# TEST 23: INVALID TOKEN ESTIMATE
# ============================================================

def test_invalid_token_estimate():

    router, _, _ = create_router()

    with pytest.raises(ValueError):

        router.invoke(
            "Test tokens",
            estimated_tokens=-100,
        )


# ============================================================
# TEST 24: STRUCTURED CONTENT EXTRACTION
# ============================================================

def test_structured_content_extraction():

    router, _, _ = create_router(
        responses={
            PRIMARY: [
                [
                    {
                        "type": "text",
                        "text": "Refund pending",
                    },
                    {
                        "type": "text",
                        "text": "Amount: INR 2000",
                    },
                ]
            ]
        }
    )

    result = router.invoke("Analyze refund")

    assert result.content == (
        "Refund pending\nAmount: INR 2000"
    )


# ============================================================
# TEST 25: SYSTEM STATUS
# ============================================================

def test_system_status():

    router, _, _ = create_router()

    router.invoke("Test system status")

    status = router.get_system_status()

    assert status["health"][
        "successful_requests"
    ] == 1

    assert status["quota"][
        "total_requests"
    ] == 1

    assert status["circuit_breaker"][
        "closed_circuits"
    ] == 4


# ============================================================
# TEST 26: FINAL INTEGRATION REPORT
# ============================================================

def test_final_integration_report():

    router, _, _ = create_router(
        responses={
            PRIMARY: [
                MockAPIError(
                    "Rate limit exceeded",
                    429,
                )
            ],
            SECONDARY: [
                MockAPIError("Rate limit exceeded", 429),
            ],

            GEMINI: [
                "RETRIVO_INTEGRATION_READY"
            ],
        }
    )

    result = router.invoke(
        "Final integration test"
    )

    report = {
        "response": result.content,
        "selected_model": result.model_name,
        "provider": result.provider,
        "total_attempts": result.total_attempts,
        "fallback_used": result.fallback_used,
        "health": router.health.get_summary(),
        "quota": router.quota.get_summary(),
        "circuit_breaker": (
            router.breaker.get_summary()
        ),
    }

    print("\nRETRIVO INTEGRATION REPORT")
    print(json.dumps(report, indent=4))

    assert result.content == (
        "RETRIVO_INTEGRATION_READY"
    )

    assert result.provider == "gemini"
    assert result.fallback_used
    assert result.total_attempts == 3


# ============================================================
# TEST 27: VISION MODEL UNAVAILABLE
# ============================================================

def test_vision_model_unavailable():

    router, models, _ = create_router()

    candidates = router.get_candidates(
        TaskType.EVIDENCE_ANALYSIS
    )

    assert candidates

    for candidate in candidates:

        router.quota.set_cooldown(
            candidate.model_id,
            seconds=60,
        )

    with pytest.raises(NoAvailableModelError):

        router.invoke(
            "Analyze synthetic image evidence",
            task_type=TaskType.EVIDENCE_ANALYSIS,
        )

    assert sum(
        model.calls
        for model in models.values()
    ) == 0


# ============================================================
# TEST 28: NO REGISTERED VISION CANDIDATES
# ============================================================

def test_no_vision_candidates():

    def no_vision_selector(
        task_type,
        require_verified_free_tier=True,
    ):

        if task_type == TaskType.EVIDENCE_ANALYSIS:
            return []

        return mock_model_selector(
            task_type,
            require_verified_free_tier,
        )

    router, models, _ = create_router(
        selector=no_vision_selector
    )

    assert router.get_candidates(
        TaskType.EVIDENCE_ANALYSIS
    ) == []

    with pytest.raises(NoAvailableModelError):

        router.invoke(
            "Analyze synthetic image evidence",
            task_type=TaskType.EVIDENCE_ANALYSIS,
        )

    assert sum(
        model.calls
        for model in models.values()
    ) == 0
