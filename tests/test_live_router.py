
import json

from backend.core.model_registry import TaskType

from backend.core.model_router import (
    ModelRouter,
    RouterConfig,
    RouterError,
)


def main():

    print("=" * 60)
    print("RETRIVO LIVE AI ROUTER TEST")
    print("=" * 60)

    router = ModelRouter(
        config=RouterConfig(
            max_total_attempts=1,
            max_elapsed_seconds=60,
            default_estimated_tokens=1000,
        )
    )

    prompt = (
        "This is a synthetic connectivity test for Retrivo. "
        "Respond with exactly RETRIVO_READY "
        "and nothing else."
    )

    try:

        result = router.invoke(
            messages=prompt,
            task_type=TaskType.GENERAL,
            estimated_tokens=1000,
        )

    except RouterError as error:

        print("\nLIVE ROUTER TEST FAILED")
        print("Error type:", type(error).__name__)
        print("Reason:", str(error))

        raise SystemExit(1) from None

    report = {
        "response": result.content,
        "model": result.model_name,
        "provider": result.provider,
        "task": result.task_type,
        "latency_seconds": result.latency,
        "total_latency_seconds": result.total_latency,
        "total_attempts": result.total_attempts,
        "fallback_used": result.fallback_used,
        "usage_metadata": result.usage_metadata,
        "system_status": router.get_system_status(),
    }

    print("\nLIVE ROUTER REPORT")

    print(
        json.dumps(
            report,
            indent=4,
            default=str,
        )
    )

    if result.content.strip() != "RETRIVO_READY":

        print("\nUNEXPECTED MODEL RESPONSE")

        raise SystemExit(1)

    print("\nLIVE ROUTER TEST PASSED")
    print("=" * 60)


if __name__ == "__main__":

    main()
