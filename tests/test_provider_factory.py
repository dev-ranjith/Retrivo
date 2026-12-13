
import json

from backend.core.provider_factory import (
    get_model,
    get_provider_status,
    get_factory_cache_info,
    clear_model_cache,
    UnsupportedModelError,
)

from backend.core.model_registry import (
    get_enabled_models,
)


def main():

    print("\nRETRIVO | PROVIDER FACTORY DIAGNOSTICS")

    print("\nPROVIDER CONFIGURATION")

    print(
        json.dumps(
            get_provider_status(),
            indent=4,
        )
    )

    clear_model_cache()

    models = get_enabled_models()

    passed = 0
    failed = 0

    for model_config in models:

        print("\n" + "=" * 60)
        print(f"Model: {model_config.display_name}")
        print(f"ID: {model_config.model_id}")
        print("=" * 60)

        try:

            # Local initialization only.
            # No generation requests are made.

            model = get_model(
                model_config.model_id,
                require_verified_free_tier=False,
            )

            cached_model = get_model(
                model_config.model_id,
                require_verified_free_tier=False,
            )

            if model is not cached_model:
                raise AssertionError(
                    "Model caching failed."
                )

            print("Initialization: PASS")
            print("Model caching: PASS")
            print(
                "Client type:",
                type(model).__name__,
            )

            passed += 1

        except Exception as error:

            print("Status: FAILED")
            print(
                "Error:",
                type(error).__name__,
            )

            failed += 1

    print("\nFREE-TIER SAFETY TEST")

    try:

        get_model(models[0].model_id)

        print("Safety check: FAILED")
        failed += 1

    except UnsupportedModelError:

        print("Safety check: PASS")
        print(
            "Unverified model blocked successfully."
        )

    print("\nINVALID MODEL TEST")

    try:

        get_model("invalid:unknown-model")

        print("Invalid model protection: FAILED")
        failed += 1

    except UnsupportedModelError:

        print("Invalid model protection: PASS")

    print("\nFACTORY CACHE REPORT")

    print(
        json.dumps(
            get_factory_cache_info(),
            indent=4,
        )
    )

    print("\n" + "=" * 60)
    print("FINAL FACTORY REPORT")
    print("=" * 60)

    print(f"Models initialized: {passed}/{len(models)}")
    print(f"Failures: {failed}")

    if failed == 0:

        print("\nPROVIDER FACTORY: READY")

    else:

        print("\nPROVIDER FACTORY: NEEDS ATTENTION")

    raise SystemExit(0 if failed == 0 else 1)


if __name__ == "__main__":
    main()
