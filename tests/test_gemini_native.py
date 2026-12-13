
from google import genai
from google.genai import types

from backend.core.config import settings


MODELS = [
    "gemini-2.5-flash",
    "gemini-2.5-flash-lite",
]


def main():

    print("\nRETRIVO | GEMINI NATIVE SDK DIAGNOSTICS")

    client = genai.Client(
        api_key=settings.gemini_api_key.get_secret_value(),
        vertexai=False,
        http_options=types.HttpOptions(
            timeout=settings.request_timeout * 1000
        ),
    )

    try:

        for model_name in MODELS:

            print("\n" + "=" * 60)
            print(f"Model: {model_name}")
            print("=" * 60)

            try:

                response = client.models.generate_content(
                    model=model_name,
                    contents=(
                        "Reply with exactly: RETRIVO_READY"
                    ),
                )

                text = response.text or ""

                print("Response:", text)

                if text.strip() == "RETRIVO_READY":
                    print("Status: PASS")
                else:
                    print("Status: UNEXPECTED RESPONSE")

            except Exception as error:

                print("Status: FAILED")
                print("Error type:", type(error).__name__)
                print(
                    "Error code:",
                    getattr(error, "code", "Unknown")
                )
                print(
                    "Error message:",
                    getattr(error, "message", "Unavailable")
                )

    finally:
        client.close()


if __name__ == "__main__":
    main()
