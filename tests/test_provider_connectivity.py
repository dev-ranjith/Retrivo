
from google import genai
from groq import Groq

from backend.core.config import settings


def check_gemini():

    print("\n" + "=" * 60)
    print("GEMINI API CONNECTIVITY")
    print("=" * 60)

    if not settings.gemini_configured:
        print("FAILED: Gemini API key is missing.")
        return False

    try:
        client = genai.Client(
            api_key=settings.gemini_api_key.get_secret_value()
        )

        models = list(client.models.list())

        print("SUCCESS: Gemini API connected.")
        print(f"Total discovered models: {len(models)}")
        print("\nText generation models:\n")

        for model in models:
            actions = getattr(
                model, "supported_actions", None
            ) or []

            if "generateContent" in actions:
                print(f" - {model.name}")

        return True

    except Exception as error:
        print(f"FAILED: {type(error).__name__}")
        return False


def check_groq():

    print("\n" + "=" * 60)
    print("GROQ API CONNECTIVITY")
    print("=" * 60)

    if not settings.groq_configured:
        print("FAILED: Groq API key is missing.")
        return False

    try:
        client = Groq(
            api_key=settings.groq_api_key.get_secret_value(),
            timeout=settings.request_timeout,
            max_retries=0,
        )

        models = client.models.list().data

        print("SUCCESS: Groq API connected.")
        print(f"Total discovered models: {len(models)}")
        print("\nAvailable models:\n")

        for model in models:
            print(f" - {model.id}")

        return True

    except Exception as error:
        print(f"FAILED: {type(error).__name__}")
        return False


if __name__ == "__main__":

    print("\nRETRIVO | AI PROVIDER DIAGNOSTICS")

    gemini_status = check_gemini()
    groq_status = check_groq()

    print("\n" + "=" * 60)
    print("FINAL CONNECTIVITY REPORT")
    print("=" * 60)

    print(
        "Gemini:",
        "CONNECTED" if gemini_status else "FAILED"
    )

    print(
        "Groq:",
        "CONNECTED" if groq_status else "FAILED"
    )

    if gemini_status and groq_status:
        print("\nBoth providers are ready for further testing.")

    elif gemini_status or groq_status:
        print("\nOnly one provider is currently accessible.")

    else:
        print("\nNo AI providers are currently accessible.")

    raise SystemExit(
        0 if gemini_status and groq_status else 1
    )
