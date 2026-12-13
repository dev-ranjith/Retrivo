
import time
import json

from unittest.mock import MagicMock, patch

import pytest

from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_groq import ChatGroq
from langchain_core.tools import tool
from langchain_core.messages import HumanMessage, AIMessage

from backend.core.config import settings


# ============================================================
# CANDIDATE AI MODELS
# ============================================================

GEMINI_MODELS = [
    "gemini-3.5-flash-lite",
]

GROQ_MODELS = [
    "openai/gpt-oss-120b",
    "openai/gpt-oss-20b",
    "qwen/qwen3.8-27b",
]


# ============================================================
# REFUND CALCULATION TOOL
# ============================================================

@tool
def calculate_refund(
    paid_amount: int,
    refunded_amount: int,
) -> int:
    """Calculate the remaining pending refund amount."""

    return paid_amount - refunded_amount


# ============================================================
# MODEL INITIALIZATION
# ============================================================

def create_model(provider, model_name):

    if provider == "gemini":

        return ChatGoogleGenerativeAI(
            model=model_name,
            google_api_key=(
                settings.gemini_api_key.get_secret_value()
            ),
            vertexai=False,
            timeout=settings.request_timeout,
            max_retries=0,
        )

    if provider == "groq":

        return ChatGroq(
            model=model_name,
            api_key=(
                settings.groq_api_key.get_secret_value()
            ),
            temperature=0,
            timeout=settings.request_timeout,
            max_retries=0,
        )

    raise ValueError("Unsupported AI provider")


# ============================================================
# RESPONSE TEXT EXTRACTION
# ============================================================

def extract_response_text(response):

    content = response.content

    if isinstance(content, str):

        return content.strip()

    if isinstance(content, list):

        text_parts = []

        for block in content:

            if isinstance(block, str):

                text_parts.append(block)

            elif isinstance(block, dict):

                if block.get("type") == "text":

                    text = block.get("text", "")

                    if isinstance(text, str):

                        text_parts.append(text)

        return "\n".join(text_parts).strip()

    return ""


# ============================================================
# STRUCTURED RESPONSE PARSING
# ============================================================

def parse_json_response(content):

    content = content.strip()

    if content.startswith("```"):

        content = content.removeprefix("```json")

        content = content.removeprefix("```")

        content = content.removesuffix("```").strip()

    parsed = json.loads(content)

    if not isinstance(parsed, dict):

        raise ValueError(
            "Expected a JSON object."
        )

    return parsed


# ============================================================
# LIVE MODEL CAPABILITY DIAGNOSTICS
# ============================================================

def run_capability_diagnostics(
    provider,
    model_name,
):

    print("\n" + "=" * 65)

    print(f"Provider: {provider.upper()}")

    print(f"Model: {model_name}")

    print("=" * 65)

    result = {
        "provider": provider,
        "model": model_name,
        "generation": False,
        "structured_output": False,
        "tool_calling": False,
        "latency_seconds": None,
    }

    # --------------------------------------------------------
    # INITIALIZE MODEL
    # --------------------------------------------------------

    try:

        model = create_model(
            provider,
            model_name,
        )

    except Exception as error:

        print(
            "Initialization failed: "
            f"{type(error).__name__}"
        )

        return result

    # --------------------------------------------------------
    # CAPABILITY 1: BASIC GENERATION
    # --------------------------------------------------------

    try:

        start = time.perf_counter()

        response = model.invoke(
            "Reply with exactly: RETRIVO_READY"
        )

        elapsed = (
            time.perf_counter() - start
        )

        content = extract_response_text(
            response
        )

        result["generation"] = (
            content == "RETRIVO_READY"
        )

        result["latency_seconds"] = round(
            elapsed,
            2,
        )

        print(
            "Generation:",
            "PASS"
            if result["generation"]
            else "FAIL",
        )

        print(
            f"Latency: {elapsed:.2f} seconds"
        )

    except Exception as error:

        print(
            "Generation failed: "
            f"{type(error).__name__}"
        )

        return result

    # --------------------------------------------------------
    # CAPABILITY 2: STRUCTURED JSON OUTPUT
    # --------------------------------------------------------

    try:

        response = model.invoke(
            """
            A customer paid INR 3000 and received
            a partial refund of INR 1000.

            Return only valid JSON with these fields:

            paid_amount
            refunded_amount
            pending_amount
            currency

            Do not include markdown or explanations.
            """
        )

        content = extract_response_text(
            response
        )

        parsed = parse_json_response(
            content
        )

        result["structured_output"] = (
            parsed.get("paid_amount") == 3000
            and parsed.get("refunded_amount") == 1000
            and parsed.get("pending_amount") == 2000
            and parsed.get("currency") == "INR"
        )

        print(
            "Structured JSON:",
            "PASS"
            if result["structured_output"]
            else "FAIL",
        )

    except Exception as error:

        print(
            "JSON test failed: "
            f"{type(error).__name__}"
        )

    # --------------------------------------------------------
    # CAPABILITY 3: TOOL CALLING
    # --------------------------------------------------------

    try:

        model_with_tools = model.bind_tools(
            [calculate_refund]
        )

        response = model_with_tools.invoke(
            [
                HumanMessage(
                    content=(
                        "A customer paid INR 3000 and "
                        "received INR 1000 as a refund. "
                        "You must use the calculate_refund "
                        "tool to calculate the pending amount."
                    )
                )
            ]
        )

        tool_calls = getattr(
            response,
            "tool_calls",
            [],
        ) or []

        for call in tool_calls:

            if call.get("name") != "calculate_refund":

                continue

            arguments = call.get(
                "args",
                {},
            )

            if (
                arguments.get("paid_amount") == 3000
                and arguments.get("refunded_amount") == 1000
            ):

                tool_result = calculate_refund.invoke(
                    arguments
                )

                result["tool_calling"] = (
                    tool_result == 2000
                )

                print(
                    f"Tool result: INR {tool_result}"
                )

                break

        print(
            "Tool calling:",
            "PASS"
            if result["tool_calling"]
            else "FAIL",
        )

    except Exception as error:

        print(
            "Tool test failed: "
            f"{type(error).__name__}"
        )

    return result


# ============================================================
# AUTOMATED TEST HELPERS
# ============================================================

def create_mock_model():

    model = MagicMock()

    model.invoke.side_effect = [
        AIMessage(
            content="RETRIVO_READY"
        ),
        AIMessage(
            content=json.dumps({
                "paid_amount": 3000,
                "refunded_amount": 1000,
                "pending_amount": 2000,
                "currency": "INR",
            })
        ),
    ]

    tool_model = MagicMock()

    tool_model.invoke.return_value = AIMessage(
        content="",
        tool_calls=[
            {
                "name": "calculate_refund",
                "args": {
                    "paid_amount": 3000,
                    "refunded_amount": 1000,
                },
                "id": "call_refund_001",
                "type": "tool_call",
            }
        ],
    )

    model.bind_tools.return_value = tool_model

    return model


# ============================================================
# AUTOMATED TESTS: MODEL CANDIDATES
# ============================================================

@pytest.mark.parametrize(
    "provider,model_name",
    [
        ("gemini", model)
        for model in GEMINI_MODELS
    ]
    + [
        ("groq", model)
        for model in GROQ_MODELS
    ],
)
def test_capabilities(provider, model_name):

    mock_model = create_mock_model()

    with patch(
        f"{__name__}.create_model",
        return_value=mock_model,
    ) as mock_create:

        result = run_capability_diagnostics(
            provider,
            model_name,
        )

    mock_create.assert_called_once_with(
        provider,
        model_name,
    )

    assert result["provider"] == provider

    assert result["model"] == model_name

    assert result["generation"] is True

    assert result["structured_output"] is True

    assert result["tool_calling"] is True

    assert result["latency_seconds"] >= 0

    assert mock_model.invoke.call_count == 2

    mock_model.bind_tools.assert_called_once_with(
        [calculate_refund]
    )


# ============================================================
# AUTOMATED TESTS: REFUND TOOL
# ============================================================

@pytest.mark.parametrize(
    "paid,refunded,expected",
    [
        (3000, 1000, 2000),
        (1500, 0, 1500),
        (1000, 1000, 0),
        (0, 0, 0),
        (15000, 5000, 10000),
        (1000000, 250000, 750000),
        (100, 150, -50),
    ],
)
def test_refund_calculation(
    paid,
    refunded,
    expected,
):

    result = calculate_refund.invoke({
        "paid_amount": paid,
        "refunded_amount": refunded,
    })

    assert result == expected


# ============================================================
# AUTOMATED TESTS: RESPONSE EXTRACTION
# ============================================================

@pytest.mark.parametrize(
    "content,expected",
    [
        ("RETRIVO_READY", "RETRIVO_READY"),
        ("  RETRIVO_READY  ", "RETRIVO_READY"),
        ("", ""),
        (
            ["Hello", "World"],
            "Hello\nWorld",
        ),
        (
            [
                {
                    "type": "text",
                    "text": "Refund pending",
                }
            ],
            "Refund pending",
        ),
        (
            [
                {
                    "type": "reasoning",
                    "text": "Internal reasoning",
                },
                {
                    "type": "text",
                    "text": "Final response",
                },
            ],
            "Final response",
        ),
        (
            [
                {
                    "type": "image",
                    "url": "example",
                }
            ],
            "",
        ),
        (
            ["Hello", {
                "type": "text",
                "text": "Retrivo",
            }],
            "Hello\nRetrivo",
        ),
    ],
)
def test_response_text_extraction(
    content,
    expected,
):

    response = MagicMock()

    response.content = content

    assert (
        extract_response_text(response)
        == expected
    )


@pytest.mark.parametrize(
    "content",
    [
        None,
        123,
        {},
        True,
    ],
)
def test_unsupported_response_content(content):

    response = MagicMock()

    response.content = content

    assert extract_response_text(response) == ""


# ============================================================
# AUTOMATED TESTS: JSON PARSING
# ============================================================

@pytest.mark.parametrize(
    "content",
    [
        '{"pending_amount": 2000}',
        '```json\n{"pending_amount": 2000}\n```',
        '```\n{"pending_amount": 2000}\n```',
        '  {"pending_amount": 2000}  ',
    ],
)
def test_valid_json_response(content):

    result = parse_json_response(
        content
    )

    assert result["pending_amount"] == 2000


@pytest.mark.parametrize(
    "content",
    [
        "",
        "invalid json",
        "{",
        '{"amount":}',
        "[]",
        "null",
        "123",
        '"text"',
    ],
)
def test_invalid_json_response(content):

    with pytest.raises(ValueError):

        parse_json_response(content)


# ============================================================
# AUTOMATED TESTS: FAILURE HANDLING
# ============================================================

def test_unsupported_provider():

    with pytest.raises(
        ValueError,
        match="Unsupported AI provider",
    ):

        create_model(
            "unsupported",
            "unknown-model",
        )


def test_model_initialization_failure():

    with patch(
        f"{__name__}.create_model",
        side_effect=RuntimeError(
            "Initialization failed"
        ),
    ):

        result = run_capability_diagnostics(
            "gemini",
            GEMINI_MODELS[0],
        )

    assert result["generation"] is False

    assert result["structured_output"] is False

    assert result["tool_calling"] is False

    assert result["latency_seconds"] is None


def test_generation_failure():

    model = MagicMock()

    model.invoke.side_effect = RuntimeError(
        "Generation failed"
    )

    with patch(
        f"{__name__}.create_model",
        return_value=model,
    ):

        result = run_capability_diagnostics(
            "groq",
            GROQ_MODELS[0],
        )

    assert result["generation"] is False

    assert result["structured_output"] is False

    assert result["tool_calling"] is False

    model.bind_tools.assert_not_called()


def test_incorrect_generation_response():

    model = create_mock_model()

    model.invoke.side_effect = [
        AIMessage(
            content="INCORRECT_RESPONSE"
        ),
        AIMessage(
            content=json.dumps({
                "paid_amount": 3000,
                "refunded_amount": 1000,
                "pending_amount": 2000,
                "currency": "INR",
            })
        ),
    ]

    with patch(
        f"{__name__}.create_model",
        return_value=model,
    ):

        result = run_capability_diagnostics(
            "groq",
            GROQ_MODELS[0],
        )

    assert result["generation"] is False

    assert result["structured_output"] is True

    assert result["tool_calling"] is True


def test_malformed_structured_output():

    model = create_mock_model()

    model.invoke.side_effect = [
        AIMessage(
            content="RETRIVO_READY"
        ),
        AIMessage(
            content="INVALID_JSON"
        ),
    ]

    with patch(
        f"{__name__}.create_model",
        return_value=model,
    ):

        result = run_capability_diagnostics(
            "groq",
            GROQ_MODELS[0],
        )

    assert result["generation"] is True

    assert result["structured_output"] is False

    assert result["tool_calling"] is True


def test_incorrect_financial_output():

    model = create_mock_model()

    model.invoke.side_effect = [
        AIMessage(
            content="RETRIVO_READY"
        ),
        AIMessage(
            content=json.dumps({
                "paid_amount": 3000,
                "refunded_amount": 1000,
                "pending_amount": 9999,
                "currency": "INR",
            })
        ),
    ]

    with patch(
        f"{__name__}.create_model",
        return_value=model,
    ):

        result = run_capability_diagnostics(
            "groq",
            GROQ_MODELS[0],
        )

    assert result["structured_output"] is False


def test_missing_tool_call():

    model = create_mock_model()

    model.bind_tools.return_value.invoke.return_value = (
        AIMessage(
            content="The refund is INR 2000."
        )
    )

    with patch(
        f"{__name__}.create_model",
        return_value=model,
    ):

        result = run_capability_diagnostics(
            "groq",
            GROQ_MODELS[0],
        )

    assert result["generation"] is True

    assert result["structured_output"] is True

    assert result["tool_calling"] is False


def test_incorrect_tool_arguments():

    model = create_mock_model()

    model.bind_tools.return_value.invoke.return_value = (
        AIMessage(
            content="",
            tool_calls=[
                {
                    "name": "calculate_refund",
                    "args": {
                        "paid_amount": 5000,
                        "refunded_amount": 1000,
                    },
                    "id": "invalid_call",
                    "type": "tool_call",
                }
            ],
        )
    )

    with patch(
        f"{__name__}.create_model",
        return_value=model,
    ):

        result = run_capability_diagnostics(
            "groq",
            GROQ_MODELS[0],
        )

    assert result["tool_calling"] is False


def test_unexpected_tool_name():

    model = create_mock_model()

    model.bind_tools.return_value.invoke.return_value = (
        AIMessage(
            content="",
            tool_calls=[
                {
                    "name": "unknown_tool",
                    "args": {
                        "paid_amount": 3000,
                        "refunded_amount": 1000,
                    },
                    "id": "unknown_call",
                    "type": "tool_call",
                }
            ],
        )
    )

    with patch(
        f"{__name__}.create_model",
        return_value=model,
    ):

        result = run_capability_diagnostics(
            "groq",
            GROQ_MODELS[0],
        )

    assert result["tool_calling"] is False


def test_tool_binding_failure():

    model = create_mock_model()

    model.bind_tools.side_effect = RuntimeError(
        "Tool binding failed"
    )

    with patch(
        f"{__name__}.create_model",
        return_value=model,
    ):

        result = run_capability_diagnostics(
            "groq",
            GROQ_MODELS[0],
        )

    assert result["generation"] is True

    assert result["structured_output"] is True

    assert result["tool_calling"] is False


# ============================================================
# MANUAL LIVE MODEL DIAGNOSTICS
# ============================================================

def main():

    print(
        "\nRETRIVO | LIVE MODEL CAPABILITY DIAGNOSTICS"
    )

    print(
        "WARNING: This mode consumes real API quotas."
    )

    results = []

    providers = {
        "gemini": GEMINI_MODELS,
        "groq": GROQ_MODELS,
    }

    for provider, models in providers.items():

        for model_name in models:

            result = run_capability_diagnostics(
                provider,
                model_name,
            )

            results.append(result)

            time.sleep(3)

    print("\n" + "=" * 65)

    print("FINAL MODEL CAPABILITY REPORT")

    print("=" * 65)

    print(
        json.dumps(
            results,
            indent=4,
        )
    )

    qualified_models = [
        result
        for result in results
        if result["generation"]
        and result["structured_output"]
        and result["tool_calling"]
    ]

    print(
        "\nQUALIFIED AGENT MODEL CANDIDATES"
    )

    if not qualified_models:

        print(
            "No models passed every test."
        )

    for result in qualified_models:

        print(
            f" - {result['provider']} | "
            f"{result['model']} | "
            f"{result['latency_seconds']}s"
        )


if __name__ == "__main__":

    main()
