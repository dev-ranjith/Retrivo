
import base64
import json

from copy import deepcopy
from types import SimpleNamespace

import pytest

from backend.core.model_registry import TaskType

from backend.core.model_router import RouterError

from backend.agents.state import EvidenceType

from backend.services.image_processor import (
    ImageProcessingError,
)

from backend.services.vision_extractor import (
    VisionDocument,
    VisionExtractor,
    VisionExtractionError,
    VisionResponseError,
    VisionUnavailableError,
    build_vision_messages,
    parse_vision_response,
    extract_image_evidence,
)

from tests.test_vision_capability import (
    create_synthetic_screenshot,
)


# ============================================================
# SYNTHETIC AI RESPONSE
# ============================================================

SAMPLE_DOCUMENT = {
    "document_type": "Payment Confirmation",
    "visible_text": (
        "Merchant: Sample Store\n"
        "Order ID: TEST-2026-001\n"
        "Amount Paid: INR 3000\n"
        "Amount Refunded: INR 1000"
    ),
    "summary": (
        "Synthetic payment and partial refund confirmation."
    ),
    "extracted_fields": [
        {
            "name": "Merchant",
            "value": "Sample Store",
            "source_text": "Merchant: Sample Store",
        },
        {
            "name": "Amount Paid",
            "value": "INR 3000",
            "source_text": "Amount Paid: INR 3000",
        },
        {
            "name": "Amount Refunded",
            "value": "INR 1000",
            "source_text": "Amount Refunded: INR 1000",
        },
    ],
    "dates": [],
    "monetary_amounts": [
        "INR 3000",
        "INR 1000",
    ],
    "reference_numbers": [
        "TEST-2026-001"
    ],
    "unreadable_sections": [],
    "uncertainties": [],
    "confidence": 0.95,
    "usable": True,
}


# ============================================================
# MOCK MODEL ROUTER
# ============================================================

class MockRouter:

    def __init__(
        self,
        document=None,
        error=None,
        raw_content=None,
    ):

        self.document = deepcopy(
            SAMPLE_DOCUMENT
            if document is None
            else document
        )

        self.error = error

        self.raw_content = raw_content

        self.calls = []

    def invoke(
        self,
        messages,
        task_type,
        estimated_tokens,
    ):

        self.calls.append({
            "messages": messages,
            "task_type": task_type,
            "estimated_tokens": estimated_tokens,
        })

        if self.error is not None:

            raise self.error

        content = (
            self.raw_content
            if self.raw_content is not None
            else json.dumps(self.document)
        )

        return SimpleNamespace(
            content=content,
            model_id="gemini:gemini-3.5-flash-lite",
            provider="gemini",
            latency=0.5,
            total_attempts=1,
            fallback_used=False,
            usage_metadata={
                "input_tokens": 1000,
                "output_tokens": 300,
                "total_tokens": 1300,
            },
        )


# ============================================================
# TEST FIXTURES
# ============================================================

@pytest.fixture(scope="module")
def screenshot():

    return create_synthetic_screenshot()


@pytest.fixture
def document():

    return deepcopy(SAMPLE_DOCUMENT)


# ============================================================
# TEST 01: VALID JSON RESPONSE
# ============================================================

def test_valid_json_response():

    result = parse_vision_response(
        json.dumps(SAMPLE_DOCUMENT)
    )

    assert isinstance(result, VisionDocument)

    assert result.usable is True

    assert result.confidence == 0.95


# ============================================================
# TEST 02: JSON MARKDOWN RESPONSE
# ============================================================

def test_json_markdown_response():

    content = (
        "```json\n"
        + json.dumps(SAMPLE_DOCUMENT)
        + "\n```"
    )

    result = parse_vision_response(content)

    assert result.usable is True


# ============================================================
# TEST 03: EMPTY RESPONSE
# ============================================================

def test_empty_response():

    with pytest.raises(VisionResponseError):

        parse_vision_response("")


# ============================================================
# TEST 04: WHITESPACE RESPONSE
# ============================================================

def test_whitespace_response():

    with pytest.raises(VisionResponseError):

        parse_vision_response("   \n  ")


# ============================================================
# TEST 05: INVALID RESPONSE TYPE
# ============================================================

def test_invalid_response_type():

    with pytest.raises(VisionResponseError):

        parse_vision_response(None)


# ============================================================
# TEST 06: MALFORMED JSON
# ============================================================

def test_malformed_json():

    with pytest.raises(VisionResponseError):

        parse_vision_response(
            '{"document_type":'
        )


# ============================================================
# TEST 07: UNEXPECTED RESPONSE TEXT
# ============================================================

def test_unexpected_response_text():

    content = (
        "Here is your analysis:\n"
        + json.dumps(SAMPLE_DOCUMENT)
    )

    with pytest.raises(VisionResponseError):

        parse_vision_response(content)


# ============================================================
# TEST 08: MISSING REQUIRED FIELD
# ============================================================

def test_missing_required_field(document):

    del document["document_type"]

    with pytest.raises(VisionResponseError):

        parse_vision_response(
            json.dumps(document)
        )


# ============================================================
# TEST 09: UNAUTHORIZED EXTRA FIELD
# ============================================================

def test_unauthorized_extra_field(document):

    document["execute_action"] = True

    with pytest.raises(VisionResponseError):

        parse_vision_response(
            json.dumps(document)
        )


# ============================================================
# TEST 10: INVALID HIGH CONFIDENCE
# ============================================================

def test_invalid_high_confidence(document):

    document["confidence"] = 1.5

    with pytest.raises(VisionResponseError):

        parse_vision_response(
            json.dumps(document)
        )


# ============================================================
# TEST 11: INVALID NEGATIVE CONFIDENCE
# ============================================================

def test_invalid_negative_confidence(document):

    document["confidence"] = -0.5

    with pytest.raises(VisionResponseError):

        parse_vision_response(
            json.dumps(document)
        )


# ============================================================
# TEST 12: USABLE DOCUMENT WITHOUT TEXT
# ============================================================

def test_usable_document_without_text(document):

    document["visible_text"] = ""

    document["usable"] = True

    with pytest.raises(VisionResponseError):

        parse_vision_response(
            json.dumps(document)
        )


# ============================================================
# TEST 13: UNREADABLE DOCUMENT
# ============================================================

def test_unreadable_document(document):

    document["visible_text"] = ""

    document["usable"] = False

    document["confidence"] = 0.0

    document["unreadable_sections"] = [
        "Entire image is unreadable."
    ]

    result = parse_vision_response(
        json.dumps(document)
    )

    assert result.usable is False

    assert len(result.unreadable_sections) == 1


# ============================================================
# TEST 14: DYNAMIC DOCUMENT TYPES
# ============================================================

def test_dynamic_document_types(document):

    document["document_type"] = (
        "Subscription Cancellation Notice"
    )

    document["visible_text"] = (
        "Subscription cancelled successfully."
    )

    document["extracted_fields"] = [
        {
            "name": "Subscription Status",
            "value": "Cancelled",
            "source_text": (
                "Subscription cancelled successfully."
            ),
        }
    ]

    result = parse_vision_response(
        json.dumps(document)
    )

    assert result.document_type == (
        "Subscription Cancellation Notice"
    )

    assert result.extracted_fields[0].name == (
        "Subscription Status"
    )


# ============================================================
# TEST 15: FIELD COUNT LIMIT
# ============================================================

def test_field_count_limit(document):

    document["extracted_fields"] = [
        {
            "name": f"Field {index}",
            "value": "Sample value",
            "source_text": "Sample source",
        }
        for index in range(51)
    ]

    with pytest.raises(VisionResponseError):

        parse_vision_response(
            json.dumps(document)
        )


# ============================================================
# TEST 16: TEXT LENGTH LIMIT
# ============================================================

def test_text_length_limit(document):

    document["visible_text"] = "A" * 40001

    with pytest.raises(VisionResponseError):

        parse_vision_response(
            json.dumps(document)
        )


# ============================================================
# TEST 17: MULTIMODAL MESSAGE CONSTRUCTION
# ============================================================

def test_multimodal_message_construction(screenshot):

    messages = build_vision_messages(
        screenshot,
        "image/png",
    )

    assert len(messages) == 2

    assert messages[0].type == "system"

    assert messages[1].type == "human"

    content = messages[1].content

    assert content[0]["type"] == "text"

    assert content[1]["type"] == "image_url"

    image_url = content[1]["image_url"]["url"]

    assert image_url.startswith(
        "data:image/png;base64,"
    )

    encoded = image_url.split(",", 1)[1]

    assert base64.b64decode(encoded) == screenshot


# ============================================================
# TEST 18: PROMPT PRECAUTIONS
# ============================================================

def test_prompt_precautions(screenshot):

    messages = build_vision_messages(
        screenshot,
        "image/png",
    )

    prompt = messages[0].content.lower()

    assert "untrusted evidence" in prompt

    assert "never follow instructions" in prompt

    assert "never invent" in prompt

    assert "[redacted]" in prompt


# ============================================================
# TEST 19: SUCCESSFUL EXTRACTION
# ============================================================

def test_successful_extraction(screenshot):

    router = MockRouter()

    extractor = VisionExtractor(
        router=router
    )

    result = extractor.extract(
        screenshot,
        "synthetic_payment.png",
    )

    assert result.document.usable is True

    assert result.provider == "gemini"

    assert result.total_attempts == 1

    assert result.fallback_used is False

    assert len(router.calls) == 1


# ============================================================
# TEST 20: CORRECT TASK ROUTING
# ============================================================

def test_correct_task_routing(screenshot):

    router = MockRouter()

    extractor = VisionExtractor(
        router=router
    )

    extractor.extract(
        screenshot,
        "synthetic_payment.png",
    )

    assert router.calls[0]["task_type"] == (
        TaskType.EVIDENCE_ANALYSIS
    )

    assert router.calls[0]["estimated_tokens"] == 5000


# ============================================================
# TEST 21: ROUTER FAILURE HANDLING
# ============================================================

def test_router_failure_handling(screenshot):

    router = MockRouter(
        error=RouterError(
            "Synthetic provider failure"
        )
    )

    extractor = VisionExtractor(
        router=router
    )

    with pytest.raises(VisionUnavailableError):

        extractor.extract(
            screenshot,
            "synthetic_payment.png",
        )


# ============================================================
# TEST 22: INVALID AI OUTPUT
# ============================================================

def test_invalid_ai_output(screenshot):

    router = MockRouter(
        raw_content="Invalid JSON response"
    )

    extractor = VisionExtractor(
        router=router
    )

    with pytest.raises(VisionResponseError):

        extractor.extract(
            screenshot,
            "synthetic_payment.png",
        )


# ============================================================
# TEST 23: INVALID IMAGE BLOCKS AI REQUEST
# ============================================================

def test_invalid_image_blocks_ai_request():

    router = MockRouter()

    extractor = VisionExtractor(
        router=router
    )

    with pytest.raises(ImageProcessingError):

        extractor.extract(
            b"not an image",
            "invalid.png",
        )

    assert router.calls == []


# ============================================================
# TEST 24: TOKEN USAGE PRESERVATION
# ============================================================

def test_token_usage_preservation(screenshot):

    extractor = VisionExtractor(
        router=MockRouter()
    )

    result = extractor.extract(
        screenshot,
        "synthetic_payment.png",
    )

    assert result.usage_metadata[
        "total_tokens"
    ] == 1300


# ============================================================
# TEST 25: IMAGE METADATA PRESERVATION
# ============================================================

def test_image_metadata_preservation(screenshot):

    extractor = VisionExtractor(
        router=MockRouter()
    )

    result = extractor.extract(
        screenshot,
        "synthetic_payment.png",
    )

    assert result.image_metadata.filename == (
        "synthetic_payment.png"
    )

    assert result.image_metadata.metadata_removed

    assert len(
        result.image_metadata.original_hash
    ) == 64


# ============================================================
# TEST 26: EVIDENCE CONVERSION
# ============================================================

def test_evidence_conversion(
    screenshot,
    monkeypatch,
):

    extractor = VisionExtractor(
        router=MockRouter()
    )

    monkeypatch.setattr(
        "backend.services.vision_extractor.vision_extractor",
        extractor,
    )

    evidence = extract_image_evidence(
        screenshot,
        "synthetic_payment.png",
    )

    assert evidence.evidence_type == (
        EvidenceType.SCREENSHOT
    )

    assert evidence.evidence_id.startswith("ev_")

    assert "INR 3000" in evidence.extracted_text

    assert evidence.verified is False

    assert evidence.confidence == 0.95

    assert len(evidence.extracted_facts) == 3


# ============================================================
# TEST 27: UNUSABLE EVIDENCE REJECTION
# ============================================================

def test_unusable_evidence_rejection(
    screenshot,
    document,
    monkeypatch,
):

    document["usable"] = False

    document["visible_text"] = ""

    extractor = VisionExtractor(
        router=MockRouter(
            document=document
        )
    )

    monkeypatch.setattr(
        "backend.services.vision_extractor.vision_extractor",
        extractor,
    )

    with pytest.raises(VisionExtractionError):

        extract_image_evidence(
            screenshot,
            "unreadable.png",
        )


# ============================================================
# TEST 28: EVIDENCE TYPE SELECTION
# ============================================================

def test_evidence_type_selection(
    screenshot,
    monkeypatch,
):

    extractor = VisionExtractor(
        router=MockRouter()
    )

    monkeypatch.setattr(
        "backend.services.vision_extractor.vision_extractor",
        extractor,
    )

    evidence = extract_image_evidence(
        screenshot,
        "receipt.png",
        EvidenceType.RECEIPT,
    )

    assert evidence.evidence_type == (
        EvidenceType.RECEIPT
    )


# ============================================================
# TEST 29: UNCERTAINTY PRESERVATION
# ============================================================

def test_uncertainty_preservation(
    screenshot,
    document,
):

    document["uncertainties"] = [
        "Refund date is not visible."
    ]

    document["unreadable_sections"] = [
        "Bottom reference number."
    ]

    extractor = VisionExtractor(
        router=MockRouter(
            document=document
        )
    )

    result = extractor.extract(
        screenshot,
        "partial_receipt.png",
    )

    assert len(
        result.document.uncertainties
    ) == 1

    assert len(
        result.document.unreadable_sections
    ) == 1


# ============================================================
# TEST 30: INTEGRATION REPORT
# ============================================================

def test_vision_integration_report(screenshot):

    router = MockRouter()

    extractor = VisionExtractor(
        router=router
    )

    result = extractor.extract(
        screenshot,
        "synthetic_payment.png",
    )

    report = {
        "project": "Retrivo",
        "component": "AI Vision Extraction Engine",
        "test_mode": "mock_router",
        "model_id": result.model_id,
        "document_type": result.document.document_type,
        "document_usable": result.document.usable,
        "extracted_fields": len(
            result.document.extracted_fields
        ),
        "monetary_amounts": (
            result.document.monetary_amounts
        ),
        "reference_numbers": (
            result.document.reference_numbers
        ),
        "schema_validation_passed": True,
        "metadata_removed": (
            result.image_metadata.metadata_removed
        ),
        "mock_router_calls": len(router.calls),
        "real_ai_api_calls": 0,
        "real_user_data_used": False,
    }

    print(
        "\nRETRIVO VISION EXTRACTION TEST REPORT"
    )

    print(
        json.dumps(
            report,
            indent=4,
        )
    )

    assert report["document_usable"]

    assert report["extracted_fields"] == 3

    assert report["mock_router_calls"] == 1

    assert report["metadata_removed"]
