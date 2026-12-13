import hashlib

from unittest.mock import patch

import pytest

from backend.services.pdf_content_assembler import (
    PDFContentAssembler,
    PDFAssemblyStatus,
    PDFContentMethod,
    PDFAssemblyIntegrityError,
    assemble_pdf_content,
    inspect_text,
    get_pdf_assembler_capabilities,
)

from backend.services.pdf_classifier import (
    PDFPageType,
    classify_pdf_document,
)

from backend.services.pdf_extractor import (
    extract_pdf_text,
)

from test_pdf_renderer import (
    create_pdf,
    create_text_pdf,
    create_scanned_pdf,
)

from test_pdf_classifier import (
    combine_pdfs,
    create_mixed_pdf,
    create_graphics_pdf,
)

from test_scanned_pdf_extractor import (
    mock_vision_response,
)


MODULE = "backend.services.pdf_content_assembler"

VISION_MODULE = (
    "backend.services.scanned_pdf_extractor"
)


# ============================================================
# FIXTURES
# ============================================================

@pytest.fixture(scope="module")
def text_pdf():

    return create_text_pdf()


@pytest.fixture(scope="module")
def scanned_pdf():

    return create_scanned_pdf()


@pytest.fixture(scope="module")
def mixed_pdf():

    return create_mixed_pdf()


def run_assembly(
    content,
    filename="receipt.pdf",
    **changes,
):

    def response(file_bytes, filename):

        return mock_vision_response(
            file_bytes,
            filename,
            **changes,
        )

    with patch(
        f"{VISION_MODULE}.extract_image_document",
        side_effect=response,
    ) as vision:

        result = assemble_pdf_content(
            filename=filename,
            file_bytes=content,
            allow_ai_vision=True,
        )

    return result, vision


# ============================================================
# NATIVE PDF EXTRACTION
# ============================================================

def test_assembler_instance():

    assert isinstance(
        PDFContentAssembler(),
        PDFContentAssembler,
    )


def test_native_pdf(text_pdf):

    result = assemble_pdf_content(
        "native.pdf",
        text_pdf,
    )

    assert result.status == PDFAssemblyStatus.COMPLETED

    assert result.ready_for_analysis is True

    assert result.extraction_complete is True

    assert result.native_text_pages == [1]

    assert result.ai_vision_pages == []

    assert result.vision_requests == 0


def test_native_page_method(text_pdf):

    result = assemble_pdf_content(
        "native.pdf",
        text_pdf,
    )

    page = result.pages[0]

    assert page.page_number == 1

    assert page.page_type == PDFPageType.TEXT

    assert page.extraction_method == (
        PDFContentMethod.NATIVE_TEXT
    )

    assert page.complete is True

    assert page.verified is False


def test_native_text_preservation(text_pdf):

    native = extract_pdf_text(
        filename="native.pdf",
        file_bytes=text_pdf,
    )

    result = assemble_pdf_content(
        "native.pdf",
        text_pdf,
    )

    assert result.extracted_text == native.pages[0].text


@pytest.mark.parametrize(
    "authorization",
    [True, False],
)
def test_native_pdf_never_calls_vision(
    text_pdf,
    authorization,
):

    with patch(
        f"{MODULE}.extract_scanned_pdf"
    ) as vision:

        result = assemble_pdf_content(
            "native.pdf",
            text_pdf,
            allow_ai_vision=authorization,
        )

        assert result.ready_for_analysis is True

        vision.assert_not_called()


# ============================================================
# SCANNED PDF EXTRACTION
# ============================================================

def test_successful_scanned_pdf(scanned_pdf):

    result, vision = run_assembly(
        scanned_pdf,
        visible_text="Refund pending EUR 150.50",
    )

    assert result.status == PDFAssemblyStatus.COMPLETED, (
        result.warnings
    )

    assert result.ready_for_analysis is True

    assert result.extraction_complete is True

    assert result.ai_vision_pages == [1]

    assert result.incomplete_pages == []

    assert result.extracted_text == (
        "Refund pending EUR 150.50"
    )

    assert vision.call_count == 1


def test_scanned_page_provenance(scanned_pdf):

    result, _ = run_assembly(scanned_pdf)

    page = result.pages[0]

    assert page.page_number == 1

    assert page.page_type == PDFPageType.SCANNED_IMAGE

    assert page.extraction_method == (
        PDFContentMethod.AI_VISION
    )

    assert page.model_id

    assert page.confidence >= 0.85

    assert page.verified is False


@pytest.mark.parametrize(
    "authorization",
    [False, None, 0, 1, "true", "yes", [], {}],
)
def test_unauthorized_scanned_pdf(
    scanned_pdf,
    authorization,
):

    with patch(
        f"{MODULE}.extract_scanned_pdf"
    ) as vision:

        result = assemble_pdf_content(
            "scan.pdf",
            scanned_pdf,
            allow_ai_vision=authorization,
        )

        vision.assert_not_called()

    assert result.status == (
        PDFAssemblyStatus.REQUIRES_OCR
    )

    assert result.ready_for_analysis is False

    assert result.requires_ocr is True

    assert result.incomplete_pages == [1]

    assert result.vision_requests == 0


# ============================================================
# MULTIPAGE ASSEMBLY
# ============================================================

def test_native_and_scanned_pages(
    text_pdf,
    scanned_pdf,
):

    content = combine_pdfs(
        text_pdf,
        scanned_pdf,
    )

    result, vision = run_assembly(
        content,
        visible_text="Scanned refund EUR 150.50",
    )

    assert result.total_pages == 2

    assert result.native_text_pages == [1]

    assert result.ai_vision_pages == [2]

    assert result.incomplete_pages == []

    assert result.ready_for_analysis is True, (
        result.warnings
    )

    assert vision.call_count == 1


def test_original_page_order(
    text_pdf,
    scanned_pdf,
):

    content = combine_pdfs(
        scanned_pdf,
        text_pdf,
        scanned_pdf,
    )

    result, vision = run_assembly(content)

    assert [
        page.page_number
        for page in result.pages
    ] == [1, 2, 3]

    assert result.native_text_pages == [2]

    assert result.ai_vision_pages == [1, 3]

    assert vision.call_count == 2

    expected_text = "\n\n".join(
        page.extracted_text
        for page in result.pages
        if page.extracted_text
    )

    assert result.extracted_text == expected_text


def test_multiple_native_pages(text_pdf):

    content = combine_pdfs(
        text_pdf,
        text_pdf,
        text_pdf,
    )

    result = assemble_pdf_content(
        "native.pdf",
        content,
    )

    assert result.total_pages == 3

    assert result.native_text_pages == [1, 2, 3]

    assert result.ready_for_analysis is True


def test_unauthorized_multipage_pdf(
    text_pdf,
    scanned_pdf,
):

    content = combine_pdfs(
        text_pdf,
        scanned_pdf,
    )

    result = assemble_pdf_content(
        "combined.pdf",
        content,
    )

    assert result.native_text_pages == [1]

    assert result.incomplete_pages == [2]

    assert result.extracted_text.strip()

    assert result.requires_ocr is True

    assert result.ready_for_analysis is False


# ============================================================
# MIXED AND UNCERTAIN PAGES
# ============================================================

def test_mixed_page_requires_reconciliation(
    mixed_pdf,
):

    result, vision = run_assembly(mixed_pdf)

    assert result.ai_vision_pages == [1]

    assert result.incomplete_pages == [1]

    assert result.ready_for_analysis is False

    assert result.extraction_complete is False

    assert result.pages[0].uncertainties

    assert vision.call_count == 1


def test_uncertain_page_requires_review():

    result, _ = run_assembly(
        create_graphics_pdf()
    )

    assert result.incomplete_pages == [1]

    assert result.ready_for_analysis is False

    assert result.pages[0].complete is False


# ============================================================
# BLANK PAGE HANDLING
# ============================================================

def test_blank_pdf():

    result = assemble_pdf_content(
        "blank.pdf",
        create_pdf(),
    )

    assert result.blank_pages == [1]

    assert result.incomplete_pages == [1]

    assert result.ready_for_analysis is False

    assert result.extraction_complete is False

    assert result.vision_requests == 0


def test_native_and_blank_pages(text_pdf):

    content = combine_pdfs(
        text_pdf,
        create_pdf(),
    )

    result = assemble_pdf_content(
        "combined.pdf",
        content,
    )

    assert result.native_text_pages == [1]

    assert result.blank_pages == [2]

    assert result.incomplete_pages == [2]

    assert result.ready_for_analysis is False


def test_scanned_and_blank_pages(scanned_pdf):

    content = combine_pdfs(
        scanned_pdf,
        create_pdf(),
    )

    result, _ = run_assembly(content)

    assert result.ai_vision_pages == [1]

    assert result.blank_pages == [2]

    assert result.ready_for_analysis is False


# ============================================================
# AI EXTRACTION QUALITY
# ============================================================

@pytest.mark.parametrize(
    "confidence",
    [0.0, 0.5, 0.75, 0.84, 0.8499],
)
def test_low_confidence(
    scanned_pdf,
    confidence,
):

    result, _ = run_assembly(
        scanned_pdf,
        confidence=confidence,
    )

    assert result.ready_for_analysis is False

    assert result.incomplete_pages == [1]

    assert result.extraction_complete is False


@pytest.mark.parametrize(
    "changes",
    [
        {"usable": False},
        {"unreadable_sections": ["Unreadable amount"]},
        {"uncertainties": ["Currency unclear"]},
        {"visible_text": ""},
        {"visible_text": " "},
    ],
)
def test_incomplete_vision_response(
    scanned_pdf,
    changes,
):

    result, _ = run_assembly(
        scanned_pdf,
        **changes,
    )

    assert result.ready_for_analysis is False

    assert result.incomplete_pages == [1]


def test_vision_failure(scanned_pdf):

    with patch(
        f"{VISION_MODULE}.extract_image_document",
        side_effect=RuntimeError(
            "Simulated provider failure"
        ),
    ):

        result = assemble_pdf_content(
            "receipt.pdf",
            scanned_pdf,
            allow_ai_vision=True,
        )

    assert result.ready_for_analysis is False

    assert result.incomplete_pages == [1]

    assert result.vision_requests == 1


# ============================================================
# INTERNATIONAL TEXT PRESERVATION
# ============================================================

@pytest.mark.parametrize(
    "text",
    [
        "Refund pending USD 150.25",
        "Refund pending EUR 150.50",
        "Refund pending GBP 99.99",
        "Refund pending INR 1500.00",
        "Refund pending JPY 5000",
        "Refund pending KWD 12.375",
        "Refund pending BHD 10.125",
        "Refund pending OMR 20.500",
        "பணம் திரும்ப பெற வேண்டும்",
        "धनवापसी लंबित है",
        "ಮರುಪಾವತಿ ಬಾಕಿಯಿದೆ",
        "退款处理中",
        "返金処理中",
        "환불 대기 중",
        "استرداد المبلغ معلق",
        "Возврат ожидается",
        "Remboursement en attente",
        "Reembolso pendiente",
        "€ 1.250,75",
        "₹1,50,000.50",
    ],
)
def test_international_text(
    scanned_pdf,
    text,
):

    result, _ = run_assembly(
        scanned_pdf,
        visible_text=text,
    )

    assert result.extracted_text == text

    assert result.total_characters == len(text)


# ============================================================
# UNICODE INTEGRITY
# ============================================================

@pytest.mark.parametrize(
    "text",
    [
        "Refund\x00pending",
        "Refund\x01pending",
        "Refund\x7fpending",
        "Refund\ufffdpending",
        "Refund\ud800pending",
    ],
)
def test_unsafe_text(text):

    warnings, unsafe = inspect_text(text)

    assert warnings

    assert unsafe is True


@pytest.mark.parametrize(
    "text",
    [
        "Refund\u200bpending",
        "Refund\u200dpending",
        "Refund\u202epending",
        "Refund\ufeffpending",
    ],
)
def test_invisible_text(text):

    warnings, unsafe = inspect_text(text)

    assert warnings

    assert unsafe is False


@pytest.mark.parametrize(
    "text",
    [
        "Refund pending",
        "Refund\npending",
        "Refund\rpending",
        "Refund\tpending",
        "தமிழ்",
        "日本語",
        "العربية",
    ],
)
def test_valid_text(text):

    warnings, unsafe = inspect_text(text)

    assert warnings == []

    assert unsafe is False


# ============================================================
# DOCUMENT IDENTITY
# ============================================================

def test_document_identity(text_pdf):

    result = assemble_pdf_content(
        "receipt.pdf",
        text_pdf,
    )

    assert result.filename == "receipt.pdf"

    assert result.file_hash == hashlib.sha256(
        text_pdf
    ).hexdigest()

    assert result.file_size_bytes == len(text_pdf)

    assert result.total_pages == 1


@pytest.mark.parametrize(
    "field,value",
    [
        ("file_hash", "a" * 64),
        ("file_size_bytes", 1),
        ("total_pages", 2),
        ("pages", []),
        ("vision_candidate_pages", [1]),
    ],
)
def test_classification_integrity(
    text_pdf,
    field,
    value,
):

    classification = classify_pdf_document(
        "receipt.pdf",
        text_pdf,
    )

    invalid = classification.model_copy(
        update={field: value}
    )

    with patch(
        f"{MODULE}.classify_pdf_document",
        return_value=invalid,
    ):

        with pytest.raises(
            PDFAssemblyIntegrityError
        ):

            assemble_pdf_content(
                "receipt.pdf",
                text_pdf,
            )


@pytest.mark.parametrize(
    "field,value",
    [
        ("filename", "different.pdf"),
        ("file_hash", "a" * 64),
        ("file_size_bytes", 1),
        ("total_pages", 2),
        ("pages", []),
    ],
)
def test_native_document_integrity(
    text_pdf,
    field,
    value,
):

    native = extract_pdf_text(
        filename="receipt.pdf",
        file_bytes=text_pdf,
    )

    invalid = native.model_copy(
        update={field: value}
    )

    with patch(
        f"{MODULE}.extract_pdf_text",
        return_value=invalid,
    ):

        with pytest.raises(
            PDFAssemblyIntegrityError
        ):

            assemble_pdf_content(
                "receipt.pdf",
                text_pdf,
            )


# ============================================================
# AGGREGATE TEXT LIMIT
# ============================================================

def test_aggregate_text_limit(scanned_pdf):

    content = combine_pdfs(
        scanned_pdf,
        scanned_pdf,
    )

    result, _ = run_assembly(
        content,
        visible_text="A" * 30000,
    )

    assert result.total_characters <= 50000

    assert result.ready_for_analysis is False

    assert result.incomplete_pages

    # Upstream truncation must survive assembly.

    assert result.truncated is True


# ============================================================
# PRIVACY AND SERIALIZATION
# ============================================================

def test_no_raw_file_serialization(text_pdf):

    result = assemble_pdf_content(
        "receipt.pdf",
        text_pdf,
    )

    serialized = result.model_dump()

    assert "file_bytes" not in serialized

    assert "image_bytes" not in serialized["pages"][0]


def test_no_authenticity_claim(text_pdf):

    result = assemble_pdf_content(
        "receipt.pdf",
        text_pdf,
    )

    assert result.verified is False

    assert all(
        page.verified is False
        for page in result.pages
    )


def test_serialization(text_pdf):

    result = assemble_pdf_content(
        "receipt.pdf",
        text_pdf,
    )

    assert result.model_dump_json()


# ============================================================
# CAPABILITIES
# ============================================================

@pytest.mark.parametrize(
    "key,expected",
    [
        ("supported_format", "PDF"),
        ("native_text_assembly", True),
        ("ai_vision_content_assembly", True),
        ("automatic_page_classification", True),
        ("original_page_order_preservation", True),
        ("page_level_provenance", True),
        ("document_identity_verification", True),
        ("vision_page_accounting", True),
        ("text_integrity_verification", True),
        ("ai_vision_requires_authorization", True),
        ("incomplete_document_rejection", True),
        ("blank_page_tracking", True),
        ("multilingual_text_preservation", True),
        ("international_currency_preservation", True),
        ("maximum_pdf_pages", 30),
        ("maximum_total_characters", 50000),
        ("minimum_vision_confidence", 0.85),
        ("mixed_page_reconciliation", False),
        ("blank_page_visual_verification", False),
        ("automatic_document_authentication", False),
        ("raw_file_persistence", False),
        ("process_isolation", False),
    ],
)
def test_capabilities(key, expected):

    capabilities = get_pdf_assembler_capabilities()

    assert capabilities[key] == expected