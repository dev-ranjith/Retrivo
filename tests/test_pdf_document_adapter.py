import hashlib

from unittest.mock import patch

import pytest

from backend.agents.state import ExtractionMethod

from backend.models.document import (
    DocumentFormat,
    DocumentStatus,
    ContentType,
)

from backend.services.document_validator import (
    validate_document,
)

from backend.services.pdf_document_adapter import (
    PDFDocumentAdapter,
    PDFDocumentAdapterIntegrityError,
    extract_unified_pdf_document,
    get_pdf_adapter_capabilities,
)

from backend.services.pdf_content_assembler import (
    assemble_pdf_content,
)

from test_pdf_renderer import (
    create_pdf,
    create_text_pdf,
    create_scanned_pdf,
)

from test_pdf_classifier import (
    combine_pdfs,
    create_mixed_pdf,
)

from test_scanned_pdf_extractor import (
    mock_vision_response,
)


MODULE = "backend.services.pdf_document_adapter"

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


# ============================================================
# TEST HELPERS
# ============================================================

def run_adapter(
    content,
    filename="receipt.pdf",
    authorization=False,
):

    validation = validate_document(
        filename=filename,
        file_bytes=content,
    )

    return extract_unified_pdf_document(
        validation=validation,
        file_bytes=content,
        allow_ai_vision=authorization,
    )


def run_vision_adapter(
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

        result = run_adapter(
            content,
            filename=filename,
            authorization=True,
        )

    return result, vision


# ============================================================
# NATIVE PDF TESTS
# ============================================================

def test_adapter_instance():

    assert isinstance(
        PDFDocumentAdapter(),
        PDFDocumentAdapter,
    )


def test_native_pdf_status(text_pdf):

    result = run_adapter(text_pdf)

    assert result.status == DocumentStatus.COMPLETED

    assert result.ready_for_analysis is True

    assert result.document_format == DocumentFormat.PDF


def test_native_pdf_metadata(text_pdf):

    result = run_adapter(text_pdf)

    metadata = result.metadata

    assert metadata.page_count == 1

    assert metadata.scanned_document is False

    assert metadata.extraction_complete is True

    assert metadata.extraction_method == (
        ExtractionMethod.PDF_EXTRACTION
    )


def test_native_content_block(text_pdf):

    result = run_adapter(text_pdf)

    assert len(result.content_blocks) == 1

    block = result.content_blocks[0]

    assert block.content_type == ContentType.TEXT

    assert block.source.page_number == 1

    assert block.source.source_path == "/pages/1"

    assert block.extraction_method == (
        ExtractionMethod.PDF_EXTRACTION
    )

    assert block.text == result.extracted_text


@pytest.mark.parametrize(
    "authorization",
    [True, False],
)
def test_native_pdf_no_vision(
    text_pdf,
    authorization,
):

    with patch(
        f"{VISION_MODULE}.extract_image_document"
    ) as vision:

        result = run_adapter(
            text_pdf,
            authorization=authorization,
        )

        assert result.ready_for_analysis is True

        vision.assert_not_called()


# ============================================================
# SCANNED PDF TESTS
# ============================================================

def test_scanned_pdf_success(scanned_pdf):

    result, vision = run_vision_adapter(
        scanned_pdf,
        visible_text="Refund pending EUR 150.50",
    )

    assert result.status == DocumentStatus.COMPLETED

    assert result.ready_for_analysis is True

    assert result.requires_ocr is False

    assert result.extracted_text == (
        "Refund pending EUR 150.50"
    )

    assert vision.call_count == 1


def test_scanned_pdf_metadata(scanned_pdf):

    result, _ = run_vision_adapter(scanned_pdf)

    metadata = result.metadata

    assert metadata.scanned_document is True

    assert metadata.extraction_complete is True

    assert metadata.extraction_method == (
        ExtractionMethod.AI_VISION
    )

    assert metadata.extraction_model

    assert metadata.unreadable_sections == []


def test_scanned_pdf_content_block(scanned_pdf):

    result, _ = run_vision_adapter(scanned_pdf)

    block = result.content_blocks[0]

    assert block.source.page_number == 1

    assert block.extraction_method == (
        ExtractionMethod.AI_VISION
    )

    assert block.confidence >= 0.85


@pytest.mark.parametrize(
    "authorization",
    [False, None, 0, 1, "true", "yes", [], {}],
)
def test_scanned_pdf_authorization(
    scanned_pdf,
    authorization,
):

    with patch(
        f"{VISION_MODULE}.extract_image_document"
    ) as vision:

        result = run_adapter(
            scanned_pdf,
            authorization=authorization,
        )

        vision.assert_not_called()

    assert result.status == (
        DocumentStatus.REQUIRES_OCR
    )

    assert result.ready_for_analysis is False

    assert result.requires_ocr is True

    assert result.metadata.extraction_complete is False

    assert "Page 1" in (
        result.metadata.unreadable_sections
    )


# ============================================================
# MULTIPAGE PDF TESTS
# ============================================================

def test_native_and_scanned_document(
    text_pdf,
    scanned_pdf,
):

    content = combine_pdfs(
        text_pdf,
        scanned_pdf,
    )

    result, vision = run_vision_adapter(content)

    assert result.ready_for_analysis is True

    assert result.metadata.page_count == 2

    assert result.metadata.scanned_document is None

    assert len(result.content_blocks) == 2

    assert vision.call_count == 1


def test_multipage_provenance(
    text_pdf,
    scanned_pdf,
):

    content = combine_pdfs(
        text_pdf,
        scanned_pdf,
        text_pdf,
    )

    result, _ = run_vision_adapter(content)

    assert [
        block.source.page_number
        for block in result.content_blocks
    ] == [1, 2, 3]

    assert [
        block.extraction_method
        for block in result.content_blocks
    ] == [
        ExtractionMethod.PDF_EXTRACTION,
        ExtractionMethod.AI_VISION,
        ExtractionMethod.PDF_EXTRACTION,
    ]


def test_multipage_text_order(
    text_pdf,
    scanned_pdf,
):

    content = combine_pdfs(
        scanned_pdf,
        text_pdf,
        scanned_pdf,
    )

    result, _ = run_vision_adapter(content)

    expected = "\n\n".join(
        block.text
        for block in result.content_blocks
    )

    assert result.extracted_text == expected


def test_unauthorized_multipage_document(
    text_pdf,
    scanned_pdf,
):

    content = combine_pdfs(
        text_pdf,
        scanned_pdf,
    )

    result = run_adapter(content)

    assert result.ready_for_analysis is False

    assert result.requires_ocr is True

    assert result.metadata.page_count == 2

    assert "Page 2" in (
        result.metadata.unreadable_sections
    )

    assert len(result.content_blocks) == 1


# ============================================================
# INCOMPLETE DOCUMENT TESTS
# ============================================================

def test_blank_pdf():

    result = run_adapter(create_pdf())

    assert result.ready_for_analysis is False

    assert result.metadata.extraction_complete is False

    assert result.metadata.unreadable_sections == [
        "Page 1"
    ]


def test_mixed_content_pdf(mixed_pdf):

    result, _ = run_vision_adapter(mixed_pdf)

    assert result.ready_for_analysis is False

    assert result.metadata.extraction_complete is False

    assert result.uncertainties


@pytest.mark.parametrize(
    "confidence",
    [0.0, 0.5, 0.75, 0.84, 0.8499],
)
def test_low_confidence(
    scanned_pdf,
    confidence,
):

    result, _ = run_vision_adapter(
        scanned_pdf,
        confidence=confidence,
    )

    assert result.ready_for_analysis is False

    assert result.metadata.extraction_complete is False


@pytest.mark.parametrize(
    "changes",
    [
        {"usable": False},
        {"unreadable_sections": ["Amount unreadable"]},
        {"uncertainties": ["Currency unclear"]},
        {"visible_text": ""},
        {"visible_text": " "},
    ],
)
def test_incomplete_vision(
    scanned_pdf,
    changes,
):

    result, _ = run_vision_adapter(
        scanned_pdf,
        **changes,
    )

    assert result.ready_for_analysis is False

    assert result.metadata.extraction_complete is False

    assert result.metadata.unreadable_sections


def test_provider_failure(scanned_pdf):

    with patch(
        f"{VISION_MODULE}.extract_image_document",
        side_effect=RuntimeError(
            "Simulated provider failure"
        ),
    ):

        result = run_adapter(
            scanned_pdf,
            authorization=True,
        )

    assert result.ready_for_analysis is False

    assert result.metadata.extraction_complete is False


# ============================================================
# TRUNCATION TESTS
# ============================================================

def test_truncation_preservation(scanned_pdf):

    content = combine_pdfs(
        scanned_pdf,
        scanned_pdf,
    )

    result, _ = run_vision_adapter(
        content,
        visible_text="A" * 30000,
    )

    assert result.truncated is True

    assert result.ready_for_analysis is False

    assert len(result.extracted_text) <= 50000

    assert result.metadata.extraction_complete is False


# ============================================================
# INTERNATIONAL DOCUMENT TESTS
# ============================================================

@pytest.mark.parametrize(
    "text",
    [
        "Refund USD 150.25",
        "Refund EUR 150.50",
        "Refund GBP 99.99",
        "Refund INR 1500.00",
        "Refund JPY 5000",
        "Refund KWD 12.375",
        "Refund BHD 10.125",
        "Refund OMR 20.500",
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
        "USD 150.25 EUR 100.50",
    ],
)
def test_international_text_preservation(
    scanned_pdf,
    text,
):

    result, _ = run_vision_adapter(
        scanned_pdf,
        visible_text=text,
    )

    assert result.extracted_text == text

    assert result.content_blocks[0].text == text

    assert result.ready_for_analysis is True


# ============================================================
# DOCUMENT IDENTITY TESTS
# ============================================================

def test_document_identity(text_pdf):

    result = run_adapter(
        text_pdf,
        filename="invoice.pdf",
    )

    expected_hash = hashlib.sha256(
        text_pdf
    ).hexdigest()

    assert result.filename == "invoice.pdf"

    assert result.file_hash == expected_hash

    assert result.file_size_bytes == len(text_pdf)

    assert result.metadata.file_hash == expected_hash

    assert result.metadata.original_filename == (
        "invoice.pdf"
    )

    assert result.metadata.mime_type == (
        "application/pdf"
    )


@pytest.mark.parametrize(
    "field,value",
    [
        ("filename", "different.pdf"),
        ("file_hash", "a" * 64),
        ("file_size_bytes", 1),
        ("total_pages", 2),
        ("pages", []),
        ("extracted_text", "Modified content"),
        ("total_characters", 999999),
        ("incomplete_pages", [1]),
        ("extraction_complete", False),
        ("truncated", True),
    ],
)
def test_assembly_integrity(
    text_pdf,
    field,
    value,
):

    validation = validate_document(
        filename="receipt.pdf",
        file_bytes=text_pdf,
    )

    assembly = assemble_pdf_content(
        filename="receipt.pdf",
        file_bytes=text_pdf,
    )

    invalid = assembly.model_copy(
        update={field: value}
    )

    with patch(
        f"{MODULE}.assemble_pdf_content",
        return_value=invalid,
    ):

        with pytest.raises(
            PDFDocumentAdapterIntegrityError
        ):

            extract_unified_pdf_document(
                validation=validation,
                file_bytes=text_pdf,
            )


def test_invalid_validation(text_pdf):

    validation = validate_document(
        filename="receipt.pdf",
        file_bytes=text_pdf,
    )

    invalid = validation.model_copy(
        update={
            "validation_passed": False
        }
    )

    with patch(
        f"{MODULE}.assemble_pdf_content"
    ) as assembler:

        with pytest.raises(
            PDFDocumentAdapterIntegrityError
        ):

            extract_unified_pdf_document(
                validation=invalid,
                file_bytes=text_pdf,
            )

        assembler.assert_not_called()


def test_non_pdf_rejection():

    content = b"Refund pending"

    validation = validate_document(
        filename="receipt.txt",
        file_bytes=content,
    )

    with pytest.raises(
        PDFDocumentAdapterIntegrityError
    ):

        extract_unified_pdf_document(
            validation=validation,
            file_bytes=content,
        )


# ============================================================
# WARNING AND UNCERTAINTY TESTS
# ============================================================

def test_document_warnings(scanned_pdf):

    result, _ = run_vision_adapter(scanned_pdf)

    assert result.warnings

    assert result.metadata.warnings

    assert any(
        "authenticity" in warning.message.lower()
        for warning in result.warnings
    )


def test_uncertainty_preservation(scanned_pdf):

    result, _ = run_vision_adapter(
        scanned_pdf,
        uncertainties=["Currency unclear"],
    )

    assert any(
        "Currency unclear" in message
        for message in result.uncertainties
    )


def test_warning_limits(scanned_pdf):

    result, _ = run_vision_adapter(scanned_pdf)

    assert len(result.warnings) <= 100

    assert len(result.uncertainties) <= 100


# ============================================================
# EVIDENCE CONVERSION TESTS
# ============================================================

def test_native_evidence_conversion(text_pdf):

    result = run_adapter(text_pdf)

    evidence = result.to_evidence_record()

    assert evidence.extracted_text == (
        result.extracted_text
    )

    assert evidence.verified is False

    assert evidence.metadata.extraction_complete is True


def test_scanned_evidence_conversion(scanned_pdf):

    result, _ = run_vision_adapter(scanned_pdf)

    evidence = result.to_evidence_record()

    assert evidence.verified is False

    assert evidence.metadata.extraction_method == (
        ExtractionMethod.AI_VISION
    )

    assert evidence.metadata.extraction_complete is True


def test_incomplete_evidence_rejection(scanned_pdf):

    result = run_adapter(scanned_pdf)

    assert result.ready_for_analysis is False

    with pytest.raises(ValueError):

        result.to_evidence_record()


# ============================================================
# PRIVACY AND SERIALIZATION
# ============================================================

def test_no_raw_bytes(text_pdf):

    result = run_adapter(text_pdf)

    serialized = result.model_dump()

    assert "file_bytes" not in serialized

    assert all(
        "image_bytes" not in block
        for block in serialized["content_blocks"]
    )


def test_json_serialization(text_pdf):

    result = run_adapter(text_pdf)

    assert result.model_dump_json()


# ============================================================
# CAPABILITY TESTS
# ============================================================

@pytest.mark.parametrize(
    "key,expected",
    [
        ("supported_format", "PDF"),
        ("universal_document_conversion", True),
        ("native_text_support", True),
        ("scanned_pdf_support", True),
        ("page_level_extraction_provenance", True),
        ("document_identity_verification", True),
        ("page_sequence_verification", True),
        ("text_integrity_verification", True),
        ("metadata_preservation", True),
        ("warning_preservation", True),
        ("uncertainty_preservation", True),
        ("truncation_preservation", True),
        ("ai_vision_requires_authorization", True),
        ("incomplete_document_rejection", True),
        ("analysis_eligibility_verification", True),
        ("automatic_document_authentication", False),
        ("raw_file_persistence", False),
    ],
)
def test_capabilities(key, expected):

    capabilities = get_pdf_adapter_capabilities()

    assert capabilities[key] == expected