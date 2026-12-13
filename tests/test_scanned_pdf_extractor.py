import hashlib

from io import BytesIO
from unittest.mock import patch

import pytest

from PIL import Image

from backend.services.scanned_pdf_extractor import (
    ScannedPDFExtractor,
    ScannedPDFStatus,
    ScannedPageStatus,
    ScannedPDFAuthorizationError,
    ScannedPDFLimitError,
    ScannedPDFIntegrityError,
    extract_scanned_pdf,
    inspect_extracted_text,
    get_scanned_pdf_capabilities,
)

from backend.services.pdf_classifier import (
    classify_pdf_document,
)

from backend.services.pdf_renderer import (
    render_pdf_pages,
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

from test_document_router import (
    create_vision_result,
)


MODULE = "backend.services.scanned_pdf_extractor"


# ============================================================
# FIXTURES AND HELPERS
# ============================================================

@pytest.fixture(scope="module")
def scanned_pdf():

    return create_scanned_pdf()


@pytest.fixture(scope="module")
def text_pdf():

    return create_text_pdf()


@pytest.fixture(scope="module")
def mixed_pdf():

    return create_mixed_pdf()


def mock_vision_response(
    file_bytes,
    filename,
    **changes,
):

    with Image.open(BytesIO(file_bytes)) as image:

        width, height = image.size

    metadata_changes = {
        "original_width": width,
        "original_height": height,
        "processed_width": width,
        "processed_height": height,
    }

    return create_vision_result(
        filename,
        file_bytes,
        image_format="PNG",
        metadata_changes=metadata_changes,
        **changes,
    )


def run_mock_extraction(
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
        f"{MODULE}.extract_image_document",
        side_effect=response,
    ) as vision:

        result = extract_scanned_pdf(
            filename,
            content,
            allow_ai_vision=True,
        )

    return result, vision


# ============================================================
# BASIC EXTRACTION
# ============================================================

def test_extractor_instance():

    assert isinstance(
        ScannedPDFExtractor(),
        ScannedPDFExtractor,
    )


def test_successful_scanned_extraction(scanned_pdf):

    result, vision = run_mock_extraction(
        scanned_pdf
    )

    assert result.status == ScannedPDFStatus.COMPLETED

    assert result.extraction_complete is True

    assert result.completed_pages == [1]

    assert result.requested_pages == [1]

    assert result.vision_requests == 1

    assert result.verified is False

    assert vision.call_count == 1


def test_extracted_text(scanned_pdf):

    result, _ = run_mock_extraction(
        scanned_pdf,
        visible_text="Refund pending USD 150.25",
    )

    assert result.extracted_text == (
        "Refund pending USD 150.25"
    )

    assert result.total_characters == len(
        result.extracted_text
    )


def test_original_document_identity(scanned_pdf):

    result, _ = run_mock_extraction(
        scanned_pdf
    )

    assert result.filename == "receipt.pdf"

    assert result.file_hash == hashlib.sha256(
        scanned_pdf
    ).hexdigest()

    assert result.file_size_bytes == len(
        scanned_pdf
    )

    assert result.total_pages == 1


def test_page_provenance(scanned_pdf):

    result, _ = run_mock_extraction(
        scanned_pdf
    )

    page = result.pages[0]

    assert page.page_number == 1

    assert page.image_hash

    assert len(page.image_hash) == 64

    assert page.model_id

    assert page.provider

    assert page.verified is False

    assert page.status == ScannedPageStatus.COMPLETED


def test_synthetic_image_filename(scanned_pdf):

    _, vision = run_mock_extraction(
        scanned_pdf,
        filename="private_receipt.pdf",
    )

    assert vision.call_args.kwargs["filename"] == (
        "pdf_page_001.png"
    )


# ============================================================
# AUTHORIZATION
# ============================================================

@pytest.mark.parametrize(
    "authorization",
    [
        False,
        None,
        0,
        1,
        "true",
        "True",
        "yes",
        [],
        {},
    ],
)
def test_invalid_authorization(
    scanned_pdf,
    authorization,
):

    with patch(
        f"{MODULE}.extract_image_document"
    ) as vision:

        with patch(
            f"{MODULE}.render_pdf_pages"
        ) as renderer:

            with pytest.raises(
                ScannedPDFAuthorizationError
            ):

                extract_scanned_pdf(
                    "scan.pdf",
                    scanned_pdf,
                    allow_ai_vision=authorization,
                )

            vision.assert_not_called()

            renderer.assert_not_called()


def test_default_authorization_denied(scanned_pdf):

    with patch(
        f"{MODULE}.extract_image_document"
    ) as vision:

        with pytest.raises(
            ScannedPDFAuthorizationError
        ):

            extract_scanned_pdf(
                "scan.pdf",
                scanned_pdf,
            )

        vision.assert_not_called()


@pytest.mark.parametrize(
    "authorization",
    [True, False],
)
def test_text_pdf_requires_no_vision(
    text_pdf,
    authorization,
):

    with patch(
        f"{MODULE}.extract_image_document"
    ) as vision:

        result = extract_scanned_pdf(
            "text.pdf",
            text_pdf,
            allow_ai_vision=authorization,
        )

        assert result.status == (
            ScannedPDFStatus.NOT_REQUIRED
        )

        assert result.vision_requests == 0

        assert result.requested_pages == []

        vision.assert_not_called()


def test_blank_pdf_requires_review():

    with patch(
        f"{MODULE}.extract_image_document"
    ) as vision:

        result = extract_scanned_pdf(
            "blank.pdf",
            create_pdf(),
        )

        assert result.blank_pages == [1]

        assert result.extraction_complete is False

        assert result.vision_requests == 0

        vision.assert_not_called()


# ============================================================
# MIXED AND MULTIPAGE DOCUMENTS
# ============================================================

def test_mixed_page_extraction(mixed_pdf):

    result, vision = run_mock_extraction(
        mixed_pdf
    )

    assert result.completed_pages == [1]

    assert vision.call_count == 1


def test_uncertain_page_extraction():

    result, vision = run_mock_extraction(
        create_graphics_pdf()
    )

    assert result.requested_pages == [1]

    assert vision.call_count == 1


def test_selective_page_extraction(
    text_pdf,
    scanned_pdf,
    mixed_pdf,
):

    content = combine_pdfs(
        text_pdf,
        scanned_pdf,
        mixed_pdf,
        text_pdf,
    )

    result, vision = run_mock_extraction(
        content
    )

    assert result.total_pages == 4

    assert result.requested_pages == [2, 3]

    assert result.completed_pages == [2, 3]

    assert result.vision_requests == 2

    assert vision.call_count == 2

    assert [
        page.page_number
        for page in result.pages
    ] == [2, 3]


def test_page_order(scanned_pdf):

    content = combine_pdfs(
        scanned_pdf,
        scanned_pdf,
        scanned_pdf,
    )

    def response(file_bytes, filename):

        return mock_vision_response(
            file_bytes,
            filename,
            visible_text=filename,
        )

    with patch(
        f"{MODULE}.extract_image_document",
        side_effect=response,
    ):

        result = extract_scanned_pdf(
            "ordered.pdf",
            content,
            allow_ai_vision=True,
        )

    assert result.extracted_text == (
        "pdf_page_001.png\n\n"
        "pdf_page_002.png\n\n"
        "pdf_page_003.png"
    )


def test_blank_page_tracking(scanned_pdf):

    content = combine_pdfs(
        scanned_pdf,
        create_pdf(),
    )

    result, _ = run_mock_extraction(content)

    assert result.blank_pages == [2]

    assert result.completed_pages == [1]

    # Completeness currently refers only
    # to the selected vision pages.

    assert result.extraction_complete is True


# ============================================================
# CONFIDENCE AND QUALITY
# ============================================================

@pytest.mark.parametrize(
    "confidence",
    [0.85, 0.86, 0.90, 0.95, 0.99, 1.0],
)
def test_accepted_confidence(
    scanned_pdf,
    confidence,
):

    result, _ = run_mock_extraction(
        scanned_pdf,
        confidence=confidence,
    )

    assert result.status == (
        ScannedPDFStatus.COMPLETED
    )

    assert result.pages[0].confidence == confidence


@pytest.mark.parametrize(
    "confidence",
    [0.0, 0.1, 0.25, 0.5, 0.75, 0.84, 0.8499],
)
def test_low_confidence(
    scanned_pdf,
    confidence,
):

    result, _ = run_mock_extraction(
        scanned_pdf,
        confidence=confidence,
    )

    assert result.status == ScannedPDFStatus.PARTIAL

    assert result.partial_pages == [1]

    assert result.extraction_complete is False

    assert result.pages[0].usable is False


@pytest.mark.parametrize(
    "changes",
    [
        {"usable": False},
        {"unreadable_sections": ["Unreadable amount"]},
        {"uncertainties": ["Currency is uncertain"]},
        {
            "unreadable_sections": ["Unreadable date"],
            "uncertainties": ["Merchant is uncertain"],
        },
    ],
)
def test_incomplete_ai_extraction(
    scanned_pdf,
    changes,
):

    result, _ = run_mock_extraction(
        scanned_pdf,
        **changes,
    )

    assert result.status == ScannedPDFStatus.PARTIAL

    assert result.extraction_complete is False

    assert result.partial_pages == [1]


@pytest.mark.parametrize(
    "text",
    ["", " ", "\n", "\t", " \n\t "],
)
def test_empty_vision_output(
    scanned_pdf,
    text,
):

    result, _ = run_mock_extraction(
        scanned_pdf,
        visible_text=text,
    )

    assert result.status == ScannedPDFStatus.FAILED

    assert result.failed_pages == [1]

    assert result.extraction_complete is False

    assert result.pages[0].error_code == (
        "NO_READABLE_PAGE_CONTENT"
    )


# ============================================================
# MULTILINGUAL TEXT PRESERVATION
# ============================================================

@pytest.mark.parametrize(
    "text",
    [
        "Refund pending",
        "பணம் திரும்ப பெற வேண்டும்",
        "धनवापसी लंबित है",
        "ಮರುಪಾವತಿ ಬಾಕಿಯಿದೆ",
        "వాపసు పెండింగ్‌లో ఉంది",
        "പണം തിരികെ ലഭിച്ചിട്ടില്ല",
        "返金処理中",
        "退款处理中",
        "환불 대기 중",
        "استرداد المبلغ معلق",
        "החזר כספי בהמתנה",
        "Возврат ожидается",
        "Εκκρεμεί επιστροφή χρημάτων",
        "Remboursement en attente",
        "Rückerstattung ausstehend",
        "Reembolso pendiente",
        "Reembolso pendente",
        "Đang chờ hoàn tiền",
        "รอการคืนเงิน",
        "ফেরত বাকি আছে",
        "રિફંડ બાકી છે",
        "ਰਿਫੰਡ ਬਾਕੀ ਹੈ",
        "رقم کی واپسی زیر التوا ہے",
        "Pengembalian dana tertunda",
        "İade bekleniyor",
    ],
)
def test_multilingual_preservation(
    scanned_pdf,
    text,
):

    result, _ = run_mock_extraction(
        scanned_pdf,
        visible_text=text,
    )

    assert result.extracted_text == text

    assert result.total_characters == len(text)

    warnings, unsafe = inspect_extracted_text(text)

    assert unsafe is False

    if warnings:

        assert result.status == ScannedPDFStatus.PARTIAL

    else:

        assert result.status == ScannedPDFStatus.COMPLETED


# ============================================================
# INTERNATIONAL CURRENCIES
# ============================================================

@pytest.mark.parametrize(
    "amount",
    [
        "USD 150.25",
        "EUR 120.50",
        "GBP 99.99",
        "INR 1500.00",
        "JPY 5000",
        "KWD 12.375",
        "BHD 10.125",
        "OMR 20.500",
        "AED 150.00",
        "SAR 250.50",
        "QAR 300.00",
        "SGD 80.25",
        "AUD 100.50",
        "CAD 90.75",
        "CHF 70.50",
        "CNY 500.00",
        "KRW 15000",
        "VND 200000",
        "BRL 150.00",
        "ZAR 500.00",
        "MXN 250.00",
        "NZD 100.00",
        "THB 1200.00",
        "IDR 150000",
        "MYR 90.50",
        "PHP 1200.00",
        "TRY 500.00",
        "NGN 25000",
        "KES 3500.00",
        "EGP 1200.00",
        "€ 1.250,75",
        "₹1,50,000.50",
        "$150.25",
        "¥5000",
        "£99.99",
    ],
)
def test_currency_preservation(
    scanned_pdf,
    amount,
):

    text = f"Refund pending: {amount}"

    result, _ = run_mock_extraction(
        scanned_pdf,
        visible_text=text,
    )

    assert result.extracted_text == text

    assert result.extraction_complete is True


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
def test_unsafe_unicode_inspection(text):

    warnings, unsafe = inspect_extracted_text(
        text
    )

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
def test_invisible_unicode(
    scanned_pdf,
    text,
):

    result, _ = run_mock_extraction(
        scanned_pdf,
        visible_text=text,
    )

    assert result.status == ScannedPDFStatus.PARTIAL

    assert result.extraction_complete is False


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
def test_valid_unicode(text):

    warnings, unsafe = inspect_extracted_text(
        text
    )

    assert warnings == []

    assert unsafe is False


# ============================================================
# EXTRACTION LIMITS
# ============================================================

def test_maximum_vision_page_limit(scanned_pdf):

    content = combine_pdfs(
        *([scanned_pdf] * 11)
    )

    with patch(
        f"{MODULE}.extract_image_document"
    ) as vision:

        with pytest.raises(
            ScannedPDFLimitError
        ):

            extract_scanned_pdf(
                "oversized.pdf",
                content,
                allow_ai_vision=True,
            )

        vision.assert_not_called()


def test_page_text_limit(scanned_pdf):

    result, _ = run_mock_extraction(
        scanned_pdf,
        visible_text="A" * 40000,
    )

    assert result.status == ScannedPDFStatus.PARTIAL

    assert result.total_characters == 40000

    assert result.extraction_complete is False


def test_aggregate_text_limit(scanned_pdf):

    content = combine_pdfs(
        scanned_pdf,
        scanned_pdf,
        scanned_pdf,
    )

    result, vision = run_mock_extraction(
        content,
        visible_text="A" * 30000,
    )

    assert result.status == ScannedPDFStatus.PARTIAL

    assert result.truncated is True

    assert result.completed_pages == [1]

    assert result.partial_pages == [2]

    assert result.unprocessed_pages == [3]

    assert result.total_characters == 30000

    assert vision.call_count == 2


def test_exact_aggregate_limit(scanned_pdf):

    content = combine_pdfs(
        scanned_pdf,
        scanned_pdf,
    )

    result, _ = run_mock_extraction(
        content,
        visible_text="A" * 24999,
    )

    assert result.total_characters == 50000

    assert result.truncated is False

    assert result.extraction_complete is True


# ============================================================
# CLASSIFICATION IDENTITY
# ============================================================

@pytest.mark.parametrize(
    "field,value",
    [
        ("file_hash", "a" * 64),
        ("file_size_bytes", 1),
        ("total_pages", 2),
        ("vision_candidate_pages", []),
        ("vision_candidate_pages", [2]),
        ("vision_candidate_pages", [1, 1]),
    ],
)
def test_classification_identity_mismatch(
    scanned_pdf,
    field,
    value,
):

    classification = classify_pdf_document(
        "receipt.pdf",
        scanned_pdf,
    )

    invalid = classification.model_copy(
        update={field: value}
    )

    with patch(
        f"{MODULE}.classify_pdf_document",
        return_value=invalid,
    ):

        with patch(
            f"{MODULE}.extract_image_document"
        ) as vision:

            with pytest.raises(
                ScannedPDFIntegrityError
            ):

                extract_scanned_pdf(
                    "receipt.pdf",
                    scanned_pdf,
                    allow_ai_vision=True,
                )

            vision.assert_not_called()


# ============================================================
# RENDERING IDENTITY
# ============================================================

@pytest.mark.parametrize(
    "field,value",
    [
        ("filename", "different.pdf"),
        ("file_hash", "a" * 64),
        ("file_size_bytes", 1),
        ("total_pages", 2),
        ("requested_pages", [2]),
        ("rendered_pages", []),
    ],
)
def test_rendering_identity_mismatch(
    scanned_pdf,
    field,
    value,
):

    rendering = render_pdf_pages(
        "receipt.pdf",
        scanned_pdf,
        [1],
        dpi=200,
    )

    invalid = rendering.model_copy(
        update={field: value}
    )

    with patch(
        f"{MODULE}.render_pdf_pages",
        return_value=invalid,
    ):

        with patch(
            f"{MODULE}.extract_image_document"
        ) as vision:

            with pytest.raises(
                ScannedPDFIntegrityError
            ):

                extract_scanned_pdf(
                    "receipt.pdf",
                    scanned_pdf,
                    allow_ai_vision=True,
                )

            vision.assert_not_called()


@pytest.mark.parametrize(
    "field,value",
    [
        ("page_number", 2),
        ("image_hash", "a" * 64),
        ("image_size_bytes", 1),
        ("image_bytes", b"Invalid image"),
    ],
)
def test_rendered_image_identity_mismatch(
    scanned_pdf,
    field,
    value,
):

    rendering = render_pdf_pages(
        "receipt.pdf",
        scanned_pdf,
        [1],
        dpi=200,
    )

    invalid_page = rendering.rendered_pages[0].model_copy(
        update={field: value}
    )

    invalid = rendering.model_copy(
        update={
            "rendered_pages": [invalid_page]
        }
    )

    with patch(
        f"{MODULE}.render_pdf_pages",
        return_value=invalid,
    ):

        with patch(
            f"{MODULE}.extract_image_document"
        ) as vision:

            with pytest.raises(
                ScannedPDFIntegrityError
            ):

                extract_scanned_pdf(
                    "receipt.pdf",
                    scanned_pdf,
                    allow_ai_vision=True,
                )

            vision.assert_not_called()


# ============================================================
# AI RESPONSE IDENTITY
# ============================================================

@pytest.mark.parametrize(
    "field,value",
    [
        ("filename", "different.png"),
        ("original_hash", "a" * 64),
        ("original_size_bytes", 1),
        ("original_width", 1),
        ("original_height", 1),
    ],
)
def test_vision_identity_mismatch(
    scanned_pdf,
    field,
    value,
):

    def response(file_bytes, filename):

        result = mock_vision_response(
            file_bytes,
            filename,
        )

        metadata = result.image_metadata.model_copy(
            update={field: value}
        )

        return result.model_copy(
            update={
                "image_metadata": metadata
            }
        )

    with patch(
        f"{MODULE}.extract_image_document",
        side_effect=response,
    ):

        with pytest.raises(
            ScannedPDFIntegrityError
        ):

            extract_scanned_pdf(
                "receipt.pdf",
                scanned_pdf,
                allow_ai_vision=True,
            )


# ============================================================
# FAILURE HANDLING
# ============================================================

def test_rendering_failure(scanned_pdf):

    with patch(
        f"{MODULE}.render_pdf_pages",
        side_effect=RuntimeError(
            "Private rendering error"
        ),
    ):

        with patch(
            f"{MODULE}.extract_image_document"
        ) as vision:

            result = extract_scanned_pdf(
                "receipt.pdf",
                scanned_pdf,
                allow_ai_vision=True,
            )

            vision.assert_not_called()

    assert result.status == ScannedPDFStatus.FAILED

    assert result.failed_pages == [1]

    assert result.vision_requests == 0

    assert result.pages[0].error_code == (
        "PAGE_RENDERING_FAILED"
    )

    assert "Private rendering error" not in (
        result.model_dump_json()
    )


def test_vision_failure(scanned_pdf):

    with patch(
        f"{MODULE}.extract_image_document",
        side_effect=RuntimeError(
            "Private API credentials"
        ),
    ):

        result = extract_scanned_pdf(
            "receipt.pdf",
            scanned_pdf,
            allow_ai_vision=True,
        )

    assert result.status == ScannedPDFStatus.FAILED

    assert result.failed_pages == [1]

    assert result.vision_requests == 1

    assert result.pages[0].error_code == (
        "PAGE_VISION_FAILED"
    )

    assert "Private API credentials" not in (
        result.model_dump_json()
    )


def test_partial_multipage_failure(scanned_pdf):

    content = combine_pdfs(
        scanned_pdf,
        scanned_pdf,
        scanned_pdf,
    )

    def response(file_bytes, filename):

        if filename == "pdf_page_002.png":

            raise RuntimeError(
                "Simulated API failure"
            )

        return mock_vision_response(
            file_bytes,
            filename,
        )

    with patch(
        f"{MODULE}.extract_image_document",
        side_effect=response,
    ):

        result = extract_scanned_pdf(
            "receipt.pdf",
            content,
            allow_ai_vision=True,
        )

    assert result.status == ScannedPDFStatus.PARTIAL

    assert result.completed_pages == [1, 3]

    assert result.failed_pages == [2]

    assert result.vision_requests == 3

    assert result.extraction_complete is False


# ============================================================
# PRIVACY AND SERIALIZATION
# ============================================================

def test_no_raw_document_serialization(scanned_pdf):

    result, _ = run_mock_extraction(
        scanned_pdf
    )

    serialized = result.model_dump()

    assert "file_bytes" not in serialized

    assert "image_bytes" not in serialized["pages"][0]


def test_json_serialization(scanned_pdf):

    result, _ = run_mock_extraction(
        scanned_pdf
    )

    assert result.model_dump_json()


def test_authenticity_not_verified(scanned_pdf):

    result, _ = run_mock_extraction(
        scanned_pdf
    )

    assert result.verified is False

    assert all(
        page.verified is False
        for page in result.pages
    )

    assert any(
        "authenticity" in uncertainty.lower()
        for uncertainty in result.uncertainties
    )


# ============================================================
# INTERNATIONAL FILENAMES
# ============================================================

@pytest.mark.parametrize(
    "filename",
    [
        "receipt.pdf",
        "receipt.PDF",
        "ரசீது.pdf",
        "返金.pdf",
        "退款.pdf",
        "환불.pdf",
        "استرداد.pdf",
        "Возврат.pdf",
        "Remboursement.pdf",
        "Rückerstattung.pdf",
    ],
)
def test_international_filename(
    scanned_pdf,
    filename,
):

    result, _ = run_mock_extraction(
        scanned_pdf,
        filename=filename,
    )

    assert result.filename == filename

    assert result.extraction_complete is True


# ============================================================
# PUBLIC CAPABILITIES
# ============================================================

@pytest.mark.parametrize(
    "key,expected",
    [
        ("supported_format", "PDF"),
        ("scanned_pdf_extraction", True),
        ("mixed_page_extraction", True),
        ("uncertain_page_extraction", True),
        ("automatic_page_classification", True),
        ("selective_page_rendering", True),
        ("ai_vision_requires_authorization", True),
        ("maximum_vision_pages", 10),
        ("maximum_page_text_characters", 40000),
        ("maximum_total_text_characters", 50000),
        ("minimum_vision_confidence", 0.85),
        ("default_render_dpi", 200),
        ("page_level_provenance", True),
        ("document_identity_verification", True),
        ("rendered_image_identity_verification", True),
        ("vision_result_identity_verification", True),
        ("multilingual_text_preservation", True),
        ("international_currency_preservation", True),
        ("partial_extraction_tracking", True),
        ("failed_page_tracking", True),
        ("unprocessed_page_tracking", True),
        ("sequential_page_processing", True),
        ("raw_file_persistence", False),
        ("automatic_document_authentication", False),
        ("independent_ocr_verification", False),
        ("process_isolation", False),
        ("gpu_required", False),
    ],
)
def test_capabilities(key, expected):

    capabilities = get_scanned_pdf_capabilities()

    assert capabilities[key] == expected