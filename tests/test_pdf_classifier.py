import hashlib
import json

from io import BytesIO
from unittest.mock import patch

import pytest

from pypdf import PdfReader, PdfWriter

from pypdf.generic import (
    NameObject,
    DecodedStreamObject,
)

from backend.services.pdf_classifier import (
    PDFClassifier,
    PDFPageType,
    PDFClassificationError,
    PDFClassificationLimitError,
    PDFClassificationIntegrityError,
    classify_pdf_document,
    classify_pdf_page,
    count_meaningful_characters,
    contains_unsafe_text,
    get_pdf_classifier_capabilities,
)

from backend.services.document_validator import (
    DocumentValidationError,
    validate_document,
)

from test_pdf_renderer import (
    create_pdf,
    create_text_pdf,
    create_scanned_pdf,
)


# ============================================================
# TEST DOCUMENT FACTORIES
# ============================================================

def combine_pdfs(*documents):

    writer = PdfWriter()

    for content in documents:

        reader = PdfReader(BytesIO(content))

        for page in reader.pages:

            writer.add_page(page)

    output = BytesIO()

    writer.write(output)

    return output.getvalue()


def create_graphics_pdf():

    writer = PdfWriter()

    page = writer.add_blank_page(
        width=595,
        height=842,
    )

    stream = DecodedStreamObject()

    stream.set_data(
        b"0 0 0 RG 50 50 200 100 re S"
    )

    page[NameObject("/Contents")] = (
        writer._add_object(stream)
    )

    output = BytesIO()

    writer.write(output)

    return output.getvalue()


def create_mixed_pdf():

    writer = PdfWriter()

    text_reader = PdfReader(
        BytesIO(create_text_pdf())
    )

    image_reader = PdfReader(
        BytesIO(create_scanned_pdf())
    )

    page = writer.add_page(
        text_reader.pages[0]
    )

    page.merge_page(
        image_reader.pages[0]
    )

    output = BytesIO()

    writer.write(output)

    return output.getvalue()


def create_invisible_text_pdf():

    writer = PdfWriter()

    reader = PdfReader(
        BytesIO(create_text_pdf())
    )

    page = writer.add_page(
        reader.pages[0]
    )

    original = page.get_contents().get_data()

    stream = DecodedStreamObject()

    stream.set_data(
        original.replace(
            b"BT ",
            b"BT 3 Tr ",
            1,
        )
    )

    page[NameObject("/Contents")] = (
        writer._add_object(stream)
    )

    output = BytesIO()

    writer.write(output)

    return output.getvalue()


@pytest.fixture(scope="module")
def text_pdf():

    return create_text_pdf()


@pytest.fixture(scope="module")
def scanned_pdf():

    return create_scanned_pdf()


@pytest.fixture(scope="module")
def blank_pdf():

    return create_pdf()


@pytest.fixture(scope="module")
def mixed_pdf():

    return create_mixed_pdf()


# ============================================================
# BASIC CLASSIFICATION
# ============================================================

def test_classifier_instance():

    assert isinstance(
        PDFClassifier(),
        PDFClassifier,
    )


def test_text_page(text_pdf):

    result = classify_pdf_document(
        "text.pdf",
        text_pdf,
    )

    page = result.pages[0]

    assert page.page_type == PDFPageType.TEXT

    assert page.has_text is True

    assert page.has_images is False

    assert page.requires_vision is False

    assert page.requires_review is False

    assert result.text_pages == [1]

    assert result.vision_candidate_pages == []


def test_scanned_page(scanned_pdf):

    result = classify_pdf_document(
        "scan.pdf",
        scanned_pdf,
    )

    page = result.pages[0]

    assert page.page_type == (
        PDFPageType.SCANNED_IMAGE
    )

    assert page.has_images is True

    assert page.has_text is False

    assert page.image_count >= 1

    assert page.requires_vision is True

    assert result.scanned_pages == [1]

    assert result.vision_candidate_pages == [1]


def test_blank_page(blank_pdf):

    result = classify_pdf_document(
        "blank.pdf",
        blank_pdf,
    )

    page = result.pages[0]

    assert page.page_type == PDFPageType.BLANK

    assert page.has_text is False

    assert page.has_images is False

    assert page.requires_vision is False

    assert page.requires_review is True

    assert result.blank_pages == [1]

    assert result.requires_review is True


def test_mixed_page(mixed_pdf):

    result = classify_pdf_document(
        "mixed.pdf",
        mixed_pdf,
    )

    page = result.pages[0]

    assert page.page_type == (
        PDFPageType.MIXED_CONTENT
    )

    assert page.has_text is True

    assert page.has_images is True

    assert page.requires_vision is True

    assert result.mixed_pages == [1]


def test_graphics_only_page():

    result = classify_pdf_document(
        "graphics.pdf",
        create_graphics_pdf(),
    )

    page = result.pages[0]

    assert page.page_type == PDFPageType.UNCERTAIN

    assert page.has_graphics is True

    assert page.requires_vision is True

    assert page.requires_review is True


def test_invisible_text():

    result = classify_pdf_document(
        "invisible.pdf",
        create_invisible_text_pdf(),
    )

    page = result.pages[0]

    assert page.page_type == PDFPageType.UNCERTAIN

    assert page.requires_review is True

    assert any(
        "invisible" in warning.lower()
        for warning in page.warnings
    )


# ============================================================
# MULTIPAGE DOCUMENTS
# ============================================================

def test_all_page_types(
    text_pdf,
    scanned_pdf,
    mixed_pdf,
    blank_pdf,
):

    content = combine_pdfs(
        text_pdf,
        scanned_pdf,
        mixed_pdf,
        blank_pdf,
        create_graphics_pdf(),
    )

    result = classify_pdf_document(
        "combined.pdf",
        content,
    )

    assert result.total_pages == 5

    assert result.text_pages == [1]

    assert result.scanned_pages == [2]

    assert result.mixed_pages == [3]

    assert result.blank_pages == [4]

    assert result.uncertain_pages == [5]

    assert result.vision_candidate_pages == [
        2, 3, 5
    ]

    assert result.requires_vision is True

    assert result.requires_review is True


def test_page_order(
    text_pdf,
    scanned_pdf,
    blank_pdf,
):

    content = combine_pdfs(
        scanned_pdf,
        blank_pdf,
        text_pdf,
        scanned_pdf,
    )

    result = classify_pdf_document(
        "ordered.pdf",
        content,
    )

    assert [
        page.page_number
        for page in result.pages
    ] == [1, 2, 3, 4]

    assert result.scanned_pages == [1, 4]

    assert result.blank_pages == [2]

    assert result.text_pages == [3]


def test_classification_groups_are_disjoint(
    text_pdf,
    scanned_pdf,
    mixed_pdf,
    blank_pdf,
):

    content = combine_pdfs(
        text_pdf,
        scanned_pdf,
        mixed_pdf,
        blank_pdf,
        create_graphics_pdf(),
    )

    result = classify_pdf_document(
        "groups.pdf",
        content,
    )

    all_pages = (
        result.text_pages
        + result.scanned_pages
        + result.mixed_pages
        + result.blank_pages
        + result.uncertain_pages
    )

    assert len(all_pages) == result.total_pages

    assert len(set(all_pages)) == result.total_pages

    assert sorted(all_pages) == list(
        range(1, result.total_pages + 1)
    )


# ============================================================
# DOCUMENT IDENTITY
# ============================================================

def test_document_identity(text_pdf):

    result = classify_pdf_document(
        "receipt.pdf",
        text_pdf,
    )

    assert result.filename == "receipt.pdf"

    assert result.file_hash == hashlib.sha256(
        text_pdf
    ).hexdigest()

    assert result.file_size_bytes == len(text_pdf)

    assert result.processing_time_seconds >= 0


@pytest.mark.parametrize(
    "field,value",
    [
        ("file_hash", "a" * 64),
        ("file_size_bytes", 1),
    ],
)
def test_document_identity_mismatch(
    text_pdf,
    field,
    value,
):

    validation = validate_document(
        "receipt.pdf",
        text_pdf,
    )

    invalid_validation = validation.model_copy(
        update={field: value},
    )

    with patch(
        "backend.services.pdf_classifier.validate_document",
        return_value=invalid_validation,
    ):

        with patch(
            "backend.services.pdf_classifier.PdfReader"
        ) as parser:

            with pytest.raises(
                PDFClassificationIntegrityError
            ):

                classify_pdf_document(
                    "receipt.pdf",
                    text_pdf,
                )

            parser.assert_not_called()


def test_failed_validation_blocks_parser(text_pdf):

    with patch(
        "backend.services.pdf_classifier.validate_document",
        side_effect=DocumentValidationError(
            "Invalid document"
        ),
    ):

        with patch(
            "backend.services.pdf_classifier.PdfReader"
        ) as parser:

            with pytest.raises(
                DocumentValidationError
            ):

                classify_pdf_document(
                    "receipt.pdf",
                    text_pdf,
                )

            parser.assert_not_called()


# ============================================================
# MULTILINGUAL TEXT DETECTION
# ============================================================

@pytest.mark.parametrize(
    "text",
    [
        "Refund pending",
        "தமிழ்",
        "हिन्दी",
        "ಕನ್ನಡ",
        "తెలుగు",
        "മലയാളം",
        "日本語",
        "中文",
        "한국어",
        "العربية",
        "עברית",
        "Русский",
        "Ελληνικά",
        "Français",
        "Deutsch",
        "Español",
        "Português",
        "Tiếng Việt",
        "ภาษาไทย",
        "বাংলা",
        "ગુજરાતી",
        "ਪੰਜਾਬੀ",
        "اردو",
        "123456",
        "１２３４５６",
    ],
)
def test_meaningful_multilingual_text(text):

    assert count_meaningful_characters(text) > 0


@pytest.mark.parametrize(
    "text",
    [
        "",
        " ",
        "\n",
        "\t",
        "...",
        "!!!",
        "---",
        "$€£¥₹",
        "😀",
    ],
)
def test_no_meaningful_characters(text):

    assert count_meaningful_characters(text) == 0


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

    assert contains_unsafe_text(text) is True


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
        "€150.25",
    ],
)
def test_valid_text(text):

    assert contains_unsafe_text(text) is False


# ============================================================
# INTERNATIONAL FINANCIAL CONTENT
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
    ],
)
def test_currency_text_classification(
    text_pdf,
    amount,
):

    reader = PdfReader(
        BytesIO(text_pdf)
    )

    page = reader.pages[0]

    with patch.object(
        page,
        "extract_text",
        return_value=amount,
    ):

        result = classify_pdf_page(
            page,
            1,
        )

    assert result.page_type == PDFPageType.TEXT

    assert result.has_text is True

    assert result.requires_vision is False


# ============================================================
# RESOURCE LIMITS
# ============================================================

@pytest.mark.parametrize(
    "pages",
    [1, 5, 10, 20, 29, 30],
)
def test_allowed_page_counts(pages):

    result = classify_pdf_document(
        "boundary.pdf",
        create_pdf(pages=pages),
    )

    assert result.total_pages == pages

    assert len(result.pages) == pages


@pytest.mark.parametrize(
    "pages",
    [31, 35, 50],
)
def test_excessive_page_counts(pages):

    with pytest.raises(
        PDFClassificationLimitError
    ):

        classify_pdf_document(
            "oversized.pdf",
            create_pdf(pages=pages),
        )


def test_page_text_limit(text_pdf):

    reader = PdfReader(
        BytesIO(text_pdf)
    )

    page = reader.pages[0]

    with patch.object(
        page,
        "extract_text",
        return_value="A" * 50001,
    ):

        with pytest.raises(
            PDFClassificationLimitError
        ):

            classify_pdf_page(page, 1)


def test_exact_page_text_limit(text_pdf):

    reader = PdfReader(
        BytesIO(text_pdf)
    )

    page = reader.pages[0]

    with patch.object(
        page,
        "extract_text",
        return_value="A" * 50000,
    ):

        result = classify_pdf_page(
            page,
            1,
        )

    assert result.text_character_count == 50000


def test_page_operation_limit(text_pdf):

    with patch(
        "backend.services.pdf_classifier.MAX_PAGE_OPERATIONS",
        1,
    ):

        with pytest.raises(
            PDFClassificationLimitError
        ):

            classify_pdf_document(
                "operations.pdf",
                text_pdf,
            )


def test_resource_object_limit(scanned_pdf):

    with patch(
        "backend.services.pdf_classifier.MAX_RESOURCE_OBJECTS",
        0,
    ):

        with pytest.raises(
            PDFClassificationLimitError
        ):

            classify_pdf_document(
                "resources.pdf",
                scanned_pdf,
            )


# ============================================================
# INVALID AND ENCRYPTED DOCUMENTS
# ============================================================

@pytest.mark.parametrize(
    "content",
    [
        b"",
        b"Not a PDF",
        b"\x00\x00\x00",
        b"%PDF-1.7\nInvalid PDF content",
        b"%PDF-1.4\n",
    ],
)
def test_invalid_pdf(content):

    with pytest.raises(
        (
            DocumentValidationError,
            PDFClassificationError,
        )
    ):

        classify_pdf_document(
            "invalid.pdf",
            content,
        )


@pytest.mark.parametrize(
    "filename",
    [
        "receipt.txt",
        "receipt.exe",
        "receipt.png",
        "receipt.docx",
        "receipt.zip",
    ],
)
def test_invalid_extension(
    text_pdf,
    filename,
):

    with pytest.raises(
        (
            DocumentValidationError,
            PDFClassificationError,
        )
    ):

        classify_pdf_document(
            filename,
            text_pdf,
        )


@pytest.mark.parametrize(
    "password",
    [
        "secret",
        "secure-password",
        "refund-document",
    ],
)
def test_encrypted_pdf(password):

    content = create_pdf(
        password=password,
    )

    with pytest.raises(
        PDFClassificationError
    ):

        classify_pdf_document(
            "encrypted.pdf",
            content,
        )


# ============================================================
# CONSERVATIVE FAILURE HANDLING
# ============================================================

def test_text_extraction_failure(text_pdf):

    reader = PdfReader(
        BytesIO(text_pdf)
    )

    page = reader.pages[0]

    with patch.object(
        page,
        "extract_text",
        side_effect=RuntimeError(
            "Extraction failed"
        ),
    ):

        result = classify_pdf_page(
            page,
            1,
        )

    assert result.page_type == (
        PDFPageType.UNCERTAIN
    )

    assert result.requires_review is True

    assert result.requires_vision is True

    assert result.warnings


def test_unreliable_text(text_pdf):

    reader = PdfReader(
        BytesIO(text_pdf)
    )

    page = reader.pages[0]

    with patch.object(
        page,
        "extract_text",
        return_value="Refund\ufffdpending",
    ):

        result = classify_pdf_page(
            page,
            1,
        )

    assert result.page_type == (
        PDFPageType.UNCERTAIN
    )


def test_parser_error_redaction(text_pdf):

    sensitive = "Private financial document content"

    with patch(
        "backend.services.pdf_classifier.PdfReader",
        side_effect=RuntimeError(sensitive),
    ):

        with pytest.raises(
            PDFClassificationError
        ) as error:

            classify_pdf_document(
                "receipt.pdf",
                text_pdf,
            )

    assert sensitive not in str(error.value)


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
    text_pdf,
    filename,
):

    result = classify_pdf_document(
        filename,
        text_pdf,
    )

    assert result.filename == filename

    assert result.text_pages == [1]


# ============================================================
# PRIVACY AND SERIALIZATION
# ============================================================

def test_raw_pdf_not_serialized(text_pdf):

    result = classify_pdf_document(
        "receipt.pdf",
        text_pdf,
    )

    serialized = result.model_dump()

    assert "file_bytes" not in serialized


def test_extracted_text_not_serialized(text_pdf):

    result = classify_pdf_document(
        "receipt.pdf",
        text_pdf,
    )

    serialized = result.model_dump_json()

    assert "Refund pending USD 150.25" not in serialized


def test_json_serialization(text_pdf):

    result = classify_pdf_document(
        "receipt.pdf",
        text_pdf,
    )

    serialized = json.loads(
        result.model_dump_json()
    )

    assert serialized["pages"][0]["page_type"] == "text"


def test_authenticity_warning(text_pdf):

    result = classify_pdf_document(
        "receipt.pdf",
        text_pdf,
    )

    assert any(
        "authenticity" in warning.lower()
        for warning in result.warnings
    )


# ============================================================
# PUBLIC CAPABILITIES
# ============================================================

@pytest.mark.parametrize(
    "key,expected",
    [
        ("supported_format", "PDF"),
        ("classification_engine", "pypdf"),
        ("classification_strategy", "heuristic"),
        ("maximum_pdf_pages", 30),
        ("maximum_page_text_characters", 50000),
        ("maximum_page_operations", 100000),
        ("maximum_resource_depth", 15),
        ("maximum_resource_objects", 1000),
        ("text_page_detection", True),
        ("image_resource_detection", True),
        ("mixed_content_detection", True),
        ("blank_page_detection", True),
        ("uncertain_page_detection", True),
        ("inline_image_detection", True),
        ("nested_resource_inspection", True),
        ("invisible_text_indicator_detection", True),
        ("document_identity_validation", True),
        ("multilingual_character_support", True),
        ("vision_candidate_selection", True),
        ("encrypted_pdf_support", False),
        ("external_ai_calls", False),
        ("raw_file_persistence", False),
        ("gpu_required", False),
        ("process_isolation", False),
        ("ocr_supported", False),
    ],
)
def test_capabilities(key, expected):

    capabilities = get_pdf_classifier_capabilities()

    assert capabilities[key] == expected


def test_supported_page_types():

    capabilities = get_pdf_classifier_capabilities()

    assert set(
        capabilities["supported_page_types"]
    ) == {
        "text",
        "scanned_image",
        "mixed_content",
        "blank",
        "uncertain",
    }