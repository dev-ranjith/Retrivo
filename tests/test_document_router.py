from io import BytesIO
from hashlib import sha256
from unittest.mock import patch

import pytest

from PIL import Image
from docx import Document
from openpyxl import Workbook
from pypdf import PdfWriter

from pypdf.generic import (
    DictionaryObject,
    NameObject,
    DecodedStreamObject,
)

import backend.services.document_router as router

from backend.services.document_router import (
    DocumentRouter,
    DocumentEligibilityError,
    DocumentIntegrityError,
    route_document,
    route_document_evidence,
    get_supported_document_formats,
    get_document_router_capabilities,
)

from backend.services.document_validator import (
    DocumentValidationError,
    UnsafeDocumentError,
    validate_document,
)

from backend.services.pdf_extractor import (
    extract_pdf_text,
)

from backend.services.vision_extractor import (
    VisionDocument,
    VisionExtractionResult,
)

from backend.services.image_processor import (
    ImageMetadata,
)

from backend.models.document import (
    DocumentFormat,
    DocumentStatus,
    UniversalDocument,
)

from backend.agents.state import (
    EvidenceType,
    ExtractionMethod,
)


# ============================================================
# TEST DATA
# ============================================================

CURRENCIES = [
    ("USD", "150.25"),
    ("EUR", "125.50"),
    ("INR", "899.00"),
    ("JPY", "5000"),
    ("KWD", "12.375"),
    ("BHD", "25.125"),
    ("GBP", "99.99"),
    ("CHF", "80.50"),
    ("AED", "250.00"),
    ("SGD", "75.25"),
    ("AUD", "120.50"),
    ("CAD", "89.99"),
    ("CNY", "250.50"),
    ("HKD", "350.00"),
    ("KRW", "15000"),
    ("THB", "750.25"),
    ("MYR", "125.50"),
    ("IDR", "150000"),
    ("PHP", "1500.50"),
    ("VND", "250000"),
    ("NZD", "95.25"),
    ("SEK", "850.50"),
    ("NOK", "750.25"),
    ("DKK", "650.50"),
    ("BRL", "250.75"),
    ("MXN", "950.50"),
    ("ZAR", "450.25"),
    ("OMR", "12.375"),
    ("JOD", "15.125"),
    ("CLP", "25000"),
]


LANGUAGES = [
    "Refund pending",
    "\u0baa\u0ba3\u0bae\u0bcd",
    "\u092d\u0941\u0917\u0924\u093e\u0928",
    "\u0c1a\u0c46\u0c32\u0c4d\u0c32\u0c3f\u0c02\u0c2a\u0c41",
    "\u0caa\u0cbe\u0cb5\u0ca4\u0cbf",
    "\u0d2a\u0d23\u0d02",
    "\u09ab\u09c7\u09b0\u09a4",
    "\u8fd4\u91d1",
    "\u9000\u6b3e",
    "\ud658\ubd88",
    "\u0627\u0633\u062a\u0631\u062f\u0627\u062f",
    "\u0432\u043e\u0437\u0432\u0440\u0430\u0442",
    "Remboursement",
    "R\u00fcckerstattung",
    "Devoluci\u00f3n",
    "Reembolso",
    "Rimborso",
    "Terugbetaling",
    "\u0130ade",
    "Zwrot",
    "\u00c5terbetalning",
    "Tilbakebetaling",
    "Tilbagebetaling",
    "Palautus",
    "Ho\u00e0n ti\u1ec1n",
]


ENCODINGS = [
    "utf-8",
    "utf-8-sig",
    "utf-16",
    "utf-32",
]


TEXT_DOCUMENTS = [
    (
        "receipt.txt",
        b"Refund pending USD 150.25",
        DocumentFormat.TXT,
    ),
    (
        "receipt.csv",
        b"Currency,Amount\nUSD,150.25",
        DocumentFormat.CSV,
    ),
    (
        "receipt.json",
        b'{"currency":"USD","amount":"150.25"}',
        DocumentFormat.JSON,
    ),
    (
        "receipt.xml",
        b"<receipt><amount>150.25</amount></receipt>",
        DocumentFormat.XML,
    ),
    (
        "receipt.html",
        b"<html><body><p>Refund 150.25</p></body></html>",
        DocumentFormat.HTML,
    ),
    (
        "receipt.htm",
        b"<html><body><p>Refund 150.25</p></body></html>",
        DocumentFormat.HTML,
    ),
    (
        "receipt.eml",
        b"From: merchant@example.com\r\n"
        b"To: customer@example.com\r\n"
        b"Subject: Refund confirmation\r\n"
        b"\r\n"
        b"Refund pending USD 150.25",
        DocumentFormat.EML,
    ),
]


IMAGE_FORMATS = [
    ("jpg", "JPEG", DocumentFormat.JPEG),
    ("jpeg", "JPEG", DocumentFormat.JPEG),
    ("png", "PNG", DocumentFormat.PNG),
    ("webp", "WEBP", DocumentFormat.WEBP),
]


# ============================================================
# DOCUMENT GENERATORS
# ============================================================

def create_word():

    document = Document()

    document.add_heading(
        "Refund Confirmation",
        level=1,
    )

    document.add_paragraph(
        "Refund pending USD 150.25"
    )

    table = document.add_table(
        rows=2,
        cols=2,
    )

    table.cell(0, 0).text = "Currency"
    table.cell(0, 1).text = "Amount"
    table.cell(1, 0).text = "EUR"
    table.cell(1, 1).text = "125.50"

    buffer = BytesIO()

    document.save(buffer)

    return buffer.getvalue()


def create_excel():

    workbook = Workbook()

    sheet = workbook.active

    sheet.title = "Refunds"

    sheet.append([
        "Currency",
        "Amount",
        "Reference",
    ])

    sheet.append([
        "JPY",
        5000,
        "000123",
    ])

    sheet.append([
        "KWD",
        12.375,
        "000124",
    ])

    buffer = BytesIO()

    workbook.save(buffer)

    workbook.close()

    return buffer.getvalue()


def create_pdf(pages):

    writer = PdfWriter()

    for text in pages:

        page = writer.add_blank_page(
            width=595,
            height=842,
        )

        if text is None:
            continue

        font = DictionaryObject({
            NameObject("/Type"):
                NameObject("/Font"),
            NameObject("/Subtype"):
                NameObject("/Type1"),
            NameObject("/BaseFont"):
                NameObject("/Helvetica"),
        })

        page[NameObject("/Resources")] = (
            DictionaryObject({
                NameObject("/Font"):
                    DictionaryObject({
                        NameObject("/F1"): font,
                    }),
            })
        )

        escaped = (
            text
            .replace("\\", "\\\\")
            .replace("(", "\\(")
            .replace(")", "\\)")
        )

        stream = DecodedStreamObject()

        stream.set_data(
            (
                "BT /F1 12 Tf "
                "50 750 Td "
                f"({escaped}) Tj ET"
            ).encode("ascii")
        )

        page[NameObject("/Contents")] = (
            writer._add_object(stream)
        )

    buffer = BytesIO()

    writer.write(buffer)

    return buffer.getvalue()


def create_image(image_format="PNG"):

    buffer = BytesIO()

    with Image.new(
        "RGB",
        (300, 200),
        color="white",
    ) as image:

        image.save(
            buffer,
            format=image_format,
        )

    return buffer.getvalue()


# ============================================================
# MOCK VISION RESULT
# ============================================================

def create_vision_result(
    filename,
    content,
    image_format="PNG",
    *,
    metadata_changes=None,
    **changes,
):

    metadata_values = {
        "filename": filename,
        "original_format": image_format,
        "original_width": 300,
        "original_height": 200,
        "original_size_bytes": len(content),
        "original_hash": sha256(content).hexdigest(),
        "processed_width": 300,
        "processed_height": 200,
        "processed_size_bytes": len(content),
        "processed_format": "PNG",
        "mime_type": "image/png",
        "resized": False,
        "metadata_removed": True,
    }

    metadata_values.update(
        metadata_changes or {}
    )

    document_values = {
        "document_type": "receipt",
        "visible_text": "Refund pending USD 150.25",
        "summary": "Simulated refund receipt.",
        "extracted_fields": [],
        "dates": [],
        "monetary_amounts": ["USD 150.25"],
        "reference_numbers": [],
        "unreadable_sections": [],
        "uncertainties": [],
        "confidence": 0.95,
        "usable": True,
    }

    document_values.update(changes)

    return VisionExtractionResult(
        image_metadata=ImageMetadata(
            **metadata_values
        ),
        document=VisionDocument(
            **document_values
        ),
        model_id="mock-vision-model",
        provider="mock-provider",
        latency_seconds=0.1,
        total_attempts=1,
        fallback_used=False,
        usage_metadata={},
    )


def route_mock_vision(
    extension="png",
    image_format="PNG",
    *,
    metadata_changes=None,
    **changes,
):

    filename = f"receipt.{extension}"

    content = create_image(image_format)

    result = create_vision_result(
        filename,
        content,
        image_format,
        metadata_changes=metadata_changes,
        **changes,
    )

    with patch.object(
        router,
        "extract_image_document",
        return_value=result,
    ) as mocked:

        document = route_document(
            filename,
            content,
            allow_ai_vision=True,
        )

        mocked.assert_called_once_with(
            file_bytes=content,
            filename=filename,
        )

    assert_identity(
        document,
        filename,
        content,
    )

    return document


# ============================================================
# ASSERTION HELPERS
# ============================================================

def warning_codes(document):

    return {
        warning.code
        for warning in document.warnings
    }


def assert_identity(
    document,
    filename,
    content,
):

    assert isinstance(
        document,
        UniversalDocument,
    )

    expected_hash = sha256(content).hexdigest()

    assert document.filename == filename

    assert document.file_hash == expected_hash

    assert document.metadata.file_hash == expected_hash

    assert (
        document.metadata.original_filename
        == filename
    )

    assert document.file_size_bytes == len(content)

    assert document.processing_time_seconds >= 0


def assert_completed(document):

    assert document.status == (
        DocumentStatus.COMPLETED
    ), (
        document.failure,
        document.warnings,
    )

    assert document.ready_for_analysis

    assert document.metadata.extraction_complete is True

    assert document.extracted_text.strip()

    assert document.failure is None

    assert not document.truncated

    assert not document.requires_ocr


def assert_partial(document):

    assert document.status == DocumentStatus.PARTIAL

    assert not document.ready_for_analysis

    assert document.metadata.extraction_complete is False


def assert_failed(document, error_code):

    assert document.status == DocumentStatus.FAILED

    assert not document.ready_for_analysis

    assert document.failure is not None

    assert document.failure.error_code == error_code

    assert document.metadata.extraction_complete is False

    assert document.extracted_text == ""

    assert not document.content_blocks


# ============================================================
# ROUTER CONFIGURATION TESTS
# ============================================================

def test_supported_format_count():

    assert len(
        get_supported_document_formats()
    ) == 12


@pytest.mark.parametrize(
    "document_format",
    [
        "pdf",
        "docx",
        "xlsx",
        "csv",
        "txt",
        "eml",
        "html",
        "json",
        "xml",
        "jpeg",
        "png",
        "webp",
    ],
)
def test_supported_formats(document_format):

    assert document_format in (
        get_supported_document_formats()
    )


@pytest.mark.parametrize(
    "document_format",
    ["tiff", "bmp", "unknown"],
)
def test_unsupported_formats(document_format):

    assert document_format not in (
        get_supported_document_formats()
    )


def test_supported_formats_sorted():

    formats = get_supported_document_formats()

    assert formats == sorted(formats)


def test_supported_formats_unique():

    formats = get_supported_document_formats()

    assert len(formats) == len(set(formats))


def test_router_capabilities():

    capabilities = get_document_router_capabilities()

    assert capabilities["supported_format_count"] == 12

    assert capabilities["automatic_format_routing"]

    assert capabilities["mandatory_document_validation"]

    assert capabilities["document_integrity_verification"]

    assert capabilities["incomplete_evidence_rejection"]

    assert capabilities["ai_vision_requires_authorization"]

    assert capabilities["scanned_pdf_ocr"] is True

    assert capabilities["scanned_pdf_ai_vision"] is True

    assert capabilities["unified_pdf_content_assembly"] is True

    assert capabilities["pdf_page_level_provenance"] is True

    assert capabilities["pdf_vision_requires_authorization"] is True

    assert capabilities["mixed_pdf_page_reconciliation"] is False

    assert capabilities["blank_pdf_page_verification"] is False


def test_router_instance():

    instance = DocumentRouter()

    document = instance.route(
        "receipt.txt",
        b"Refund pending",
    )

    assert_completed(document)


# ============================================================
# TEXT AND STRUCTURED DOCUMENT ROUTING
# ============================================================

@pytest.mark.parametrize(
    "filename,content,document_format",
    TEXT_DOCUMENTS,
)
def test_document_routing(
    filename,
    content,
    document_format,
):

    document = route_document(
        filename,
        content,
    )

    assert_identity(
        document,
        filename,
        content,
    )

    assert_completed(document)

    assert document.document_format == document_format

    assert "150.25" in document.extracted_text


def test_word_routing():

    content = create_word()

    document = route_document(
        "receipt.docx",
        content,
    )

    assert_identity(
        document,
        "receipt.docx",
        content,
    )

    assert_completed(document)

    assert document.document_format == DocumentFormat.DOCX

    assert "USD 150.25" in document.extracted_text


def test_excel_routing():

    content = create_excel()

    document = route_document(
        "receipt.xlsx",
        content,
    )

    assert_identity(
        document,
        "receipt.xlsx",
        content,
    )

    assert_completed(document)

    assert document.document_format == DocumentFormat.XLSX

    assert "000123" in document.extracted_text

    assert "12.375" in document.extracted_text


# ============================================================
# MULTILINGUAL TEXT TESTS
# ============================================================

@pytest.mark.parametrize("text", LANGUAGES)
@pytest.mark.parametrize("encoding", ENCODINGS)
def test_multilingual_text_preservation(
    text,
    encoding,
):

    content = text.encode(encoding)

    document = route_document(
        "receipt.txt",
        content,
    )

    assert_identity(
        document,
        "receipt.txt",
        content,
    )

    assert_completed(document)

    assert document.extracted_text == text


# ============================================================
# INTERNATIONAL CURRENCY TESTS
# ============================================================

@pytest.mark.parametrize(
    "currency,amount",
    CURRENCIES,
)
def test_text_currency_preservation(
    currency,
    amount,
):

    text = f"Refund: {currency} {amount}"

    document = route_document(
        "receipt.txt",
        text.encode("utf-8"),
    )

    assert_completed(document)

    assert document.extracted_text == text


@pytest.mark.parametrize(
    "currency,amount",
    CURRENCIES,
)
def test_json_currency_preservation(
    currency,
    amount,
):

    import json

    content = json.dumps({
        "currency": currency,
        "amount": amount,
    }).encode("utf-8")

    document = route_document(
        "receipt.json",
        content,
    )

    assert_completed(document)

    assert currency in document.extracted_text

    assert amount in document.extracted_text


@pytest.mark.parametrize(
    "currency,amount",
    CURRENCIES,
)
def test_pdf_currency_preservation(
    currency,
    amount,
):

    text = f"Refund: {currency} {amount}"

    content = create_pdf([text])

    document = route_document(
        "receipt.pdf",
        content,
    )

    assert_completed(document)

    assert text in document.extracted_text


# ============================================================
# TEXT EXTRACTION LIMITS
# ============================================================

@pytest.mark.parametrize(
    "length",
    [1, 10, 100, 1000, 10000, 49999, 50000],
)
def test_text_allowed_length(length):

    document = route_document(
        "receipt.txt",
        b"A" * length,
    )

    assert_completed(document)

    assert len(document.extracted_text) == length


@pytest.mark.parametrize(
    "length",
    [50001, 60000, 100000],
)
def test_text_truncation(length):

    document = route_document(
        "receipt.txt",
        b"A" * length,
    )

    assert_partial(document)

    assert document.truncated

    assert len(document.extracted_text) == 50000

    assert "TEXT_EXTRACTION_LIMIT_REACHED" in (
        warning_codes(document)
    )


@pytest.mark.parametrize(
    "character",
    [
        "\u200b",
        "\u200c",
        "\u200d",
        "\u200e",
        "\u200f",
        "\u202a",
        "\u202b",
        "\u202e",
        "\u2060",
        "\u2066",
        "\u2067",
        "\u2069",
    ],
)
def test_text_invisible_characters(character):

    document = route_document(
        "receipt.txt",
        f"Refund{character}pending".encode("utf-8"),
    )

    assert_partial(document)

    assert "TEXT_INVISIBLE_CHARACTERS" in (
        warning_codes(document)
    )


@pytest.mark.parametrize(
    "character",
    ["\x7f", "\x80", "\x85", "\x9f"],
)
def test_text_control_characters(character):

    document = route_document(
        "receipt.txt",
        f"Refund{character}pending".encode("utf-8"),
    )

    assert_partial(document)

    assert "TEXT_UNSAFE_CONTROLS" in (
        warning_codes(document)
    )


@pytest.mark.parametrize(
    "separator",
    ["\n", "\r", "\t", "\r\n"],
)
def test_text_allowed_whitespace(separator):

    text = f"Refund{separator}pending"

    document = route_document(
        "receipt.txt",
        text.encode("utf-8"),
    )

    assert_completed(document)

    assert document.extracted_text == text


# ============================================================
# PDF EXTRACTION TESTS
# ============================================================

@pytest.mark.parametrize(
    "page_count",
    [1, 2, 3, 5, 10, 20, 30],
)
def test_readable_pdf(page_count):

    pages = [
        f"Refund reference {index}"
        for index in range(1, page_count + 1)
    ]

    content = create_pdf(pages)

    document = route_document(
        "receipt.pdf",
        content,
    )

    assert_identity(
        document,
        "receipt.pdf",
        content,
    )

    assert_completed(document)

    assert document.metadata.page_count == page_count

    assert document.metadata.extraction_method == (
        ExtractionMethod.PDF_EXTRACTION
    )

    assert len(document.content_blocks) == page_count

    for index, text in enumerate(pages, start=1):

        block = document.content_blocks[index - 1]

        assert text in document.extracted_text

        assert block.source.page_number == index

        assert block.source.source_path == (
            f"/pages/{index}"
        )


@pytest.mark.parametrize(
    "pages",
    [
        [None],
        [None, None],
        [None, None, None],
        ["Page one", None],
        [None, "Page two"],
        ["Page one", None, "Page three"],
        [None, "Page two", None],
    ],
)
def test_blank_pdf_pages_require_review(pages):

    content = create_pdf(pages)

    document = route_document(
        "receipt.pdf",
        content,
    )

    assert_identity(
        document,
        "receipt.pdf",
        content,
    )

    expected_status = (
        DocumentStatus.PARTIAL
        if any(text is not None for text in pages)
        else DocumentStatus.FAILED
    )

    assert document.status == expected_status

    assert document.requires_ocr is False

    assert not document.ready_for_analysis

    assert document.metadata.extraction_complete is False

    assert document.metadata.page_count == len(pages)

    expected_unreadable = [
        f"Page {index}"
        for index, text in enumerate(pages, start=1)
        if text is None
    ]

    assert document.metadata.unreadable_sections == (
        expected_unreadable
    )

    expected_readable = [
        index
        for index, text in enumerate(pages, start=1)
        if text is not None
    ]

    assert [
        block.source.page_number
        for block in document.content_blocks
    ] == expected_readable


def test_fully_unreadable_pdf_metadata():

    document = route_document(
        "receipt.pdf",
        create_pdf([None, None]),
    )

    assert document.metadata.scanned_document is None

    assert document.requires_ocr is False

    assert document.status == DocumentStatus.FAILED

    assert document.ready_for_analysis is False

    assert document.metadata.extraction_complete is False

    assert document.metadata.unreadable_sections == [
        "Page 1",
        "Page 2",
    ]

    assert not document.extracted_text


# ============================================================
# IMAGE AUTHORIZATION
# ============================================================

@pytest.mark.parametrize(
    "extension,image_format,document_format",
    IMAGE_FORMATS,
)
def test_image_requires_authorization(
    extension,
    image_format,
    document_format,
):

    filename = f"receipt.{extension}"

    content = create_image(image_format)

    with patch.object(
        router,
        "extract_image_document",
    ) as mocked:

        document = route_document(
            filename,
            content,
        )

        mocked.assert_not_called()

    assert_identity(
        document,
        filename,
        content,
    )

    assert document.document_format == document_format

    assert_failed(
        document,
        "AI_VISION_NOT_AUTHORIZED",
    )


@pytest.mark.parametrize(
    "authorization",
    [False, None, 0, 1, "true", "yes"],
)
def test_explicit_boolean_authorization(
    authorization,
):

    with patch.object(
        router,
        "extract_image_document",
    ) as mocked:

        document = route_document(
            "receipt.png",
            create_image(),
            allow_ai_vision=authorization,
        )

        mocked.assert_not_called()

    assert_failed(
        document,
        "AI_VISION_NOT_AUTHORIZED",
    )


@pytest.mark.parametrize(
    "extension,image_format",
    [
        ("tiff", "TIFF"),
        ("tif", "TIFF"),
        ("bmp", "BMP"),
    ],
)
def test_unsupported_image_formats(
    extension,
    image_format,
):

    with patch.object(
        router,
        "extract_image_document",
    ) as mocked:

        document = route_document(
            f"receipt.{extension}",
            create_image(image_format),
            allow_ai_vision=True,
        )

        mocked.assert_not_called()

    assert document.status == DocumentStatus.UNSUPPORTED

    assert not document.ready_for_analysis

    assert document.failure.error_code == (
        "UNSUPPORTED_DOCUMENT_FORMAT"
    )


# ============================================================
# AUTHORIZED VISION TESTS
# ============================================================

@pytest.mark.parametrize(
    "extension,image_format,document_format",
    IMAGE_FORMATS,
)
def test_authorized_vision(
    extension,
    image_format,
    document_format,
):

    document = route_mock_vision(
        extension,
        image_format,
    )

    assert_completed(document)

    assert document.document_format == document_format

    assert document.metadata.extraction_method == (
        ExtractionMethod.AI_VISION
    )

    assert document.metadata.extraction_model == (
        "mock-vision-model"
    )

    assert document.content_blocks[0].confidence == 0.95

    assert "AI_VISION_OUTPUT_NOT_VERIFIED" in (
        warning_codes(document)
    )


@pytest.mark.parametrize(
    "confidence",
    [0.0, 0.25, 0.50, 0.80, 0.8499],
)
def test_low_vision_confidence(confidence):

    document = route_mock_vision(
        confidence=confidence,
    )

    assert_partial(document)

    assert "VISION_LOW_CONFIDENCE" in (
        warning_codes(document)
    )


@pytest.mark.parametrize(
    "confidence",
    [0.85, 0.90, 0.95, 0.99, 1.0],
)
def test_accepted_vision_confidence(confidence):

    document = route_mock_vision(
        confidence=confidence,
    )

    assert_completed(document)

    assert (
        document.content_blocks[0].confidence
        == confidence
    )


@pytest.mark.parametrize(
    "changes,expected_warning",
    [
        (
            {"usable": False},
            "VISION_DOCUMENT_NOT_USABLE",
        ),
        (
            {"unreadable_sections": ["Amount"]},
            "VISION_UNREADABLE_SECTIONS",
        ),
        (
            {"uncertainties": ["Currency unclear"]},
            "VISION_UNRESOLVED_UNCERTAINTIES",
        ),
        (
            {"visible_text": "Refund\u200b pending"},
            "VISION_INVISIBLE_CHARACTERS",
        ),
        (
            {"visible_text": "Refund\x7f pending"},
            "VISION_UNSAFE_CONTROLS",
        ),
    ],
)
def test_incomplete_vision(
    changes,
    expected_warning,
):

    document = route_mock_vision(
        **changes,
    )

    assert_partial(document)

    assert expected_warning in (
        warning_codes(document)
    )


@pytest.mark.parametrize(
    "text",
    ["", " ", "\n", "\t", "\n\t"],
)
def test_empty_vision_output(text):

    document = route_mock_vision(
        visible_text=text,
    )

    assert_failed(
        document,
        "VISION_NO_READABLE_CONTENT",
    )


@pytest.mark.parametrize("text", LANGUAGES)
def test_multilingual_vision(text):

    document = route_mock_vision(
        visible_text=text,
    )

    assert_completed(document)

    assert document.extracted_text == text


@pytest.mark.parametrize(
    "currency,amount",
    CURRENCIES,
)
def test_vision_currency_preservation(
    currency,
    amount,
):

    text = f"Refund: {currency} {amount}"

    document = route_mock_vision(
        visible_text=text,
    )

    assert_completed(document)

    assert document.extracted_text == text


@pytest.mark.parametrize(
    "length",
    [1, 100, 1000, 10000, 39999, 40000],
)
def test_vision_text_length(length):

    document = route_mock_vision(
        visible_text="A" * length,
    )

    assert_completed(document)

    assert len(document.extracted_text) == length


def test_vision_resized_image():

    document = route_mock_vision(
        metadata_changes={
            "resized": True,
            "processed_width": 150,
            "processed_height": 100,
        }
    )

    assert_completed(document)

    assert "IMAGE_RESIZED" in (
        warning_codes(document)
    )


# ============================================================
# VISION METADATA INTEGRITY
# ============================================================

@pytest.mark.parametrize(
    "changes",
    [
        {"filename": "different.png"},
        {"original_hash": "0" * 64},
        {"original_size_bytes": 1},
    ],
)
def test_vision_metadata_integrity(changes):

    document = route_mock_vision(
        metadata_changes=changes,
    )

    assert_failed(
        document,
        "DOCUMENT_INTEGRITY_FAILED",
    )


# ============================================================
# PDF RESULT INTEGRITY
# ============================================================

@pytest.mark.parametrize(
    "changes",
    [
        {"filename": "different.pdf"},
        {"file_hash": "0" * 64},
        {"file_size_bytes": 1},
        {"total_pages": 0},
        {"pages": []},
        {"pages_with_text": 0},
        {"pages_without_text": 1},
        {
            "pages_with_text": 0,
            "pages_without_text": 1,
        },
    ],
)
def test_pdf_result_integrity(changes):

    content = create_pdf([
        "Refund USD 150.25",
    ])

    original = extract_pdf_text(
        file_bytes=content,
        filename="receipt.pdf",
    )

    modified = original.model_copy(
        update=changes,
        deep=True,
    )

    with patch(
        "backend.services.pdf_content_assembler.extract_pdf_text",
        return_value=modified,
    ) as mocked:

        document = route_document(
            "receipt.pdf",
            content,
        )

        mocked.assert_called_once()

    assert_failed(
        document,
        "DOCUMENT_INTEGRITY_FAILED",
    )


@pytest.mark.parametrize(
    "changes",
    [
        {"page_number": 2},
        {"character_count": 0},
        {"has_text": False},
        {"text": ""},
    ],
)
def test_pdf_page_integrity(changes):

    content = create_pdf([
        "Refund USD 150.25",
    ])

    original = extract_pdf_text(
        file_bytes=content,
        filename="receipt.pdf",
    )

    modified_page = original.pages[0].model_copy(
        update=changes,
    )

    modified = original.model_copy(
        update={
            "pages": [modified_page],
        }
    )

    with patch(
        "backend.services.pdf_content_assembler.extract_pdf_text",
        return_value=modified,
    ) as mocked:

        document = route_document(
            "receipt.pdf",
            content,
        )

        mocked.assert_called_once()

    assert_failed(
        document,
        "DOCUMENT_INTEGRITY_FAILED",
    )


# ============================================================
# UNIVERSAL RESULT INTEGRITY
# ============================================================

@pytest.mark.parametrize(
    "changes",
    [
        {"filename": "different.json"},
        {"file_hash": "0" * 64},
        {"file_size_bytes": 1},
        {"document_format": DocumentFormat.XML},
        {"status": DocumentStatus.PENDING},
        {"status": DocumentStatus.VALIDATED},
        {"status": DocumentStatus.PROCESSING},
        {"status": DocumentStatus.PARTIAL},
        {"truncated": True},
        {"requires_ocr": True},
        {"extracted_text": ""},
        {"extracted_text": " "},
    ],
)
def test_universal_result_integrity(changes):

    filename = "receipt.json"

    content = b'{"currency":"USD","amount":"150.25"}'

    original = route_document(
        filename,
        content,
    )

    assert_completed(original)

    modified = original.model_copy(
        update=changes,
        deep=True,
    )

    with patch.object(
        router,
        "extract_json_document",
        return_value=modified,
    ):

        document = route_document(
            filename,
            content,
        )

    assert_failed(
        document,
        "DOCUMENT_INTEGRITY_FAILED",
    )


@pytest.mark.parametrize(
    "changes",
    [
        {"file_hash": "0" * 64},
        {"original_filename": "different.json"},
        {"mime_type": "application/xml"},
        {"file_extension": ".xml"},
        {"extraction_complete": False},
        {"extraction_complete": None},
    ],
)
def test_universal_metadata_integrity(changes):

    filename = "receipt.json"

    content = b'{"currency":"USD","amount":"150.25"}'

    original = route_document(
        filename,
        content,
    )

    metadata = original.metadata.model_copy(
        update=changes,
    )

    modified = original.model_copy(
        update={
            "metadata": metadata,
        }
    )

    with patch.object(
        router,
        "extract_json_document",
        return_value=modified,
    ):

        document = route_document(
            filename,
            content,
        )

    assert_failed(
        document,
        "DOCUMENT_INTEGRITY_FAILED",
    )


@pytest.mark.parametrize(
    "invalid_result",
    [None, {}, [], "invalid", 123],
)
def test_invalid_extractor_return_type(
    invalid_result,
):

    with patch.object(
        router,
        "extract_json_document",
        return_value=invalid_result,
    ):

        document = route_document(
            "receipt.json",
            b'{"amount":"150.25"}',
        )

    assert_failed(
        document,
        "DOCUMENT_INTEGRITY_FAILED",
    )


# ============================================================
# VALIDATION AND SECURITY
# ============================================================

@pytest.mark.parametrize(
    "filename,content",
    [
        ("receipt.exe", b"Executable content"),
        ("receipt.zip", b"Archive content"),
        ("receipt.txt", b""),
        ("receipt.txt", b"   "),
        ("receipt.txt", b"\x00"),
        ("receipt.txt", b"Refund\x00pending"),
        ("receipt.txt", b"Refund\x01pending"),
        ("receipt.txt", b"\xff\xff\xff"),
        ("receipt.pdf", b"Not a PDF"),
        ("receipt.png", b"Not a PNG"),
        ("receipt.jpg", b"Not a JPEG"),
        ("receipt.webp", b"Not a WEBP"),
        ("receipt.docx", b"Not a DOCX"),
        ("receipt.xlsx", b"Not an XLSX"),
        ("receipt.xml", b"<!DOCTYPE root><root/>"),
        (
            "receipt.xml",
            b'<root href="javascript:alert(1)"/>',
        ),
        (
            "receipt.xml",
            b'<root href="file:///private.txt"/>',
        ),
        (
            "receipt.html",
            b'<a href="javascript:alert(1)">Refund</a>',
        ),
        (
            "receipt.html",
            b'<a href="file:///private.txt">Refund</a>',
        ),
    ],
)
def test_invalid_document_rejection(
    filename,
    content,
):

    with pytest.raises(DocumentValidationError):

        route_document(
            filename,
            content,
        )


def test_mandatory_validation_enforcement():

    content = b"Refund USD 150.25"

    validation = validate_document(
        "receipt.txt",
        content,
    )

    modified = validation.model_copy(
        update={
            "validation_passed": False,
        }
    )

    with patch.object(
        router,
        "validate_document",
        return_value=modified,
    ):

        with patch.object(
            router,
            "extract_text_document",
        ) as mocked:

            with pytest.raises(UnsafeDocumentError):

                route_document(
                    "receipt.txt",
                    content,
                )

            mocked.assert_not_called()


@pytest.mark.parametrize(
    "filename,content,handler",
    [
        (
            "receipt.pdf",
            b"Invalid PDF",
            "extract_unified_pdf_document",
        ),
        (
            "receipt.png",
            b"Invalid PNG",
            "extract_image_document",
        ),
        (
            "receipt.docx",
            b"Invalid DOCX",
            "extract_word_document",
        ),
        (
            "receipt.xlsx",
            b"Invalid XLSX",
            "extract_excel_document",
        ),
        (
            "receipt.xml",
            b"<!DOCTYPE root><root/>",
            "extract_xml_document",
        ),
    ],
)
def test_invalid_documents_never_reach_extractors(
    filename,
    content,
    handler,
):

    with patch.object(
        router,
        handler,
    ) as mocked:

        with pytest.raises(DocumentValidationError):

            route_document(
                filename,
                content,
                allow_ai_vision=True,
            )

        mocked.assert_not_called()


# ============================================================
# ERROR HANDLING AND REDACTION
# ============================================================

@pytest.mark.parametrize(
    "filename,content,handler",
    [
        (
            "receipt.txt",
            b"Refund pending",
            "extract_text_document",
        ),
        (
            "receipt.json",
            b'{"amount":"150.25"}',
            "extract_json_document",
        ),
        (
            "receipt.xml",
            b"<receipt>150.25</receipt>",
            "extract_xml_document",
        ),
        (
            "receipt.csv",
            b"Currency,Amount\nUSD,150.25",
            "extract_csv_document",
        ),
    ],
)
def test_processing_error_redaction(
    filename,
    content,
    handler,
):

    private_error = (
        "PRIVATE_CUSTOMER_DATA_123456"
    )

    with patch.object(
        router,
        handler,
        side_effect=RuntimeError(private_error),
    ):

        document = route_document(
            filename,
            content,
        )

    assert_failed(
        document,
        "DOCUMENT_PROCESSING_FAILED",
    )

    assert private_error not in (
        document.failure.message
    )


def test_vision_provider_failure():

    with patch.object(
        router,
        "extract_image_document",
        side_effect=RuntimeError(
            "PRIVATE_PROVIDER_ERROR"
        ),
    ):

        document = route_document(
            "receipt.png",
            create_image(),
            allow_ai_vision=True,
        )

    assert_failed(
        document,
        "DOCUMENT_PROCESSING_FAILED",
    )

    assert "PRIVATE_PROVIDER_ERROR" not in (
        document.failure.message
    )


def test_pdf_processing_failure():

    content = create_pdf([
        "Refund pending",
    ])

    with patch.object(
        router,
        "extract_unified_pdf_document",
        side_effect=RuntimeError(
            "PRIVATE_PDF_ERROR"
        ),
    ) as mocked:

        document = route_document(
            "receipt.pdf",
            content,
        )

        mocked.assert_called_once()

    assert_failed(
        document,
        "DOCUMENT_PROCESSING_FAILED",
    )

    assert "PRIVATE_PDF_ERROR" not in (
        document.failure.message
    )


def test_missing_document_handler():

    with patch.object(
        router,
        "get_document_handlers",
        return_value={},
    ):

        document = route_document(
            "receipt.json",
            b'{"amount":"150.25"}',
        )

    assert_failed(
        document,
        "DOCUMENT_ROUTING_FAILED",
    )


# ============================================================
# EVIDENCE CONVERSION
# ============================================================

@pytest.mark.parametrize(
    "filename,content,document_format",
    TEXT_DOCUMENTS,
)
def test_document_evidence_conversion(
    filename,
    content,
    document_format,
):

    evidence = route_document_evidence(
        filename,
        content,
        evidence_type=EvidenceType.RECEIPT,
    )

    assert evidence.evidence_type == EvidenceType.RECEIPT

    assert evidence.verified is False

    assert evidence.metadata.extraction_complete is True

    assert evidence.metadata.file_hash == (
        sha256(content).hexdigest()
    )

    assert "150.25" in evidence.extracted_text


@pytest.mark.parametrize(
    "evidence_type",
    [
        EvidenceType.RECEIPT,
        EvidenceType.INVOICE,
        EvidenceType.EMAIL,
        EvidenceType.BANK_STATEMENT,
        EvidenceType.REFUND_CONFIRMATION,
        EvidenceType.PAYMENT_CONFIRMATION,
        EvidenceType.OTHER,
    ],
)
def test_evidence_type_preservation(evidence_type):

    evidence = route_document_evidence(
        "receipt.txt",
        b"Refund USD 150.25",
        evidence_type=evidence_type,
    )

    assert evidence.evidence_type == evidence_type

    assert evidence.verified is False


def test_pdf_evidence_conversion():

    content = create_pdf([
        "Refund USD 150.25",
        "Reference 000123",
    ])

    evidence = route_document_evidence(
        "receipt.pdf",
        content,
    )

    assert evidence.verified is False

    assert evidence.metadata.page_count == 2

    assert evidence.metadata.extraction_complete is True

    assert evidence.metadata.file_hash == (
        sha256(content).hexdigest()
    )

    assert "000123" in evidence.extracted_text


def test_vision_evidence_conversion():

    filename = "receipt.png"

    content = create_image()

    result = create_vision_result(
        filename,
        content,
    )

    with patch.object(
        router,
        "extract_image_document",
        return_value=result,
    ):

        evidence = route_document_evidence(
            filename,
            content,
            allow_ai_vision=True,
        )

    assert evidence.verified is False

    assert evidence.metadata.extraction_method == (
        ExtractionMethod.AI_VISION
    )

    assert evidence.metadata.extraction_complete is True

    assert evidence.metadata.file_hash == (
        sha256(content).hexdigest()
    )


# ============================================================
# INCOMPLETE EVIDENCE REJECTION
# ============================================================

@pytest.mark.parametrize(
    "content",
    [
        b"A" * 50001,
        b"A" * 60000,
        b"Refund\x7fpending",
        "Refund\u200bpending".encode("utf-8"),
    ],
)
def test_incomplete_text_evidence_rejection(content):

    with pytest.raises(DocumentEligibilityError):

        route_document_evidence(
            "receipt.txt",
            content,
        )


@pytest.mark.parametrize(
    "pages",
    [
        [None],
        [None, None],
        ["Refund USD 150", None],
        [None, "Refund EUR 125"],
    ],
)
def test_unreadable_pdf_evidence_rejection(pages):

    with pytest.raises(DocumentEligibilityError):

        route_document_evidence(
            "receipt.pdf",
            create_pdf(pages),
        )


@pytest.mark.parametrize(
    "changes",
    [
        {"confidence": 0.0},
        {"confidence": 0.5},
        {"confidence": 0.8499},
        {"usable": False},
        {"unreadable_sections": ["Amount"]},
        {"uncertainties": ["Unknown currency"]},
        {"visible_text": ""},
        {"visible_text": " "},
    ],
)
def test_incomplete_vision_evidence_rejection(changes):

    filename = "receipt.png"

    content = create_image()

    result = create_vision_result(
        filename,
        content,
        **changes,
    )

    with patch.object(
        router,
        "extract_image_document",
        return_value=result,
    ):

        with pytest.raises(DocumentEligibilityError):

            route_document_evidence(
                filename,
                content,
                allow_ai_vision=True,
            )


def test_unauthorized_image_evidence_rejection():

    with patch.object(
        router,
        "extract_image_document",
    ) as mocked:

        with pytest.raises(DocumentEligibilityError):

            route_document_evidence(
                "receipt.png",
                create_image(),
            )

        mocked.assert_not_called()


@pytest.mark.parametrize(
    "extension,image_format",
    [
        ("tiff", "TIFF"),
        ("bmp", "BMP"),
    ],
)
def test_unsupported_image_evidence_rejection(
    extension,
    image_format,
):

    with pytest.raises(DocumentEligibilityError):

        route_document_evidence(
            f"receipt.{extension}",
            create_image(image_format),
        )


# ============================================================
# HASH AND DOCUMENT IDENTITY
# ============================================================

def test_identical_content_hash():

    content = b"Refund USD 150.25"

    first = route_document(
        "first.txt",
        content,
    )

    second = route_document(
        "second.txt",
        content,
    )

    assert first.file_hash == second.file_hash


def test_different_content_hash():

    first = route_document(
        "receipt.txt",
        b"Refund USD 150.25",
    )

    second = route_document(
        "receipt.txt",
        b"Refund USD 150.26",
    )

    assert first.file_hash != second.file_hash


def test_document_ids_are_unique():

    content = b"Refund pending"

    first = route_document(
        "receipt.txt",
        content,
    )

    second = route_document(
        "receipt.txt",
        content,
    )

    assert first.document_id != second.document_id


def test_metadata_identity():

    filename = "receipt.txt"

    content = b"Refund USD 150.25"

    validation = validate_document(
        filename,
        content,
    )

    document = route_document(
        filename,
        content,
    )

    assert document.metadata.mime_type == (
        validation.mime_type
    )

    assert document.metadata.file_extension == (
        validation.extension
    )


def test_document_integrity_direct():

    filename = "receipt.txt"

    content = b"Refund USD 150.25"

    validation = validate_document(
        filename,
        content,
    )

    document = route_document(
        filename,
        content,
    )

    router.verify_document_integrity(
        document,
        validation,
    )


def test_document_integrity_direct_rejection():

    filename = "receipt.txt"

    content = b"Refund USD 150.25"

    validation = validate_document(
        filename,
        content,
    )

    document = route_document(
        filename,
        content,
    )

    modified = document.model_copy(
        update={
            "file_hash": "0" * 64,
        }
    )

    with pytest.raises(DocumentIntegrityError):

        router.verify_document_integrity(
            modified,
            validation,
        )


# ============================================================
# FINAL DOCUMENT SUMMARY
# ============================================================

def test_document_summary():

    document = route_document(
        "receipt.txt",
        b"Refund pending USD 150.25",
    )

    summary = document.get_summary()

    assert summary["filename"] == "receipt.txt"

    assert summary["format"] == "txt"

    assert summary["status"] == "completed"

    assert summary["ready_for_analysis"] is True

    assert summary["requires_ocr"] is False

    assert summary["truncated"] is False


def test_partial_document_summary():

    document = route_document(
        "receipt.txt",
        b"A" * 50001,
    )

    summary = document.get_summary()

    assert summary["status"] == "partial"

    assert summary["ready_for_analysis"] is False

    assert summary["truncated"] is True


def test_ocr_document_summary():

    from test_pdf_renderer import create_scanned_pdf

    document = route_document(
        "receipt.pdf",
        create_scanned_pdf(),
    )

    summary = document.get_summary()

    assert summary["status"] == "requires_ocr"

    assert summary["requires_ocr"] is True

    assert summary["ready_for_analysis"] is False


# ============================================================
# UNIFIED SCANNED PDF ROUTER INTEGRATION
# ============================================================

@pytest.mark.parametrize(
    "authorization",
    [False, None, 0, 1, "true", "yes", [], {}],
)
def test_scanned_pdf_router_requires_authorization(
    authorization,
):

    from test_pdf_renderer import create_scanned_pdf

    content = create_scanned_pdf()

    with patch(
        "backend.services.scanned_pdf_extractor.extract_image_document"
    ) as mocked:

        document = route_document(
            "receipt.pdf",
            content,
            allow_ai_vision=authorization,
        )

        mocked.assert_not_called()

    assert_identity(
        document,
        "receipt.pdf",
        content,
    )

    assert document.status == DocumentStatus.REQUIRES_OCR

    assert document.requires_ocr is True

    assert document.ready_for_analysis is False

    assert document.metadata.scanned_document is True

    assert document.metadata.extraction_complete is False


@pytest.mark.parametrize(
    "text",
    [
        "Refund pending USD 150.25",
        "Refund pending EUR 125.50",
        "Refund pending JPY 5000",
        "Refund pending KWD 12.375",
        "Refund pending INR 899.00",
        "\u9000\u6b3e EUR 125.50",
    ],
)
def test_authorized_scanned_pdf_router(text):

    from test_pdf_renderer import create_scanned_pdf

    from test_scanned_pdf_extractor import (
        mock_vision_response,
    )

    content = create_scanned_pdf()

    def response(file_bytes, filename):

        return mock_vision_response(
            file_bytes,
            filename,
            visible_text=text,
        )

    with patch(
        "backend.services.scanned_pdf_extractor.extract_image_document",
        side_effect=response,
    ) as mocked:

        document = route_document(
            "receipt.pdf",
            content,
            allow_ai_vision=True,
        )

        mocked.assert_called_once()

    assert_identity(
        document,
        "receipt.pdf",
        content,
    )

    assert_completed(document)

    assert document.extracted_text == text

    assert document.metadata.scanned_document is True

    assert document.metadata.extraction_method == (
        ExtractionMethod.AI_VISION
    )

    assert document.content_blocks[0].source.page_number == 1


@pytest.mark.parametrize(
    "authorization",
    [True, False],
)
def test_native_pdf_router_never_calls_vision(
    authorization,
):

    content = create_pdf([
        "Refund pending USD 150.25",
    ])

    with patch(
        "backend.services.scanned_pdf_extractor.extract_image_document"
    ) as mocked:

        document = route_document(
            "receipt.pdf",
            content,
            allow_ai_vision=authorization,
        )

        mocked.assert_not_called()

    assert_completed(document)

    assert document.metadata.extraction_method == (
        ExtractionMethod.PDF_EXTRACTION
    )


@pytest.mark.parametrize(
    "confidence",
    [0.0, 0.5, 0.8499],
)
def test_scanned_pdf_router_rejects_low_confidence(
    confidence,
):

    from test_pdf_renderer import create_scanned_pdf

    from test_scanned_pdf_extractor import (
        mock_vision_response,
    )

    def response(file_bytes, filename):

        return mock_vision_response(
            file_bytes,
            filename,
            confidence=confidence,
        )

    with patch(
        "backend.services.scanned_pdf_extractor.extract_image_document",
        side_effect=response,
    ) as mocked:

        document = route_document(
            "receipt.pdf",
            create_scanned_pdf(),
            allow_ai_vision=True,
        )

        mocked.assert_called_once()

    assert document.ready_for_analysis is False

    assert document.metadata.extraction_complete is False


def test_authorized_scanned_pdf_evidence_conversion():

    from test_pdf_renderer import create_scanned_pdf

    from test_scanned_pdf_extractor import (
        mock_vision_response,
    )

    content = create_scanned_pdf()

    with patch(
        "backend.services.scanned_pdf_extractor.extract_image_document",
        side_effect=mock_vision_response,
    ) as mocked:

        evidence = route_document_evidence(
            "receipt.pdf",
            content,
            evidence_type=EvidenceType.RECEIPT,
            allow_ai_vision=True,
        )

        mocked.assert_called_once()

    assert evidence.verified is False

    assert evidence.evidence_type == EvidenceType.RECEIPT

    assert evidence.metadata.extraction_complete is True

    assert evidence.metadata.extraction_method == (
        ExtractionMethod.AI_VISION
    )

    assert evidence.metadata.file_hash == (
        sha256(content).hexdigest()
    )


def test_unauthorized_scanned_pdf_evidence_rejection():

    from test_pdf_renderer import create_scanned_pdf

    with patch(
        "backend.services.scanned_pdf_extractor.extract_image_document"
    ) as mocked:

        with pytest.raises(DocumentEligibilityError):

            route_document_evidence(
                "receipt.pdf",
                create_scanned_pdf(),
            )

        mocked.assert_not_called()


def test_scanned_pdf_provider_failure():

    from test_pdf_renderer import create_scanned_pdf

    private_error = "PRIVATE_SCANNED_PDF_ERROR"

    with patch(
        "backend.services.scanned_pdf_extractor.extract_image_document",
        side_effect=RuntimeError(private_error),
    ) as mocked:

        document = route_document(
            "receipt.pdf",
            create_scanned_pdf(),
            allow_ai_vision=True,
        )

        mocked.assert_called_once()

    assert document.ready_for_analysis is False

    assert document.metadata.extraction_complete is False

    assert private_error not in document.model_dump_json()


def test_blank_pdf_never_calls_vision():

    with patch(
        "backend.services.scanned_pdf_extractor.extract_image_document"
    ) as mocked:

        document = route_document(
            "receipt.pdf",
            create_pdf([None]),
            allow_ai_vision=True,
        )

        mocked.assert_not_called()

    assert document.ready_for_analysis is False

    assert document.metadata.scanned_document is None

    assert document.metadata.extraction_complete is False


def test_native_and_scanned_pdf_router():

    from test_pdf_renderer import create_scanned_pdf

    from test_pdf_classifier import combine_pdfs

    from test_scanned_pdf_extractor import (
        mock_vision_response,
    )

    content = combine_pdfs(
        create_pdf(["Native refund reference 000123"]),
        create_scanned_pdf(),
    )

    with patch(
        "backend.services.scanned_pdf_extractor.extract_image_document",
        side_effect=mock_vision_response,
    ) as mocked:

        document = route_document(
            "receipt.pdf",
            content,
            allow_ai_vision=True,
        )

        mocked.assert_called_once()

    assert_completed(document)

    assert document.metadata.page_count == 2

    assert document.metadata.scanned_document is None

    assert [
        block.source.page_number
        for block in document.content_blocks
    ] == [1, 2]

    assert [
        block.extraction_method
        for block in document.content_blocks
    ] == [
        ExtractionMethod.PDF_EXTRACTION,
        ExtractionMethod.AI_VISION,
    ]
