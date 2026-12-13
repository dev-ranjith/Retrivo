import pytest

from hashlib import sha256
from unittest.mock import patch
from io import BytesIO

from docx import Document
from openpyxl import Workbook
from pydantic import ValidationError

from pypdf import PdfWriter

from pypdf.generic import (
    DictionaryObject,
    NameObject,
    DecodedStreamObject,
)

import backend.services.document_router as router
import backend.services.evidence_intake as intake

from backend.agents.state import (
    EvidenceType,
    CaseStatus,
    ExtractionMethod,
)

from backend.services.evidence_intake import (
    UploadedEvidence,
    EvidenceIntakeEngine,
    IntakeValidationError,
    IntakeLimitError,
    IntakeAuthorizationError,
    IntakeDocumentError,
    UnsupportedEvidenceError,
    MAX_UPLOAD_FILES,
    generate_file_fingerprint,
    validate_upload,
    validate_batch,
    extract_text_evidence,
    process_case_evidence,
    prepare_case_with_evidence,
    get_evidence_intake_capabilities,
)

from test_document_router import (
    create_image,
    create_vision_result,
)


# ============================================================
# TEST CONFIGURATION
# ============================================================

DESCRIPTION = "My refund has not been received."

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
    ("CNY", "350.50"),
    ("HKD", "250.00"),
    ("KRW", "50000"),
    ("THB", "750.25"),
    ("MYR", "150.50"),
    ("IDR", "250000"),
    ("PHP", "850.50"),
    ("VND", "500000"),
    ("NZD", "120.25"),
    ("SEK", "500.50"),
    ("NOK", "450.25"),
    ("DKK", "350.50"),
    ("BRL", "120.50"),
    ("MXN", "850.25"),
    ("ZAR", "750.50"),
    ("OMR", "25.375"),
    ("JOD", "15.125"),
    ("CLP", "25000"),
]

LANGUAGES = [
    ("English", "Refund pending"),
    ("Tamil", "\u0baa\u0ba3\u0bae\u0bcd"),
    ("Hindi", "\u092d\u0941\u0917\u0924\u093e\u0928"),
    ("Telugu", "\u0c21\u0c2c\u0c4d\u0c2c\u0c41"),
    ("Kannada", "\u0cb9\u0ca3"),
    ("Malayalam", "\u0d2a\u0d23\u0d02"),
    ("Bengali", "\u099f\u09be\u0995\u09be"),
    ("Japanese", "\u8fd4\u91d1"),
    ("Chinese", "\u9000\u6b3e"),
    ("Korean", "\ud658\ubd88"),
    ("Arabic", "\u0627\u0633\u062a\u0631\u062f\u0627\u062f"),
    ("Russian", "\u0412\u043e\u0437\u0432\u0440\u0430\u0442"),
    ("French", "Remboursement"),
    ("German", "R\u00fcckerstattung"),
    ("Spanish", "Reembolso"),
    ("Portuguese", "Reembolso"),
    ("Italian", "Rimborso"),
    ("Dutch", "Terugbetaling"),
    ("Turkish", "\u0130ade"),
    ("Polish", "Zwrot"),
    ("Swedish", "\u00c5terbetalning"),
    ("Norwegian", "Tilbakebetaling"),
    ("Danish", "Tilbagebetaling"),
    ("Finnish", "Hyvitys"),
    ("Vietnamese", "Ho\u00e0n ti\u1ec1n"),
]

ENCODINGS = [
    "utf-8",
    "utf-8-sig",
    "utf-16",
    "utf-32",
]

IMAGE_FORMATS = [
    ("jpg", "JPEG"),
    ("jpeg", "JPEG"),
    ("png", "PNG"),
    ("webp", "WEBP"),
]

TEXT_DOCUMENTS = [
    (
        "receipt.txt",
        b"Refund USD 150.25",
        EvidenceType.OTHER,
    ),
    (
        "receipt.csv",
        b"Currency,Amount\nUSD,150.25",
        EvidenceType.SPREADSHEET,
    ),
    (
        "receipt.json",
        b'{"currency":"USD","amount":"150.25"}',
        EvidenceType.OTHER,
    ),
    (
        "receipt.xml",
        b"<receipt><amount>150.25</amount></receipt>",
        EvidenceType.OTHER,
    ),
    (
        "receipt.html",
        b"<html><body>Refund USD 150.25</body></html>",
        EvidenceType.OTHER,
    ),
    (
        "receipt.htm",
        b"<html><body>Refund USD 150.25</body></html>",
        EvidenceType.OTHER,
    ),
    (
        "receipt.eml",
        b"From: merchant@example.com\r\n"
        b"To: customer@example.com\r\n"
        b"Subject: Refund\r\n\r\n"
        b"Refund USD 150.25",
        EvidenceType.EMAIL,
    ),
]


# ============================================================
# FIXTURES
# ============================================================

@pytest.fixture
def engine():

    return EvidenceIntakeEngine()


@pytest.fixture
def text_upload():

    return UploadedEvidence(
        filename="support_chat.txt",
        file_bytes=b"Refund pending USD 150.25",
        evidence_type=EvidenceType.CHAT_MESSAGE,
    )


# ============================================================
# DOCUMENT GENERATORS
# ============================================================

def create_pdf(text=None, blank_page=False):

    writer = PdfWriter()

    page = writer.add_blank_page(
        width=595,
        height=842,
    )

    if text is not None:

        font = DictionaryObject({
            NameObject("/Type"): NameObject("/Font"),
            NameObject("/Subtype"): NameObject("/Type1"),
            NameObject("/BaseFont"): NameObject("/Helvetica"),
        })

        font_reference = writer._add_object(font)

        page[NameObject("/Resources")] = DictionaryObject({
            NameObject("/Font"): DictionaryObject({
                NameObject("/F1"): font_reference,
            }),
        })

        escaped = (
            text.replace("\\", "\\\\")
            .replace("(", "\\(")
            .replace(")", "\\)")
        )

        stream = DecodedStreamObject()

        stream.set_data(
            (
                "BT /F1 12 Tf 50 750 Td "
                f"({escaped}) Tj ET"
            ).encode("ascii")
        )

        page[NameObject("/Contents")] = (
            writer._add_object(stream)
        )

    if blank_page:

        writer.add_blank_page(
            width=595,
            height=842,
        )

    buffer = BytesIO()

    writer.write(buffer)

    return buffer.getvalue()


def create_word(text):

    document = Document()

    document.add_heading(
        "Refund Confirmation",
        level=1,
    )

    document.add_paragraph(text)

    buffer = BytesIO()

    document.save(buffer)

    return buffer.getvalue()


def create_excel(currency, amount):

    workbook = Workbook()

    sheet = workbook.active

    sheet.title = "Refund Details"

    sheet.append([
        "Currency",
        "Amount",
    ])

    sheet.append([
        currency,
        amount,
    ])

    buffer = BytesIO()

    workbook.save(buffer)

    workbook.close()

    return buffer.getvalue()


@pytest.fixture
def pdf_upload():

    return UploadedEvidence(
        filename="receipt.pdf",
        file_bytes=create_pdf(
            "Refund USD 150.25"
        ),
        evidence_type=EvidenceType.RECEIPT,
    )


@pytest.fixture
def image_upload():

    return UploadedEvidence(
        filename="receipt.png",
        file_bytes=create_image(),
        allow_ai_vision=True,
    )


# ============================================================
# ASSERTION HELPERS
# ============================================================

def assert_success(
    result,
    content,
    evidence_type=None,
    expected_text=None,
):

    assert result.ready_for_analysis, result.failures

    assert result.successful_uploads == 1

    assert result.failed_uploads == 0

    assert len(result.evidence) == 2

    evidence = result.evidence[1]

    assert evidence.verified is False

    assert evidence.confidence == 0.0

    assert evidence.metadata.extraction_complete is True

    assert evidence.metadata.file_hash == (
        sha256(content).hexdigest()
    )

    assert not result.raw_files_persisted_by_intake

    if evidence_type is not None:

        assert evidence.evidence_type == evidence_type

    if expected_text is not None:

        assert expected_text in evidence.extracted_text

    return evidence


def assert_failure(result, expected_code=None):

    assert result.failed_uploads == 1

    assert result.successful_uploads == 0

    assert not result.ready_for_analysis

    assert len(result.evidence) == 1

    if expected_code is not None:

        assert result.failures[0].error_code == (
            expected_code
        ), result.failures


def process_vision(
    engine,
    extension="png",
    image_format="PNG",
    *,
    authorized=True,
    metadata_changes=None,
    evidence_type=None,
    **changes,
):

    filename = f"receipt.{extension}"

    content = create_image(image_format)

    vision_result = create_vision_result(
        filename,
        content,
        image_format,
        metadata_changes=metadata_changes,
        **changes,
    )

    upload = UploadedEvidence(
        filename=filename,
        file_bytes=content,
        evidence_type=evidence_type,
        allow_ai_vision=authorized,
    )

    with patch.object(
        router,
        "extract_image_document",
        return_value=vision_result,
    ) as mocked:

        result = engine.intake(
            DESCRIPTION,
            [upload],
        )

        if authorized:

            mocked.assert_called_once_with(
                file_bytes=content,
                filename=filename,
            )

        else:

            mocked.assert_not_called()

    return result, content


# ============================================================
# BASIC INTAKE
# ============================================================

def test_user_statement_only(engine):

    result = engine.intake(DESCRIPTION)

    assert result.ready_for_analysis

    assert result.total_uploads == 0

    assert len(result.evidence) == 1

    assert result.evidence[0].source_name == (
        "user_statement"
    )


def test_text_upload(engine, text_upload):

    result = engine.intake(
        DESCRIPTION,
        [text_upload],
    )

    assert_success(
        result,
        text_upload.file_bytes,
        EvidenceType.CHAT_MESSAGE,
        "150.25",
    )


def test_empty_upload_list(engine):

    result = engine.intake(
        DESCRIPTION,
        [],
    )

    assert result.ready_for_analysis

    assert result.total_uploads == 0


def test_single_upload_processing(engine, text_upload):

    evidence = engine.process_upload(text_upload)

    assert evidence.metadata.extraction_complete

    assert evidence.verified is False


# ============================================================
# DOCUMENT FORMAT ROUTING
# ============================================================

@pytest.mark.parametrize(
    "filename,content,evidence_type",
    TEXT_DOCUMENTS,
)
def test_text_document_routing(
    engine,
    filename,
    content,
    evidence_type,
):

    result = engine.intake(
        DESCRIPTION,
        [
            UploadedEvidence(
                filename=filename,
                file_bytes=content,
            )
        ],
    )

    assert_success(
        result,
        content,
        evidence_type,
        "150.25",
    )


@pytest.mark.parametrize(
    "filename,content_factory,evidence_type",
    [
        (
            "receipt.pdf",
            lambda: create_pdf("Refund USD 150.25"),
            EvidenceType.OTHER,
        ),
        (
            "receipt.docx",
            lambda: create_word("Refund USD 150.25"),
            EvidenceType.OTHER,
        ),
        (
            "receipt.xlsx",
            lambda: create_excel("USD", "150.25"),
            EvidenceType.SPREADSHEET,
        ),
    ],
)
def test_binary_document_routing(
    engine,
    filename,
    content_factory,
    evidence_type,
):

    content = content_factory()

    result = engine.intake(
        DESCRIPTION,
        [
            UploadedEvidence(
                filename=filename,
                file_bytes=content,
            )
        ],
    )

    assert_success(
        result,
        content,
        evidence_type,
        "150.25",
    )


# ============================================================
# MULTILINGUAL TEXT
# ============================================================

@pytest.mark.parametrize(
    "language,text",
    LANGUAGES,
)
@pytest.mark.parametrize(
    "encoding",
    ENCODINGS,
)
def test_multilingual_text(
    engine,
    language,
    text,
    encoding,
):

    content = text.encode(encoding)

    result = engine.intake(
        DESCRIPTION,
        [
            UploadedEvidence(
                filename="receipt.txt",
                file_bytes=content,
            )
        ],
    )

    evidence = assert_success(
        result,
        content,
        expected_text=text,
    )

    assert evidence.extracted_text == text


@pytest.mark.parametrize(
    "language,text",
    LANGUAGES,
)
def test_multilingual_word(
    engine,
    language,
    text,
):

    content = create_word(text)

    result = engine.intake(
        DESCRIPTION,
        [
            UploadedEvidence(
                filename="receipt.docx",
                file_bytes=content,
            )
        ],
    )

    assert_success(
        result,
        content,
        expected_text=text,
    )


# ============================================================
# INTERNATIONAL CURRENCIES
# ============================================================

@pytest.mark.parametrize(
    "currency,amount",
    CURRENCIES,
)
@pytest.mark.parametrize(
    "document_format",
    ["txt", "pdf", "docx", "xlsx"],
)
def test_currency_preservation(
    engine,
    currency,
    amount,
    document_format,
):

    text = f"Refund {currency} {amount}"

    if document_format == "txt":

        content = text.encode("utf-8")

    elif document_format == "pdf":

        content = create_pdf(text)

    elif document_format == "docx":

        content = create_word(text)

    else:

        content = create_excel(
            currency,
            amount,
        )

    result = engine.intake(
        DESCRIPTION,
        [
            UploadedEvidence(
                filename=f"receipt.{document_format}",
                file_bytes=content,
            )
        ],
    )

    evidence = assert_success(
        result,
        content,
        expected_text=amount,
    )

    assert currency in evidence.extracted_text


# ============================================================
# AUTHORIZED VISION
# ============================================================

@pytest.mark.parametrize(
    "extension,image_format",
    IMAGE_FORMATS,
)
def test_authorized_vision(
    engine,
    extension,
    image_format,
):

    result, content = process_vision(
        engine,
        extension,
        image_format,
    )

    evidence = assert_success(
        result,
        content,
        EvidenceType.SCREENSHOT,
        "Refund pending USD 150.25",
    )

    assert evidence.metadata.extraction_method == (
        ExtractionMethod.AI_VISION
    )

    assert evidence.metadata.extraction_model == (
        "mock-vision-model"
    )


@pytest.mark.parametrize(
    "extension,image_format",
    IMAGE_FORMATS,
)
def test_unauthorized_vision(
    engine,
    extension,
    image_format,
):

    result, _ = process_vision(
        engine,
        extension,
        image_format,
        authorized=False,
    )

    assert_failure(
        result,
        "AI_VISION_NOT_AUTHORIZED",
    )


@pytest.mark.parametrize(
    "value",
    ["true", "false", "yes", 1, 0, None],
)
def test_strict_authorization(value):

    with pytest.raises(ValidationError):

        UploadedEvidence(
            filename="receipt.png",
            file_bytes=create_image(),
            allow_ai_vision=value,
        )


def test_default_authorization():

    upload = UploadedEvidence(
        filename="receipt.png",
        file_bytes=create_image(),
    )

    assert upload.allow_ai_vision is False


@pytest.mark.parametrize(
    "confidence",
    [0.85, 0.90, 0.95, 0.99, 1.0],
)
def test_accepted_vision_confidence(
    engine,
    confidence,
):

    result, content = process_vision(
        engine,
        confidence=confidence,
    )

    assert_success(result, content)


@pytest.mark.parametrize(
    "confidence",
    [0.0, 0.25, 0.50, 0.80, 0.8499],
)
def test_low_vision_confidence(
    engine,
    confidence,
):

    result, _ = process_vision(
        engine,
        confidence=confidence,
    )

    assert_failure(
        result,
        "DOCUMENT_INCOMPLETE",
    )


@pytest.mark.parametrize(
    "changes",
    [
        {"usable": False},
        {"unreadable_sections": ["Amount"]},
        {"uncertainties": ["Currency unclear"]},
        {"visible_text": "Refund\u200bpending"},
        {"visible_text": "Refund\x7fpending"},
    ],
)
def test_incomplete_vision(engine, changes):

    result, _ = process_vision(
        engine,
        **changes,
    )

    assert_failure(
        result,
        "DOCUMENT_INCOMPLETE",
    )


@pytest.mark.parametrize(
    "text",
    ["", " ", "\n", "\t", "\n\t"],
)
def test_empty_vision_output(engine, text):

    result, _ = process_vision(
        engine,
        visible_text=text,
    )

    assert_failure(
        result,
        "VISION_NO_READABLE_CONTENT",
    )


@pytest.mark.parametrize(
    "changes",
    [
        {"filename": "different.png"},
        {"original_hash": "0" * 64},
        {"original_size_bytes": 1},
    ],
)
def test_vision_metadata_integrity(
    engine,
    changes,
):

    result, _ = process_vision(
        engine,
        metadata_changes=changes,
    )

    assert_failure(
        result,
        "DOCUMENT_INTEGRITY_FAILED",
    )

    assert result.failures[0].recoverable is False


@pytest.mark.parametrize(
    "language,text",
    LANGUAGES,
)
def test_multilingual_vision(
    engine,
    language,
    text,
):

    result, content = process_vision(
        engine,
        visible_text=text,
    )

    evidence = assert_success(
        result,
        content,
        expected_text=text,
    )

    assert evidence.extracted_text == text


@pytest.mark.parametrize(
    "currency,amount",
    CURRENCIES,
)
def test_vision_currency(
    engine,
    currency,
    amount,
):

    text = f"Refund {currency} {amount}"

    result, content = process_vision(
        engine,
        visible_text=text,
    )

    assert_success(
        result,
        content,
        expected_text=text,
    )


def test_maximum_vision_text(engine):

    text = "A" * 40000

    result, content = process_vision(
        engine,
        visible_text=text,
    )

    evidence = assert_success(
        result,
        content,
    )

    assert evidence.extracted_text == text


def test_explicit_vision_evidence_type(engine):

    result, content = process_vision(
        engine,
        evidence_type=EvidenceType.RECEIPT,
    )

    assert_success(
        result,
        content,
        EvidenceType.RECEIPT,
    )


# ============================================================
# FILE VALIDATION
# ============================================================

@pytest.mark.parametrize(
    "filename",
    [
        "receipt.exe",
        "receipt.zip",
        "receipt.rar",
        "receipt.doc",
        "receipt.xls",
        "receipt.gif",
        "receipt.bmp",
        "receipt.tiff",
        "receipt.svg",
        "receipt.pptx",
        "receipt.js",
        "receipt.py",
    ],
)
def test_unsupported_formats(filename):

    upload = UploadedEvidence(
        filename=filename,
        file_bytes=b"sample",
    )

    with pytest.raises(UnsupportedEvidenceError):

        validate_upload(upload)


def test_empty_file():

    upload = UploadedEvidence(
        filename="empty.txt",
        file_bytes=b"",
    )

    with pytest.raises(IntakeValidationError):

        validate_upload(upload)


@pytest.mark.parametrize(
    "filename,extension",
    [
        ("RECEIPT.PDF", ".pdf"),
        ("RECEIPT.TXT", ".txt"),
        ("RECEIPT.DOCX", ".docx"),
        ("RECEIPT.XLSX", ".xlsx"),
        ("RECEIPT.JSON", ".json"),
        ("RECEIPT.XML", ".xml"),
        ("RECEIPT.PNG", ".png"),
        ("RECEIPT.WEBP", ".webp"),
    ],
)
def test_uppercase_extensions(
    filename,
    extension,
):

    upload = UploadedEvidence(
        filename=filename,
        file_bytes=b"sample",
    )

    actual_filename, actual_extension = (
        validate_upload(upload)
    )

    assert actual_filename == filename

    assert actual_extension == extension


@pytest.mark.parametrize(
    "filename",
    [
        "../../receipt.pdf",
        "folder/receipt.pdf",
        "C:\\Users\\admin\\receipt.pdf",
    ],
)
def test_filename_normalization(filename):

    upload = UploadedEvidence(
        filename=filename,
        file_bytes=b"sample",
    )

    actual_filename, extension = (
        validate_upload(upload)
    )

    assert actual_filename == "receipt.pdf"

    assert extension == ".pdf"


# ============================================================
# RESOURCE LIMITS
# ============================================================

def test_individual_file_limit(monkeypatch):

    monkeypatch.setattr(
        intake,
        "MAX_FILE_SIZE_BYTES",
        10,
    )

    upload = UploadedEvidence(
        filename="receipt.txt",
        file_bytes=b"A" * 11,
    )

    with pytest.raises(IntakeLimitError):

        validate_upload(upload)


def test_exact_individual_file_limit(monkeypatch):

    monkeypatch.setattr(
        intake,
        "MAX_FILE_SIZE_BYTES",
        10,
    )

    upload = UploadedEvidence(
        filename="receipt.txt",
        file_bytes=b"A" * 10,
    )

    assert validate_upload(upload) == (
        "receipt.txt",
        ".txt",
    )


def test_maximum_upload_count(text_upload):

    uploads = [
        text_upload
        for _ in range(MAX_UPLOAD_FILES + 1)
    ]

    with pytest.raises(IntakeLimitError):

        validate_batch(uploads)


def test_exact_maximum_upload_count(text_upload):

    validate_batch(
        [text_upload] * MAX_UPLOAD_FILES
    )


def test_combined_upload_limit(monkeypatch):

    monkeypatch.setattr(
        intake,
        "MAX_TOTAL_UPLOAD_BYTES",
        10,
    )

    uploads = [
        UploadedEvidence(
            filename="first.txt",
            file_bytes=b"A" * 6,
        ),
        UploadedEvidence(
            filename="second.txt",
            file_bytes=b"B" * 6,
        ),
    ]

    with pytest.raises(IntakeLimitError):

        validate_batch(uploads)


def test_exact_combined_upload_limit(monkeypatch):

    monkeypatch.setattr(
        intake,
        "MAX_TOTAL_UPLOAD_BYTES",
        10,
    )

    uploads = [
        UploadedEvidence(
            filename="first.txt",
            file_bytes=b"A" * 5,
        ),
        UploadedEvidence(
            filename="second.txt",
            file_bytes=b"B" * 5,
        ),
    ]

    validate_batch(uploads)


@pytest.mark.parametrize(
    "value",
    ["invalid", {}, (), 123, None],
)
def test_invalid_batch_type(value):

    with pytest.raises(IntakeValidationError):

        validate_batch(value)


@pytest.mark.parametrize(
    "value",
    ["invalid", {}, 123, None],
)
def test_invalid_upload_object(value):

    with pytest.raises(IntakeValidationError):

        validate_batch([value])


# ============================================================
# SECURITY REJECTION
# ============================================================

@pytest.mark.parametrize(
    "filename,content",
    [
        ("receipt.exe", b"invalid"),
        ("receipt.txt", b""),
        ("receipt.txt", b"   "),
        ("receipt.txt", b"invalid\x00text"),
        ("receipt.txt", b"\xff\xfe\xfa"),
        ("receipt.pdf", b"invalid"),
        ("receipt.docx", b"invalid"),
        ("receipt.xlsx", b"invalid"),
        ("receipt.json", b'{"invalid":}'),
        ("receipt.xml", b"<!DOCTYPE root><root/>"),
        (
            "receipt.html",
            b'<a href="javascript:alert(1)">Refund</a>',
        ),
        (
            "receipt.html",
            b'<a href="file:///private.txt">Refund</a>',
        ),
        (
            "receipt.xml",
            b'<root href="file:///private.txt"/>',
        ),
    ],
)
def test_invalid_document(
    engine,
    filename,
    content,
):

    result = engine.intake(
        DESCRIPTION,
        [
            UploadedEvidence(
                filename=filename,
                file_bytes=content,
            )
        ],
    )

    assert_failure(result)


@pytest.mark.parametrize(
    "extension,image_format",
    IMAGE_FORMATS,
)
def test_invalid_image_blocked(
    engine,
    extension,
    image_format,
):

    upload = UploadedEvidence(
        filename=f"receipt.{extension}",
        file_bytes=b"invalid image",
        allow_ai_vision=True,
    )

    with patch.object(
        router,
        "extract_image_document",
    ) as mocked:

        result = engine.intake(
            DESCRIPTION,
            [upload],
        )

        mocked.assert_not_called()

    assert_failure(result)


# ============================================================
# INCOMPLETE DOCUMENT REJECTION
# ============================================================

@pytest.mark.parametrize(
    "text",
    [
        "Refund\u200bpending",
        "Refund\u200epending",
        "Refund\u202epending",
        "Refund\x7fpending",
    ],
)
def test_incomplete_text(engine, text):

    result = engine.intake(
        DESCRIPTION,
        [
            UploadedEvidence(
                filename="receipt.txt",
                file_bytes=text.encode("utf-8"),
            )
        ],
    )

    assert_failure(
        result,
        "DOCUMENT_INCOMPLETE",
    )


def test_truncated_document(engine):

    result = engine.intake(
        DESCRIPTION,
        [
            UploadedEvidence(
                filename="receipt.txt",
                file_bytes=b"A" * 50001,
            )
        ],
    )

    assert_failure(
        result,
        "DOCUMENT_TRUNCATED",
    )


@pytest.mark.parametrize(
    "content_factory, expected_error",
    [
        (
            lambda: create_pdf(),
            "DOCUMENT_NOT_ELIGIBLE",
        ),
        (
            lambda: create_pdf(
                "Refund USD 150.25",
                blank_page=True,
            ),
            "DOCUMENT_INCOMPLETE",
        ),
    ],
)
def test_blank_pdf_requires_review(
    engine,
    content_factory,
    expected_error,
):

    result = engine.intake(
        DESCRIPTION,
        [
            UploadedEvidence(
                filename="receipt.pdf",
                file_bytes=content_factory(),
            )
        ],
    )

    assert_failure(
        result,
        expected_error,
    )


# ============================================================
# TEXT COMPATIBILITY FUNCTION
# ============================================================

@pytest.mark.parametrize(
    "encoding",
    ENCODINGS,
)
def test_extract_text_evidence(encoding):

    text = "Refund amount: \u20b92000"

    evidence = extract_text_evidence(
        text.encode(encoding),
        "refund.txt",
    )

    assert evidence.extracted_text == text


@pytest.mark.parametrize(
    "content",
    [
        b"\xff\xfe\xfa",
        b"invalid\x00text",
        b"   \n\t ",
    ],
)
def test_invalid_text_compatibility(content):

    with pytest.raises(
        (IntakeValidationError, IntakeDocumentError)
    ):

        extract_text_evidence(
            content,
            "invalid.txt",
        )


def test_text_function_wrong_extension():

    with pytest.raises(UnsupportedEvidenceError):

        extract_text_evidence(
            b"Refund pending",
            "receipt.pdf",
        )


# ============================================================
# FILE FINGERPRINTS
# ============================================================

def test_consistent_fingerprint():

    first = generate_file_fingerprint(
        b"sample evidence"
    )

    second = generate_file_fingerprint(
        b"sample evidence"
    )

    assert first == second

    assert len(first) == 64

    assert first == sha256(
        b"sample evidence"
    ).hexdigest()


def test_different_fingerprints():

    assert generate_file_fingerprint(
        b"first"
    ) != generate_file_fingerprint(
        b"second"
    )


# ============================================================
# DUPLICATE DETECTION
# ============================================================

def test_duplicate_text(engine, text_upload):

    result = engine.intake(
        DESCRIPTION,
        [text_upload, text_upload],
    )

    assert result.total_uploads == 2

    assert result.successful_uploads == 1

    assert result.duplicate_uploads == 1

    assert len(result.evidence) == 2


def test_duplicate_different_filename(
    engine,
    text_upload,
):

    second = UploadedEvidence(
        filename="copy.txt",
        file_bytes=text_upload.file_bytes,
    )

    result = engine.intake(
        DESCRIPTION,
        [text_upload, second],
    )

    assert result.successful_uploads == 1

    assert result.duplicate_uploads == 1


def test_duplicate_html_alias(engine):

    content = (
        b"<html><body>Refund USD 150.25</body></html>"
    )

    result = engine.intake(
        DESCRIPTION,
        [
            UploadedEvidence(
                filename="receipt.html",
                file_bytes=content,
            ),
            UploadedEvidence(
                filename="receipt.htm",
                file_bytes=content,
            ),
        ],
    )

    assert result.successful_uploads == 1

    assert result.duplicate_uploads == 1


def test_duplicate_image(
    engine,
    image_upload,
):

    vision_result = create_vision_result(
        image_upload.filename,
        image_upload.file_bytes,
    )

    with patch.object(
        router,
        "extract_image_document",
        return_value=vision_result,
    ) as mocked:

        result = engine.intake(
            DESCRIPTION,
            [image_upload, image_upload],
        )

        mocked.assert_called_once()

    assert result.ready_for_analysis

    assert result.successful_uploads == 1

    assert result.duplicate_uploads == 1


@pytest.mark.parametrize(
    "authorized_first",
    [True, False],
)
def test_duplicate_authorization_protection(
    engine,
    image_upload,
    authorized_first,
):

    unauthorized = UploadedEvidence(
        filename=image_upload.filename,
        file_bytes=image_upload.file_bytes,
        allow_ai_vision=False,
    )

    uploads = (
        [image_upload, unauthorized]
        if authorized_first
        else [unauthorized, image_upload]
    )

    vision_result = create_vision_result(
        image_upload.filename,
        image_upload.file_bytes,
    )

    with patch.object(
        router,
        "extract_image_document",
        return_value=vision_result,
    ) as mocked:

        result = engine.intake(
            DESCRIPTION,
            uploads,
        )

        mocked.assert_called_once()

    assert result.successful_uploads == 1

    assert result.failed_uploads == 1

    assert result.duplicate_uploads == 0

    assert not result.ready_for_analysis

    assert result.failures[0].error_code == (
        "AI_VISION_NOT_AUTHORIZED"
    )


# ============================================================
# PROVIDER AND EXTRACTION FAILURES
# ============================================================

def test_pdf_extraction_failure(
    engine,
    pdf_upload,
):

    with patch.object(
        router,
        "extract_unified_pdf_document",
        side_effect=RuntimeError(
            "PRIVATE_PDF_ERROR"
        ),
    ):

        result = engine.intake(
            DESCRIPTION,
            [pdf_upload],
        )

    assert_failure(
        result,
        "DOCUMENT_PROCESSING_FAILED",
    )

    assert "PRIVATE_PDF_ERROR" not in (
        result.model_dump_json()
    )


def test_vision_provider_failure(
    engine,
    image_upload,
):

    with patch.object(
        router,
        "extract_image_document",
        side_effect=RuntimeError(
            "PRIVATE_PROVIDER_ERROR"
        ),
    ):

        result = engine.intake(
            DESCRIPTION,
            [image_upload],
        )

    assert_failure(
        result,
        "DOCUMENT_PROCESSING_FAILED",
    )

    assert result.failures[0].recoverable

    assert "PRIVATE_PROVIDER_ERROR" not in (
        result.model_dump_json()
    )


def test_unexpected_intake_error(
    engine,
    text_upload,
):

    with patch.object(
        intake,
        "route_document",
        side_effect=RuntimeError(
            "PRIVATE_INTERNAL_SECRET"
        ),
    ):

        result = engine.intake(
            DESCRIPTION,
            [text_upload],
        )

    assert_failure(
        result,
        "EVIDENCE_PROCESSING_FAILED",
    )

    assert "PRIVATE_INTERNAL_SECRET" not in (
        result.model_dump_json()
    )


def test_partial_intake_failure(
    engine,
    text_upload,
):

    invalid = UploadedEvidence(
        filename="invalid.exe",
        file_bytes=b"invalid",
    )

    result = engine.intake(
        DESCRIPTION,
        [text_upload, invalid],
    )

    assert result.successful_uploads == 1

    assert result.failed_uploads == 1

    assert len(result.evidence) == 2

    assert not result.ready_for_analysis


# ============================================================
# MIXED DOCUMENT INTEGRATION
# ============================================================

def test_mixed_text_documents(engine):

    uploads = [
        UploadedEvidence(
            filename=filename,
            file_bytes=content,
        )
        for filename, content, _ in TEXT_DOCUMENTS
        if filename != "receipt.htm"
    ]

    result = engine.intake(
        DESCRIPTION,
        uploads,
    )

    assert result.ready_for_analysis

    assert result.successful_uploads == 6

    assert len(result.evidence) == 7


def test_mixed_binary_documents(engine):

    uploads = [
        UploadedEvidence(
            filename="receipt.pdf",
            file_bytes=create_pdf(
                "Refund USD 150.25"
            ),
        ),
        UploadedEvidence(
            filename="confirmation.docx",
            file_bytes=create_word(
                "Refund EUR 125.50"
            ),
        ),
        UploadedEvidence(
            filename="transactions.xlsx",
            file_bytes=create_excel(
                "KWD",
                "12.375",
            ),
        ),
    ]

    result = engine.intake(
        DESCRIPTION,
        uploads,
    )

    assert result.ready_for_analysis

    assert result.successful_uploads == 3

    assert len(result.evidence) == 4


def test_mixed_text_pdf_and_vision(
    engine,
    text_upload,
    pdf_upload,
    image_upload,
):

    vision_result = create_vision_result(
        image_upload.filename,
        image_upload.file_bytes,
    )

    with patch.object(
        router,
        "extract_image_document",
        return_value=vision_result,
    ) as mocked:

        result = engine.intake(
            DESCRIPTION,
            [
                text_upload,
                pdf_upload,
                image_upload,
            ],
        )

        mocked.assert_called_once()

    assert result.ready_for_analysis

    assert result.successful_uploads == 3

    assert result.failed_uploads == 0

    assert len(result.evidence) == 4


# ============================================================
# AGENT STATE PREPARATION
# ============================================================

def test_successful_case_state(
    engine,
    text_upload,
):

    state, result = engine.prepare_case_state(
        DESCRIPTION,
        [text_upload],
    )

    assert state["case_id"] == result.case_id

    assert state["status"] == (
        CaseStatus.CREATED.value
    )

    assert len(state["evidence"]) == 2

    assert state["approval_required"] is True

    assert state["store_user_documents"] is False

    assert state["step_count"] == 0

    metadata = state["evidence"][1]["metadata"]

    assert metadata["extraction_complete"] is True

    assert metadata["file_hash"] == sha256(
        text_upload.file_bytes
    ).hexdigest()


def test_failed_case_state(engine):

    state, result = engine.prepare_case_state(
        DESCRIPTION,
        [
            UploadedEvidence(
                filename="invalid.exe",
                file_bytes=b"invalid",
            )
        ],
    )

    assert not result.ready_for_analysis

    assert state["status"] == (
        CaseStatus.NEEDS_INFORMATION.value
    )

    assert state["next_agent"] is None

    assert len(state["missing_information"]) == 1


def test_custom_case_id(engine):

    state, result = engine.prepare_case_state(
        DESCRIPTION,
        case_id="case_test_001",
    )

    assert state["case_id"] == "case_test_001"

    assert result.case_id == "case_test_001"


# ============================================================
# INTERNATIONAL CASE CONTEXT
# ============================================================

@pytest.mark.parametrize(
    "country,language,locale,timezone",
    [
        ("IN", "ta", "ta-IN", "Asia/Kolkata"),
        ("JP", "ja", "ja-JP", "Asia/Tokyo"),
        ("US", "en", "en-US", "America/New_York"),
        ("GB", "en", "en-GB", "Europe/London"),
        ("DE", "de", "de-DE", "Europe/Berlin"),
        ("FR", "fr", "fr-FR", "Europe/Paris"),
        ("AE", "ar", "ar-AE", "Asia/Dubai"),
        ("SG", "en", "en-SG", "Asia/Singapore"),
        ("AU", "en", "en-AU", "Australia/Sydney"),
        ("CA", "en", "en-CA", "America/Toronto"),
        ("KR", "ko", "ko-KR", "Asia/Seoul"),
        ("BR", "pt", "pt-BR", "America/Sao_Paulo"),
        ("MX", "es", "es-MX", "America/Mexico_City"),
        ("ZA", "en", "en-ZA", "Africa/Johannesburg"),
        ("NZ", "en", "en-NZ", "Pacific/Auckland"),
    ],
)
def test_international_context(
    engine,
    country,
    language,
    locale,
    timezone,
):

    state, result = engine.prepare_case_state(
        DESCRIPTION,
        preferred_response_language=language,
        consumer_country_code=country,
        locale=locale,
        user_timezone=timezone,
    )

    assert result.ready_for_analysis

    context = state["international_context"]

    assert context["consumer_country_code"] == country

    assert context["locale"] == locale

    assert context["timezone"] == timezone

    assert context["jurisdiction_verified"] is False

    assert state["language_context"][
        "preferred_response_language"
    ] == language


def test_no_default_country(engine):

    state, result = engine.prepare_case_state(
        DESCRIPTION
    )

    assert result.ready_for_analysis

    assert state["international_context"][
        "consumer_country_code"
    ] is None


def test_vision_state_metadata(
    engine,
    image_upload,
):

    vision_result = create_vision_result(
        image_upload.filename,
        image_upload.file_bytes,
    )

    with patch.object(
        router,
        "extract_image_document",
        return_value=vision_result,
    ):

        state, result = engine.prepare_case_state(
            DESCRIPTION,
            [image_upload],
        )

    assert result.ready_for_analysis

    evidence = state["evidence"][1]

    metadata = evidence["metadata"]

    assert metadata["extraction_complete"] is True

    assert metadata["extraction_model"] == (
        "mock-vision-model"
    )

    assert metadata["extraction_method"] == (
        ExtractionMethod.AI_VISION.value
    )

    assert evidence["verified"] is False


# ============================================================
# PRIVACY AND MODEL VALIDATION
# ============================================================

def test_raw_file_bytes_excluded(text_upload):

    assert "file_bytes" not in (
        text_upload.model_dump()
    )

    assert "file_bytes" not in (
        text_upload.model_dump_json()
    )

    assert "file_bytes=" not in repr(text_upload)


def test_unknown_upload_field():

    with pytest.raises(ValidationError):

        UploadedEvidence(
            filename="receipt.txt",
            file_bytes=b"sample",
            unauthorized_field=True,
        )


def test_upload_is_frozen(text_upload):

    with pytest.raises(ValidationError):

        text_upload.filename = "modified.txt"


def test_no_raw_file_persistence(
    engine,
    text_upload,
):

    result = engine.intake(
        DESCRIPTION,
        [text_upload],
    )

    assert not result.raw_files_persisted_by_intake


# ============================================================
# EVIDENCE SUMMARY
# ============================================================

def test_evidence_summary(
    engine,
    text_upload,
):

    result = engine.intake(
        DESCRIPTION,
        [text_upload],
    )

    summary = result.evidence_summary

    assert summary["total_evidence"] == 2

    assert summary["verified_evidence"] == 0

    assert summary["unverified_evidence"] == 2

    assert summary["total_characters"] > 0


def test_upload_accounting(
    engine,
    text_upload,
):

    invalid = UploadedEvidence(
        filename="invalid.exe",
        file_bytes=b"invalid",
    )

    result = engine.intake(
        DESCRIPTION,
        [
            text_upload,
            text_upload,
            invalid,
        ],
    )

    assert result.total_uploads == (
        result.successful_uploads
        + result.failed_uploads
        + result.duplicate_uploads
    )


# ============================================================
# PUBLIC FUNCTIONS
# ============================================================

def test_public_intake_function():

    result = process_case_evidence(
        DESCRIPTION
    )

    assert result.ready_for_analysis

    assert len(result.evidence) == 1


def test_public_case_preparation():

    state, result = prepare_case_with_evidence(
        DESCRIPTION
    )

    assert state["case_id"] == result.case_id

    assert result.ready_for_analysis

    assert state["approval_required"]


def test_public_global_context():

    state, result = prepare_case_with_evidence(
        DESCRIPTION,
        preferred_response_language="ja",
        consumer_country_code="JP",
        locale="ja-JP",
        user_timezone="Asia/Tokyo",
    )

    assert result.ready_for_analysis

    assert state["international_context"][
        "consumer_country_code"
    ] == "JP"

    assert state["language_context"][
        "preferred_response_language"
    ] == "ja"


# ============================================================
# CAPABILITIES
# ============================================================

def test_supported_extensions():

    capabilities = (
        get_evidence_intake_capabilities()
    )

    assert capabilities["supported_extension_count"] == 14

    assert set(
        capabilities["supported_extensions"]
    ) == {
        ".pdf",
        ".docx",
        ".xlsx",
        ".csv",
        ".txt",
        ".eml",
        ".html",
        ".htm",
        ".json",
        ".xml",
        ".jpg",
        ".jpeg",
        ".png",
        ".webp",
    }


@pytest.mark.parametrize(
    "capability",
    [
        "universal_document_routing",
        "mandatory_document_validation",
        "ai_vision_requires_authorization",
        "incomplete_evidence_rejection",
        "document_identity_verification",
        "duplicate_upload_detection",
        "international_context_support",
        "multilingual_text_preservation",
        "scanned_pdf_ocr",
        "scanned_pdf_ai_vision",
        "pdf_vision_requires_authorization",
    ],
)
def test_enabled_capabilities(capability):

    assert get_evidence_intake_capabilities()[
        capability
    ] is True


@pytest.mark.parametrize(
    "capability",
    [
        "raw_file_persistence",
        "automatic_document_authentication",
    ],
)
def test_disabled_capabilities(capability):

    assert get_evidence_intake_capabilities()[
        capability
    ] is False


# ============================================================
# COMPLETE INTEGRATION REPORT
# ============================================================

def test_complete_integration(
    engine,
    text_upload,
    pdf_upload,
    image_upload,
):

    vision_result = create_vision_result(
        image_upload.filename,
        image_upload.file_bytes,
    )

    with patch.object(
        router,
        "extract_image_document",
        return_value=vision_result,
    ) as mocked:

        state, result = engine.prepare_case_state(
            DESCRIPTION,
            [
                text_upload,
                pdf_upload,
                image_upload,
                image_upload,
            ],
            preferred_response_language="en",
            consumer_country_code="GB",
            locale="en-GB",
            user_timezone="Europe/London",
        )

        mocked.assert_called_once()

    assert result.total_uploads == 4

    assert result.successful_uploads == 3

    assert result.duplicate_uploads == 1

    assert result.failed_uploads == 0

    assert len(result.evidence) == 4

    assert result.ready_for_analysis

    assert state["case_id"] == result.case_id

    assert state["approval_required"] is True

    assert state["store_user_documents"] is False

    assert not result.raw_files_persisted_by_intake

    for evidence in state["evidence"][1:]:

        assert evidence["metadata"][
            "extraction_complete"
        ] is True

        assert evidence["metadata"]["file_hash"]

        assert evidence["verified"] is False

@pytest.mark.parametrize("authorized", [False, True])
def test_scanned_pdf_intake_authorization(
    engine,
    authorized,
):
    from test_pdf_renderer import create_scanned_pdf
    from test_scanned_pdf_extractor import mock_vision_response

    content = create_scanned_pdf()

    upload = UploadedEvidence(
        filename="scanned_receipt.pdf",
        file_bytes=content,
        allow_ai_vision=authorized,
    )

    with patch(
        "backend.services.scanned_pdf_extractor.extract_image_document",
        side_effect=mock_vision_response,
    ) as mocked:

        result = engine.intake(
            DESCRIPTION,
            [upload],
        )

    if authorized:
        mocked.assert_called_once()

        assert result.successful_uploads == 1
        assert result.failed_uploads == 0
        assert result.ready_for_analysis
        assert len(result.evidence) == 2

        evidence = result.evidence[-1]

        assert evidence.extracted_text.strip()
        assert evidence.metadata.extraction_complete is True
        assert evidence.verified is False

    else:
        mocked.assert_not_called()

        assert_failure(
            result,
            "DOCUMENT_REQUIRES_OCR",
        )
