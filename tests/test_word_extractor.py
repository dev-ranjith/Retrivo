
import io
import hashlib

import pytest

from docx import Document
from docx.oxml import OxmlElement
from PIL import Image

from backend.agents.state import (
    EvidenceType,
    ExtractionMethod,
)

from backend.models.document import (
    DocumentFormat,
    DocumentStatus,
    ContentType,
    UniversalDocument,
)

from backend.services.document_validator import (
    DocumentValidationError,
    DocumentSignatureError,
    UnsupportedDocumentError,
)

from backend.services.word_extractor import (
    WordContentError,
    extract_word_document,
    extract_word_evidence,
)

import backend.services.word_extractor as extractor


# ============================================================
# DOCUMENT HELPERS
# ============================================================

def document_to_bytes(document):

    buffer = io.BytesIO()

    document.save(buffer)

    return buffer.getvalue()


def create_text_document(text):

    document = Document()

    document.add_paragraph(text)

    return document_to_bytes(document)


def create_image():

    buffer = io.BytesIO()

    Image.new(
        "RGB",
        (100, 100),
        "white",
    ).save(
        buffer,
        format="PNG",
    )

    buffer.seek(0)

    return buffer


@pytest.fixture
def sample_document():

    document = Document()

    document.add_heading(
        "International Refund Request",
        level=1,
    )

    document.add_paragraph(
        "Merchant: Global Sample Store"
    )

    document.add_paragraph(
        "Payment: EUR 150"
    )

    document.add_paragraph(
        "Refund received: EUR 50"
    )

    return document_to_bytes(document)


# ============================================================
# BASIC WORD EXTRACTION
# ============================================================

def test_valid_word_document(sample_document):

    result = extract_word_document(
        "refund.docx",
        sample_document,
    )

    assert result.status == DocumentStatus.COMPLETED

    assert result.document_format == DocumentFormat.DOCX

    assert result.ready_for_analysis

    assert result.failure is None

    assert not result.truncated


def test_paragraph_extraction(sample_document):

    result = extract_word_document(
        "refund.docx",
        sample_document,
    )

    assert "Payment: EUR 150" in result.extracted_text

    assert "Refund received: EUR 50" in result.extracted_text


def test_heading_extraction(sample_document):

    result = extract_word_document(
        "refund.docx",
        sample_document,
    )

    headings = [
        block.text
        for block in result.content_blocks
        if block.content_type == ContentType.HEADING
    ]

    assert headings == [
        "International Refund Request"
    ]


def test_paragraph_order():

    document = Document()

    document.add_paragraph("First")
    document.add_paragraph("Second")
    document.add_paragraph("Third")

    result = extract_word_document(
        "ordered.docx",
        document_to_bytes(document),
    )

    assert [
        block.text
        for block in result.content_blocks
    ] == [
        "First",
        "Second",
        "Third",
    ]


def test_empty_paragraphs_ignored():

    document = Document()

    document.add_paragraph("")
    document.add_paragraph("   ")
    document.add_paragraph("Refund pending")

    result = extract_word_document(
        "refund.docx",
        document_to_bytes(document),
    )

    assert result.block_count == 1

    assert result.extracted_text == "Refund pending"


def test_tabs_and_line_breaks():

    document = Document()

    paragraph = document.add_paragraph()

    run = paragraph.add_run("Currency")

    run.add_tab()

    run.add_text("USD")

    run.add_break()

    run.add_text("Amount: 100")

    result = extract_word_document(
        "formatted.docx",
        document_to_bytes(document),
    )

    assert result.extracted_text == (
        "Currency\tUSD\nAmount: 100"
    )


# ============================================================
# INTERNATIONAL LANGUAGE SUPPORT
# ============================================================

@pytest.mark.parametrize(
    "text",
    [
        "Refund pending",
        "\u0baa\u0ba3\u0bae\u0bcd",
        "\u0927\u0928\u0935\u093e\u092a\u0938\u0940",
        "\u8fd4\u91d1\u5f85\u3061",
        "\u9000\u6b3e\u5904\u7406\u4e2d",
        "\u0627\u0633\u062a\u0631\u062f\u0627\u062f",
        "Remboursement en attente",
        "R\u00fcckerstattung ausstehend",
        "Reembolso pendiente",
        "\u0412\u043e\u0437\u0432\u0440\u0430\u0442",
        "\ud658\ubd88 \ub300\uae30",
        "\u0e04\u0e37\u0e19\u0e40\u0e07\u0e34\u0e19",
    ],
    ids=[
        "English",
        "Tamil",
        "Hindi",
        "Japanese",
        "Chinese",
        "Arabic",
        "French",
        "German",
        "Spanish",
        "Russian",
        "Korean",
        "Thai",
    ],
)
def test_multilingual_extraction(text):

    result = extract_word_document(
        "international.docx",
        create_text_document(text),
    )

    assert result.ready_for_analysis

    assert result.extracted_text == text


# ============================================================
# INTERNATIONAL CURRENCY PRESERVATION
# ============================================================

@pytest.mark.parametrize(
    "amount",
    [
        "INR 1500.00",
        "USD 100.50",
        "EUR 150,25",
        "GBP 75.99",
        "JPY 15000",
        "KWD 12.345",
        "AED 250.00",
        "CHF 100.00",
        "SGD 50.00",
        "BRL 200,50",
    ],
)
def test_currency_preservation(amount):

    result = extract_word_document(
        "payment.docx",
        create_text_document(amount),
    )

    assert result.extracted_text == amount

    assert result.ready_for_analysis


@pytest.mark.parametrize(
    "date",
    [
        "09/12/2026",
        "12/09/2026",
        "2026-12-09",
        "December 9, 2026",
    ],
)
def test_original_date_preservation(date):

    result = extract_word_document(
        "transaction.docx",
        create_text_document(date),
    )

    assert result.extracted_text == date


# ============================================================
# STRUCTURED TABLE EXTRACTION
# ============================================================

def test_basic_table_extraction():

    document = Document()

    table = document.add_table(
        rows=3,
        cols=2,
    )

    values = [
        ["Currency", "Amount"],
        ["EUR", "150"],
        ["JPY", "15000"],
    ]

    for row_index, row in enumerate(values):

        for column_index, value in enumerate(row):

            table.cell(
                row_index,
                column_index,
            ).text = value

    result = extract_word_document(
        "transactions.docx",
        document_to_bytes(document),
    )

    assert result.ready_for_analysis

    assert result.table_count == 1

    assert result.tables[0].rows == values

    assert result.tables[0].headers == []

    assert result.tables[0].column_count == 2


def test_explicit_table_header():

    document = Document()

    table = document.add_table(
        rows=2,
        cols=2,
    )

    table.cell(0, 0).text = "Currency"
    table.cell(0, 1).text = "Amount"

    table.cell(1, 0).text = "USD"
    table.cell(1, 1).text = "100"

    row_properties = (
        table.rows[0]._tr.get_or_add_trPr()
    )

    row_properties.append(
        OxmlElement("w:tblHeader")
    )

    result = extract_word_document(
        "headers.docx",
        document_to_bytes(document),
    )

    assert result.tables[0].headers == [
        "Currency",
        "Amount",
    ]

    assert result.tables[0].rows == [
        ["USD", "100"]
    ]


def test_empty_table_cells_preserved():

    document = Document()

    table = document.add_table(
        rows=1,
        cols=3,
    )

    table.cell(0, 0).text = "USD"
    table.cell(0, 1).text = ""
    table.cell(0, 2).text = "100"

    result = extract_word_document(
        "empty_cells.docx",
        document_to_bytes(document),
    )

    assert result.tables[0].rows == [
        ["USD", "", "100"]
    ]


def test_multiple_tables():

    document = Document()

    for value in ["USD 100", "EUR 200"]:

        table = document.add_table(
            rows=1,
            cols=1,
        )

        table.cell(0, 0).text = value

    result = extract_word_document(
        "multiple_tables.docx",
        document_to_bytes(document),
    )

    assert result.table_count == 2

    assert result.tables[0].rows == [
        ["USD 100"]
    ]

    assert result.tables[1].rows == [
        ["EUR 200"]
    ]


def test_paragraph_and_table_order():

    document = Document()

    document.add_paragraph("Before table")

    table = document.add_table(
        rows=1,
        cols=1,
    )

    table.cell(0, 0).text = "USD 100"

    document.add_paragraph("After table")

    result = extract_word_document(
        "ordered.docx",
        document_to_bytes(document),
    )

    assert [
        block.content_type
        for block in result.content_blocks
    ] == [
        ContentType.PARAGRAPH,
        ContentType.TABLE,
        ContentType.PARAGRAPH,
    ]


def test_multiline_table_cell():

    document = Document()

    table = document.add_table(
        rows=1,
        cols=1,
    )

    cell = table.cell(0, 0)

    cell.text = "Payment: USD 100"

    cell.add_paragraph(
        "Refund: USD 50"
    )

    result = extract_word_document(
        "multiline.docx",
        document_to_bytes(document),
    )

    assert result.tables[0].rows == [
        ["Payment: USD 100\nRefund: USD 50"]
    ]


# ============================================================
# HEADER AND FOOTER EXTRACTION
# ============================================================

def test_header_extraction():

    document = Document()

    document.add_paragraph("Refund request")

    document.sections[0].header.paragraphs[0].text = (
        "GLOBAL SAMPLE STORE"
    )

    result = extract_word_document(
        "header.docx",
        document_to_bytes(document),
    )

    assert "GLOBAL SAMPLE STORE" in result.extracted_text

    assert any(
        block.source.section_name.startswith("header")
        for block in result.content_blocks
    )


def test_footer_extraction():

    document = Document()

    document.add_paragraph("Refund request")

    document.sections[0].footer.paragraphs[0].text = (
        "Reference: TEST-001"
    )

    result = extract_word_document(
        "footer.docx",
        document_to_bytes(document),
    )

    assert "Reference: TEST-001" in result.extracted_text

    assert any(
        block.source.section_name.startswith("footer")
        for block in result.content_blocks
    )


# ============================================================
# SOURCE TRACKING AND METADATA
# ============================================================

def test_source_tracking(sample_document):

    result = extract_word_document(
        "refund.docx",
        sample_document,
    )

    for block in result.content_blocks:

        assert block.source.source_path == (
            "word/document.xml"
        )

        assert block.source.section_name == (
            "document_body"
        )

        assert block.source.paragraph_number >= 1


def test_paragraph_source_numbers(sample_document):

    result = extract_word_document(
        "refund.docx",
        sample_document,
    )

    assert [
        block.source.paragraph_number
        for block in result.content_blocks
    ] == [1, 2, 3, 4]


def test_document_metadata(sample_document):

    result = extract_word_document(
        "refund.docx",
        sample_document,
    )

    assert result.metadata.original_filename == (
        "refund.docx"
    )

    assert result.metadata.file_extension == ".docx"

    assert result.metadata.extraction_complete is True

    assert result.metadata.extraction_method == (
        ExtractionMethod.DOCUMENT_PARSER
    )


def test_document_hash(sample_document):

    result = extract_word_document(
        "refund.docx",
        sample_document,
    )

    expected_hash = hashlib.sha256(
        sample_document
    ).hexdigest()

    assert result.file_hash == expected_hash

    assert result.metadata.file_hash == expected_hash


def test_file_size(sample_document):

    result = extract_word_document(
        "refund.docx",
        sample_document,
    )

    assert result.file_size_bytes == len(
        sample_document
    )


def test_processing_time(sample_document):

    result = extract_word_document(
        "refund.docx",
        sample_document,
    )

    assert result.processing_time_seconds >= 0


# ============================================================
# COMPLEX DOCUMENT DETECTION
# ============================================================

def test_embedded_image_detection():

    document = Document()

    document.add_paragraph("Receipt evidence")

    document.add_picture(
        create_image()
    )

    result = extract_word_document(
        "image.docx",
        document_to_bytes(document),
    )

    assert result.status == DocumentStatus.PARTIAL

    assert not result.ready_for_analysis

    assert any(
        warning.code == "EMBEDDED_VISUAL_CONTENT"
        for warning in result.warnings
    )


def test_image_only_document():

    document = Document()

    document.add_picture(
        create_image()
    )

    result = extract_word_document(
        "image_only.docx",
        document_to_bytes(document),
    )

    assert result.status == DocumentStatus.PARTIAL

    assert not result.ready_for_analysis


def test_merged_table_cells():

    document = Document()

    table = document.add_table(
        rows=2,
        cols=2,
    )

    merged = table.cell(0, 0).merge(
        table.cell(0, 1)
    )

    merged.text = "Transaction summary"

    result = extract_word_document(
        "merged.docx",
        document_to_bytes(document),
    )

    assert result.status == DocumentStatus.PARTIAL

    assert any(
        warning.code == "MERGED_TABLE_CELLS"
        for warning in result.warnings
    )


def test_nested_table_detection():

    document = Document()

    table = document.add_table(
        rows=1,
        cols=1,
    )

    nested = table.cell(0, 0).add_table(
        rows=1,
        cols=1,
    )

    nested.cell(0, 0).text = "USD 100"

    result = extract_word_document(
        "nested.docx",
        document_to_bytes(document),
    )

    assert result.status == DocumentStatus.PARTIAL

    assert any(
        warning.code == "NESTED_TABLE_DETECTED"
        for warning in result.warnings
    )


def test_hidden_text_detection():

    document = Document()

    paragraph = document.add_paragraph()

    paragraph.add_run(
        "Visible payment"
    )

    hidden = paragraph.add_run(
        "Hidden text"
    )

    hidden.font.hidden = True

    result = extract_word_document(
        "hidden.docx",
        document_to_bytes(document),
    )

    assert result.status == DocumentStatus.PARTIAL

    assert not result.ready_for_analysis

    assert any(
        warning.code == "HIDDEN_TEXT_DETECTED"
        for warning in result.warnings
    )


def test_tracked_change_detection():

    document = Document()

    paragraph = document.add_paragraph(
        "Refund request"
    )

    insertion = OxmlElement("w:ins")

    paragraph._p.append(insertion)

    result = extract_word_document(
        "tracked.docx",
        document_to_bytes(document),
    )

    assert result.status == DocumentStatus.PARTIAL

    assert any(
        warning.code == "TRACKED_CHANGES"
        for warning in result.warnings
    )


def test_dynamic_field_detection():

    document = Document()

    paragraph = document.add_paragraph(
        "Page number"
    )

    run = paragraph.add_run()

    run._r.append(
        OxmlElement("w:fldChar")
    )

    result = extract_word_document(
        "field.docx",
        document_to_bytes(document),
    )

    assert result.status == DocumentStatus.PARTIAL

    assert any(
        warning.code == "DYNAMIC_FIELD_DETECTED"
        for warning in result.warnings
    )


# ============================================================
# EXTRACTION LIMITS
# ============================================================

def test_character_limit(monkeypatch):

    monkeypatch.setattr(
        extractor,
        "MAX_EXTRACTED_CHARACTERS",
        100,
    )

    result = extract_word_document(
        "large.docx",
        create_text_document("A" * 200),
    )

    assert result.truncated

    assert result.status == DocumentStatus.PARTIAL

    assert len(result.extracted_text) <= 100

    assert not result.ready_for_analysis


def test_content_block_limit(monkeypatch):

    monkeypatch.setattr(
        extractor,
        "MAX_CONTENT_BLOCKS",
        2,
    )

    document = Document()

    for index in range(5):

        document.add_paragraph(
            f"Paragraph {index}"
        )

    result = extract_word_document(
        "blocks.docx",
        document_to_bytes(document),
    )

    assert result.block_count == 2

    assert result.truncated

    assert not result.ready_for_analysis


def test_table_count_limit(monkeypatch):

    monkeypatch.setattr(
        extractor,
        "MAX_TABLES",
        1,
    )

    document = Document()

    for index in range(3):

        table = document.add_table(
            rows=1,
            cols=1,
        )

        table.cell(0, 0).text = (
            f"Table {index}"
        )

    result = extract_word_document(
        "tables.docx",
        document_to_bytes(document),
    )

    assert result.table_count == 1

    assert result.truncated

    assert not result.ready_for_analysis


def test_table_row_limit(monkeypatch):

    monkeypatch.setattr(
        extractor,
        "MAX_TABLE_ROWS",
        2,
    )

    document = Document()

    table = document.add_table(
        rows=5,
        cols=2,
    )

    for row in table.rows:

        row.cells[0].text = "USD"
        row.cells[1].text = "100"

    result = extract_word_document(
        "rows.docx",
        document_to_bytes(document),
    )

    assert result.truncated

    assert result.table_count == 1

    assert result.tables[0].row_count <= 2

    assert not result.ready_for_analysis


def test_table_column_limit(monkeypatch):

    monkeypatch.setattr(
        extractor,
        "MAX_TABLE_COLUMNS",
        2,
    )

    document = Document()

    table = document.add_table(
        rows=1,
        cols=4,
    )

    table.cell(0, 0).text = "USD"

    result = extract_word_document(
        "columns.docx",
        document_to_bytes(document),
    )

    assert result.truncated

    assert not result.ready_for_analysis


# ============================================================
# EMPTY AND INVALID DOCUMENTS
# ============================================================

def test_empty_word_document():

    result = extract_word_document(
        "empty.docx",
        document_to_bytes(Document()),
    )

    assert result.status == DocumentStatus.FAILED

    assert not result.ready_for_analysis

    assert result.failure is not None

    assert result.failure.error_code == (
        "NO_READABLE_WORD_CONTENT"
    )


def test_whitespace_only_document():

    result = extract_word_document(
        "whitespace.docx",
        create_text_document("   "),
    )

    assert result.status == DocumentStatus.FAILED

    assert not result.ready_for_analysis


def test_invalid_word_signature():

    with pytest.raises(DocumentSignatureError):

        extract_word_document(
            "fake.docx",
            b"This is not a Word document",
        )


def test_empty_file_bytes():

    with pytest.raises(DocumentValidationError):

        extract_word_document(
            "empty.docx",
            b"",
        )


def test_legacy_word_format():

    with pytest.raises(UnsupportedDocumentError):

        extract_word_document(
            "legacy.doc",
            b"Legacy document",
        )


def test_non_word_document():

    with pytest.raises(UnsupportedDocumentError):

        extract_word_document(
            "refund.txt",
            b"Refund pending",
        )


# ============================================================
# EVIDENCE CONVERSION
# ============================================================

def test_evidence_conversion(sample_document):

    evidence = extract_word_evidence(
        "refund.docx",
        sample_document,
    )

    assert evidence.extracted_text

    assert evidence.source_name == "refund.docx"

    assert evidence.verified is False

    assert evidence.confidence == 0.0


def test_custom_evidence_type(sample_document):

    evidence = extract_word_evidence(
        "contract.docx",
        sample_document,
        evidence_type=EvidenceType.CONTRACT,
    )

    assert evidence.evidence_type == (
        EvidenceType.CONTRACT
    )


def test_evidence_metadata_preservation(sample_document):

    evidence = extract_word_evidence(
        "refund.docx",
        sample_document,
    )

    assert evidence.metadata.extraction_complete is True

    assert evidence.metadata.original_filename == (
        "refund.docx"
    )

    assert evidence.metadata.file_hash == (
        hashlib.sha256(sample_document).hexdigest()
    )


def test_incomplete_evidence_blocked():

    document = Document()

    document.add_paragraph("Receipt")

    document.add_picture(
        create_image()
    )

    with pytest.raises(WordContentError):

        extract_word_evidence(
            "incomplete.docx",
            document_to_bytes(document),
        )


def test_empty_evidence_blocked():

    with pytest.raises(WordContentError):

        extract_word_evidence(
            "empty.docx",
            document_to_bytes(Document()),
        )


# ============================================================
# SERIALIZATION AND PRIVACY
# ============================================================

def test_json_serialization(sample_document):

    result = extract_word_document(
        "refund.docx",
        sample_document,
    )

    restored = UniversalDocument.model_validate_json(
        result.model_dump_json()
    )

    assert restored.extracted_text == result.extracted_text

    assert restored.file_hash == result.file_hash

    assert restored.ready_for_analysis


def test_raw_document_not_serialized(sample_document):

    result = extract_word_document(
        "refund.docx",
        sample_document,
    )

    serialized = result.model_dump()

    assert "file_bytes" not in serialized

    assert "raw_document" not in serialized

    assert "raw_content" not in serialized


def test_document_summary(sample_document):

    result = extract_word_document(
        "refund.docx",
        sample_document,
    )

    summary = result.get_summary()

    assert summary["format"] == "docx"

    assert summary["status"] == "completed"

    assert summary["ready_for_analysis"] is True

    assert summary["character_count"] == len(
        result.extracted_text
    )


# ============================================================
# INTEGRATION REPORT
# ============================================================

def test_word_extraction_integration_report(
    sample_document,
):

    result = extract_word_document(
        "refund.docx",
        sample_document,
    )

    assert result.ready_for_analysis

    assert result.metadata.extraction_complete

    assert not result.truncated

    print("\nRETRIVO WORD EXTRACTION REPORT")

    print("Word extraction: ENABLED")
    print("Multilingual extraction: ENABLED")
    print("Structured tables: ENABLED")
    print("Header and footer extraction: ENABLED")
    print("Evidence source tracking: ENABLED")
    print("Complex content detection: ENABLED")
    print("Extraction limits: ENABLED")
    print("Incomplete evidence protection: ENABLED")
    print("Real API calls: 0")
