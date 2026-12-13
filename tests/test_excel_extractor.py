
import io
import json
import hashlib
import zipfile

from datetime import datetime, date, time
from decimal import Decimal

import pytest

from openpyxl import Workbook
from openpyxl.comments import Comment
from openpyxl.drawing.image import Image as ExcelImage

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

from backend.services.excel_extractor import (
    ExcelContentError,
    extract_excel_document,
    extract_excel_evidence,
    serialize_cell_value,
)

import backend.services.excel_extractor as extractor


# ============================================================
# WORKBOOK HELPERS
# ============================================================

def workbook_to_bytes(workbook):

    buffer = io.BytesIO()

    workbook.save(buffer)
    workbook.close()

    return buffer.getvalue()


def create_value_workbook(value):

    workbook = Workbook()

    workbook.active["A1"] = value

    return workbook_to_bytes(workbook)


def create_formula_workbook():

    workbook = Workbook()

    worksheet = workbook.active

    worksheet["A1"] = 150
    worksheet["B1"] = 50
    worksheet["C1"] = "=A1-B1"

    return workbook_to_bytes(workbook)


def create_cached_formula_workbook():

    original = create_formula_workbook()

    buffer = io.BytesIO()

    with zipfile.ZipFile(
        io.BytesIO(original),
        "r",
    ) as source:

        with zipfile.ZipFile(
            buffer,
            "w",
            compression=zipfile.ZIP_DEFLATED,
        ) as target:

            for name in source.namelist():

                content = source.read(name)

                if name == "xl/worksheets/sheet1.xml":

                    original_formula = (
                        b"<f>A1-B1</f><v></v>"
                    )

                    cached_formula = (
                        b"<f>A1-B1</f><v>100</v>"
                    )

                    assert original_formula in content

                    content = content.replace(
                        original_formula,
                        cached_formula,
                        1,
                    )

                target.writestr(
                    name,
                    content,
                )

    return buffer.getvalue()


def get_warning_codes(result):

    return {
        warning.code
        for warning in result.warnings
    }


@pytest.fixture
def sample_workbook():

    workbook = Workbook()

    worksheet = workbook.active

    worksheet.title = "Transactions"

    worksheet.append(
        ["Currency", "Paid", "Refunded"]
    )

    worksheet.append(
        ["USD", 150, 50]
    )

    worksheet.append(
        ["EUR", 200.50, 100.25]
    )

    worksheet.append(
        ["JPY", 15000, 5000]
    )

    details = workbook.create_sheet(
        "Case Details"
    )

    details.append(
        ["Reference", "TEST-2026-001"]
    )

    details.append(
        ["Confirmed", True]
    )

    return workbook_to_bytes(workbook)


# ============================================================
# BASIC EXTRACTION
# ============================================================

def test_valid_excel_document(sample_workbook):

    result = extract_excel_document(
        "refund.xlsx",
        sample_workbook,
    )

    assert result.status == DocumentStatus.COMPLETED

    assert result.document_format == DocumentFormat.XLSX

    assert result.ready_for_analysis

    assert result.failure is None

    assert not result.truncated


def test_multiple_worksheets(sample_workbook):

    result = extract_excel_document(
        "refund.xlsx",
        sample_workbook,
    )

    assert result.table_count == 2

    assert [
        table.title
        for table in result.tables
    ] == [
        "Transactions",
        "Case Details",
    ]


def test_structured_table_extraction(sample_workbook):

    result = extract_excel_document(
        "refund.xlsx",
        sample_workbook,
    )

    assert result.tables[0].rows == [
        ["Currency", "Paid", "Refunded"],
        ["USD", "150", "50"],
        ["EUR", "200.5", "100.25"],
        ["JPY", "15000", "5000"],
    ]


def test_no_invented_headers(sample_workbook):

    result = extract_excel_document(
        "refund.xlsx",
        sample_workbook,
    )

    assert result.tables[0].headers == []

    assert result.tables[0].rows[0] == [
        "Currency",
        "Paid",
        "Refunded",
    ]


def test_spreadsheet_content_type(sample_workbook):

    result = extract_excel_document(
        "refund.xlsx",
        sample_workbook,
    )

    assert all(
        block.content_type == ContentType.SPREADSHEET
        for block in result.content_blocks
    )


def test_worksheet_order(sample_workbook):

    result = extract_excel_document(
        "refund.xlsx",
        sample_workbook,
    )

    assert result.content_blocks[0].source.sheet_name == (
        "Transactions"
    )

    assert result.content_blocks[-1].source.sheet_name == (
        "Case Details"
    )


# ============================================================
# INTERNATIONAL LANGUAGE SUPPORT
# ============================================================

@pytest.mark.parametrize(
    "value",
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
def test_multilingual_cells(value):

    result = extract_excel_document(
        "international.xlsx",
        create_value_workbook(value),
    )

    assert result.ready_for_analysis

    assert result.tables[0].rows == [
        [value]
    ]

    assert value in result.extracted_text


def test_international_worksheet_name():

    workbook = Workbook()

    worksheet = workbook.active

    worksheet.title = "\u8fd4\u91d1\u8a18\u9332"

    worksheet["A1"] = "JPY 15000"

    result = extract_excel_document(
        "international.xlsx",
        workbook_to_bytes(workbook),
    )

    assert result.ready_for_analysis

    assert result.tables[0].title == (
        "\u8fd4\u91d1\u8a18\u9332"
    )


# ============================================================
# INTERNATIONAL CURRENCY PRESERVATION
# ============================================================

@pytest.mark.parametrize(
    "currency,amount,expected",
    [
        ("INR", 1500, "1500"),
        ("USD", 100.50, "100.5"),
        ("EUR", 150.25, "150.25"),
        ("GBP", 75.99, "75.99"),
        ("JPY", 15000, "15000"),
        ("KWD", 12.345, "12.345"),
        ("AED", 250, "250"),
        ("CHF", 100, "100"),
        ("SGD", 50, "50"),
        ("BRL", 200.50, "200.5"),
    ],
)
def test_currency_preservation(
    currency,
    amount,
    expected,
):

    workbook = Workbook()

    workbook.active.append(
        [currency, amount]
    )

    result = extract_excel_document(
        "currency.xlsx",
        workbook_to_bytes(workbook),
    )

    assert result.ready_for_analysis

    assert result.tables[0].rows == [
        [currency, expected]
    ]


def test_currency_number_format():

    workbook = Workbook()

    worksheet = workbook.active

    worksheet["A1"] = 150.50

    worksheet["A1"].number_format = (
        '"USD" #,##0.00'
    )

    result = extract_excel_document(
        "formatted.xlsx",
        workbook_to_bytes(workbook),
    )

    assert result.ready_for_analysis

    assert "150.5" in result.extracted_text

    assert "USD" in result.extracted_text

    assert "NUMBER_FORMAT_PRESERVED" in (
        get_warning_codes(result)
    )


# ============================================================
# VALUE SERIALIZATION
# ============================================================

@pytest.mark.parametrize(
    "value,expected",
    [
        (None, None),
        (True, "TRUE"),
        (False, "FALSE"),
        (0, "0"),
        (150, "150"),
        (-50, "-50"),
        (12.345, "12.345"),
        ("001234", "001234"),
        (Decimal("12.345"), "12.345"),
        (
            date(2026, 12, 9),
            "2026-12-09",
        ),
        (
            datetime(2026, 12, 9, 10, 30),
            "2026-12-09T10:30:00",
        ),
        (
            time(10, 30),
            "10:30:00",
        ),
    ],
)
def test_cell_value_serialization(
    value,
    expected,
):

    assert serialize_cell_value(value) == expected


def test_unsupported_value_serialization():

    with pytest.raises(ExcelContentError):

        serialize_cell_value(
            {"unsupported": "value"}
        )


def test_boolean_cells():

    workbook = Workbook()

    workbook.active.append(
        [True, False]
    )

    result = extract_excel_document(
        "boolean.xlsx",
        workbook_to_bytes(workbook),
    )

    assert result.tables[0].rows == [
        ["TRUE", "FALSE"]
    ]


def test_date_cell():

    result = extract_excel_document(
        "date.xlsx",
        create_value_workbook(
            datetime(2026, 12, 9, 10, 30)
        ),
    )

    assert result.ready_for_analysis

    assert "2026-12-09T10:30:00" in (
        result.extracted_text
    )


def test_original_date_string():

    result = extract_excel_document(
        "date.xlsx",
        create_value_workbook(
            "09/12/2026"
        ),
    )

    assert result.tables[0].rows == [
        ["09/12/2026"]
    ]


def test_leading_zero_preservation():

    result = extract_excel_document(
        "reference.xlsx",
        create_value_workbook("00012345"),
    )

    assert result.tables[0].rows == [
        ["00012345"]
    ]


def test_negative_numeric_value():

    result = extract_excel_document(
        "refund.xlsx",
        create_value_workbook(-150.25),
    )

    assert result.tables[0].rows == [
        ["-150.25"]
    ]


# ============================================================
# EMPTY CELLS AND SOURCE TRACKING
# ============================================================

def test_empty_cell_preservation():

    workbook = Workbook()

    workbook.active.append(
        ["USD", None, 150]
    )

    result = extract_excel_document(
        "empty_cells.xlsx",
        workbook_to_bytes(workbook),
    )

    assert result.tables[0].rows == [
        ["USD", None, "150"]
    ]


def test_empty_row_preservation():

    workbook = Workbook()

    worksheet = workbook.active

    worksheet["A1"] = "First"
    worksheet["A3"] = "Third"

    result = extract_excel_document(
        "empty_rows.xlsx",
        workbook_to_bytes(workbook),
    )

    assert result.tables[0].rows == [
        ["First"],
        [None],
        ["Third"],
    ]


def test_sparse_cell_coordinates():

    workbook = Workbook()

    worksheet = workbook.active

    worksheet["C3"] = "USD 100"

    result = extract_excel_document(
        "sparse.xlsx",
        workbook_to_bytes(workbook),
    )

    row = json.loads(
        result.content_blocks[0].text
    )

    assert row["row"] == 3

    assert row["cells"] == {
        "C3": "USD 100"
    }


def test_cell_coordinate_tracking(sample_workbook):

    result = extract_excel_document(
        "refund.xlsx",
        sample_workbook,
    )

    row = json.loads(
        result.content_blocks[1].text
    )

    assert row["sheet"] == "Transactions"

    assert row["row"] == 2

    assert row["cells"] == {
        "A2": "USD",
        "B2": "150",
        "C2": "50",
    }


def test_source_location(sample_workbook):

    result = extract_excel_document(
        "refund.xlsx",
        sample_workbook,
    )

    assert all(
        block.source.sheet_name
        and block.source.row_number >= 1
        for block in result.content_blocks
    )


def test_empty_worksheet_ignored():

    workbook = Workbook()

    workbook.active["A1"] = "Refund pending"

    workbook.create_sheet("Empty")

    result = extract_excel_document(
        "empty_sheet.xlsx",
        workbook_to_bytes(workbook),
    )

    assert result.ready_for_analysis

    assert result.table_count == 1


# ============================================================
# FORMULA SAFETY
# ============================================================

def test_formula_detection():

    result = extract_excel_document(
        "formula.xlsx",
        create_formula_workbook(),
    )

    assert result.status == DocumentStatus.PARTIAL

    assert not result.ready_for_analysis

    assert "FORMULA_DETECTED" in (
        get_warning_codes(result)
    )

    assert "=A1-B1" in result.extracted_text


def test_missing_formula_cache():

    result = extract_excel_document(
        "formula.xlsx",
        create_formula_workbook(),
    )

    assert "FORMULA_CACHE_MISSING" in (
        get_warning_codes(result)
    )

    assert "cached result unavailable" in (
        result.extracted_text
    )


def test_cached_formula_value():

    result = extract_excel_document(
        "cached.xlsx",
        create_cached_formula_workbook(),
    )

    assert result.status == DocumentStatus.PARTIAL

    assert "cached result: 100" in (
        result.extracted_text
    )

    assert "FORMULA_CACHE_UNVERIFIED" in (
        get_warning_codes(result)
    )

    assert "FORMULA_CACHE_MISSING" not in (
        get_warning_codes(result)
    )


def test_cached_formula_not_verified():

    result = extract_excel_document(
        "cached.xlsx",
        create_cached_formula_workbook(),
    )

    assert not result.ready_for_analysis

    assert result.metadata.extraction_complete is False


def test_formula_evidence_blocked():

    with pytest.raises(ExcelContentError):

        extract_excel_evidence(
            "formula.xlsx",
            create_formula_workbook(),
        )


def test_cached_formula_evidence_blocked():

    with pytest.raises(ExcelContentError):

        extract_excel_evidence(
            "cached.xlsx",
            create_cached_formula_workbook(),
        )


def test_excel_error_value():

    workbook = Workbook()

    worksheet = workbook.active

    worksheet["A1"] = "#DIV/0!"

    result = extract_excel_document(
        "error.xlsx",
        workbook_to_bytes(workbook),
    )

    assert result.status == DocumentStatus.PARTIAL

    assert "SPREADSHEET_ERROR_VALUE" in (
        get_warning_codes(result)
    )

    assert "#DIV/0!" in result.extracted_text


# ============================================================
# COMPLEX WORKBOOK DETECTION
# ============================================================

@pytest.mark.parametrize(
    "sheet_state",
    ["hidden", "veryHidden"],
)
def test_hidden_worksheet(sheet_state):

    workbook = Workbook()

    workbook.active["A1"] = "Visible"

    hidden = workbook.create_sheet(
        "Hidden Evidence"
    )

    hidden["A1"] = "Hidden transaction"

    hidden.sheet_state = sheet_state

    result = extract_excel_document(
        "hidden.xlsx",
        workbook_to_bytes(workbook),
    )

    assert result.status == DocumentStatus.PARTIAL

    assert "HIDDEN_WORKSHEET_DETECTED" in (
        get_warning_codes(result)
    )

    assert "Hidden transaction" in (
        result.extracted_text
    )


def test_hidden_rows():

    workbook = Workbook()

    worksheet = workbook.active

    worksheet["A1"] = "Visible"
    worksheet["A2"] = "Hidden transaction"

    worksheet.row_dimensions[2].hidden = True

    result = extract_excel_document(
        "hidden_rows.xlsx",
        workbook_to_bytes(workbook),
    )

    assert result.status == DocumentStatus.PARTIAL

    assert "HIDDEN_ROWS_DETECTED" in (
        get_warning_codes(result)
    )


def test_hidden_columns():

    workbook = Workbook()

    worksheet = workbook.active

    worksheet["A1"] = "Visible"
    worksheet["B1"] = "Hidden transaction"

    worksheet.column_dimensions["B"].hidden = True

    result = extract_excel_document(
        "hidden_columns.xlsx",
        workbook_to_bytes(workbook),
    )

    assert result.status == DocumentStatus.PARTIAL

    assert "HIDDEN_COLUMNS_DETECTED" in (
        get_warning_codes(result)
    )


def test_merged_cells():

    workbook = Workbook()

    worksheet = workbook.active

    worksheet.merge_cells("A1:B1")

    worksheet["A1"] = "Refund summary"

    result = extract_excel_document(
        "merged.xlsx",
        workbook_to_bytes(workbook),
    )

    assert result.status == DocumentStatus.PARTIAL

    assert "MERGED_CELLS_DETECTED" in (
        get_warning_codes(result)
    )


def test_auto_filter_detection():

    workbook = Workbook()

    worksheet = workbook.active

    worksheet.append(["Currency", "Amount"])
    worksheet.append(["USD", 100])

    worksheet.auto_filter.ref = "A1:B2"

    result = extract_excel_document(
        "filtered.xlsx",
        workbook_to_bytes(workbook),
    )

    assert result.status == DocumentStatus.PARTIAL

    assert "VISUAL_FILTERING_DETECTED" in (
        get_warning_codes(result)
    )


def test_comment_detection():

    workbook = Workbook()

    worksheet = workbook.active

    worksheet["A1"] = "Refund pending"

    worksheet["A1"].comment = Comment(
        "Synthetic evidence note",
        "Test Author",
    )

    result = extract_excel_document(
        "comments.xlsx",
        workbook_to_bytes(workbook),
    )

    assert result.status == DocumentStatus.PARTIAL

    assert "COMMENTS_DETECTED" in (
        get_warning_codes(result)
    )


def test_embedded_image_detection():

    workbook = Workbook()

    worksheet = workbook.active

    worksheet["A1"] = "Receipt evidence"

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

    worksheet.add_image(
        ExcelImage(buffer),
        "B2",
    )

    result = extract_excel_document(
        "image.xlsx",
        workbook_to_bytes(workbook),
    )

    assert result.status == DocumentStatus.PARTIAL

    assert "EMBEDDED_VISUAL_CONTENT" in (
        get_warning_codes(result)
    )

    assert not result.ready_for_analysis


# ============================================================
# EXTRACTION LIMITS
# ============================================================

def test_worksheet_limit(monkeypatch):

    monkeypatch.setattr(
        extractor,
        "MAX_WORKSHEETS",
        2,
    )

    workbook = Workbook()

    workbook.active["A1"] = "First"

    workbook.create_sheet(
        "Second"
    )["A1"] = "Second"

    workbook.create_sheet(
        "Third"
    )["A1"] = "Third"

    result = extract_excel_document(
        "sheets.xlsx",
        workbook_to_bytes(workbook),
    )

    assert result.truncated

    assert result.table_count <= 2

    assert not result.ready_for_analysis


def test_row_limit(monkeypatch):

    monkeypatch.setattr(
        extractor,
        "MAX_ROWS_PER_SHEET",
        2,
    )

    workbook = Workbook()

    for index in range(5):

        workbook.active.append(
            [f"Row {index}"]
        )

    result = extract_excel_document(
        "rows.xlsx",
        workbook_to_bytes(workbook),
    )

    assert result.truncated

    assert result.tables[0].row_count <= 2

    assert not result.ready_for_analysis


def test_column_limit(monkeypatch):

    monkeypatch.setattr(
        extractor,
        "MAX_COLUMNS_PER_SHEET",
        2,
    )

    workbook = Workbook()

    workbook.active.append(
        ["A", "B", "C", "D"]
    )

    result = extract_excel_document(
        "columns.xlsx",
        workbook_to_bytes(workbook),
    )

    assert result.truncated

    assert result.tables[0].column_count <= 2

    assert not result.ready_for_analysis


def test_total_cell_limit(monkeypatch):

    monkeypatch.setattr(
        extractor,
        "MAX_TOTAL_CELLS",
        4,
    )

    workbook = Workbook()

    for index in range(5):

        workbook.active.append(
            ["USD", index]
        )

    result = extract_excel_document(
        "cells.xlsx",
        workbook_to_bytes(workbook),
    )

    assert result.truncated

    assert not result.ready_for_analysis


def test_cell_character_limit(monkeypatch):

    monkeypatch.setattr(
        extractor,
        "MAX_CELL_CHARACTERS",
        20,
    )

    result = extract_excel_document(
        "long_cell.xlsx",
        create_value_workbook("A" * 100),
    )

    assert result.truncated

    assert len(
        result.tables[0].rows[0][0]
    ) <= 20

    assert not result.ready_for_analysis


def test_total_character_limit(monkeypatch):

    monkeypatch.setattr(
        extractor,
        "MAX_EXTRACTED_CHARACTERS",
        100,
    )

    result = extract_excel_document(
        "long.xlsx",
        create_value_workbook("A" * 200),
    )

    assert result.truncated

    assert len(result.extracted_text) <= 100

    assert not result.ready_for_analysis


def test_content_block_limit(monkeypatch):

    monkeypatch.setattr(
        extractor,
        "MAX_CONTENT_BLOCKS",
        2,
    )

    workbook = Workbook()

    for index in range(5):

        workbook.active.append(
            [f"Row {index}"]
        )

    result = extract_excel_document(
        "blocks.xlsx",
        workbook_to_bytes(workbook),
    )

    assert result.block_count == 2

    assert result.truncated

    assert not result.ready_for_analysis


# ============================================================
# EMPTY AND INVALID DOCUMENTS
# ============================================================

def test_empty_workbook():

    result = extract_excel_document(
        "empty.xlsx",
        workbook_to_bytes(Workbook()),
    )

    assert result.status == DocumentStatus.FAILED

    assert result.failure is not None

    assert result.failure.error_code == (
        "NO_READABLE_EXCEL_CONTENT"
    )

    assert not result.ready_for_analysis


def test_invalid_excel_signature():

    with pytest.raises(DocumentSignatureError):

        extract_excel_document(
            "fake.xlsx",
            b"This is not an Excel document",
        )


def test_empty_file_bytes():

    with pytest.raises(DocumentValidationError):

        extract_excel_document(
            "empty.xlsx",
            b"",
        )


def test_legacy_excel_format():

    with pytest.raises(UnsupportedDocumentError):

        extract_excel_document(
            "legacy.xls",
            b"Legacy spreadsheet",
        )


def test_non_excel_document():

    with pytest.raises(UnsupportedDocumentError):

        extract_excel_document(
            "refund.txt",
            b"Refund pending",
        )


# ============================================================
# METADATA AND EVIDENCE CONVERSION
# ============================================================

def test_document_metadata(sample_workbook):

    result = extract_excel_document(
        "refund.xlsx",
        sample_workbook,
    )

    assert result.metadata.original_filename == (
        "refund.xlsx"
    )

    assert result.metadata.file_extension == ".xlsx"

    assert result.metadata.extraction_complete is True

    assert result.metadata.extraction_method == (
        ExtractionMethod.SPREADSHEET_PARSER
    )


def test_document_hash(sample_workbook):

    result = extract_excel_document(
        "refund.xlsx",
        sample_workbook,
    )

    expected_hash = hashlib.sha256(
        sample_workbook
    ).hexdigest()

    assert result.file_hash == expected_hash

    assert result.metadata.file_hash == expected_hash


def test_file_size(sample_workbook):

    result = extract_excel_document(
        "refund.xlsx",
        sample_workbook,
    )

    assert result.file_size_bytes == len(
        sample_workbook
    )


def test_processing_time(sample_workbook):

    result = extract_excel_document(
        "refund.xlsx",
        sample_workbook,
    )

    assert result.processing_time_seconds >= 0


def test_evidence_conversion(sample_workbook):

    evidence = extract_excel_evidence(
        "refund.xlsx",
        sample_workbook,
    )

    assert evidence.evidence_type == (
        EvidenceType.SPREADSHEET
    )

    assert evidence.source_name == "refund.xlsx"

    assert evidence.extracted_text

    assert evidence.verified is False

    assert evidence.confidence == 0.0


def test_custom_evidence_type(sample_workbook):

    evidence = extract_excel_evidence(
        "bank.xlsx",
        sample_workbook,
        evidence_type=EvidenceType.BANK_STATEMENT,
    )

    assert evidence.evidence_type == (
        EvidenceType.BANK_STATEMENT
    )


def test_evidence_metadata(sample_workbook):

    evidence = extract_excel_evidence(
        "refund.xlsx",
        sample_workbook,
    )

    assert evidence.metadata.extraction_complete

    assert evidence.metadata.file_hash == (
        hashlib.sha256(sample_workbook).hexdigest()
    )


def test_empty_evidence_blocked():

    with pytest.raises(ExcelContentError):

        extract_excel_evidence(
            "empty.xlsx",
            workbook_to_bytes(Workbook()),
        )


# ============================================================
# SERIALIZATION AND PRIVACY
# ============================================================

def test_json_serialization(sample_workbook):

    result = extract_excel_document(
        "refund.xlsx",
        sample_workbook,
    )

    restored = UniversalDocument.model_validate_json(
        result.model_dump_json()
    )

    assert restored.ready_for_analysis

    assert restored.extracted_text == (
        result.extracted_text
    )

    assert restored.file_hash == result.file_hash


def test_raw_workbook_not_serialized(sample_workbook):

    result = extract_excel_document(
        "refund.xlsx",
        sample_workbook,
    )

    serialized = result.model_dump()

    assert "file_bytes" not in serialized

    assert "raw_document" not in serialized

    assert "raw_content" not in serialized


def test_document_summary(sample_workbook):

    result = extract_excel_document(
        "refund.xlsx",
        sample_workbook,
    )

    summary = result.get_summary()

    assert summary["format"] == "xlsx"

    assert summary["status"] == "completed"

    assert summary["tables"] == 2

    assert summary["ready_for_analysis"] is True


# ============================================================
# INTEGRATION REPORT
# ============================================================

def test_excel_extraction_integration_report(
    sample_workbook,
):

    result = extract_excel_document(
        "refund.xlsx",
        sample_workbook,
    )

    assert result.ready_for_analysis

    assert result.metadata.extraction_complete

    assert not result.truncated

    print("\nRETRIVO EXCEL EXTRACTION REPORT")

    print("Excel extraction: ENABLED")
    print("Multiple worksheets: ENABLED")
    print("Multilingual extraction: ENABLED")
    print("Structured tables: ENABLED")
    print("Cell coordinate tracking: ENABLED")
    print("Formula detection: ENABLED")
    print("Cached formula detection: ENABLED")
    print("Complex content detection: ENABLED")
    print("Extraction limits: ENABLED")
    print("Incomplete evidence protection: ENABLED")
    print("Real API calls: 0")
