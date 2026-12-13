
import csv
import io
import json
import hashlib

import pytest

import backend.services.csv_extractor as engine

from backend.services.csv_extractor import (
    CSVContentError,
    CSVExtractor,
    detect_delimiter,
    is_potential_formula,
    extract_csv_document,
    extract_csv_evidence,
)

from backend.services.csv_security import (
    CSVStructureError,
    CSVResourceLimitError,
    MAX_FIELD_CHARACTERS,
)

from backend.services.document_validator import (
    DocumentValidationError,
    UnsupportedDocumentError,
)

from backend.agents.state import (
    EvidenceType,
    ExtractionMethod,
)

from backend.models.document import (
    DocumentFormat,
    DocumentStatus,
    ContentType,
)


# ============================================================
# TEST HELPERS
# ============================================================

def extract(text, encoding="utf-8"):
    return extract_csv_document(
        "sample.csv",
        text.encode(encoding),
    )


def warning_codes(document):
    return {
        warning.code
        for warning in document.warnings
    }


@pytest.fixture
def sample_csv():
    return (
        "Reference,Currency,Amount,Status\n"
        "000123,USD,150.50,Pending\n"
        "000124,JPY,15000,Refunded\n"
        "000125,KWD,12.345,Pending\n"
        "000126,EUR,99.99,Completed\n"
    ).encode("utf-8")


# ============================================================
# BASIC EXTRACTION
# ============================================================

def test_valid_csv(sample_csv):
    result = extract_csv_document(
        "transactions.csv",
        sample_csv,
    )

    assert result.status == DocumentStatus.COMPLETED
    assert result.ready_for_analysis
    assert result.document_format == DocumentFormat.CSV


def test_structured_table(sample_csv):
    result = extract_csv_document(
        "transactions.csv",
        sample_csv,
    )

    assert len(result.tables) == 1
    assert result.tables[0].row_count == 5
    assert result.tables[0].column_count == 4


def test_no_invented_headers(sample_csv):
    result = extract_csv_document(
        "transactions.csv",
        sample_csv,
    )

    assert result.tables[0].headers == []

    assert result.tables[0].rows[0] == [
        "Reference",
        "Currency",
        "Amount",
        "Status",
    ]


def test_content_block_type():
    result = extract("Currency,Amount\nUSD,100")

    assert all(
        block.content_type == ContentType.TABLE
        for block in result.content_blocks
    )


def test_single_column_csv():
    result = extract(
        "Reference\n000123\n000124"
    )

    assert result.ready_for_analysis

    assert result.tables[0].rows == [
        ["Reference"],
        ["000123"],
        ["000124"],
    ]


def test_single_row_csv():
    result = extract("USD,150,Pending")

    assert result.ready_for_analysis

    assert result.tables[0].rows == [
        ["USD", "150", "Pending"]
    ]


def test_no_trailing_newline():
    result = extract("A,B\n1,2")

    assert result.ready_for_analysis


# ============================================================
# DELIMITER DETECTION
# ============================================================

@pytest.mark.parametrize(
    "delimiter",
    [",", ";", "\t", "|"],
)
def test_delimiter_detection(delimiter):
    text = (
        f"Currency{delimiter}Amount\n"
        f"USD{delimiter}150"
    )

    assert detect_delimiter(text) == delimiter


@pytest.mark.parametrize(
    "delimiter",
    [",", ";", "\t", "|"],
)
def test_delimiter_extraction(delimiter):
    result = extract(
        f"Currency{delimiter}Amount\n"
        f"USD{delimiter}150"
    )

    assert result.ready_for_analysis

    assert result.tables[0].rows[1] == [
        "USD",
        "150",
    ]


@pytest.mark.parametrize(
    "value",
    ["", "   ", None, 123],
)
def test_invalid_delimiter_input(value):
    with pytest.raises(CSVContentError):
        detect_delimiter(value)


def test_european_decimal_delimiter():
    result = extract(
        "Currency;Amount\nEUR;150,50"
    )

    assert result.ready_for_analysis

    assert result.tables[0].rows[1] == [
        "EUR",
        "150,50",
    ]


# ============================================================
# INTERNATIONAL LANGUAGES
# ============================================================

@pytest.mark.parametrize(
    "language,text",
    [
        ("English", "Refund pending"),
        ("Tamil", "பணம் திரும்பவில்லை"),
        ("Hindi", "धनवापसी लंबित"),
        ("Japanese", "返金待ち"),
        ("Chinese", "退款处理中"),
        ("Arabic", "استرداد معلق"),
        ("French", "Remboursement en attente"),
        ("German", "Rückerstattung ausstehend"),
        ("Spanish", "Reembolso pendiente"),
        ("Russian", "Возврат ожидается"),
        ("Korean", "환불 대기"),
        ("Thai", "รอการคืนเงิน"),
    ],
)
def test_multilingual_content(language, text):
    result = extract(
        f"Language,Issue\n{language},{text}"
    )

    assert result.ready_for_analysis
    assert result.tables[0].rows[1][1] == text
    assert text in result.extracted_text


# ============================================================
# TEXT ENCODINGS
# ============================================================

@pytest.mark.parametrize(
    "encoding",
    [
        "utf-8",
        "utf-8-sig",
        "utf-16",
        "utf-32",
    ],
)
def test_supported_encodings(encoding):
    result = extract(
        "Currency,Issue\nJPY,返金待ち",
        encoding=encoding,
    )

    assert result.ready_for_analysis

    assert result.tables[0].rows[1] == [
        "JPY",
        "返金待ち",
    ]


def test_utf16_little_endian_bom():
    content = (
        b"\xff\xfe"
        + "A,B\n1,2".encode("utf-16-le")
    )

    result = extract_csv_document(
        "little_endian.csv",
        content,
    )

    assert result.ready_for_analysis


def test_utf16_big_endian_bom():
    content = (
        b"\xfe\xff"
        + "A,B\n1,2".encode("utf-16-be")
    )

    result = extract_csv_document(
        "big_endian.csv",
        content,
    )

    assert result.ready_for_analysis


def test_invalid_encoding():
    with pytest.raises(DocumentValidationError):
        extract_csv_document(
            "invalid.csv",
            b"\xff\xff\xff",
        )


# ============================================================
# INTERNATIONAL FINANCIAL DATA
# ============================================================

@pytest.mark.parametrize(
    "currency,amount",
    [
        ("INR", "1500.00"),
        ("USD", "150.50"),
        ("EUR", "99.99"),
        ("GBP", "75.00"),
        ("JPY", "15000"),
        ("KWD", "12.345"),
        ("AED", "250.00"),
        ("CHF", "100.00"),
        ("SGD", "50.25"),
        ("BRL", "200.50"),
        ("CAD", "125.00"),
        ("AUD", "85.00"),
        ("KRW", "150000"),
        ("BHD", "10.125"),
        ("OMR", "25.750"),
    ],
)
def test_currency_and_precision(currency, amount):
    result = extract(
        f"Currency,Amount\n{currency},{amount}"
    )

    assert result.ready_for_analysis

    assert result.tables[0].rows[1] == [
        currency,
        amount,
    ]


@pytest.mark.parametrize(
    "symbol",
    ["₹", "$", "€", "£", "¥", "₩"],
)
def test_currency_symbols(symbol):
    value = f"{symbol}150.00"

    result = extract(
        f"Amount\n{value}"
    )

    assert result.ready_for_analysis
    assert result.tables[0].rows[1][0] == value


@pytest.mark.parametrize(
    "value",
    [
        "000123",
        "000000",
        "00123456789",
        "000001.50",
    ],
)
def test_leading_zero_preservation(value):
    result = extract(
        f"Reference\n{value}"
    )

    assert result.ready_for_analysis
    assert result.tables[0].rows[1][0] == value


@pytest.mark.parametrize(
    "value",
    [
        "2026-12-09",
        "09/12/2026",
        "12/09/2026",
        "2026年12月9日",
        "09.12.2026",
    ],
)
def test_original_date_preservation(value):
    result = extract(
        f"Date\n{value}"
    )

    assert result.tables[0].rows[1][0] == value


def test_large_numeric_reference():
    value = "123456789012345678901234567890"

    result = extract(
        f"Reference\n{value}"
    )

    assert result.tables[0].rows[1][0] == value


def test_original_whitespace():
    result = extract(
        'Reference,Issue\n001,"  Pending  "'
    )

    assert result.tables[0].rows[1][1] == (
        "  Pending  "
    )


# ============================================================
# QUOTED AND MULTILINE FIELDS
# ============================================================

def test_quoted_delimiter():
    result = extract(
        'Merchant,Amount\n"Sample, Store",150'
    )

    assert result.ready_for_analysis

    assert result.tables[0].rows[1][0] == (
        "Sample, Store"
    )


def test_escaped_quotes():
    result = extract(
        'Issue,Amount\n"Merchant said ""pending""",150'
    )

    assert result.ready_for_analysis

    assert result.tables[0].rows[1][0] == (
        'Merchant said "pending"'
    )


def test_multiline_field():
    result = extract(
        'Issue,Amount\n"Refund\npending",150'
    )

    assert result.ready_for_analysis

    assert result.tables[0].rows[1][0] == (
        "Refund\npending"
    )


def test_quoted_semicolon():
    result = extract(
        'Issue;Amount\n"Refund; pending";150'
    )

    assert result.ready_for_analysis

    assert result.tables[0].rows[1][0] == (
        "Refund; pending"
    )


@pytest.mark.parametrize(
    "newline",
    ["\n", "\r\n", "\r"],
)
def test_line_endings(newline):
    result = extract(
        f"A,B{newline}1,2{newline}"
    )

    assert result.ready_for_analysis

    assert result.tables[0].rows[1] == [
        "1",
        "2",
    ]


# ============================================================
# FORMULA DETECTION
# ============================================================

@pytest.mark.parametrize(
    "value",
    [
        "=1+1",
        "+SUM(A1:A2)",
        "-SUM(A1:A2)",
        "@SUM(A1:A2)",
        "  =1+1",
        "\t=1+1",
        "\r=1+1",
        "\n=1+1",
        "\ufeff=1+1",
        "＝1+1",
        "＋SUM(A1:A2)",
        "－SUM(A1:A2)",
        "＠SUM(A1:A2)",
    ],
)
def test_potential_formula_detection(value):
    assert is_potential_formula(value)


@pytest.mark.parametrize(
    "value",
    [
        "",
        " ",
        "USD",
        "Refund pending",
        "100",
        "-100",
        "-150.50",
        "-150,50",
        "-0.50",
        "-1e3",
        "-1.5E-3",
        "000123",
        None,
        100,
    ],
)
def test_non_formula_values(value):
    assert not is_potential_formula(value)


@pytest.mark.parametrize(
    "value",
    [
        "-100",
        "-150.50",
        "-0.50",
        "-1e3",
    ],
)
def test_negative_financial_values(value):
    result = extract(
        f"Currency,Amount\nUSD,{value}"
    )

    assert result.ready_for_analysis
    assert result.tables[0].rows[1][1] == value


def test_formula_marks_document_partial():
    result = extract(
        "Reference,Amount\n001,=1+1"
    )

    assert result.status == DocumentStatus.PARTIAL
    assert not result.ready_for_analysis

    assert "POTENTIAL_CSV_FORMULA" in warning_codes(
        result
    )


def test_formula_preserved_as_text():
    result = extract(
        "Reference,Amount\n001,=1+1"
    )

    assert result.tables[0].rows[1][1] == "=1+1"


def test_formula_evidence_blocked():
    with pytest.raises(CSVContentError):
        extract_csv_evidence(
            "formula.csv",
            b"Reference,Amount\n001,=1+1",
        )


def test_formula_uncertainty_recorded():
    result = extract(
        "Reference,Amount\n001,=1+1"
    )

    assert any(
        "formula" in uncertainty.lower()
        for uncertainty in result.uncertainties
    )


def test_formula_warning_location():
    result = extract(
        "Reference,Amount\n001,=1+1"
    )

    warning = next(
        warning
        for warning in result.warnings
        if warning.code == "POTENTIAL_CSV_FORMULA"
    )

    assert warning.source.row_number == 2
    assert warning.source.column_number == 2


# ============================================================
# MISSING AND INCONSISTENT VALUES
# ============================================================

def test_empty_field_preservation():
    result = extract(
        "A,B,C\n1,,3"
    )

    assert result.ready_for_analysis

    assert result.tables[0].rows[1] == [
        "1",
        "",
        "3",
    ]


def test_trailing_empty_field():
    result = extract(
        "A,B,C\n1,2,"
    )

    assert result.ready_for_analysis

    assert result.tables[0].rows[1] == [
        "1",
        "2",
        "",
    ]


def test_blank_row_preservation():
    result = extract(
        "A,B\n1,2\n\n3,4"
    )

    assert result.ready_for_analysis

    assert result.tables[0].rows[2] == [
        None,
        None,
    ]


def test_inconsistent_column_count():
    result = extract(
        "A,B,C\n1,2,3\n4,5"
    )

    assert result.status == DocumentStatus.PARTIAL

    assert "INCONSISTENT_COLUMN_COUNT" in warning_codes(
        result
    )


def test_missing_values_not_invented():
    result = extract(
        "A,B,C\n1,2,3\n4,5"
    )

    assert result.tables[0].rows[2] == [
        "4",
        "5",
        None,
    ]


def test_inconsistent_evidence_blocked():
    with pytest.raises(CSVContentError):
        extract_csv_evidence(
            "inconsistent.csv",
            b"A,B,C\n1,2,3\n4,5",
        )


# ============================================================
# SOURCE LOCATION TRACKING
# ============================================================

def test_row_source_tracking():
    result = extract(
        "A,B\n1,2\n3,4"
    )

    assert [
        block.source.row_number
        for block in result.content_blocks
    ] == [1, 2, 3]


def test_source_section_name():
    result = extract("A,B\n1,2")

    assert all(
        block.source.section_name == "csv"
        for block in result.content_blocks
    )


def test_structured_cell_coordinates():
    result = extract(
        "Currency,Amount\nUSD,150"
    )

    block = json.loads(
        result.content_blocks[1].text
    )

    assert block["row"] == 2

    assert block["cells"] == {
        "1": "USD",
        "2": "150",
    }


def test_multiline_logical_row_number():
    result = extract(
        'Issue,Amount\n"Refund\npending",150\nOther,50'
    )

    assert [
        block.source.row_number
        for block in result.content_blocks
    ] == [1, 2, 3]


# ============================================================
# EXTRACTION LIMITS
# ============================================================

def test_row_limit(monkeypatch):
    monkeypatch.setattr(
        engine,
        "MAX_ROWS",
        2,
    )

    result = extract(
        "A,B\n1,2\n3,4"
    )

    assert result.truncated
    assert result.status == DocumentStatus.PARTIAL
    assert not result.ready_for_analysis


def test_column_limit(monkeypatch):
    monkeypatch.setattr(
        engine,
        "MAX_COLUMNS",
        2,
    )

    result = extract(
        "A,B,C\n1,2,3"
    )

    assert result.truncated
    assert result.tables[0].column_count <= 2


def test_total_cell_limit(monkeypatch):
    monkeypatch.setattr(
        engine,
        "MAX_TOTAL_CELLS",
        3,
    )

    result = extract(
        "A,B\n1,2\n3,4"
    )

    assert result.truncated
    assert not result.ready_for_analysis


def test_cell_character_limit(monkeypatch):
    monkeypatch.setattr(
        engine,
        "MAX_CELL_CHARACTERS",
        5,
    )

    result = extract(
        "Reference\n1234567890"
    )

    assert result.truncated
    assert result.tables[0].rows[0][0] == "Refer"


def test_total_character_limit(monkeypatch):
    monkeypatch.setattr(
        engine,
        "MAX_EXTRACTED_CHARACTERS",
        40,
    )

    result = extract(
        "Currency,Amount\nUSD,150\nJPY,10000"
    )

    assert result.truncated
    assert result.character_count <= 40


def test_content_block_limit(monkeypatch):
    monkeypatch.setattr(
        engine,
        "MAX_CONTENT_BLOCKS",
        1,
    )

    result = extract(
        "A,B\n1,2\n3,4"
    )

    assert result.truncated
    assert len(result.content_blocks) <= 1


def test_warning_limit(monkeypatch):
    monkeypatch.setattr(
        engine,
        "MAX_WARNINGS",
        1,
    )

    result = extract(
        "A,B,C\n=1+1,2"
    )

    assert len(result.warnings) <= 1
    assert not result.ready_for_analysis


def test_truncated_evidence_blocked(monkeypatch):
    monkeypatch.setattr(
        engine,
        "MAX_ROWS",
        1,
    )

    with pytest.raises(CSVContentError):
        extract_csv_evidence(
            "limited.csv",
            b"A,B\n1,2",
        )


# ============================================================
# MALFORMED AND INVALID DOCUMENTS
# ============================================================

def test_unclosed_quote():
    with pytest.raises(CSVStructureError):
        extract(
            'A,B\n"Unclosed,100'
        )


def test_invalid_quoted_field():
    with pytest.raises(CSVStructureError):
        extract(
            'A,B\n"Value"unexpected,100'
        )


def test_empty_file():
    with pytest.raises(DocumentValidationError):
        extract_csv_document(
            "empty.csv",
            b"",
        )


def test_whitespace_only_file():
    with pytest.raises(DocumentValidationError):
        extract_csv_document(
            "empty.csv",
            b"   \n   ",
        )


def test_null_byte_rejected():
    with pytest.raises(DocumentValidationError):
        extract_csv_document(
            "invalid.csv",
            b"A,B\n1,\x002",
        )


def test_wrong_document_format():
    with pytest.raises(UnsupportedDocumentError):
        extract_csv_document(
            "sample.txt",
            b"A,B\n1,2",
        )


def test_unsupported_extension():
    with pytest.raises(DocumentValidationError):
        extract_csv_document(
            "sample.exe",
            b"A,B\n1,2",
        )


def test_no_readable_cells():
    result = extract(
        ",,\n,,"
    )

    assert result.status == DocumentStatus.FAILED
    assert not result.ready_for_analysis


def test_parser_field_limit():
    size = MAX_FIELD_CHARACTERS + 1

    with pytest.raises(CSVResourceLimitError):
        extract(
            "Field\n" + ("x" * size)
        )


# ============================================================
# DOCUMENT METADATA
# ============================================================

def test_document_metadata(sample_csv):
    result = extract_csv_document(
        "transactions.csv",
        sample_csv,
    )

    metadata = result.metadata

    assert metadata.document_type == "csv_spreadsheet"
    assert metadata.original_filename == "transactions.csv"

    assert metadata.extraction_method == (
        ExtractionMethod.SPREADSHEET_PARSER
    )

    assert metadata.extraction_complete is True


def test_document_hash(sample_csv):
    result = extract_csv_document(
        "transactions.csv",
        sample_csv,
    )

    expected = hashlib.sha256(
        sample_csv
    ).hexdigest()

    assert result.file_hash == expected
    assert result.metadata.file_hash == expected


def test_file_size(sample_csv):
    result = extract_csv_document(
        "transactions.csv",
        sample_csv,
    )

    assert result.file_size_bytes == len(
        sample_csv
    )


def test_processing_time(sample_csv):
    result = extract_csv_document(
        "transactions.csv",
        sample_csv,
    )

    assert result.processing_time_seconds >= 0


def test_no_ocr_required(sample_csv):
    result = extract_csv_document(
        "transactions.csv",
        sample_csv,
    )

    assert result.requires_ocr is False


# ============================================================
# EVIDENCE CONVERSION
# ============================================================

def test_valid_evidence_conversion(sample_csv):
    evidence = extract_csv_evidence(
        "transactions.csv",
        sample_csv,
    )

    assert evidence.extracted_text

    assert evidence.evidence_type == (
        EvidenceType.SPREADSHEET
    )

    assert evidence.verified is False
    assert evidence.metadata.extraction_complete


def test_custom_evidence_type(sample_csv):
    evidence = extract_csv_evidence(
        "transactions.csv",
        sample_csv,
        evidence_type=EvidenceType.BANK_STATEMENT,
    )

    assert evidence.evidence_type == (
        EvidenceType.BANK_STATEMENT
    )


def test_evidence_metadata(sample_csv):
    evidence = extract_csv_evidence(
        "transactions.csv",
        sample_csv,
    )

    assert evidence.metadata.original_filename == (
        "transactions.csv"
    )

    assert evidence.metadata.file_hash == (
        hashlib.sha256(sample_csv).hexdigest()
    )


def test_failed_evidence_blocked():
    with pytest.raises(CSVContentError):
        extract_csv_evidence(
            "empty.csv",
            b",,\n,,",
        )


# ============================================================
# SERIALIZATION AND PRIVACY
# ============================================================

def test_json_serialization(sample_csv):
    result = extract_csv_document(
        "transactions.csv",
        sample_csv,
    )

    serialized = result.model_dump_json()
    parsed = json.loads(serialized)

    assert parsed["document_format"] == "csv"
    assert parsed["status"] == "completed"


def test_raw_file_not_serialized(sample_csv):
    result = extract_csv_document(
        "transactions.csv",
        sample_csv,
    )

    serialized = result.model_dump(
        mode="json"
    )

    assert "file_bytes" not in serialized
    assert "raw_file" not in serialized


def test_document_summary(sample_csv):
    result = extract_csv_document(
        "transactions.csv",
        sample_csv,
    )

    summary = result.get_summary()

    assert summary["format"] == "csv"
    assert summary["ready_for_analysis"] is True
    assert summary["tables"] == 1
    assert summary["warnings"] == 0


def test_independent_extractor_instance():
    extractor = CSVExtractor()

    result = extractor.extract(
        "sample.csv",
        b"A,B\n1,2",
    )

    assert result.ready_for_analysis


# ============================================================
# INTEGRATION REPORT
# ============================================================

def test_csv_integration_report(sample_csv):
    result = extract_csv_document(
        "international.csv",
        sample_csv,
    )

    assert result.ready_for_analysis
    assert result.status == DocumentStatus.COMPLETED

    print("\nRETRIVO CSV EXTRACTION REPORT")

    print("International data: ENABLED")
    print("Multilingual extraction: ENABLED")
    print("Delimiter detection: ENABLED")
    print("Unicode encoding support: ENABLED")
    print("Financial precision preservation: ENABLED")
    print("Formula detection: ENABLED")
    print("Resource limits: ENABLED")
    print("Source tracking: ENABLED")
    print("Evidence conversion: ENABLED")
    print("Real API calls: 0")
