
import csv
import hashlib
import io

from dataclasses import replace
from unittest.mock import patch

import pytest

import backend.services.csv_security as security

from backend.services.csv_security import (
    CSVSecurityError,
    CSVResourceLimitError,
    CSVStructureError,
    CSVDelimiterError,
    CSVSecurityReport,
    CSVSecurityValidator,
    validate_csv_security,
    validate_text_resources,
    inspect_csv_structure,
    select_secure_delimiter,
    normalize_formula_prefix,
    is_unsafe_formula,
)

from backend.services.csv_extractor import (
    extract_csv_document,
    extract_csv_evidence,
    CSVContentError,
)

from backend.services.document_validator import (
    DocumentValidationError,
    UnsupportedDocumentError,
)

from backend.models.document import DocumentStatus


# ============================================================
# TEST FIXTURES
# ============================================================

@pytest.fixture
def valid_csv():

    return (
        "Reference,Currency,Amount\n"
        "000123,USD,150.50\n"
        "000124,JPY,15000\n"
        "000125,KWD,12.345\n"
    ).encode("utf-8")


@pytest.fixture
def valid_report(valid_csv):

    return validate_csv_security(
        "transactions.csv",
        valid_csv,
    )


def validate(text, **kwargs):

    return validate_csv_security(
        "sample.csv",
        text.encode("utf-8"),
        **kwargs,
    )


def warning_codes(document):

    return {
        warning.code
        for warning in document.warnings
    }


# ============================================================
# BASIC SECURITY VALIDATION
# ============================================================

def test_valid_security_report(valid_report):

    assert isinstance(
        valid_report,
        CSVSecurityReport,
    )

    assert valid_report.security_passed

    assert valid_report.logical_rows == 4

    assert valid_report.total_cells == 12

    assert valid_report.maximum_columns == 3

    assert valid_report.delimiter == ","

    assert not valid_report.ambiguous_delimiter

    assert not valid_report.inconsistent_columns


def test_security_fingerprint(
    valid_csv,
    valid_report,
):

    assert valid_report.file_hash == (
        hashlib.sha256(valid_csv).hexdigest()
    )


def test_security_filename(valid_report):

    assert valid_report.filename == (
        "transactions.csv"
    )


def test_independent_validator(valid_csv):

    validator = CSVSecurityValidator()

    report = validator.validate(
        "transactions.csv",
        valid_csv,
    )

    assert report.security_passed


def test_wrong_document_format():

    with pytest.raises(UnsupportedDocumentError):

        validate_csv_security(
            "sample.txt",
            b"A,B\n1,2",
        )


@pytest.mark.parametrize(
    "content",
    [
        b"",
        b"   ",
        b"\xff\xff\xff",
        b"A,B\n1,\x002",
    ],
)
def test_invalid_document_content(content):

    with pytest.raises(DocumentValidationError):

        validate_csv_security(
            "invalid.csv",
            content,
        )


# ============================================================
# DELIMITER SECURITY
# ============================================================

@pytest.mark.parametrize(
    "delimiter",
    [",", ";", "\t", "|"],
)
def test_supported_delimiters(delimiter):

    report = validate(
        f"A{delimiter}B\n1{delimiter}2"
    )

    assert report.delimiter == delimiter

    assert not report.ambiguous_delimiter


@pytest.mark.parametrize(
    "delimiter",
    [":", "/", "#", "", "||"],
)
def test_unsupported_delimiters(delimiter):

    with pytest.raises(CSVDelimiterError):

        inspect_csv_structure(
            "A,B\n1,2",
            delimiter,
        )


def test_european_decimal_format():

    report = validate(
        "Currency;Amount\nEUR;150,50"
    )

    assert report.delimiter == ";"

    assert not report.ambiguous_delimiter


@pytest.mark.parametrize(
    "content",
    [
        "A,B;C\n1,2;3",
        "A,B|C\n1,2|3",
        "A;B|C\n1;2|3",
        "A,B\tC\n1,2\t3",
    ],
)
def test_ambiguous_delimiters(content):

    report = validate(content)

    assert report.ambiguous_delimiter

    assert len(
        report.delimiter_candidates
    ) >= 2


@pytest.mark.parametrize(
    "delimiter",
    [",", ";"],
)
def test_explicit_delimiter(delimiter):

    report = validate(
        "A,B;C\n1,2;3",
        delimiter=delimiter,
    )

    assert report.delimiter == delimiter

    assert not report.ambiguous_delimiter

    assert report.delimiter_candidates == (
        delimiter,
    )


def test_single_column_document():

    report = validate(
        "Reference\n000123\n000124"
    )

    assert report.maximum_columns == 1

    assert report.total_cells == 3

    assert not report.ambiguous_delimiter


def test_inconsistent_columns():

    report = validate(
        "A,B,C\n1,2,3\n4,5"
    )

    assert report.inconsistent_columns


def test_delimiter_resource_conflict(
    monkeypatch,
):

    monkeypatch.setattr(
        security,
        "MAX_COLUMNS_PER_ROW",
        3,
    )

    report = validate(
        "A,B,C,D;E\n1,2,3,4;5"
    )

    assert report.ambiguous_delimiter


# ============================================================
# QUOTATION STRUCTURE
# ============================================================

@pytest.mark.parametrize(
    "content",
    [
        'A,B\n"Unclosed,100',
        'A,B\n"Value"unexpected,100',
        'A,B\nVal"ue,100',
        'A,B\n"Value" ,100',
        'A,B\n"Value',
    ],
)
def test_malformed_quotation(content):

    with pytest.raises(CSVStructureError):

        inspect_csv_structure(
            content,
            ",",
        )


def test_quoted_delimiter():

    report = inspect_csv_structure(
        'Merchant,Amount\n"Sample, Store",150',
        ",",
    )

    assert report.logical_rows == 2

    assert report.total_cells == 4


def test_escaped_quotation():

    report = inspect_csv_structure(
        'Issue,Amount\n"Merchant said ""pending""",150',
        ",",
    )

    assert report.logical_rows == 2

    assert report.total_cells == 4


def test_empty_quoted_field():

    report = inspect_csv_structure(
        'A,B\n"",100',
        ",",
    )

    assert report.logical_rows == 2

    assert report.total_cells == 4


def test_multiline_quoted_field():

    report = inspect_csv_structure(
        'Issue,Amount\n"Refund\npending",150',
        ",",
    )

    assert report.logical_rows == 2

    assert report.total_cells == 4


def test_trailing_empty_field():

    report = inspect_csv_structure(
        "A,B,C\n1,2,",
        ",",
    )

    assert report.total_cells == 6

    assert report.maximum_columns == 3


def test_blank_record():

    report = inspect_csv_structure(
        "A,B\n1,2\n\n3,4",
        ",",
    )

    assert report.logical_rows == 4

    assert report.nonempty_rows == 3

    assert report.total_cells == 6


@pytest.mark.parametrize(
    "newline",
    ["\n", "\r\n", "\r"],
)
def test_line_endings(newline):

    report = inspect_csv_structure(
        f"A,B{newline}1,2{newline}",
        ",",
    )

    assert report.logical_rows == 2

    assert report.total_cells == 4


# ============================================================
# UNICODE FORMULA DETECTION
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
        "\u200b=1+1",
        "\u200c=1+1",
        "\u200d=1+1",
        "\u202e=1+1",
        "\u2060=1+1",
        "\ufeff=1+1",
        "\u00a0=1+1",
        "\u0301=1+1",
        "\uff1d1+1",
        "\uff0bSUM(A1:A2)",
        "\uff0dSUM(A1:A2)",
        "\uff20SUM(A1:A2)",
    ],
)
def test_unsafe_formula_prefixes(value):

    assert is_unsafe_formula(value)


@pytest.mark.parametrize(
    "value",
    [
        "",
        " ",
        None,
        100,
        "USD",
        "Refund pending",
        "000123",
        "-100",
        "-150.50",
        "-150,50",
        "-0.50",
        "-1e3",
        "-1.5E-3",
        "150.50",
        "2026-12-09",
        "09/12/2026",
    ],
)
def test_legitimate_values(value):

    assert not is_unsafe_formula(value)


def test_unicode_normalization():

    assert normalize_formula_prefix(
        "\u200b\uff1d1+1"
    ) == "=1+1"


def test_formula_source_location():

    report = validate(
        "Reference,Amount\n001,=1+1"
    )

    assert report.formula_cells == 1

    location = report.formula_locations[0]

    assert location.row_number == 2

    assert location.column_number == 2


def test_multiple_formula_locations():

    report = validate(
        "A,B\n=1+1,=2+2\n3,=3+3"
    )

    assert report.formula_cells == 3

    assert [
        (
            location.row_number,
            location.column_number,
        )
        for location in report.formula_locations
    ] == [
        (2, 1),
        (2, 2),
        (3, 2),
    ]


def test_formula_location_limit(monkeypatch):

    monkeypatch.setattr(
        security,
        "MAX_FORMULA_LOCATIONS",
        2,
    )

    report = validate(
        "A,B\n=1+1,=2+2\n=3+3,=4+4"
    )

    assert report.formula_cells == 4

    assert len(
        report.formula_locations
    ) == 2


# ============================================================
# RESOURCE LIMITS
# ============================================================

@pytest.mark.parametrize(
    "value",
    [None, 123, "", "   "],
)
def test_invalid_text_resources(value):

    with pytest.raises(CSVStructureError):

        validate_text_resources(value)


def test_decoded_character_limit(monkeypatch):

    monkeypatch.setattr(
        security,
        "MAX_DECODED_CHARACTERS",
        10,
    )

    with pytest.raises(CSVResourceLimitError):

        validate_text_resources("x" * 11)


def test_decoded_character_boundary(monkeypatch):

    monkeypatch.setattr(
        security,
        "MAX_DECODED_CHARACTERS",
        10,
    )

    assert validate_text_resources(
        "x" * 10
    ) == 1


def test_physical_line_limit(monkeypatch):

    monkeypatch.setattr(
        security,
        "MAX_PHYSICAL_LINES",
        2,
    )

    with pytest.raises(CSVResourceLimitError):

        validate_text_resources(
            "A\nB\nC"
        )


def test_physical_line_count_crlf():

    assert validate_text_resources(
        "A\r\nB\r\nC"
    ) == 3


def test_logical_row_limit(monkeypatch):

    monkeypatch.setattr(
        security,
        "MAX_LOGICAL_ROWS",
        2,
    )

    with pytest.raises(CSVResourceLimitError):

        inspect_csv_structure(
            "A\nB\nC",
            ",",
        )


def test_logical_row_boundary(monkeypatch):

    monkeypatch.setattr(
        security,
        "MAX_LOGICAL_ROWS",
        2,
    )

    report = inspect_csv_structure(
        "A\nB",
        ",",
    )

    assert report.logical_rows == 2


def test_column_limit(monkeypatch):

    monkeypatch.setattr(
        security,
        "MAX_COLUMNS_PER_ROW",
        3,
    )

    with pytest.raises(CSVResourceLimitError):

        inspect_csv_structure(
            "A,B,C,D",
            ",",
        )


def test_column_boundary(monkeypatch):

    monkeypatch.setattr(
        security,
        "MAX_COLUMNS_PER_ROW",
        3,
    )

    report = inspect_csv_structure(
        "A,B,C",
        ",",
    )

    assert report.maximum_columns == 3


def test_field_character_limit(monkeypatch):

    monkeypatch.setattr(
        security,
        "MAX_FIELD_CHARACTERS",
        5,
    )

    with pytest.raises(CSVResourceLimitError):

        inspect_csv_structure(
            "123456",
            ",",
        )


def test_field_character_boundary(monkeypatch):

    monkeypatch.setattr(
        security,
        "MAX_FIELD_CHARACTERS",
        5,
    )

    report = inspect_csv_structure(
        "12345",
        ",",
    )

    assert report.maximum_field_characters == 5


def test_quoted_field_character_limit(monkeypatch):

    monkeypatch.setattr(
        security,
        "MAX_FIELD_CHARACTERS",
        5,
    )

    with pytest.raises(CSVResourceLimitError):

        inspect_csv_structure(
            '"123456"',
            ",",
        )


def test_record_character_limit(monkeypatch):

    monkeypatch.setattr(
        security,
        "MAX_RECORD_CHARACTERS",
        10,
    )

    with pytest.raises(CSVResourceLimitError):

        inspect_csv_structure(
            "12345,67890",
            ",",
        )


def test_record_character_boundary(monkeypatch):

    monkeypatch.setattr(
        security,
        "MAX_RECORD_CHARACTERS",
        10,
    )

    report = inspect_csv_structure(
        "1234,56789",
        ",",
    )

    assert report.maximum_record_characters == 10


def test_total_cell_limit(monkeypatch):

    monkeypatch.setattr(
        security,
        "MAX_TOTAL_CELLS",
        5,
    )

    with pytest.raises(CSVResourceLimitError):

        inspect_csv_structure(
            "A,B\n1,2\n3,4",
            ",",
        )


def test_total_cell_boundary(monkeypatch):

    monkeypatch.setattr(
        security,
        "MAX_TOTAL_CELLS",
        6,
    )

    report = inspect_csv_structure(
        "A,B\n1,2\n3,4",
        ",",
    )

    assert report.total_cells == 6


# ============================================================
# UNICODE ENCODINGS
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
def test_unicode_encoding_security(encoding):

    content = (
        "Currency,Issue\nJPY,\u8fd4\u91d1\u5f85\u3061"
    ).encode(encoding)

    report = validate_csv_security(
        "international.csv",
        content,
    )

    assert report.security_passed

    assert report.total_cells == 4


@pytest.mark.parametrize(
    "text",
    [
        "\u0ba4\u0bae\u0bbf\u0bb4\u0bcd",
        "\u0939\u093f\u0928\u094d\u0926\u0940",
        "\u65e5\u672c\u8a9e",
        "\u4e2d\u6587",
        "\u0627\u0644\u0639\u0631\u0628\u064a\u0629",
        "\ud55c\uad6d\uc5b4",
    ],
)
def test_multilingual_security(text):

    report = validate(
        f"Language,Amount\n{text},100"
    )

    assert report.security_passed

    assert report.total_cells == 4

    assert not report.formula_cells


# ============================================================
# SECURITY GATE INTEGRATION
# ============================================================

@pytest.mark.parametrize(
    "content,error,delimiter",
    [
        (
            b'A,B\n"Unclosed,100',
            CSVStructureError,
            None,
        ),
        (
            b'A,B\n"Value"unexpected,100',
            CSVStructureError,
            None,
        ),
        (
            b'A,B\nVal"ue,100',
            CSVStructureError,
            None,
        ),
        (
            b"A:B\n1:2",
            CSVDelimiterError,
            ":",
        ),
        (
            b"x" * 20001,
            CSVResourceLimitError,
            ",",
        ),
        (
            b",".join([b"x"] * 257),
            CSVResourceLimitError,
            ",",
        ),
    ],
)
def test_unsafe_documents_blocked_before_parser(
    content,
    error,
    delimiter,
):

    with patch(
        "backend.services.csv_extractor.csv.reader"
    ) as mocked_reader:

        with pytest.raises(error):

            extract_csv_document(
                "unsafe.csv",
                content,
                delimiter=delimiter,
            )

        mocked_reader.assert_not_called()


def test_ambiguous_document_blocks_parser():

    with patch(
        "backend.services.csv_extractor.csv.reader"
    ) as mocked_reader:

        result = extract_csv_document(
            "ambiguous.csv",
            b"A,B;C\n1,2;3",
        )

        mocked_reader.assert_not_called()

    assert result.status == DocumentStatus.PARTIAL

    assert not result.ready_for_analysis

    assert not result.extracted_text

    assert not result.tables

    assert "AMBIGUOUS_CSV_DELIMITER" in (
        warning_codes(result)
    )


def test_explicit_delimiter_resolves_ambiguity():

    result = extract_csv_document(
        "ambiguous.csv",
        b"A,B;C\n1,2;3",
        delimiter=";",
    )

    assert result.ready_for_analysis

    assert result.tables[0].rows == [
        ["A,B", "C"],
        ["1,2", "3"],
    ]


def test_ambiguous_evidence_blocked():

    with pytest.raises(CSVContentError):

        extract_csv_evidence(
            "ambiguous.csv",
            b"A,B;C\n1,2;3",
        )


def test_explicit_delimiter_evidence_conversion():

    evidence = extract_csv_evidence(
        "ambiguous.csv",
        b"A,B;C\n1,2;3",
        delimiter=";",
    )

    assert evidence.extracted_text

    assert evidence.metadata.extraction_complete

    assert evidence.verified is False


# ============================================================
# FORMULA SECURITY INTEGRATION
# ============================================================

@pytest.mark.parametrize(
    "prefix",
    [
        "\u200b",
        "\u200d",
        "\u202e",
        "\u2060",
        "\ufeff",
        "\u00a0",
    ],
)
def test_hidden_formula_integration(prefix):

    value = prefix + "=1+1"

    content = (
        f"Reference,Amount\n001,{value}"
    ).encode("utf-8")

    result = extract_csv_document(
        "formula.csv",
        content,
    )

    assert result.status == DocumentStatus.PARTIAL

    assert not result.ready_for_analysis

    assert result.tables[0].rows[1][1] == value

    assert "POTENTIAL_CSV_FORMULA" in (
        warning_codes(result)
    )


def test_hidden_formula_evidence_blocked():

    content = (
        "Reference,Amount\n001,\u200b=1+1"
    ).encode("utf-8")

    with pytest.raises(CSVContentError):

        extract_csv_evidence(
            "formula.csv",
            content,
        )


def test_formula_after_extraction_limit(
    monkeypatch,
):

    import backend.services.csv_extractor as extractor

    monkeypatch.setattr(
        extractor,
        "MAX_ROWS",
        2,
    )

    result = extract_csv_document(
        "formula.csv",
        b"A,B\n1,2\n3,=1+1",
    )

    assert result.truncated

    assert not result.ready_for_analysis

    assert "POTENTIAL_CSV_FORMULA" in (
        warning_codes(result)
    )


# ============================================================
# FAIL-CLOSED SECURITY
# ============================================================

@pytest.mark.parametrize(
    "changes",
    [
        {"security_passed": False},
        {"file_hash": "0" * 64},
        {"filename": "different.csv"},
        {"delimiter": ":"},
    ],
)
def test_invalid_security_report_blocks_parser(
    valid_csv,
    valid_report,
    changes,
):

    invalid_report = replace(
        valid_report,
        **changes,
    )

    with patch(
        "backend.services.csv_extractor.validate_csv_security",
        return_value=invalid_report,
    ):

        with patch(
            "backend.services.csv_extractor.csv.reader"
        ) as mocked_reader:

            with pytest.raises(CSVStructureError):

                extract_csv_document(
                    "transactions.csv",
                    valid_csv,
                )

            mocked_reader.assert_not_called()


def test_explicit_delimiter_mismatch(
    valid_csv,
    valid_report,
):

    invalid_report = replace(
        valid_report,
        delimiter=";",
    )

    with patch(
        "backend.services.csv_extractor.validate_csv_security",
        return_value=invalid_report,
    ):

        with patch(
            "backend.services.csv_extractor.csv.reader"
        ) as mocked_reader:

            with pytest.raises(CSVStructureError):

                extract_csv_document(
                    "transactions.csv",
                    valid_csv,
                    delimiter=",",
                )

            mocked_reader.assert_not_called()


def test_security_exception_propagates(valid_csv):

    with patch(
        "backend.services.csv_extractor.validate_csv_security",
        side_effect=CSVSecurityError(
            "Synthetic security rejection."
        ),
    ):

        with patch(
            "backend.services.csv_extractor.csv.reader"
        ) as mocked_reader:

            with pytest.raises(CSVSecurityError):

                extract_csv_document(
                    "transactions.csv",
                    valid_csv,
                )

            mocked_reader.assert_not_called()


# ============================================================
# PARSER CONSISTENCY
# ============================================================

@pytest.mark.parametrize(
    "field",
    [
        "logical_rows",
        "total_cells",
        "formula_cells",
        "decoded_characters",
    ],
)
def test_security_report_count_mismatch(
    valid_csv,
    valid_report,
    field,
):

    invalid_report = replace(
        valid_report,
        **{
            field: getattr(
                valid_report,
                field,
            ) + 1
        },
    )

    with patch(
        "backend.services.csv_extractor.validate_csv_security",
        return_value=invalid_report,
    ):

        with pytest.raises(CSVStructureError):

            extract_csv_document(
                "transactions.csv",
                valid_csv,
            )


def test_encoding_mismatch(
    valid_csv,
    valid_report,
):

    invalid_report = replace(
        valid_report,
        encoding="utf-32",
    )

    with patch(
        "backend.services.csv_extractor.validate_csv_security",
        return_value=invalid_report,
    ):

        with pytest.raises(CSVStructureError):

            extract_csv_document(
                "transactions.csv",
                valid_csv,
            )


@pytest.mark.parametrize(
    "text",
    [
        "A,B\n1,2",
        "A,B\n1,2\n\n3,4",
        'A,B\n"Value, other",2',
        'A,B\n"Value\nother",2',
        'A,B\n"Value ""quoted""",2',
        'A,B\n"",2',
        "A,B\n1,",
        "A,B\r\n1,2\r\n",
        "A,B\r1,2\r",
    ],
)
def test_scanner_parser_agreement(text):

    report = inspect_csv_structure(
        text,
        ",",
    )

    rows = list(
        csv.reader(
            io.StringIO(
                text,
                newline="",
            ),
            delimiter=",",
            strict=True,
        )
    )

    assert report.logical_rows == len(rows)

    assert report.total_cells == sum(
        len(row)
        for row in rows
    )

    assert report.maximum_columns == max(
        len(row)
        for row in rows
    )


# ============================================================
# VALID EXTRACTION REGRESSION
# ============================================================

def test_valid_international_extraction(valid_csv):

    result = extract_csv_document(
        "transactions.csv",
        valid_csv,
    )

    assert result.ready_for_analysis

    assert result.status == DocumentStatus.COMPLETED

    assert result.tables[0].rows[1] == [
        "000123",
        "USD",
        "150.50",
    ]

    assert result.tables[0].rows[3] == [
        "000125",
        "KWD",
        "12.345",
    ]


def test_valid_evidence_conversion(valid_csv):

    evidence = extract_csv_evidence(
        "transactions.csv",
        valid_csv,
    )

    assert evidence.extracted_text

    assert evidence.metadata.extraction_complete

    assert evidence.verified is False


@pytest.mark.parametrize(
    "value",
    [
        "-100",
        "-150.50",
        "-0.50",
        "-1e3",
        "-1.5E-3",
    ],
)
def test_negative_financial_regression(value):

    content = (
        f"Currency,Amount\nUSD,{value}"
    ).encode("utf-8")

    result = extract_csv_document(
        "negative.csv",
        content,
    )

    assert result.ready_for_analysis

    assert result.tables[0].rows[1][1] == value


def test_multiline_and_blank_record_regression():

    result = extract_csv_document(
        "multiline.csv",
        b'Issue,Amount\r\n"Refund\r\npending",150\r\n\r\nOther,50',
    )

    assert result.ready_for_analysis

    assert result.tables[0].rows[1][0] == (
        "Refund\r\npending"
    )

    assert result.tables[0].rows[2] == [
        None,
        None,
    ]


def test_inconsistent_columns_remain_partial():

    result = extract_csv_document(
        "inconsistent.csv",
        b"A,B,C\n1,2,3\n4,5",
    )

    assert result.status == DocumentStatus.PARTIAL

    assert not result.ready_for_analysis

    assert result.tables[0].rows[2] == [
        "4",
        "5",
        None,
    ]


# ============================================================
# SECURITY INTEGRATION REPORT
# ============================================================

def test_security_integration_report(valid_csv):

    report = validate_csv_security(
        "transactions.csv",
        valid_csv,
    )

    document = extract_csv_document(
        "transactions.csv",
        valid_csv,
    )

    assert report.security_passed

    assert document.ready_for_analysis

    assert report.file_hash == document.file_hash

    print("\nRETRIVO CSV SECURITY REPORT")

    print("Document validation: ENABLED")
    print("Bounded structure scanner: ENABLED")
    print("Pre-parser security gate: ENABLED")
    print("Resource protection: ENABLED")
    print("Delimiter ambiguity detection: ENABLED")
    print("Unicode formula detection: ENABLED")
    print("Fingerprint verification: ENABLED")
    print("Parser consistency verification: ENABLED")
    print("Fail-closed security: ENABLED")
    print("Evidence readiness protection: ENABLED")
    print("Real API calls: 0")
