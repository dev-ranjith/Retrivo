
import io
import zipfile

from dataclasses import replace
from unittest.mock import patch

import pytest

from openpyxl import Workbook

from backend.services.excel_security import (
    ExcelSecurityError,
    ExcelCoordinateError,
    ExcelStructureError,
    ExcelResourceLimitError,
    column_letters_to_index,
    parse_cell_reference,
    parse_row_index,
    parse_dimension_reference,
    inspect_worksheet_xml,
    validate_excel_security,
)

from backend.services.excel_extractor import (
    ExcelContentError,
    extract_excel_document,
    extract_excel_evidence,
)

from backend.services.document_validator import (
    DocumentValidationError,
    UnsupportedDocumentError,
)

from backend.models.document import DocumentStatus

import backend.services.excel_security as security


# ============================================================
# TEST HELPERS
# ============================================================

WORKSHEET_PATH = "xl/worksheets/sheet1.xml"

NAMESPACE = (
    "http://schemas.openxmlformats.org/"
    "spreadsheetml/2006/main"
)


def worksheet_xml(
    rows="",
    dimension="A1:B2",
):

    dimension_xml = (
        f'<dimension ref="{dimension}"/>'
        if dimension is not None
        else ""
    )

    return (
        f'<worksheet xmlns="{NAMESPACE}">'
        f'{dimension_xml}'
        f'<sheetData>{rows}</sheetData>'
        '</worksheet>'
    ).encode("utf-8")


def workbook_to_bytes(workbook):

    buffer = io.BytesIO()

    workbook.save(buffer)
    workbook.close()

    return buffer.getvalue()


def modify_archive(
    original,
    replacements,
):

    output = io.BytesIO()

    with zipfile.ZipFile(
        io.BytesIO(original),
        "r",
    ) as source:

        with zipfile.ZipFile(
            output,
            "w",
            compression=zipfile.ZIP_DEFLATED,
        ) as target:

            for name in source.namelist():

                content = replacements.get(
                    name,
                    source.read(name),
                )

                if content is not None:

                    target.writestr(
                        name,
                        content,
                    )

            for name, content in replacements.items():

                if (
                    name not in source.namelist()
                    and content is not None
                ):

                    target.writestr(
                        name,
                        content,
                    )

    return output.getvalue()


def read_archive_part(
    original,
    path,
):

    with zipfile.ZipFile(
        io.BytesIO(original),
        "r",
    ) as archive:

        return archive.read(path)


@pytest.fixture
def valid_workbook():

    workbook = Workbook()

    sheet = workbook.active

    sheet.title = "Transactions"

    sheet.append(["Currency", "Amount"])
    sheet.append(["USD", 150])

    return workbook_to_bytes(workbook)


# ============================================================
# VALID COLUMN REFERENCES
# ============================================================

@pytest.mark.parametrize(
    "letters,expected",
    [
        ("A", 1),
        ("B", 2),
        ("Z", 26),
        ("AA", 27),
        ("AZ", 52),
        ("BA", 53),
        ("IV", 256),
        ("XFD", 16384),
    ],
)
def test_valid_column_reference(
    letters,
    expected,
):

    assert column_letters_to_index(
        letters
    ) == expected


@pytest.mark.parametrize(
    "letters",
    [
        "",
        "a",
        "AA1",
        "AAAA",
        "XFE",
        "ZZZ",
        "$A",
        " A",
        "A ",
        None,
        100,
    ],
)
def test_invalid_column_reference(letters):

    with pytest.raises(ExcelCoordinateError):

        column_letters_to_index(letters)


# ============================================================
# CELL COORDINATE VALIDATION
# ============================================================

@pytest.mark.parametrize(
    "reference,expected",
    [
        ("A1", (1, 1)),
        ("B2", (2, 2)),
        ("Z100", (100, 26)),
        ("AA100", (100, 27)),
        ("IV10000", (10000, 256)),
        ("XFD1048576", (1048576, 16384)),
    ],
)
def test_valid_cell_reference(
    reference,
    expected,
):

    assert parse_cell_reference(
        reference
    ) == expected


@pytest.mark.parametrize(
    "reference",
    [
        "",
        "A0",
        "A-1",
        "A01",
        "A1048577",
        "XFE1",
        "AAAA1",
        "a1",
        "$A$1",
        "1A",
        "A1:B2",
        " A1",
        "A1 ",
        "A999999999999999",
        "A\u0661",
        None,
        123,
    ],
)
def test_invalid_cell_reference(reference):

    with pytest.raises(ExcelCoordinateError):

        parse_cell_reference(reference)


# ============================================================
# ROW INDEX VALIDATION
# ============================================================

@pytest.mark.parametrize(
    "value,expected",
    [
        ("1", 1),
        ("100", 100),
        ("10000", 10000),
        ("1048576", 1048576),
    ],
)
def test_valid_row_index(
    value,
    expected,
):

    assert parse_row_index(value) == expected


@pytest.mark.parametrize(
    "value",
    [
        "",
        "0",
        "-1",
        "01",
        "1.5",
        "1048577",
        "99999999999999",
        " 1",
        "1 ",
        "\u0661",
        None,
        100,
    ],
)
def test_invalid_row_index(value):

    with pytest.raises(ExcelCoordinateError):

        parse_row_index(value)


# ============================================================
# WORKSHEET DIMENSION VALIDATION
# ============================================================

@pytest.mark.parametrize(
    "reference,expected",
    [
        ("A1", (1, 1, 1, 1)),
        ("A1:B2", (1, 1, 2, 2)),
        ("C3:D4", (3, 3, 4, 4)),
        ("AA10:AB20", (10, 27, 20, 28)),
        (
            "A1:XFD1048576",
            (1, 1, 1048576, 16384),
        ),
    ],
)
def test_valid_dimension_reference(
    reference,
    expected,
):

    assert parse_dimension_reference(
        reference
    ) == expected


@pytest.mark.parametrize(
    "reference",
    [
        "",
        "A0:B2",
        "B2:A1",
        "B1:A2",
        "A2:B1",
        "A1:B2:C3",
        "A1:",
        ":B2",
        "A1:XFE1",
        None,
    ],
)
def test_invalid_dimension_reference(reference):

    with pytest.raises(ExcelCoordinateError):

        parse_dimension_reference(reference)


# ============================================================
# VALID WORKSHEET STRUCTURE
# ============================================================

def test_valid_worksheet():

    content = worksheet_xml(
        '<row r="1">'
        '<c r="A1"/>'
        '<c r="B1"/>'
        '</row>'
        '<row r="2">'
        '<c r="A2"/>'
        '<c r="B2"/>'
        '</row>'
    )

    report = inspect_worksheet_xml(
        WORKSHEET_PATH,
        content,
    )

    assert report.physical_rows == 2
    assert report.physical_cells == 4

    assert report.maximum_row_index == 2
    assert report.maximum_column_index == 2

    assert report.estimated_expanded_cells == 4

    assert report.dimension_mismatch is False


def test_empty_worksheet():

    report = inspect_worksheet_xml(
        WORKSHEET_PATH,
        worksheet_xml(
            "",
            dimension="A1",
        ),
    )

    assert report.physical_rows == 0
    assert report.physical_cells == 0
    assert report.estimated_expanded_cells == 0


def test_worksheet_without_dimension():

    report = inspect_worksheet_xml(
        WORKSHEET_PATH,
        worksheet_xml(
            '<row r="1"><c r="A1"/></row>',
            dimension=None,
        ),
    )

    assert report.declared_dimension is None

    assert report.physical_cells == 1


def test_valid_sparse_worksheet():

    report = inspect_worksheet_xml(
        WORKSHEET_PATH,
        worksheet_xml(
            '<row r="100"><c r="C100"/></row>',
            dimension="C100",
        ),
    )

    assert report.physical_cells == 1

    assert report.maximum_row_index == 100

    assert report.maximum_column_index == 3

    assert report.estimated_expanded_cells == 300

    assert not report.dimension_mismatch


def test_dimension_mismatch():

    report = inspect_worksheet_xml(
        WORKSHEET_PATH,
        worksheet_xml(
            '<row r="1"><c r="A1"/></row>',
            dimension="A1:B2",
        ),
    )

    assert report.dimension_mismatch


# ============================================================
# MALFORMED WORKSHEET STRUCTURE
# ============================================================

@pytest.mark.parametrize(
    "rows,expected_error",
    [
        (
            '<row r="0"><c r="A1"/></row>',
            ExcelCoordinateError,
        ),
        (
            '<row><c r="A1"/></row>',
            ExcelCoordinateError,
        ),
        (
            '<row r="1"><c/></row>',
            ExcelCoordinateError,
        ),
        (
            '<row r="1"><c r="A0"/></row>',
            ExcelCoordinateError,
        ),
        (
            '<row r="1"><c r="XFE1"/></row>',
            ExcelCoordinateError,
        ),
        (
            '<row r="1048577"/>',
            ExcelCoordinateError,
        ),
        (
            '<row r="1"><c r="A2"/></row>',
            ExcelStructureError,
        ),
        (
            '<row r="1"><c r="A1"/><c r="A1"/></row>',
            ExcelStructureError,
        ),
        (
            '<row r="1"><c r="B1"/><c r="A1"/></row>',
            ExcelStructureError,
        ),
        (
            '<row r="1"/><row r="1"/>',
            ExcelStructureError,
        ),
        (
            '<row r="2"/><row r="1"/>',
            ExcelStructureError,
        ),
        (
            '<unexpected/>',
            ExcelStructureError,
        ),
        (
            '<row r="1"><unexpected/></row>',
            ExcelStructureError,
        ),
    ],
)
def test_malformed_worksheet_structure(
    rows,
    expected_error,
):

    with pytest.raises(expected_error):

        inspect_worksheet_xml(
            WORKSHEET_PATH,
            worksheet_xml(rows),
        )


@pytest.mark.parametrize(
    "content",
    [
        b"",
        b"<worksheet>",
        b"<invalid/>",
        b"not xml",
        (
            f'<worksheet xmlns="{NAMESPACE}">'
            '</worksheet>'
        ).encode("utf-8"),
        (
            f'<worksheet xmlns="{NAMESPACE}">'
            '<sheetData/><sheetData/>'
            '</worksheet>'
        ).encode("utf-8"),
        (
            f'<worksheet xmlns="{NAMESPACE}">'
            '<dimension ref="A1"/>'
            '<dimension ref="B2"/>'
            '<sheetData/>'
            '</worksheet>'
        ).encode("utf-8"),
    ],
)
def test_invalid_worksheet_xml(content):

    with pytest.raises(ExcelStructureError):

        inspect_worksheet_xml(
            WORKSHEET_PATH,
            content,
        )


def test_dtd_rejected():

    content = (
        '<!DOCTYPE worksheet>'
        f'<worksheet xmlns="{NAMESPACE}">'
        '<sheetData/>'
        '</worksheet>'
    ).encode("utf-8")

    with pytest.raises(ExcelStructureError):

        inspect_worksheet_xml(
            WORKSHEET_PATH,
            content,
        )


# ============================================================
# RESOURCE EXHAUSTION PROTECTION
# ============================================================

@pytest.mark.parametrize(
    "rows,dimension",
    [
        (
            '<row r="10001"><c r="A10001"/></row>',
            "A1",
        ),
        (
            '<row r="1"><c r="IW1"/></row>',
            "A1",
        ),
        (
            '<row r="10000"><c r="IV10000"/></row>',
            "A1",
        ),
        (
            '<row r="1"><c r="A1"/></row>',
            "A1:XFD1048576",
        ),
        (
            '<row r="1"><c r="A1"/></row>',
            "A1:IV10000",
        ),
    ],
)
def test_unsafe_resource_coordinates(
    rows,
    dimension,
):

    with pytest.raises(ExcelResourceLimitError):

        inspect_worksheet_xml(
            WORKSHEET_PATH,
            worksheet_xml(
                rows,
                dimension,
            ),
        )


def test_physical_row_limit(monkeypatch):

    monkeypatch.setattr(
        security,
        "MAX_PHYSICAL_ROWS",
        2,
    )

    with pytest.raises(ExcelResourceLimitError):

        inspect_worksheet_xml(
            WORKSHEET_PATH,
            worksheet_xml(
                '<row r="1"/>'
                '<row r="2"/>'
                '<row r="3"/>',
            ),
        )


def test_physical_cell_limit(monkeypatch):

    monkeypatch.setattr(
        security,
        "MAX_PHYSICAL_CELLS",
        2,
    )

    with pytest.raises(ExcelResourceLimitError):

        inspect_worksheet_xml(
            WORKSHEET_PATH,
            worksheet_xml(
                '<row r="1">'
                '<c r="A1"/>'
                '<c r="B1"/>'
                '<c r="C1"/>'
                '</row>',
            ),
        )


def test_worksheet_xml_size_limit(monkeypatch):

    monkeypatch.setattr(
        security,
        "MAX_WORKSHEET_XML_BYTES",
        20,
    )

    with pytest.raises(ExcelResourceLimitError):

        inspect_worksheet_xml(
            WORKSHEET_PATH,
            worksheet_xml(),
        )


def test_total_workbook_cell_limit(
    monkeypatch,
    valid_workbook,
):

    monkeypatch.setattr(
        security,
        "MAX_TOTAL_PHYSICAL_CELLS",
        2,
    )

    with pytest.raises(ExcelResourceLimitError):

        validate_excel_security(
            "limit.xlsx",
            valid_workbook,
        )


def test_workbook_expansion_limit(
    monkeypatch,
):

    workbook = Workbook()

    workbook.active["B2"] = "First"

    workbook.create_sheet(
        "Second"
    )["B2"] = "Second"

    content = workbook_to_bytes(workbook)

    monkeypatch.setattr(
        security,
        "MAX_TOTAL_EXPANDED_CELLS",
        6,
    )

    with pytest.raises(ExcelResourceLimitError):

        validate_excel_security(
            "expansion.xlsx",
            content,
        )


def test_worksheet_count_limit(monkeypatch):

    workbook = Workbook()

    workbook.active["A1"] = "First"

    workbook.create_sheet(
        "Second"
    )["A1"] = "Second"

    content = workbook_to_bytes(workbook)

    monkeypatch.setattr(
        security,
        "MAX_WORKSHEET_FILES",
        1,
    )

    with pytest.raises(ExcelResourceLimitError):

        validate_excel_security(
            "sheets.xlsx",
            content,
        )


# ============================================================
# WORKBOOK PACKAGE SECURITY
# ============================================================

def test_valid_workbook_security(valid_workbook):

    report = validate_excel_security(
        "valid.xlsx",
        valid_workbook,
    )

    assert report.security_passed

    assert report.worksheet_count == 1

    assert report.total_physical_rows == 2

    assert report.total_physical_cells == 4

    assert report.total_estimated_expanded_cells == 4

    assert report.dimension_mismatches == 0


def test_multiple_worksheet_security():

    workbook = Workbook()

    workbook.active.append(
        ["USD", 150]
    )

    workbook.create_sheet(
        "International"
    ).append(
        ["JPY", 15000]
    )

    report = validate_excel_security(
        "international.xlsx",
        workbook_to_bytes(workbook),
    )

    assert report.security_passed

    assert report.worksheet_count == 2

    assert report.total_physical_cells == 4


def test_undeclared_worksheet_part(valid_workbook):

    content = modify_archive(
        valid_workbook,
        {
            "xl/worksheets/undeclared.xml":
                worksheet_xml(),
        },
    )

    with pytest.raises(ExcelStructureError):

        validate_excel_security(
            "undeclared.xlsx",
            content,
        )


def test_missing_worksheet_part(valid_workbook):

    content = modify_archive(
        valid_workbook,
        {
            WORKSHEET_PATH: None,
        },
    )

    with pytest.raises(ExcelStructureError):

        validate_excel_security(
            "missing.xlsx",
            content,
        )


def test_missing_workbook_relationships(
    valid_workbook,
):

    content = modify_archive(
        valid_workbook,
        {
            "xl/_rels/workbook.xml.rels": None,
        },
    )

    with pytest.raises(ExcelStructureError):

        validate_excel_security(
            "missing_relationships.xlsx",
            content,
        )


def test_unvalidated_relationship_target(
    valid_workbook,
):

    path = "xl/_rels/workbook.xml.rels"

    original = read_archive_part(
        valid_workbook,
        path,
    )

    modified = original.replace(
        b"worksheets/sheet1.xml",
        b"worksheets/unknown.xml",
    )

    assert modified != original

    content = modify_archive(
        valid_workbook,
        {path: modified},
    )

    with pytest.raises(ExcelStructureError):

        validate_excel_security(
            "relationship.xlsx",
            content,
        )


def test_invalid_workbook_signature():

    with pytest.raises(DocumentValidationError):

        validate_excel_security(
            "fake.xlsx",
            b"Not an Excel workbook",
        )


def test_unsupported_document_format():

    with pytest.raises(UnsupportedDocumentError):

        validate_excel_security(
            "refund.txt",
            b"Refund pending",
        )


# ============================================================
# PRE-PARSER SECURITY INTEGRATION
# ============================================================

@pytest.mark.parametrize(
    "rows,dimension,expected_error",
    [
        (
            '<row r="1"><c r="A0"/></row>',
            "A1",
            ExcelCoordinateError,
        ),
        (
            '<row r="10001"><c r="A10001"/></row>',
            "A1",
            ExcelResourceLimitError,
        ),
        (
            '<row r="1"><c r="XFD1"/></row>',
            "A1",
            ExcelResourceLimitError,
        ),
        (
            '<row r="1"/><row r="1"/>',
            "A1",
            ExcelStructureError,
        ),
        (
            '<row r="1"><c r="A1"/><c r="A1"/></row>',
            "A1",
            ExcelStructureError,
        ),
        (
            '<row r="2"/><row r="1"/>',
            "A1",
            ExcelStructureError,
        ),
        (
            '<row r="1"><c r="A2"/></row>',
            "A1",
            ExcelStructureError,
        ),
        (
            '<row r="10000"><c r="IV10000"/></row>',
            "A1",
            ExcelResourceLimitError,
        ),
        (
            '<row r="1"><c r="A1"/></row>',
            "A1:XFD1048576",
            ExcelResourceLimitError,
        ),
    ],
)
def test_unsafe_workbook_blocked_before_parser(
    valid_workbook,
    rows,
    dimension,
    expected_error,
):

    content = modify_archive(
        valid_workbook,
        {
            WORKSHEET_PATH: worksheet_xml(
                rows,
                dimension,
            ),
        },
    )

    with patch(
        "backend.services.excel_extractor.load_workbook"
    ) as mocked_loader:

        with pytest.raises(expected_error):

            extract_excel_document(
                "unsafe.xlsx",
                content,
            )

        mocked_loader.assert_not_called()


def test_security_exception_is_not_ignored(
    valid_workbook,
):

    with patch(
        "backend.services.excel_extractor.validate_excel_security",
        side_effect=ExcelSecurityError(
            "Synthetic security rejection."
        ),
    ):

        with patch(
            "backend.services.excel_extractor.load_workbook"
        ) as mocked_loader:

            with pytest.raises(ExcelSecurityError):

                extract_excel_document(
                    "rejected.xlsx",
                    valid_workbook,
                )

            mocked_loader.assert_not_called()


def test_unsuccessful_security_report(
    valid_workbook,
):

    report = validate_excel_security(
        "valid.xlsx",
        valid_workbook,
    )

    rejected_report = replace(
        report,
        security_passed=False,
    )

    with patch(
        "backend.services.excel_extractor.validate_excel_security",
        return_value=rejected_report,
    ):

        with patch(
            "backend.services.excel_extractor.load_workbook"
        ) as mocked_loader:

            with pytest.raises(ExcelStructureError):

                extract_excel_document(
                    "valid.xlsx",
                    valid_workbook,
                )

            mocked_loader.assert_not_called()


def test_security_fingerprint_mismatch(
    valid_workbook,
):

    report = validate_excel_security(
        "valid.xlsx",
        valid_workbook,
    )

    modified_report = replace(
        report,
        file_hash="0" * 64,
    )

    with patch(
        "backend.services.excel_extractor.validate_excel_security",
        return_value=modified_report,
    ):

        with patch(
            "backend.services.excel_extractor.load_workbook"
        ) as mocked_loader:

            with pytest.raises(ExcelStructureError):

                extract_excel_document(
                    "valid.xlsx",
                    valid_workbook,
                )

            mocked_loader.assert_not_called()


# ============================================================
# DIMENSION MISMATCH INTEGRATION
# ============================================================

@pytest.fixture
def mismatched_workbook(valid_workbook):

    content = worksheet_xml(
        '<row r="1">'
        '<c r="A1" t="inlineStr">'
        '<is><t>USD</t></is>'
        '</c>'
        '</row>'
        '<row r="2">'
        '<c r="A2" t="n">'
        '<v>150</v>'
        '</c>'
        '</row>',
        dimension="A1:A1",
    )

    return modify_archive(
        valid_workbook,
        {WORKSHEET_PATH: content},
    )


def test_dimension_mismatch_marks_partial(
    mismatched_workbook,
):

    result = extract_excel_document(
        "mismatch.xlsx",
        mismatched_workbook,
    )

    assert result.status == DocumentStatus.PARTIAL

    assert not result.ready_for_analysis

    assert result.metadata.extraction_complete is False

    assert any(
        warning.code == "WORKSHEET_DIMENSION_MISMATCH"
        for warning in result.warnings
    )


def test_dimension_mismatch_preserves_actual_data(
    mismatched_workbook,
):

    result = extract_excel_document(
        "mismatch.xlsx",
        mismatched_workbook,
    )

    assert result.tables[0].rows == [
        ["USD"],
        ["150"],
    ]


def test_dimension_mismatch_evidence_blocked(
    mismatched_workbook,
):

    with pytest.raises(ExcelContentError):

        extract_excel_evidence(
            "mismatch.xlsx",
            mismatched_workbook,
        )


def test_dimension_warning_source(
    mismatched_workbook,
):

    result = extract_excel_document(
        "mismatch.xlsx",
        mismatched_workbook,
    )

    warning = next(
        warning
        for warning in result.warnings
        if warning.code == "WORKSHEET_DIMENSION_MISMATCH"
    )

    assert warning.source.source_path == (
        WORKSHEET_PATH
    )


# ============================================================
# VALID EXTRACTION REGRESSION
# ============================================================

def test_valid_document_still_extracts(
    valid_workbook,
):

    result = extract_excel_document(
        "valid.xlsx",
        valid_workbook,
    )

    assert result.status == DocumentStatus.COMPLETED

    assert result.ready_for_analysis

    assert result.tables[0].rows == [
        ["Currency", "Amount"],
        ["USD", "150"],
    ]


def test_valid_evidence_still_extracts(
    valid_workbook,
):

    evidence = extract_excel_evidence(
        "valid.xlsx",
        valid_workbook,
    )

    assert evidence.extracted_text

    assert evidence.verified is False

    assert evidence.metadata.extraction_complete


def test_security_integration_report(
    valid_workbook,
):

    report = validate_excel_security(
        "valid.xlsx",
        valid_workbook,
    )

    result = extract_excel_document(
        "valid.xlsx",
        valid_workbook,
    )

    assert report.security_passed

    assert result.ready_for_analysis

    assert report.file_hash == result.file_hash

    print("\nRETRIVO EXCEL SECURITY REPORT")

    print("Coordinate validation: ENABLED")
    print("Worksheet structure validation: ENABLED")
    print("Resource limit protection: ENABLED")
    print("Worksheet package validation: ENABLED")
    print("Pre-parser security gate: ENABLED")
    print("Fingerprint validation: ENABLED")
    print("Dimension mismatch detection: ENABLED")
    print("Incomplete evidence protection: ENABLED")
    print("Real API calls: 0")
