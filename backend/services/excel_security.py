
import io
import re
import zipfile

from dataclasses import dataclass

from defusedxml import ElementTree

from backend.services.document_validator import (
    validate_document,
    UnsafeDocumentError,
    UnsupportedDocumentError,
)

from backend.models.document import DocumentFormat


# ============================================================
# SECURITY LIMITS
# ============================================================

MAX_EXCEL_ROW_INDEX = 1048576
MAX_EXCEL_COLUMN_INDEX = 16384

MAX_SAFE_ROW_INDEX = 10000
MAX_SAFE_COLUMN_INDEX = 256

MAX_WORKSHEET_FILES = 50

MAX_PHYSICAL_ROWS = 10000
MAX_PHYSICAL_CELLS = 50000

MAX_TOTAL_PHYSICAL_CELLS = 100000
MAX_TOTAL_EXPANDED_CELLS = 250000

MAX_WORKSHEET_XML_BYTES = 10 * 1024 * 1024

MAX_CELL_REFERENCE_LENGTH = 12

SPREADSHEET_NAMESPACE = (
    "http://schemas.openxmlformats.org/"
    "spreadsheetml/2006/main"
)

S = "{" + SPREADSHEET_NAMESPACE + "}"

CELL_REFERENCE_PATTERN = re.compile(
    r"([A-Z]{1,3})([1-9][0-9]{0,6})",
    re.ASCII,
)

ROW_INDEX_PATTERN = re.compile(
    r"[1-9][0-9]{0,6}",
    re.ASCII,
)


# ============================================================
# SECURITY EXCEPTIONS
# ============================================================

class ExcelSecurityError(UnsafeDocumentError):
    pass


class ExcelCoordinateError(ExcelSecurityError):
    pass


class ExcelResourceLimitError(ExcelSecurityError):
    pass


class ExcelStructureError(ExcelSecurityError):
    pass


# ============================================================
# SECURITY REPORT MODELS
# ============================================================

@dataclass(frozen=True)
class WorksheetSecurityReport:

    source_path: str

    physical_rows: int

    physical_cells: int

    maximum_row_index: int

    maximum_column_index: int

    estimated_expanded_cells: int

    declared_dimension: str | None

    dimension_mismatch: bool


@dataclass(frozen=True)
class ExcelSecurityReport:

    filename: str

    file_hash: str

    worksheet_count: int

    total_physical_rows: int

    total_physical_cells: int

    total_estimated_expanded_cells: int

    dimension_mismatches: int

    worksheets: tuple[WorksheetSecurityReport, ...]

    security_passed: bool = True


# ============================================================
# COORDINATE VALIDATION
# ============================================================

def column_letters_to_index(letters: str) -> int:

    if not isinstance(letters, str):

        raise ExcelCoordinateError(
            "Invalid worksheet column reference."
        )

    if not re.fullmatch(
        r"[A-Z]{1,3}",
        letters,
        flags=re.ASCII,
    ):

        raise ExcelCoordinateError(
            "Invalid worksheet column reference."
        )

    index = 0

    for character in letters:

        index = (
            index * 26
            + ord(character)
            - ord("A")
            + 1
        )

    if index > MAX_EXCEL_COLUMN_INDEX:

        raise ExcelCoordinateError(
            "Column exceeds the Excel format limit."
        )

    return index


def parse_cell_reference(
    reference: str,
) -> tuple[int, int]:

    if not isinstance(reference, str):

        raise ExcelCoordinateError(
            "Missing or invalid cell reference."
        )

    if len(reference) > MAX_CELL_REFERENCE_LENGTH:

        raise ExcelCoordinateError(
            "Cell reference exceeds the allowed length."
        )

    match = CELL_REFERENCE_PATTERN.fullmatch(
        reference
    )

    if match is None:

        raise ExcelCoordinateError(
            "Malformed worksheet cell reference."
        )

    column_letters, row_text = match.groups()

    column_index = column_letters_to_index(
        column_letters
    )

    row_index = int(row_text)

    if row_index > MAX_EXCEL_ROW_INDEX:

        raise ExcelCoordinateError(
            "Row exceeds the Excel format limit."
        )

    return row_index, column_index


def parse_row_index(value: str) -> int:

    if not isinstance(value, str):

        raise ExcelCoordinateError(
            "Missing worksheet row index."
        )

    if ROW_INDEX_PATTERN.fullmatch(value) is None:

        raise ExcelCoordinateError(
            "Malformed worksheet row index."
        )

    row_index = int(value)

    if row_index > MAX_EXCEL_ROW_INDEX:

        raise ExcelCoordinateError(
            "Row exceeds the Excel format limit."
        )

    return row_index


def enforce_safe_coordinates(
    row_index: int,
    column_index: int,
):

    if row_index > MAX_SAFE_ROW_INDEX:

        raise ExcelResourceLimitError(
            "Worksheet row index exceeds "
            "Retrivo's safe processing limit."
        )

    if column_index > MAX_SAFE_COLUMN_INDEX:

        raise ExcelResourceLimitError(
            "Worksheet column index exceeds "
            "Retrivo's safe processing limit."
        )


# ============================================================
# DIMENSION VALIDATION
# ============================================================

def parse_dimension_reference(
    reference: str,
) -> tuple[int, int, int, int]:

    if not isinstance(reference, str):

        raise ExcelCoordinateError(
            "Invalid worksheet dimension."
        )

    parts = reference.split(":")

    if len(parts) == 1:

        start_row, start_column = (
            parse_cell_reference(parts[0])
        )

        return (
            start_row,
            start_column,
            start_row,
            start_column,
        )

    if len(parts) != 2:

        raise ExcelCoordinateError(
            "Malformed worksheet dimension."
        )

    start_row, start_column = (
        parse_cell_reference(parts[0])
    )

    end_row, end_column = (
        parse_cell_reference(parts[1])
    )

    if (
        end_row < start_row
        or end_column < start_column
    ):

        raise ExcelCoordinateError(
            "Worksheet dimension has reversed coordinates."
        )

    return (
        start_row,
        start_column,
        end_row,
        end_column,
    )


# ============================================================
# WORKSHEET SECURITY INSPECTION
# ============================================================

def inspect_worksheet_xml(
    source_path: str,
    xml_bytes: bytes,
) -> WorksheetSecurityReport:

    if len(xml_bytes) > MAX_WORKSHEET_XML_BYTES:

        raise ExcelResourceLimitError(
            "Worksheet XML exceeds the safe size limit."
        )

    try:

        root = ElementTree.fromstring(
            xml_bytes,
            forbid_dtd=True,
            forbid_entities=True,
            forbid_external=True,
        )

    except Exception as error:

        raise ExcelStructureError(
            "Worksheet XML could not be safely parsed."
        ) from error

    if root.tag != S + "worksheet":

        raise ExcelStructureError(
            "Invalid or unsupported worksheet XML root."
        )

    sheet_data_elements = root.findall(
        S + "sheetData"
    )

    if len(sheet_data_elements) != 1:

        raise ExcelStructureError(
            "Worksheet must contain exactly one "
            "sheetData element."
        )

    sheet_data = sheet_data_elements[0]

    physical_rows = 0
    physical_cells = 0

    maximum_row_index = 0
    maximum_column_index = 0

    minimum_cell_row = None
    minimum_cell_column = None

    previous_row_index = 0

    for row_element in sheet_data:

        if row_element.tag != S + "row":

            raise ExcelStructureError(
                "Unexpected worksheet row structure."
            )

        physical_rows += 1

        if physical_rows > MAX_PHYSICAL_ROWS:

            raise ExcelResourceLimitError(
                "Worksheet contains too many physical rows."
            )

        row_index = parse_row_index(
            row_element.attrib.get("r")
        )

        enforce_safe_coordinates(
            row_index,
            1,
        )

        if row_index <= previous_row_index:

            raise ExcelStructureError(
                "Duplicate or unordered worksheet row index."
            )

        previous_row_index = row_index

        maximum_row_index = max(
            maximum_row_index,
            row_index,
        )

        previous_column_index = 0

        for cell_element in row_element:

            if cell_element.tag == S + "extLst":

                continue

            if cell_element.tag != S + "c":

                raise ExcelStructureError(
                    "Unexpected worksheet cell structure."
                )

            physical_cells += 1

            if physical_cells > MAX_PHYSICAL_CELLS:

                raise ExcelResourceLimitError(
                    "Worksheet contains too many physical cells."
                )

            cell_row, cell_column = (
                parse_cell_reference(
                    cell_element.attrib.get("r")
                )
            )

            enforce_safe_coordinates(
                cell_row,
                cell_column,
            )

            if cell_row != row_index:

                raise ExcelStructureError(
                    "Cell reference does not match "
                    "its containing row."
                )

            if cell_column <= previous_column_index:

                raise ExcelStructureError(
                    "Duplicate or unordered worksheet cell."
                )

            previous_column_index = cell_column

            maximum_column_index = max(
                maximum_column_index,
                cell_column,
            )

            if minimum_cell_row is None:

                minimum_cell_row = cell_row

            else:

                minimum_cell_row = min(
                    minimum_cell_row,
                    cell_row,
                )

            if minimum_cell_column is None:

                minimum_cell_column = cell_column

            else:

                minimum_cell_column = min(
                    minimum_cell_column,
                    cell_column,
                )

    estimated_expanded_cells = (
        maximum_row_index
        * maximum_column_index
    )

    if (
        estimated_expanded_cells
        > MAX_TOTAL_EXPANDED_CELLS
    ):

        raise ExcelResourceLimitError(
            "Sparse worksheet expansion exceeds "
            "the safe processing limit."
        )

    # Validate the declared dimension independently.
    # It must never determine the actual extraction size.

    declared_dimension = None

    dimension_mismatch = False

    dimension_elements = root.findall(
        S + "dimension"
    )

    if len(dimension_elements) > 1:

        raise ExcelStructureError(
            "Worksheet contains duplicate dimensions."
        )

    if dimension_elements:

        declared_dimension = (
            dimension_elements[0].attrib.get("ref")
        )

        (
            start_row,
            start_column,
            end_row,
            end_column,
        ) = parse_dimension_reference(
            declared_dimension
        )

        enforce_safe_coordinates(
            end_row,
            end_column,
        )

        declared_expanded_cells = (
            end_row * end_column
        )

        if (
            declared_expanded_cells
            > MAX_TOTAL_EXPANDED_CELLS
        ):

            raise ExcelResourceLimitError(
                "Declared worksheet dimension exceeds "
                "the safe expansion limit."
            )

        if physical_cells > 0:

            dimension_mismatch = (
                start_row != minimum_cell_row
                or start_column != minimum_cell_column
                or end_row != maximum_row_index
                or end_column != maximum_column_index
            )

    return WorksheetSecurityReport(
        source_path=source_path,
        physical_rows=physical_rows,
        physical_cells=physical_cells,
        maximum_row_index=maximum_row_index,
        maximum_column_index=maximum_column_index,
        estimated_expanded_cells=(
            estimated_expanded_cells
        ),
        declared_dimension=declared_dimension,
        dimension_mismatch=dimension_mismatch,
    )


# ============================================================
# WORKBOOK SECURITY ENGINE
# ============================================================

class ExcelSecurityValidator:

    def validate(
        self,
        filename: str,
        file_bytes: bytes,
    ) -> ExcelSecurityReport:

        validation = validate_document(
            filename,
            file_bytes,
        )

        if (
            validation.document_format
            != DocumentFormat.XLSX
        ):

            raise UnsupportedDocumentError(
                "Excel security validation requires XLSX."
            )

        reports = []

        total_physical_rows = 0
        total_physical_cells = 0
        total_expanded_cells = 0

        with zipfile.ZipFile(
            io.BytesIO(file_bytes),
            "r",
        ) as archive:

            worksheet_names = sorted(
                name
                for name in archive.namelist()
                if (
                    name.startswith("xl/worksheets/")
                    and name.endswith(".xml")
                    and "/_rels/" not in name
                )
            )

            if not worksheet_names:

                raise ExcelStructureError(
                    "No supported worksheet XML files found."
                )

            if (
                len(worksheet_names)
                > MAX_WORKSHEET_FILES
            ):

                raise ExcelResourceLimitError(
                    "Workbook contains too many worksheets."
                )

            # Check package content types so worksheets
            # stored outside the inspected directory
            # cannot bypass coordinate validation.

            content_types = ElementTree.fromstring(
                archive.read("[Content_Types].xml"),
                forbid_dtd=True,
                forbid_entities=True,
                forbid_external=True,
            )

            worksheet_content_type = (
                "application/vnd.openxmlformats-"
                "officedocument.spreadsheetml."
                "worksheet+xml"
            )

            declared_worksheets = set()

            for element in content_types:

                if (
                    element.attrib.get("ContentType")
                    == worksheet_content_type
                ):

                    part_name = element.attrib.get(
                        "PartName",
                        "",
                    ).lstrip("/")

                    declared_worksheets.add(
                        part_name
                    )

            if declared_worksheets != set(
                worksheet_names
            ):

                raise ExcelStructureError(
                    "Worksheet package declarations do not "
                    "match the inspected worksheet files."
                )

            # Restrict workbook worksheet relationships
            # to the validated worksheet parts.

            relationships_path = (
                "xl/_rels/workbook.xml.rels"
            )

            if relationships_path not in archive.namelist():

                raise ExcelStructureError(
                    "Workbook relationships are missing."
                )

            relationships = ElementTree.fromstring(
                archive.read(relationships_path),
                forbid_dtd=True,
                forbid_entities=True,
                forbid_external=True,
            )

            relationship_ids = set()

            for relationship in relationships:

                relationship_id = (
                    relationship.attrib.get("Id")
                )

                if (
                    not relationship_id
                    or relationship_id in relationship_ids
                ):

                    raise ExcelStructureError(
                        "Missing or duplicate workbook "
                        "relationship identifier."
                    )

                relationship_ids.add(
                    relationship_id
                )

                relationship_type = (
                    relationship.attrib.get("Type", "")
                )

                if not relationship_type.endswith(
                    "/worksheet"
                ):

                    continue

                if relationship.attrib.get(
                    "TargetMode",
                    "",
                ).lower() == "external":

                    raise ExcelStructureError(
                        "External worksheet relationships "
                        "are not supported."
                    )

                target = relationship.attrib.get(
                    "Target",
                    "",
                )

                if target.startswith("/"):

                    target = target[1:]

                else:

                    target = "xl/" + target

                if target not in declared_worksheets:

                    raise ExcelStructureError(
                        "Worksheet relationship targets "
                        "an unvalidated package part."
                    )

            for source_path in worksheet_names:

                entry = archive.getinfo(
                    source_path
                )

                if (
                    entry.file_size
                    > MAX_WORKSHEET_XML_BYTES
                ):

                    raise ExcelResourceLimitError(
                        "Worksheet XML exceeds the safe size."
                    )

                with archive.open(entry) as stream:

                    xml_bytes = stream.read(
                        MAX_WORKSHEET_XML_BYTES + 1
                    )

                report = inspect_worksheet_xml(
                    source_path,
                    xml_bytes,
                )

                reports.append(report)

                total_physical_rows += (
                    report.physical_rows
                )

                total_physical_cells += (
                    report.physical_cells
                )

                total_expanded_cells += (
                    report.estimated_expanded_cells
                )

                if (
                    total_physical_cells
                    > MAX_TOTAL_PHYSICAL_CELLS
                ):

                    raise ExcelResourceLimitError(
                        "Workbook exceeds the total "
                        "physical cell limit."
                    )

                if (
                    total_expanded_cells
                    > MAX_TOTAL_EXPANDED_CELLS
                ):

                    raise ExcelResourceLimitError(
                        "Workbook exceeds the total "
                        "expanded cell limit."
                    )

        return ExcelSecurityReport(
            filename=validation.filename,
            file_hash=validation.file_hash,
            worksheet_count=len(reports),
            total_physical_rows=total_physical_rows,
            total_physical_cells=total_physical_cells,
            total_estimated_expanded_cells=(
                total_expanded_cells
            ),
            dimension_mismatches=sum(
                report.dimension_mismatch
                for report in reports
            ),
            worksheets=tuple(reports),
        )


# ============================================================
# PUBLIC INTERFACE
# ============================================================

excel_security_validator = ExcelSecurityValidator()


def validate_excel_security(
    filename: str,
    file_bytes: bytes,
) -> ExcelSecurityReport:

    return excel_security_validator.validate(
        filename,
        file_bytes,
    )
