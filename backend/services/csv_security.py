
import unicodedata
import re

from dataclasses import dataclass

from backend.models.document import DocumentFormat

from backend.services.document_validator import (
    validate_document,
    decode_document_text,
    UnsafeDocumentError,
    UnsupportedDocumentError,
)


# ============================================================
# SECURITY LIMITS
# ============================================================

MAX_DECODED_CHARACTERS = 2_000_000
MAX_PHYSICAL_LINES = 20000
MAX_LOGICAL_ROWS = 10000

MAX_COLUMNS_PER_ROW = 256
MAX_FIELD_CHARACTERS = 20000
MAX_RECORD_CHARACTERS = 100000

MAX_TOTAL_CELLS = 100000
MAX_FORMULA_LOCATIONS = 100

SUPPORTED_DELIMITERS = (
    ",",
    ";",
    "\t",
    "|",
)

NEGATIVE_NUMBER_PATTERN = re.compile(
    r"^-[0-9]+(?:[.,][0-9]+)?"
    r"(?:[eE][+-]?[0-9]+)?$"
)


# ============================================================
# SECURITY EXCEPTIONS
# ============================================================

class CSVSecurityError(UnsafeDocumentError):
    pass


class CSVResourceLimitError(CSVSecurityError):
    pass


class CSVStructureError(CSVSecurityError):
    pass


class CSVDelimiterError(CSVSecurityError):
    pass


# ============================================================
# SECURITY REPORT MODELS
# ============================================================

@dataclass(frozen=True)
class CSVFormulaLocation:

    row_number: int
    column_number: int


@dataclass(frozen=True)
class CSVStructureReport:

    delimiter: str

    logical_rows: int
    nonempty_rows: int
    total_cells: int

    maximum_columns: int
    maximum_field_characters: int
    maximum_record_characters: int

    column_widths: tuple

    inconsistent_columns: bool

    formula_cells: int
    formula_locations: tuple


@dataclass(frozen=True)
class CSVSecurityReport:

    filename: str
    file_hash: str
    encoding: str

    delimiter: str

    decoded_characters: int
    physical_lines: int

    logical_rows: int
    total_cells: int

    maximum_columns: int
    maximum_field_characters: int
    maximum_record_characters: int

    inconsistent_columns: bool
    ambiguous_delimiter: bool

    delimiter_candidates: tuple

    formula_cells: int
    formula_locations: tuple

    security_passed: bool = True


# ============================================================
# UNICODE FORMULA DETECTION
# ============================================================

def normalize_formula_prefix(value: str) -> str:

    if not isinstance(value, str):
        return ""

    normalized = unicodedata.normalize(
        "NFKC",
        value,
    )

    index = 0

    while index < len(normalized):

        character = normalized[index]

        category = unicodedata.category(
            character
        )

        if (
            character.isspace()
            or category in {
                "Cf",
                "Cc",
                "Mn",
                "Me",
            }
        ):

            index += 1

        else:
            break

    return normalized[index:]


def is_unsafe_formula(value: str) -> bool:

    if not isinstance(value, str):
        return False

    if not value:
        return False

    if value.startswith(
        ("\t", "\r", "\n")
    ):
        return True

    normalized = normalize_formula_prefix(
        value
    )

    if not normalized:
        return False

    if normalized.startswith("-"):

        if NEGATIVE_NUMBER_PATTERN.fullmatch(
            normalized
        ):
            return False

    return normalized.startswith(
        ("=", "+", "-", "@")
    )


# ============================================================
# GLOBAL TEXT RESOURCE VALIDATION
# ============================================================

def validate_text_resources(text: str) -> int:

    if not isinstance(text, str):

        raise CSVStructureError(
            "CSV content must be decoded text."
        )

    if not text.strip():

        raise CSVStructureError(
            "CSV content is empty."
        )

    if len(text) > MAX_DECODED_CHARACTERS:

        raise CSVResourceLimitError(
            "CSV exceeds the decoded character limit."
        )

    physical_lines = (
        text.count("\n")
        + text.count("\r")
        - text.count("\r\n")
    )

    if not text.endswith(
        ("\r", "\n")
    ):

        physical_lines += 1

    if physical_lines > MAX_PHYSICAL_LINES:

        raise CSVResourceLimitError(
            "CSV exceeds the physical line limit."
        )

    return physical_lines


# ============================================================
# BOUNDED CSV STRUCTURE SCANNER
# ============================================================

def inspect_csv_structure(
    text: str,
    delimiter: str,
) -> CSVStructureReport:

    if delimiter not in SUPPORTED_DELIMITERS:

        raise CSVDelimiterError(
            "Unsupported CSV delimiter."
        )

    validate_text_resources(text)

    START_FIELD = 0
    UNQUOTED_FIELD = 1
    QUOTED_FIELD = 2
    AFTER_QUOTE = 3

    state = START_FIELD

    field_characters = []
    field_length = 0

    row_columns = 0
    record_length = 0

    logical_rows = 0
    nonempty_rows = 0
    total_cells = 0

    maximum_columns = 0
    maximum_field_length = 0
    maximum_record_length = 0

    column_widths = set()

    formula_cells = 0
    formula_locations = []

    record_started = False

    def append_character(character):

        nonlocal field_length

        field_length += 1

        if field_length > MAX_FIELD_CHARACTERS:

            raise CSVResourceLimitError(
                "CSV field exceeds the security limit."
            )

        field_characters.append(character)

    def finish_field():

        nonlocal field_length
        nonlocal row_columns
        nonlocal total_cells
        nonlocal maximum_field_length
        nonlocal formula_cells

        row_columns += 1
        total_cells += 1

        if row_columns > MAX_COLUMNS_PER_ROW:

            raise CSVResourceLimitError(
                "CSV record exceeds the column limit."
            )

        if total_cells > MAX_TOTAL_CELLS:

            raise CSVResourceLimitError(
                "CSV exceeds the total cell limit."
            )

        maximum_field_length = max(
            maximum_field_length,
            field_length,
        )

        value = "".join(field_characters)

        if is_unsafe_formula(value):

            formula_cells += 1

            if (
                len(formula_locations)
                < MAX_FORMULA_LOCATIONS
            ):

                formula_locations.append(
                    CSVFormulaLocation(
                        row_number=logical_rows + 1,
                        column_number=row_columns,
                    )
                )

        field_characters.clear()

        field_length = 0

    def finish_record():

        nonlocal logical_rows
        nonlocal nonempty_rows
        nonlocal row_columns
        nonlocal record_length
        nonlocal maximum_columns
        nonlocal maximum_record_length
        nonlocal record_started

        logical_rows += 1

        if logical_rows > MAX_LOGICAL_ROWS:

            raise CSVResourceLimitError(
                "CSV exceeds the logical row limit."
            )

        if row_columns > 0:

            nonempty_rows += 1

            column_widths.add(row_columns)

        maximum_columns = max(
            maximum_columns,
            row_columns,
        )

        maximum_record_length = max(
            maximum_record_length,
            record_length,
        )

        row_columns = 0
        record_length = 0
        record_started = False

    index = 0

    while index < len(text):

        character = text[index]

        is_newline = character in (
            "\r",
            "\n",
        )

        # A newline outside a quoted field
        # terminates the current logical record.

        if (
            is_newline
            and state != QUOTED_FIELD
        ):

            if record_started:

                finish_field()

            finish_record()

            state = START_FIELD

            if (
                character == "\r"
                and index + 1 < len(text)
                and text[index + 1] == "\n"
            ):

                index += 2

            else:

                index += 1

            continue

        record_started = True

        record_length += 1

        if record_length > MAX_RECORD_CHARACTERS:

            raise CSVResourceLimitError(
                "CSV record exceeds the character limit."
            )

        # ----------------------------------------------------
        # START OF FIELD
        # ----------------------------------------------------

        if state == START_FIELD:

            if character == delimiter:

                finish_field()

            elif character == '"':

                state = QUOTED_FIELD

            else:

                append_character(character)

                state = UNQUOTED_FIELD

        # ----------------------------------------------------
        # UNQUOTED FIELD
        # ----------------------------------------------------

        elif state == UNQUOTED_FIELD:

            if character == delimiter:

                finish_field()

                state = START_FIELD

            elif character == '"':

                raise CSVStructureError(
                    "Unexpected quotation mark "
                    "inside an unquoted CSV field."
                )

            else:

                append_character(character)

        # ----------------------------------------------------
        # QUOTED FIELD
        # ----------------------------------------------------

        elif state == QUOTED_FIELD:

            if character == '"':

                state = AFTER_QUOTE

            else:

                append_character(character)

        # ----------------------------------------------------
        # AFTER CLOSING QUOTATION MARK
        # ----------------------------------------------------

        elif state == AFTER_QUOTE:

            if character == '"':

                # Escaped double quotation mark.

                append_character('"')

                state = QUOTED_FIELD

            elif character == delimiter:

                finish_field()

                state = START_FIELD

            else:

                raise CSVStructureError(
                    "Unexpected content after "
                    "a closing CSV quotation mark."
                )

        index += 1

    # Reject unfinished quoted records.

    if state == QUOTED_FIELD:

        raise CSVStructureError(
            "CSV contains an unclosed quoted field."
        )

    if record_started:

        finish_field()

        finish_record()

    return CSVStructureReport(
        delimiter=delimiter,

        logical_rows=logical_rows,

        nonempty_rows=nonempty_rows,

        total_cells=total_cells,

        maximum_columns=maximum_columns,

        maximum_field_characters=(
            maximum_field_length
        ),

        maximum_record_characters=(
            maximum_record_length
        ),

        column_widths=tuple(
            sorted(column_widths)
        ),

        inconsistent_columns=(
            len(column_widths) > 1
        ),

        formula_cells=formula_cells,

        formula_locations=tuple(
            formula_locations
        ),
    )


# ============================================================
# SECURITY-AWARE DELIMITER SELECTION
# ============================================================

def select_secure_delimiter(
    text: str,
    delimiter: str | None = None,
):

    validate_text_resources(text)

    if delimiter is not None:

        report = inspect_csv_structure(
            text,
            delimiter,
        )

        return (
            report,
            False,
            (delimiter,),
        )

    reports = []

    resource_errors = []
    structure_errors = []

    for candidate in SUPPORTED_DELIMITERS:

        try:

            report = inspect_csv_structure(
                text,
                candidate,
            )

            reports.append(report)

        except CSVResourceLimitError as error:

            resource_errors.append(error)

        except CSVStructureError as error:

            structure_errors.append(error)

    if not reports:

        if resource_errors:

            raise resource_errors[0]

        if structure_errors:

            raise structure_errors[0]

        raise CSVDelimiterError(
            "No supported CSV delimiter was found."
        )

    multicolumn_reports = [
        report
        for report in reports
        if report.maximum_columns > 1
    ]

    consistent_reports = [
        report
        for report in multicolumn_reports
        if not report.inconsistent_columns
    ]

    if consistent_reports:

        selected = consistent_reports[0]

        candidates = tuple(
            report.delimiter
            for report in consistent_reports
        )

        ambiguous = (
            len(consistent_reports) > 1
            or bool(resource_errors)
        )

        return (
            selected,
            ambiguous,
            candidates,
        )

    if multicolumn_reports:

        selected = multicolumn_reports[0]

        candidates = tuple(
            report.delimiter
            for report in multicolumn_reports
        )

        ambiguous = (
            len(multicolumn_reports) > 1
            or bool(resource_errors)
        )

        return (
            selected,
            ambiguous,
            candidates,
        )

    # Do not silently reinterpret a resource-limited
    # multi-column document as a single-column file.

    if resource_errors:

        raise resource_errors[0]

    # Prefer the conventional comma dialect for
    # single-column documents.

    selected = next(
        (
            report
            for report in reports
            if report.delimiter == ","
        ),
        None,
    )

    if selected is None:

        raise CSVStructureError(
            "CSV structure could not be "
            "interpreted reliably."
        )

    return (
        selected,
        False,
        (selected.delimiter,),
    )


# ============================================================
# CSV SECURITY VALIDATOR
# ============================================================

class CSVSecurityValidator:

    def validate(
        self,
        filename: str,
        file_bytes: bytes,
        *,
        delimiter: str | None = None,
    ) -> CSVSecurityReport:

        validation = validate_document(
            filename,
            file_bytes,
        )

        if (
            validation.document_format
            != DocumentFormat.CSV
        ):

            raise UnsupportedDocumentError(
                "CSV security validator requires "
                "a CSV document."
            )

        text, encoding = decode_document_text(
            file_bytes
        )

        physical_lines = validate_text_resources(
            text
        )

        (
            structure,
            ambiguous,
            candidates,
        ) = select_secure_delimiter(
            text,
            delimiter,
        )

        return CSVSecurityReport(
            filename=validation.filename,

            file_hash=validation.file_hash,

            encoding=encoding,

            delimiter=structure.delimiter,

            decoded_characters=len(text),

            physical_lines=physical_lines,

            logical_rows=structure.logical_rows,

            total_cells=structure.total_cells,

            maximum_columns=(
                structure.maximum_columns
            ),

            maximum_field_characters=(
                structure.maximum_field_characters
            ),

            maximum_record_characters=(
                structure.maximum_record_characters
            ),

            inconsistent_columns=(
                structure.inconsistent_columns
            ),

            ambiguous_delimiter=ambiguous,

            delimiter_candidates=candidates,

            formula_cells=structure.formula_cells,

            formula_locations=(
                structure.formula_locations
            ),

            security_passed=True,
        )


# ============================================================
# PUBLIC INTERFACE
# ============================================================

csv_security_validator = CSVSecurityValidator()


def validate_csv_security(
    filename: str,
    file_bytes: bytes,
    *,
    delimiter: str | None = None,
) -> CSVSecurityReport:

    return csv_security_validator.validate(
        filename,
        file_bytes,
        delimiter=delimiter,
    )
