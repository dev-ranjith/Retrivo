
import csv
import io
import json
import time

from backend.agents.state import (
    DocumentMetadata,
    ExtractionMethod,
    EvidenceType,
    EvidenceRecord,
)

from backend.models.document import (
    DocumentFormat,
    DocumentStatus,
    ContentType,
    SourceLocation,
    DocumentBlock,
    DocumentTable,
    DocumentWarning,
    DocumentFailure,
    UniversalDocument,
)

from backend.services.document_validator import (
    validate_document,
    decode_document_text,
    UnsupportedDocumentError,
)

from backend.services.csv_security import (
    CSVSecurityReport,
    CSVStructureError,
    CSVSecurityError,
    validate_csv_security,
    select_secure_delimiter,
    is_unsafe_formula,
    SUPPORTED_DELIMITERS,
)


# ============================================================
# EXTRACTION LIMITS
# ============================================================

MAX_ROWS = 1000
MAX_COLUMNS = 100
MAX_TOTAL_CELLS = 20000

MAX_CELL_CHARACTERS = 5000
MAX_EXTRACTED_CHARACTERS = 50000

MAX_CONTENT_BLOCKS = 500
MAX_WARNINGS = 100


# ============================================================
# EXTRACTION EXCEPTIONS
# ============================================================

class CSVExtractionError(Exception):
    pass


class CSVContentError(CSVExtractionError):
    pass


# ============================================================
# SECURITY-AWARE DELIMITER DETECTION
# ============================================================

def detect_delimiter(text: str) -> str:

    if not isinstance(text, str):

        raise CSVContentError(
            "CSV content must be text."
        )

    if not text.strip():

        raise CSVContentError(
            "CSV content is empty."
        )

    report, ambiguous, candidates = (
        select_secure_delimiter(text)
    )

    if ambiguous:

        raise CSVContentError(
            "CSV delimiter is ambiguous. "
            "Explicit delimiter selection is required."
        )

    return report.delimiter


# ============================================================
# UNICODE FORMULA DETECTION
# ============================================================

def is_potential_formula(value: str) -> bool:

    return is_unsafe_formula(value)


# ============================================================
# EXTRACTION CONTEXT
# ============================================================

class CSVExtractionContext:

    def __init__(self):

        self.blocks = []
        self.tables = []
        self.warnings = []
        self.uncertainties = []

        self.text_parts = []
        self.rows = []

        self.character_count = 0
        self.processed_cells = 0
        self.processed_rows = 0

        self.truncated = False
        self.incomplete = False

        self.warning_keys = set()

        self.delimiter = ","
        self.encoding = None

        self.expected_columns = None

        self.formula_cells = 0

        self.security_formula_cells = 0

    def add_warning(
        self,
        code,
        message,
        source=None,
        *,
        incomplete=True,
    ):

        if incomplete:

            self.incomplete = True

        if code in self.warning_keys:

            return

        self.warning_keys.add(code)

        if len(self.warnings) >= MAX_WARNINGS:

            return

        self.warnings.append(
            DocumentWarning(
                code=code,
                message=message,
                source=source,
            )
        )

    def mark_truncated(
        self,
        message,
        source=None,
    ):

        self.truncated = True

        self.add_warning(
            "EXTRACTION_LIMIT_REACHED",
            message,
            source,
        )

    def add_block(
        self,
        text,
        source,
    ):

        if not text.strip():

            return False

        if len(self.blocks) >= MAX_CONTENT_BLOCKS:

            self.mark_truncated(
                "Maximum content block limit reached.",
                source,
            )

            return False

        separator_size = (
            2 if self.text_parts else 0
        )

        required = (
            len(text) + separator_size
        )

        if (
            self.character_count + required
            > MAX_EXTRACTED_CHARACTERS
        ):

            self.mark_truncated(
                "Maximum extracted text limit reached.",
                source,
            )

            return False

        block = DocumentBlock(
            content_type=ContentType.TABLE,
            text=text,
            source=source,
            extraction_method=(
                ExtractionMethod.SPREADSHEET_PARSER
            ),
        )

        self.blocks.append(block)

        self.text_parts.append(text)

        self.character_count += required

        return True

    @property
    def extracted_text(self):

        return "\n\n".join(
            self.text_parts
        )


# ============================================================
# SECURITY REPORT INTEGRATION
# ============================================================

def apply_security_report(
    report: CSVSecurityReport,
    context: CSVExtractionContext,
):

    if not report.security_passed:

        raise CSVStructureError(
            "CSV security validation was unsuccessful."
        )

    if report.delimiter not in SUPPORTED_DELIMITERS:

        raise CSVStructureError(
            "Security report contains an unsupported delimiter."
        )

    context.delimiter = report.delimiter

    context.encoding = report.encoding

    context.security_formula_cells = (
        report.formula_cells
    )

    if report.ambiguous_delimiter:

        delimiter_names = {
            ",": "comma",
            ";": "semicolon",
            "\t": "tab",
            "|": "pipe",
        }

        candidates = ", ".join(
            delimiter_names.get(
                delimiter,
                "unknown",
            )
            for delimiter in report.delimiter_candidates
        )

        context.add_warning(
            "AMBIGUOUS_CSV_DELIMITER",
            (
                "Multiple CSV interpretations are possible. "
                f"Candidate delimiters: {candidates}. "
                "Explicit delimiter selection is required."
            ),
            SourceLocation(
                section_name="csv",
            ),
        )

        context.uncertainties.append(
            "The original CSV delimiter could not "
            "be determined reliably."
        )

    if report.inconsistent_columns:

        context.add_warning(
            "INCONSISTENT_COLUMN_COUNT",
            (
                "CSV records contain different "
                "numbers of columns. Missing "
                "values are not inferred."
            ),
            SourceLocation(
                section_name="csv",
            ),
        )

    if report.formula_cells > 0:

        source = SourceLocation(
            section_name="csv",
        )

        if report.formula_locations:

            location = report.formula_locations[0]

            source = SourceLocation(
                row_number=location.row_number,
                column_number=location.column_number,
                section_name="csv",
            )

        context.add_warning(
            "POTENTIAL_CSV_FORMULA",
            (
                "CSV contains values that may be "
                "interpreted as spreadsheet formulas. "
                "Retrivo preserves them as untrusted "
                "text and never executes them."
            ),
            source,
        )


# ============================================================
# CELL EXTRACTION
# ============================================================

def process_csv_cell(
    value,
    row_number,
    column_number,
    context,
):

    source = SourceLocation(
        row_number=row_number,
        column_number=column_number,
        section_name="csv",
    )

    # Preserve original values without normalization.
    # Formula normalization is used only for detection.

    if is_potential_formula(value):

        context.formula_cells += 1

        context.add_warning(
            "POTENTIAL_CSV_FORMULA",
            (
                "CSV contains values that may be "
                "interpreted as spreadsheet formulas. "
                "Retrivo preserves them as untrusted "
                "text and never executes them."
            ),
            source,
        )

    if len(value) > MAX_CELL_CHARACTERS:

        context.mark_truncated(
            "CSV cell exceeds the character limit.",
            source,
        )

        value = value[:MAX_CELL_CHARACTERS]

    return value


# ============================================================
# ROW EXTRACTION
# ============================================================

def extract_csv_rows(
    text,
    context,
):

    reader = csv.reader(
        io.StringIO(
            text,
            newline="",
        ),
        delimiter=context.delimiter,
        quotechar='"',
        doublequote=True,
        skipinitialspace=False,
        strict=True,
    )

    for row_number, row in enumerate(
        reader,
        start=1,
    ):

        row_source = SourceLocation(
            row_number=row_number,
            section_name="csv",
        )

        if row_number > MAX_ROWS:

            context.mark_truncated(
                "CSV exceeds the maximum row limit.",
                row_source,
            )

            break

        context.processed_rows += 1

        if not row:

            context.rows.append([])

            continue

        if context.expected_columns is None:

            context.expected_columns = len(row)

        elif len(row) != context.expected_columns:

            context.add_warning(
                "INCONSISTENT_COLUMN_COUNT",
                (
                    "CSV records contain different "
                    "numbers of columns. Missing "
                    "values are not inferred."
                ),
                row_source,
            )

        if len(row) > MAX_COLUMNS:

            context.mark_truncated(
                "CSV exceeds the maximum column limit.",
                row_source,
            )

        row_values = []

        populated_cells = {}

        for column_number, value in enumerate(
            row[:MAX_COLUMNS],
            start=1,
        ):

            if (
                context.processed_cells
                >= MAX_TOTAL_CELLS
            ):

                context.mark_truncated(
                    "CSV exceeds the total cell limit.",
                    row_source,
                )

                break

            context.processed_cells += 1

            processed_value = process_csv_cell(
                value,
                row_number,
                column_number,
                context,
            )

            row_values.append(
                processed_value
            )

            if processed_value.strip():

                populated_cells[
                    str(column_number)
                ] = processed_value

        if populated_cells:

            row_text = json.dumps(
                {
                    "row": row_number,
                    "cells": populated_cells,
                },
                ensure_ascii=False,
            )

            added = context.add_block(
                row_text,
                row_source,
            )

            if not added:

                break

        context.rows.append(
            row_values
        )

        if context.truncated:

            break


# ============================================================
# SECURITY AND PARSER CONSISTENCY
# ============================================================

def verify_parser_consistency(
    report: CSVSecurityReport,
    context: CSVExtractionContext,
):

    # Truncated extraction is intentionally incomplete.

    if context.truncated:

        return

    if (
        context.processed_rows
        != report.logical_rows
    ):

        raise CSVStructureError(
            "CSV parser row count does not match "
            "the security validation report."
        )

    if (
        context.processed_cells
        != report.total_cells
    ):

        raise CSVStructureError(
            "CSV parser cell count does not match "
            "the security validation report."
        )

    if (
        context.formula_cells
        != report.formula_cells
    ):

        raise CSVStructureError(
            "CSV formula detection does not match "
            "the security validation report."
        )


# ============================================================
# STRUCTURED TABLE GENERATION
# ============================================================

def build_csv_table(context):

    if not context.rows:

        return

    width = max(
        len(row)
        for row in context.rows
    )

    if width == 0:

        return

    normalized_rows = [
        row + [None] * (width - len(row))
        for row in context.rows
    ]

    if not any(
        value is not None and value.strip()
        for row in normalized_rows
        for value in row
    ):

        return

    table = DocumentTable(
        title="CSV records",

        # The first record is not assumed to be a header.

        headers=[],

        rows=normalized_rows,

        source=SourceLocation(
            section_name="csv",
        ),

        truncated=context.truncated,

        warnings=[
            warning.message
            for warning in context.warnings
        ],
    )

    context.tables.append(table)


# ============================================================
# CSV EXTRACTION ENGINE
# ============================================================

class CSVExtractor:

    def extract(
        self,
        filename: str,
        file_bytes: bytes,
        *,
        delimiter: str | None = None,
    ) -> UniversalDocument:

        started_at = time.perf_counter()

        # ----------------------------------------------------
        # GENERAL DOCUMENT VALIDATION
        # ----------------------------------------------------

        validation = validate_document(
            filename,
            file_bytes,
        )

        if (
            validation.document_format
            != DocumentFormat.CSV
        ):

            raise UnsupportedDocumentError(
                "CSV extractor requires a CSV document."
            )

        # ----------------------------------------------------
        # PRE-PARSER SECURITY GATE
        # ----------------------------------------------------

        security_report = validate_csv_security(
            validation.filename,
            file_bytes,
            delimiter=delimiter,
        )

        if not security_report.security_passed:

            raise CSVStructureError(
                "CSV security validation failed."
            )

        if (
            security_report.file_hash
            != validation.file_hash
        ):

            raise CSVStructureError(
                "CSV security fingerprint mismatch."
            )

        if (
            security_report.filename
            != validation.filename
        ):

            raise CSVStructureError(
                "CSV security filename mismatch."
            )

        if (
            delimiter is not None
            and security_report.delimiter != delimiter
        ):

            raise CSVStructureError(
                "CSV security delimiter mismatch."
            )

        context = CSVExtractionContext()

        apply_security_report(
            security_report,
            context,
        )

        failure = None

        # ----------------------------------------------------
        # AMBIGUOUS DOCUMENT PROTECTION
        # ----------------------------------------------------

        # Do not parse an ambiguous document until the
        # user explicitly selects its delimiter.

        if not security_report.ambiguous_delimiter:

            try:

                text, encoding = (
                    decode_document_text(file_bytes)
                )

                if encoding != security_report.encoding:

                    raise CSVStructureError(
                        "CSV encoding differs from "
                        "the security report."
                    )

                if (
                    len(text)
                    != security_report.decoded_characters
                ):

                    raise CSVStructureError(
                        "Decoded CSV length differs from "
                        "the security report."
                    )

                context.encoding = encoding

                extract_csv_rows(
                    text,
                    context,
                )

                verify_parser_consistency(
                    security_report,
                    context,
                )

                build_csv_table(
                    context
                )

            except CSVSecurityError:

                # Security failures must never be swallowed.

                raise

            except csv.Error:

                failure = DocumentFailure(
                    error_code="MALFORMED_CSV_CONTENT",
                    message=(
                        "The CSV document contains malformed "
                        "records or fields exceeding parser limits."
                    ),
                    recoverable=True,
                )

                context.incomplete = True

            except Exception:

                failure = DocumentFailure(
                    error_code="CSV_EXTRACTION_FAILED",
                    message=(
                        "The CSV document could not "
                        "be fully processed."
                    ),
                    recoverable=True,
                )

                context.incomplete = True

        # ----------------------------------------------------
        # DOCUMENT STATUS
        # ----------------------------------------------------

        extracted_text = context.extracted_text

        if failure is not None:

            status = DocumentStatus.FAILED

        elif context.incomplete:

            status = DocumentStatus.PARTIAL

        elif not extracted_text.strip():

            status = DocumentStatus.FAILED

            failure = DocumentFailure(
                error_code="NO_READABLE_CSV_CONTENT",
                message=(
                    "No readable CSV records were found."
                ),
                recoverable=True,
            )

        else:

            status = DocumentStatus.COMPLETED

        extraction_complete = (
            status == DocumentStatus.COMPLETED
            and not context.truncated
            and not context.incomplete
        )

        # ----------------------------------------------------
        # DOCUMENT METADATA
        # ----------------------------------------------------

        metadata = DocumentMetadata(
            document_type="csv_spreadsheet",

            mime_type=validation.mime_type,

            file_extension=validation.extension,

            original_filename=validation.filename,

            file_hash=validation.file_hash,

            extraction_method=(
                ExtractionMethod.SPREADSHEET_PARSER
            ),

            extraction_complete=(
                extraction_complete
            ),

            warnings=[
                warning.message
                for warning in context.warnings
            ],
        )

        if context.incomplete:

            context.uncertainties.append(
                "Extracted CSV content may not "
                "represent the complete original document."
            )

        if (
            context.formula_cells
            or context.security_formula_cells
        ):

            context.uncertainties.append(
                "Potential spreadsheet formulas are "
                "treated as untrusted text. Their "
                "meaning and results are not verified."
            )

        # ----------------------------------------------------
        # UNIVERSAL DOCUMENT OUTPUT
        # ----------------------------------------------------

        return UniversalDocument(
            filename=validation.filename,

            document_format=DocumentFormat.CSV,

            status=status,

            file_size_bytes=(
                validation.file_size_bytes
            ),

            file_hash=validation.file_hash,

            metadata=metadata,

            extracted_text=extracted_text,

            content_blocks=context.blocks,

            tables=context.tables,

            warnings=context.warnings,

            uncertainties=context.uncertainties,

            failure=failure,

            requires_ocr=False,

            truncated=context.truncated,

            processing_time_seconds=(
                time.perf_counter()
                - started_at
            ),
        )


# ============================================================
# PUBLIC INTERFACE
# ============================================================

csv_extractor = CSVExtractor()


def extract_csv_document(
    filename: str,
    file_bytes: bytes,
    *,
    delimiter: str | None = None,
) -> UniversalDocument:

    return csv_extractor.extract(
        filename,
        file_bytes,
        delimiter=delimiter,
    )


def extract_csv_evidence(
    filename: str,
    file_bytes: bytes,
    evidence_type: EvidenceType = EvidenceType.SPREADSHEET,
    *,
    delimiter: str | None = None,
) -> EvidenceRecord:

    document = extract_csv_document(
        filename,
        file_bytes,
        delimiter=delimiter,
    )

    if not document.ready_for_analysis:

        raise CSVContentError(
            "CSV document extraction is incomplete "
            "or unsuccessful."
        )

    return document.to_evidence_record(
        evidence_type=evidence_type,
    )
