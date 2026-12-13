
import io
import json
import time
import zipfile

from datetime import date, datetime, time as datetime_time
from decimal import Decimal

from defusedxml import ElementTree
from openpyxl import load_workbook
from openpyxl.utils import get_column_letter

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
    UnsupportedDocumentError,
)

from backend.services.excel_security import (
    validate_excel_security,
    ExcelStructureError,
)


# ============================================================
# EXTRACTION LIMITS
# ============================================================

MAX_WORKSHEETS = 20
MAX_ROWS_PER_SHEET = 1000
MAX_COLUMNS_PER_SHEET = 100
MAX_TOTAL_CELLS = 20000
MAX_CELL_CHARACTERS = 5000
MAX_EXTRACTED_CHARACTERS = 50000
MAX_CONTENT_BLOCKS = 500
MAX_WARNINGS = 100


# ============================================================
# EXTRACTION EXCEPTIONS
# ============================================================

class ExcelExtractionError(Exception):
    pass


class ExcelContentError(ExcelExtractionError):
    pass


# ============================================================
# VALUE SERIALIZATION
# ============================================================

def serialize_cell_value(value):

    if value is None:
        return None

    if isinstance(value, bool):
        return "TRUE" if value else "FALSE"

    if isinstance(
        value,
        (datetime, date, datetime_time),
    ):
        return value.isoformat()

    if isinstance(value, Decimal):
        return format(value, "f")

    if isinstance(value, (int, float, str)):
        return str(value)

    raise ExcelContentError(
        "Unsupported spreadsheet cell value."
    )


def local_name(tag):

    return tag.rsplit("}", 1)[-1]


# ============================================================
# EXTRACTION CONTEXT
# ============================================================

class ExcelExtractionContext:

    def __init__(self):

        self.blocks = []
        self.tables = []
        self.warnings = []
        self.uncertainties = []

        self.text_parts = []

        self.character_count = 0
        self.processed_cells = 0

        self.truncated = False
        self.incomplete = False
        self.contains_images = False

        self.warning_keys = set()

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

        sheet_name = (
            source.sheet_name
            if source is not None
            else None
        )

        source_path = (
            source.source_path
            if source is not None
            else None
        )

        key = (
            code,
            sheet_name,
            source_path,
        )

        if key in self.warning_keys:
            return

        self.warning_keys.add(key)

        if len(self.warnings) >= MAX_WARNINGS:
            return

        self.warnings.append(
            DocumentWarning(
                code=code,
                message=message,
                source=source,
            )
        )

    def mark_truncated(self, message, source=None):

        self.truncated = True

        self.add_warning(
            "EXTRACTION_LIMIT_REACHED",
            message,
            source,
        )

    def add_block(self, text, source):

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
            content_type=ContentType.SPREADSHEET,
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

        return "\n\n".join(self.text_parts)


# ============================================================
# SECURITY REPORT INTEGRATION
# ============================================================

def apply_security_report(
    security_report,
    context,
):

    if not security_report.security_passed:

        raise ExcelStructureError(
            "Excel security validation did not pass."
        )

    for worksheet_report in security_report.worksheets:

        if worksheet_report.dimension_mismatch:

            context.add_warning(
                "WORKSHEET_DIMENSION_MISMATCH",
                (
                    "Declared worksheet dimensions differ "
                    "from the inspected worksheet structure. "
                    "Extraction uses streamed cell data "
                    "instead of the declared dimensions."
                ),
                SourceLocation(
                    source_path=(
                        worksheet_report.source_path
                    ),
                ),
            )


# ============================================================
# SPREADSHEET STRUCTURE INSPECTION
# ============================================================

def inspect_workbook_archive(
    file_bytes,
    context,
):

    with zipfile.ZipFile(
        io.BytesIO(file_bytes),
        "r",
    ) as archive:

        names = archive.namelist()

        if any(
            name.startswith("xl/media/")
            and not name.endswith("/")
            for name in names
        ):

            context.contains_images = True

            context.add_warning(
                "EMBEDDED_VISUAL_CONTENT",
                "Spreadsheet contains embedded media "
                "requiring additional vision analysis.",
            )

        unsupported_parts = {
            "xl/charts/": (
                "CHARTS_DETECTED",
                "Spreadsheet contains charts requiring "
                "additional interpretation.",
            ),
            "xl/drawings/": (
                "DRAWINGS_DETECTED",
                "Spreadsheet contains drawing content.",
            ),
            "xl/pivotTables/": (
                "PIVOT_TABLES_DETECTED",
                "Spreadsheet contains pivot tables.",
            ),
            "xl/pivotCache/": (
                "PIVOT_CACHE_DETECTED",
                "Spreadsheet contains pivot cache data.",
            ),
            "xl/comments": (
                "COMMENTS_DETECTED",
                "Spreadsheet contains cell comments.",
            ),
            "xl/queryTables/": (
                "QUERY_TABLES_DETECTED",
                "Spreadsheet contains query tables.",
            ),
            "xl/connections": (
                "DATA_CONNECTIONS_DETECTED",
                "Spreadsheet contains data connections.",
            ),
            "xl/threadedComments/": (
                "COMMENTS_DETECTED",
                "Spreadsheet contains threaded comments.",
            ),
        }

        for prefix, details in unsupported_parts.items():

            if any(
                name.startswith(prefix)
                for name in names
            ):

                code, message = details

                context.add_warning(
                    code,
                    message,
                )

        for name in names:

            if not (
                name.startswith("xl/worksheets/")
                and name.endswith(".xml")
                and "/_rels/" not in name
            ):
                continue

            root = ElementTree.fromstring(
                archive.read(name),
                forbid_dtd=True,
                forbid_entities=True,
                forbid_external=True,
            )

            source = SourceLocation(
                source_path=name,
            )

            for element in root.iter():

                tag = local_name(element.tag)

                if tag == "mergeCell":

                    context.add_warning(
                        "MERGED_CELLS_DETECTED",
                        "Spreadsheet contains merged cells.",
                        source,
                    )

                elif tag == "row":

                    if element.attrib.get(
                        "hidden",
                        "0",
                    ).lower() in {"1", "true"}:

                        context.add_warning(
                            "HIDDEN_ROWS_DETECTED",
                            "Spreadsheet contains hidden rows.",
                            source,
                        )

                elif tag == "col":

                    if element.attrib.get(
                        "hidden",
                        "0",
                    ).lower() in {"1", "true"}:

                        context.add_warning(
                            "HIDDEN_COLUMNS_DETECTED",
                            "Spreadsheet contains hidden columns.",
                            source,
                        )

                elif tag in {
                    "conditionalFormatting",
                    "autoFilter",
                }:

                    context.add_warning(
                        "VISUAL_FILTERING_DETECTED",
                        "Spreadsheet contains filters or "
                        "conditional formatting that may "
                        "affect its displayed presentation.",
                        source,
                    )

                elif tag in {
                    "drawing",
                    "legacyDrawing",
                    "oleObjects",
                    "controls",
                }:

                    context.add_warning(
                        "COMPLEX_WORKSHEET_CONTENT",
                        "Worksheet contains additional "
                        "visual or embedded content.",
                        source,
                    )


# ============================================================
# CELL EXTRACTION
# ============================================================

def extract_cell_value(
    cell,
    cached_cell,
    context,
    source,
):

    value = cell.value

    data_type = getattr(
        cell,
        "data_type",
        None,
    )

    number_format = getattr(
        cell,
        "number_format",
        "General",
    )

    if data_type == "f":

        context.add_warning(
            "FORMULA_DETECTED",
            "Spreadsheet contains formulas. "
            "Formulas are never executed by Retrivo.",
            source,
        )

        if isinstance(value, str):

            formula = value

        else:

            formula = getattr(
                value,
                "text",
                None,
            )

            if not isinstance(formula, str):

                formula = (
                    "[Unsupported formula representation]"
                )

        cached_value = (
            cached_cell.value
            if cached_cell is not None
            else None
        )

        if cached_value is None:

            context.add_warning(
                "FORMULA_CACHE_MISSING",
                "One or more formulas have no "
                "stored calculated result.",
                source,
            )

            text = (
                f"[Formula: {formula}; "
                "cached result unavailable]"
            )

        else:

            cached_text = serialize_cell_value(
                cached_value
            )

            context.add_warning(
                "FORMULA_CACHE_UNVERIFIED",
                "Stored formula results may be outdated "
                "and have not been independently verified.",
                source,
            )

            text = (
                f"[Formula: {formula}; "
                f"cached result: {cached_text}]"
            )

    elif data_type == "e":

        context.add_warning(
            "SPREADSHEET_ERROR_VALUE",
            "Spreadsheet contains Excel error values.",
            source,
        )

        text = f"[Excel error: {value}]"

    else:

        text = serialize_cell_value(value)

    if text is None:
        return None

    if (
        value is not None
        and not isinstance(value, (str, bool))
        and number_format
        and number_format != "General"
    ):

        text = (
            f"{text} "
            f"[Excel format: {number_format}]"
        )

        context.add_warning(
            "NUMBER_FORMAT_PRESERVED",
            "Stored cell values and number format codes "
            "are preserved. Exact Excel display formatting "
            "has not been reconstructed.",
            source,
            incomplete=False,
        )

    if len(text) > MAX_CELL_CHARACTERS:

        text = text[:MAX_CELL_CHARACTERS]

        context.mark_truncated(
            "A spreadsheet cell exceeded "
            "the maximum character limit.",
            source,
        )

    return text


# ============================================================
# WORKSHEET EXTRACTION
# ============================================================

def extract_worksheet(
    worksheet,
    cached_worksheet,
    context,
):

    sheet_source = SourceLocation(
        sheet_name=worksheet.title,
        section_name="worksheet",
    )

    if worksheet.sheet_state != "visible":

        context.add_warning(
            "HIDDEN_WORKSHEET_DETECTED",
            "Workbook contains a hidden worksheet. "
            "Its stored cells are included for review.",
            sheet_source,
        )

    # Ignore worksheet dimension declarations.
    # The security validator has already inspected
    # the actual worksheet coordinates.

    worksheet.reset_dimensions()

    cached_worksheet.reset_dimensions()

    formula_rows = worksheet.iter_rows()

    cached_rows = cached_worksheet.iter_rows()

    rows = []

    sheet_truncated = False

    for row_number, row in enumerate(
        formula_rows,
        start=1,
    ):

        if row_number > MAX_ROWS_PER_SHEET:

            context.mark_truncated(
                "Worksheet exceeds the maximum row limit.",
                sheet_source,
            )

            sheet_truncated = True

            break

        cached_row = next(
            cached_rows,
            (),
        )

        if len(row) > MAX_COLUMNS_PER_SHEET:

            context.mark_truncated(
                "Worksheet exceeds the maximum column limit.",
                sheet_source,
            )

            sheet_truncated = True

        row_values = []

        populated_cells = {}

        for column_number, cell in enumerate(
            row[:MAX_COLUMNS_PER_SHEET],
            start=1,
        ):

            if (
                context.processed_cells
                >= MAX_TOTAL_CELLS
            ):

                context.mark_truncated(
                    "Workbook exceeds the total cell limit.",
                    sheet_source,
                )

                sheet_truncated = True

                break

            context.processed_cells += 1

            coordinate = (
                f"{get_column_letter(column_number)}"
                f"{row_number}"
            )

            cell_source = SourceLocation(
                sheet_name=worksheet.title,
                row_number=row_number,
                column_number=column_number,
                cell_reference=coordinate,
            )

            cached_cell = (
                cached_row[column_number - 1]
                if column_number <= len(cached_row)
                else None
            )

            text = extract_cell_value(
                cell,
                cached_cell,
                context,
                cell_source,
            )

            row_values.append(text)

            if text is not None:

                populated_cells[coordinate] = text

        if populated_cells:

            row_text = json.dumps(
                {
                    "sheet": worksheet.title,
                    "row": row_number,
                    "cells": populated_cells,
                },
                ensure_ascii=False,
            )

            row_source = SourceLocation(
                sheet_name=worksheet.title,
                row_number=row_number,
                section_name="worksheet",
            )

            added = context.add_block(
                row_text,
                row_source,
            )

            if not added:

                sheet_truncated = True

                break

        rows.append(row_values)

        if context.truncated:

            sheet_truncated = True

            break

    if rows:

        width = max(
            len(row)
            for row in rows
        )

        if width > 0:

            normalized_rows = [
                row + [None] * (width - len(row))
                for row in rows
            ]

            if any(
                value is not None
                for row in normalized_rows
                for value in row
            ):

                context.tables.append(
                    DocumentTable(
                        title=worksheet.title,
                        headers=[],
                        rows=normalized_rows,
                        source=sheet_source,
                        truncated=sheet_truncated,
                    )
                )


# ============================================================
# EXCEL EXTRACTION ENGINE
# ============================================================

class ExcelExtractor:

    def extract(
        self,
        filename: str,
        file_bytes: bytes,
    ) -> UniversalDocument:

        started_at = time.perf_counter()

        # ----------------------------------------------------
        # SECURITY GATE 1: GENERAL DOCUMENT VALIDATION
        # ----------------------------------------------------

        validation = validate_document(
            filename,
            file_bytes,
        )

        if (
            validation.document_format
            != DocumentFormat.XLSX
        ):

            raise UnsupportedDocumentError(
                "Excel extractor requires an XLSX document."
            )

        # ----------------------------------------------------
        # SECURITY GATE 2: EXCEL-SPECIFIC VALIDATION
        # ----------------------------------------------------
        # Keep security validation outside the extraction
        # exception handler so unsafe documents are rejected
        # rather than converted into ordinary parser failures.

        security_report = validate_excel_security(
            validation.filename,
            file_bytes,
        )

        if not security_report.security_passed:

            raise ExcelStructureError(
                "Excel security validation failed."
            )

        if (
            security_report.file_hash
            != validation.file_hash
        ):

            raise ExcelStructureError(
                "Document fingerprint mismatch during "
                "security validation."
            )

        context = ExcelExtractionContext()

        apply_security_report(
            security_report,
            context,
        )

        failure = None

        formula_workbook = None
        cached_workbook = None

        try:

            inspect_workbook_archive(
                file_bytes,
                context,
            )

            # ------------------------------------------------
            # SECURITY VALIDATION HAS PASSED.
            # OPENPYXL PROCESSING CAN NOW BEGIN.
            # ------------------------------------------------

            formula_workbook = load_workbook(
                io.BytesIO(file_bytes),
                read_only=True,
                data_only=False,
                keep_links=False,
                keep_vba=False,
            )

            cached_workbook = load_workbook(
                io.BytesIO(file_bytes),
                read_only=True,
                data_only=True,
                keep_links=False,
                keep_vba=False,
            )

            worksheets = formula_workbook.worksheets

            if len(worksheets) > MAX_WORKSHEETS:

                context.mark_truncated(
                    "Workbook exceeds the maximum "
                    "worksheet limit."
                )

            if len(formula_workbook.chartsheets) > 0:

                context.add_warning(
                    "CHARTSHEETS_DETECTED",
                    "Workbook contains chart-only sheets.",
                )

            for worksheet in worksheets[:MAX_WORKSHEETS]:

                if (
                    context.processed_cells
                    >= MAX_TOTAL_CELLS
                    or context.character_count
                    >= MAX_EXTRACTED_CHARACTERS
                    or len(context.blocks)
                    >= MAX_CONTENT_BLOCKS
                ):

                    context.mark_truncated(
                        "Workbook extraction limit reached."
                    )

                    break

                cached_worksheet = cached_workbook[
                    worksheet.title
                ]

                extract_worksheet(
                    worksheet,
                    cached_worksheet,
                    context,
                )

                if context.truncated:

                    break

        except Exception:

            failure = DocumentFailure(
                error_code="EXCEL_EXTRACTION_FAILED",
                message=(
                    "The Excel document could not "
                    "be fully processed."
                ),
                recoverable=True,
            )

            context.incomplete = True

        finally:

            if formula_workbook is not None:

                formula_workbook.close()

            if cached_workbook is not None:

                cached_workbook.close()

        extracted_text = context.extracted_text

        if failure is not None:

            status = DocumentStatus.FAILED

        elif context.incomplete:

            status = DocumentStatus.PARTIAL

        elif not extracted_text.strip():

            status = DocumentStatus.FAILED

            failure = DocumentFailure(
                error_code="NO_READABLE_EXCEL_CONTENT",
                message=(
                    "No readable spreadsheet cells "
                    "were found."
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

        metadata = DocumentMetadata(
            document_type="excel_spreadsheet",
            mime_type=validation.mime_type,
            file_extension=validation.extension,
            original_filename=validation.filename,
            file_hash=validation.file_hash,
            extraction_method=(
                ExtractionMethod.SPREADSHEET_PARSER
            ),
            extraction_complete=extraction_complete,
            warnings=[
                warning.message
                for warning in context.warnings
            ],
        )

        if context.contains_images:

            metadata.unreadable_sections.append(
                "Embedded spreadsheet visual content"
            )

        if context.incomplete:

            context.uncertainties.append(
                "Extracted spreadsheet content may not "
                "represent the complete original workbook."
            )

        return UniversalDocument(
            filename=validation.filename,
            document_format=DocumentFormat.XLSX,
            status=status,
            file_size_bytes=validation.file_size_bytes,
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
                time.perf_counter() - started_at
            ),
        )


# ============================================================
# PUBLIC INTERFACE
# ============================================================

excel_extractor = ExcelExtractor()


def extract_excel_document(
    filename: str,
    file_bytes: bytes,
) -> UniversalDocument:

    return excel_extractor.extract(
        filename,
        file_bytes,
    )


def extract_excel_evidence(
    filename: str,
    file_bytes: bytes,
    evidence_type: EvidenceType = EvidenceType.SPREADSHEET,
) -> EvidenceRecord:

    document = extract_excel_document(
        filename,
        file_bytes,
    )

    if not document.ready_for_analysis:

        raise ExcelContentError(
            "Excel document extraction is incomplete "
            "or unsuccessful."
        )

    return document.to_evidence_record(
        evidence_type=evidence_type,
    )
