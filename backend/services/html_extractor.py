
from __future__ import annotations

import time
import re
import unicodedata

from dataclasses import dataclass, field
from html.parser import HTMLParser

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


from backend.services.html_security import (
    HTMLSecurityReport,
    HTMLSecurityError,
    HTMLStructureError as HTMLSecurityStructureError,
    validate_html_security,
)

from backend.services.document_validator import (
    validate_document,
    decode_document_text,
    UnsupportedDocumentError,
)


# ============================================================
# RESOURCE LIMITS
# ============================================================

MAX_HTML_TAGS = 50000
MAX_HTML_DEPTH = 100
MAX_EXTRACTED_CHARACTERS = 50000
MAX_CONTENT_BLOCKS = 500
MAX_TABLES = 50
MAX_TABLE_ROWS = 1000
MAX_TABLE_COLUMNS = 100
MAX_CELL_CHARACTERS = 5000
MAX_WARNINGS = 100


# ============================================================
# HTML CONSTANTS
# ============================================================

VOID_TAGS = frozenset({
    "area", "base", "br", "col",
    "embed", "hr", "img", "input",
    "link", "meta", "param", "source",
    "track", "wbr",
})

BLOCK_TAGS = frozenset({
    "html", "body", "main", "article",
    "section", "header", "footer",
    "div", "p", "blockquote", "pre",
    "address", "li", "ul", "ol",
    "dl", "dt", "dd", "br", "hr",
    "figure", "figcaption", "table",
    "tr", "h1", "h2", "h3",
    "h4", "h5", "h6",
})

HEADING_TAGS = frozenset({
    "h1", "h2", "h3",
    "h4", "h5", "h6",
})

IGNORED_TAGS = frozenset({
    "head", "script", "style",
    "iframe", "object", "embed",
    "template", "svg", "canvas",
    "noscript",
})

ACTIVE_TAGS = frozenset({
    "script", "iframe", "object",
    "embed", "form",
})

RESOURCE_ATTRIBUTES = frozenset({
    "src", "srcset", "href",
    "background", "poster",
    "action", "formaction", "data",
})

HIDDEN_STYLE_PATTERN = re.compile(
    r"(?:^|;)\s*"
    r"(?:display\s*:\s*none|"
    r"visibility\s*:\s*(?:hidden|collapse))"
    r"\s*(?:!important)?\s*(?:;|$)",
    re.IGNORECASE,
)


# ============================================================
# EXCEPTIONS
# ============================================================

class HTMLExtractionError(Exception):
    pass


class HTMLContentError(HTMLExtractionError):
    pass


class HTMLResourceLimitError(HTMLExtractionError):
    pass


class HTMLStructureError(HTMLExtractionError):
    pass


# ============================================================
# TEXT NORMALIZATION
# ============================================================

def normalize_html_text(value: str) -> str:

    value = unicodedata.normalize(
        "NFC",
        value,
    )

    value = value.replace(
        "\r\n", "\n"
    ).replace(
        "\r", "\n"
    )

    value = re.sub(
        r"[ \t\f\v]+",
        " ",
        value,
    )

    lines = [
        line.strip()
        for line in value.split("\n")
    ]

    return "\n".join(
        line for line in lines if line
    ).strip()


def contains_unsafe_controls(
    value: str,
) -> bool:

    return any(
        unicodedata.category(character) == "Cc"
        and character not in "\n\r\t"
        for character in value
    )


# ============================================================
# EXTRACTION CONTEXT
# ============================================================

@dataclass
class HTMLExtractionContext:

    blocks: list[DocumentBlock] = field(
        default_factory=list
    )

    tables: list[DocumentTable] = field(
        default_factory=list
    )

    warnings: list[DocumentWarning] = field(
        default_factory=list
    )

    uncertainties: list[str] = field(
        default_factory=list
    )

    text_parts: list[str] = field(
        default_factory=list
    )

    warning_keys: set[str] = field(
        default_factory=set
    )

    character_count: int = 0

    truncated: bool = False

    incomplete: bool = False

    contains_images: bool = False

    def add_warning(
        self,
        code: str,
        message: str,
        *,
        incomplete: bool = True,
    ) -> None:

        if incomplete:
            self.incomplete = True

        if code in self.warning_keys:
            return

        if len(self.warnings) >= MAX_WARNINGS:

            self.incomplete = True

            return

        self.warning_keys.add(code)

        self.warnings.append(
            DocumentWarning(
                code=code,
                message=message,
                source=SourceLocation(
                    section_name="html",
                ),
            )
        )

    def mark_truncated(
        self,
        message: str,
    ) -> None:

        self.truncated = True

        self.add_warning(
            "HTML_EXTRACTION_LIMIT_REACHED",
            message,
        )

    def add_block(
        self,
        text: str,
        content_type: ContentType,
        section_name: str = "html_body",
    ) -> None:

        text = normalize_html_text(text)

        if not text:
            return

        if len(self.blocks) >= MAX_CONTENT_BLOCKS:

            self.mark_truncated(
                "HTML content block limit reached."
            )

            return

        separator_length = (
            2 if self.text_parts else 0
        )

        remaining = (
            MAX_EXTRACTED_CHARACTERS
            - self.character_count
            - separator_length
        )

        if remaining <= 0:

            self.mark_truncated(
                "HTML text extraction limit reached."
            )

            return

        if len(text) > remaining:

            text = text[:remaining]

            self.mark_truncated(
                "HTML extracted text was truncated."
            )

        if contains_unsafe_controls(text):

            self.add_warning(
                "HTML_UNSAFE_TEXT_CONTROLS",
                "HTML contains unsafe control characters.",
            )

        block_number = len(self.blocks) + 1

        self.blocks.append(
            DocumentBlock(
                content_type=content_type,
                text=text,
                source=SourceLocation(
                    section_name=section_name,
                    paragraph_number=block_number,
                    source_path=(
                        f"html/blocks/{block_number}"
                    ),
                ),
                extraction_method=(
                    ExtractionMethod.DOCUMENT_PARSER
                ),
            )
        )

        self.text_parts.append(text)

        self.character_count += (
            len(text) + separator_length
        )

    @property
    def extracted_text(self) -> str:

        return "\n\n".join(
            self.text_parts
        )


# ============================================================
# INTERNAL TABLE STATE
# ============================================================

@dataclass
class HTMLTableState:

    rows: list[list[str | None]] = field(
        default_factory=list
    )

    current_row: list[str | None] | None = None

    cell_parts: list[str] | None = None

    row_header_flags: list[bool] = field(
        default_factory=list
    )

    first_row_is_header: bool = False

    current_cell_is_header: bool = False

    caption_parts: list[str] = field(
        default_factory=list
    )

    inside_caption: bool = False

    truncated: bool = False


# ============================================================
# STATIC HTML PARSER
# ============================================================

class UniversalHTMLParser(HTMLParser):

    def __init__(
        self,
        context: HTMLExtractionContext,
    ):

        super().__init__(
            convert_charrefs=True
        )

        self.context = context

        self.stack: list[
            tuple[str, bool]
        ] = []

        self.text_buffer: list[str] = []

        self.buffer_characters = 0

        self.tag_count = 0

        self.table_state: HTMLTableState | None = None

        self.nested_table_depth = 0

        self.current_heading = False

    @property
    def inside_ignored_content(self) -> bool:

        return any(
            ignored
            for _, ignored in self.stack
        )

    def count_tag(self) -> None:

        self.tag_count += 1

        if self.tag_count > MAX_HTML_TAGS:

            raise HTMLResourceLimitError(
                "HTML exceeds its tag limit."
            )

    def flush_text(self) -> None:

        if not self.text_buffer:
            return

        text = "".join(
            self.text_buffer
        )

        content_type = (
            ContentType.HEADING
            if self.current_heading
            else ContentType.PARAGRAPH
        )

        self.context.add_block(
            text,
            content_type,
        )

        self.text_buffer.clear()

        self.buffer_characters = 0

    def append_text(
        self,
        text: str,
    ) -> None:

        if not text:
            return

        remaining = (
            MAX_EXTRACTED_CHARACTERS
            - self.context.character_count
            - self.buffer_characters
        )

        if remaining <= 0:

            self.context.mark_truncated(
                "HTML text buffer limit reached."
            )

            return

        if len(text) > remaining:

            text = text[:remaining]

            self.context.mark_truncated(
                "HTML text buffer was truncated."
            )

        self.text_buffer.append(text)

        self.buffer_characters += len(text)

    def inspect_attributes(
        self,
        tag: str,
        attributes: dict,
    ) -> None:

        if tag in ACTIVE_TAGS or any(
            name.startswith("on")
            for name in attributes
        ):

            self.context.add_warning(
                "HTML_ACTIVE_CONTENT",
                "Active HTML content was not executed.",
            )

        if any(
            name in RESOURCE_ATTRIBUTES
            for name in attributes
        ):

            self.context.add_warning(
                "HTML_RESOURCES_NOT_LOADED",
                "Linked resources were not accessed.",
                incomplete=False,
            )

        if tag in {"style", "link"} or (
            "style" in attributes
            or "class" in attributes
        ):

            self.context.add_warning(
                "HTML_CSS_NOT_EVALUATED",
                "CSS rendering and visibility were not fully evaluated.",
            )

        for name, value in attributes.items():

            if name not in RESOURCE_ATTRIBUTES:
                continue

            normalized = re.sub(
                r"[\x00-\x20]+",
                "",
                str(value or ""),
            ).casefold()

            if normalized.startswith(
                ("javascript:", "vbscript:")
            ):

                self.context.add_warning(
                    "HTML_UNSAFE_RESOURCE_URI",
                    "An active resource URI was ignored.",
                )

        if (
            tag == "meta"
            and str(
                attributes.get("http-equiv", "")
            ).casefold() == "refresh"
        ):

            self.context.add_warning(
                "HTML_REDIRECT_IGNORED",
                "Automatic HTML redirection was ignored.",
            )

    def is_hidden(
        self,
        attributes: dict,
    ) -> bool:

        if "hidden" in attributes:
            return True

        if str(
            attributes.get("aria-hidden", "")
        ).casefold() == "true":

            return True

        style = str(
            attributes.get("style") or ""
        )

        return bool(
            HIDDEN_STYLE_PATTERN.search(style)
        )

    def start_table(self) -> None:

        self.flush_text()

        if self.table_state is not None:

            self.nested_table_depth += 1

            self.context.add_warning(
                "HTML_NESTED_TABLE",
                "Nested table structure requires separate interpretation.",
            )

            return

        self.table_state = HTMLTableState()

    def finish_cell(self) -> None:

        table = self.table_state

        if table is None:
            return

        if table.cell_parts is None:
            return

        value = normalize_html_text(
            "".join(table.cell_parts)
        )

        if table.current_row is None:

            table.current_row = []

            self.context.add_warning(
                "HTML_IMPLICIT_TABLE_ROW",
                "A table cell appeared outside an explicit row.",
            )

        if len(
            table.current_row
        ) >= MAX_TABLE_COLUMNS:

            table.truncated = True

            self.context.mark_truncated(
                "HTML table column limit reached."
            )

        else:

            table.current_row.append(
                value if value else None
            )

            table.row_header_flags.append(
                table.current_cell_is_header
            )

        table.cell_parts = None

    def finish_row(self) -> None:

        table = self.table_state

        if table is None:
            return

        self.finish_cell()

        if table.current_row is None:
            return

        if table.current_row:

            if len(table.rows) >= MAX_TABLE_ROWS:

                table.truncated = True

                self.context.mark_truncated(
                    "HTML table row limit reached."
                )

            else:

                if not table.rows:

                    table.first_row_is_header = (
                        bool(table.row_header_flags)
                        and all(table.row_header_flags)
                    )

                table.rows.append(
                    table.current_row
                )

        table.current_row = None

        table.row_header_flags = []

    def finish_table(self) -> None:

        if self.nested_table_depth:

            self.nested_table_depth -= 1

            return

        table = self.table_state

        if table is None:
            return

        self.finish_row()

        self.table_state = None

        if not table.rows:
            return

        if len(
            self.context.tables
        ) >= MAX_TABLES:

            self.context.mark_truncated(
                "HTML table count limit reached."
            )

            return

        widths = {
            len(row)
            for row in table.rows
        }

        if len(widths) > 1:

            self.context.add_warning(
                "HTML_IRREGULAR_TABLE",
                "Table rows contain different column counts.",
            )

        headers = []

        rows = table.rows

        if table.first_row_is_header:

            headers = [
                value or ""
                for value in rows[0]
            ]

            rows = rows[1:]

        title = normalize_html_text(
            "".join(table.caption_parts)
        )[:255]

        table_number = (
            len(self.context.tables) + 1
        )

        self.context.tables.append(
            DocumentTable(
                title=title or None,
                headers=headers,
                rows=rows,
                source=SourceLocation(
                    section_name="html_table",
                    source_path=(
                        f"html/tables/{table_number}"
                    ),
                ),
                truncated=table.truncated,
            )
        )

        if title:

            self.context.add_block(
                title,
                ContentType.HEADING,
                "html_table_caption",
            )

        for row in table.rows:

            self.context.add_block(
                " | ".join(
                    value or ""
                    for value in row
                ),
                ContentType.TABLE,
                "html_table",
            )

    def handle_starttag(
        self,
        tag,
        attrs,
    ):

        self.count_tag()

        tag = tag.casefold()

        attributes = {
            name.casefold(): value
            for name, value in attrs
        }

        self.inspect_attributes(
            tag,
            attributes,
        )

        parent_ignored = (
            self.inside_ignored_content
        )

        hidden = self.is_hidden(
            attributes
        )

        if hidden:

            self.context.add_warning(
                "HTML_HIDDEN_CONTENT",
                "Explicitly hidden HTML content was excluded.",
            )

        ignored = (
            parent_ignored
            or hidden
            or tag in IGNORED_TAGS
        )

        if tag in IGNORED_TAGS and tag != "head":

            self.context.add_warning(
                "HTML_NON_TEXT_CONTENT",
                "Non-text or inactive HTML sections were excluded.",
            )

        if tag not in VOID_TAGS:

            if len(self.stack) >= MAX_HTML_DEPTH:

                raise HTMLResourceLimitError(
                    "HTML nesting depth limit exceeded."
                )

            self.stack.append(
                (tag, ignored)
            )

        if ignored:
            return

        if tag == "img":

            self.context.contains_images = True

            self.context.add_warning(
                "HTML_IMAGE_NOT_EXTRACTED",
                "Image content was not visually analyzed.",
            )

            alt = attributes.get("alt")

            if alt:

                self.handle_data(
                    f" [Image description: {alt}] "
                )

            return

        if tag in {
            "input", "select", "textarea",
            "video", "audio", "picture",
        }:

            self.context.add_warning(
                "HTML_COMPLEX_CONTENT",
                "Interactive or multimedia content was not fully extracted.",
            )

        if tag == "table":

            self.start_table()

            return

        if self.table_state is not None:

            if self.nested_table_depth:
                return

            table = self.table_state

            if tag == "caption":

                table.inside_caption = True

            elif tag == "tr":

                self.finish_row()

                table.current_row = []

                table.row_header_flags = []

            elif tag in {"td", "th"}:

                self.finish_cell()

                table.cell_parts = []

                table.current_cell_is_header = (
                    tag == "th"
                )

                for attribute in {
                    "rowspan", "colspan"
                }:

                    if str(
                        attributes.get(attribute, "1")
                    ) != "1":

                        self.context.add_warning(
                            "HTML_MERGED_TABLE_CELLS",
                            "Merged table cells were not expanded.",
                        )

            elif tag in BLOCK_TAGS:

                self.handle_data("\n")

            return

        if tag in BLOCK_TAGS:

            self.flush_text()

        if tag in HEADING_TAGS:

            self.current_heading = True

    def handle_endtag(
        self,
        tag,
    ):

        self.count_tag()

        tag = tag.casefold()

        if tag in VOID_TAGS:
            return

        matching_index = None

        for index in range(
            len(self.stack) - 1,
            -1,
            -1,
        ):

            if self.stack[index][0] == tag:

                matching_index = index

                break

        if matching_index is None:

            self.context.add_warning(
                "HTML_UNMATCHED_END_TAG",
                "HTML contains unmatched closing tags.",
            )

            return

        ignored = self.stack[
            matching_index
        ][1]

        if matching_index != len(self.stack) - 1:

            self.context.add_warning(
                "HTML_IMPLICIT_TAG_CLOSURE",
                "HTML contains implicitly closed or malformed elements.",
            )

        del self.stack[matching_index:]

        if ignored:
            return

        if tag == "table":

            self.finish_table()

            return

        if self.table_state is not None:

            if self.nested_table_depth:
                return

            if tag in {"td", "th"}:

                self.finish_cell()

            elif tag == "tr":

                self.finish_row()

            elif tag == "caption":

                self.table_state.inside_caption = False

            elif tag in BLOCK_TAGS:

                self.handle_data("\n")

            return

        if tag in BLOCK_TAGS:

            self.flush_text()

        if tag in HEADING_TAGS:

            self.current_heading = False

    def handle_startendtag(
        self,
        tag,
        attrs,
    ):

        self.handle_starttag(
            tag,
            attrs,
        )

        if tag.casefold() not in VOID_TAGS:

            self.handle_endtag(tag)

    def handle_data(
        self,
        data,
    ):

        if self.inside_ignored_content:
            return

        if self.nested_table_depth:
            return

        if self.table_state is not None:

            table = self.table_state

            if table.inside_caption:

                remaining = 255 - sum(
                    len(part)
                    for part in table.caption_parts
                )

                if len(data) > remaining:

                    self.context.mark_truncated(
                        "HTML table caption limit reached."
                    )

                if remaining > 0:

                    table.caption_parts.append(
                        data[:remaining]
                    )

                return

            if table.cell_parts is not None:

                used = sum(
                    len(part)
                    for part in table.cell_parts
                )

                remaining = (
                    MAX_CELL_CHARACTERS - used
                )

                if len(data) > remaining:

                    table.truncated = True

                    self.context.mark_truncated(
                        "HTML table cell limit reached."
                    )

                if remaining > 0:

                    table.cell_parts.append(
                        data[:remaining]
                    )

                return

            if data.strip():

                self.context.add_warning(
                    "HTML_UNSTRUCTURED_TABLE_TEXT",
                    "Text appeared outside a recognized table cell.",
                )

                self.append_text(data)

            return

        self.append_text(data)

    def handle_comment(
        self,
        data,
    ):

        # Comments are not treated as visible evidence.

        return

    def handle_decl(
        self,
        decl,
    ):

        if not decl.casefold().startswith(
            "doctype html"
        ):

            self.context.add_warning(
                "HTML_UNRECOGNIZED_DECLARATION",
                "An unrecognized HTML declaration was ignored.",
            )

    def unknown_decl(
        self,
        data,
    ):

        self.context.add_warning(
            "HTML_UNKNOWN_DECLARATION",
            "An unknown HTML declaration was ignored.",
        )

    def finalize(self) -> None:

        if self.table_state is not None:

            self.context.add_warning(
                "HTML_UNCLOSED_TABLE",
                "HTML contains an unclosed table.",
            )

            self.nested_table_depth = 0

            self.finish_table()

        if self.stack:

            self.context.add_warning(
                "HTML_UNCLOSED_ELEMENTS",
                "HTML contains unclosed elements.",
            )

        self.flush_text()


# ============================================================
# UNIVERSAL HTML EXTRACTOR
# ============================================================


# ============================================================
# MANDATORY HTML SECURITY INTEGRATION
# ============================================================

def verify_html_security_report(
    report: HTMLSecurityReport,
    validation,
) -> None:

    if not report.security_passed:

        raise HTMLSecurityStructureError(
            "HTML security validation did not pass."
        )

    if report.file_hash != validation.file_hash:

        raise HTMLSecurityStructureError(
            "HTML security fingerprint mismatch."
        )

    if report.filename != validation.filename:

        raise HTMLSecurityStructureError(
            "HTML security filename mismatch."
        )

    if report.file_size_bytes != validation.file_size_bytes:

        raise HTMLSecurityStructureError(
            "HTML security file size mismatch."
        )


def apply_html_security_report(
    report: HTMLSecurityReport,
    context: HTMLExtractionContext,
) -> None:

    if not report.security_passed:

        raise HTMLSecurityStructureError(
            "An unsuccessful security report cannot be applied."
        )

    informational_warnings = {
        "HTML_AUTHENTICITY_NOT_VERIFIED",
        "HTML_RESOURCES_NOT_LOADED",
    }

    for warning in report.warnings:

        incomplete = (
            warning.code not in informational_warnings
        )

        if incomplete:
            context.incomplete = True

        if warning.code in context.warning_keys:
            continue

        if len(context.warnings) >= MAX_WARNINGS:

            context.incomplete = True
            continue

        context.warning_keys.add(
            warning.code
        )

        context.warnings.append(
            DocumentWarning(
                code=warning.code,
                message=warning.message,
                source=SourceLocation(
                    section_name="html_security",
                    source_path=warning.source_path,
                ),
            )
        )

    if report.active_content_detected:

        context.add_warning(
            "HTML_ACTIVE_CONTENT",
            "Active HTML content was not executed.",
        )

    if report.hidden_content_detected:

        context.add_warning(
            "HTML_HIDDEN_CONTENT",
            "Hidden HTML content requires review.",
        )

    if report.css_detected:

        context.add_warning(
            "HTML_CSS_NOT_EVALUATED",
            "CSS rendering and visibility were not evaluated.",
        )

    if report.embedded_content_detected:

        raise HTMLSecurityStructureError(
            "Embedded HTML content cannot enter extraction."
        )

    if report.external_resources_detected:

        context.add_warning(
            "HTML_RESOURCES_NOT_LOADED",
            "External resources were not accessed.",
            incomplete=False,
        )

    if any(
        warning.code == "HTML_IMAGE_NOT_EXTRACTED"
        for warning in report.warnings
    ):

        context.contains_images = True


class HTMLExtractor:

    def extract(
        self,
        filename: str,
        file_bytes: bytes,
    ) -> UniversalDocument:

        started_at = time.perf_counter()

        validation = validate_document(
            filename,
            file_bytes,
        )

        if (
            validation.document_format
            != DocumentFormat.HTML
        ):

            raise UnsupportedDocumentError(
                "HTML extraction requires an HTML or HTM file."
            )


        # Mandatory security gate.
        # Security exceptions deliberately propagate.
        # Unsafe documents never reach the extraction parser.

        security_report = validate_html_security(
            filename,
            file_bytes,
        )

        verify_html_security_report(
            security_report,
            validation,
        )

        context = HTMLExtractionContext()

        apply_html_security_report(
            security_report,
            context,
        )

        failure = None

        try:

            text, encoding = decode_document_text(
                file_bytes
            )

            parser = UniversalHTMLParser(
                context
            )

            parser.feed(text)

            parser.close()

            parser.finalize()

        except HTMLResourceLimitError:

            context.incomplete = True

            failure = DocumentFailure(
                error_code="HTML_RESOURCE_LIMIT_EXCEEDED",
                message=(
                    "HTML exceeded its safe processing limits."
                ),
                recoverable=True,
            )

        except HTMLStructureError:

            context.incomplete = True

            failure = DocumentFailure(
                error_code="INVALID_HTML_STRUCTURE",
                message=(
                    "HTML structure could not be processed."
                ),
                recoverable=True,
            )

        except Exception:

            context.incomplete = True

            failure = DocumentFailure(
                error_code="HTML_EXTRACTION_FAILED",
                message=(
                    "HTML document extraction failed."
                ),
                recoverable=True,
            )

        extracted_text = (
            context.extracted_text
        )

        if failure is not None:

            status = DocumentStatus.FAILED

        elif not extracted_text.strip():

            status = DocumentStatus.FAILED

            failure = DocumentFailure(
                error_code="NO_READABLE_HTML_CONTENT",
                message=(
                    "No readable HTML text was found."
                ),
                recoverable=True,
            )

        elif context.incomplete:

            status = DocumentStatus.PARTIAL

        else:

            status = DocumentStatus.COMPLETED

        context.uncertainties.append(
            "HTML content is user-supplied evidence. "
            "Its origin and authenticity have not "
            "been independently verified."
        )

        context.uncertainties.append(
            "HTML was processed as static source. "
            "Browser rendering, JavaScript and external "
            "resources were not evaluated."
        )

        if context.incomplete:

            context.uncertainties.append(
                "Some HTML content could not be "
                "reliably extracted."
            )

        unreadable_sections = []

        if context.contains_images:

            unreadable_sections.append(
                "HTML images"
            )

        metadata = DocumentMetadata(
            document_type="html",
            mime_type=validation.mime_type,
            file_extension=validation.extension,
            original_filename=validation.filename,
            file_hash=validation.file_hash,
            extraction_method=(
                ExtractionMethod.DOCUMENT_PARSER
            ),
            extraction_complete=(
                status == DocumentStatus.COMPLETED
            ),
            unreadable_sections=unreadable_sections,
            uncertainties=context.uncertainties,
            warnings=[
                warning.message
                for warning in context.warnings
            ],
        )

        return UniversalDocument(
            filename=validation.filename,
            document_format=DocumentFormat.HTML,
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

html_extractor = HTMLExtractor()


def extract_html_document(
    filename: str,
    file_bytes: bytes,
) -> UniversalDocument:

    return html_extractor.extract(
        filename,
        file_bytes,
    )


def extract_html_evidence(
    filename: str,
    file_bytes: bytes,
    evidence_type: EvidenceType = EvidenceType.OTHER,
) -> EvidenceRecord:

    document = extract_html_document(
        filename,
        file_bytes,
    )

    if not document.ready_for_analysis:

        raise HTMLContentError(
            "HTML document is not ready for evidence analysis."
        )

    return document.to_evidence_record(
        evidence_type=evidence_type,
    )
