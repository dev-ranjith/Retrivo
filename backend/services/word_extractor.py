
import io
import re
import time
import zipfile

from defusedxml import ElementTree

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


# ============================================================
# EXTRACTION LIMITS
# ============================================================

MAX_EXTRACTED_CHARACTERS = 50000
MAX_CONTENT_BLOCKS = 500
MAX_TABLES = 50
MAX_TABLE_ROWS = 1000
MAX_TABLE_COLUMNS = 100
MAX_WARNINGS = 100

WORD_NAMESPACE = (
    "http://schemas.openxmlformats.org/"
    "wordprocessingml/2006/main"
)

W = "{" + WORD_NAMESPACE + "}"


# ============================================================
# EXTRACTION EXCEPTIONS
# ============================================================

class WordExtractionError(Exception):
    pass


class WordContentError(WordExtractionError):
    pass


# ============================================================
# XML HELPERS
# ============================================================

def local_name(tag: str) -> str:

    return tag.rsplit("}", 1)[-1]


def parse_word_xml(content: bytes):

    return ElementTree.fromstring(
        content,
        forbid_dtd=True,
        forbid_entities=True,
        forbid_external=True,
    )


def extract_paragraph_text(paragraph) -> str:

    fragments = []

    for element in paragraph.iter():

        if element.tag == W + "t":

            fragments.append(
                element.text or ""
            )

        elif element.tag == W + "tab":

            fragments.append("\t")

        elif element.tag in {
            W + "br",
            W + "cr",
        }:

            fragments.append("\n")

        elif element.tag == W + "noBreakHyphen":

            fragments.append("\u2011")

        elif element.tag == W + "softHyphen":

            fragments.append("\u00ad")

    return "".join(fragments).strip()


def get_paragraph_content_type(paragraph):

    properties = paragraph.find(
        W + "pPr"
    )

    if properties is None:

        return ContentType.PARAGRAPH

    style = properties.find(
        W + "pStyle"
    )

    if style is None:

        return ContentType.PARAGRAPH

    style_name = style.attrib.get(
        W + "val",
        "",
    ).lower()

    if (
        style_name.startswith("heading")
        or style_name in {
            "title",
            "subtitle",
        }
    ):

        return ContentType.HEADING

    return ContentType.PARAGRAPH


# ============================================================
# EXTRACTION CONTEXT
# ============================================================

class WordExtractionContext:

    def __init__(self):

        self.blocks = []
        self.tables = []
        self.warnings = []
        self.uncertainties = []

        self.text_parts = []

        self.character_count = 0

        self.truncated = False
        self.incomplete = False
        self.contains_images = False

        self.warning_codes = set()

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

        if code in self.warning_codes:

            return

        self.warning_codes.add(code)

        if len(self.warnings) >= MAX_WARNINGS:

            return

        self.warnings.append(
            DocumentWarning(
                code=code,
                message=message,
                source=source,
            )
        )

    def mark_truncated(self, message):

        self.truncated = True
        self.incomplete = True

        self.add_warning(
            "EXTRACTION_LIMIT_REACHED",
            message,
        )

    def add_block(
        self,
        text,
        content_type,
        source,
    ):

        if not text.strip():

            return False

        if len(self.blocks) >= MAX_CONTENT_BLOCKS:

            self.mark_truncated(
                "Maximum content block limit reached."
            )

            return False

        separator_size = (
            2 if self.text_parts else 0
        )

        remaining = (
            MAX_EXTRACTED_CHARACTERS
            - self.character_count
            - separator_size
        )

        if remaining <= 0:

            self.mark_truncated(
                "Maximum extracted text limit reached."
            )

            return False

        if len(text) > remaining:

            text = text[:remaining]

            self.mark_truncated(
                "Document text exceeded the extraction limit."
            )

        block = DocumentBlock(
            content_type=content_type,
            text=text,
            source=source,
            extraction_method=(
                ExtractionMethod.DOCUMENT_PARSER
            ),
        )

        self.blocks.append(block)
        self.text_parts.append(text)

        self.character_count += (
            len(text) + separator_size
        )

        return True

    @property
    def extracted_text(self):

        return "\n\n".join(self.text_parts)


# ============================================================
# UNSUPPORTED CONTENT DETECTION
# ============================================================

def inspect_complex_content(
    root,
    context,
    source,
):

    unsupported_elements = {
        "txbxContent": (
            "TEXT_BOX_DETECTED",
            "Document contains text boxes requiring "
            "additional layout-aware extraction.",
        ),
        "altChunk": (
            "ALTERNATIVE_CONTENT",
            "Document contains imported alternative content.",
        ),
        "ins": (
            "TRACKED_CHANGES",
            "Document contains tracked insertions or deletions.",
        ),
        "del": (
            "TRACKED_CHANGES",
            "Document contains tracked insertions or deletions.",
        ),
        "moveFrom": (
            "TRACKED_CHANGES",
            "Document contains tracked text movements.",
        ),
        "moveTo": (
            "TRACKED_CHANGES",
            "Document contains tracked text movements.",
        ),
        "footnoteReference": (
            "FOOTNOTES_DETECTED",
            "Document contains footnotes requiring "
            "additional extraction.",
        ),
        "endnoteReference": (
            "ENDNOTES_DETECTED",
            "Document contains endnotes requiring "
            "additional extraction.",
        ),
        "commentReference": (
            "COMMENTS_DETECTED",
            "Document contains comments requiring "
            "additional extraction.",
        ),
        "sdt": (
            "CONTENT_CONTROL_DETECTED",
            "Document contains structured content controls.",
        ),
        "object": (
            "EMBEDDED_OBJECT_DETECTED",
            "Document contains an embedded object.",
        ),
        "oMath": (
            "EQUATION_DETECTED",
            "Document contains mathematical equations.",
        ),
        "AlternateContent": (
            "ALTERNATE_CONTENT_DETECTED",
            "Document contains alternate rendering content.",
        ),
        "sym": (
            "SYMBOL_DETECTED",
            "Document contains font-dependent symbols.",
        ),
        "fldChar": (
            "DYNAMIC_FIELD_DETECTED",
            "Document contains dynamic Word fields.",
        ),
        "fldSimple": (
            "DYNAMIC_FIELD_DETECTED",
            "Document contains dynamic Word fields.",
        ),
        "vanish": (
            "HIDDEN_TEXT_DETECTED",
            "Document contains hidden text formatting.",
        ),
    }

    for element in root.iter():

        name = local_name(element.tag)

        if name in {
            "drawing",
            "pict",
            "blip",
            "imagedata",
        }:

            context.contains_images = True

            context.add_warning(
                "EMBEDDED_VISUAL_CONTENT",
                "Document contains visual content requiring "
                "additional vision analysis.",
                source,
            )

        if name in unsupported_elements:

            code, message = unsupported_elements[name]

            context.add_warning(
                code,
                message,
                source,
            )


# ============================================================
# TABLE EXTRACTION
# ============================================================

def extract_word_table(
    table_element,
    context,
    source,
):

    if len(context.tables) >= MAX_TABLES:

        context.mark_truncated(
            "Maximum table limit reached."
        )

        return

    rows = []
    headers = []

    table_truncated = False
    table_character_count = 0

    grid = table_element.find(
        W + "tblGrid"
    )

    if grid is not None:

        grid_columns = len(
            grid.findall(W + "gridCol")
        )

        if grid_columns > MAX_TABLE_COLUMNS:

            context.mark_truncated(
                "Table exceeds the maximum column limit."
            )

            return

    row_elements = table_element.findall(
        W + "tr"
    )

    if len(row_elements) > MAX_TABLE_ROWS:

        table_truncated = True

        context.mark_truncated(
            "Table exceeds the maximum row limit."
        )

    for row_index, row_element in enumerate(
        row_elements[:MAX_TABLE_ROWS],
        start=1,
    ):

        values = []

        cells = row_element.findall(
            W + "tc"
        )

        if len(cells) > MAX_TABLE_COLUMNS:

            table_truncated = True

            context.mark_truncated(
                "Table row exceeds the column limit."
            )

        row_properties = row_element.find(
            W + "trPr"
        )

        if row_properties is not None:

            if (
                row_properties.find(
                    W + "gridBefore"
                ) is not None
                or row_properties.find(
                    W + "gridAfter"
                ) is not None
            ):

                context.add_warning(
                    "IRREGULAR_TABLE_GRID",
                    "Table contains omitted grid cells.",
                    source,
                )

        for cell in cells[:MAX_TABLE_COLUMNS]:

            properties = cell.find(
                W + "tcPr"
            )

            if properties is not None:

                if (
                    properties.find(
                        W + "gridSpan"
                    ) is not None
                    or properties.find(
                        W + "vMerge"
                    ) is not None
                    or properties.find(
                        W + "hMerge"
                    ) is not None
                ):

                    context.add_warning(
                        "MERGED_TABLE_CELLS",
                        "Table contains merged cells. "
                        "Physical cell order is preserved, "
                        "but the visual grid requires review.",
                        source,
                    )

            if cell.find(W + "tbl") is not None:

                context.add_warning(
                    "NESTED_TABLE_DETECTED",
                    "Nested table content requires "
                    "additional structured extraction.",
                    source,
                )

            paragraphs = cell.findall(
                W + "p"
            )

            cell_text = "\n".join(
                extract_paragraph_text(paragraph)
                for paragraph in paragraphs
            ).strip()

            remaining = (
                MAX_EXTRACTED_CHARACTERS
                - context.character_count
                - table_character_count
            )

            if remaining <= 0:

                table_truncated = True

                context.mark_truncated(
                    "Table text exceeded extraction limits."
                )

                break

            if len(cell_text) > remaining:

                cell_text = cell_text[:remaining]

                table_truncated = True

                context.mark_truncated(
                    "Table cell exceeded extraction limits."
                )

            values.append(cell_text)

            table_character_count += (
                len(cell_text) + 3
            )

        if values:

            is_header = False

            if (
                row_index == 1
                and row_properties is not None
            ):

                header_element = row_properties.find(
                    W + "tblHeader"
                )

                if header_element is not None:

                    header_value = header_element.attrib.get(
                        W + "val",
                        "true",
                    ).lower()

                    is_header = header_value not in {
                        "false",
                        "0",
                        "off",
                    }

            if is_header:

                headers = values

            else:

                rows.append(values)

        if table_truncated and context.truncated:

            break

    if not rows and not headers:

        return

    table_lines = []

    if headers:

        table_lines.append(
            " | ".join(headers)
        )

    for row in rows:

        table_lines.append(
            " | ".join(row)
        )

    table_text = "\n".join(table_lines)

    added = context.add_block(
        table_text,
        ContentType.TABLE,
        source,
    )

    if not added:

        return

    context.tables.append(
        DocumentTable(
            headers=headers,
            rows=rows,
            source=source,
            truncated=(
                table_truncated
                or context.truncated
            ),
        )
    )


# ============================================================
# DOCUMENT SECTION EXTRACTION
# ============================================================

def extract_document_section(
    root,
    context,
    section_name,
    source_path,
):

    section_source = SourceLocation(
        section_name=section_name,
        source_path=source_path,
    )

    inspect_complex_content(
        root,
        context,
        section_source,
    )

    paragraph_number = 0

    for element in root:

        if context.truncated:

            break

        if element.tag == W + "p":

            paragraph_number += 1

            text = extract_paragraph_text(
                element
            )

            source = SourceLocation(
                section_name=section_name,
                source_path=source_path,
                paragraph_number=paragraph_number,
            )

            context.add_block(
                text,
                get_paragraph_content_type(element),
                source,
            )

        elif element.tag == W + "tbl":

            extract_word_table(
                element,
                context,
                section_source,
            )

        elif element.tag in {
            W + "sectPr",
            W + "bookmarkStart",
            W + "bookmarkEnd",
            W + "proofErr",
        }:

            continue

        else:

            context.add_warning(
                "UNSUPPORTED_SECTION_ELEMENT",
                "Document contains unsupported section "
                "content requiring further extraction.",
                section_source,
            )


# ============================================================
# WORD EXTRACTION ENGINE
# ============================================================

class WordExtractor:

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
            != DocumentFormat.DOCX
        ):

            raise UnsupportedDocumentError(
                "Word extractor requires a DOCX document."
            )

        context = WordExtractionContext()

        failure = None

        try:

            with zipfile.ZipFile(
                io.BytesIO(file_bytes),
                mode="r",
            ) as archive:

                names = archive.namelist()

                main_document = parse_word_xml(
                    archive.read(
                        "word/document.xml"
                    )
                )

                if main_document.tag != W + "document":

                    raise WordContentError(
                        "Invalid Word document root."
                    )

                body = main_document.find(
                    W + "body"
                )

                if body is None:

                    raise WordContentError(
                        "Word document body is missing."
                    )

                extract_document_section(
                    body,
                    context,
                    "document_body",
                    "word/document.xml",
                )

                # Extract each stored header and footer
                # part once, without repeating linked parts.

                auxiliary_parts = sorted(
                    name
                    for name in names
                    if re.fullmatch(
                        r"word/(header|footer)[0-9]+\.xml",
                        name,
                    )
                )

                for part_name in auxiliary_parts:

                    if context.truncated:

                        break

                    root = parse_word_xml(
                        archive.read(part_name)
                    )

                    section_name = (
                        part_name.rsplit("/", 1)[-1]
                        .removesuffix(".xml")
                    )

                    expected_root = (
                        W + "hdr"
                        if section_name.startswith("header")
                        else W + "ftr"
                    )

                    if root.tag != expected_root:

                        context.add_warning(
                            "INVALID_AUXILIARY_PART",
                            "Header or footer structure "
                            "could not be interpreted.",
                        )

                        continue

                    extract_document_section(
                        root,
                        context,
                        section_name,
                        part_name,
                    )

                if any(
                    name.startswith("word/media/")
                    and not name.endswith("/")
                    for name in names
                ):

                    context.contains_images = True

                    context.add_warning(
                        "EMBEDDED_VISUAL_CONTENT",
                        "Document contains embedded media "
                        "requiring additional vision analysis.",
                    )

                additional_parts = {
                    "word/footnotes.xml": (
                        "FOOTNOTES_DETECTED",
                        "Footnotes require additional extraction.",
                    ),
                    "word/endnotes.xml": (
                        "ENDNOTES_DETECTED",
                        "Endnotes require additional extraction.",
                    ),
                    "word/comments.xml": (
                        "COMMENTS_DETECTED",
                        "Comments require additional extraction.",
                    ),
                }

                for part_name, details in additional_parts.items():

                    if part_name in names:

                        code, message = details

                        context.add_warning(
                            code,
                            message,
                        )

                if any(
                    name.startswith(
                        (
                            "word/charts/",
                            "word/diagrams/",
                        )
                    )
                    for name in names
                ):

                    context.add_warning(
                        "COMPLEX_VISUAL_CONTENT",
                        "Charts or diagrams require "
                        "additional extraction.",
                    )

        except Exception:

            failure = DocumentFailure(
                error_code="WORD_EXTRACTION_FAILED",
                message=(
                    "The Word document could not be "
                    "fully processed."
                ),
                recoverable=True,
            )

            context.incomplete = True

        extracted_text = context.extracted_text

        if failure is not None:

            status = DocumentStatus.FAILED

        elif context.incomplete:

            status = DocumentStatus.PARTIAL

        elif not extracted_text.strip():

            status = DocumentStatus.FAILED

            failure = DocumentFailure(
                error_code="NO_READABLE_WORD_CONTENT",
                message=(
                    "No readable text was found "
                    "in the Word document."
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
            document_type="word_document",
            mime_type=validation.mime_type,
            file_extension=validation.extension,
            original_filename=validation.filename,
            file_hash=validation.file_hash,
            extraction_method=(
                ExtractionMethod.DOCUMENT_PARSER
            ),
            extraction_complete=extraction_complete,
            warnings=[
                warning.message
                for warning in context.warnings
            ],
        )

        if context.contains_images:

            metadata.unreadable_sections.append(
                "Embedded visual content"
            )

        if context.incomplete:

            context.uncertainties.append(
                "The extracted content may not represent "
                "the complete original document."
            )

        return UniversalDocument(
            filename=validation.filename,
            document_format=DocumentFormat.DOCX,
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

word_extractor = WordExtractor()


def extract_word_document(
    filename: str,
    file_bytes: bytes,
) -> UniversalDocument:

    return word_extractor.extract(
        filename,
        file_bytes,
    )


def extract_word_evidence(
    filename: str,
    file_bytes: bytes,
    evidence_type: EvidenceType = EvidenceType.OTHER,
) -> EvidenceRecord:

    document = extract_word_document(
        filename,
        file_bytes,
    )

    if not document.ready_for_analysis:

        raise WordContentError(
            "Word document extraction is incomplete "
            "or unsuccessful."
        )

    return document.to_evidence_record(
        evidence_type=evidence_type,
    )
