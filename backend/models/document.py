
from enum import Enum
from typing import Any

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
)

from backend.agents.state import (
    DocumentMetadata,
    ExtractionMethod,
    EvidenceType,
    EvidenceRecord,
    generate_id,
    utc_now,
)


# ============================================================
# DOCUMENT FORMATS
# ============================================================

class DocumentFormat(str, Enum):

    PDF = "pdf"
    DOCX = "docx"
    XLSX = "xlsx"
    CSV = "csv"
    TXT = "txt"
    EML = "eml"
    HTML = "html"
    JSON = "json"
    XML = "xml"

    JPEG = "jpeg"
    PNG = "png"
    WEBP = "webp"
    TIFF = "tiff"
    BMP = "bmp"

    UNKNOWN = "unknown"


# ============================================================
# DOCUMENT PROCESSING STATUS
# ============================================================

class DocumentStatus(str, Enum):

    PENDING = "pending"
    VALIDATED = "validated"
    PROCESSING = "processing"
    COMPLETED = "completed"
    PARTIAL = "partial"
    REQUIRES_OCR = "requires_ocr"
    UNSUPPORTED = "unsupported"
    REJECTED = "rejected"
    FAILED = "failed"


# ============================================================
# DOCUMENT CONTENT TYPES
# ============================================================

class ContentType(str, Enum):

    TEXT = "text"
    PARAGRAPH = "paragraph"
    HEADING = "heading"
    TABLE = "table"
    SPREADSHEET = "spreadsheet"
    EMAIL_HEADER = "email_header"
    EMAIL_BODY = "email_body"
    IMAGE = "image"
    STRUCTURED_DATA = "structured_data"
    UNKNOWN = "unknown"


# ============================================================
# BASE MODEL
# ============================================================

class DocumentModel(BaseModel):

    model_config = ConfigDict(
        extra="forbid",
        validate_assignment=True,
    )


# ============================================================
# DOCUMENT SOURCE LOCATION
# ============================================================

class SourceLocation(DocumentModel):

    page_number: int | None = Field(
        default=None,
        ge=1,
    )

    sheet_name: str | None = Field(
        default=None,
        max_length=255,
    )

    row_number: int | None = Field(
        default=None,
        ge=1,
    )

    column_number: int | None = Field(
        default=None,
        ge=1,
    )

    cell_reference: str | None = Field(
        default=None,
        max_length=100,
    )

    section_name: str | None = Field(
        default=None,
        max_length=255,
    )

    paragraph_number: int | None = Field(
        default=None,
        ge=1,
    )

    source_path: str | None = Field(
        default=None,
        max_length=2000,
    )


# ============================================================
# DOCUMENT CONTENT BLOCK
# ============================================================

class DocumentBlock(DocumentModel):

    block_id: str = Field(
        default_factory=lambda: generate_id("blk")
    )

    content_type: ContentType = ContentType.TEXT

    text: str = Field(
        default="",
        max_length=50000,
    )

    source: SourceLocation = Field(
        default_factory=SourceLocation
    )

    language: str | None = None

    confidence: float | None = Field(
        default=None,
        ge=0,
        le=1,
    )

    extraction_method: ExtractionMethod = (
        ExtractionMethod.UNKNOWN
    )

    warnings: list[str] = Field(
        default_factory=list
    )

    uncertainties: list[str] = Field(
        default_factory=list
    )

    @property
    def character_count(self) -> int:

        return len(self.text)


# ============================================================
# DOCUMENT TABLE
# ============================================================

class DocumentTable(DocumentModel):

    table_id: str = Field(
        default_factory=lambda: generate_id("tbl")
    )

    title: str | None = None

    headers: list[str] = Field(
        default_factory=list,
        max_length=100,
    )

    rows: list[list[str | None]] = Field(
        default_factory=list,
        max_length=1000,
    )

    source: SourceLocation = Field(
        default_factory=SourceLocation
    )

    truncated: bool = False

    warnings: list[str] = Field(
        default_factory=list
    )

    @property
    def row_count(self) -> int:

        return len(self.rows)

    @property
    def column_count(self) -> int:

        return max(
            [len(self.headers)]
            + [len(row) for row in self.rows]
        )


# ============================================================
# DOCUMENT PROCESSING WARNING
# ============================================================

class DocumentWarning(DocumentModel):

    code: str = Field(
        min_length=1,
        max_length=100,
    )

    message: str = Field(
        min_length=1,
        max_length=2000,
    )

    source: SourceLocation | None = None


# ============================================================
# DOCUMENT PROCESSING FAILURE
# ============================================================

class DocumentFailure(DocumentModel):

    error_code: str = Field(
        min_length=1,
        max_length=100,
    )

    message: str = Field(
        min_length=1,
        max_length=2000,
    )

    recoverable: bool = True


# ============================================================
# UNIVERSAL DOCUMENT REPRESENTATION
# ============================================================

class UniversalDocument(DocumentModel):

    document_id: str = Field(
        default_factory=lambda: generate_id("doc")
    )

    filename: str = Field(
        min_length=1,
        max_length=255,
    )

    document_format: DocumentFormat = (
        DocumentFormat.UNKNOWN
    )

    status: DocumentStatus = (
        DocumentStatus.PENDING
    )

    file_size_bytes: int = Field(
        ge=1,
    )

    file_hash: str | None = Field(
        default=None,
        pattern=r"^[a-f0-9]{64}$",
    )

    metadata: DocumentMetadata = Field(
        default_factory=DocumentMetadata
    )

    extracted_text: str = Field(
        default="",
        max_length=50000,
    )

    content_blocks: list[DocumentBlock] = Field(
        default_factory=list,
        max_length=500,
    )

    tables: list[DocumentTable] = Field(
        default_factory=list,
        max_length=50,
    )

    warnings: list[DocumentWarning] = Field(
        default_factory=list,
        max_length=100,
    )

    uncertainties: list[str] = Field(
        default_factory=list,
        max_length=100,
    )

    failure: DocumentFailure | None = None

    requires_ocr: bool = False

    truncated: bool = False

    processing_time_seconds: float = Field(
        default=0,
        ge=0,
    )

    created_at: str = Field(
        default_factory=utc_now
    )

    @property
    def character_count(self) -> int:

        return len(self.extracted_text)

    @property
    def block_count(self) -> int:

        return len(self.content_blocks)

    @property
    def table_count(self) -> int:

        return len(self.tables)

    @property
    def has_content(self) -> bool:

        return bool(
            self.extracted_text.strip()
            or any(
                block.text.strip()
                for block in self.content_blocks
            )
            or any(
                table.rows or table.headers
                for table in self.tables
            )
        )

    @property
    def ready_for_analysis(self) -> bool:

        return (
            self.status == DocumentStatus.COMPLETED
            and bool(self.extracted_text.strip())
            and not self.requires_ocr
            and not self.truncated
            and self.failure is None
            and self.metadata.extraction_complete is True
        )

    def to_evidence_record(
        self,
        evidence_type: EvidenceType = EvidenceType.OTHER,
    ) -> EvidenceRecord:

        if not self.ready_for_analysis:

            raise ValueError(
                "Document is not ready for evidence analysis."
            )

        metadata = self.metadata.model_copy(
            deep=True
        )

        metadata.original_filename = self.filename

        metadata.file_hash = self.file_hash

        metadata.warnings.extend(
            warning.message
            for warning in self.warnings
        )

        metadata.uncertainties.extend(
            self.uncertainties
        )

        return EvidenceRecord(
            evidence_type=evidence_type,
            source_name=self.filename,
            extracted_text=self.extracted_text,
            metadata=metadata,
            confidence=0.0,
            verified=False,
        )

    def get_summary(self) -> dict[str, Any]:

        return {
            "document_id": self.document_id,
            "filename": self.filename,
            "format": self.document_format.value,
            "status": self.status.value,
            "file_size_bytes": self.file_size_bytes,
            "character_count": self.character_count,
            "content_blocks": self.block_count,
            "tables": self.table_count,
            "warnings": len(self.warnings),
            "uncertainties": len(self.uncertainties),
            "requires_ocr": self.requires_ocr,
            "truncated": self.truncated,
            "ready_for_analysis": self.ready_for_analysis,
            "processing_time_seconds": (
                self.processing_time_seconds
            ),
        }
