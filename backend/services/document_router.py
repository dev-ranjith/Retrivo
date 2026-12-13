from __future__ import annotations

import time
import unicodedata

from collections.abc import Callable

from backend.agents.state import (
    DocumentMetadata,
    EvidenceRecord,
    EvidenceType,
    ExtractionMethod,
)

from backend.models.document import (
    ContentType,
    DocumentBlock,
    DocumentFailure,
    DocumentFormat,
    DocumentStatus,
    DocumentWarning,
    SourceLocation,
    UniversalDocument,
)

from backend.services.document_validator import (
    DocumentValidationResult,
    DocumentValidationError,
    UnsafeDocumentError,
    validate_document,
    decode_document_text,
)

from backend.services.pdf_extractor import (
    extract_pdf_text,
)

from backend.services.pdf_document_adapter import (
    extract_unified_pdf_document,
    PDFDocumentAdapterIntegrityError,
)

from backend.services.pdf_content_assembler import (
    PDFAssemblyIntegrityError,
)

from backend.services.vision_extractor import (
    extract_image_document,
)

from backend.services.word_extractor import (
    extract_word_document,
)

from backend.services.excel_extractor import (
    extract_excel_document,
)

from backend.services.csv_extractor import (
    extract_csv_document,
)

from backend.services.email_extractor import (
    extract_email_document,
)

from backend.services.html_extractor import (
    extract_html_document,
)

from backend.services.json_extractor import (
    extract_json_document,
)

from backend.services.xml_extractor import (
    extract_xml_document,
)


# ============================================================
# CONFIGURATION
# ============================================================

MAX_EXTRACTED_CHARACTERS = 50000

MAX_CONTENT_BLOCKS = 500

MAX_WARNINGS = 100

MAX_UNCERTAINTIES = 100

MIN_VISION_CONFIDENCE = 0.85


SUPPORTED_IMAGE_FORMATS = frozenset({
    DocumentFormat.JPEG,
    DocumentFormat.PNG,
    DocumentFormat.WEBP,
})


SUPPORTED_DOCUMENT_FORMATS = frozenset({
    DocumentFormat.PDF,
    DocumentFormat.DOCX,
    DocumentFormat.XLSX,
    DocumentFormat.CSV,
    DocumentFormat.TXT,
    DocumentFormat.EML,
    DocumentFormat.HTML,
    DocumentFormat.JSON,
    DocumentFormat.XML,
    DocumentFormat.JPEG,
    DocumentFormat.PNG,
    DocumentFormat.WEBP,
})


# ============================================================
# EXCEPTIONS
# ============================================================

class DocumentRoutingError(Exception):
    pass


class DocumentIntegrityError(DocumentRoutingError):
    pass


class DocumentEligibilityError(DocumentRoutingError):
    pass


class DocumentProcessingError(DocumentRoutingError):
    pass


# ============================================================
# METADATA UTILITIES
# ============================================================

def create_document_metadata(
    validation: DocumentValidationResult,
    extraction_method: ExtractionMethod,
    *,
    extraction_complete: bool = False,
    document_type: str | None = None,
    extraction_model: str | None = None,
    page_count: int | None = None,
    scanned_document: bool | None = None,
    unreadable_sections: list[str] | None = None,
    warnings: list[str] | None = None,
    uncertainties: list[str] | None = None,
) -> DocumentMetadata:

    return DocumentMetadata(
        document_type=(
            document_type
            or validation.document_format.value
        ),
        mime_type=validation.mime_type,
        file_extension=validation.extension,
        original_filename=validation.filename,
        file_hash=validation.file_hash,
        extraction_method=extraction_method,
        extraction_model=extraction_model,
        extraction_complete=extraction_complete,
        page_count=page_count,
        scanned_document=scanned_document,
        unreadable_sections=(
            unreadable_sections or []
        ),
        warnings=warnings or [],
        uncertainties=uncertainties or [],
    )


def create_warning(
    code: str,
    message: str,
    *,
    page_number: int | None = None,
    section_name: str | None = None,
) -> DocumentWarning:

    return DocumentWarning(
        code=code,
        message=message,
        source=SourceLocation(
            page_number=page_number,
            section_name=section_name,
        ),
    )


def unique_messages(
    messages: list[str],
    limit: int = MAX_UNCERTAINTIES,
) -> list[str]:

    result = []

    seen = set()

    for message in messages:

        if not isinstance(message, str):
            continue

        if not message.strip():
            continue

        if message in seen:
            continue

        seen.add(message)

        result.append(message)

        if len(result) >= limit:
            break

    return result


# ============================================================
# UNICODE INSPECTION
# ============================================================

def contains_invisible_characters(
    text: str,
) -> bool:

    return any(
        unicodedata.category(character) == "Cf"
        for character in text
    )


def contains_unsafe_controls(
    text: str,
) -> bool:

    return any(
        unicodedata.category(character) == "Cc"
        and character not in "\n\r\t"
        for character in text
    )


def contains_invalid_unicode(
    text: str,
) -> bool:

    return any(
        unicodedata.category(character) == "Cs"
        for character in text
    )


# ============================================================
# DOCUMENT FAILURE RESULT
# ============================================================

def create_failure_document(
    validation: DocumentValidationResult,
    *,
    error_code: str,
    message: str,
    status: DocumentStatus = DocumentStatus.FAILED,
    recoverable: bool = True,
    extraction_method: ExtractionMethod = (
        ExtractionMethod.UNKNOWN
    ),
) -> UniversalDocument:

    metadata = create_document_metadata(
        validation,
        extraction_method,
        extraction_complete=False,
    )

    return UniversalDocument(
        filename=validation.filename,
        document_format=validation.document_format,
        status=status,
        file_size_bytes=validation.file_size_bytes,
        file_hash=validation.file_hash,
        metadata=metadata,
        extracted_text="",
        content_blocks=[],
        tables=[],
        warnings=[],
        uncertainties=[],
        failure=DocumentFailure(
            error_code=error_code,
            message=message,
            recoverable=recoverable,
        ),
        requires_ocr=False,
        truncated=False,
        processing_time_seconds=0.0,
    )


# ============================================================
# PLAIN TEXT ADAPTER
# ============================================================

def extract_text_document(
    validation: DocumentValidationResult,
    file_bytes: bytes,
) -> UniversalDocument:

    text, encoding = decode_document_text(
        file_bytes
    )

    if (
        validation.detected_encoding is not None
        and encoding != validation.detected_encoding
    ):

        raise DocumentIntegrityError(
            "Text encoding differs from validation."
        )

    if contains_invalid_unicode(text):

        raise DocumentIntegrityError(
            "Invalid Unicode detected in text document."
        )

    warnings = []

    uncertainties = [
        (
            "Text document authenticity and origin "
            "have not been independently verified."
        ),
        (
            "Dates, currencies and financial amounts "
            "require contextual interpretation."
        ),
    ]

    incomplete = False

    truncated = False

    warnings.append(
        create_warning(
            "TEXT_AUTHENTICITY_NOT_VERIFIED",
            "Text document authenticity is not verified.",
            section_name="text",
        )
    )

    if contains_invisible_characters(text):

        incomplete = True

        warnings.append(
            create_warning(
                "TEXT_INVISIBLE_CHARACTERS",
                "Invisible Unicode characters were detected.",
                section_name="text",
            )
        )

    if contains_unsafe_controls(text):

        incomplete = True

        warnings.append(
            create_warning(
                "TEXT_UNSAFE_CONTROLS",
                "Potentially unsafe control characters were detected.",
                section_name="text",
            )
        )

    if len(text) > MAX_EXTRACTED_CHARACTERS:

        text = text[:MAX_EXTRACTED_CHARACTERS]

        truncated = True

        incomplete = True

        warnings.append(
            create_warning(
                "TEXT_EXTRACTION_LIMIT_REACHED",
                "Text exceeded the supported extraction limit.",
                section_name="text",
            )
        )

    blocks = [
        DocumentBlock(
            content_type=ContentType.TEXT,
            text=text,
            source=SourceLocation(
                section_name="text",
                source_path="/text",
            ),
            extraction_method=(
                ExtractionMethod.TEXT_EXTRACTION
            ),
        )
    ]

    status = (
        DocumentStatus.PARTIAL
        if incomplete
        else DocumentStatus.COMPLETED
    )

    metadata = create_document_metadata(
        validation,
        ExtractionMethod.TEXT_EXTRACTION,
        extraction_complete=(
            status == DocumentStatus.COMPLETED
        ),
        warnings=[
            warning.message
            for warning in warnings
        ],
        uncertainties=uncertainties,
    )

    return UniversalDocument(
        filename=validation.filename,
        document_format=DocumentFormat.TXT,
        status=status,
        file_size_bytes=validation.file_size_bytes,
        file_hash=validation.file_hash,
        metadata=metadata,
        extracted_text=text,
        content_blocks=blocks,
        tables=[],
        warnings=warnings,
        uncertainties=uncertainties,
        requires_ocr=False,
        truncated=truncated,
    )


# ============================================================
# PDF ADAPTER
# ============================================================

def extract_pdf_document(
    validation: DocumentValidationResult,
    file_bytes: bytes,
) -> UniversalDocument:

    result = extract_pdf_text(
        file_bytes=file_bytes,
        filename=validation.filename,
    )

    if result.filename != validation.filename:

        raise DocumentIntegrityError(
            "PDF filename mismatch."
        )

    if result.file_hash != validation.file_hash:

        raise DocumentIntegrityError(
            "PDF document hash mismatch."
        )

    if (
        result.file_size_bytes
        != validation.file_size_bytes
    ):

        raise DocumentIntegrityError(
            "PDF document size mismatch."
        )

    if result.total_pages < 1:

        raise DocumentIntegrityError(
            "Invalid PDF page count."
        )

    if len(result.pages) != result.total_pages:

        raise DocumentIntegrityError(
            "PDF page results are incomplete."
        )

    if (
        result.pages_with_text
        + result.pages_without_text
        != result.total_pages
    ):

        raise DocumentIntegrityError(
            "PDF page counters are inconsistent."
        )

    expected_page_numbers = list(
        range(1, result.total_pages + 1)
    )

    actual_page_numbers = [
        page.page_number
        for page in result.pages
    ]

    if actual_page_numbers != expected_page_numbers:

        raise DocumentIntegrityError(
            "PDF page ordering is inconsistent."
        )

    actual_pages_with_text = sum(
        bool(page.text.strip())
        for page in result.pages
    )

    if (
        actual_pages_with_text
        != result.pages_with_text
    ):

        raise DocumentIntegrityError(
            "PDF readable page counters are inconsistent."
        )

    warnings = [
        create_warning(
            "PDF_AUTHENTICITY_NOT_VERIFIED",
            "PDF document authenticity is not verified.",
            section_name="pdf",
        )
    ]

    uncertainties = [
        (
            "PDF text extraction may not preserve "
            "the original visual reading order."
        ),
        (
            "Embedded images, signatures and visual "
            "elements are not independently verified."
        ),
    ]

    blocks = []

    text_parts = []

    unreadable_sections = []

    character_count = 0

    truncated = False

    incomplete = False

    for page in result.pages:

        if page.has_text != bool(page.text.strip()):

            raise DocumentIntegrityError(
                "PDF page readability metadata is inconsistent."
            )

        if page.character_count != len(page.text):

            raise DocumentIntegrityError(
                "PDF page character count mismatch."
            )

        if not page.has_text:

            incomplete = True

            unreadable_sections.append(
                f"Page {page.page_number}"
            )

            warnings.append(
                create_warning(
                    "PDF_PAGE_REQUIRES_OCR",
                    "Page has no readable extracted text.",
                    page_number=page.page_number,
                    section_name="pdf",
                )
            )

            continue

        text = page.text

        if contains_invalid_unicode(text):

            raise DocumentIntegrityError(
                "Invalid Unicode detected in PDF text."
            )

        if contains_invisible_characters(text):

            incomplete = True

            warnings.append(
                create_warning(
                    "PDF_INVISIBLE_CHARACTERS",
                    "Invisible Unicode characters detected.",
                    page_number=page.page_number,
                    section_name="pdf",
                )
            )

        if contains_unsafe_controls(text):

            incomplete = True

            warnings.append(
                create_warning(
                    "PDF_UNSAFE_CONTROLS",
                    "Potentially unsafe controls detected.",
                    page_number=page.page_number,
                    section_name="pdf",
                )
            )

        if truncated:
            continue

        separator_size = 2 if text_parts else 0

        required_characters = (
            len(text) + separator_size
        )

        if (
            character_count + required_characters
            > MAX_EXTRACTED_CHARACTERS
            or len(blocks) >= MAX_CONTENT_BLOCKS
        ):

            truncated = True

            incomplete = True

            continue

        blocks.append(
            DocumentBlock(
                content_type=ContentType.TEXT,
                text=text,
                source=SourceLocation(
                    page_number=page.page_number,
                    section_name="pdf",
                    source_path=(
                        f"/pages/{page.page_number}"
                    ),
                ),
                extraction_method=(
                    ExtractionMethod.PDF_EXTRACTION
                ),
            )
        )

        text_parts.append(text)

        character_count += required_characters

    if result.warnings:

        incomplete = True

        for message in result.warnings:

            warnings.append(
                create_warning(
                    "PDF_EXTRACTION_WARNING",
                    message,
                    section_name="pdf",
                )
            )

    requires_ocr = (
        result.requires_ocr
        or result.pages_without_text > 0
    )

    if truncated:

        warnings.append(
            create_warning(
                "PDF_EXTRACTION_LIMIT_REACHED",
                "PDF exceeded the supported extraction output limit.",
                section_name="pdf",
            )
        )

    if requires_ocr:

        status = DocumentStatus.REQUIRES_OCR

        uncertainties.append(
            "One or more PDF pages require OCR."
        )

    elif incomplete:

        status = DocumentStatus.PARTIAL

    elif not text_parts:

        status = DocumentStatus.FAILED

    else:

        status = DocumentStatus.COMPLETED

    failure = None

    if status == DocumentStatus.FAILED:

        failure = DocumentFailure(
            error_code="PDF_NO_READABLE_CONTENT",
            message="No readable PDF content was extracted.",
            recoverable=True,
        )

    warnings = warnings[:MAX_WARNINGS]

    metadata = create_document_metadata(
        validation,
        ExtractionMethod.PDF_EXTRACTION,
        extraction_complete=(
            status == DocumentStatus.COMPLETED
        ),
        page_count=result.total_pages,
        scanned_document=(
            True
            if result.pages_without_text == result.total_pages
            else None
        ),
        unreadable_sections=unreadable_sections,
        warnings=[
            warning.message
            for warning in warnings
        ],
        uncertainties=uncertainties,
    )

    return UniversalDocument(
        filename=validation.filename,
        document_format=DocumentFormat.PDF,
        status=status,
        file_size_bytes=validation.file_size_bytes,
        file_hash=validation.file_hash,
        metadata=metadata,
        extracted_text="\n\n".join(text_parts),
        content_blocks=blocks,
        tables=[],
        warnings=warnings,
        uncertainties=uncertainties,
        failure=failure,
        requires_ocr=requires_ocr,
        truncated=truncated,
    )


# ============================================================
# AI VISION ADAPTER
# ============================================================

def extract_vision_document(
    validation: DocumentValidationResult,
    file_bytes: bytes,
) -> UniversalDocument:

    result = extract_image_document(
        file_bytes=file_bytes,
        filename=validation.filename,
    )

    image_metadata = result.image_metadata

    vision = result.document

    if (
        image_metadata.filename
        != validation.filename
    ):

        raise DocumentIntegrityError(
            "Image filename mismatch."
        )

    if (
        image_metadata.original_hash
        != validation.file_hash
    ):

        raise DocumentIntegrityError(
            "Image document hash mismatch."
        )

    if (
        image_metadata.original_size_bytes
        != validation.file_size_bytes
    ):

        raise DocumentIntegrityError(
            "Image document size mismatch."
        )

    text = vision.visible_text

    if contains_invalid_unicode(text):

        raise DocumentIntegrityError(
            "Invalid Unicode detected in vision output."
        )

    warnings = [
        create_warning(
            "IMAGE_AUTHENTICITY_NOT_VERIFIED",
            "Image authenticity is not independently verified.",
            section_name="image",
        ),
        create_warning(
            "AI_VISION_OUTPUT_NOT_VERIFIED",
            "AI-generated transcription may contain errors.",
            section_name="image",
        ),
    ]

    uncertainties = list(
        vision.uncertainties
    )

    uncertainties.append(
        (
            "AI vision confidence is model-reported "
            "and does not guarantee factual accuracy."
        )
    )

    incomplete = False

    truncated = False

    if not vision.usable:

        incomplete = True

        warnings.append(
            create_warning(
                "VISION_DOCUMENT_NOT_USABLE",
                "The vision model marked the document as unusable.",
                section_name="image",
            )
        )

    if vision.confidence < MIN_VISION_CONFIDENCE:

        incomplete = True

        warnings.append(
            create_warning(
                "VISION_LOW_CONFIDENCE",
                "Vision confidence is below the configured threshold.",
                section_name="image",
            )
        )

    if vision.unreadable_sections:

        incomplete = True

        warnings.append(
            create_warning(
                "VISION_UNREADABLE_SECTIONS",
                "The image contains unreadable sections.",
                section_name="image",
            )
        )

    if vision.uncertainties:

        incomplete = True

        warnings.append(
            create_warning(
                "VISION_UNRESOLVED_UNCERTAINTIES",
                "The vision model reported unresolved uncertainties.",
                section_name="image",
            )
        )

    if image_metadata.resized:

        warnings.append(
            create_warning(
                "IMAGE_RESIZED",
                "The image was resized before AI processing.",
                section_name="image",
            )
        )

    if contains_invisible_characters(text):

        incomplete = True

        warnings.append(
            create_warning(
                "VISION_INVISIBLE_CHARACTERS",
                "Invisible Unicode characters detected.",
                section_name="image",
            )
        )

    if contains_unsafe_controls(text):

        incomplete = True

        warnings.append(
            create_warning(
                "VISION_UNSAFE_CONTROLS",
                "Potentially unsafe controls detected.",
                section_name="image",
            )
        )

    if len(text) > MAX_EXTRACTED_CHARACTERS:

        text = text[:MAX_EXTRACTED_CHARACTERS]

        truncated = True

        incomplete = True

        warnings.append(
            create_warning(
                "VISION_EXTRACTION_LIMIT_REACHED",
                "Vision output exceeded the supported limit.",
                section_name="image",
            )
        )

    blocks = []

    failure = None

    if not text.strip():

        status = DocumentStatus.FAILED

        failure = DocumentFailure(
            error_code="VISION_NO_READABLE_CONTENT",
            message="No readable image text was extracted.",
            recoverable=True,
        )

        text = ""

    else:

        blocks.append(
            DocumentBlock(
                content_type=ContentType.TEXT,
                text=text,
                source=SourceLocation(
                    section_name="image",
                    source_path="/image/visible_text",
                ),
                confidence=vision.confidence,
                extraction_method=(
                    ExtractionMethod.AI_VISION
                ),
                uncertainties=unique_messages(
                    vision.uncertainties
                ),
            )
        )

        status = (
            DocumentStatus.PARTIAL
            if incomplete
            else DocumentStatus.COMPLETED
        )

    warnings = warnings[:MAX_WARNINGS]

    uncertainties = unique_messages(
        uncertainties
    )

    metadata = create_document_metadata(
        validation,
        ExtractionMethod.AI_VISION,
        document_type=vision.document_type,
        extraction_model=result.model_id,
        extraction_complete=(
            status == DocumentStatus.COMPLETED
        ),
        unreadable_sections=list(
            vision.unreadable_sections
        ),
        warnings=[
            warning.message
            for warning in warnings
        ],
        uncertainties=uncertainties,
    )

    return UniversalDocument(
        filename=validation.filename,
        document_format=validation.document_format,
        status=status,
        file_size_bytes=validation.file_size_bytes,
        file_hash=validation.file_hash,
        metadata=metadata,
        extracted_text=text,
        content_blocks=blocks,
        tables=[],
        warnings=warnings,
        uncertainties=uncertainties,
        failure=failure,
        requires_ocr=False,
        truncated=truncated,
    )


# ============================================================
# MODERN DOCUMENT HANDLERS
# ============================================================

def get_document_handlers() -> dict[
    DocumentFormat,
    Callable[..., UniversalDocument],
]:

    return {
        DocumentFormat.DOCX: extract_word_document,
        DocumentFormat.XLSX: extract_excel_document,
        DocumentFormat.CSV: extract_csv_document,
        DocumentFormat.EML: extract_email_document,
        DocumentFormat.HTML: extract_html_document,
        DocumentFormat.JSON: extract_json_document,
        DocumentFormat.XML: extract_xml_document,
    }


# ============================================================
# UNIVERSAL RESULT INTEGRITY
# ============================================================

def verify_document_integrity(
    document: UniversalDocument,
    validation: DocumentValidationResult,
) -> None:

    if not isinstance(
        document,
        UniversalDocument,
    ):

        raise DocumentIntegrityError(
            "Extractor returned an invalid document result."
        )

    if document.filename != validation.filename:

        raise DocumentIntegrityError(
            "Document filename mismatch."
        )

    if (
        document.document_format
        != validation.document_format
    ):

        raise DocumentIntegrityError(
            "Document format mismatch."
        )

    if document.file_hash != validation.file_hash:

        raise DocumentIntegrityError(
            "Document hash mismatch."
        )

    if (
        document.file_size_bytes
        != validation.file_size_bytes
    ):

        raise DocumentIntegrityError(
            "Document size mismatch."
        )

    if (
        document.metadata.file_hash
        != validation.file_hash
    ):

        raise DocumentIntegrityError(
            "Document metadata hash mismatch."
        )

    if (
        document.metadata.original_filename
        != validation.filename
    ):

        raise DocumentIntegrityError(
            "Document metadata filename mismatch."
        )

    if (
        document.metadata.mime_type
        != validation.mime_type
    ):

        raise DocumentIntegrityError(
            "Document MIME type mismatch."
        )

    if (
        document.metadata.file_extension
        != validation.extension
    ):

        raise DocumentIntegrityError(
            "Document extension mismatch."
        )

    if (
        len(document.extracted_text)
        > MAX_EXTRACTED_CHARACTERS
    ):

        raise DocumentIntegrityError(
            "Document text limit exceeded."
        )

    if (
        len(document.content_blocks)
        > MAX_CONTENT_BLOCKS
    ):

        raise DocumentIntegrityError(
            "Document block limit exceeded."
        )

    if document.status == DocumentStatus.COMPLETED:

        if not document.ready_for_analysis:

            raise DocumentIntegrityError(
                "Completed document is not eligible for analysis."
            )

    elif document.ready_for_analysis:

        raise DocumentIntegrityError(
            "Incomplete document is incorrectly eligible."
        )

    if (
        document.status != DocumentStatus.COMPLETED
        and document.metadata.extraction_complete is True
    ):

        raise DocumentIntegrityError(
            "Incomplete document has invalid completion metadata."
        )

    if document.status in {
        DocumentStatus.PENDING,
        DocumentStatus.VALIDATED,
        DocumentStatus.PROCESSING,
    }:

        raise DocumentIntegrityError(
            "Extractor returned a non-final document status."
        )


# ============================================================
# UNIVERSAL DOCUMENT ROUTER
# ============================================================

class DocumentRouter:

    def route(
        self,
        filename: str,
        file_bytes: bytes,
        *,
        allow_ai_vision: bool = False,
    ) -> UniversalDocument:

        started = time.perf_counter()

        # ----------------------------------------------------
        # MANDATORY DOCUMENT VALIDATION
        # ----------------------------------------------------

        validation = validate_document(
            filename=filename,
            file_bytes=file_bytes,
        )

        if validation.validation_passed is not True:

            raise UnsafeDocumentError(
                "Document validation did not pass."
            )

        document_format = (
            validation.document_format
        )

        # ----------------------------------------------------
        # DOCUMENT FORMAT ROUTING
        # ----------------------------------------------------

        try:

            if (
                document_format
                not in SUPPORTED_DOCUMENT_FORMATS
            ):

                document = create_failure_document(
                    validation,
                    error_code="UNSUPPORTED_DOCUMENT_FORMAT",
                    message=(
                        "This document format does not "
                        "currently have an extraction engine."
                    ),
                    status=DocumentStatus.UNSUPPORTED,
                    recoverable=False,
                )

            elif document_format == DocumentFormat.TXT:

                document = extract_text_document(
                    validation,
                    file_bytes,
                )

            elif document_format == DocumentFormat.PDF:

                document = extract_unified_pdf_document(
                    validation=validation,
                    file_bytes=file_bytes,
                    allow_ai_vision=(
                        allow_ai_vision is True
                    ),
                )

            elif (
                document_format
                in SUPPORTED_IMAGE_FORMATS
            ):

                if allow_ai_vision is not True:

                    document = create_failure_document(
                        validation,
                        error_code="AI_VISION_NOT_AUTHORIZED",
                        message=(
                            "Image extraction requires explicit "
                            "authorization for AI vision processing."
                        ),
                        recoverable=True,
                    )

                else:

                    document = extract_vision_document(
                        validation,
                        file_bytes,
                    )

            else:

                handlers = get_document_handlers()

                handler = handlers.get(
                    document_format
                )

                if handler is None:

                    raise DocumentRoutingError(
                        "No document extraction handler is registered."
                    )

                document = handler(
                    filename=validation.filename,
                    file_bytes=file_bytes,
                )

            # ------------------------------------------------
            # RESULT INTEGRITY VERIFICATION
            # ------------------------------------------------

            verify_document_integrity(
                document,
                validation,
            )

        except DocumentValidationError:

            # Security and validation errors must not
            # be silently converted into successful results.

            raise

        except (
            DocumentIntegrityError,
            PDFDocumentAdapterIntegrityError,
            PDFAssemblyIntegrityError,
        ):

            document = create_failure_document(
                validation,
                error_code="DOCUMENT_INTEGRITY_FAILED",
                message=(
                    "Document extraction integrity "
                    "could not be verified."
                ),
                recoverable=False,
            )

        except DocumentRoutingError:

            document = create_failure_document(
                validation,
                error_code="DOCUMENT_ROUTING_FAILED",
                message=(
                    "The document could not be routed "
                    "to an extraction engine."
                ),
                recoverable=True,
            )

        except Exception:

            # Internal exception details are not returned
            # because they may contain sensitive data.

            document = create_failure_document(
                validation,
                error_code="DOCUMENT_PROCESSING_FAILED",
                message=(
                    "An unexpected document processing "
                    "failure occurred."
                ),
                recoverable=True,
            )

        document.processing_time_seconds = (
            time.perf_counter() - started
        )

        return document

    def route_evidence(
        self,
        filename: str,
        file_bytes: bytes,
        evidence_type: EvidenceType = EvidenceType.OTHER,
        *,
        allow_ai_vision: bool = False,
    ) -> EvidenceRecord:

        document = self.route(
            filename=filename,
            file_bytes=file_bytes,
            allow_ai_vision=allow_ai_vision,
        )

        if not document.ready_for_analysis:

            raise DocumentEligibilityError(
                "Document is not eligible for evidence analysis."
            )

        return document.to_evidence_record(
            evidence_type=evidence_type,
        )


# ============================================================
# SINGLETON
# ============================================================

document_router = DocumentRouter()


# ============================================================
# PUBLIC DOCUMENT INTERFACE
# ============================================================

def route_document(
    filename: str,
    file_bytes: bytes,
    *,
    allow_ai_vision: bool = False,
) -> UniversalDocument:

    return document_router.route(
        filename=filename,
        file_bytes=file_bytes,
        allow_ai_vision=allow_ai_vision,
    )


# ============================================================
# PUBLIC EVIDENCE INTERFACE
# ============================================================

def route_document_evidence(
    filename: str,
    file_bytes: bytes,
    evidence_type: EvidenceType = EvidenceType.OTHER,
    *,
    allow_ai_vision: bool = False,
) -> EvidenceRecord:

    return document_router.route_evidence(
        filename=filename,
        file_bytes=file_bytes,
        evidence_type=evidence_type,
        allow_ai_vision=allow_ai_vision,
    )


# ============================================================
# SUPPORTED FORMAT DISCOVERY
# ============================================================

def get_supported_document_formats() -> list[str]:

    return sorted(
        document_format.value
        for document_format
        in SUPPORTED_DOCUMENT_FORMATS
    )


def get_document_router_capabilities() -> dict:

    return {
        "supported_formats": (
            get_supported_document_formats()
        ),
        "unsupported_known_formats": [
            DocumentFormat.TIFF.value,
            DocumentFormat.BMP.value,
        ],
        "supported_format_count": len(
            SUPPORTED_DOCUMENT_FORMATS
        ),
        "automatic_format_routing": True,
        "mandatory_document_validation": True,
        "document_integrity_verification": True,
        "structured_document_extraction": True,
        "multilingual_text_preservation": True,
        "international_currency_preservation": True,
        "pdf_text_extraction": True,
        "scanned_pdf_detection": True,
        "scanned_pdf_ocr": True,
        "scanned_pdf_ai_vision": True,
        "unified_pdf_content_assembly": True,
        "pdf_page_level_provenance": True,
        "pdf_vision_requires_authorization": True,
        "mixed_pdf_page_reconciliation": False,
        "blank_pdf_page_verification": False,
        "ai_vision_available": True,
        "ai_vision_requires_authorization": True,
        "incomplete_evidence_rejection": True,
        "maximum_extracted_characters": (
            MAX_EXTRACTED_CHARACTERS
        ),
        "minimum_vision_confidence": (
            MIN_VISION_CONFIDENCE
        ),
    }