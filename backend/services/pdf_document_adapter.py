from __future__ import annotations

from backend.agents.state import (
    DocumentMetadata,
    ExtractionMethod,
)

from backend.models.document import (
    UniversalDocument,
    DocumentFormat,
    DocumentStatus,
    DocumentBlock,
    DocumentWarning,
    ContentType,
    SourceLocation,
)

from backend.services.document_validator import (
    DocumentValidationResult,
)

from backend.services.pdf_content_assembler import (
    PDFAssemblyStatus,
    PDFContentMethod,
    assemble_pdf_content,
)


# ============================================================
# CONFIGURATION
# ============================================================

MAX_WARNINGS = 100

MAX_UNCERTAINTIES = 100

MAX_EXTRACTED_CHARACTERS = 50000


# ============================================================
# EXCEPTIONS
# ============================================================

class PDFDocumentAdapterError(Exception):
    pass


class PDFDocumentAdapterIntegrityError(
    PDFDocumentAdapterError
):
    pass


# ============================================================
# STATUS MAPPING
# ============================================================

STATUS_MAPPING = {
    PDFAssemblyStatus.COMPLETED:
        DocumentStatus.COMPLETED,

    PDFAssemblyStatus.PARTIAL:
        DocumentStatus.PARTIAL,

    PDFAssemblyStatus.REQUIRES_OCR:
        DocumentStatus.REQUIRES_OCR,

    PDFAssemblyStatus.FAILED:
        DocumentStatus.FAILED,
}


METHOD_MAPPING = {
    PDFContentMethod.NATIVE_TEXT:
        ExtractionMethod.PDF_EXTRACTION,

    PDFContentMethod.AI_VISION:
        ExtractionMethod.AI_VISION,

    PDFContentMethod.UNAVAILABLE:
        ExtractionMethod.UNKNOWN,
}


# ============================================================
# MESSAGE NORMALIZATION
# ============================================================

def unique_messages(
    messages: list[str],
    limit: int = 100,
) -> list[str]:

    return list(
        dict.fromkeys(
            message
            for message in messages
            if isinstance(message, str)
            and message.strip()
        )
    )[:limit]


# ============================================================
# DOCUMENT INTEGRITY
# ============================================================

def verify_assembly_identity(
    validation: DocumentValidationResult,
    assembly,
) -> None:

    if validation.validation_passed is not True:

        raise PDFDocumentAdapterIntegrityError(
            "PDF validation was not completed."
        )

    if validation.document_format != DocumentFormat.PDF:

        raise PDFDocumentAdapterIntegrityError(
            "Invalid document format for PDF adapter."
        )

    if (
        assembly.filename != validation.filename
        or assembly.file_hash != validation.file_hash
        or assembly.file_size_bytes
        != validation.file_size_bytes
    ):

        raise PDFDocumentAdapterIntegrityError(
            "PDF assembly identity mismatch."
        )

    expected_pages = list(
        range(1, assembly.total_pages + 1)
    )

    actual_pages = [
        page.page_number
        for page in assembly.pages
    ]

    if actual_pages != expected_pages:

        raise PDFDocumentAdapterIntegrityError(
            "PDF assembly page sequence mismatch."
        )

    reconstructed_text = "\n\n".join(
        page.extracted_text
        for page in assembly.pages
        if page.extracted_text
    )

    if (
        reconstructed_text != assembly.extracted_text
        or len(reconstructed_text)
        != assembly.total_characters
    ):

        raise PDFDocumentAdapterIntegrityError(
            "PDF assembly text integrity mismatch."
        )

    if (
        assembly.total_characters
        > MAX_EXTRACTED_CHARACTERS
    ):

        raise PDFDocumentAdapterIntegrityError(
            "PDF assembly exceeds the text limit."
        )

    actual_incomplete_pages = [
        page.page_number
        for page in assembly.pages
        if not page.complete
    ]

    if (
        actual_incomplete_pages
        != assembly.incomplete_pages
    ):

        raise PDFDocumentAdapterIntegrityError(
            "Incomplete PDF page accounting mismatch."
        )

    if (
        assembly.status == PDFAssemblyStatus.COMPLETED
        and not assembly.ready_for_analysis
    ):

        raise PDFDocumentAdapterIntegrityError(
            "Completed PDF is not eligible for analysis."
        )


# ============================================================
# CONTENT BLOCK CREATION
# ============================================================

def create_content_blocks(
    assembly,
) -> list[DocumentBlock]:

    blocks = []

    for page in assembly.pages:

        if not page.extracted_text.strip():

            continue

        blocks.append(
            DocumentBlock(
                content_type=ContentType.TEXT,

                text=page.extracted_text,

                source=SourceLocation(
                    page_number=page.page_number,

                    source_path=(
                        f"/pages/{page.page_number}"
                    ),
                ),

                extraction_method=METHOD_MAPPING[
                    page.extraction_method
                ],

                confidence=page.confidence,

                warnings=unique_messages(
                    page.warnings
                ),

                uncertainties=unique_messages(
                    page.uncertainties
                ),
            )
        )

    return blocks


# ============================================================
# WARNING CREATION
# ============================================================

def create_document_warnings(
    assembly,
) -> list[DocumentWarning]:

    warnings = []

    for message in unique_messages(
        assembly.warnings,
        MAX_WARNINGS,
    ):

        warnings.append(
            DocumentWarning(
                code="PDF_ASSEMBLY_WARNING",
                message=message,
            )
        )

    for page in assembly.pages:

        for message in unique_messages(
            page.warnings
        ):

            warnings.append(
                DocumentWarning(
                    code="PDF_PAGE_WARNING",

                    message=message,

                    source=SourceLocation(
                        page_number=page.page_number,

                        source_path=(
                            f"/pages/{page.page_number}"
                        ),
                    ),
                )
            )

    return warnings[:MAX_WARNINGS]


# ============================================================
# UNCERTAINTY COLLECTION
# ============================================================

def collect_uncertainties(
    assembly,
) -> list[str]:

    uncertainties = list(
        assembly.uncertainties
    )

    for page in assembly.pages:

        for message in page.uncertainties:

            uncertainties.append(
                f"Page {page.page_number}: {message}"
            )

    return unique_messages(
        uncertainties,
        MAX_UNCERTAINTIES,
    )


# ============================================================
# EXTRACTION METHOD
# ============================================================

def resolve_extraction_method(
    assembly,
) -> ExtractionMethod:

    if assembly.ai_vision_pages:

        return ExtractionMethod.AI_VISION

    if assembly.native_text_pages:

        return ExtractionMethod.PDF_EXTRACTION

    return ExtractionMethod.UNKNOWN


# ============================================================
# MODEL IDENTIFICATION
# ============================================================

def resolve_extraction_model(
    assembly,
) -> str | None:

    model_ids = list(
        dict.fromkeys(
            page.model_id
            for page in assembly.pages
            if page.model_id
        )
    )

    if len(model_ids) == 1:

        return model_ids[0]

    return None


# ============================================================
# SCANNED DOCUMENT CLASSIFICATION
# ============================================================

def resolve_scanned_document(
    assembly,
) -> bool | None:

    page_types = [
        page.page_type.value
        for page in assembly.pages
    ]

    if page_types and all(
        page_type == "scanned_image"
        for page_type in page_types
    ):

        return True

    if page_types and all(
        page_type == "text"
        for page_type in page_types
    ):

        return False

    return None


# ============================================================
# DOCUMENT METADATA
# ============================================================

def create_pdf_metadata(
    validation: DocumentValidationResult,
    assembly,
    warnings: list[DocumentWarning],
    uncertainties: list[str],
) -> DocumentMetadata:

    unreadable_sections = [
        f"Page {page_number}"
        for page_number in assembly.incomplete_pages
    ]

    return DocumentMetadata(
        document_type="pdf",

        mime_type=validation.mime_type,

        file_extension=validation.extension,

        original_filename=validation.filename,

        file_hash=validation.file_hash,

        page_count=assembly.total_pages,

        extraction_method=resolve_extraction_method(
            assembly
        ),

        extraction_model=resolve_extraction_model(
            assembly
        ),

        scanned_document=resolve_scanned_document(
            assembly
        ),

        extraction_complete=(
            assembly.ready_for_analysis
        ),

        unreadable_sections=unreadable_sections,

        warnings=unique_messages(
            [
                warning.message
                for warning in warnings
            ],
            MAX_WARNINGS,
        ),

        uncertainties=uncertainties,
    )


# ============================================================
# MAIN ADAPTER
# ============================================================

class PDFDocumentAdapter:

    def extract(
        self,
        validation: DocumentValidationResult,
        file_bytes: bytes,
        *,
        allow_ai_vision: bool = False,
    ) -> UniversalDocument:

        if validation.validation_passed is not True:

            raise PDFDocumentAdapterIntegrityError(
                "PDF validation is required."
            )

        if (
            validation.document_format
            != DocumentFormat.PDF
        ):

            raise PDFDocumentAdapterIntegrityError(
                "PDF adapter received a non-PDF document."
            )

        assembly = assemble_pdf_content(
            filename=validation.filename,

            file_bytes=file_bytes,

            allow_ai_vision=(
                allow_ai_vision is True
            ),
        )

        verify_assembly_identity(
            validation,
            assembly,
        )

        content_blocks = create_content_blocks(
            assembly
        )

        warnings = create_document_warnings(
            assembly
        )

        uncertainties = collect_uncertainties(
            assembly
        )

        metadata = create_pdf_metadata(
            validation,
            assembly,
            warnings,
            uncertainties,
        )

        document = UniversalDocument(
            filename=validation.filename,

            document_format=DocumentFormat.PDF,

            status=STATUS_MAPPING[
                assembly.status
            ],

            file_size_bytes=(
                validation.file_size_bytes
            ),

            file_hash=validation.file_hash,

            metadata=metadata,

            extracted_text=assembly.extracted_text,

            content_blocks=content_blocks,

            warnings=warnings,

            uncertainties=uncertainties,

            requires_ocr=assembly.requires_ocr,

            truncated=assembly.truncated,

            processing_time_seconds=(
                assembly.processing_time_seconds
            ),
        )

        if (
            document.ready_for_analysis
            != assembly.ready_for_analysis
        ):

            raise PDFDocumentAdapterIntegrityError(
                "PDF eligibility changed during conversion."
            )

        return document


# ============================================================
# GLOBAL INSTANCE
# ============================================================

pdf_document_adapter = PDFDocumentAdapter()


# ============================================================
# PUBLIC API
# ============================================================

def extract_unified_pdf_document(
    validation: DocumentValidationResult,
    file_bytes: bytes,
    *,
    allow_ai_vision: bool = False,
) -> UniversalDocument:

    return pdf_document_adapter.extract(
        validation=validation,

        file_bytes=file_bytes,

        allow_ai_vision=allow_ai_vision,
    )


# ============================================================
# CAPABILITIES
# ============================================================

def get_pdf_adapter_capabilities() -> dict:

    return {
        "supported_format": "PDF",
        "universal_document_conversion": True,
        "native_text_support": True,
        "scanned_pdf_support": True,
        "page_level_extraction_provenance": True,
        "document_identity_verification": True,
        "page_sequence_verification": True,
        "text_integrity_verification": True,
        "metadata_preservation": True,
        "warning_preservation": True,
        "uncertainty_preservation": True,
        "truncation_preservation": True,
        "ai_vision_requires_authorization": True,
        "incomplete_document_rejection": True,
        "analysis_eligibility_verification": True,
        "automatic_document_authentication": False,
        "raw_file_persistence": False,
    }