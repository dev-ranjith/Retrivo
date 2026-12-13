from __future__ import annotations

import hashlib
import time
import unicodedata

from enum import Enum

from pydantic import BaseModel, ConfigDict, Field

from backend.services.pdf_classifier import (
    PDFPageType,
    classify_pdf_document,
)

from backend.services.pdf_extractor import (
    extract_pdf_text,
)

from backend.services.scanned_pdf_extractor import (
    ScannedPageStatus,
    extract_scanned_pdf,
)

from backend.services.document_validator import (
    normalize_filename,
)


# ============================================================
# CONFIGURATION
# ============================================================

MAX_TOTAL_CHARACTERS = 50000
MAX_PDF_PAGES = 30
MIN_VISION_CONFIDENCE = 0.85


# ============================================================
# EXCEPTIONS
# ============================================================

class PDFAssemblyError(Exception):
    pass


class PDFAssemblyIntegrityError(PDFAssemblyError):
    pass


# ============================================================
# ENUMS
# ============================================================

class PDFAssemblyStatus(str, Enum):

    COMPLETED = "completed"
    PARTIAL = "partial"
    REQUIRES_OCR = "requires_ocr"
    FAILED = "failed"


class PDFContentMethod(str, Enum):

    NATIVE_TEXT = "native_text"
    AI_VISION = "ai_vision"
    UNAVAILABLE = "unavailable"


# ============================================================
# DATA MODELS
# ============================================================

class AssembledPDFPage(BaseModel):

    model_config = ConfigDict(
        extra="forbid",
        frozen=True,
    )

    page_number: int = Field(ge=1)

    page_type: PDFPageType

    extraction_method: PDFContentMethod

    extracted_text: str = Field(
        default="",
        max_length=MAX_TOTAL_CHARACTERS,
    )

    complete: bool = False

    requires_ocr: bool = False

    model_id: str | None = None

    confidence: float | None = Field(
        default=None,
        ge=0,
        le=1,
    )

    warnings: list[str] = Field(
        default_factory=list
    )

    uncertainties: list[str] = Field(
        default_factory=list
    )

    verified: bool = False


class PDFAssemblyResult(BaseModel):

    model_config = ConfigDict(
        extra="forbid",
        frozen=True,
    )

    filename: str

    file_hash: str

    file_size_bytes: int = Field(gt=0)

    total_pages: int = Field(ge=1)

    status: PDFAssemblyStatus

    pages: list[AssembledPDFPage]

    extracted_text: str = Field(
        default="",
        max_length=MAX_TOTAL_CHARACTERS,
    )

    total_characters: int = Field(ge=0)

    native_text_pages: list[int]

    ai_vision_pages: list[int]

    incomplete_pages: list[int]

    blank_pages: list[int]

    vision_requests: int = Field(ge=0)

    requires_ocr: bool = False

    extraction_complete: bool = False

    truncated: bool = False

    processing_time_seconds: float = Field(ge=0)

    warnings: list[str] = Field(
        default_factory=list
    )

    uncertainties: list[str] = Field(
        default_factory=list
    )

    verified: bool = False

    @property
    def ready_for_analysis(self) -> bool:

        return (
            self.status == PDFAssemblyStatus.COMPLETED
            and self.extraction_complete
            and bool(self.extracted_text.strip())
            and not self.requires_ocr
            and not self.truncated
            and not self.incomplete_pages
            and not self.blank_pages
        )


# ============================================================
# DOCUMENT IDENTITY
# ============================================================

def verify_document_identity(
    result,
    filename: str,
    file_hash: str,
    file_size_bytes: int,
    total_pages: int,
) -> None:

    if (
        result.filename != filename
        or result.file_hash != file_hash
        or result.file_size_bytes != file_size_bytes
        or result.total_pages != total_pages
    ):

        raise PDFAssemblyIntegrityError(
            "PDF document identity mismatch."
        )


def verify_page_sequence(
    pages,
    total_pages: int,
) -> None:

    expected = list(
        range(1, total_pages + 1)
    )

    actual = [
        page.page_number
        for page in pages
    ]

    if actual != expected:

        raise PDFAssemblyIntegrityError(
            "PDF page sequence mismatch."
        )


# ============================================================
# NATIVE EXTRACTION INTEGRITY
# ============================================================

def verify_native_accounting(
    native,
) -> None:

    actual_text_pages = 0

    actual_empty_pages = 0

    for page in native.pages:

        if page.character_count != len(page.text):

            raise PDFAssemblyIntegrityError(
                "Native page character count mismatch."
            )

        actual_has_text = bool(page.text.strip())

        if page.has_text != actual_has_text:

            raise PDFAssemblyIntegrityError(
                "Native page text availability mismatch."
            )

        if actual_has_text:

            actual_text_pages += 1

        else:

            actual_empty_pages += 1

    if (
        native.pages_with_text != actual_text_pages
        or native.pages_without_text != actual_empty_pages
        or actual_text_pages + actual_empty_pages
        != native.total_pages
    ):

        raise PDFAssemblyIntegrityError(
            "Native PDF page accounting mismatch."
        )


# ============================================================
# TEXT SAFETY
# ============================================================

def inspect_text(
    text: str,
) -> tuple[list[str], bool]:

    warnings = []

    unsafe = any(
        unicodedata.category(character) == "Cs"
        or character == "\ufffd"
        or (
            unicodedata.category(character) == "Cc"
            and character not in ("\n", "\r", "\t")
        )
        for character in text
    )

    if unsafe:

        warnings.append(
            "Extracted text contains invalid or "
            "unexpected Unicode characters."
        )

    if any(
        unicodedata.category(character) == "Cf"
        for character in text
    ):

        warnings.append(
            "Unicode formatting characters require review."
        )

    return warnings, unsafe


# ============================================================
# LEGACY WARNING RECONCILIATION
# ============================================================

def is_missing_text_warning(
    warning: str,
) -> bool:

    normalized = " ".join(
        warning.casefold().split()
    )

    return (
        normalized.startswith(
            "one or more pages contain no extractable text."
        )
        or normalized == "no usable text was extracted."
    )


def reconcile_native_warnings(
    native,
    assembled_pages,
) -> tuple[list[str], list[str]]:

    blocking_warnings = []

    resolved_warnings = []

    pages_by_number = {
        page.page_number: page
        for page in assembled_pages
    }

    missing_text_pages = [
        page.page_number
        for page in native.pages
        if not page.has_text
    ]

    all_missing_pages_recovered = (
        bool(missing_text_pages)
        and all(
            page_number in pages_by_number
            and pages_by_number[
                page_number
            ].complete is True
            and pages_by_number[
                page_number
            ].extraction_method
            == PDFContentMethod.AI_VISION
            for page_number in missing_text_pages
        )
    )

    for warning in native.warnings:

        if (
            is_missing_text_warning(warning)
            and all_missing_pages_recovered
        ):

            resolved_warnings.append(
                "Native text was unavailable on one or "
                "more pages. Those pages were recovered "
                "through authorized AI vision."
            )

        else:

            blocking_warnings.append(warning)

    return (
        list(dict.fromkeys(blocking_warnings)),
        list(dict.fromkeys(resolved_warnings)),
    )


# ============================================================
# NATIVE PAGE ASSEMBLY
# ============================================================

def assemble_native_page(
    classification,
    native_page,
) -> AssembledPDFPage:

    if (
        classification.page_number
        != native_page.page_number
    ):

        raise PDFAssemblyIntegrityError(
            "Native PDF page number mismatch."
        )

    text = native_page.text

    if native_page.character_count != len(text):

        raise PDFAssemblyIntegrityError(
            "Native PDF text length mismatch."
        )

    if native_page.has_text != bool(text.strip()):

        raise PDFAssemblyIntegrityError(
            "Native PDF text availability mismatch."
        )

    warnings, unsafe = inspect_text(text)

    if not text.strip():

        warnings.append(
            "Native page contains no readable text."
        )

    complete = (
        bool(text.strip())
        and not warnings
        and not unsafe
        and len(text) < MAX_TOTAL_CHARACTERS
    )

    if len(text) >= MAX_TOTAL_CHARACTERS:

        warnings.append(
            "Native page reached the text extraction limit."
        )

    return AssembledPDFPage(
        page_number=classification.page_number,
        page_type=classification.page_type,
        extraction_method=PDFContentMethod.NATIVE_TEXT,
        extracted_text=(
            ""
            if unsafe
            else text[:MAX_TOTAL_CHARACTERS]
        ),
        complete=complete,
        warnings=warnings,
        verified=False,
    )


# ============================================================
# AI PAGE ASSEMBLY
# ============================================================

def assemble_vision_page(
    classification,
    vision_page,
) -> AssembledPDFPage:

    if (
        classification.page_number
        != vision_page.page_number
    ):

        raise PDFAssemblyIntegrityError(
            "AI vision page number mismatch."
        )

    text = vision_page.extracted_text

    text_warnings, unsafe = inspect_text(text)

    warnings = (
        list(vision_page.warnings)
        + text_warnings
    )

    uncertainties = list(
        vision_page.uncertainties
    )

    if vision_page.unreadable_sections:

        warnings.append(
            "AI reported unreadable page sections."
        )

    complete = (
        vision_page.status
        == ScannedPageStatus.COMPLETED
        and vision_page.usable is True
        and vision_page.confidence
        >= MIN_VISION_CONFIDENCE
        and bool(text.strip())
        and not unsafe
        and not text_warnings
        and not uncertainties
        and not vision_page.unreadable_sections
    )

    if classification.page_type in (
        PDFPageType.MIXED_CONTENT,
        PDFPageType.UNCERTAIN,
    ):

        complete = False

        uncertainties.append(
            "Visual extraction requires reconciliation "
            "with native page content or manual review."
        )

    return AssembledPDFPage(
        page_number=classification.page_number,
        page_type=classification.page_type,
        extraction_method=PDFContentMethod.AI_VISION,
        extracted_text="" if unsafe else text,
        complete=complete,
        requires_ocr=not complete,
        model_id=vision_page.model_id,
        confidence=vision_page.confidence,
        warnings=warnings,
        uncertainties=uncertainties,
        verified=False,
    )


# ============================================================
# UNAVAILABLE PAGE
# ============================================================

def create_unavailable_page(
    classification,
    message: str,
    *,
    requires_ocr: bool = False,
) -> AssembledPDFPage:

    return AssembledPDFPage(
        page_number=classification.page_number,
        page_type=classification.page_type,
        extraction_method=PDFContentMethod.UNAVAILABLE,
        complete=False,
        requires_ocr=requires_ocr,
        warnings=[message],
        verified=False,
    )


# ============================================================
# VISION RESULT ACCOUNTING
# ============================================================

def verify_vision_accounting(
    vision,
    expected_pages: list[int],
) -> None:

    if vision.requested_pages != expected_pages:

        raise PDFAssemblyIntegrityError(
            "AI vision page selection mismatch."
        )

    accounted_pages = (
        vision.completed_pages
        + vision.partial_pages
        + vision.failed_pages
        + vision.unprocessed_pages
    )

    if sorted(accounted_pages) != expected_pages:

        raise PDFAssemblyIntegrityError(
            "AI vision page accounting mismatch."
        )

    processed_pages = sorted(
        vision.completed_pages
        + vision.partial_pages
        + vision.failed_pages
    )

    actual_pages = [
        page.page_number
        for page in vision.pages
    ]

    if actual_pages != processed_pages:

        raise PDFAssemblyIntegrityError(
            "AI vision processed page mismatch."
        )

    status_groups = {
        ScannedPageStatus.COMPLETED:
            vision.completed_pages,
        ScannedPageStatus.PARTIAL:
            vision.partial_pages,
        ScannedPageStatus.FAILED:
            vision.failed_pages,
    }

    for page in vision.pages:

        if page.page_number not in status_groups[
            page.status
        ]:

            raise PDFAssemblyIntegrityError(
                "AI vision page status mismatch."
            )

    reconstructed_text = "\n\n".join(
        page.extracted_text
        for page in vision.pages
        if page.extracted_text
    )

    if (
        reconstructed_text != vision.extracted_text
        or len(reconstructed_text)
        != vision.total_characters
    ):

        raise PDFAssemblyIntegrityError(
            "AI vision text integrity mismatch."
        )


# ============================================================
# MAIN ASSEMBLY ENGINE
# ============================================================

class PDFContentAssembler:

    def assemble(
        self,
        filename: str,
        file_bytes: bytes,
        *,
        allow_ai_vision: bool = False,
    ) -> PDFAssemblyResult:

        started_at = time.perf_counter()

        normalized_filename = normalize_filename(
            filename
        )

        file_hash = hashlib.sha256(
            file_bytes
        ).hexdigest()

        classification = classify_pdf_document(
            filename=normalized_filename,
            file_bytes=file_bytes,
        )

        total_pages = classification.total_pages

        if not 1 <= total_pages <= MAX_PDF_PAGES:

            raise PDFAssemblyIntegrityError(
                "Invalid PDF page count."
            )

        verify_document_identity(
            classification,
            normalized_filename,
            file_hash,
            len(file_bytes),
            total_pages,
        )

        verify_page_sequence(
            classification.pages,
            total_pages,
        )

        expected_vision_pages = [
            page.page_number
            for page in classification.pages
            if page.requires_vision
        ]

        if (
            expected_vision_pages
            != classification.vision_candidate_pages
        ):

            raise PDFAssemblyIntegrityError(
                "Invalid vision candidate selection."
            )

        native = extract_pdf_text(
            filename=normalized_filename,
            file_bytes=file_bytes,
        )

        verify_document_identity(
            native,
            normalized_filename,
            file_hash,
            len(file_bytes),
            total_pages,
        )

        verify_page_sequence(
            native.pages,
            total_pages,
        )

        verify_native_accounting(native)

        native_pages = {
            page.page_number: page
            for page in native.pages
        }

        vision_pages = {}

        vision_requests = 0

        upstream_truncated = False

        warnings = [
            "PDF extraction does not establish "
            "document authenticity."
        ]

        uncertainties = [
            "Document authenticity has not been verified."
        ]

        if (
            expected_vision_pages
            and allow_ai_vision is True
        ):

            vision = extract_scanned_pdf(
                filename=normalized_filename,
                file_bytes=file_bytes,
                allow_ai_vision=True,
            )

            verify_document_identity(
                vision,
                normalized_filename,
                file_hash,
                len(file_bytes),
                total_pages,
            )

            verify_vision_accounting(
                vision,
                expected_vision_pages,
            )

            vision_pages = {
                page.page_number: page
                for page in vision.pages
            }

            vision_requests = vision.vision_requests

            upstream_truncated = vision.truncated

            warnings.extend(vision.warnings)

            uncertainties.extend(
                vision.uncertainties
            )

        assembled_pages = []

        text_parts = []

        total_characters = 0

        assembly_truncated = False

        for page in classification.pages:

            page_number = page.page_number

            if page.page_type == PDFPageType.BLANK:

                assembled = create_unavailable_page(
                    page,
                    "Apparently blank page requires review.",
                )

            elif page.requires_vision:

                if page_number in vision_pages:

                    assembled = assemble_vision_page(
                        page,
                        vision_pages[page_number],
                    )

                else:

                    message = (
                        "AI vision authorization required."
                        if allow_ai_vision is not True
                        else "AI page extraction unavailable."
                    )

                    assembled = create_unavailable_page(
                        page,
                        message,
                        requires_ocr=True,
                    )

            elif page.page_type == PDFPageType.TEXT:

                assembled = assemble_native_page(
                    page,
                    native_pages[page_number],
                )

            else:

                assembled = create_unavailable_page(
                    page,
                    "Unresolved PDF page classification.",
                    requires_ocr=True,
                )

            text = assembled.extracted_text

            if text:

                separator_length = (
                    2 if text_parts else 0
                )

                projected_length = (
                    total_characters
                    + separator_length
                    + len(text)
                )

                if (
                    assembly_truncated
                    or projected_length
                    > MAX_TOTAL_CHARACTERS
                ):

                    assembly_truncated = True

                    assembled = assembled.model_copy(
                        update={
                            "extracted_text": "",
                            "complete": False,
                            "warnings": (
                                assembled.warnings
                                + [
                                    "Page text omitted due "
                                    "to aggregate text limit."
                                ]
                            ),
                        }
                    )

                else:

                    text_parts.append(text)

                    total_characters = projected_length

            assembled_pages.append(assembled)

        verify_page_sequence(
            assembled_pages,
            total_pages,
        )

        extracted_text = "\n\n".join(text_parts)

        if len(extracted_text) != total_characters:

            raise PDFAssemblyIntegrityError(
                "Assembled PDF text length mismatch."
            )

        # ----------------------------------------------------
        # PROPAGATE UPSTREAM TRUNCATION
        # ----------------------------------------------------

        truncated = (
            upstream_truncated
            or assembly_truncated
        )

        # ----------------------------------------------------
        # RECONCILE LEGACY OCR WARNINGS
        # ----------------------------------------------------

        (
            blocking_native_warnings,
            resolved_native_warnings,
        ) = reconcile_native_warnings(
            native,
            assembled_pages,
        )

        warnings.extend(
            blocking_native_warnings
        )

        warnings.extend(
            resolved_native_warnings
        )

        incomplete_pages = [
            page.page_number
            for page in assembled_pages
            if not page.complete
        ]

        blank_pages = [
            page.page_number
            for page in assembled_pages
            if page.page_type == PDFPageType.BLANK
        ]

        requires_ocr = any(
            page.requires_ocr
            for page in assembled_pages
        )

        extraction_complete = (
            not incomplete_pages
            and not blank_pages
            and not truncated
            and not requires_ocr
            and not blocking_native_warnings
            and bool(extracted_text.strip())
        )

        if extraction_complete:

            status = PDFAssemblyStatus.COMPLETED

        elif requires_ocr:

            status = PDFAssemblyStatus.REQUIRES_OCR

        elif extracted_text:

            status = PDFAssemblyStatus.PARTIAL

        else:

            status = PDFAssemblyStatus.FAILED

        if upstream_truncated:

            warnings.append(
                "Upstream AI extraction reached "
                "its text limit."
            )

        if assembly_truncated:

            warnings.append(
                "PDF assembly reached the "
                "aggregate text limit."
            )

        if incomplete_pages:

            warnings.append(
                "One or more PDF pages remain incomplete."
            )

        return PDFAssemblyResult(
            filename=normalized_filename,
            file_hash=file_hash,
            file_size_bytes=len(file_bytes),
            total_pages=total_pages,
            status=status,
            pages=assembled_pages,
            extracted_text=extracted_text,
            total_characters=total_characters,
            native_text_pages=[
                page.page_number
                for page in assembled_pages
                if page.extraction_method
                == PDFContentMethod.NATIVE_TEXT
            ],
            ai_vision_pages=[
                page.page_number
                for page in assembled_pages
                if page.extraction_method
                == PDFContentMethod.AI_VISION
            ],
            incomplete_pages=incomplete_pages,
            blank_pages=blank_pages,
            vision_requests=vision_requests,
            requires_ocr=requires_ocr,
            extraction_complete=extraction_complete,
            truncated=truncated,
            processing_time_seconds=(
                time.perf_counter() - started_at
            ),
            warnings=list(dict.fromkeys(warnings)),
            uncertainties=list(
                dict.fromkeys(uncertainties)
            ),
            verified=False,
        )


# ============================================================
# GLOBAL INSTANCE
# ============================================================

pdf_content_assembler = PDFContentAssembler()


# ============================================================
# PUBLIC API
# ============================================================

def assemble_pdf_content(
    filename: str,
    file_bytes: bytes,
    *,
    allow_ai_vision: bool = False,
) -> PDFAssemblyResult:

    return pdf_content_assembler.assemble(
        filename=filename,
        file_bytes=file_bytes,
        allow_ai_vision=allow_ai_vision,
    )


def get_pdf_assembler_capabilities() -> dict:

    return {
        "supported_format": "PDF",
        "native_text_assembly": True,
        "ai_vision_content_assembly": True,
        "automatic_page_classification": True,
        "original_page_order_preservation": True,
        "page_level_provenance": True,
        "document_identity_verification": True,
        "native_page_accounting": True,
        "vision_page_accounting": True,
        "text_integrity_verification": True,
        "ai_vision_requires_authorization": True,
        "incomplete_document_rejection": True,
        "blank_page_tracking": True,
        "legacy_ocr_warning_reconciliation": True,
        "upstream_truncation_propagation": True,
        "multilingual_text_preservation": True,
        "international_currency_preservation": True,
        "maximum_pdf_pages": MAX_PDF_PAGES,
        "maximum_total_characters": MAX_TOTAL_CHARACTERS,
        "minimum_vision_confidence": MIN_VISION_CONFIDENCE,
        "mixed_page_reconciliation": False,
        "blank_page_visual_verification": False,
        "automatic_document_authentication": False,
        "raw_file_persistence": False,
        "process_isolation": False,
    }