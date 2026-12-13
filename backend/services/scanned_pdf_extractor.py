from __future__ import annotations

import hashlib
import time
import unicodedata

from enum import Enum

from pydantic import BaseModel, ConfigDict, Field

from backend.services.pdf_classifier import (
    classify_pdf_document,
)

from backend.services.pdf_renderer import (
    render_pdf_pages,
)

from backend.services.vision_extractor import (
    extract_image_document,
)


# ============================================================
# CONFIGURATION
# ============================================================

MAX_VISION_PAGES = 10
MAX_PAGE_TEXT_CHARACTERS = 40000
MAX_TOTAL_TEXT_CHARACTERS = 50000

MIN_VISION_CONFIDENCE = 0.85

DEFAULT_RENDER_DPI = 200


# ============================================================
# EXCEPTIONS
# ============================================================

class ScannedPDFExtractionError(Exception):
    pass


class ScannedPDFAuthorizationError(
    ScannedPDFExtractionError
):
    pass


class ScannedPDFLimitError(
    ScannedPDFExtractionError
):
    pass


class ScannedPDFIntegrityError(
    ScannedPDFExtractionError
):
    pass


# ============================================================
# EXTRACTION STATUS
# ============================================================

class ScannedPDFStatus(str, Enum):

    NOT_REQUIRED = "not_required"

    COMPLETED = "completed"

    PARTIAL = "partial"

    FAILED = "failed"


class ScannedPageStatus(str, Enum):

    COMPLETED = "completed"

    PARTIAL = "partial"

    FAILED = "failed"


# ============================================================
# DATA MODELS
# ============================================================

class ScannedPDFPageResult(BaseModel):

    model_config = ConfigDict(
        extra="forbid",
        frozen=True,
    )

    page_number: int = Field(ge=1)

    status: ScannedPageStatus

    extracted_text: str = Field(
        default="",
        max_length=MAX_PAGE_TEXT_CHARACTERS,
    )

    image_hash: str | None = None

    model_id: str | None = None

    provider: str | None = None

    confidence: float = Field(
        default=0.0,
        ge=0,
        le=1,
    )

    usable: bool = False

    resolution_reduced: bool = False

    unreadable_sections: list[str] = Field(
        default_factory=list
    )

    uncertainties: list[str] = Field(
        default_factory=list
    )

    warnings: list[str] = Field(
        default_factory=list
    )

    error_code: str | None = None

    verified: bool = False


class ScannedPDFExtractionResult(BaseModel):

    model_config = ConfigDict(
        extra="forbid",
        frozen=True,
    )

    filename: str

    file_hash: str

    file_size_bytes: int = Field(gt=0)

    total_pages: int = Field(ge=1)

    status: ScannedPDFStatus

    requested_pages: list[int]

    completed_pages: list[int]

    partial_pages: list[int]

    failed_pages: list[int]

    unprocessed_pages: list[int]

    blank_pages: list[int]

    pages: list[ScannedPDFPageResult]

    extracted_text: str = Field(
        default="",
        max_length=MAX_TOTAL_TEXT_CHARACTERS,
    )

    total_characters: int = Field(ge=0)

    vision_requests: int = Field(ge=0)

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


# ============================================================
# TEXT INTEGRITY
# ============================================================

def inspect_extracted_text(
    text: str,
) -> tuple[list[str], bool]:

    warnings = []

    unsafe = False

    if any(
        unicodedata.category(character) == "Cs"
        for character in text
    ):

        warnings.append(
            "Invalid Unicode characters detected."
        )

        unsafe = True

    if "\ufffd" in text:

        warnings.append(
            "Unicode replacement characters detected."
        )

        unsafe = True

    if any(
        unicodedata.category(character) == "Cc"
        and character not in ("\n", "\r", "\t")
        for character in text
    ):

        warnings.append(
            "Unexpected control characters detected."
        )

        unsafe = True

    if any(
        unicodedata.category(character) == "Cf"
        for character in text
    ):

        warnings.append(
            "Invisible Unicode formatting characters "
            "require review."
        )

    return warnings, unsafe


# ============================================================
# CLASSIFICATION INTEGRITY
# ============================================================

def verify_classification(
    classification,
    file_bytes: bytes,
) -> None:

    actual_hash = hashlib.sha256(
        file_bytes
    ).hexdigest()

    if (
        classification.file_hash != actual_hash
        or classification.file_size_bytes != len(file_bytes)
    ):

        raise ScannedPDFIntegrityError(
            "PDF classification identity mismatch."
        )

    expected_pages = list(
        range(1, classification.total_pages + 1)
    )

    actual_pages = [
        page.page_number
        for page in classification.pages
    ]

    if actual_pages != expected_pages:

        raise ScannedPDFIntegrityError(
            "PDF classification page sequence mismatch."
        )

    expected_candidates = [
        page.page_number
        for page in classification.pages
        if page.requires_vision
    ]

    if (
        classification.vision_candidate_pages
        != expected_candidates
    ):

        raise ScannedPDFIntegrityError(
            "PDF vision candidate selection mismatch."
        )


# ============================================================
# RENDERING INTEGRITY
# ============================================================

def verify_rendering(
    rendering,
    classification,
    page_number: int,
):

    if (
        rendering.filename != classification.filename
        or rendering.file_hash != classification.file_hash
        or rendering.file_size_bytes
        != classification.file_size_bytes
        or rendering.total_pages
        != classification.total_pages
    ):

        raise ScannedPDFIntegrityError(
            "Rendered PDF identity mismatch."
        )

    if rendering.requested_pages != [page_number]:

        raise ScannedPDFIntegrityError(
            "Rendered PDF page selection mismatch."
        )

    if len(rendering.rendered_pages) != 1:

        raise ScannedPDFIntegrityError(
            "Unexpected rendered page count."
        )

    page = rendering.rendered_pages[0]

    if page.page_number != page_number:

        raise ScannedPDFIntegrityError(
            "Rendered page number mismatch."
        )

    if page.image_size_bytes != len(page.image_bytes):

        raise ScannedPDFIntegrityError(
            "Rendered image size mismatch."
        )

    actual_hash = hashlib.sha256(
        page.image_bytes
    ).hexdigest()

    if actual_hash != page.image_hash:

        raise ScannedPDFIntegrityError(
            "Rendered image hash mismatch."
        )

    if not page.image_bytes.startswith(
        b"\x89PNG\r\n\x1a\n"
    ):

        raise ScannedPDFIntegrityError(
            "Invalid rendered image signature."
        )

    return page


# ============================================================
# VISION RESULT INTEGRITY
# ============================================================

def verify_vision_result(
    result,
    rendered_page,
    image_filename: str,
) -> None:

    metadata = result.image_metadata

    if (
        metadata.filename != image_filename
        or metadata.original_hash
        != rendered_page.image_hash
        or metadata.original_size_bytes
        != rendered_page.image_size_bytes
        or metadata.original_width
        != rendered_page.width
        or metadata.original_height
        != rendered_page.height
    ):

        raise ScannedPDFIntegrityError(
            "AI vision image identity mismatch."
        )


# ============================================================
# SINGLE PAGE EXTRACTION
# ============================================================

def extract_rendered_page(
    rendered_page,
) -> ScannedPDFPageResult:

    page_number = rendered_page.page_number

    image_filename = (
        f"pdf_page_{page_number:03d}.png"
    )

    result = extract_image_document(
        file_bytes=rendered_page.image_bytes,
        filename=image_filename,
    )

    verify_vision_result(
        result,
        rendered_page,
        image_filename,
    )

    document = result.document

    text = document.visible_text

    warnings = []

    incomplete = False

    if not document.usable:

        incomplete = True

        warnings.append(
            "AI reported that the page is not usable."
        )

    if document.confidence < MIN_VISION_CONFIDENCE:

        incomplete = True

        warnings.append(
            "AI-reported confidence is below "
            "the minimum threshold."
        )

    if document.unreadable_sections:

        incomplete = True

        warnings.append(
            "The page contains unreadable sections."
        )

    if document.uncertainties:

        incomplete = True

        warnings.append(
            "The page contains unresolved uncertainties."
        )

    if rendered_page.resolution_reduced:

        warnings.append(
            "Rendering resolution was reduced."
        )

    if len(text) >= MAX_PAGE_TEXT_CHARACTERS:

        incomplete = True

        warnings.append(
            "Page text reached the extraction limit."
        )

        text = text[:MAX_PAGE_TEXT_CHARACTERS]

    text_warnings, unsafe = inspect_extracted_text(
        text
    )

    warnings.extend(text_warnings)

    if text_warnings:

        incomplete = True

    if unsafe:

        return ScannedPDFPageResult(
            page_number=page_number,
            status=ScannedPageStatus.FAILED,
            image_hash=rendered_page.image_hash,
            model_id=result.model_id,
            provider=result.provider,
            confidence=document.confidence,
            warnings=warnings,
            error_code="UNSAFE_EXTRACTED_TEXT",
        )

    if not text.strip():

        return ScannedPDFPageResult(
            page_number=page_number,
            status=ScannedPageStatus.FAILED,
            image_hash=rendered_page.image_hash,
            model_id=result.model_id,
            provider=result.provider,
            confidence=document.confidence,
            warnings=warnings,
            error_code="NO_READABLE_PAGE_CONTENT",
        )

    status = (
        ScannedPageStatus.PARTIAL
        if incomplete
        else ScannedPageStatus.COMPLETED
    )

    return ScannedPDFPageResult(
        page_number=page_number,
        status=status,
        extracted_text=text,
        image_hash=rendered_page.image_hash,
        model_id=result.model_id,
        provider=result.provider,
        confidence=document.confidence,
        usable=not incomplete,
        resolution_reduced=(
            rendered_page.resolution_reduced
        ),
        unreadable_sections=(
            document.unreadable_sections
        ),
        uncertainties=document.uncertainties,
        warnings=warnings,
        verified=False,
    )


# ============================================================
# SCANNED PDF EXTRACTION ENGINE
# ============================================================

class ScannedPDFExtractor:

    def extract(
        self,
        filename: str,
        file_bytes: bytes,
        *,
        allow_ai_vision: bool = False,
    ) -> ScannedPDFExtractionResult:

        started_at = time.perf_counter()

        classification = classify_pdf_document(
            filename=filename,
            file_bytes=file_bytes,
        )

        verify_classification(
            classification,
            file_bytes,
        )

        requested_pages = list(
            classification.vision_candidate_pages
        )

        warnings = [
            "AI-extracted content is not independently verified.",
            "AI-reported confidence is not a guarantee of accuracy.",
        ]

        uncertainties = [
            "Document authenticity has not been established."
        ]

        if not requested_pages:

            return ScannedPDFExtractionResult(
                filename=classification.filename,
                file_hash=classification.file_hash,
                file_size_bytes=len(file_bytes),
                total_pages=classification.total_pages,
                status=ScannedPDFStatus.NOT_REQUIRED,
                requested_pages=[],
                completed_pages=[],
                partial_pages=[],
                failed_pages=[],
                unprocessed_pages=[],
                blank_pages=classification.blank_pages,
                pages=[],
                total_characters=0,
                vision_requests=0,
                extraction_complete=False,
                processing_time_seconds=(
                    time.perf_counter() - started_at
                ),
                warnings=warnings,
                uncertainties=uncertainties,
            )

        # Never send document images to an external
        # AI provider without explicit authorization.

        if allow_ai_vision is not True:

            raise ScannedPDFAuthorizationError(
                "AI vision requires explicit authorization."
            )

        if len(requested_pages) > MAX_VISION_PAGES:

            raise ScannedPDFLimitError(
                "The document exceeds the maximum "
                "number of AI vision pages."
            )

        pages = []

        text_parts = []

        completed_pages = []

        partial_pages = []

        failed_pages = []

        unprocessed_pages = []

        total_characters = 0

        vision_requests = 0

        truncated = False

        # Render one page at a time to reduce
        # memory consumption.

        for index, page_number in enumerate(
            requested_pages
        ):

            if total_characters >= MAX_TOTAL_TEXT_CHARACTERS:

                truncated = True

                unprocessed_pages.extend(
                    requested_pages[index:]
                )

                break

            try:

                rendering = render_pdf_pages(
                    filename=classification.filename,
                    file_bytes=file_bytes,
                    page_numbers=[page_number],
                    dpi=DEFAULT_RENDER_DPI,
                )

                rendered_page = verify_rendering(
                    rendering,
                    classification,
                    page_number,
                )

            except ScannedPDFIntegrityError:

                raise

            except Exception:

                failed_pages.append(page_number)

                pages.append(
                    ScannedPDFPageResult(
                        page_number=page_number,
                        status=ScannedPageStatus.FAILED,
                        error_code="PAGE_RENDERING_FAILED",
                    )
                )

                continue

            try:

                vision_requests += 1

                page_result = extract_rendered_page(
                    rendered_page
                )

            except ScannedPDFIntegrityError:

                raise

            except Exception:

                failed_pages.append(page_number)

                pages.append(
                    ScannedPDFPageResult(
                        page_number=page_number,
                        status=ScannedPageStatus.FAILED,
                        error_code="PAGE_VISION_FAILED",
                    )
                )

                continue

            finally:

                del rendered_page
                del rendering

            if page_result.extracted_text:

                separator_length = (
                    2 if text_parts else 0
                )

                projected_length = (
                    total_characters
                    + separator_length
                    + len(page_result.extracted_text)
                )

                if projected_length > MAX_TOTAL_TEXT_CHARACTERS:

                    truncated = True

                    unprocessed_pages.extend(
                        requested_pages[index + 1:]
                    )

                    partial_pages.append(page_number)

                    pages.append(
                        page_result.model_copy(
                            update={
                                "status": (
                                    ScannedPageStatus.PARTIAL
                                ),
                                "extracted_text": "",
                                "usable": False,
                                "warnings": (
                                    page_result.warnings
                                    + [
                                        "Page text omitted because "
                                        "the aggregate limit was exceeded."
                                    ]
                                ),
                            }
                        )
                    )

                    break

                text_parts.append(
                    page_result.extracted_text
                )

                total_characters = projected_length

            pages.append(page_result)

            if page_result.status == ScannedPageStatus.COMPLETED:

                completed_pages.append(page_number)

            elif page_result.status == ScannedPageStatus.PARTIAL:

                partial_pages.append(page_number)

            else:

                failed_pages.append(page_number)

        extracted_text = "\n\n".join(text_parts)

        if len(extracted_text) != total_characters:

            raise ScannedPDFIntegrityError(
                "Extracted text length mismatch."
            )

        accounted_pages = (
            completed_pages
            + partial_pages
            + failed_pages
            + unprocessed_pages
        )

        if sorted(accounted_pages) != requested_pages:

            raise ScannedPDFIntegrityError(
                "Scanned PDF page accounting mismatch."
            )

        extraction_complete = (
            completed_pages == requested_pages
            and not partial_pages
            and not failed_pages
            and not unprocessed_pages
            and not truncated
        )

        if extraction_complete:

            status = ScannedPDFStatus.COMPLETED

        elif extracted_text:

            status = ScannedPDFStatus.PARTIAL

        else:

            status = ScannedPDFStatus.FAILED

        if classification.blank_pages:

            warnings.append(
                "Apparently blank PDF pages require review."
            )

        if classification.uncertain_pages:

            uncertainties.append(
                "Some page classifications require "
                "additional verification."
            )

        if truncated:

            warnings.append(
                "The aggregate extraction limit was reached."
            )

        if failed_pages:

            warnings.append(
                "One or more PDF pages could not be extracted."
            )

        return ScannedPDFExtractionResult(
            filename=classification.filename,
            file_hash=classification.file_hash,
            file_size_bytes=len(file_bytes),
            total_pages=classification.total_pages,
            status=status,
            requested_pages=requested_pages,
            completed_pages=completed_pages,
            partial_pages=partial_pages,
            failed_pages=failed_pages,
            unprocessed_pages=unprocessed_pages,
            blank_pages=classification.blank_pages,
            pages=pages,
            extracted_text=extracted_text,
            total_characters=total_characters,
            vision_requests=vision_requests,
            extraction_complete=extraction_complete,
            truncated=truncated,
            processing_time_seconds=(
                time.perf_counter() - started_at
            ),
            warnings=warnings,
            uncertainties=uncertainties,
            verified=False,
        )


# ============================================================
# GLOBAL INSTANCE
# ============================================================

scanned_pdf_extractor = ScannedPDFExtractor()


# ============================================================
# PUBLIC API
# ============================================================

def extract_scanned_pdf(
    filename: str,
    file_bytes: bytes,
    *,
    allow_ai_vision: bool = False,
) -> ScannedPDFExtractionResult:

    return scanned_pdf_extractor.extract(
        filename=filename,
        file_bytes=file_bytes,
        allow_ai_vision=allow_ai_vision,
    )


def get_scanned_pdf_capabilities() -> dict:

    return {
        "supported_format": "PDF",
        "scanned_pdf_extraction": True,
        "mixed_page_extraction": True,
        "uncertain_page_extraction": True,
        "automatic_page_classification": True,
        "selective_page_rendering": True,
        "ai_vision_requires_authorization": True,
        "maximum_vision_pages": MAX_VISION_PAGES,
        "maximum_page_text_characters": (
            MAX_PAGE_TEXT_CHARACTERS
        ),
        "maximum_total_text_characters": (
            MAX_TOTAL_TEXT_CHARACTERS
        ),
        "minimum_vision_confidence": (
            MIN_VISION_CONFIDENCE
        ),
        "default_render_dpi": DEFAULT_RENDER_DPI,
        "page_level_provenance": True,
        "document_identity_verification": True,
        "rendered_image_identity_verification": True,
        "vision_result_identity_verification": True,
        "multilingual_text_preservation": True,
        "international_currency_preservation": True,
        "partial_extraction_tracking": True,
        "failed_page_tracking": True,
        "unprocessed_page_tracking": True,
        "sequential_page_processing": True,
        "raw_file_persistence": False,
        "automatic_document_authentication": False,
        "independent_ocr_verification": False,
        "process_isolation": False,
        "gpu_required": False,
    }