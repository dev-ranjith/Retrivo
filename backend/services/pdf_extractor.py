
import hashlib

from io import BytesIO

from pydantic import BaseModel, Field

from pypdf import PdfReader

from backend.core.config import settings

from backend.agents.state import (
    EvidenceRecord,
    EvidenceType,
)

from backend.agents.evidence_agent import (
    create_evidence_record,
    normalize_evidence_text,
    normalize_source_name,
)


# ============================================================
# CONFIGURATION
# ============================================================

MAX_PDF_PAGES = 30

MAX_EXTRACTED_CHARACTERS = 50000

MAX_FILE_SIZE_BYTES = (
    settings.max_upload_size_mb * 1024 * 1024
)


# ============================================================
# CUSTOM EXCEPTIONS
# ============================================================

class PDFExtractionError(Exception):

    pass


class PDFValidationError(PDFExtractionError):

    pass


class PDFSizeLimitError(PDFExtractionError):

    pass


class PDFPageLimitError(PDFExtractionError):

    pass


class PDFEncryptedError(PDFExtractionError):

    pass


class PDFNoTextError(PDFExtractionError):

    pass


# ============================================================
# PAGE EXTRACTION MODEL
# ============================================================

class PDFPageResult(BaseModel):

    page_number: int = Field(ge=1)

    text: str

    character_count: int = Field(ge=0)

    has_text: bool


# ============================================================
# DOCUMENT EXTRACTION RESULT
# ============================================================

class PDFExtractionResult(BaseModel):

    filename: str

    file_size_bytes: int

    file_hash: str

    total_pages: int

    pages_with_text: int

    pages_without_text: int

    extracted_text: str

    character_count: int

    requires_ocr: bool

    pages: list[PDFPageResult]

    warnings: list[str] = Field(
        default_factory=list
    )


# ============================================================
# FILE VALIDATION
# ============================================================

def validate_pdf_file(
    file_bytes: bytes,
    filename: str,
) -> str:

    if not isinstance(file_bytes, bytes):

        raise PDFValidationError(
            "PDF content must be bytes."
        )

    if not file_bytes:

        raise PDFValidationError(
            "PDF file cannot be empty."
        )

    if len(file_bytes) > MAX_FILE_SIZE_BYTES:

        raise PDFSizeLimitError(
            "PDF exceeds the allowed upload size."
        )

    try:

        normalized_filename = normalize_source_name(
            filename
        )

    except ValueError:

        raise PDFValidationError(
            "Invalid PDF filename."
        ) from None

    except Exception:

        raise PDFValidationError(
            "Invalid PDF filename."
        ) from None

    if not normalized_filename.lower().endswith(".pdf"):

        raise PDFValidationError(
            "Only PDF files are supported."
        )

    if not file_bytes.startswith(b"%PDF-"):

        raise PDFValidationError(
            "Invalid PDF file signature."
        )

    return normalized_filename


# ============================================================
# FILE FINGERPRINT
# ============================================================

def generate_pdf_hash(
    file_bytes: bytes,
) -> str:

    return hashlib.sha256(
        file_bytes
    ).hexdigest()


# ============================================================
# PDF EXTRACTION ENGINE
# ============================================================

class PDFExtractor:

    def extract(
        self,
        file_bytes: bytes,
        filename: str,
    ) -> PDFExtractionResult:

        normalized_filename = validate_pdf_file(
            file_bytes,
            filename,
        )

        file_hash = generate_pdf_hash(
            file_bytes
        )

        pages = []

        warnings = []

        extracted_sections = []

        total_characters = 0

        try:

            with BytesIO(file_bytes) as stream:

                reader = PdfReader(
                    stream,
                    strict=False,
                )

                # Password-protected documents
                # are not supported in this version.

                if reader.is_encrypted:

                    raise PDFEncryptedError(
                        "Encrypted PDFs are not supported."
                    )

                total_pages = len(
                    reader.pages
                )

                if total_pages == 0:

                    raise PDFValidationError(
                        "PDF contains no pages."
                    )

                if total_pages > MAX_PDF_PAGES:

                    raise PDFPageLimitError(
                        f"PDF exceeds the maximum "
                        f"of {MAX_PDF_PAGES} pages."
                    )

                # Process each page individually.

                for page_number, page in enumerate(
                    reader.pages,
                    start=1,
                ):

                    try:

                        raw_text = (
                            page.extract_text()
                            or ""
                        )

                        clean_text = (
                            normalize_evidence_text(
                                raw_text
                            )
                        )

                    except Exception:

                        warnings.append(
                            f"Unable to extract text "
                            f"from page {page_number}."
                        )

                        clean_text = ""

                    has_text = bool(
                        clean_text
                    )

                    if has_text:

                        section = (
                            f"[Page {page_number}]\n"
                            f"{clean_text}"
                        )

                        separator_length = (
                            2 if extracted_sections else 0
                        )

                        total_characters += (
                            len(section)
                            + separator_length
                        )

                        if (
                            total_characters
                            > MAX_EXTRACTED_CHARACTERS
                        ):

                            raise PDFSizeLimitError(
                                "Extracted PDF text exceeds "
                                "the allowed character limit."
                            )

                        extracted_sections.append(
                            section
                        )

                    pages.append(

                        PDFPageResult(
                            page_number=page_number,
                            text=clean_text,
                            character_count=len(
                                clean_text
                            ),
                            has_text=has_text,
                        )

                    )

        except PDFExtractionError:

            raise

        except Exception:

            raise PDFExtractionError(
                "Unable to read the PDF document."
            ) from None

        pages_with_text = sum(
            page.has_text
            for page in pages
        )

        pages_without_text = (
            total_pages - pages_with_text
        )

        requires_ocr = (
            pages_without_text > 0
        )

        extracted_text = "\n\n".join(
            extracted_sections
        )

        if requires_ocr:

            warnings.append(
                "One or more pages contain no "
                "extractable text. OCR or image "
                "analysis may be required."
            )

        if not extracted_text:

            warnings.append(
                "No usable text was extracted."
            )

        return PDFExtractionResult(
            filename=normalized_filename,
            file_size_bytes=len(file_bytes),
            file_hash=file_hash,
            total_pages=total_pages,
            pages_with_text=pages_with_text,
            pages_without_text=pages_without_text,
            extracted_text=extracted_text,
            character_count=len(extracted_text),
            requires_ocr=requires_ocr,
            pages=pages,
            warnings=warnings,
        )


# ============================================================
# GLOBAL EXTRACTOR
# ============================================================

pdf_extractor = PDFExtractor()


# ============================================================
# PUBLIC EXTRACTION FUNCTION
# ============================================================

def extract_pdf_text(
    file_bytes: bytes,
    filename: str,
) -> PDFExtractionResult:

    return pdf_extractor.extract(
        file_bytes,
        filename,
    )


# ============================================================
# CONVERT PDF INTO EVIDENCE
# ============================================================

def extract_pdf_evidence(
    file_bytes: bytes,
    filename: str,
    evidence_type: EvidenceType = EvidenceType.OTHER,
) -> EvidenceRecord:

    result = extract_pdf_text(
        file_bytes,
        filename,
    )

    if not result.extracted_text:

        raise PDFNoTextError(
            "PDF contains no extractable text. "
            "OCR or image analysis may be required."
        )

    if result.requires_ocr:

        raise PDFNoTextError(
            "PDF contains pages without extractable "
            "text. Complete extraction is required "
            "before creating an evidence record."
        )

    return create_evidence_record(
        evidence_type=evidence_type,
        source_name=result.filename,
        extracted_text=result.extracted_text,
    )
