import hashlib

from pathlib import Path

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
)

from backend.core.config import settings

from backend.agents.state import (
    EvidenceRecord,
    EvidenceType,
    AgentState,
    CaseStatus,
    create_initial_state,
)

from backend.agents.evidence_agent import (
    EvidenceProcessingError,
    create_user_statement_evidence,
    normalize_source_name,
    deduplicate_evidence,
    validate_evidence_limits,
    get_evidence_summary,
    MAX_EVIDENCE_ITEMS,
)

from backend.models.document import (
    DocumentStatus,
)

from backend.services.document_validator import (
    DocumentValidationError,
    UnsupportedDocumentError,
    UnsafeDocumentError,
    DocumentSizeLimitError,
    normalize_filename,
)

from backend.services.document_router import (
    route_document,
    DocumentRoutingError,
)


# ============================================================
# INTAKE CONFIGURATION
# ============================================================

MAX_UPLOAD_FILES = 10

MAX_FILE_SIZE_BYTES = (
    settings.max_upload_size_mb * 1024 * 1024
)

MAX_TOTAL_UPLOAD_BYTES = 25 * 1024 * 1024


SUPPORTED_IMAGE_EXTENSIONS = frozenset({
    ".jpg",
    ".jpeg",
    ".png",
    ".webp",
})


SUPPORTED_EXTENSIONS = frozenset({
    ".pdf",
    ".docx",
    ".xlsx",
    ".csv",
    ".txt",
    ".eml",
    ".html",
    ".htm",
    ".json",
    ".xml",
    ".jpg",
    ".jpeg",
    ".png",
    ".webp",
})


DEFAULT_EVIDENCE_TYPES = {
    ".pdf": EvidenceType.OTHER,
    ".docx": EvidenceType.OTHER,
    ".xlsx": EvidenceType.SPREADSHEET,
    ".csv": EvidenceType.SPREADSHEET,
    ".txt": EvidenceType.OTHER,
    ".eml": EvidenceType.EMAIL,
    ".html": EvidenceType.OTHER,
    ".htm": EvidenceType.OTHER,
    ".json": EvidenceType.OTHER,
    ".xml": EvidenceType.OTHER,
    ".jpg": EvidenceType.SCREENSHOT,
    ".jpeg": EvidenceType.SCREENSHOT,
    ".png": EvidenceType.SCREENSHOT,
    ".webp": EvidenceType.SCREENSHOT,
}


# ============================================================
# CUSTOM EXCEPTIONS
# ============================================================

class EvidenceIntakeError(Exception):
    pass


class IntakeValidationError(EvidenceIntakeError):
    pass


class UnsupportedEvidenceError(EvidenceIntakeError):
    pass


class IntakeLimitError(EvidenceIntakeError):
    pass


class IntakeAuthorizationError(EvidenceIntakeError):
    pass


class IntakeDocumentError(EvidenceIntakeError):

    def __init__(
        self,
        error_code: str,
        message: str,
        recoverable: bool = True,
    ):

        super().__init__(message)

        self.error_code = error_code

        self.recoverable = recoverable


# ============================================================
# UPLOADED EVIDENCE MODEL
# ============================================================

class UploadedEvidence(BaseModel):

    model_config = ConfigDict(
        extra="forbid",
        frozen=True,
    )

    filename: str = Field(
        min_length=1,
        max_length=255,
    )

    file_bytes: bytes = Field(
        exclude=True,
        repr=False,
    )

    evidence_type: EvidenceType | None = None

    allow_ai_vision: bool = Field(
        default=False,
        strict=True,
    )


# ============================================================
# INTAKE FAILURE MODEL
# ============================================================

class IntakeFailure(BaseModel):

    filename: str

    error_code: str

    message: str

    recoverable: bool = True


# ============================================================
# INTAKE RESULT MODEL
# ============================================================

class EvidenceIntakeResult(BaseModel):

    case_id: str

    evidence: list[EvidenceRecord] = Field(
        default_factory=list,
    )

    failures: list[IntakeFailure] = Field(
        default_factory=list,
    )

    total_uploads: int = 0

    successful_uploads: int = 0

    failed_uploads: int = 0

    duplicate_uploads: int = 0

    duplicates_removed: int = 0

    evidence_summary: dict = Field(
        default_factory=dict,
    )

    ready_for_analysis: bool = False

    raw_files_persisted_by_intake: bool = False


# ============================================================
# FILE FINGERPRINT
# ============================================================

def generate_file_fingerprint(
    file_bytes: bytes,
) -> str:

    return hashlib.sha256(
        file_bytes
    ).hexdigest()


# ============================================================
# EVIDENCE TYPE RESOLUTION
# ============================================================

def resolve_evidence_type(
    upload: UploadedEvidence,
    extension: str,
) -> EvidenceType:

    if upload.evidence_type is not None:

        return upload.evidence_type

    return DEFAULT_EVIDENCE_TYPES.get(
        extension,
        EvidenceType.OTHER,
    )


# ============================================================
# VALIDATE INDIVIDUAL UPLOAD
# ============================================================

def validate_upload(
    upload: UploadedEvidence,
) -> tuple[str, str]:

    if not isinstance(
        upload,
        UploadedEvidence,
    ):

        raise IntakeValidationError(
            "Invalid uploaded evidence object."
        )

    try:

        filename = normalize_filename(
            upload.filename
        )

        filename = normalize_source_name(
            filename
        )

    except (
        DocumentValidationError,
        EvidenceProcessingError,
    ):

        raise IntakeValidationError(
            "Invalid evidence filename."
        ) from None

    extension = Path(
        filename
    ).suffix.lower()

    if extension not in SUPPORTED_EXTENSIONS:

        raise UnsupportedEvidenceError(
            "Unsupported evidence file format."
        )

    if not upload.file_bytes:

        raise IntakeValidationError(
            "The uploaded file is empty."
        )

    if len(upload.file_bytes) > MAX_FILE_SIZE_BYTES:

        raise IntakeLimitError(
            "The uploaded file exceeds "
            "the permitted size limit."
        )

    return filename, extension


# ============================================================
# VALIDATE BATCH LIMITS
# ============================================================

def validate_batch(
    uploads: list[UploadedEvidence],
) -> None:

    if not isinstance(uploads, list):

        raise IntakeValidationError(
            "Uploads must be provided as a list."
        )

    if len(uploads) > MAX_UPLOAD_FILES:

        raise IntakeLimitError(
            f"A maximum of {MAX_UPLOAD_FILES} "
            "files is allowed per intake."
        )

    if len(uploads) + 1 > MAX_EVIDENCE_ITEMS:

        raise IntakeLimitError(
            "Evidence item limit exceeded."
        )

    if any(
        not isinstance(upload, UploadedEvidence)
        for upload in uploads
    ):

        raise IntakeValidationError(
            "Invalid uploaded evidence object."
        )

    total_bytes = sum(
        len(upload.file_bytes)
        for upload in uploads
    )

    if total_bytes > MAX_TOTAL_UPLOAD_BYTES:

        raise IntakeLimitError(
            "Combined upload size exceeds 25 MB."
        )


# ============================================================
# AI VISION AUTHORIZATION
# ============================================================

def validate_vision_authorization(
    upload: UploadedEvidence,
    extension: str,
) -> None:

    if extension not in SUPPORTED_IMAGE_EXTENSIONS:

        return

    if upload.allow_ai_vision is not True:

        raise IntakeAuthorizationError(
            "Explicit AI vision authorization "
            "is required before processing images."
        )


# ============================================================
# DOCUMENT ERROR CONVERSION
# ============================================================

def create_document_error(document):

    if document.status == DocumentStatus.REQUIRES_OCR:

        return IntakeDocumentError(
            error_code="DOCUMENT_REQUIRES_OCR",
            message=(
                "The document contains unreadable pages "
                "and requires OCR processing."
            ),
            recoverable=True,
        )

    if document.status == DocumentStatus.UNSUPPORTED:

        return IntakeDocumentError(
            error_code="UNSUPPORTED_DOCUMENT_FORMAT",
            message=(
                "This document format is not supported."
            ),
            recoverable=False,
        )

    if document.truncated:

        return IntakeDocumentError(
            error_code="DOCUMENT_TRUNCATED",
            message=(
                "The document exceeds extraction limits. "
                "Provide a smaller document."
            ),
            recoverable=True,
        )

    if document.status == DocumentStatus.PARTIAL:

        return IntakeDocumentError(
            error_code="DOCUMENT_INCOMPLETE",
            message=(
                "The document could not be extracted "
                "completely. Provide a clearer or "
                "simpler version."
            ),
            recoverable=True,
        )

    if document.failure is not None:

        return IntakeDocumentError(
            error_code=document.failure.error_code,
            message=(
                "Document processing failed. "
                "Check the file or try again later."
            ),
            recoverable=document.failure.recoverable,
        )

    return IntakeDocumentError(
        error_code="DOCUMENT_NOT_ELIGIBLE",
        message=(
            "The document is not eligible for analysis."
        ),
        recoverable=True,
    )


# ============================================================
# UNIFIED DOCUMENT EXTRACTION
# ============================================================

def extract_uploaded_document(
    upload: UploadedEvidence,
) -> EvidenceRecord:

    filename, extension = validate_upload(
        upload
    )

    validate_vision_authorization(
        upload,
        extension,
    )

    evidence_type = resolve_evidence_type(
        upload,
        extension,
    )

    try:

        document = route_document(
            filename=filename,
            file_bytes=upload.file_bytes,
            allow_ai_vision=(
                upload.allow_ai_vision is True
                and extension in (SUPPORTED_IMAGE_EXTENSIONS | {".pdf"})
            ),
        )

    except UnsupportedDocumentError:

        raise UnsupportedEvidenceError(
            "Unsupported evidence file format."
        ) from None

    except DocumentSizeLimitError:

        raise IntakeLimitError(
            "The uploaded document exceeds "
            "the permitted size limit."
        ) from None

    except UnsafeDocumentError:

        raise IntakeDocumentError(
            error_code="UNSAFE_DOCUMENT",
            message=(
                "The document failed mandatory "
                "security validation."
            ),
            recoverable=False,
        ) from None

    except DocumentValidationError:

        raise IntakeValidationError(
            "The uploaded document failed validation."
        ) from None

    except DocumentRoutingError:

        raise IntakeDocumentError(
            error_code="DOCUMENT_ROUTING_FAILED",
            message=(
                "The document could not be routed "
                "to an extraction service."
            ),
            recoverable=True,
        ) from None

    if not document.ready_for_analysis:

        raise create_document_error(
            document
        )

    evidence = document.to_evidence_record(
        evidence_type=evidence_type,
    )

    if evidence.metadata.extraction_complete is not True:

        raise IntakeDocumentError(
            error_code="INCOMPLETE_EVIDENCE_METADATA",
            message=(
                "Evidence extraction could not "
                "be confirmed as complete."
            ),
            recoverable=False,
        )

    expected_hash = generate_file_fingerprint(
        upload.file_bytes
    )

    if evidence.metadata.file_hash != expected_hash:

        raise IntakeDocumentError(
            error_code="EVIDENCE_INTEGRITY_FAILED",
            message=(
                "Evidence identity verification failed."
            ),
            recoverable=False,
        )

    evidence.verified = False

    return evidence


# ============================================================
# TEXT EXTRACTION COMPATIBILITY FUNCTION
# ============================================================

def extract_text_evidence(
    file_bytes: bytes,
    filename: str,
    evidence_type: EvidenceType = EvidenceType.OTHER,
) -> EvidenceRecord:

    if Path(filename).suffix.lower() != ".txt":

        raise UnsupportedEvidenceError(
            "Text extraction requires a TXT document."
        )

    upload = UploadedEvidence(
        filename=filename,
        file_bytes=file_bytes,
        evidence_type=evidence_type,
    )

    return extract_uploaded_document(
        upload
    )


# ============================================================
# DUPLICATE UPLOAD IDENTIFICATION
# ============================================================

def generate_upload_identity(
    upload: UploadedEvidence,
    extension: str,
) -> tuple[str, str]:

    normalized_extension = {
        ".jpeg": ".jpg",
        ".htm": ".html",
    }.get(
        extension,
        extension,
    )

    return (
        generate_file_fingerprint(
            upload.file_bytes
        ),
        normalized_extension,
    )


# ============================================================
# SAFE FAILURE CONVERSION
# ============================================================

def create_intake_failure(
    filename: str,
    error: Exception,
) -> IntakeFailure:

    if isinstance(
        error,
        IntakeDocumentError,
    ):

        return IntakeFailure(
            filename=filename,
            error_code=error.error_code,
            message=str(error),
            recoverable=error.recoverable,
        )

    if isinstance(
        error,
        IntakeAuthorizationError,
    ):

        return IntakeFailure(
            filename=filename,
            error_code="AI_VISION_NOT_AUTHORIZED",
            message=(
                "AI vision processing requires "
                "explicit authorization."
            ),
            recoverable=True,
        )

    if isinstance(
        error,
        UnsupportedEvidenceError,
    ):

        return IntakeFailure(
            filename=filename,
            error_code=type(error).__name__,
            message=(
                "This evidence file format "
                "is not supported."
            ),
            recoverable=False,
        )

    if isinstance(
        error,
        IntakeLimitError,
    ):

        return IntakeFailure(
            filename=filename,
            error_code=type(error).__name__,
            message=(
                "The evidence exceeds permitted "
                "resource limits."
            ),
            recoverable=True,
        )

    if isinstance(
        error,
        IntakeValidationError,
    ):

        return IntakeFailure(
            filename=filename,
            error_code=type(error).__name__,
            message=(
                "The evidence file failed validation."
            ),
            recoverable=True,
        )

    if isinstance(
        error,
        EvidenceProcessingError,
    ):

        return IntakeFailure(
            filename=filename,
            error_code=type(error).__name__,
            message=(
                "The evidence could not be accepted "
                "within the permitted evidence limits."
            ),
            recoverable=True,
        )

    return IntakeFailure(
        filename=filename,
        error_code="EVIDENCE_PROCESSING_FAILED",
        message=(
            "The evidence could not be processed. "
            "Check the document and try again."
        ),
        recoverable=True,
    )


# ============================================================
# UNIFIED EVIDENCE INTAKE ENGINE
# ============================================================

class EvidenceIntakeEngine:

    # --------------------------------------------------------
    # PROCESS SINGLE UPLOAD
    # --------------------------------------------------------

    def process_upload(
        self,
        upload: UploadedEvidence,
    ) -> EvidenceRecord:

        return extract_uploaded_document(
            upload
        )

    # --------------------------------------------------------
    # PROCESS COMPLETE CASE EVIDENCE
    # --------------------------------------------------------

    def intake(
        self,
        user_description: str,
        uploads: list[UploadedEvidence] | None = None,
        case_id: str | None = None,
        *,
        preferred_response_language: str | None = None,
        consumer_country_code: str | None = None,
        locale: str | None = None,
        user_timezone: str | None = None,
    ) -> EvidenceIntakeResult:

        uploads = (
            []
            if uploads is None
            else uploads
        )

        validate_batch(uploads)

        initial_state = create_initial_state(
            user_description=user_description,
            case_id=case_id,
            preferred_response_language=(
                preferred_response_language
            ),
            consumer_country_code=consumer_country_code,
            locale=locale,
            user_timezone=user_timezone,
        )

        statement = create_user_statement_evidence(
            initial_state["user_description"]
        )

        records = [statement]

        failures = []

        seen_files = set()

        successful_uploads = 0

        duplicate_uploads = 0

        for upload in uploads:

            safe_filename = "invalid_upload"

            try:

                safe_filename, extension = (
                    validate_upload(upload)
                )

                validate_vision_authorization(
                    upload,
                    extension,
                )

                identity = generate_upload_identity(
                    upload,
                    extension,
                )

                if identity in seen_files:

                    duplicate_uploads += 1

                    continue

                evidence = self.process_upload(
                    upload
                )

                candidate_records = [
                    *records,
                    evidence,
                ]

                candidate_records, _ = (
                    deduplicate_evidence(
                        candidate_records
                    )
                )

                validate_evidence_limits(
                    candidate_records
                )

                records.append(
                    evidence
                )

                seen_files.add(
                    identity
                )

                successful_uploads += 1

            except (
                EvidenceIntakeError,
                EvidenceProcessingError,
                DocumentValidationError,
                DocumentRoutingError,
            ) as error:

                failures.append(
                    create_intake_failure(
                        safe_filename,
                        error,
                    )
                )

            except Exception as error:

                failures.append(
                    create_intake_failure(
                        safe_filename,
                        error,
                    )
                )

        records, duplicates_removed = (
            deduplicate_evidence(
                records
            )
        )

        validate_evidence_limits(
            records
        )

        ready_for_analysis = (
            len(records) > 0
            and len(failures) == 0
        )

        return EvidenceIntakeResult(
            case_id=initial_state["case_id"],
            evidence=records,
            failures=failures,
            total_uploads=len(uploads),
            successful_uploads=successful_uploads,
            failed_uploads=len(failures),
            duplicate_uploads=duplicate_uploads,
            duplicates_removed=duplicates_removed,
            evidence_summary=get_evidence_summary(
                records
            ),
            ready_for_analysis=ready_for_analysis,
            raw_files_persisted_by_intake=False,
        )

    # --------------------------------------------------------
    # PREPARE LANGGRAPH CASE STATE
    # --------------------------------------------------------

    def prepare_case_state(
        self,
        user_description: str,
        uploads: list[UploadedEvidence] | None = None,
        case_id: str | None = None,
        *,
        preferred_response_language: str | None = None,
        consumer_country_code: str | None = None,
        locale: str | None = None,
        user_timezone: str | None = None,
    ) -> tuple[AgentState, EvidenceIntakeResult]:

        result = self.intake(
            user_description=user_description,
            uploads=uploads,
            case_id=case_id,
            preferred_response_language=(
                preferred_response_language
            ),
            consumer_country_code=consumer_country_code,
            locale=locale,
            user_timezone=user_timezone,
        )

        state = create_initial_state(
            user_description=user_description,
            case_id=result.case_id,
            preferred_response_language=(
                preferred_response_language
            ),
            consumer_country_code=consumer_country_code,
            locale=locale,
            user_timezone=user_timezone,
        )

        state["evidence"] = [
            evidence.model_dump(mode="json")
            for evidence in result.evidence
        ]

        if not result.ready_for_analysis:

            state["status"] = (
                CaseStatus.NEEDS_INFORMATION.value
            )

            state["next_agent"] = None

            state["missing_information"] = [
                (
                    f"Unable to process evidence: "
                    f"{failure.filename}. "
                    f"{failure.message}"
                )
                for failure in result.failures
            ]

        return state, result


# ============================================================
# GLOBAL EVIDENCE INTAKE ENGINE
# ============================================================

evidence_intake_engine = EvidenceIntakeEngine()


# ============================================================
# PUBLIC INTAKE FUNCTION
# ============================================================

def process_case_evidence(
    user_description: str,
    uploads: list[UploadedEvidence] | None = None,
    case_id: str | None = None,
    *,
    preferred_response_language: str | None = None,
    consumer_country_code: str | None = None,
    locale: str | None = None,
    user_timezone: str | None = None,
) -> EvidenceIntakeResult:

    return evidence_intake_engine.intake(
        user_description=user_description,
        uploads=uploads,
        case_id=case_id,
        preferred_response_language=(
            preferred_response_language
        ),
        consumer_country_code=consumer_country_code,
        locale=locale,
        user_timezone=user_timezone,
    )


# ============================================================
# PUBLIC CASE PREPARATION FUNCTION
# ============================================================

def prepare_case_with_evidence(
    user_description: str,
    uploads: list[UploadedEvidence] | None = None,
    case_id: str | None = None,
    *,
    preferred_response_language: str | None = None,
    consumer_country_code: str | None = None,
    locale: str | None = None,
    user_timezone: str | None = None,
) -> tuple[AgentState, EvidenceIntakeResult]:

    return evidence_intake_engine.prepare_case_state(
        user_description=user_description,
        uploads=uploads,
        case_id=case_id,
        preferred_response_language=(
            preferred_response_language
        ),
        consumer_country_code=consumer_country_code,
        locale=locale,
        user_timezone=user_timezone,
    )


# ============================================================
# INTAKE CAPABILITIES
# ============================================================

def get_evidence_intake_capabilities() -> dict:

    return {
        "supported_extensions": sorted(
            SUPPORTED_EXTENSIONS
        ),
        "supported_extension_count": len(
            SUPPORTED_EXTENSIONS
        ),
        "maximum_upload_files": MAX_UPLOAD_FILES,
        "maximum_file_size_bytes": MAX_FILE_SIZE_BYTES,
        "maximum_total_upload_bytes": (
            MAX_TOTAL_UPLOAD_BYTES
        ),
        "universal_document_routing": True,
        "mandatory_document_validation": True,
        "ai_vision_requires_authorization": True,
        "incomplete_evidence_rejection": True,
        "document_identity_verification": True,
        "duplicate_upload_detection": True,
        "international_context_support": True,
        "multilingual_text_preservation": True,
        "raw_file_persistence": False,
        "automatic_document_authentication": False,
        "scanned_pdf_ocr": True,
        "scanned_pdf_ai_vision": True,
        "pdf_vision_requires_authorization": True,
    }