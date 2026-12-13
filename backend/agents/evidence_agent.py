import hashlib
import re
import unicodedata

from pydantic import ValidationError

from backend.agents.state import (
    AgentState,
    AgentName,
    AgentEvent,
    AgentError,
    CaseStatus,
    EvidenceRecord,
    EvidenceType,
)


# ============================================================
# CONFIGURATION
# ============================================================

MAX_EVIDENCE_ITEMS = 20
MAX_EVIDENCE_TEXT_LENGTH = 50000
MAX_TOTAL_EVIDENCE_LENGTH = 100000
MAX_SOURCE_NAME_LENGTH = 255

SHA256_PATTERN = re.compile(r"^[a-fA-F0-9]{64}$")


# ============================================================
# CUSTOM EXCEPTIONS
# ============================================================

class EvidenceProcessingError(Exception):
    pass


class EvidenceValidationError(EvidenceProcessingError):
    pass


class EvidenceLimitError(EvidenceProcessingError):
    pass


class EvidenceIntegrityError(EvidenceProcessingError):
    pass


class IncompleteEvidenceError(EvidenceProcessingError):
    pass


# ============================================================
# TEXT NORMALIZATION
# ============================================================

def normalize_evidence_text(
    text: str,
) -> str:

    if not isinstance(text, str):

        raise EvidenceValidationError(
            "Evidence text must be a string."
        )

    text = unicodedata.normalize("NFC", text)

    text = text.replace("\r\n", "\n")
    text = text.replace("\r", "\n")
    text = text.replace("\x00", "")

    text = "".join(
        character
        for character in text
        if character in ("\n", "\t")
        or unicodedata.category(character) != "Cc"
    )

    text = re.sub(r"[ \t]+", " ", text)

    text = re.sub(r"\n{3,}", "\n\n", text)

    return text.strip()


# ============================================================
# SOURCE NAME NORMALIZATION
# ============================================================

def normalize_source_name(
    source_name: str,
) -> str:

    if not isinstance(source_name, str):

        raise EvidenceValidationError(
            "Source name must be a string."
        )

    source_name = source_name.replace("\\", "/")

    source_name = source_name.split("/")[-1]

    source_name = normalize_evidence_text(
        source_name
    )

    source_name = source_name.replace("\n", " ")

    if not source_name:

        raise EvidenceValidationError(
            "Source name cannot be empty."
        )

    if len(source_name) > MAX_SOURCE_NAME_LENGTH:

        raise EvidenceValidationError(
            "Source name exceeds the allowed length."
        )

    return source_name


# ============================================================
# EVIDENCE FINGERPRINT
# ============================================================

def generate_evidence_fingerprint(
    text: str,
) -> str:

    normalized_text = normalize_evidence_text(
        text
    )

    normalized_text = re.sub(
        r"\s+",
        " ",
        normalized_text,
    )

    return hashlib.sha256(
        normalized_text.encode("utf-8")
    ).hexdigest()


def generate_exact_text_fingerprint(
    text: str,
) -> str:

    try:

        return hashlib.sha256(
            text.encode("utf-8")
        ).hexdigest()

    except UnicodeEncodeError:

        raise EvidenceIntegrityError(
            "Evidence contains invalid Unicode."
        ) from None


# ============================================================
# DOCUMENT EVIDENCE IDENTIFICATION
# ============================================================

def is_document_evidence(
    record: EvidenceRecord,
) -> bool:

    metadata = record.metadata

    return any(
        value is not None
        for value in (
            metadata.file_hash,
            metadata.original_filename,
            metadata.file_extension,
            metadata.mime_type,
        )
    )


# ============================================================
# DOCUMENT METADATA VALIDATION
# ============================================================

def validate_document_metadata(
    record: EvidenceRecord,
) -> None:

    metadata = record.metadata

    if metadata.extraction_complete is False:

        raise IncompleteEvidenceError(
            "Incomplete document evidence cannot "
            "proceed to analysis."
        )

    if not is_document_evidence(record):

        return

    if metadata.extraction_complete is not True:

        raise IncompleteEvidenceError(
            "Document extraction completeness "
            "has not been established."
        )

    if not metadata.file_hash:

        raise EvidenceIntegrityError(
            "Document fingerprint is missing."
        )

    if not SHA256_PATTERN.fullmatch(
        metadata.file_hash
    ):

        raise EvidenceIntegrityError(
            "Invalid document fingerprint."
        )

    if not metadata.original_filename:

        raise EvidenceIntegrityError(
            "Original document filename is missing."
        )

    if normalize_source_name(
        metadata.original_filename
    ) != normalize_source_name(
        record.source_name
    ):

        raise EvidenceIntegrityError(
            "Document source identity mismatch."
        )

    if metadata.unreadable_sections:

        raise IncompleteEvidenceError(
            "Document contains unreadable sections."
        )


# ============================================================
# EXACT DOCUMENT TEXT VALIDATION
# ============================================================

def validate_document_text(
    text: str,
) -> str:

    if not isinstance(text, str):

        raise EvidenceValidationError(
            "Document text must be a string."
        )

    if not text.strip():

        raise EvidenceValidationError(
            "Document contains no usable text."
        )

    if len(text) > MAX_EVIDENCE_TEXT_LENGTH:

        raise EvidenceLimitError(
            "Document text exceeds the allowed length."
        )

    for character in text:

        category = unicodedata.category(
            character
        )

        if category == "Cs":

            raise EvidenceIntegrityError(
                "Document contains invalid Unicode."
            )

        if (
            category == "Cc"
            and character not in ("\n", "\r", "\t")
        ):

            raise EvidenceIntegrityError(
                "Document contains unsupported "
                "control characters."
            )

    # Preserve the extracted document text exactly.
    # Do not normalize whitespace, line breaks or Unicode.

    return text


# ============================================================
# EVIDENCE RECORD FACTORY
# ============================================================

def create_evidence_record(
    evidence_type: EvidenceType | str,
    source_name: str,
    extracted_text: str,
) -> EvidenceRecord:

    normalized_text = normalize_evidence_text(
        extracted_text
    )

    normalized_name = normalize_source_name(
        source_name
    )

    if not normalized_text:

        raise EvidenceValidationError(
            "Evidence text cannot be empty."
        )

    if len(normalized_text) > MAX_EVIDENCE_TEXT_LENGTH:

        raise EvidenceLimitError(
            "Evidence text exceeds the allowed length."
        )

    try:

        return EvidenceRecord(
            evidence_type=EvidenceType(
                evidence_type
            ),
            source_name=normalized_name,
            extracted_text=normalized_text,
            summary="",
            extracted_facts=[],
            confidence=0.0,
            verified=False,
        )

    except (ValidationError, ValueError, TypeError):

        raise EvidenceValidationError(
            "Invalid evidence record."
        ) from None


# ============================================================
# USER STATEMENT
# ============================================================

def create_user_statement_evidence(
    user_description: str,
) -> EvidenceRecord:

    return create_evidence_record(
        evidence_type=EvidenceType.OTHER,
        source_name="user_statement",
        extracted_text=user_description,
    )


# ============================================================
# VALIDATE EXISTING EVIDENCE
# ============================================================

def validate_existing_evidence(
    records: list[dict],
) -> list[EvidenceRecord]:

    if not isinstance(records, list):

        raise EvidenceValidationError(
            "Evidence must be a list."
        )

    if len(records) > MAX_EVIDENCE_ITEMS:

        raise EvidenceLimitError(
            "Maximum evidence count exceeded."
        )

    validated = []

    evidence_ids = set()

    for record in records:

        try:

            evidence = EvidenceRecord.model_validate(
                record
            )

        except (ValidationError, TypeError):

            raise EvidenceValidationError(
                "Invalid existing evidence."
            ) from None

        if evidence.evidence_id in evidence_ids:

            raise EvidenceValidationError(
                "Duplicate evidence identifier."
            )

        evidence_ids.add(
            evidence.evidence_id
        )

        validate_document_metadata(
            evidence
        )

        if is_document_evidence(evidence):

            validated_text = validate_document_text(
                evidence.extracted_text
            )

            validated_name = evidence.source_name

        else:

            validated_text = normalize_evidence_text(
                evidence.extracted_text
            )

            validated_name = normalize_source_name(
                evidence.source_name
            )

        if not validated_text:

            raise EvidenceValidationError(
                "Evidence contains no usable text."
            )

        # Preserve extraction metadata.
        # Reset untrusted analysis and verification claims.

        evidence = evidence.model_copy(
            deep=True,
            update={
                "source_name": validated_name,
                "extracted_text": validated_text,
                "summary": "",
                "extracted_facts": [],
                "confidence": 0.0,
                "verified": False,
            },
        )

        validated.append(evidence)

    validate_evidence_limits(validated)

    return validated


# ============================================================
# DOCUMENT-AWARE EVIDENCE IDENTITY
# ============================================================

def generate_evidence_identity(
    record: EvidenceRecord,
) -> tuple:

    if is_document_evidence(record):

        validate_document_metadata(record)

        return (
            "document",
            record.evidence_type.value,
            record.source_name,
            record.metadata.file_hash.lower(),
            generate_exact_text_fingerprint(
                record.extracted_text
            ),
        )

    return (
        "text",
        record.evidence_type.value,
        record.source_name,
        generate_evidence_fingerprint(
            record.extracted_text
        ),
    )


# ============================================================
# EVIDENCE DEDUPLICATION
# ============================================================

def deduplicate_evidence(
    records: list[EvidenceRecord],
) -> tuple[list[EvidenceRecord], int]:

    unique_records = []

    fingerprints = set()

    duplicates_removed = 0

    for record in records:

        fingerprint = generate_evidence_identity(
            record
        )

        if fingerprint in fingerprints:

            duplicates_removed += 1

            continue

        fingerprints.add(fingerprint)

        unique_records.append(record)

    return unique_records, duplicates_removed


# ============================================================
# EVIDENCE LIMIT VALIDATION
# ============================================================

def validate_evidence_limits(
    records: list[EvidenceRecord],
) -> None:

    if len(records) > MAX_EVIDENCE_ITEMS:

        raise EvidenceLimitError(
            "Maximum evidence count exceeded."
        )

    total_length = 0

    for record in records:

        text_length = len(
            record.extracted_text
        )

        if text_length > MAX_EVIDENCE_TEXT_LENGTH:

            raise EvidenceLimitError(
                "Individual evidence length exceeded."
            )

        total_length += text_length

    if total_length > MAX_TOTAL_EVIDENCE_LENGTH:

        raise EvidenceLimitError(
            "Total evidence length exceeded."
        )


# ============================================================
# EVIDENCE SUMMARY
# ============================================================

def get_evidence_summary(
    records: list[EvidenceRecord],
) -> dict:

    evidence_types = {}

    for record in records:

        evidence_type = record.evidence_type.value

        evidence_types[evidence_type] = (
            evidence_types.get(
                evidence_type,
                0,
            ) + 1
        )

    return {
        "total_evidence": len(records),

        "evidence_types": evidence_types,

        "total_characters": sum(
            len(record.extracted_text)
            for record in records
        ),

        "verified_evidence": sum(
            record.verified
            for record in records
        ),

        "unverified_evidence": sum(
            not record.verified
            for record in records
        ),
    }


# ============================================================
# CASE STATE PROTECTION
# ============================================================

def has_unresolved_information(
    state: AgentState,
) -> bool:

    return (
        state.get("status")
        == CaseStatus.NEEDS_INFORMATION.value
    )


def create_blocked_evidence_update(
    state: AgentState,
) -> dict:

    event = AgentEvent(
        agent=AgentName.EVIDENCE,
        event_type="evidence_processing_blocked",
        message=(
            "Evidence processing blocked because "
            "the case requires additional information."
        ),
    )

    missing_information = list(
        state.get("missing_information") or []
    )

    if not missing_information:

        missing_information = [
            "Resolve outstanding evidence requirements "
            "before continuing."
        ]

    return {
        "status": CaseStatus.NEEDS_INFORMATION.value,

        "missing_information": missing_information,

        "audit_log": [
            event.model_dump(mode="json")
        ],
    }


# ============================================================
# EVIDENCE AGENT
# ============================================================

class EvidenceAgent:

    def run(
        self,
        state: AgentState,
    ) -> dict:

        if has_unresolved_information(state):

            return create_blocked_evidence_update(
                state
            )

        try:

            user_statement = (
                create_user_statement_evidence(
                    state["user_description"]
                )
            )

            existing_evidence = (
                validate_existing_evidence(
                    state.get("evidence", [])
                )
            )

            records = [
                *existing_evidence,
                user_statement,
            ]

            records, duplicates_removed = (
                deduplicate_evidence(records)
            )

            validate_evidence_limits(records)

            summary = get_evidence_summary(
                records
            )

            event = AgentEvent(
                agent=AgentName.EVIDENCE,
                event_type="evidence_processed",
                message=(
                    f"Processed "
                    f"{summary['total_evidence']} "
                    f"evidence records. "
                    f"Removed {duplicates_removed} "
                    f"duplicate records."
                ),
            )

            return {
                "evidence": [
                    record.model_dump(mode="json")
                    for record in records
                ],

                "status": (
                    CaseStatus.COLLECTING_EVIDENCE.value
                ),

                "missing_information": [],

                "audit_log": [
                    event.model_dump(mode="json")
                ],
            }

        except EvidenceProcessingError as error:

            agent_error = AgentError(
                agent=AgentName.EVIDENCE,
                error_code=type(error).__name__,
                message=str(error),
                recoverable=True,
            )

            event = AgentEvent(
                agent=AgentName.EVIDENCE,
                event_type="evidence_processing_failed",
                message="Evidence requires correction.",
            )

            return {
                "status": (
                    CaseStatus.NEEDS_INFORMATION.value
                ),

                "missing_information": [
                    "Provide valid and complete evidence "
                    "within the supported size limits."
                ],

                "errors": [
                    agent_error.model_dump(mode="json")
                ],

                "audit_log": [
                    event.model_dump(mode="json")
                ],
            }


# ============================================================
# GLOBAL AGENT INSTANCE
# ============================================================

evidence_agent = EvidenceAgent()


# ============================================================
# LANGGRAPH HANDLER
# ============================================================

def run_evidence_agent(
    state: AgentState,
) -> dict:

    return evidence_agent.run(state)