from __future__ import annotations

import json
import time
import unicodedata

from dataclasses import dataclass, field
from decimal import Decimal
from typing import Any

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
    UnsupportedDocumentError,
    validate_document,
    decode_document_text,
)

from backend.services.json_security import (
    JSONSecurityReport,
    JSONSecurityError,
    JSONResourceLimitError as SecurityResourceLimitError,
    JSONDuplicateKeyError as SecurityDuplicateKeyError,
    JSONNumberSecurityError as SecurityNumberError,
    JSONUnicodeSecurityError as SecurityUnicodeError,
    JSONStructureError as SecurityStructureError,
    validate_json_security,
)


# ============================================================
# RESOURCE LIMITS
# ============================================================

MAX_JSON_DEPTH = 64
MAX_JSON_NODES = 20000
MAX_OBJECT_KEYS = 5000
MAX_ARRAY_ITEMS = 10000

MAX_KEY_CHARACTERS = 1000
MAX_STRING_CHARACTERS = 50000
MAX_NUMBER_CHARACTERS = 256
MAX_SOURCE_PATH_CHARACTERS = 2000

MAX_EXTRACTED_CHARACTERS = 50000
MAX_CONTENT_BLOCKS = 500
MAX_WARNINGS = 100


# ============================================================
# EXCEPTIONS
# ============================================================

class JSONExtractionError(Exception):
    pass


class JSONContentError(JSONExtractionError):
    pass


class JSONStructureError(JSONExtractionError):
    pass


class JSONResourceLimitError(JSONExtractionError):
    pass


class JSONDuplicateKeyError(JSONStructureError):
    pass


class JSONNumberError(JSONStructureError):
    pass


class JSONSecurityIntegrationError(JSONExtractionError):
    pass


# ============================================================
# TEXT UTILITIES
# ============================================================

def contains_unsafe_controls(value: str) -> bool:

    return any(
        unicodedata.category(character) == "Cc"
        and character not in "\n\r\t"
        for character in value
    )


def contains_invalid_unicode(value: str) -> bool:

    return any(
        unicodedata.category(character) == "Cs"
        for character in value
    )


def contains_invisible_characters(value: str) -> bool:

    return any(
        unicodedata.category(character) == "Cf"
        for character in value
    )


def normalize_json_text(value: str) -> str:

    return unicodedata.normalize(
        "NFC",
        value,
    )


def escape_json_pointer(value: str) -> str:

    return (
        value
        .replace("~", "~0")
        .replace("/", "~1")
    )


def create_source_path(
    parent: str,
    component: str,
) -> str:

    path = (
        parent
        + "/"
        + escape_json_pointer(component)
    )

    if len(path) > MAX_SOURCE_PATH_CHARACTERS:

        raise JSONResourceLimitError(
            "JSON source path exceeds the supported limit."
        )

    return path


# ============================================================
# EXACT NUMBER REPRESENTATION
# ============================================================

@dataclass(frozen=True)
class JSONNumber:

    raw_value: str


def parse_json_number(value: str) -> JSONNumber:

    if len(value) > MAX_NUMBER_CHARACTERS:

        raise JSONResourceLimitError(
            "JSON number exceeds the supported length."
        )

    try:

        number = Decimal(value)

    except Exception as exc:

        raise JSONNumberError(
            "Invalid JSON numeric value."
        ) from exc

    if not number.is_finite():

        raise JSONNumberError(
            "Non-finite JSON numbers are not supported."
        )

    return JSONNumber(
        raw_value=value,
    )


def reject_nonfinite_number(value: str):

    raise JSONNumberError(
        "Non-standard JSON numeric constants are prohibited."
    )


# ============================================================
# DUPLICATE KEY PROTECTION
# ============================================================

def validate_object_pairs(
    pairs: list[tuple[str, Any]],
) -> dict[str, Any]:

    if len(pairs) > MAX_OBJECT_KEYS:

        raise JSONResourceLimitError(
            "JSON object contains too many keys."
        )

    result = {}

    normalized_keys = set()

    for key, value in pairs:

        if len(key) > MAX_KEY_CHARACTERS:

            raise JSONResourceLimitError(
                "JSON key exceeds the supported length."
            )

        if contains_invalid_unicode(key):

            raise JSONStructureError(
                "JSON key contains invalid Unicode."
            )

        if contains_unsafe_controls(key):

            raise JSONStructureError(
                "JSON key contains unsafe control characters."
            )

        if key in result:

            raise JSONDuplicateKeyError(
                "Duplicate JSON object key detected."
            )

        normalized_key = normalize_json_text(key)

        if normalized_key in normalized_keys:

            raise JSONDuplicateKeyError(
                "Unicode-equivalent JSON keys detected."
            )

        normalized_keys.add(normalized_key)

        result[key] = value

    return result


# ============================================================
# PRE-PARSING RESOURCE VALIDATION
# ============================================================

def validate_json_structure(text: str) -> None:

    stack = []

    inside_string = False

    escaped = False

    string_characters = 0

    for character in text:

        if inside_string:

            if escaped:

                escaped = False

                string_characters += 1

            elif character == "\\":

                escaped = True

                string_characters += 1

            elif character == '"':

                inside_string = False

                string_characters = 0

            else:

                string_characters += 1

            if string_characters > MAX_STRING_CHARACTERS * 12:

                raise JSONResourceLimitError(
                    "Encoded JSON string exceeds the supported limit."
                )

            continue

        if character == '"':

            inside_string = True

            string_characters = 0

        elif character in "{[":

            stack.append(character)

            if len(stack) > MAX_JSON_DEPTH:

                raise JSONResourceLimitError(
                    "JSON nesting depth exceeds the supported limit."
                )

        elif character in "}]":

            if not stack:

                raise JSONStructureError(
                    "Unexpected JSON closing delimiter."
                )

            opening = stack.pop()

            if (
                opening == "{"
                and character != "}"
            ) or (
                opening == "["
                and character != "]"
            ):

                raise JSONStructureError(
                    "Mismatched JSON delimiters."
                )

    if inside_string or escaped:

        raise JSONStructureError(
            "Unterminated JSON string."
        )

    if stack:

        raise JSONStructureError(
            "Unclosed JSON structure."
        )


# ============================================================
# STRICT JSON PARSING
# ============================================================

def parse_json_document(text: str) -> Any:

    validate_json_structure(text)

    try:

        return json.loads(
            text,
            object_pairs_hook=validate_object_pairs,
            parse_int=parse_json_number,
            parse_float=parse_json_number,
            parse_constant=reject_nonfinite_number,
            strict=True,
        )

    except JSONExtractionError:

        raise

    except json.JSONDecodeError as exc:

        raise JSONStructureError(
            f"Malformed JSON at line {exc.lineno}, "
            f"column {exc.colno}."
        ) from exc

    except (RecursionError, MemoryError) as exc:

        raise JSONResourceLimitError(
            "JSON parsing exceeded available resources."
        ) from exc

    except ValueError as exc:

        raise JSONStructureError(
            "Invalid JSON document."
        ) from exc


# ============================================================
# EXACT JSON SERIALIZATION
# ============================================================

def serialize_json_value(value: Any) -> str:

    if isinstance(value, JSONNumber):

        return value.raw_value

    if value is None:

        return "null"

    if isinstance(value, bool):

        return "true" if value else "false"

    if isinstance(value, str):

        return json.dumps(
            value,
            ensure_ascii=False,
        )

    if isinstance(value, dict) and not value:

        return "{}"

    if isinstance(value, list) and not value:

        return "[]"

    raise JSONContentError(
        "Unsupported JSON leaf value."
    )


# ============================================================
# EXTRACTION CONTEXT
# ============================================================

@dataclass
class JSONExtractionContext:

    blocks: list[DocumentBlock] = field(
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

    processed_nodes: int = 0

    truncated: bool = False

    incomplete: bool = False

    def add_warning(
        self,
        code: str,
        message: str,
        source_path: str = "",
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
                    section_name="json",
                    source_path=source_path or None,
                ),
            )
        )

    def mark_truncated(self) -> None:

        self.truncated = True

        self.incomplete = True

        self.add_warning(
            "JSON_EXTRACTION_LIMIT_REACHED",
            "JSON extraction exceeded the output limits.",
        )

    def add_block(
        self,
        text: str,
        source_path: str,
    ) -> None:

        if self.truncated:

            return

        if len(self.blocks) >= MAX_CONTENT_BLOCKS:

            self.mark_truncated()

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

            self.mark_truncated()

            return

        if len(text) > remaining:

            text = text[:remaining]

            self.mark_truncated()

        if not text:

            return

        self.blocks.append(
            DocumentBlock(
                content_type=ContentType.STRUCTURED_DATA,
                text=text,
                source=SourceLocation(
                    section_name="json",
                    source_path=source_path or None,
                ),
                extraction_method=(
                    ExtractionMethod.DOCUMENT_PARSER
                ),
            )
        )

        self.text_parts.append(text)

        self.character_count += (
            len(text)
            + separator_length
        )

    @property
    def extracted_text(self) -> str:

        return "\n\n".join(
            self.text_parts
        )


# ============================================================
# MANDATORY SECURITY REPORT VERIFICATION
# ============================================================

def verify_json_security_report(
    report: JSONSecurityReport,
    validation: DocumentValidationResult,
    encoding: str,
) -> None:

    if not isinstance(
        report,
        JSONSecurityReport,
    ):

        raise JSONSecurityIntegrationError(
            "Invalid JSON security report."
        )

    if report.security_passed is not True:

        raise JSONSecurityIntegrationError(
            "JSON security validation did not pass."
        )

    if report.file_hash != validation.file_hash:

        raise JSONSecurityIntegrationError(
            "JSON security fingerprint mismatch."
        )

    if report.filename != validation.filename:

        raise JSONSecurityIntegrationError(
            "JSON security filename mismatch."
        )

    if (
        report.file_size_bytes
        != validation.file_size_bytes
    ):

        raise JSONSecurityIntegrationError(
            "JSON security file size mismatch."
        )

    if report.detected_encoding != encoding:

        raise JSONSecurityIntegrationError(
            "JSON security encoding mismatch."
        )

    if report.root_type not in {
        "object",
        "array",
        "string",
        "number",
        "boolean",
        "null",
    }:

        raise JSONSecurityIntegrationError(
            "Invalid JSON security root type."
        )

    if report.total_nodes < 1:

        raise JSONSecurityIntegrationError(
            "Invalid JSON security node count."
        )

    if report.total_nodes > MAX_JSON_NODES:

        raise JSONResourceLimitError(
            "JSON security node limit exceeded."
        )

    if report.maximum_depth > MAX_JSON_DEPTH:

        raise JSONResourceLimitError(
            "JSON security nesting limit exceeded."
        )

    if report.maximum_object_keys > MAX_OBJECT_KEYS:

        raise JSONResourceLimitError(
            "JSON security object limit exceeded."
        )

    if report.maximum_array_items > MAX_ARRAY_ITEMS:

        raise JSONResourceLimitError(
            "JSON security array limit exceeded."
        )

    if report.total_keys < 0:

        raise JSONSecurityIntegrationError(
            "Invalid JSON security key count."
        )

    if report.total_strings < report.total_keys:

        raise JSONSecurityIntegrationError(
            "Inconsistent JSON security string count."
        )

    counters = (
        report.maximum_depth,
        report.total_objects,
        report.total_arrays,
        report.total_keys,
        report.total_strings,
        report.total_numbers,
        report.total_booleans,
        report.total_nulls,
        report.total_string_characters,
        report.total_number_characters,
        report.maximum_object_keys,
        report.maximum_array_items,
    )

    if any(
        type(counter) is not int
        or counter < 0
        for counter in counters
    ):

        raise JSONSecurityIntegrationError(
            "Invalid JSON security counters."
        )

    expected_nodes = (
        report.total_objects
        + report.total_arrays
        + report.total_strings
        - report.total_keys
        + report.total_numbers
        + report.total_booleans
        + report.total_nulls
    )

    if expected_nodes != report.total_nodes:

        raise JSONSecurityIntegrationError(
            "Inconsistent JSON security node totals."
        )


# ============================================================
# SECURITY WARNING PROPAGATION
# ============================================================

def apply_json_security_report(
    report: JSONSecurityReport,
    context: JSONExtractionContext,
) -> None:

    informational_warnings = {
        "JSON_AUTHENTICITY_NOT_VERIFIED",
    }

    for warning in report.warnings:

        context.add_warning(
            code=warning.code,
            message=warning.message,
            source_path=warning.source_path,
            incomplete=(
                warning.code
                not in informational_warnings
            ),
        )

    if report.invisible_characters_detected:

        context.add_warning(
            "JSON_INVISIBLE_TEXT_CHARACTERS",
            "JSON contains invisible Unicode formatting characters.",
        )

    if report.unsafe_controls_detected:

        context.add_warning(
            "JSON_UNSAFE_TEXT_CONTROLS",
            "JSON contains unsafe text control characters.",
        )


# ============================================================
# SECURITY VALIDATION GATE
# ============================================================

def enforce_json_security(
    filename: str,
    file_bytes: bytes,
    validation: DocumentValidationResult,
    encoding: str,
    context: JSONExtractionContext,
) -> JSONSecurityReport:

    try:

        report = validate_json_security(
            filename,
            file_bytes,
        )

    except SecurityDuplicateKeyError as exc:

        raise JSONDuplicateKeyError(
            "JSON security detected duplicate object keys."
        ) from exc

    except SecurityResourceLimitError as exc:

        raise JSONResourceLimitError(
            "JSON security resource limits exceeded."
        ) from exc

    except SecurityNumberError as exc:

        # Preserve the previous extraction error contract
        # for malformed numeric syntax.
        #
        # Valid JSON syntax containing non-finite constants
        # or excessive exponents remains a numeric failure.

        message = str(exc)

        if message == "Invalid JSON numeric representation.":

            raise JSONStructureError(
                "Malformed JSON numeric syntax."
            ) from exc

        raise JSONNumberError(
            "JSON security detected an unsafe numeric value."
        ) from exc

    except SecurityUnicodeError as exc:

        raise JSONStructureError(
            "JSON security detected invalid Unicode."
        ) from exc

    except SecurityStructureError as exc:

        raise JSONStructureError(
            "JSON security detected malformed content."
        ) from exc

    except JSONSecurityError as exc:

        raise JSONSecurityIntegrationError(
            "JSON security validation failed."
        ) from exc

    verify_json_security_report(
        report,
        validation,
        encoding,
    )

    apply_json_security_report(
        report,
        context,
    )

    return report


# ============================================================
# STRING VALIDATION
# ============================================================

def inspect_json_string(
    value: str,
    source_path: str,
    context: JSONExtractionContext,
) -> None:

    if len(value) > MAX_STRING_CHARACTERS:

        raise JSONResourceLimitError(
            "Decoded JSON string exceeds the supported limit."
        )

    if contains_invalid_unicode(value):

        raise JSONStructureError(
            "JSON contains an invalid Unicode surrogate."
        )

    if contains_unsafe_controls(value):

        context.add_warning(
            "JSON_UNSAFE_TEXT_CONTROLS",
            "JSON text contains unsafe control characters.",
            source_path,
        )

    if contains_invisible_characters(value):

        context.add_warning(
            "JSON_INVISIBLE_TEXT_CHARACTERS",
            "JSON contains invisible Unicode formatting characters.",
            source_path,
        )


# ============================================================
# ITERATIVE JSON TREE INSPECTION
# ============================================================

def inspect_json_tree(
    root: Any,
    context: JSONExtractionContext,
) -> None:

    stack = [
        (root, "", 0),
    ]

    while stack:

        value, path, depth = stack.pop()

        context.processed_nodes += 1

        if context.processed_nodes > MAX_JSON_NODES:

            raise JSONResourceLimitError(
                "JSON document contains too many nodes."
            )

        if depth > MAX_JSON_DEPTH:

            raise JSONResourceLimitError(
                "JSON tree exceeds the supported depth."
            )

        if isinstance(value, dict):

            if len(value) > MAX_OBJECT_KEYS:

                raise JSONResourceLimitError(
                    "JSON object contains too many keys."
                )

            if not value:

                add_json_leaf(
                    value,
                    path,
                    context,
                )

                continue

            children = []

            for key, child in value.items():

                child_path = create_source_path(
                    path,
                    key,
                )

                inspect_json_string(
                    key,
                    child_path,
                    context,
                )

                children.append(
                    (
                        child,
                        child_path,
                        depth + 1,
                    )
                )

            stack.extend(
                reversed(children)
            )

        elif isinstance(value, list):

            if len(value) > MAX_ARRAY_ITEMS:

                raise JSONResourceLimitError(
                    "JSON array contains too many items."
                )

            if not value:

                add_json_leaf(
                    value,
                    path,
                    context,
                )

                continue

            for index in range(
                len(value) - 1,
                -1,
                -1,
            ):

                child_path = create_source_path(
                    path,
                    str(index),
                )

                stack.append(
                    (
                        value[index],
                        child_path,
                        depth + 1,
                    )
                )

        else:

            if isinstance(value, str):

                inspect_json_string(
                    value,
                    path,
                    context,
                )

            add_json_leaf(
                value,
                path,
                context,
            )


# ============================================================
# LEAF EXTRACTION
# ============================================================

def add_json_leaf(
    value: Any,
    source_path: str,
    context: JSONExtractionContext,
) -> None:

    serialized_value = serialize_json_value(
        value
    )

    serialized_path = json.dumps(
        source_path,
        ensure_ascii=False,
    )

    text = (
        '{"path":'
        + serialized_path
        + ',"value":'
        + serialized_value
        + "}"
    )

    context.add_block(
        text,
        source_path,
    )


# ============================================================
# PARSED DOCUMENT INTEGRITY VERIFICATION
# ============================================================

def get_json_root_type(
    value: Any,
) -> str:

    if isinstance(value, dict):

        return "object"

    if isinstance(value, list):

        return "array"

    if isinstance(value, str):

        return "string"

    if isinstance(value, JSONNumber):

        return "number"

    if isinstance(value, bool):

        return "boolean"

    if value is None:

        return "null"

    raise JSONSecurityIntegrationError(
        "Unsupported parsed JSON root type."
    )


def verify_parsed_document(
    parsed_document: Any,
    context: JSONExtractionContext,
    security_report: JSONSecurityReport,
) -> None:

    root_type = get_json_root_type(
        parsed_document
    )

    if root_type != security_report.root_type:

        raise JSONSecurityIntegrationError(
            "Parsed JSON root type differs from the security report."
        )

    if (
        context.processed_nodes
        != security_report.total_nodes
    ):

        raise JSONSecurityIntegrationError(
            "Parsed JSON node count differs from the security report."
        )


# ============================================================
# JSON EXTRACTION ENGINE
# ============================================================

class JSONExtractor:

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

        if validation.document_format != DocumentFormat.JSON:

            raise UnsupportedDocumentError(
                "JSON extractor only supports JSON documents."
            )

        context = JSONExtractionContext()

        failure = None

        try:

            text, encoding = decode_document_text(
                file_bytes
            )

            # ================================================
            # MANDATORY SECURITY GATE
            # ================================================

            security_report = enforce_json_security(
                filename=filename,
                file_bytes=file_bytes,
                validation=validation,
                encoding=encoding,
                context=context,
            )

            # ================================================
            # FULL PARSING ONLY AFTER SECURITY VALIDATION
            # ================================================

            parsed_document = parse_json_document(
                text
            )

            # ================================================
            # DOCUMENT CONTENT INSPECTION
            # ================================================

            inspect_json_tree(
                parsed_document,
                context,
            )

            # ================================================
            # SECURITY AND PARSER CONSISTENCY VERIFICATION
            # ================================================

            verify_parsed_document(
                parsed_document,
                context,
                security_report,
            )

        except JSONDuplicateKeyError:

            failure = DocumentFailure(
                error_code="JSON_DUPLICATE_KEY",
                message=(
                    "The document contains duplicate "
                    "or Unicode-equivalent object keys."
                ),
                recoverable=True,
            )

        except JSONResourceLimitError:

            failure = DocumentFailure(
                error_code="JSON_RESOURCE_LIMIT_EXCEEDED",
                message=(
                    "The JSON document exceeds supported "
                    "processing limits."
                ),
                recoverable=True,
            )

        except JSONNumberError:

            failure = DocumentFailure(
                error_code="INVALID_JSON_NUMBER",
                message=(
                    "The JSON document contains "
                    "an invalid or unsupported numeric value."
                ),
                recoverable=True,
            )

        except JSONStructureError:

            failure = DocumentFailure(
                error_code="INVALID_JSON_STRUCTURE",
                message=(
                    "The JSON document is malformed "
                    "or contains invalid Unicode."
                ),
                recoverable=True,
            )

        except JSONSecurityIntegrationError:

            failure = DocumentFailure(
                error_code="JSON_SECURITY_VALIDATION_FAILED",
                message=(
                    "The JSON document failed mandatory "
                    "security integrity verification."
                ),
                recoverable=False,
            )

        except JSONContentError:

            failure = DocumentFailure(
                error_code="INVALID_JSON_CONTENT",
                message=(
                    "The JSON document contains "
                    "unsupported content."
                ),
                recoverable=True,
            )

        except Exception:

            failure = DocumentFailure(
                error_code="JSON_EXTRACTION_FAILED",
                message=(
                    "The JSON document could not "
                    "be processed safely."
                ),
                recoverable=True,
            )

        # ====================================================
        # AUTHENTICITY AND CONTEXTUAL UNCERTAINTIES
        # ====================================================

        context.add_warning(
            "JSON_AUTHENTICITY_NOT_VERIFIED",
            "JSON document authenticity has not been independently verified.",
            incomplete=False,
        )

        context.uncertainties.append(
            "The authenticity and origin of the JSON "
            "document have not been independently verified."
        )

        context.uncertainties.append(
            "Field meanings, currencies, dates and transaction "
            "relationships require contextual interpretation."
        )

        # ====================================================
        # FINAL DOCUMENT STATUS
        # ====================================================

        if failure is not None:

            status = DocumentStatus.FAILED

            context.blocks.clear()

            context.text_parts.clear()

            context.character_count = 0

        elif not context.extracted_text.strip():

            status = DocumentStatus.FAILED

            failure = DocumentFailure(
                error_code="NO_READABLE_JSON_CONTENT",
                message="No readable JSON content was extracted.",
                recoverable=True,
            )

        elif context.incomplete:

            status = DocumentStatus.PARTIAL

        else:

            status = DocumentStatus.COMPLETED

        if status == DocumentStatus.PARTIAL:

            context.uncertainties.append(
                "JSON extraction is incomplete or contains "
                "content requiring additional review."
            )

        # ====================================================
        # DOCUMENT METADATA
        # ====================================================

        metadata = DocumentMetadata(
            document_type="json",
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
            warnings=[
                warning.message
                for warning in context.warnings
            ],
            uncertainties=context.uncertainties,
        )

        # ====================================================
        # UNIVERSAL DOCUMENT RESPONSE
        # ====================================================

        return UniversalDocument(
            filename=validation.filename,
            document_format=DocumentFormat.JSON,
            status=status,
            file_size_bytes=validation.file_size_bytes,
            file_hash=validation.file_hash,
            metadata=metadata,
            extracted_text=context.extracted_text,
            content_blocks=context.blocks,
            tables=[],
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
# SHARED ENGINE INSTANCE
# ============================================================

json_extractor = JSONExtractor()


# ============================================================
# PUBLIC DOCUMENT EXTRACTION
# ============================================================

def extract_json_document(
    filename: str,
    file_bytes: bytes,
) -> UniversalDocument:

    return json_extractor.extract(
        filename,
        file_bytes,
    )


# ============================================================
# PUBLIC EVIDENCE EXTRACTION
# ============================================================

def extract_json_evidence(
    filename: str,
    file_bytes: bytes,
    evidence_type: EvidenceType = EvidenceType.OTHER,
) -> EvidenceRecord:

    document = extract_json_document(
        filename,
        file_bytes,
    )

    if not document.ready_for_analysis:

        raise JSONContentError(
            "JSON document is not eligible "
            "for evidence conversion."
        )

    return document.to_evidence_record(
        evidence_type=evidence_type,
    )