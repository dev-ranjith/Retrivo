from __future__ import annotations

import json
import time
import unicodedata

from dataclasses import dataclass, field

from defusedxml import ElementTree as SafeElementTree
from defusedxml.common import DefusedXmlException
from xml.etree.ElementTree import ParseError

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
    UnsafeDocumentError,
    validate_document,
)

from backend.services.xml_security import (
    XMLSecurityReport,
    validate_xml_security,
)


# ============================================================
# RESOURCE LIMITS
# ============================================================

MAX_XML_DEPTH = 64

MAX_XML_ELEMENTS = 20000

MAX_ATTRIBUTES_PER_ELEMENT = 100

MAX_TOTAL_ATTRIBUTES = 50000

MAX_TAG_CHARACTERS = 1000

MAX_ATTRIBUTE_CHARACTERS = 10000

MAX_TEXT_CHARACTERS = 50000

MAX_TOTAL_TEXT_CHARACTERS = 2000000

MAX_SOURCE_PATH_CHARACTERS = 2000

MAX_EXTRACTED_CHARACTERS = 50000

MAX_CONTENT_BLOCKS = 500

MAX_WARNINGS = 100


# ============================================================
# SECURITY WARNING CLASSIFICATION
# ============================================================

INFORMATIONAL_SECURITY_WARNINGS = frozenset({
    "XML_AUTHENTICITY_NOT_VERIFIED",
    "XML_EXTERNAL_RESOURCE_NOT_LOADED",
})


# ============================================================
# EXCEPTIONS
# ============================================================

class XMLExtractionError(Exception):
    pass


class XMLContentError(XMLExtractionError):
    pass


class XMLStructureError(XMLExtractionError):
    pass


class XMLResourceLimitError(XMLExtractionError):
    pass


class XMLSecurityError(XMLExtractionError):
    pass


# ============================================================
# TEXT SECURITY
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


# ============================================================
# SOURCE PATH UTILITIES
# ============================================================

def escape_xml_path_component(value: str) -> str:

    return (
        value
        .replace("~", "~0")
        .replace("/", "~1")
    )


def create_source_path(
    parent: str,
    tag: str,
    index: int,
) -> str:

    component = escape_xml_path_component(tag)

    path = f"{parent}/{component}[{index}]"

    if len(path) > MAX_SOURCE_PATH_CHARACTERS:

        raise XMLResourceLimitError(
            "XML source path exceeds the permitted limit."
        )

    return path


def split_xml_name(
    value: str,
) -> tuple[str | None, str]:

    if value.startswith("{") and "}" in value:

        namespace, local_name = value[1:].split(
            "}",
            1,
        )

        return namespace, local_name

    return None, value


# ============================================================
# EXTRACTION CONTEXT
# ============================================================

@dataclass
class XMLExtractionContext:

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

    namespaces: set[str] = field(
        default_factory=set
    )

    character_count: int = 0

    total_elements: int = 0

    total_attributes: int = 0

    total_text_characters: int = 0

    maximum_depth: int = 0

    maximum_attributes_per_element: int = 0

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

        safe_source_path = (
            source_path
            if len(source_path)
            <= MAX_SOURCE_PATH_CHARACTERS
            else ""
        )

        self.warnings.append(
            DocumentWarning(
                code=code,
                message=message,
                source=SourceLocation(
                    section_name="xml",
                    source_path=safe_source_path or None,
                ),
            )
        )

    def add_uncertainty(
        self,
        message: str,
    ) -> None:

        if (
            message not in self.uncertainties
            and len(self.uncertainties) < MAX_WARNINGS
        ):

            self.uncertainties.append(message)

    def mark_truncated(
        self,
        source_path: str = "",
    ) -> None:

        self.truncated = True

        self.incomplete = True

        self.add_warning(
            code="XML_EXTRACTION_LIMIT_REACHED",
            message=(
                "XML extraction exceeded the permitted "
                "output size or block limit."
            ),
            source_path=source_path,
        )

    def add_block(
        self,
        text: str,
        source_path: str,
    ) -> None:

        if self.truncated:

            return

        if len(self.blocks) >= MAX_CONTENT_BLOCKS:

            self.mark_truncated(source_path)

            return

        separator_size = (
            2 if self.text_parts else 0
        )

        required_characters = (
            len(text) + separator_size
        )

        if (
            self.character_count
            + required_characters
            > MAX_EXTRACTED_CHARACTERS
        ):

            self.mark_truncated(source_path)

            return

        self.blocks.append(
            DocumentBlock(
                content_type=ContentType.STRUCTURED_DATA,
                text=text,
                source=SourceLocation(
                    section_name="xml",
                    source_path=source_path,
                ),
                extraction_method=(
                    ExtractionMethod.DOCUMENT_PARSER
                ),
            )
        )

        self.text_parts.append(text)

        self.character_count += required_characters

    @property
    def extracted_text(self) -> str:

        return "\n\n".join(self.text_parts)


# ============================================================
# SECURITY REPORT VERIFICATION
# ============================================================

def verify_xml_security_report(
    report: XMLSecurityReport,
    validation: DocumentValidationResult,
) -> None:

    if not isinstance(
        report,
        XMLSecurityReport,
    ):

        raise UnsafeDocumentError(
            "Invalid XML security report."
        )

    if report.security_passed is not True:

        raise UnsafeDocumentError(
            "XML security validation did not pass."
        )

    if report.filename != validation.filename:

        raise UnsafeDocumentError(
            "XML security filename mismatch."
        )

    if report.file_hash != validation.file_hash:

        raise UnsafeDocumentError(
            "XML security document hash mismatch."
        )

    if (
        report.file_size_bytes
        != validation.file_size_bytes
    ):

        raise UnsafeDocumentError(
            "XML security document size mismatch."
        )

    if (
        not report.root_tag
        or report.total_elements < 1
        or report.maximum_depth < 1
        or report.total_attributes < 0
        or report.total_text_characters < 0
        or report.maximum_attributes_per_element < 0
    ):

        raise UnsafeDocumentError(
            "XML security report contains invalid counters."
        )

    if (
        report.maximum_depth
        > report.total_elements
    ):

        raise UnsafeDocumentError(
            "XML security report depth is inconsistent."
        )

    if (
        report.maximum_attributes_per_element
        > report.total_attributes
    ):

        raise UnsafeDocumentError(
            "XML security attribute counters are inconsistent."
        )


# ============================================================
# SECURITY WARNING PROPAGATION
# ============================================================

def apply_xml_security_report(
    report: XMLSecurityReport,
    context: XMLExtractionContext,
) -> None:

    for warning in report.warnings:

        informational = (
            warning.code
            in INFORMATIONAL_SECURITY_WARNINGS
        )

        context.add_warning(
            code=warning.code,
            message=warning.message,
            source_path=warning.source_path,
            incomplete=not informational,
        )

    if report.external_resources_detected:

        context.add_warning(
            code="XML_EXTERNAL_RESOURCE_NOT_LOADED",
            message=(
                "XML contains external resource references. "
                "No external resources were retrieved."
            ),
            incomplete=False,
        )

        context.add_uncertainty(
            "External XML resources were not retrieved "
            "or independently verified."
        )

    if report.invisible_characters_detected:

        context.incomplete = True

        context.add_uncertainty(
            "Invisible Unicode characters require "
            "contextual interpretation."
        )

    if report.unsafe_controls_detected:

        context.incomplete = True

        context.add_uncertainty(
            "XML contains potentially unsafe "
            "control characters."
        )

    if report.digital_signature_detected:

        context.add_warning(
            code="XML_DIGITAL_SIGNATURE_NOT_VERIFIED",
            message=(
                "An XML digital signature was detected "
                "but has not been cryptographically verified."
            ),
        )

        context.add_uncertainty(
            "The detected digital signature does not "
            "establish authenticity without verification."
        )

    if report.total_comments > 0:

        context.add_warning(
            code="XML_COMMENTS_NOT_EXTRACTED",
            message=(
                "XML comments are present but are not "
                "included in the extracted element records."
            ),
        )

    if report.processing_instructions > 0:

        context.add_warning(
            code="XML_PROCESSING_INSTRUCTION_NOT_EXECUTED",
            message=(
                "XML processing instructions were detected "
                "and were not executed."
            ),
        )

    if report.namespace_declarations > 0:

        context.add_uncertainty(
            "Expanded XML names are preserved, but original "
            "namespace prefixes and declaration placement "
            "are not fully reconstructed."
        )


# ============================================================
# EXTRACTION INTEGRITY VERIFICATION
# ============================================================

def verify_xml_extraction_integrity(
    root,
    report: XMLSecurityReport,
    context: XMLExtractionContext,
) -> None:

    if root.tag != report.root_tag:

        raise XMLSecurityError(
            "XML root differs from the security report."
        )

    if (
        context.total_elements
        != report.total_elements
    ):

        raise XMLSecurityError(
            "XML element count differs from the security report."
        )

    if (
        context.maximum_depth
        != report.maximum_depth
    ):

        raise XMLSecurityError(
            "XML nesting depth differs from the security report."
        )

    if (
        context.total_attributes
        != report.total_attributes
    ):

        raise XMLSecurityError(
            "XML attribute count differs from the security report."
        )

    if (
        context.maximum_attributes_per_element
        != report.maximum_attributes_per_element
    ):

        raise XMLSecurityError(
            "XML attribute distribution differs "
            "from the security report."
        )

    if (
        context.total_text_characters
        != report.total_text_characters
    ):

        raise XMLSecurityError(
            "XML text count differs from the security report."
        )


# ============================================================
# XML TEXT INSPECTION
# ============================================================

def inspect_xml_text(
    value: str,
    source_path: str,
    context: XMLExtractionContext,
    *,
    maximum_length: int = MAX_TEXT_CHARACTERS,
) -> None:

    if len(value) > maximum_length:

        raise XMLResourceLimitError(
            "XML text exceeds the permitted length."
        )

    context.total_text_characters += len(value)

    if (
        context.total_text_characters
        > MAX_TOTAL_TEXT_CHARACTERS
    ):

        raise XMLResourceLimitError(
            "Aggregate XML text limit exceeded."
        )

    if contains_invalid_unicode(value):

        raise XMLStructureError(
            "Invalid Unicode detected in XML content."
        )

    if contains_unsafe_controls(value):

        context.add_warning(
            code="XML_UNSAFE_TEXT_CONTROLS",
            message=(
                "Unsafe control characters were "
                "detected in XML content."
            ),
            source_path=source_path,
        )

    if contains_invisible_characters(value):

        context.add_warning(
            code="XML_INVISIBLE_TEXT_CHARACTERS",
            message=(
                "Invisible Unicode characters were "
                "detected in XML content."
            ),
            source_path=source_path,
        )


# ============================================================
# XML NAME INSPECTION
# ============================================================

def inspect_xml_name(
    name: str,
    source_path: str,
    context: XMLExtractionContext,
) -> None:

    if not isinstance(name, str):

        raise XMLStructureError(
            "Invalid XML element or attribute name."
        )

    if len(name) > MAX_TAG_CHARACTERS:

        raise XMLResourceLimitError(
            "XML name exceeds the permitted length."
        )

    if contains_invalid_unicode(name):

        raise XMLStructureError(
            "Invalid Unicode in XML name."
        )

    if contains_unsafe_controls(name):

        raise XMLStructureError(
            "Unsafe control characters in XML name."
        )

    if contains_invisible_characters(name):

        context.add_warning(
            code="XML_INVISIBLE_NAME_CHARACTERS",
            message=(
                "Invisible Unicode characters were "
                "detected in an XML name."
            ),
            source_path=source_path,
        )

    namespace, _ = split_xml_name(name)

    if namespace is not None:

        context.namespaces.add(namespace)


# ============================================================
# SAFE XML PARSING
# ============================================================

def parse_xml_document(file_bytes: bytes):

    try:

        root = SafeElementTree.fromstring(
            file_bytes,
            forbid_dtd=True,
            forbid_entities=True,
            forbid_external=True,
        )

    except DefusedXmlException as exc:

        raise XMLSecurityError(
            "Prohibited XML declarations or entities "
            "were detected."
        ) from exc

    except ParseError as exc:

        raise XMLStructureError(
            "Invalid or malformed XML structure."
        ) from exc

    except (
        RecursionError,
        MemoryError,
    ) as exc:

        raise XMLResourceLimitError(
            "XML parsing exceeded available resources."
        ) from exc

    except (
        ValueError,
        LookupError,
    ) as exc:

        raise XMLStructureError(
            "Invalid XML content or encoding."
        ) from exc

    if root is None:

        raise XMLContentError(
            "XML document has no root element."
        )

    return root


# ============================================================
# ATTRIBUTE EXTRACTION
# ============================================================

def extract_xml_attributes(
    element,
    source_path: str,
    context: XMLExtractionContext,
) -> dict[str, str]:

    attributes = element.attrib

    attribute_count = len(attributes)

    if attribute_count > MAX_ATTRIBUTES_PER_ELEMENT:

        raise XMLResourceLimitError(
            "Maximum XML attributes per element exceeded."
        )

    context.maximum_attributes_per_element = max(
        context.maximum_attributes_per_element,
        attribute_count,
    )

    context.total_attributes += attribute_count

    if context.total_attributes > MAX_TOTAL_ATTRIBUTES:

        raise XMLResourceLimitError(
            "Aggregate XML attribute limit exceeded."
        )

    extracted_attributes = {}

    for name, value in attributes.items():

        attribute_path = (
            source_path
            + "/@"
            + escape_xml_path_component(name)
        )

        if (
            len(attribute_path)
            > MAX_SOURCE_PATH_CHARACTERS
        ):

            raise XMLResourceLimitError(
                "XML attribute source path is too long."
            )

        inspect_xml_name(
            name,
            attribute_path,
            context,
        )

        inspect_xml_text(
            value,
            attribute_path,
            context,
            maximum_length=MAX_ATTRIBUTE_CHARACTERS,
        )

        extracted_attributes[name] = value

    return extracted_attributes


# ============================================================
# ELEMENT SERIALIZATION
# ============================================================

def serialize_xml_element(
    element,
    source_path: str,
    attributes: dict[str, str],
) -> str:

    namespace, local_name = split_xml_name(
        element.tag
    )

    record = {
        "path": source_path,
        "tag": element.tag,
        "local_name": local_name,
        "namespace": namespace,
        "attributes": attributes,
        "text": element.text,
        "tail": element.tail,
    }

    return json.dumps(
        record,
        ensure_ascii=False,
        separators=(",", ":"),
    )


# ============================================================
# XML TREE INSPECTION
# ============================================================

def inspect_xml_tree(
    root,
    context: XMLExtractionContext,
) -> None:

    root_path = create_source_path(
        "",
        root.tag,
        1,
    )

    stack = [
        (
            root,
            root_path,
            1,
        )
    ]

    while stack:

        element, source_path, depth = stack.pop()

        context.total_elements += 1

        if context.total_elements > MAX_XML_ELEMENTS:

            raise XMLResourceLimitError(
                "Maximum XML element count exceeded."
            )

        if depth > MAX_XML_DEPTH:

            raise XMLResourceLimitError(
                "Maximum XML nesting depth exceeded."
            )

        context.maximum_depth = max(
            context.maximum_depth,
            depth,
        )

        inspect_xml_name(
            element.tag,
            source_path,
            context,
        )

        attributes = extract_xml_attributes(
            element,
            source_path,
            context,
        )

        if element.text is not None:

            inspect_xml_text(
                element.text,
                source_path,
                context,
            )

        if element.tail is not None:

            tail_path = source_path + "/#tail"

            if (
                len(tail_path)
                > MAX_SOURCE_PATH_CHARACTERS
            ):

                raise XMLResourceLimitError(
                    "XML tail source path is too long."
                )

            inspect_xml_text(
                element.tail,
                tail_path,
                context,
            )

        serialized_element = serialize_xml_element(
            element,
            source_path,
            attributes,
        )

        context.add_block(
            serialized_element,
            source_path,
        )

        sibling_counts = {}

        children = []

        for child in element:

            if not isinstance(child.tag, str):

                context.add_warning(
                    code="XML_UNSUPPORTED_NODE",
                    message=(
                        "An unsupported XML node "
                        "was encountered."
                    ),
                    source_path=source_path,
                )

                continue

            sibling_counts[child.tag] = (
                sibling_counts.get(child.tag, 0)
                + 1
            )

            child_path = create_source_path(
                source_path,
                child.tag,
                sibling_counts[child.tag],
            )

            children.append(
                (
                    child,
                    child_path,
                    depth + 1,
                )
            )

        stack.extend(reversed(children))


# ============================================================
# XML EXTRACTION ENGINE
# ============================================================

class XMLExtractor:

    def extract(
        self,
        filename: str,
        file_bytes: bytes,
    ) -> UniversalDocument:

        started = time.perf_counter()

        # ----------------------------------------------------
        # GENERAL DOCUMENT VALIDATION
        # ----------------------------------------------------

        validation = validate_document(
            filename,
            file_bytes,
        )

        if validation.document_format != DocumentFormat.XML:

            raise UnsupportedDocumentError(
                "The supplied document is not XML."
            )

        if validation.validation_passed is not True:

            raise UnsafeDocumentError(
                "General XML document validation failed."
            )

        # ----------------------------------------------------
        # MANDATORY SECURITY REPORT
        # ----------------------------------------------------

        security_report = validate_xml_security(
            filename=validation.filename,
            file_bytes=file_bytes,
        )

        verify_xml_security_report(
            security_report,
            validation,
        )

        # ----------------------------------------------------
        # EXTRACTION CONTEXT
        # ----------------------------------------------------

        context = XMLExtractionContext()

        apply_xml_security_report(
            security_report,
            context,
        )

        failure = None

        # ----------------------------------------------------
        # SAFE PARSING AND STRUCTURED EXTRACTION
        # ----------------------------------------------------

        try:

            root = parse_xml_document(
                file_bytes
            )

            inspect_xml_tree(
                root,
                context,
            )

            verify_xml_extraction_integrity(
                root,
                security_report,
                context,
            )

        except XMLSecurityError:

            failure = DocumentFailure(
                error_code="XML_SECURITY_VALIDATION_FAILED",
                message=(
                    "XML contains prohibited content or "
                    "extraction integrity could not be verified."
                ),
                recoverable=False,
            )

        except XMLResourceLimitError:

            failure = DocumentFailure(
                error_code="XML_RESOURCE_LIMIT_EXCEEDED",
                message=(
                    "XML document exceeded supported "
                    "resource limits."
                ),
                recoverable=True,
            )

        except XMLStructureError:

            failure = DocumentFailure(
                error_code="INVALID_XML_STRUCTURE",
                message=(
                    "XML document contains invalid "
                    "structure or encoding."
                ),
                recoverable=True,
            )

        except XMLContentError:

            failure = DocumentFailure(
                error_code="INVALID_XML_CONTENT",
                message=(
                    "XML document does not contain "
                    "supported readable content."
                ),
                recoverable=True,
            )

        except Exception:

            failure = DocumentFailure(
                error_code="XML_EXTRACTION_FAILED",
                message=(
                    "An unexpected XML extraction "
                    "failure occurred."
                ),
                recoverable=True,
            )

        # ----------------------------------------------------
        # AUTHENTICITY AND UNCERTAINTY
        # ----------------------------------------------------

        context.add_warning(
            code="XML_AUTHENTICITY_NOT_VERIFIED",
            message=(
                "XML document origin, authenticity "
                "and integrity claims have not been "
                "independently verified."
            ),
            incomplete=False,
        )

        context.add_uncertainty(
            "XML field meanings depend on the "
            "document schema and business context."
        )

        context.add_uncertainty(
            "Dates, currencies, amounts and "
            "transaction relationships require "
            "contextual interpretation."
        )

        context.add_uncertainty(
            "XML extraction does not establish "
            "document authenticity or validate "
            "digital signatures."
        )

        # ----------------------------------------------------
        # FINAL DOCUMENT STATUS
        # ----------------------------------------------------

        if failure is not None:

            status = DocumentStatus.FAILED

            context.blocks.clear()

            context.text_parts.clear()

            context.character_count = 0

        elif not context.extracted_text.strip():

            status = DocumentStatus.FAILED

            failure = DocumentFailure(
                error_code="NO_READABLE_XML_CONTENT",
                message=(
                    "No supported XML content "
                    "could be extracted."
                ),
                recoverable=True,
            )

        elif context.incomplete:

            status = DocumentStatus.PARTIAL

            context.add_uncertainty(
                "XML extraction is incomplete or "
                "contains unresolved security warnings."
            )

        else:

            status = DocumentStatus.COMPLETED

        # ----------------------------------------------------
        # DOCUMENT METADATA
        # ----------------------------------------------------

        metadata = DocumentMetadata(
            document_type="xml",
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

        # ----------------------------------------------------
        # UNIVERSAL DOCUMENT RESULT
        # ----------------------------------------------------

        return UniversalDocument(
            filename=validation.filename,
            document_format=DocumentFormat.XML,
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
                time.perf_counter() - started
            ),
        )


# ============================================================
# SINGLETON
# ============================================================

xml_extractor = XMLExtractor()


# ============================================================
# PUBLIC EXTRACTION INTERFACE
# ============================================================

def extract_xml_document(
    filename: str,
    file_bytes: bytes,
) -> UniversalDocument:

    return xml_extractor.extract(
        filename,
        file_bytes,
    )


# ============================================================
# UNIVERSAL EVIDENCE INTERFACE
# ============================================================

def extract_xml_evidence(
    filename: str,
    file_bytes: bytes,
    evidence_type: EvidenceType = EvidenceType.OTHER,
) -> EvidenceRecord:

    document = extract_xml_document(
        filename,
        file_bytes,
    )

    if not document.ready_for_analysis:

        raise XMLContentError(
            "XML document is not eligible "
            "for evidence analysis."
        )

    return document.to_evidence_record(
        evidence_type=evidence_type,
    )