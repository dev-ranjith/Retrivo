from __future__ import annotations

import hashlib
import unicodedata

from dataclasses import dataclass, field
from pathlib import PurePosixPath
from urllib.parse import urlsplit
from xml.parsers import expat

from backend.services.document_validator import (
    UnsafeDocumentError,
    UnsupportedDocumentError,
)


# ============================================================
# SECURITY LIMITS
# ============================================================

MAX_FILE_BYTES = 10 * 1024 * 1024

MAX_FILENAME_CHARACTERS = 255

MAX_XML_DEPTH = 64

MAX_XML_ELEMENTS = 20000

MAX_ATTRIBUTES_PER_ELEMENT = 100

MAX_TOTAL_ATTRIBUTES = 50000

MAX_TAG_CHARACTERS = 1000

MAX_ATTRIBUTE_CHARACTERS = 10000

MAX_TEXT_CHARACTERS = 50000

MAX_TOTAL_TEXT_CHARACTERS = 2000000

MAX_SOURCE_PATH_CHARACTERS = 2000

MAX_NAMESPACE_DECLARATIONS = 1000

MAX_NAMESPACE_URI_CHARACTERS = 1000

MAX_NAMESPACE_PREFIX_CHARACTERS = 255

MAX_COMMENT_CHARACTERS = 50000

MAX_TOTAL_COMMENT_CHARACTERS = 200000

MAX_PROCESSING_INSTRUCTIONS = 100

MAX_PROCESSING_INSTRUCTION_CHARACTERS = 10000

MAX_SECURITY_WARNINGS = 100

MAX_URI_CHARACTERS = 10000

PARSER_CHUNK_SIZE = 16384

NAMESPACE_SEPARATOR = "\x1f"

XINCLUDE_NAMESPACE = (
    "http://www.w3.org/2001/XInclude"
)

XML_SCHEMA_INSTANCE_NAMESPACE = (
    "http://www.w3.org/2001/XMLSchema-instance"
)

XLINK_NAMESPACE = (
    "http://www.w3.org/1999/xlink"
)

XML_NAMESPACE = (
    "http://www.w3.org/XML/1998/namespace"
)

XML_SIGNATURE_NAMESPACE = (
    "http://www.w3.org/2000/09/xmldsig#"
)

BLOCKED_URI_SCHEMES = {
    "javascript",
    "vbscript",
    "file",
    "data",
    "blob",
    "filesystem",
}

RESOURCE_ATTRIBUTE_NAMES = {
    "href",
    "src",
    "url",
    "uri",
    "action",
    "poster",
    "background",
    "schemalocation",
    "nonamespaceschemalocation",
}


# ============================================================
# SECURITY EXCEPTIONS
# ============================================================

class XMLSecurityError(UnsafeDocumentError):
    pass


class XMLResourceLimitError(XMLSecurityError):
    pass


class XMLStructureError(XMLSecurityError):
    pass


class XMLDeclarationSecurityError(XMLSecurityError):
    pass


class XMLEntitySecurityError(XMLSecurityError):
    pass


class XMLExternalResourceError(XMLSecurityError):
    pass


class XMLNamespaceSecurityError(XMLSecurityError):
    pass


class XMLUnicodeSecurityError(XMLSecurityError):
    pass


class XMLProcessingInstructionError(XMLSecurityError):
    pass


# ============================================================
# SECURITY REPORT MODELS
# ============================================================

@dataclass(frozen=True)
class XMLSecurityWarning:

    code: str

    message: str

    source_path: str = ""


@dataclass(frozen=True)
class XMLSecurityReport:

    filename: str

    file_hash: str

    file_size_bytes: int

    declared_encoding: str | None

    xml_version: str | None

    root_tag: str

    total_elements: int

    maximum_depth: int

    total_attributes: int

    maximum_attributes_per_element: int

    total_text_characters: int

    namespace_declarations: int

    unique_namespaces: tuple[str, ...]

    total_comments: int

    total_comment_characters: int

    processing_instructions: int

    external_resources_detected: bool

    invisible_characters_detected: bool

    unsafe_controls_detected: bool

    digital_signature_detected: bool

    warnings: tuple[XMLSecurityWarning, ...]

    security_passed: bool = True


# ============================================================
# STREAMING ELEMENT STATE
# ============================================================

@dataclass
class XMLElementFrame:

    tag: str

    source_path: str

    sibling_counts: dict[str, int] = field(
        default_factory=dict
    )

    text_characters: int = 0

    tail_characters: int = 0

    child_seen: bool = False


# ============================================================
# SECURITY CONTEXT
# ============================================================

@dataclass
class XMLSecurityContext:

    total_elements: int = 0

    maximum_depth: int = 0

    total_attributes: int = 0

    maximum_attributes_per_element: int = 0

    total_text_characters: int = 0

    namespace_declarations: int = 0

    total_comments: int = 0

    total_comment_characters: int = 0

    processing_instructions: int = 0

    declared_encoding: str | None = None

    xml_version: str | None = None

    root_tag: str = ""

    external_resources_detected: bool = False

    invisible_characters_detected: bool = False

    unsafe_controls_detected: bool = False

    digital_signature_detected: bool = False

    namespaces: set[str] = field(
        default_factory=set
    )

    warnings: list[XMLSecurityWarning] = field(
        default_factory=list
    )

    warning_keys: set[str] = field(
        default_factory=set
    )

    frames: list[XMLElementFrame] = field(
        default_factory=list
    )

    def add_warning(
        self,
        code: str,
        message: str,
        source_path: str = "",
    ) -> None:

        if code in self.warning_keys:

            return

        if len(self.warnings) >= MAX_SECURITY_WARNINGS:

            raise XMLResourceLimitError(
                "Maximum XML security warning count exceeded."
            )

        self.warning_keys.add(code)

        self.warnings.append(
            XMLSecurityWarning(
                code=code,
                message=message,
                source_path=source_path,
            )
        )

    @property
    def current_path(self) -> str:

        if not self.frames:

            return ""

        return self.frames[-1].source_path

    def count_text(
        self,
        value: str,
    ) -> None:

        self.total_text_characters += len(value)

        if (
            self.total_text_characters
            > MAX_TOTAL_TEXT_CHARACTERS
        ):

            raise XMLResourceLimitError(
                "Aggregate XML text limit exceeded."
            )


# ============================================================
# UNICODE SECURITY
# ============================================================

def contains_invalid_unicode(value: str) -> bool:

    return any(
        unicodedata.category(character) == "Cs"
        for character in value
    )


def contains_unsafe_controls(value: str) -> bool:

    return any(
        unicodedata.category(character) == "Cc"
        and character not in "\n\r\t"
        for character in value
    )


def contains_invisible_characters(value: str) -> bool:

    return any(
        unicodedata.category(character) == "Cf"
        for character in value
    )


def inspect_unicode(
    value: str,
    context: XMLSecurityContext,
    source_path: str = "",
    *,
    is_name: bool = False,
) -> None:

    if contains_invalid_unicode(value):

        raise XMLUnicodeSecurityError(
            "Invalid Unicode detected in XML."
        )

    if contains_unsafe_controls(value):

        context.unsafe_controls_detected = True

        if is_name:

            raise XMLUnicodeSecurityError(
                "Unsafe control characters in XML name."
            )

        context.add_warning(
            code="XML_UNSAFE_TEXT_CONTROLS",
            message=(
                "Unsafe control characters were "
                "detected in XML content."
            ),
            source_path=source_path,
        )

    if contains_invisible_characters(value):

        context.invisible_characters_detected = True

        code = (
            "XML_INVISIBLE_NAME_CHARACTERS"
            if is_name
            else "XML_INVISIBLE_TEXT_CHARACTERS"
        )

        context.add_warning(
            code=code,
            message=(
                "Invisible Unicode characters "
                "were detected in XML."
            ),
            source_path=source_path,
        )


# ============================================================
# XML NAME AND PATH UTILITIES
# ============================================================

def expand_xml_name(value: str) -> str:

    if NAMESPACE_SEPARATOR not in value:

        return value

    namespace, local_name = value.split(
        NAMESPACE_SEPARATOR,
        1,
    )

    return f"{{{namespace}}}{local_name}"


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
            "XML source path exceeds permitted length."
        )

    return path


def inspect_xml_name(
    name: str,
    context: XMLSecurityContext,
    source_path: str,
) -> None:

    if not name:

        raise XMLStructureError(
            "Empty XML name detected."
        )

    if len(name) > MAX_TAG_CHARACTERS:

        raise XMLResourceLimitError(
            "XML name exceeds permitted length."
        )

    inspect_unicode(
        name,
        context,
        source_path,
        is_name=True,
    )


# ============================================================
# EXTERNAL RESOURCE INSPECTION
# ============================================================

def normalize_uri(value: str) -> str:

    normalized = unicodedata.normalize(
        "NFKC",
        value,
    )

    normalized = "".join(
        character
        for character in normalized
        if (
            unicodedata.category(character)
            not in {"Cc", "Cf"}
            and not character.isspace()
        )
    )

    return normalized


def inspect_resource_uri(
    value: str,
    context: XMLSecurityContext,
    source_path: str,
) -> None:

    if len(value) > MAX_URI_CHARACTERS:

        raise XMLResourceLimitError(
            "XML resource URI exceeds permitted length."
        )

    normalized = normalize_uri(value)

    if not normalized:

        return

    try:

        parsed = urlsplit(normalized)

    except ValueError as exc:

        raise XMLExternalResourceError(
            "Invalid XML resource URI."
        ) from exc

    scheme = parsed.scheme.casefold()

    if scheme in BLOCKED_URI_SCHEMES:

        raise XMLExternalResourceError(
            "Prohibited XML resource URI scheme."
        )

    if normalized.startswith("#"):

        return

    context.external_resources_detected = True

    context.add_warning(
        code="XML_EXTERNAL_RESOURCE_NOT_LOADED",
        message=(
            "An XML resource reference was detected. "
            "No external resource was loaded."
        ),
        source_path=source_path,
    )


def inspect_attribute_resource(
    name: str,
    value: str,
    context: XMLSecurityContext,
    source_path: str,
) -> None:

    namespace, local_name = split_xml_name(name)

    local_name = local_name.casefold()

    if namespace == XML_SCHEMA_INSTANCE_NAMESPACE:

        if local_name == "schemalocation":

            parts = value.split()

            if len(parts) % 2 != 0:

                context.add_warning(
                    code="XML_SCHEMA_LOCATION_UNCERTAIN",
                    message=(
                        "XML schema location pairs "
                        "could not be fully interpreted."
                    ),
                    source_path=source_path,
                )

            for resource in parts[1::2]:

                inspect_resource_uri(
                    resource,
                    context,
                    source_path,
                )

            return

        if local_name == "nonamespaceschemalocation":

            inspect_resource_uri(
                value,
                context,
                source_path,
            )

            return

    if (
        namespace == XML_NAMESPACE
        and local_name == "base"
    ):

        inspect_resource_uri(
            value,
            context,
            source_path,
        )

        return

    if (
        namespace == XLINK_NAMESPACE
        and local_name == "href"
    ):

        inspect_resource_uri(
            value,
            context,
            source_path,
        )

        return

    if local_name in RESOURCE_ATTRIBUTE_NAMES:

        inspect_resource_uri(
            value,
            context,
            source_path,
        )


# ============================================================
# FILE INPUT VALIDATION
# ============================================================

def validate_xml_input(
    filename: str,
    file_bytes: bytes,
) -> str:

    if not isinstance(filename, str):

        raise XMLStructureError(
            "XML filename must be a string."
        )

    if not isinstance(file_bytes, bytes):

        raise XMLStructureError(
            "XML input must contain bytes."
        )

    normalized_filename = unicodedata.normalize(
        "NFC",
        filename,
    )

    normalized_filename = normalized_filename.replace(
        "\\",
        "/",
    )

    normalized_filename = PurePosixPath(
        normalized_filename
    ).name

    if not normalized_filename:

        raise XMLStructureError(
            "XML filename is missing."
        )

    if len(normalized_filename) > MAX_FILENAME_CHARACTERS:

        raise XMLResourceLimitError(
            "XML filename exceeds permitted length."
        )

    if contains_invalid_unicode(normalized_filename):

        raise XMLUnicodeSecurityError(
            "Invalid Unicode in XML filename."
        )

    if any(
        unicodedata.category(character) == "Cc"
        for character in normalized_filename
    ):

        raise XMLUnicodeSecurityError(
            "Unsafe XML filename characters."
        )

    if any(
        character in '<>:"|?*'
        for character in normalized_filename
    ):

        raise XMLStructureError(
            "Invalid XML filename characters."
        )

    if normalized_filename.endswith(
        (" ", ".")
    ):

        raise XMLStructureError(
            "Invalid XML filename ending."
        )

    if not normalized_filename.casefold().endswith(".xml"):

        raise UnsupportedDocumentError(
            "The supplied document is not XML."
        )

    if not file_bytes:

        raise XMLStructureError(
            "XML document is empty."
        )

    if len(file_bytes) > MAX_FILE_BYTES:

        raise XMLResourceLimitError(
            "XML document exceeds maximum file size."
        )

    return normalized_filename


# ============================================================
# STREAMING XML SECURITY SCANNER
# ============================================================

class XMLSecurityScanner:

    def __init__(self):

        self.context = XMLSecurityContext()

        self.parser = expat.ParserCreate(
            namespace_separator=NAMESPACE_SEPARATOR
        )

        self.parser.buffer_text = False

        self.parser.SetParamEntityParsing(
            expat.XML_PARAM_ENTITY_PARSING_NEVER
        )

        if hasattr(
            self.parser,
            "SetReparseDeferralEnabled",
        ):

            self.parser.SetReparseDeferralEnabled(
                True
            )

        self.configure_handlers()

    def configure_handlers(self) -> None:

        self.parser.StartElementHandler = (
            self.handle_start_element
        )

        self.parser.EndElementHandler = (
            self.handle_end_element
        )

        self.parser.CharacterDataHandler = (
            self.handle_character_data
        )

        self.parser.StartNamespaceDeclHandler = (
            self.handle_namespace
        )

        self.parser.XmlDeclHandler = (
            self.handle_xml_declaration
        )

        self.parser.StartDoctypeDeclHandler = (
            self.handle_doctype
        )

        self.parser.EntityDeclHandler = (
            self.handle_entity_declaration
        )

        self.parser.ExternalEntityRefHandler = (
            self.handle_external_entity
        )

        self.parser.UnparsedEntityDeclHandler = (
            self.handle_unparsed_entity
        )

        self.parser.NotationDeclHandler = (
            self.handle_notation
        )

        self.parser.SkippedEntityHandler = (
            self.handle_skipped_entity
        )

        self.parser.ProcessingInstructionHandler = (
            self.handle_processing_instruction
        )

        self.parser.CommentHandler = (
            self.handle_comment
        )

    # ========================================================
    # XML DECLARATION
    # ========================================================

    def handle_xml_declaration(
        self,
        version,
        encoding,
        standalone,
    ) -> None:

        if version != "1.0":

            raise XMLDeclarationSecurityError(
                "Only XML version 1.0 is supported."
            )

        self.context.xml_version = version

        self.context.declared_encoding = encoding

    # ========================================================
    # PROHIBITED DECLARATIONS
    # ========================================================

    def handle_doctype(self, *args) -> None:

        raise XMLDeclarationSecurityError(
            "XML DTD declarations are prohibited."
        )

    def handle_entity_declaration(self, *args) -> None:

        raise XMLEntitySecurityError(
            "Custom XML entity declarations are prohibited."
        )

    def handle_external_entity(self, *args) -> int:

        raise XMLEntitySecurityError(
            "External XML entity resolution is prohibited."
        )

    def handle_unparsed_entity(self, *args) -> None:

        raise XMLEntitySecurityError(
            "Unparsed XML entities are prohibited."
        )

    def handle_notation(self, *args) -> None:

        raise XMLDeclarationSecurityError(
            "XML notation declarations are prohibited."
        )

    def handle_skipped_entity(self, *args) -> None:

        raise XMLEntitySecurityError(
            "Unresolved XML entities are prohibited."
        )

    # ========================================================
    # NAMESPACE INSPECTION
    # ========================================================

    def handle_namespace(
        self,
        prefix,
        uri,
    ) -> None:

        prefix = prefix or ""

        uri = uri or ""

        self.context.namespace_declarations += 1

        if (
            self.context.namespace_declarations
            > MAX_NAMESPACE_DECLARATIONS
        ):

            raise XMLResourceLimitError(
                "Maximum namespace declaration count exceeded."
            )

        if len(prefix) > MAX_NAMESPACE_PREFIX_CHARACTERS:

            raise XMLNamespaceSecurityError(
                "XML namespace prefix is too long."
            )

        if len(uri) > MAX_NAMESPACE_URI_CHARACTERS:

            raise XMLNamespaceSecurityError(
                "XML namespace URI is too long."
            )

        inspect_unicode(
            prefix,
            self.context,
            self.context.current_path,
            is_name=True,
        )

        inspect_unicode(
            uri,
            self.context,
            self.context.current_path,
            is_name=True,
        )

        if uri:

            self.context.namespaces.add(uri)

    # ========================================================
    # ELEMENT INSPECTION
    # ========================================================

    def handle_start_element(
        self,
        raw_name,
        attributes,
    ) -> None:

        context = self.context

        tag = expand_xml_name(raw_name)

        depth = len(context.frames) + 1

        if depth > MAX_XML_DEPTH:

            raise XMLResourceLimitError(
                "Maximum XML nesting depth exceeded."
            )

        context.total_elements += 1

        if context.total_elements > MAX_XML_ELEMENTS:

            raise XMLResourceLimitError(
                "Maximum XML element count exceeded."
            )

        context.maximum_depth = max(
            context.maximum_depth,
            depth,
        )

        if context.frames:

            parent = context.frames[-1]

            parent.child_seen = True

            parent.tail_characters = 0

            parent.sibling_counts[tag] = (
                parent.sibling_counts.get(tag, 0)
                + 1
            )

            source_path = create_source_path(
                parent.source_path,
                tag,
                parent.sibling_counts[tag],
            )

        else:

            if context.root_tag:

                raise XMLStructureError(
                    "Multiple XML root elements detected."
                )

            context.root_tag = tag

            source_path = create_source_path(
                "",
                tag,
                1,
            )

        inspect_xml_name(
            tag,
            context,
            source_path,
        )

        namespace, local_name = split_xml_name(tag)

        if (
            namespace == XINCLUDE_NAMESPACE
            and local_name in {"include", "fallback"}
        ):

            raise XMLExternalResourceError(
                "XML XInclude processing is prohibited."
            )

        if (
            namespace == XML_SIGNATURE_NAMESPACE
            and local_name == "Signature"
        ):

            context.digital_signature_detected = True

            context.add_warning(
                code="XML_DIGITAL_SIGNATURE_NOT_VERIFIED",
                message=(
                    "An XML digital signature was detected "
                    "but has not been verified."
                ),
                source_path=source_path,
            )

        attribute_count = len(attributes)

        if attribute_count > MAX_ATTRIBUTES_PER_ELEMENT:

            raise XMLResourceLimitError(
                "Maximum attributes per element exceeded."
            )

        context.total_attributes += attribute_count

        if context.total_attributes > MAX_TOTAL_ATTRIBUTES:

            raise XMLResourceLimitError(
                "Aggregate XML attribute limit exceeded."
            )

        context.maximum_attributes_per_element = max(
            context.maximum_attributes_per_element,
            attribute_count,
        )

        for raw_attribute, value in attributes.items():

            name = expand_xml_name(
                raw_attribute
            )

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
                context,
                attribute_path,
            )

            if len(value) > MAX_ATTRIBUTE_CHARACTERS:

                raise XMLResourceLimitError(
                    "XML attribute value is too long."
                )

            context.count_text(value)

            inspect_unicode(
                value,
                context,
                attribute_path,
            )

            inspect_attribute_resource(
                name,
                value,
                context,
                attribute_path,
            )

        context.frames.append(
            XMLElementFrame(
                tag=tag,
                source_path=source_path,
            )
        )

    # ========================================================
    # ELEMENT CLOSURE
    # ========================================================

    def handle_end_element(
        self,
        raw_name,
    ) -> None:

        context = self.context

        if not context.frames:

            raise XMLStructureError(
                "Unexpected XML closing element."
            )

        frame = context.frames.pop()

        tag = expand_xml_name(raw_name)

        if frame.tag != tag:

            raise XMLStructureError(
                "Mismatched XML closing element."
            )

    # ========================================================
    # STREAMING TEXT INSPECTION
    # ========================================================

    def handle_character_data(
        self,
        value,
    ) -> None:

        context = self.context

        if not context.frames:

            if value.strip():

                raise XMLStructureError(
                    "Unexpected text outside XML root."
                )

            return

        frame = context.frames[-1]

        context.count_text(value)

        if frame.child_seen:

            frame.tail_characters += len(value)

            if frame.tail_characters > MAX_TEXT_CHARACTERS:

                raise XMLResourceLimitError(
                    "XML tail text exceeds permitted length."
                )

        else:

            frame.text_characters += len(value)

            if frame.text_characters > MAX_TEXT_CHARACTERS:

                raise XMLResourceLimitError(
                    "XML element text exceeds permitted length."
                )

        inspect_unicode(
            value,
            context,
            frame.source_path,
        )

    # ========================================================
    # COMMENT INSPECTION
    # ========================================================

    def handle_comment(
        self,
        value,
    ) -> None:

        context = self.context

        context.total_comments += 1

        context.total_comment_characters += len(value)

        if len(value) > MAX_COMMENT_CHARACTERS:

            raise XMLResourceLimitError(
                "XML comment exceeds permitted length."
            )

        if (
            context.total_comment_characters
            > MAX_TOTAL_COMMENT_CHARACTERS
        ):

            raise XMLResourceLimitError(
                "Aggregate XML comment limit exceeded."
            )

        inspect_unicode(
            value,
            context,
            context.current_path,
        )

        context.add_warning(
            code="XML_COMMENTS_NOT_EXTRACTED",
            message=(
                "XML comments were detected and inspected "
                "but are not included in normal extraction."
            ),
            source_path=context.current_path,
        )

    # ========================================================
    # PROCESSING INSTRUCTIONS
    # ========================================================

    def handle_processing_instruction(
        self,
        target,
        data,
    ) -> None:

        context = self.context

        context.processing_instructions += 1

        if (
            context.processing_instructions
            > MAX_PROCESSING_INSTRUCTIONS
        ):

            raise XMLResourceLimitError(
                "Maximum XML processing instructions exceeded."
            )

        if (
            len(target) + len(data)
            > MAX_PROCESSING_INSTRUCTION_CHARACTERS
        ):

            raise XMLResourceLimitError(
                "XML processing instruction is too long."
            )

        inspect_unicode(
            target,
            context,
            context.current_path,
            is_name=True,
        )

        inspect_unicode(
            data,
            context,
            context.current_path,
        )

        if target.casefold() == "xml-stylesheet":

            raise XMLProcessingInstructionError(
                "XML stylesheet processing is prohibited."
            )

        context.add_warning(
            code="XML_PROCESSING_INSTRUCTION_NOT_EXECUTED",
            message=(
                "An XML processing instruction was detected "
                "but was not executed."
            ),
            source_path=context.current_path,
        )

    # ========================================================
    # STREAMING PARSE
    # ========================================================

    def scan(
        self,
        file_bytes: bytes,
    ) -> XMLSecurityContext:

        try:

            for offset in range(
                0,
                len(file_bytes),
                PARSER_CHUNK_SIZE,
            ):

                chunk = file_bytes[
                    offset:
                    offset + PARSER_CHUNK_SIZE
                ]

                self.parser.Parse(
                    chunk,
                    False,
                )

            self.parser.Parse(
                b"",
                True,
            )

        except XMLSecurityError:

            raise

        except expat.ExpatError as exc:

            raise XMLStructureError(
                "Invalid or malformed XML structure."
            ) from exc

        except (
            RecursionError,
            MemoryError,
        ) as exc:

            raise XMLResourceLimitError(
                "XML security inspection exceeded resources."
            ) from exc

        except (
            ValueError,
            LookupError,
            UnicodeError,
        ) as exc:

            raise XMLStructureError(
                "Invalid XML content or encoding."
            ) from exc

        if not self.context.root_tag:

            raise XMLStructureError(
                "XML document has no root element."
            )

        if self.context.frames:

            raise XMLStructureError(
                "Unclosed XML elements detected."
            )

        return self.context


# ============================================================
# INDEPENDENT XML SECURITY VALIDATOR
# ============================================================

class XMLSecurityValidator:

    def validate(
        self,
        filename: str,
        file_bytes: bytes,
    ) -> XMLSecurityReport:

        normalized_filename = validate_xml_input(
            filename,
            file_bytes,
        )

        scanner = XMLSecurityScanner()

        context = scanner.scan(
            file_bytes
        )

        context.add_warning(
            code="XML_AUTHENTICITY_NOT_VERIFIED",
            message=(
                "XML document authenticity and origin "
                "have not been independently verified."
            ),
        )

        return XMLSecurityReport(
            filename=normalized_filename,
            file_hash=hashlib.sha256(
                file_bytes
            ).hexdigest(),
            file_size_bytes=len(file_bytes),
            declared_encoding=context.declared_encoding,
            xml_version=context.xml_version,
            root_tag=context.root_tag,
            total_elements=context.total_elements,
            maximum_depth=context.maximum_depth,
            total_attributes=context.total_attributes,
            maximum_attributes_per_element=(
                context.maximum_attributes_per_element
            ),
            total_text_characters=(
                context.total_text_characters
            ),
            namespace_declarations=(
                context.namespace_declarations
            ),
            unique_namespaces=tuple(
                sorted(context.namespaces)
            ),
            total_comments=context.total_comments,
            total_comment_characters=(
                context.total_comment_characters
            ),
            processing_instructions=(
                context.processing_instructions
            ),
            external_resources_detected=(
                context.external_resources_detected
            ),
            invisible_characters_detected=(
                context.invisible_characters_detected
            ),
            unsafe_controls_detected=(
                context.unsafe_controls_detected
            ),
            digital_signature_detected=(
                context.digital_signature_detected
            ),
            warnings=tuple(context.warnings),
            security_passed=True,
        )


# ============================================================
# SINGLETON
# ============================================================

xml_security_validator = XMLSecurityValidator()


# ============================================================
# PUBLIC SECURITY INTERFACE
# ============================================================

def validate_xml_security(
    filename: str,
    file_bytes: bytes,
) -> XMLSecurityReport:

    return xml_security_validator.validate(
        filename,
        file_bytes,
    )