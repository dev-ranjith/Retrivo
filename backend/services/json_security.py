from __future__ import annotations

import json
import re
import unicodedata

from dataclasses import dataclass, field

from backend.models.document import DocumentFormat

from backend.services.document_validator import (
    UnsafeDocumentError,
    UnsupportedDocumentError,
    validate_document,
    decode_document_text,
)


# ============================================================
# SECURITY RESOURCE LIMITS
# ============================================================

MAX_JSON_DEPTH = 64
MAX_JSON_NODES = 20000

MAX_OBJECT_KEYS = 5000
MAX_ARRAY_ITEMS = 10000
MAX_TOTAL_KEYS = 20000

MAX_KEY_CHARACTERS = 1000
MAX_STRING_CHARACTERS = 50000
MAX_TOTAL_STRING_CHARACTERS = 2000000

MAX_NUMBER_CHARACTERS = 256
MAX_NUMERIC_EXPONENT = 1000
MAX_TOTAL_NUMBER_CHARACTERS = 500000

MAX_SOURCE_PATH_CHARACTERS = 2000
MAX_SECURITY_WARNINGS = 100

MAX_ENCODED_STRING_CHARACTERS = 600000


# ============================================================
# JSON GRAMMAR
# ============================================================

JSON_WHITESPACE = " \t\r\n"

JSON_NUMBER_PATTERN = re.compile(
    r"-?(?:0|[1-9][0-9]*)"
    r"(?:\.[0-9]+)?"
    r"(?:[eE][+-]?[0-9]+)?"
)

JSON_EXPONENT_PATTERN = re.compile(
    r"[eE]([+-]?[0-9]+)$"
)

HEX_CHARACTERS = frozenset(
    "0123456789abcdefABCDEF"
)

VALID_STRING_ESCAPES = frozenset(
    '"\\/bfnrtu'
)


# ============================================================
# SECURITY EXCEPTIONS
# ============================================================

class JSONSecurityError(UnsafeDocumentError):
    pass


class JSONResourceLimitError(JSONSecurityError):
    pass


class JSONStructureError(JSONSecurityError):
    pass


class JSONDuplicateKeyError(JSONStructureError):
    pass


class JSONNumberSecurityError(JSONStructureError):
    pass


class JSONUnicodeSecurityError(JSONStructureError):
    pass


# ============================================================
# SECURITY REPORT MODELS
# ============================================================

@dataclass(frozen=True)
class JSONSecurityWarning:

    code: str

    message: str

    source_path: str


@dataclass(frozen=True)
class JSONSecurityReport:

    filename: str

    file_hash: str

    file_size_bytes: int

    detected_encoding: str

    root_type: str

    total_nodes: int

    maximum_depth: int

    total_objects: int

    total_arrays: int

    total_keys: int

    total_strings: int

    total_numbers: int

    total_booleans: int

    total_nulls: int

    total_string_characters: int

    total_number_characters: int

    maximum_object_keys: int

    maximum_array_items: int

    invisible_characters_detected: bool

    unsafe_controls_detected: bool

    warnings: tuple[JSONSecurityWarning, ...]

    security_passed: bool = True


# ============================================================
# SECURITY CONTEXT
# ============================================================

@dataclass
class JSONSecurityContext:

    root_type: str = ""

    total_nodes: int = 0

    maximum_depth: int = 0

    total_objects: int = 0

    total_arrays: int = 0

    total_keys: int = 0

    total_strings: int = 0

    total_numbers: int = 0

    total_booleans: int = 0

    total_nulls: int = 0

    total_string_characters: int = 0

    total_number_characters: int = 0

    maximum_object_keys: int = 0

    maximum_array_items: int = 0

    invisible_characters_detected: bool = False

    unsafe_controls_detected: bool = False

    warnings: list[JSONSecurityWarning] = field(
        default_factory=list
    )

    warning_keys: set[str] = field(
        default_factory=set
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

            raise JSONResourceLimitError(
                "JSON security warning limit exceeded."
            )

        self.warning_keys.add(code)

        self.warnings.append(
            JSONSecurityWarning(
                code=code,
                message=message,
                source_path=source_path,
            )
        )

    def count_node(self) -> None:

        self.total_nodes += 1

        if self.total_nodes > MAX_JSON_NODES:

            raise JSONResourceLimitError(
                "JSON document contains too many nodes."
            )

    def count_container_depth(
        self,
        depth: int,
    ) -> None:

        if depth > MAX_JSON_DEPTH:

            raise JSONResourceLimitError(
                "JSON nesting depth exceeds the supported limit."
            )

        self.maximum_depth = max(
            self.maximum_depth,
            depth,
        )

    def count_key(self) -> None:

        self.total_keys += 1

        if self.total_keys > MAX_TOTAL_KEYS:

            raise JSONResourceLimitError(
                "JSON aggregate key limit exceeded."
            )

    def count_string(
        self,
        value: str,
    ) -> None:

        self.total_strings += 1

        self.total_string_characters += len(value)

        if (
            self.total_string_characters
            > MAX_TOTAL_STRING_CHARACTERS
        ):

            raise JSONResourceLimitError(
                "JSON aggregate string limit exceeded."
            )

    def count_number(
        self,
        value: str,
    ) -> None:

        self.total_numbers += 1

        self.total_number_characters += len(value)

        if (
            self.total_number_characters
            > MAX_TOTAL_NUMBER_CHARACTERS
        ):

            raise JSONResourceLimitError(
                "JSON aggregate numeric limit exceeded."
            )


# ============================================================
# UNICODE SECURITY UTILITIES
# ============================================================

def contains_invalid_unicode(
    value: str,
) -> bool:

    return any(
        unicodedata.category(character) == "Cs"
        for character in value
    )


def contains_unsafe_controls(
    value: str,
) -> bool:

    return any(
        unicodedata.category(character) == "Cc"
        and character not in "\n\r\t"
        for character in value
    )


def contains_invisible_characters(
    value: str,
) -> bool:

    return any(
        unicodedata.category(character) == "Cf"
        for character in value
    )


def normalize_json_key(
    value: str,
) -> str:

    return unicodedata.normalize(
        "NFC",
        value,
    )


# ============================================================
# JSON POINTER SECURITY
# ============================================================

def escape_json_pointer(
    value: str,
) -> str:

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
# NUMERIC SECURITY
# ============================================================

def validate_json_number(
    value: str,
) -> None:

    if len(value) > MAX_NUMBER_CHARACTERS:

        raise JSONResourceLimitError(
            "JSON numeric value exceeds the supported length."
        )

    if JSON_NUMBER_PATTERN.fullmatch(value) is None:

        raise JSONNumberSecurityError(
            "Invalid JSON numeric representation."
        )

    exponent_match = JSON_EXPONENT_PATTERN.search(
        value
    )

    if exponent_match is None:

        return

    exponent_text = exponent_match.group(1)

    unsigned_exponent = (
        exponent_text
        .lstrip("+-")
        .lstrip("0")
    )

    if not unsigned_exponent:

        return

    if len(unsigned_exponent) > len(
        str(MAX_NUMERIC_EXPONENT)
    ):

        raise JSONNumberSecurityError(
            "JSON numeric exponent exceeds the supported limit."
        )

    exponent = int(unsigned_exponent)

    if exponent > MAX_NUMERIC_EXPONENT:

        raise JSONNumberSecurityError(
            "JSON numeric exponent exceeds the supported limit."
        )


# ============================================================
# STRING SECURITY
# ============================================================

def inspect_json_string(
    value: str,
    source_path: str,
    context: JSONSecurityContext,
    *,
    is_key: bool = False,
) -> None:

    limit = (
        MAX_KEY_CHARACTERS
        if is_key
        else MAX_STRING_CHARACTERS
    )

    if len(value) > limit:

        raise JSONResourceLimitError(
            "Decoded JSON string exceeds the supported limit."
        )

    if contains_invalid_unicode(value):

        raise JSONUnicodeSecurityError(
            "JSON contains an invalid Unicode surrogate."
        )

    if contains_unsafe_controls(value):

        context.unsafe_controls_detected = True

        if is_key:

            raise JSONUnicodeSecurityError(
                "JSON key contains unsafe control characters."
            )

        context.add_warning(
            "JSON_UNSAFE_TEXT_CONTROLS",
            "JSON contains unsafe text control characters.",
            source_path,
        )

    if contains_invisible_characters(value):

        context.invisible_characters_detected = True

        context.add_warning(
            "JSON_INVISIBLE_TEXT_CHARACTERS",
            "JSON contains invisible Unicode formatting characters.",
            source_path,
        )

    context.count_string(value)


# ============================================================
# BOUNDED JSON SECURITY SCANNER
# ============================================================

class JSONSecurityScanner:

    def __init__(
        self,
        text: str,
    ):

        self.text = text

        self.length = len(text)

        self.position = 0

        self.context = JSONSecurityContext()

    # --------------------------------------------------------
    # BASIC SCANNER UTILITIES
    # --------------------------------------------------------

    def skip_whitespace(self) -> None:

        while (
            self.position < self.length
            and self.text[self.position] in JSON_WHITESPACE
        ):

            self.position += 1

    def peek(self) -> str:

        if self.position >= self.length:

            return ""

        return self.text[self.position]

    def expect(
        self,
        expected: str,
    ) -> None:

        if self.peek() != expected:

            raise JSONStructureError(
                f"Unexpected JSON token at position "
                f"{self.position}."
            )

        self.position += 1

    def consume_literal(
        self,
        literal: str,
    ) -> None:

        if not self.text.startswith(
            literal,
            self.position,
        ):

            raise JSONStructureError(
                f"Invalid JSON literal at position "
                f"{self.position}."
            )

        self.position += len(literal)

    # --------------------------------------------------------
    # BOUNDED STRING SCANNING
    # --------------------------------------------------------

    def scan_string(
        self,
        *,
        is_key: bool = False,
    ) -> str:

        start = self.position

        self.expect('"')

        encoded_limit = min(
            MAX_ENCODED_STRING_CHARACTERS,
            (
                MAX_KEY_CHARACTERS
                if is_key
                else MAX_STRING_CHARACTERS
            ) * 12,
        )

        while self.position < self.length:

            if (
                self.position - start - 1
                > encoded_limit
            ):

                raise JSONResourceLimitError(
                    "Encoded JSON string exceeds the supported limit."
                )

            character = self.text[self.position]

            if character == '"':

                self.position += 1

                token = self.text[
                    start:self.position
                ]

                try:

                    decoded = json.loads(
                        token,
                        strict=True,
                    )

                except (
                    json.JSONDecodeError,
                    ValueError,
                ) as exc:

                    raise JSONStructureError(
                        "Invalid JSON string."
                    ) from exc

                if not isinstance(decoded, str):

                    raise JSONStructureError(
                        "Unexpected JSON string representation."
                    )

                return decoded

            if ord(character) < 32:

                raise JSONUnicodeSecurityError(
                    "Unescaped control character in JSON string."
                )

            if character == "\\":

                self.position += 1

                if self.position >= self.length:

                    raise JSONStructureError(
                        "Incomplete JSON string escape."
                    )

                escaped = self.text[self.position]

                if escaped not in VALID_STRING_ESCAPES:

                    raise JSONStructureError(
                        "Invalid JSON string escape."
                    )

                if escaped == "u":

                    hex_start = self.position + 1

                    hex_end = hex_start + 4

                    if hex_end > self.length:

                        raise JSONStructureError(
                            "Incomplete JSON Unicode escape."
                        )

                    hex_value = self.text[
                        hex_start:hex_end
                    ]

                    if any(
                        item not in HEX_CHARACTERS
                        for item in hex_value
                    ):

                        raise JSONStructureError(
                            "Invalid JSON Unicode escape."
                        )

                    self.position = hex_end

                    continue

                self.position += 1

                continue

            self.position += 1

        raise JSONStructureError(
            "Unterminated JSON string."
        )

    # --------------------------------------------------------
    # BOUNDED NUMBER SCANNING
    # --------------------------------------------------------

    def scan_number(self) -> None:

        start = self.position

        while self.position < self.length:

            character = self.text[self.position]

            if character not in "0123456789.eE+-":

                break

            self.position += 1

            if (
                self.position - start
                > MAX_NUMBER_CHARACTERS
            ):

                raise JSONResourceLimitError(
                    "JSON number exceeds the supported length."
                )

        value = self.text[
            start:self.position
        ]

        validate_json_number(value)

        self.context.count_number(value)

    # --------------------------------------------------------
    # OBJECT SECURITY
    # --------------------------------------------------------

    def scan_object(
        self,
        source_path: str,
        depth: int,
    ) -> None:

        self.context.count_container_depth(depth)

        self.context.total_objects += 1

        self.expect("{")

        self.skip_whitespace()

        if self.peek() == "}":

            self.position += 1

            return

        keys = set()

        normalized_keys = set()

        object_key_count = 0

        while True:

            self.skip_whitespace()

            if self.peek() != '"':

                raise JSONStructureError(
                    "JSON object key must be a string."
                )

            object_key_count += 1

            if object_key_count > MAX_OBJECT_KEYS:

                raise JSONResourceLimitError(
                    "JSON object contains too many keys."
                )

            self.context.count_key()

            self.context.maximum_object_keys = max(
                self.context.maximum_object_keys,
                object_key_count,
            )

            key = self.scan_string(
                is_key=True,
            )

            if len(key) > MAX_KEY_CHARACTERS:

                raise JSONResourceLimitError(
                    "JSON key exceeds the supported limit."
                )

            key_path = create_source_path(
                source_path,
                key,
            )

            inspect_json_string(
                key,
                key_path,
                self.context,
                is_key=True,
            )

            if key in keys:

                raise JSONDuplicateKeyError(
                    "Duplicate JSON object key detected."
                )

            normalized_key = normalize_json_key(
                key
            )

            if normalized_key in normalized_keys:

                raise JSONDuplicateKeyError(
                    "Unicode-equivalent JSON keys detected."
                )

            keys.add(key)

            normalized_keys.add(normalized_key)

            self.skip_whitespace()

            self.expect(":")

            self.scan_value(
                key_path,
                depth,
            )

            self.skip_whitespace()

            delimiter = self.peek()

            if delimiter == "}":

                self.position += 1

                return

            if delimiter != ",":

                raise JSONStructureError(
                    "Expected a JSON object delimiter."
                )

            self.position += 1

            self.skip_whitespace()

            if self.peek() == "}":

                raise JSONStructureError(
                    "Trailing comma in JSON object."
                )

    # --------------------------------------------------------
    # ARRAY SECURITY
    # --------------------------------------------------------

    def scan_array(
        self,
        source_path: str,
        depth: int,
    ) -> None:

        self.context.count_container_depth(depth)

        self.context.total_arrays += 1

        self.expect("[")

        self.skip_whitespace()

        if self.peek() == "]":

            self.position += 1

            return

        item_count = 0

        while True:

            if item_count >= MAX_ARRAY_ITEMS:

                raise JSONResourceLimitError(
                    "JSON array contains too many items."
                )

            item_path = create_source_path(
                source_path,
                str(item_count),
            )

            item_count += 1

            self.context.maximum_array_items = max(
                self.context.maximum_array_items,
                item_count,
            )

            self.scan_value(
                item_path,
                depth,
            )

            self.skip_whitespace()

            delimiter = self.peek()

            if delimiter == "]":

                self.position += 1

                return

            if delimiter != ",":

                raise JSONStructureError(
                    "Expected a JSON array delimiter."
                )

            self.position += 1

            self.skip_whitespace()

            if self.peek() == "]":

                raise JSONStructureError(
                    "Trailing comma in JSON array."
                )

    # --------------------------------------------------------
    # JSON VALUE SECURITY
    # --------------------------------------------------------

    def scan_value(
        self,
        source_path: str,
        depth: int,
    ) -> str:

        self.skip_whitespace()

        character = self.peek()

        if not character:

            raise JSONStructureError(
                "Unexpected end of JSON document."
            )

        self.context.count_node()

        if character == "{":

            self.scan_object(
                source_path,
                depth + 1,
            )

            return "object"

        if character == "[":

            self.scan_array(
                source_path,
                depth + 1,
            )

            return "array"

        if character == '"':

            value = self.scan_string()

            inspect_json_string(
                value,
                source_path,
                self.context,
            )

            return "string"

        if any(
            self.text.startswith(
                constant,
                self.position,
            )
            for constant in (
                "NaN",
                "Infinity",
                "-Infinity",
            )
        ):

            raise JSONNumberSecurityError(
                "Non-finite JSON numeric values are prohibited."
            )

        if (
            character == "-"
            or character in "0123456789"
        ):

            self.scan_number()

            return "number"

        if character == "t":

            self.consume_literal("true")

            self.context.total_booleans += 1

            return "boolean"

        if character == "f":

            self.consume_literal("false")

            self.context.total_booleans += 1

            return "boolean"

        if character == "n":

            self.consume_literal("null")

            self.context.total_nulls += 1

            return "null"

        raise JSONStructureError(
            f"Invalid JSON value at position "
            f"{self.position}."
        )

    # --------------------------------------------------------
    # COMPLETE DOCUMENT SCANNING
    # --------------------------------------------------------

    def scan(self) -> JSONSecurityContext:

        self.skip_whitespace()

        if self.position >= self.length:

            raise JSONStructureError(
                "JSON document is empty."
            )

        self.context.root_type = self.scan_value(
            "",
            0,
        )

        self.skip_whitespace()

        if self.position != self.length:

            raise JSONStructureError(
                "Unexpected content after the JSON root value."
            )

        return self.context


# ============================================================
# INDEPENDENT JSON SECURITY VALIDATOR
# ============================================================

class JSONSecurityValidator:

    def validate(
        self,
        filename: str,
        file_bytes: bytes,
    ) -> JSONSecurityReport:

        validation = validate_document(
            filename,
            file_bytes,
        )

        if validation.document_format != DocumentFormat.JSON:

            raise UnsupportedDocumentError(
                "JSON security validator only supports JSON documents."
            )

        text, encoding = decode_document_text(
            file_bytes
        )

        try:

            scanner = JSONSecurityScanner(
                text
            )

            context = scanner.scan()

        except JSONSecurityError:

            raise

        except (
            RecursionError,
            MemoryError,
        ) as exc:

            raise JSONResourceLimitError(
                "JSON security validation exceeded available resources."
            ) from exc

        except Exception as exc:

            raise JSONStructureError(
                "JSON security validation failed."
            ) from exc

        context.add_warning(
            "JSON_AUTHENTICITY_NOT_VERIFIED",
            "JSON document authenticity has not been independently verified.",
        )

        return JSONSecurityReport(
            filename=validation.filename,
            file_hash=validation.file_hash,
            file_size_bytes=validation.file_size_bytes,
            detected_encoding=encoding,
            root_type=context.root_type,
            total_nodes=context.total_nodes,
            maximum_depth=context.maximum_depth,
            total_objects=context.total_objects,
            total_arrays=context.total_arrays,
            total_keys=context.total_keys,
            total_strings=context.total_strings,
            total_numbers=context.total_numbers,
            total_booleans=context.total_booleans,
            total_nulls=context.total_nulls,
            total_string_characters=(
                context.total_string_characters
            ),
            total_number_characters=(
                context.total_number_characters
            ),
            maximum_object_keys=(
                context.maximum_object_keys
            ),
            maximum_array_items=(
                context.maximum_array_items
            ),
            invisible_characters_detected=(
                context.invisible_characters_detected
            ),
            unsafe_controls_detected=(
                context.unsafe_controls_detected
            ),
            warnings=tuple(context.warnings),
            security_passed=True,
        )


# ============================================================
# SHARED SECURITY VALIDATOR
# ============================================================

json_security_validator = JSONSecurityValidator()


# ============================================================
# PUBLIC SECURITY VALIDATION
# ============================================================

def validate_json_security(
    filename: str,
    file_bytes: bytes,
) -> JSONSecurityReport:

    return json_security_validator.validate(
        filename,
        file_bytes,
    )