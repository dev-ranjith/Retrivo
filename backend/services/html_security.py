
from __future__ import annotations

import re
import unicodedata

from dataclasses import dataclass, field
from html.parser import HTMLParser
from urllib.parse import unquote

from backend.models.document import DocumentFormat

from backend.services.document_validator import (
    validate_document,
    decode_document_text,
    UnsafeDocumentError,
    UnsupportedDocumentError,
)


# ============================================================
# SECURITY RESOURCE LIMITS
# ============================================================

MAX_HTML_TAGS = 50000
MAX_HTML_DEPTH = 100
MAX_ATTRIBUTES_PER_TAG = 100
MAX_TOTAL_ATTRIBUTES = 100000
MAX_ATTRIBUTE_CHARACTERS = 20000
MAX_TOTAL_ATTRIBUTE_CHARACTERS = 1000000
MAX_TEXT_CHARACTERS = 2000000
MAX_COMMENT_CHARACTERS = 100000
MAX_TABLES = 50
MAX_TOTAL_TABLE_ROWS = 5000
MAX_TOTAL_TABLE_CELLS = 20000
MAX_TOTAL_TABLE_CHARACTERS = 500000
MAX_TABLE_COLUMNS = 100
MAX_CELL_CHARACTERS = 5000
MAX_SECURITY_WARNINGS = 100
MAX_URI_CHARACTERS = 10000


# ============================================================
# SECURITY CONSTANTS
# ============================================================

VOID_TAGS = frozenset({
    "area", "base", "br", "col",
    "embed", "hr", "img", "input",
    "link", "meta", "param", "source",
    "track", "wbr",
})

ACTIVE_TAGS = frozenset({
    "script",
    "iframe",
    "object",
    "embed",
    "form",
    "applet",
})

COMPLEX_TAGS = frozenset({
    "svg",
    "math",
    "canvas",
    "template",
    "noscript",
    "video",
    "audio",
    "picture",
    "input",
    "textarea",
    "select",
})

RESOURCE_ATTRIBUTES = frozenset({
    "href",
    "src",
    "srcset",
    "action",
    "formaction",
    "background",
    "poster",
    "data",
    "cite",
    "longdesc",
    "manifest",
    "ping",
    "xlink:href",
    "codebase",
    "archive",
})

BLOCKED_URI_SCHEMES = frozenset({
    "javascript",
    "vbscript",
    "file",
    "filesystem",
    "blob",
    "data",
})

HIDDEN_STYLE_PATTERN = re.compile(
    r"(?:display\s*:\s*none|"
    r"visibility\s*:\s*(?:hidden|collapse)|"
    r"opacity\s*:\s*0(?:\s|;|$)|"
    r"content-visibility\s*:\s*hidden)",
    re.IGNORECASE,
)

CSS_COMMENT_PATTERN = re.compile(
    r"/\*.*?\*/",
    re.DOTALL,
)

URI_SCHEME_PATTERN = re.compile(
    r"^([a-z][a-z0-9+.-]*):",
    re.IGNORECASE,
)


# ============================================================
# SECURITY EXCEPTIONS
# ============================================================

class HTMLSecurityError(UnsafeDocumentError):
    pass


class HTMLResourceLimitError(HTMLSecurityError):
    pass


class HTMLStructureError(HTMLSecurityError):
    pass


class HTMLAttributeSecurityError(HTMLSecurityError):
    pass


class HTMLURISecurityError(HTMLSecurityError):
    pass


class HTMLEmbeddedContentError(HTMLSecurityError):
    pass


# ============================================================
# SECURITY REPORT MODELS
# ============================================================

@dataclass(frozen=True)
class HTMLSecurityWarning:

    code: str
    message: str
    source_path: str


@dataclass(frozen=True)
class HTMLSecurityReport:

    filename: str
    file_hash: str
    file_size_bytes: int
    detected_encoding: str

    total_tags: int
    maximum_depth: int

    total_attributes: int
    total_attribute_characters: int

    total_text_characters: int
    total_comment_characters: int

    table_count: int
    table_rows: int
    table_cells: int
    table_characters: int

    active_content_detected: bool
    external_resources_detected: bool
    hidden_content_detected: bool
    embedded_content_detected: bool
    css_detected: bool

    warnings: tuple[
        HTMLSecurityWarning, ...
    ]

    security_passed: bool = True


# ============================================================
# INTERNAL SECURITY CONTEXT
# ============================================================

@dataclass
class HTMLSecurityContext:

    total_tags: int = 0
    maximum_depth: int = 0

    total_attributes: int = 0
    total_attribute_characters: int = 0

    total_text_characters: int = 0
    total_comment_characters: int = 0

    table_count: int = 0
    table_rows: int = 0
    table_cells: int = 0
    table_characters: int = 0

    active_content_detected: bool = False
    external_resources_detected: bool = False
    hidden_content_detected: bool = False
    embedded_content_detected: bool = False
    css_detected: bool = False

    warnings: list[
        HTMLSecurityWarning
    ] = field(default_factory=list)

    warning_keys: set[str] = field(
        default_factory=set
    )

    def add_warning(
        self,
        code: str,
        message: str,
        source_path: str,
    ) -> None:

        if code in self.warning_keys:
            return

        if len(self.warnings) >= MAX_SECURITY_WARNINGS:

            raise HTMLResourceLimitError(
                "HTML security warning limit exceeded."
            )

        self.warning_keys.add(code)

        self.warnings.append(
            HTMLSecurityWarning(
                code=code,
                message=message,
                source_path=source_path,
            )
        )


# ============================================================
# SECURITY NORMALIZATION
# ============================================================

def contains_unsafe_controls(
    value: str,
) -> bool:

    return any(
        unicodedata.category(character) == "Cc"
        and character not in "\r\n\t"
        for character in value
    )


def contains_invisible_characters(
    value: str,
) -> bool:

    return any(
        unicodedata.category(character) == "Cf"
        for character in value
    )


def normalize_security_value(
    value: str,
) -> str:

    value = unicodedata.normalize(
        "NFKC",
        value,
    )

    value = "".join(
        character
        for character in value
        if (
            unicodedata.category(character)
            not in {"Cc", "Cf"}
            and not character.isspace()
        )
    )

    return value.casefold()


def normalize_security_uri(
    value: str,
) -> str:

    if not isinstance(value, str):

        raise HTMLURISecurityError(
            "HTML resource URI must be text."
        )

    if len(value) > MAX_URI_CHARACTERS:

        raise HTMLResourceLimitError(
            "HTML resource URI exceeds its length limit."
        )

    normalized = value

    # Bounded decoding detects common encoded forms.
    # It does not resolve or access the URI.

    for _ in range(3):

        decoded = unquote(
            normalized,
            encoding="utf-8",
            errors="replace",
        )

        if decoded == normalized:
            break

        normalized = decoded

    return normalize_security_value(
        normalized
    )


def get_uri_scheme(
    value: str,
) -> str | None:

    normalized = normalize_security_uri(
        value
    )

    match = URI_SCHEME_PATTERN.match(
        normalized
    )

    if match is None:
        return None

    return match.group(1).casefold()


def is_unsafe_uri(
    value: str,
) -> bool:

    return (
        get_uri_scheme(value)
        in BLOCKED_URI_SCHEMES
    )


def is_embedded_uri(
    value: str,
) -> bool:

    return get_uri_scheme(value) in {
        "data",
        "blob",
    }


def is_explicitly_hidden(
    attributes: dict[str, str | None],
) -> bool:

    if "hidden" in attributes:
        return True

    aria_hidden = str(
        attributes.get("aria-hidden") or ""
    ).strip().casefold()

    if aria_hidden == "true":
        return True

    style = str(
        attributes.get("style") or ""
    )

    style = unicodedata.normalize(
        "NFKC",
        style,
    )

    style = CSS_COMMENT_PATTERN.sub(
        "",
        style,
    )

    return bool(
        HIDDEN_STYLE_PATTERN.search(style)
    )


# ============================================================
# INTERNAL STRUCTURE TRACKING
# ============================================================

@dataclass
class HTMLSecurityFrame:

    tag: str

    cell_characters: int = 0

    row_columns: int = 0


# ============================================================
# STATIC HTML SECURITY PARSER
# ============================================================

class HTMLSecurityParser(HTMLParser):

    def __init__(
        self,
        context: HTMLSecurityContext,
    ):

        super().__init__(
            convert_charrefs=True
        )

        self.context = context

        self.stack: list[
            HTMLSecurityFrame
        ] = []

    def source_path(self) -> str:

        line, column = self.getpos()

        return (
            f"html/line/{line}"
            f"/column/{column + 1}"
        )

    def warn(
        self,
        code: str,
        message: str,
    ) -> None:

        self.context.add_warning(
            code,
            message,
            self.source_path(),
        )

    def count_tag(self) -> None:

        self.context.total_tags += 1

        if (
            self.context.total_tags
            > MAX_HTML_TAGS
        ):

            raise HTMLResourceLimitError(
                "HTML exceeds its tag limit."
            )

    def inspect_uri(
        self,
        value: str,
    ) -> None:

        if not value.strip():
            return

        self.context.external_resources_detected = True

        self.warn(
            "HTML_RESOURCES_NOT_LOADED",
            "HTML resource references were not accessed.",
        )

        if is_embedded_uri(value):

            self.context.embedded_content_detected = True

            raise HTMLEmbeddedContentError(
                "Embedded data or blob URI detected."
            )

        if is_unsafe_uri(value):

            raise HTMLURISecurityError(
                "Unsafe HTML resource URI detected."
            )

    def inspect_resource_attribute(
        self,
        name: str,
        value: str,
    ) -> None:

        if name == "srcset":

            normalized = normalize_security_uri(
                value
            )

            # Detect blocked schemes anywhere in
            # the candidate list before splitting.

            if re.search(
                r"(?:data|blob):",
                normalized,
            ):

                self.context.embedded_content_detected = True

                raise HTMLEmbeddedContentError(
                    "Embedded srcset payload detected."
                )

            if re.search(
                r"(?:javascript|vbscript|"
                r"file|filesystem):",
                normalized,
            ):

                raise HTMLURISecurityError(
                    "Unsafe srcset resource detected."
                )

            self.context.external_resources_detected = True

            self.warn(
                "HTML_RESOURCES_NOT_LOADED",
                "Image resource candidates were not loaded.",
            )

            return

        if name in {"ping", "archive"}:

            for candidate in value.split():

                self.inspect_uri(
                    candidate
                )

            return

        self.inspect_uri(value)

    def inspect_attributes(
        self,
        tag: str,
        attrs: list[
            tuple[str, str | None]
        ],
    ) -> dict[str, str | None]:

        if len(attrs) > MAX_ATTRIBUTES_PER_TAG:

            raise HTMLResourceLimitError(
                "HTML element has too many attributes."
            )

        self.context.total_attributes += len(
            attrs
        )

        if (
            self.context.total_attributes
            > MAX_TOTAL_ATTRIBUTES
        ):

            raise HTMLResourceLimitError(
                "HTML exceeds its total attribute limit."
            )

        attributes = {}

        for raw_name, raw_value in attrs:

            name = raw_name.casefold()

            value = (
                raw_value
                if raw_value is not None
                else ""
            )

            if name in attributes:

                raise HTMLAttributeSecurityError(
                    "Duplicate HTML attribute detected."
                )

            attributes[name] = raw_value

            if len(value) > MAX_ATTRIBUTE_CHARACTERS:

                raise HTMLResourceLimitError(
                    "HTML attribute exceeds its length limit."
                )

            self.context.total_attribute_characters += (
                len(name) + len(value)
            )

            if (
                self.context.total_attribute_characters
                > MAX_TOTAL_ATTRIBUTE_CHARACTERS
            ):

                raise HTMLResourceLimitError(
                    "HTML exceeds its aggregate attribute limit."
                )

            if contains_unsafe_controls(name):

                raise HTMLAttributeSecurityError(
                    "Unsafe HTML attribute name detected."
                )

            if contains_unsafe_controls(value):

                raise HTMLAttributeSecurityError(
                    "Unsafe HTML attribute characters detected."
                )

            normalized_name = normalize_security_value(
                name
            )

            if normalized_name != name:

                self.warn(
                    "HTML_OBFUSCATED_ATTRIBUTE",
                    "An attribute name required security normalization.",
                )

            if normalized_name.startswith("on"):

                self.context.active_content_detected = True

                self.warn(
                    "HTML_ACTIVE_CONTENT",
                    "HTML event handlers were not executed.",
                )

            if normalized_name == "srcdoc":

                self.context.embedded_content_detected = True

                raise HTMLEmbeddedContentError(
                    "Embedded HTML srcdoc content detected."
                )

            if normalized_name in RESOURCE_ATTRIBUTES:

                self.inspect_resource_attribute(
                    normalized_name,
                    value,
                )

            if normalized_name == "style":

                self.context.css_detected = True

                self.warn(
                    "HTML_CSS_NOT_EVALUATED",
                    "Inline CSS was not rendered or executed.",
                )

                normalized_style = (
                    normalize_security_value(
                        CSS_COMMENT_PATTERN.sub(
                            "",
                            value,
                        )
                    )
                )

                if any(
                    marker in normalized_style
                    for marker in (
                        "expression(",
                        "javascript:",
                        "vbscript:",
                        "-moz-binding:",
                        "behavior:",
                    )
                ):

                    self.context.active_content_detected = True

                    self.warn(
                        "HTML_SUSPICIOUS_CSS",
                        "Potentially active CSS was detected.",
                    )

                if any(
                    marker in normalized_style
                    for marker in (
                        "url(",
                        "@import",
                    )
                ):

                    self.context.external_resources_detected = True

                    self.warn(
                        "HTML_CSS_RESOURCES_NOT_LOADED",
                        "CSS resource references were not loaded.",
                    )

            if normalized_name == "class":

                self.context.css_detected = True

                self.warn(
                    "HTML_CSS_NOT_EVALUATED",
                    "CSS class visibility was not evaluated.",
                )

        return attributes

    def inspect_table_structure(
        self,
        tag: str,
        attributes: dict,
    ) -> None:

        if tag == "table":

            self.context.table_count += 1

            if (
                self.context.table_count
                > MAX_TABLES
            ):

                raise HTMLResourceLimitError(
                    "HTML exceeds its table count limit."
                )

            if any(
                frame.tag == "table"
                for frame in self.stack
            ):

                self.warn(
                    "HTML_NESTED_TABLE",
                    "Nested HTML table detected.",
                )

        elif tag == "tr":

            self.context.table_rows += 1

            if (
                self.context.table_rows
                > MAX_TOTAL_TABLE_ROWS
            ):

                raise HTMLResourceLimitError(
                    "HTML exceeds its aggregate table row limit."
                )

        elif tag in {"td", "th"}:

            self.context.table_cells += 1

            if (
                self.context.table_cells
                > MAX_TOTAL_TABLE_CELLS
            ):

                raise HTMLResourceLimitError(
                    "HTML exceeds its aggregate table cell limit."
                )

            for frame in reversed(self.stack):

                if frame.tag == "tr":

                    frame.row_columns += 1

                    if (
                        frame.row_columns
                        > MAX_TABLE_COLUMNS
                    ):

                        raise HTMLResourceLimitError(
                            "HTML table row exceeds its column limit."
                        )

                    break

                if frame.tag == "table":
                    break

            for name in {
                "rowspan",
                "colspan",
            }:

                if name not in attributes:
                    continue

                value = str(
                    attributes[name] or ""
                ).strip()

                if (
                    not re.fullmatch(
                        r"[0-9]{1,6}",
                        value,
                    )
                ):

                    raise HTMLStructureError(
                        "Invalid HTML table span."
                    )

                span = int(value)

                if span < 1:

                    raise HTMLStructureError(
                        "Unsupported HTML table span."
                    )

                limit = (
                    MAX_TABLE_COLUMNS
                    if name == "colspan"
                    else MAX_TOTAL_TABLE_ROWS
                )

                if span > limit:

                    raise HTMLResourceLimitError(
                        "HTML table span exceeds its limit."
                    )

                if span != 1:

                    self.warn(
                        "HTML_MERGED_TABLE_CELLS",
                        "Merged table cells require interpretation.",
                    )

    def handle_starttag(
        self,
        tag,
        attrs,
    ):

        self.count_tag()

        tag = tag.casefold()

        normalized_tag = normalize_security_value(
            tag
        )

        if normalized_tag != tag:

            self.warn(
                "HTML_OBFUSCATED_TAG",
                "An HTML tag required security normalization.",
            )

        attributes = self.inspect_attributes(
            tag,
            attrs,
        )

        if normalized_tag in ACTIVE_TAGS:

            self.context.active_content_detected = True

            self.warn(
                "HTML_ACTIVE_CONTENT",
                "Active HTML elements were not executed.",
            )

        if normalized_tag in COMPLEX_TAGS:

            self.warn(
                "HTML_COMPLEX_CONTENT",
                "Complex HTML content requires additional interpretation.",
            )

        if normalized_tag in {
            "style",
            "link",
        }:

            self.context.css_detected = True

            self.warn(
                "HTML_CSS_NOT_EVALUATED",
                "HTML stylesheets were not evaluated.",
            )

        if normalized_tag == "img":

            self.warn(
                "HTML_IMAGE_NOT_EXTRACTED",
                "HTML image content was not visually analyzed.",
            )

        if normalized_tag == "base":

            self.warn(
                "HTML_BASE_URI_IGNORED",
                "HTML base URI was not applied.",
            )

        if is_explicitly_hidden(attributes):

            self.context.hidden_content_detected = True

            self.warn(
                "HTML_HIDDEN_CONTENT",
                "Explicitly hidden HTML content was detected.",
            )

        if normalized_tag == "meta":

            http_equiv = normalize_security_value(
                str(
                    attributes.get("http-equiv")
                    or ""
                )
            )

            if http_equiv == "refresh":

                self.context.active_content_detected = True

                self.warn(
                    "HTML_REDIRECT_IGNORED",
                    "Automatic HTML redirection was not followed.",
                )

        self.inspect_table_structure(
            normalized_tag,
            attributes,
        )

        if tag not in VOID_TAGS:

            if len(self.stack) >= MAX_HTML_DEPTH:

                raise HTMLResourceLimitError(
                    "HTML nesting depth limit exceeded."
                )

            self.stack.append(
                HTMLSecurityFrame(
                    tag=tag,
                )
            )

            self.context.maximum_depth = max(
                self.context.maximum_depth,
                len(self.stack),
            )

    def handle_endtag(
        self,
        tag,
    ):

        self.count_tag()

        tag = tag.casefold()

        if tag in VOID_TAGS:
            return

        matching_index = None

        for index in range(
            len(self.stack) - 1,
            -1,
            -1,
        ):

            if self.stack[index].tag == tag:

                matching_index = index

                break

        if matching_index is None:

            self.warn(
                "HTML_UNMATCHED_END_TAG",
                "Unmatched HTML closing tag detected.",
            )

            return

        if matching_index != len(self.stack) - 1:

            self.warn(
                "HTML_IMPLICIT_TAG_CLOSURE",
                "Implicit or malformed HTML tag closure detected.",
            )

        del self.stack[matching_index:]

    def handle_startendtag(
        self,
        tag,
        attrs,
    ):

        self.handle_starttag(
            tag,
            attrs,
        )

        if tag.casefold() not in VOID_TAGS:

            self.handle_endtag(tag)

    def handle_data(
        self,
        data,
    ):

        self.context.total_text_characters += len(
            data
        )

        if (
            self.context.total_text_characters
            > MAX_TEXT_CHARACTERS
        ):

            raise HTMLResourceLimitError(
                "HTML exceeds its total text limit."
            )

        if contains_unsafe_controls(data):

            self.warn(
                "HTML_UNSAFE_TEXT_CONTROLS",
                "Decoded HTML contains unsafe control characters.",
            )

        if contains_invisible_characters(data):

            self.warn(
                "HTML_INVISIBLE_TEXT_CHARACTERS",
                "HTML contains invisible formatting characters.",
            )

        if any(
            frame.tag == "table"
            for frame in self.stack
        ):

            self.context.table_characters += len(
                data
            )

            if (
                self.context.table_characters
                > MAX_TOTAL_TABLE_CHARACTERS
            ):

                raise HTMLResourceLimitError(
                    "HTML exceeds its aggregate table text limit."
                )

        # Count text against every enclosing cell.
        # Nested tables must not bypass cell limits.

        for frame in self.stack:

            if frame.tag not in {
                "td",
                "th",
            }:

                continue

            frame.cell_characters += len(
                data
            )

            if (
                frame.cell_characters
                > MAX_CELL_CHARACTERS
            ):

                raise HTMLResourceLimitError(
                    "HTML table cell exceeds its text limit."
                )

        if self.stack and (
            self.stack[-1].tag == "style"
        ):

            normalized = normalize_security_value(
                CSS_COMMENT_PATTERN.sub(
                    "",
                    data,
                )
            )

            if any(
                marker in normalized
                for marker in (
                    "url(",
                    "@import",
                )
            ):

                self.context.external_resources_detected = True

                self.warn(
                    "HTML_CSS_RESOURCES_NOT_LOADED",
                    "Stylesheet resources were not accessed.",
                )

            if any(
                marker in normalized
                for marker in (
                    "expression(",
                    "javascript:",
                    "vbscript:",
                    "-moz-binding:",
                    "behavior:",
                )
            ):

                self.context.active_content_detected = True

                self.warn(
                    "HTML_SUSPICIOUS_CSS",
                    "Potentially active stylesheet content detected.",
                )

    def handle_comment(
        self,
        data,
    ):

        self.context.total_comment_characters += len(
            data
        )

        if (
            self.context.total_comment_characters
            > MAX_COMMENT_CHARACTERS
        ):

            raise HTMLResourceLimitError(
                "HTML exceeds its comment size limit."
            )

    def handle_decl(
        self,
        decl,
    ):

        normalized = decl.strip().casefold()

        if normalized != "doctype html":

            self.warn(
                "HTML_UNRECOGNIZED_DECLARATION",
                "Nonstandard HTML declaration detected.",
            )

    def unknown_decl(
        self,
        data,
    ):

        self.warn(
            "HTML_UNKNOWN_DECLARATION",
            "Unknown HTML declaration detected.",
        )

    def handle_pi(
        self,
        data,
    ):

        self.warn(
            "HTML_PROCESSING_INSTRUCTION",
            "HTML processing instruction was ignored.",
        )

    def finalize(self) -> None:

        if self.stack:

            self.warn(
                "HTML_UNCLOSED_ELEMENTS",
                "HTML contains unclosed elements.",
            )


# ============================================================
# HTML SECURITY VALIDATOR
# ============================================================

class HTMLSecurityValidator:

    def validate(
        self,
        filename: str,
        file_bytes: bytes,
    ) -> HTMLSecurityReport:

        validation = validate_document(
            filename,
            file_bytes,
        )

        if (
            validation.document_format
            != DocumentFormat.HTML
        ):

            raise UnsupportedDocumentError(
                "HTML security validation requires HTML or HTM."
            )

        text, encoding = decode_document_text(
            file_bytes
        )

        context = HTMLSecurityContext()

        try:

            parser = HTMLSecurityParser(
                context
            )

            parser.feed(text)

            parser.close()

            parser.finalize()

        except HTMLSecurityError:

            raise

        except RecursionError:

            raise HTMLResourceLimitError(
                "HTML parser recursion limit exceeded."
            ) from None

        except MemoryError:

            raise HTMLResourceLimitError(
                "HTML parser memory limit exceeded."
            ) from None

        except Exception:

            raise HTMLStructureError(
                "HTML security inspection failed."
            ) from None

        context.add_warning(
            "HTML_AUTHENTICITY_NOT_VERIFIED",
            "HTML document authenticity has not "
            "been independently verified.",
            "html",
        )

        return HTMLSecurityReport(
            filename=validation.filename,
            file_hash=validation.file_hash,
            file_size_bytes=validation.file_size_bytes,
            detected_encoding=encoding,

            total_tags=context.total_tags,
            maximum_depth=context.maximum_depth,

            total_attributes=context.total_attributes,

            total_attribute_characters=(
                context.total_attribute_characters
            ),

            total_text_characters=(
                context.total_text_characters
            ),

            total_comment_characters=(
                context.total_comment_characters
            ),

            table_count=context.table_count,
            table_rows=context.table_rows,
            table_cells=context.table_cells,
            table_characters=context.table_characters,

            active_content_detected=(
                context.active_content_detected
            ),

            external_resources_detected=(
                context.external_resources_detected
            ),

            hidden_content_detected=(
                context.hidden_content_detected
            ),

            embedded_content_detected=(
                context.embedded_content_detected
            ),

            css_detected=context.css_detected,

            warnings=tuple(
                context.warnings
            ),

            security_passed=True,
        )


# ============================================================
# PUBLIC INTERFACE
# ============================================================

html_security_validator = (
    HTMLSecurityValidator()
)


def validate_html_security(
    filename: str,
    file_bytes: bytes,
) -> HTMLSecurityReport:

    return html_security_validator.validate(
        filename,
        file_bytes,
    )
