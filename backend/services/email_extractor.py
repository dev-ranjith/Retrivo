
from __future__ import annotations

import hashlib
import json
import time
import unicodedata

from email import policy
from email.parser import BytesParser
from email.message import Message
from html.parser import HTMLParser
from dataclasses import dataclass, field

from backend.agents.state import (
    DocumentMetadata,
    ExtractionMethod,
    EvidenceType,
    EvidenceRecord,
)

from backend.models.document import (
    DocumentFormat,
    DocumentStatus,
    ContentType,
    SourceLocation,
    DocumentBlock,
    DocumentWarning,
    DocumentFailure,
    UniversalDocument,
)

from backend.services.document_validator import (
    validate_document,
    UnsupportedDocumentError,
)

from backend.services.email_security import (
    EmailSecurityReport,
    EmailSecurityError,
    EmailStructureError as EmailSecurityStructureError,
    validate_email_security,
)


# ============================================================
# CONFIGURATION
# ============================================================

MAX_MIME_PARTS = 100
MAX_MIME_DEPTH = 15
MAX_HEADERS = 200
MAX_HEADER_CHARACTERS = 10000

MAX_ATTACHMENTS = 30
MAX_ATTACHMENT_BYTES = 10 * 1024 * 1024
MAX_TOTAL_DECODED_BYTES = 20 * 1024 * 1024

MAX_BODY_CHARACTERS = 40000
MAX_EXTRACTED_CHARACTERS = 50000
MAX_CONTENT_BLOCKS = 500
MAX_WARNINGS = 100

MAX_HTML_TAGS = 20000

SELECTED_HEADERS = (
    "From",
    "To",
    "Cc",
    "Bcc",
    "Reply-To",
    "Subject",
    "Date",
    "Message-ID",
    "In-Reply-To",
    "References",
    "Return-Path",
    "Sender",
    "Resent-From",
    "Resent-To",
    "Resent-Date",
    "Authentication-Results",
)


# ============================================================
# EXCEPTIONS
# ============================================================

class EmailExtractionError(Exception):
    """Base email extraction exception."""


class EmailContentError(EmailExtractionError):
    """Email content cannot be converted into evidence."""


class EmailResourceLimitError(EmailExtractionError):
    """Email exceeds configured processing limits."""


class EmailStructureError(EmailExtractionError):
    """Email contains an invalid message structure."""


# ============================================================
# TEXT UTILITIES
# ============================================================

def normalize_email_text(value: str) -> str:
    if not isinstance(value, str):
        raise EmailContentError(
            "Email text must be a string."
        )

    value = value.replace("\r\n", "\n")
    value = value.replace("\r", "\n")

    return unicodedata.normalize("NFC", value)


def contains_unsafe_controls(value: str) -> bool:
    return any(
        unicodedata.category(character) == "Cc"
        and character not in ("\n", "\r", "\t")
        for character in value
    )


def safe_attachment_name(
    filename: str | None,
) -> str | None:

    if not filename:
        return None

    filename = unicodedata.normalize(
        "NFC",
        str(filename),
    )

    filename = filename.replace("\\", "/")
    filename = filename.split("/")[-1]

    filename = "".join(
        character
        for character in filename
        if unicodedata.category(character)
        not in ("Cc", "Cf")
    )

    filename = filename.strip()

    return filename[:255] or None


# ============================================================
# HTML TEXT EXTRACTION
# ============================================================

class SafeEmailHTMLParser(HTMLParser):

    BLOCK_TAGS = {
        "p", "div", "section", "article",
        "header", "footer", "blockquote",
        "h1", "h2", "h3", "h4", "h5", "h6",
        "li", "ul", "ol", "tr", "table",
        "br", "hr", "pre",
    }

    IGNORED_TAGS = {
        "script",
        "style",
        "iframe",
        "object",
        "embed",
        "noscript",
        "template",
        "svg",
        "canvas",
        "head",
    }

    def __init__(self):
        super().__init__(
            convert_charrefs=True
        )

        self.parts = []
        self.ignored_stack = []
        self.tag_count = 0
        self.character_count = 0

        self.active_content_found = False
        self.external_content_found = False
        self.images_found = False
        self.truncated = False

    def append_text(self, value: str):
        if not value or self.truncated:
            return

        remaining = (
            MAX_BODY_CHARACTERS
            - self.character_count
        )

        if remaining <= 0:
            self.truncated = True
            return

        if len(value) > remaining:
            value = value[:remaining]
            self.truncated = True

        self.parts.append(value)
        self.character_count += len(value)

    def count_tag(self):
        self.tag_count += 1

        if self.tag_count > MAX_HTML_TAGS:
            raise EmailResourceLimitError(
                "HTML email exceeds the tag limit."
            )

    def handle_starttag(self, tag, attrs):
        self.count_tag()

        tag = tag.lower()

        attributes = {
            str(key).lower(): value
            for key, value in attrs
        }

        if tag in {
            "script",
            "iframe",
            "object",
            "embed",
            "form",
        }:
            self.active_content_found = True

        if any(
            key.startswith("on")
            for key in attributes
        ):
            self.active_content_found = True

        if any(
            key in attributes
            for key in (
                "src",
                "href",
                "srcset",
                "background",
                "action",
            )
        ):
            self.external_content_found = True

        if self.ignored_stack:
            if tag in self.IGNORED_TAGS:
                self.ignored_stack.append(tag)

            return

        if tag in self.IGNORED_TAGS:
            self.ignored_stack.append(tag)
            return

        if tag == "img":
            self.images_found = True

            alt = attributes.get("alt")

            if alt:
                self.append_text(
                    f" [Image description: {alt}] "
                )

            return

        if tag in self.BLOCK_TAGS:
            self.append_text("\n")

        if tag in ("td", "th"):
            self.append_text("\t")

    def handle_endtag(self, tag):
        self.count_tag()

        tag = tag.lower()

        if self.ignored_stack:
            if tag == self.ignored_stack[-1]:
                self.ignored_stack.pop()

            return

        if tag in self.BLOCK_TAGS:
            self.append_text("\n")

    def handle_startendtag(self, tag, attrs):
        self.handle_starttag(tag, attrs)

        if (
            self.ignored_stack
            and self.ignored_stack[-1] == tag
        ):
            self.ignored_stack.pop()

    def handle_data(self, data):
        if not self.ignored_stack:
            self.append_text(data)

    def get_text(self) -> str:
        raw_text = "".join(self.parts)

        lines = [
            line.strip()
            for line in raw_text.splitlines()
        ]

        output = []
        previous_blank = False

        for line in lines:
            if not line:
                if not previous_blank:
                    output.append("")

                previous_blank = True
            else:
                output.append(line)
                previous_blank = False

        return normalize_email_text(
            "\n".join(output).strip()
        )


# ============================================================
# EXTRACTION CONTEXT
# ============================================================

@dataclass
class EmailExtractionContext:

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

    attachments: list[dict] = field(
        default_factory=list
    )

    warning_keys: set = field(
        default_factory=set
    )

    character_count: int = 0
    decoded_bytes: int = 0
    mime_parts: int = 0
    header_count: int = 0
    body_count: int = 0

    truncated: bool = False
    incomplete: bool = False
    contains_images: bool = False

    def add_warning(
        self,
        code: str,
        message: str,
        source: SourceLocation | None = None,
        *,
        incomplete: bool = True,
    ):

        if incomplete:
            self.incomplete = True

        key = (
            code,
            source.source_path
            if source else None,
        )

        if key in self.warning_keys:
            return

        if len(self.warnings) >= MAX_WARNINGS:
            self.incomplete = True
            return

        self.warning_keys.add(key)

        self.warnings.append(
            DocumentWarning(
                code=code,
                message=message,
                source=source,
            )
        )

    def mark_truncated(
        self,
        message: str,
        source: SourceLocation | None = None,
    ):

        self.truncated = True

        self.add_warning(
            "EXTRACTION_LIMIT_REACHED",
            message,
            source,
        )

    def add_block(
        self,
        content_type: ContentType,
        text: str,
        source: SourceLocation,
    ) -> bool:

        if not text.strip():
            return False

        if len(self.blocks) >= MAX_CONTENT_BLOCKS:
            self.mark_truncated(
                "Email content block limit reached.",
                source,
            )
            return False

        separator_length = (
            2 if self.text_parts else 0
        )

        remaining = (
            MAX_EXTRACTED_CHARACTERS
            - self.character_count
            - separator_length
        )

        if remaining <= 0:
            self.mark_truncated(
                "Email text limit reached.",
                source,
            )
            return False

        if len(text) > remaining:
            text = text[:remaining]

            self.mark_truncated(
                "Email content was truncated.",
                source,
            )

        self.blocks.append(
            DocumentBlock(
                content_type=content_type,
                text=text,
                source=source,
                extraction_method=(
                    ExtractionMethod.DOCUMENT_PARSER
                ),
            )
        )

        self.text_parts.append(text)

        self.character_count += (
            len(text) + separator_length
        )

        return True

    @property
    def extracted_text(self) -> str:
        return "\n\n".join(self.text_parts)


# ============================================================
# MESSAGE STRUCTURE VALIDATION
# ============================================================

def inspect_message_structure(
    message: Message,
    context: EmailExtractionContext,
    *,
    depth: int = 0,
    path: str = "message",
):

    if depth > MAX_MIME_DEPTH:
        raise EmailResourceLimitError(
            "Email MIME nesting limit exceeded."
        )

    context.mime_parts += 1

    if context.mime_parts > MAX_MIME_PARTS:
        raise EmailResourceLimitError(
            "Email MIME part limit exceeded."
        )

    headers = list(message.raw_items())

    context.header_count += len(headers)

    if context.header_count > MAX_HEADERS:
        raise EmailResourceLimitError(
            "Email header limit exceeded."
        )

    for name, value in headers:
        if len(str(value)) > MAX_HEADER_CHARACTERS:
            raise EmailResourceLimitError(
                "Email header length limit exceeded."
            )

    source = SourceLocation(
        section_name="email",
        source_path=path,
    )

    for defect in message.defects:
        context.add_warning(
            "EMAIL_PARSER_DEFECT",
            (
                "Email parser detected: "
                f"{type(defect).__name__}."
            ),
            source,
        )

    if message.is_multipart():
        payload = message.get_payload()

        if not isinstance(payload, list):
            raise EmailStructureError(
                "Invalid multipart email structure."
            )

        for index, part in enumerate(
            payload,
            start=1,
        ):
            inspect_message_structure(
                part,
                context,
                depth=depth + 1,
                path=f"{path}.{index}",
            )


# ============================================================
# HEADER EXTRACTION
# ============================================================

def extract_email_headers(
    message: Message,
    context: EmailExtractionContext,
    path: str,
):

    for header_name in SELECTED_HEADERS:

        values = message.get_all(
            header_name,
            [],
        )

        if len(values) > 1:
            context.add_warning(
                "DUPLICATE_EMAIL_HEADER",
                (
                    f"Multiple {header_name} "
                    "headers were detected."
                ),
                SourceLocation(
                    section_name="email_header",
                    source_path=(
                        f"{path}/headers/{header_name}"
                    ),
                ),
            )

        for index, value in enumerate(
            values,
            start=1,
        ):

            text = normalize_email_text(
                str(value)
            )

            source = SourceLocation(
                section_name="email_header",
                source_path=(
                    f"{path}/headers/"
                    f"{header_name}/{index}"
                ),
            )

            if contains_unsafe_controls(text):
                context.add_warning(
                    "UNSAFE_HEADER_CONTROL_CHARACTERS",
                    "Email header contains control characters.",
                    source,
                )

            for defect in getattr(
                value,
                "defects",
                (),
            ):
                context.add_warning(
                    "EMAIL_HEADER_DEFECT",
                    (
                        "Header parser detected: "
                        f"{type(defect).__name__}."
                    ),
                    source,
                )

            context.add_block(
                ContentType.EMAIL_HEADER,
                f"{header_name}: {text}",
                source,
            )


# ============================================================
# PAYLOAD DECODING
# ============================================================

def decode_part_payload(
    part: Message,
    context: EmailExtractionContext,
) -> bytes:

    payload = part.get_payload(
        decode=True
    )

    if payload is None:
        raise EmailStructureError(
            "Email payload could not be decoded."
        )

    if not isinstance(payload, bytes):
        raise EmailStructureError(
            "Email payload has an invalid type."
        )

    context.decoded_bytes += len(payload)

    if (
        context.decoded_bytes
        > MAX_TOTAL_DECODED_BYTES
    ):
        raise EmailResourceLimitError(
            "Email decoded payload limit exceeded."
        )

    return payload


def decode_email_body(
    part: Message,
    context: EmailExtractionContext,
    source: SourceLocation,
) -> str:

    payload = decode_part_payload(
        part,
        context,
    )

    charset = (
        part.get_content_charset()
        or "utf-8"
    )

    try:
        text = payload.decode(
            charset,
            errors="strict",
        )

    except (
        UnicodeDecodeError,
        LookupError,
    ):

        context.add_warning(
            "EMAIL_CHARSET_UNCERTAIN",
            (
                "Email character encoding could "
                "not be decoded reliably."
            ),
            source,
        )

        text = payload.decode(
            "utf-8",
            errors="replace",
        )

    for defect in part.defects:
        context.add_warning(
            "EMAIL_PAYLOAD_DEFECT",
            (
                "Payload parser detected: "
                f"{type(defect).__name__}."
            ),
            source,
        )

    text = normalize_email_text(text)

    if contains_unsafe_controls(text):
        context.add_warning(
            "UNSAFE_BODY_CONTROL_CHARACTERS",
            "Email body contains control characters.",
            source,
        )

    if len(text) > MAX_BODY_CHARACTERS:
        text = text[:MAX_BODY_CHARACTERS]

        context.mark_truncated(
            "Email body character limit reached.",
            source,
        )

    return text


# ============================================================
# ATTACHMENT IDENTIFICATION
# ============================================================

def extract_attachment_metadata(
    part: Message,
    context: EmailExtractionContext,
    path: str,
):

    if len(context.attachments) >= MAX_ATTACHMENTS:
        raise EmailResourceLimitError(
            "Email attachment limit exceeded."
        )

    source = SourceLocation(
        section_name="email_attachment",
        source_path=path,
    )

    content_type = part.get_content_type()

    filename = safe_attachment_name(
        part.get_filename()
    )

    if part.is_multipart():

        metadata = {
            "filename": filename,
            "content_type": content_type,
            "size_bytes": None,
            "sha256": None,
            "content_extracted": False,
        }

    else:

        payload = decode_part_payload(
            part,
            context,
        )

        if len(payload) > MAX_ATTACHMENT_BYTES:
            raise EmailResourceLimitError(
                "Email attachment size limit exceeded."
            )

        metadata = {
            "filename": filename,
            "content_type": content_type,
            "size_bytes": len(payload),
            "sha256": hashlib.sha256(
                payload
            ).hexdigest(),
            "content_extracted": False,
        }

    context.attachments.append(metadata)

    if content_type.startswith("image/"):
        context.contains_images = True

    context.add_block(
        ContentType.STRUCTURED_DATA,
        json.dumps(
            metadata,
            ensure_ascii=False,
        ),
        source,
    )

    context.add_warning(
        "EMAIL_ATTACHMENT_NOT_EXTRACTED",
        (
            "Attachment identified but its "
            "contents have not been extracted."
        ),
        source,
    )

    if filename:

        extension = (
            filename.rsplit(".", 1)[-1].lower()
            if "." in filename
            else ""
        )

        if extension in {
            "exe", "dll", "bat", "cmd",
            "ps1", "vbs", "js", "msi",
            "scr", "com", "jar", "hta",
            "lnk", "sh",
        }:

            context.add_warning(
                "POTENTIALLY_UNSAFE_ATTACHMENT",
                (
                    "Email contains a potentially "
                    "executable attachment."
                ),
                source,
            )


# ============================================================
# BODY EXTRACTION
# ============================================================

def extract_plain_text_body(
    part: Message,
    context: EmailExtractionContext,
    path: str,
):

    source = SourceLocation(
        section_name="email_body",
        source_path=path,
    )

    text = decode_email_body(
        part,
        context,
        source,
    )

    if text.strip():

        if context.add_block(
            ContentType.EMAIL_BODY,
            text,
            source,
        ):
            context.body_count += 1


def extract_html_body(
    part: Message,
    context: EmailExtractionContext,
    path: str,
):

    source = SourceLocation(
        section_name="email_html_body",
        source_path=path,
    )

    html = decode_email_body(
        part,
        context,
        source,
    )

    parser = SafeEmailHTMLParser()

    parser.feed(html)
    parser.close()

    text = parser.get_text()

    if parser.active_content_found:
        context.add_warning(
            "EMAIL_ACTIVE_HTML_CONTENT",
            (
                "Potentially active HTML content "
                "was detected and not executed."
            ),
            source,
        )

    if parser.external_content_found:
        context.add_warning(
            "EMAIL_EXTERNAL_CONTENT_NOT_LOADED",
            (
                "HTML references were detected. "
                "No external resources were loaded."
            ),
            source,
            incomplete=False,
        )

    if parser.images_found:

        context.contains_images = True

        context.add_warning(
            "EMAIL_HTML_IMAGES_NOT_EXTRACTED",
            (
                "Email contains images whose "
                "visual contents were not extracted."
            ),
            source,
        )

    if parser.truncated:
        context.mark_truncated(
            "HTML email text limit reached.",
            source,
        )

    if text.strip():

        if context.add_block(
            ContentType.EMAIL_BODY,
            text,
            source,
        ):
            context.body_count += 1


# ============================================================
# MIME CONTENT EXTRACTION
# ============================================================

def extract_message_content(
    part: Message,
    context: EmailExtractionContext,
    *,
    path: str = "message",
):

    content_type = part.get_content_type()

    disposition = part.get_content_disposition()

    filename = part.get_filename()

    if (
        disposition == "attachment"
        or filename is not None
    ):

        extract_attachment_metadata(
            part,
            context,
            path,
        )

        return

    if content_type == "message/rfc822":

        payload = part.get_payload()

        if not isinstance(payload, list):
            raise EmailStructureError(
                "Invalid forwarded email structure."
            )

        for index, nested_message in enumerate(
            payload,
            start=1,
        ):

            nested_path = (
                f"{path}/forwarded/{index}"
            )

            extract_email_headers(
                nested_message,
                context,
                nested_path,
            )

            extract_message_content(
                nested_message,
                context,
                path=nested_path,
            )

        return

    if part.is_multipart():

        payload = part.get_payload()

        if not isinstance(payload, list):
            raise EmailStructureError(
                "Invalid multipart payload."
            )

        if content_type in {
            "multipart/encrypted",
            "multipart/signed",
        }:

            context.add_warning(
                "EMAIL_CRYPTOGRAPHIC_CONTENT",
                (
                    "Encrypted or signed email "
                    "content has not been verified."
                ),
                SourceLocation(
                    section_name="email",
                    source_path=path,
                ),
            )

        # Preserve all alternatives rather than
        # silently discarding conflicting evidence.

        if content_type == "multipart/alternative":

            context.add_warning(
                "EMAIL_ALTERNATIVE_REPRESENTATIONS",
                (
                    "Multiple representations of "
                    "the email body are preserved. "
                    "They may contain duplicate content."
                ),
                SourceLocation(
                    section_name="email",
                    source_path=path,
                ),
                incomplete=False,
            )

        for index, child in enumerate(
            payload,
            start=1,
        ):

            extract_message_content(
                child,
                context,
                path=f"{path}.{index}",
            )

        return

    if content_type == "text/plain":

        extract_plain_text_body(
            part,
            context,
            path,
        )

        return

    if content_type == "text/html":

        extract_html_body(
            part,
            context,
            path,
        )

        return

    extract_attachment_metadata(
        part,
        context,
        path,
    )


# ============================================================
# MAIN EMAIL EXTRACTION ENGINE
# ============================================================

def apply_email_security_report(
    report: EmailSecurityReport,
    context: EmailExtractionContext,
) -> None:

    if report.security_passed is not True:
        raise EmailSecurityStructureError(
            "Email security validation did not pass."
        )

    informational_codes = {
        "EMAIL_AUTHENTICITY_NOT_VERIFIED",
    }

    for warning in report.warnings:

        source = SourceLocation(
            section_name="email_security",
            source_path=warning.source_path,
        )

        context.add_warning(
            warning.code,
            warning.message,
            source,
            incomplete=(
                warning.code not in informational_codes
            ),
        )


def verify_email_security_report(
    report: EmailSecurityReport,
    validation,
) -> None:

    if report.security_passed is not True:
        raise EmailSecurityStructureError(
            "Email security validation failed."
        )

    if report.file_hash != validation.file_hash:
        raise EmailSecurityStructureError(
            "Email security fingerprint mismatch."
        )

    if report.filename != validation.filename:
        raise EmailSecurityStructureError(
            "Email security filename mismatch."
        )

    if report.file_size_bytes != validation.file_size_bytes:
        raise EmailSecurityStructureError(
            "Email security file size mismatch."
        )


class EmailExtractor:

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

        if (
            validation.document_format
            != DocumentFormat.EML
        ):
            raise UnsupportedDocumentError(
                "Email extractor supports EML files only."
            )

        security_report = validate_email_security(
            validation.filename,
            file_bytes,
        )

        verify_email_security_report(
            security_report,
            validation,
        )

        context = EmailExtractionContext()

        apply_email_security_report(
            security_report,
            context,
        )

        failure = None

        try:

            message = BytesParser(
                policy=policy.default
            ).parsebytes(file_bytes)

            inspect_message_structure(
                message,
                context,
            )

            extract_email_headers(
                message,
                context,
                "message",
            )

            extract_message_content(
                message,
                context,
            )

        except EmailResourceLimitError:

            context.incomplete = True

            failure = DocumentFailure(
                error_code=(
                    "EMAIL_RESOURCE_LIMIT_EXCEEDED"
                ),
                message=(
                    "Email exceeds the configured "
                    "processing limits."
                ),
                recoverable=True,
            )

        except EmailStructureError:

            context.incomplete = True

            failure = DocumentFailure(
                error_code=(
                    "INVALID_EMAIL_STRUCTURE"
                ),
                message=(
                    "Email contains an invalid "
                    "message structure."
                ),
                recoverable=True,
            )

        except Exception:

            context.incomplete = True

            failure = DocumentFailure(
                error_code=(
                    "EMAIL_EXTRACTION_FAILED"
                ),
                message=(
                    "Email content could not "
                    "be extracted reliably."
                ),
                recoverable=True,
            )

        extracted_text = context.extracted_text

        if failure is not None:

            status = DocumentStatus.FAILED

        elif context.incomplete:

            status = DocumentStatus.PARTIAL

        elif (
            not extracted_text.strip()
            or context.body_count == 0
        ):

            status = DocumentStatus.FAILED

            failure = DocumentFailure(
                error_code=(
                    "NO_READABLE_EMAIL_BODY"
                ),
                message=(
                    "No readable email body "
                    "was found."
                ),
                recoverable=True,
            )

        else:

            status = DocumentStatus.COMPLETED

        context.uncertainties.append(
            (
                "Email headers and body are "
                "user-supplied evidence. Sender "
                "identity and authenticity have "
                "not been independently verified."
            )
        )

        if context.attachments:

            context.uncertainties.append(
                (
                    "Attachment metadata is "
                    "available, but attachment "
                    "contents require separate extraction."
                )
            )

        if context.incomplete:

            context.uncertainties.append(
                (
                    "Email extraction is incomplete "
                    "and requires additional review."
                )
            )

        metadata = DocumentMetadata(
            document_type="email",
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
            unreadable_sections=(
                ["Email images"]
                if context.contains_images
                else []
            ),
            uncertainties=context.uncertainties,
            warnings=[
                warning.message
                for warning in context.warnings
            ],
        )

        return UniversalDocument(
            filename=validation.filename,
            document_format=DocumentFormat.EML,
            status=status,
            file_size_bytes=(
                validation.file_size_bytes
            ),
            file_hash=validation.file_hash,
            metadata=metadata,
            extracted_text=extracted_text,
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
# PUBLIC INTERFACE
# ============================================================

email_extractor = EmailExtractor()


def extract_email_document(
    filename: str,
    file_bytes: bytes,
) -> UniversalDocument:

    return email_extractor.extract(
        filename,
        file_bytes,
    )


def extract_email_evidence(
    filename: str,
    file_bytes: bytes,
    evidence_type: EvidenceType = EvidenceType.EMAIL,
) -> EvidenceRecord:

    document = extract_email_document(
        filename,
        file_bytes,
    )

    if not document.ready_for_analysis:

        raise EmailContentError(
            "Email is not ready for evidence conversion."
        )

    return document.to_evidence_record(
        evidence_type=evidence_type,
    )
