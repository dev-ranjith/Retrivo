
from __future__ import annotations

import base64
import binascii
import codecs
import hashlib
import re
import unicodedata

from dataclasses import dataclass, field
from email import policy
from email.parser import BytesParser
from email.message import Message

from backend.models.document import DocumentFormat

from backend.services.document_validator import (
    validate_document,
    UnsafeDocumentError,
    UnsupportedDocumentError,
)


# ============================================================
# SECURITY LIMITS
# ============================================================

MAX_MIME_PARTS = 100
MAX_MIME_DEPTH = 15
MAX_TOTAL_HEADERS = 200
MAX_HEADER_CHARACTERS = 10000
MAX_ATTACHMENTS = 30
MAX_ATTACHMENT_BYTES = 10 * 1024 * 1024
MAX_TOTAL_DECODED_BYTES = 20 * 1024 * 1024
MAX_BODY_BYTES = 5 * 1024 * 1024
MAX_BOUNDARY_LENGTH = 70
MAX_SECURITY_WARNINGS = 100
MAX_RAW_LINES = 200000
MAX_BOUNDARY_LINES = 500
MAX_RAW_HEADER_CANDIDATES = 2000


# ============================================================
# SECURITY CONSTANTS
# ============================================================

SUPPORTED_TRANSFER_ENCODINGS = frozenset({
    "7bit",
    "8bit",
    "base64",
    "quoted-printable",
})

BLOCKED_ATTACHMENT_EXTENSIONS = frozenset({
    ".exe",
    ".dll",
    ".bat",
    ".cmd",
    ".ps1",
    ".vbs",
    ".vbe",
    ".js",
    ".jse",
    ".msi",
    ".scr",
    ".com",
    ".jar",
    ".hta",
    ".lnk",
    ".sh",
    ".cpl",
    ".reg",
    ".pif",
    ".wsf",
    ".wsh",
    ".apk",
})

BLOCKED_ATTACHMENT_MIME_TYPES = frozenset({
    "application/x-msdownload",
    "application/x-msdos-program",
    "application/x-executable",
    "application/x-sh",
    "application/x-shellscript",
    "application/x-bat",
    "application/x-msi",
    "application/javascript",
    "text/javascript",
    "application/x-dosexec",
    "application/vnd.microsoft.portable-executable",
})

ARCHIVE_EXTENSIONS = frozenset({
    ".zip",
    ".rar",
    ".7z",
    ".tar",
    ".gz",
    ".bz2",
    ".xz",
    ".iso",
})

SINGLETON_MIME_HEADERS = frozenset({
    "content-type",
    "content-transfer-encoding",
    "content-disposition",
    "mime-version",
})

BOUNDARY_PATTERN = re.compile(
    r"^[A-Za-z0-9'()+_,./:=? -]{1,70}$"
)

HEADER_CANDIDATE_PATTERN = re.compile(
    rb"^[\x21-\x39\x3b-\x7e]+:"
)

INVALID_QUOTED_PRINTABLE_PATTERN = re.compile(
    rb"=(?![0-9A-Fa-f]{2}|\r\n|\n|\r)"
)


# ============================================================
# SECURITY EXCEPTIONS
# ============================================================

class EmailSecurityError(UnsafeDocumentError):
    pass


class EmailResourceLimitError(EmailSecurityError):
    pass


class EmailStructureError(EmailSecurityError):
    pass


class EmailTransferEncodingError(EmailSecurityError):
    pass


class EmailAttachmentSecurityError(EmailSecurityError):
    pass


class EmailCharsetSecurityError(EmailSecurityError):
    pass


# ============================================================
# SECURITY REPORT MODELS
# ============================================================

@dataclass(frozen=True)
class EmailSecurityWarning:

    code: str
    message: str
    source_path: str


@dataclass(frozen=True)
class EmailAttachmentSecurityReport:

    filename: str | None
    content_type: str
    size_bytes: int | None
    sha256: str | None
    source_path: str
    suspicious: bool
    archive_detected: bool
    executable_detected: bool


@dataclass(frozen=True)
class EmailSecurityReport:

    filename: str
    file_hash: str
    file_size_bytes: int
    mime_parts: int
    maximum_mime_depth: int
    total_headers: int
    total_decoded_bytes: int
    attachment_count: int
    text_body_count: int
    charsets: tuple[str, ...]
    transfer_encodings: tuple[str, ...]

    attachments: tuple[
        EmailAttachmentSecurityReport, ...
    ]

    warnings: tuple[
        EmailSecurityWarning, ...
    ]

    security_passed: bool = True


# ============================================================
# INTERNAL SECURITY CONTEXT
# ============================================================

@dataclass
class EmailSecurityContext:

    mime_parts: int = 0
    maximum_mime_depth: int = 0
    total_headers: int = 0
    total_decoded_bytes: int = 0
    attachment_count: int = 0
    text_body_count: int = 0

    charsets: set[str] = field(
        default_factory=set
    )

    transfer_encodings: set[str] = field(
        default_factory=set
    )

    boundaries: set[str] = field(
        default_factory=set
    )

    attachments: list[
        EmailAttachmentSecurityReport
    ] = field(default_factory=list)

    warnings: list[
        EmailSecurityWarning
    ] = field(default_factory=list)

    warning_keys: set[
        tuple[str, str]
    ] = field(default_factory=set)

    def add_warning(
        self,
        code: str,
        message: str,
        source_path: str,
    ) -> None:

        key = (code, source_path)

        if key in self.warning_keys:
            return

        if len(self.warnings) >= MAX_SECURITY_WARNINGS:

            raise EmailResourceLimitError(
                "Email exceeds the security warning limit."
            )

        self.warning_keys.add(key)

        self.warnings.append(
            EmailSecurityWarning(
                code=code,
                message=message,
                source_path=source_path,
            )
        )


# ============================================================
# RAW EMAIL PREFLIGHT VALIDATION
# ============================================================

def validate_raw_email_resources(
    file_bytes: bytes,
) -> None:

    normalized = (
        file_bytes
        .replace(b"\r\n", b"\n")
        .replace(b"\r", b"\n")
    )

    lines = normalized.split(b"\n")

    if len(lines) > MAX_RAW_LINES:

        raise EmailResourceLimitError(
            "Email exceeds the raw line limit."
        )

    boundary_lines = 0
    header_candidates = 0

    for line in lines:

        if line.startswith(b"--"):
            boundary_lines += 1

        if HEADER_CANDIDATE_PATTERN.match(line):
            header_candidates += 1

        if boundary_lines > MAX_BOUNDARY_LINES:

            raise EmailResourceLimitError(
                "Email contains excessive boundary-like lines."
            )

        if header_candidates > MAX_RAW_HEADER_CANDIDATES:

            raise EmailResourceLimitError(
                "Email contains excessive header-like lines."
            )


# ============================================================
# ATTACHMENT FILENAME SECURITY
# ============================================================

def normalize_attachment_filename(
    filename: str | None,
) -> str | None:

    if filename is None:
        return None

    filename = unicodedata.normalize(
        "NFKC",
        str(filename),
    )

    filename = "".join(
        character
        for character in filename
        if unicodedata.category(character)
        not in {"Cc", "Cf"}
    )

    filename = filename.replace("\\", "/")

    filename = filename.rsplit("/", 1)[-1]

    filename = filename.strip(" .")

    if not filename:
        return None

    return filename


def get_attachment_extensions(
    filename: str | None,
) -> tuple[str, ...]:

    # SECURITY FIX:
    # Normalize filenames inside the shared extension
    # detector so every caller receives consistent
    # Unicode and whitespace protection.

    normalized_filename = normalize_attachment_filename(
        filename
    )

    if not normalized_filename:
        return ()

    parts = normalized_filename.casefold().split(".")

    if len(parts) < 2:
        return ()

    return tuple(
        f".{part}"
        for part in parts[1:]
        if part
    )


def is_blocked_attachment_filename(
    filename: str | None,
) -> bool:

    extensions = get_attachment_extensions(
        filename
    )

    return any(
        extension in BLOCKED_ATTACHMENT_EXTENSIONS
        for extension in extensions
    )


def is_archive_filename(
    filename: str | None,
) -> bool:

    extensions = get_attachment_extensions(
        filename
    )

    return any(
        extension in ARCHIVE_EXTENSIONS
        for extension in extensions
    )


# ============================================================
# BINARY ATTACHMENT SIGNATURES
# ============================================================

def detect_executable_signature(
    payload: bytes,
) -> bool:

    executable_signatures = (
        b"MZ",
        b"\x7fELF",
        b"\xfe\xed\xfa\xce",
        b"\xce\xfa\xed\xfe",
        b"\xfe\xed\xfa\xcf",
        b"\xcf\xfa\xed\xfe",
        b"#!",
    )

    return payload.startswith(
        executable_signatures
    )


def detect_archive_signature(
    payload: bytes,
) -> bool:

    archive_signatures = (
        b"PK\x03\x04",
        b"PK\x05\x06",
        b"PK\x07\x08",
        b"Rar!\x1a\x07",
        b"7z\xbc\xaf\x27\x1c",
        b"\x1f\x8b",
        b"BZh",
        b"\xfd7zXZ\x00",
    )

    return (
        payload.startswith(
            archive_signatures
        )
        or (
            len(payload) >= 262
            and payload[257:262] == b"ustar"
        )
    )


# ============================================================
# CHARACTER ENCODING SECURITY
# ============================================================

def validate_charset(
    charset: str,
) -> str:

    if not isinstance(charset, str):

        raise EmailCharsetSecurityError(
            "Email charset must be a string."
        )

    charset = charset.strip().lower()

    if not charset or len(charset) > 100:

        raise EmailCharsetSecurityError(
            "Invalid email charset declaration."
        )

    if not re.fullmatch(
        r"[a-z0-9_.-]+",
        charset,
    ):

        raise EmailCharsetSecurityError(
            "Unsafe email charset declaration."
        )

    try:

        codec = codecs.lookup(charset)

        # SECURITY FIX:
        # Empty byte strings may bypass Python's
        # normal text-codec verification.
        #
        # Perform a non-empty text round trip
        # using Python's text encoding interfaces.
        #
        # This rejects binary transformation codecs
        # while preserving legitimate international
        # text encodings, including UTF-16 and UTF-32.

        probe_text = "A"

        encoded_probe = probe_text.encode(
            codec.name,
            errors="strict",
        )

        if not isinstance(encoded_probe, bytes):

            raise TypeError(
                "Charset did not produce bytes."
            )

        if not encoded_probe:

            raise ValueError(
                "Charset produced an empty probe."
            )

        decoded_probe = encoded_probe.decode(
            codec.name,
            errors="strict",
        )

        if not isinstance(decoded_probe, str):

            raise TypeError(
                "Charset did not produce text."
            )

        if decoded_probe != probe_text:

            raise ValueError(
                "Charset failed text round-trip validation."
            )

    except (
        LookupError,
        UnicodeError,
        TypeError,
        ValueError,
    ):

        raise EmailCharsetSecurityError(
            "Unsupported email text charset."
        ) from None

    return codec.name


# ============================================================
# HEADER SECURITY
# ============================================================

def validate_message_headers(
    message: Message,
    context: EmailSecurityContext,
    source_path: str,
) -> None:

    headers = list(
        message.raw_items()
    )

    context.total_headers += len(headers)

    if context.total_headers > MAX_TOTAL_HEADERS:

        raise EmailResourceLimitError(
            "Email exceeds the total header limit."
        )

    header_counts = {}

    for name, value in headers:

        normalized_name = name.casefold()

        header_counts[normalized_name] = (
            header_counts.get(
                normalized_name,
                0,
            ) + 1
        )

        if len(value) > MAX_HEADER_CHARACTERS:

            raise EmailResourceLimitError(
                "Email header exceeds its character limit."
            )

        if any(
            (
                ord(character) < 32
                and character not in "\r\n\t"
            )
            or ord(character) == 127
            for character in value
        ):

            raise EmailStructureError(
                "Email contains unsafe header characters."
            )

    for header_name in SINGLETON_MIME_HEADERS:

        if header_counts.get(
            header_name,
            0,
        ) > 1:

            raise EmailStructureError(
                "Duplicate MIME control header detected."
            )

    for header_name in (
        "from",
        "subject",
        "date",
        "message-id",
    ):

        if header_counts.get(
            header_name,
            0,
        ) > 1:

            context.add_warning(
                "DUPLICATE_EMAIL_HEADER",
                f"Duplicate {header_name} header detected.",
                source_path,
            )

    for defect in message.defects:

        raise EmailStructureError(
            "Malformed MIME structure detected: "
            f"{type(defect).__name__}"
        )


# ============================================================
# MIME BOUNDARY SECURITY
# ============================================================

def validate_mime_boundary(
    message: Message,
    context: EmailSecurityContext,
) -> None:

    if message.get_content_maintype() != "multipart":
        return

    boundary = message.get_boundary()

    if not boundary:

        raise EmailStructureError(
            "Multipart email has no MIME boundary."
        )

    if len(boundary) > MAX_BOUNDARY_LENGTH:

        raise EmailStructureError(
            "MIME boundary exceeds its length limit."
        )

    if not BOUNDARY_PATTERN.fullmatch(boundary):

        raise EmailStructureError(
            "Invalid MIME boundary characters."
        )

    if boundary.endswith(" "):

        raise EmailStructureError(
            "MIME boundary has an unsafe trailing space."
        )

    if boundary in context.boundaries:

        raise EmailStructureError(
            "Repeated MIME boundary detected."
        )

    context.boundaries.add(boundary)


# ============================================================
# TRANSFER ENCODING VALIDATION
# ============================================================

def get_transfer_encoding(
    message: Message,
) -> str:

    encoding = str(
        message.get(
            "Content-Transfer-Encoding",
            "7bit",
        )
    ).strip().lower()

    if encoding not in SUPPORTED_TRANSFER_ENCODINGS:

        raise EmailTransferEncodingError(
            "Unsupported MIME transfer encoding."
        )

    return encoding


def get_raw_payload_bytes(
    message: Message,
) -> bytes:

    # Access the original stored payload because
    # get_payload() may perform charset conversion.

    payload = message._payload

    if payload is None:
        return b""

    if isinstance(payload, bytes):
        return payload

    if not isinstance(payload, str):

        raise EmailStructureError(
            "Invalid MIME payload representation."
        )

    try:

        return payload.encode(
            "ascii",
            errors="surrogateescape",
        )

    except UnicodeEncodeError:

        raise EmailStructureError(
            "Original MIME payload bytes are unavailable."
        ) from None


def validate_base64_payload(
    payload: bytes,
) -> bytes:

    compact = re.sub(
        rb"[ \t\r\n]+",
        b"",
        payload,
    )

    try:

        decoded = base64.b64decode(
            compact,
            validate=True,
        )

    except (
        binascii.Error,
        ValueError,
    ):

        raise EmailTransferEncodingError(
            "Malformed base64 email payload."
        ) from None

    return decoded


def validate_quoted_printable_payload(
    payload: bytes,
) -> None:

    if INVALID_QUOTED_PRINTABLE_PATTERN.search(
        payload
    ):

        raise EmailTransferEncodingError(
            "Malformed quoted-printable email payload."
        )

    if any(
        value > 126
        or (
            value < 32
            and value not in (9, 10, 13)
        )
        for value in payload
    ):

        raise EmailTransferEncodingError(
            "Invalid raw quoted-printable characters."
        )


def decode_secure_payload(
    message: Message,
    context: EmailSecurityContext,
) -> bytes:

    encoding = get_transfer_encoding(
        message
    )

    context.transfer_encodings.add(
        encoding
    )

    raw_payload = get_raw_payload_bytes(
        message
    )

    if encoding == "base64":

        decoded = validate_base64_payload(
            raw_payload
        )

    else:

        if encoding == "quoted-printable":

            validate_quoted_printable_payload(
                raw_payload
            )

        elif encoding == "7bit":

            if any(
                value > 127
                for value in raw_payload
            ):

                raise EmailTransferEncodingError(
                    "Non-ASCII bytes in a 7bit MIME payload."
                )

        decoded = message.get_payload(
            decode=True
        )

        if decoded is None:
            decoded = b""

    if not isinstance(decoded, bytes):

        raise EmailStructureError(
            "MIME payload could not be decoded."
        )

    for defect in message.defects:

        raise EmailTransferEncodingError(
            "MIME payload decoding defect: "
            f"{type(defect).__name__}"
        )

    context.total_decoded_bytes += len(
        decoded
    )

    if (
        context.total_decoded_bytes
        > MAX_TOTAL_DECODED_BYTES
    ):

        raise EmailResourceLimitError(
            "Email exceeds its decoded payload limit."
        )

    return decoded


# ============================================================
# TEXT BODY SECURITY
# ============================================================

def inspect_text_body(
    message: Message,
    payload: bytes,
    context: EmailSecurityContext,
    source_path: str,
) -> None:

    if len(payload) > MAX_BODY_BYTES:

        raise EmailResourceLimitError(
            "Email body exceeds its byte limit."
        )

    context.text_body_count += 1

    declared_charset = (
        message.get_content_charset()
        or "utf-8"
    )

    try:

        charset = validate_charset(
            declared_charset
        )

    except EmailCharsetSecurityError:

        context.add_warning(
            "UNSUPPORTED_EMAIL_CHARSET",
            "Email declares an unsupported text charset.",
            source_path,
        )

        return

    context.charsets.add(
        charset
    )

    try:

        text = payload.decode(
            charset,
            errors="strict",
        )

    except (
        UnicodeError,
        LookupError,
        TypeError,
        ValueError,
    ):

        context.add_warning(
            "INVALID_CHARSET_PAYLOAD",
            "Email body does not match its declared charset.",
            source_path,
        )

        return

    if any(
        unicodedata.category(character) == "Cc"
        and character not in "\r\n\t"
        for character in text
    ):

        context.add_warning(
            "UNSAFE_TEXT_CONTROLS",
            "Decoded email body contains control characters.",
            source_path,
        )


# ============================================================
# ATTACHMENT SECURITY INSPECTION
# ============================================================

def inspect_attachment(
    message: Message,
    payload: bytes | None,
    context: EmailSecurityContext,
    source_path: str,
) -> None:

    context.attachment_count += 1

    if context.attachment_count > MAX_ATTACHMENTS:

        raise EmailResourceLimitError(
            "Email contains too many attachments."
        )

    original_filename = message.get_filename()

    filename = normalize_attachment_filename(
        original_filename
    )

    content_type = (
        message.get_content_type().lower()
    )

    if original_filename and (
        filename != original_filename
    ):

        context.add_warning(
            "ATTACHMENT_FILENAME_NORMALIZED",
            "Attachment filename required normalization.",
            source_path,
        )

    if filename and len(filename) > 255:

        raise EmailAttachmentSecurityError(
            "Attachment filename exceeds its length limit."
        )

    if is_blocked_attachment_filename(filename):

        raise EmailAttachmentSecurityError(
            "Executable or script attachment detected."
        )

    if content_type in BLOCKED_ATTACHMENT_MIME_TYPES:

        raise EmailAttachmentSecurityError(
            "Prohibited attachment MIME type."
        )

    size_bytes = None
    file_hash = None
    executable_detected = False

    archive_detected = is_archive_filename(
        filename
    )

    if payload is not None:

        size_bytes = len(payload)

        if size_bytes > MAX_ATTACHMENT_BYTES:

            raise EmailResourceLimitError(
                "Attachment exceeds its size limit."
            )

        file_hash = hashlib.sha256(
            payload
        ).hexdigest()

        executable_detected = (
            detect_executable_signature(
                payload
            )
        )

        if executable_detected:

            raise EmailAttachmentSecurityError(
                "Executable attachment signature detected."
            )

        archive_detected = (
            archive_detected
            or detect_archive_signature(
                payload
            )
        )

    if archive_detected:

        context.add_warning(
            "ARCHIVE_ATTACHMENT_DETECTED",
            "Archive or ZIP-based attachment was not opened.",
            source_path,
        )

    if payload is None:

        context.add_warning(
            "COMPOSITE_ATTACHMENT",
            "Composite attachment requires separate validation.",
            source_path,
        )

    context.add_warning(
        "ATTACHMENT_NOT_VERIFIED",
        "Attachment content has not been independently verified.",
        source_path,
    )

    context.attachments.append(
        EmailAttachmentSecurityReport(
            filename=filename,
            content_type=content_type,
            size_bytes=size_bytes,
            sha256=file_hash,
            source_path=source_path,
            suspicious=(
                archive_detected
                or payload is None
                or filename != original_filename
            ),
            archive_detected=archive_detected,
            executable_detected=executable_detected,
        )
    )


# ============================================================
# RECURSIVE MIME SECURITY INSPECTION
# ============================================================

def inspect_mime_part(
    message: Message,
    context: EmailSecurityContext,
    *,
    depth: int = 0,
    source_path: str = "message",
) -> None:

    if depth > MAX_MIME_DEPTH:

        raise EmailResourceLimitError(
            "Email exceeds its MIME nesting depth."
        )

    context.mime_parts += 1

    if context.mime_parts > MAX_MIME_PARTS:

        raise EmailResourceLimitError(
            "Email contains too many MIME parts."
        )

    context.maximum_mime_depth = max(
        context.maximum_mime_depth,
        depth,
    )

    validate_message_headers(
        message,
        context,
        source_path,
    )

    content_type = (
        message.get_content_type().lower()
    )

    disposition = (
        message.get_content_disposition()
    )

    filename = message.get_filename()

    is_attachment = (
        disposition == "attachment"
        or filename is not None
    )

    encoding = get_transfer_encoding(
        message
    )

    context.transfer_encodings.add(
        encoding
    )

    if content_type in {
        "multipart/encrypted",
        "multipart/signed",
        "application/pkcs7-mime",
        "application/pgp-encrypted",
    }:

        context.add_warning(
            "CRYPTOGRAPHIC_EMAIL_CONTENT",
            "Encrypted or signed content is not authenticated.",
            source_path,
        )

    if message.is_multipart():

        if encoding not in {
            "7bit",
            "8bit",
        }:

            raise EmailTransferEncodingError(
                "Unsupported composite MIME transfer encoding."
            )

        validate_mime_boundary(
            message,
            context,
        )

        if is_attachment:

            inspect_attachment(
                message,
                None,
                context,
                source_path,
            )

        payload = message.get_payload()

        if not isinstance(payload, list):

            raise EmailStructureError(
                "Invalid multipart MIME payload."
            )

        if not payload:

            raise EmailStructureError(
                "Multipart email contains no MIME parts."
            )

        for index, child in enumerate(
            payload,
            start=1,
        ):

            if not isinstance(child, Message):

                raise EmailStructureError(
                    "Invalid nested MIME message."
                )

            inspect_mime_part(
                child,
                context,
                depth=depth + 1,
                source_path=(
                    f"{source_path}.{index}"
                ),
            )

        return

    if message.get_content_maintype() == "multipart":

        raise EmailStructureError(
            "Malformed multipart MIME content."
        )

    if content_type == "message/rfc822":

        raise EmailStructureError(
            "Forwarded email could not be parsed."
        )

    payload = decode_secure_payload(
        message,
        context,
    )

    if is_attachment:

        inspect_attachment(
            message,
            payload,
            context,
            source_path,
        )

        return

    if content_type in {
        "text/plain",
        "text/html",
    }:

        inspect_text_body(
            message,
            payload,
            context,
            source_path,
        )

        return

    inspect_attachment(
        message,
        payload,
        context,
        source_path,
    )


# ============================================================
# EMAIL SECURITY VALIDATOR
# ============================================================

class EmailSecurityValidator:

    def validate(
        self,
        filename: str,
        file_bytes: bytes,
    ) -> EmailSecurityReport:

        validation = validate_document(
            filename,
            file_bytes,
        )

        if (
            validation.document_format
            != DocumentFormat.EML
        ):

            raise UnsupportedDocumentError(
                "Email security validation requires an EML file."
            )

        validate_raw_email_resources(
            file_bytes
        )

        context = EmailSecurityContext()

        try:

            message = BytesParser(
                policy=policy.default
            ).parsebytes(
                file_bytes
            )

        except RecursionError:

            raise EmailResourceLimitError(
                "Email parser nesting limit exceeded."
            ) from None

        except MemoryError:

            raise EmailResourceLimitError(
                "Email parser memory limit exceeded."
            ) from None

        except Exception:

            raise EmailStructureError(
                "Email MIME structure could not be parsed."
            ) from None

        try:

            inspect_mime_part(
                message,
                context,
            )

        except EmailSecurityError:

            raise

        except RecursionError:

            raise EmailResourceLimitError(
                "Email inspection nesting limit exceeded."
            ) from None

        except MemoryError:

            raise EmailResourceLimitError(
                "Email inspection memory limit exceeded."
            ) from None

        except Exception:

            raise EmailStructureError(
                "Email security inspection failed."
            ) from None

        context.add_warning(
            "EMAIL_AUTHENTICITY_NOT_VERIFIED",
            "Email sender identity and authenticity "
            "have not been independently verified.",
            "message",
        )

        return EmailSecurityReport(
            filename=validation.filename,
            file_hash=validation.file_hash,
            file_size_bytes=(
                validation.file_size_bytes
            ),
            mime_parts=context.mime_parts,
            maximum_mime_depth=(
                context.maximum_mime_depth
            ),
            total_headers=context.total_headers,
            total_decoded_bytes=(
                context.total_decoded_bytes
            ),
            attachment_count=(
                context.attachment_count
            ),
            text_body_count=(
                context.text_body_count
            ),
            charsets=tuple(
                sorted(context.charsets)
            ),
            transfer_encodings=tuple(
                sorted(
                    context.transfer_encodings
                )
            ),
            attachments=tuple(
                context.attachments
            ),
            warnings=tuple(
                context.warnings
            ),
            security_passed=True,
        )


# ============================================================
# PUBLIC INTERFACE
# ============================================================

email_security_validator = (
    EmailSecurityValidator()
)


def validate_email_security(
    filename: str,
    file_bytes: bytes,
) -> EmailSecurityReport:

    return email_security_validator.validate(
        filename,
        file_bytes,
    )
