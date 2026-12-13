import hashlib
import io
import re
import stat
import unicodedata
import zipfile

from pathlib import PurePosixPath

from defusedxml import ElementTree
from pydantic import BaseModel, ConfigDict

from backend.core.config import settings
from backend.models.document import DocumentFormat


# ============================================================
# SECURITY LIMITS
# ============================================================

MAX_FILE_SIZE_BYTES = settings.max_upload_size_mb * 1024 * 1024

MAX_FILENAME_LENGTH = 255

MAX_ARCHIVE_ENTRIES = 1000

MAX_UNCOMPRESSED_BYTES = 50 * 1024 * 1024

MAX_ARCHIVE_ENTRY_BYTES = 20 * 1024 * 1024

MAX_COMPRESSION_RATIO = 200

MAX_ARCHIVE_PATH_LENGTH = 1024

MAX_EMAIL_HEADER_BYTES = 128 * 1024

MAX_EMAIL_HEADER_LINES = 1000

MAX_EMAIL_HEADER_LINE_BYTES = 10000

MAX_EMAIL_PHYSICAL_LINES = 200000

EMAIL_HEADER_PATTERN = re.compile(
    rb"^[\x21-\x39\x3b-\x7e]+:"
)

EMAIL_IDENTIFICATION_HEADERS = frozenset({
    b"from",
    b"to",
    b"cc",
    b"bcc",
    b"subject",
    b"date",
    b"message-id",
    b"mime-version",
    b"content-type",
    b"received",
    b"sender",
    b"return-path",
    b"reply-to",
})


# ============================================================
# SUPPORTED FORMATS
# ============================================================

SUPPORTED_EXTENSIONS = {
    ".pdf": DocumentFormat.PDF,
    ".docx": DocumentFormat.DOCX,
    ".xlsx": DocumentFormat.XLSX,
    ".csv": DocumentFormat.CSV,
    ".txt": DocumentFormat.TXT,
    ".eml": DocumentFormat.EML,
    ".html": DocumentFormat.HTML,
    ".htm": DocumentFormat.HTML,
    ".json": DocumentFormat.JSON,
    ".xml": DocumentFormat.XML,
    ".jpg": DocumentFormat.JPEG,
    ".jpeg": DocumentFormat.JPEG,
    ".png": DocumentFormat.PNG,
    ".webp": DocumentFormat.WEBP,
    ".tif": DocumentFormat.TIFF,
    ".tiff": DocumentFormat.TIFF,
    ".bmp": DocumentFormat.BMP,
}


MIME_TYPES = {
    DocumentFormat.PDF: "application/pdf",

    DocumentFormat.DOCX: (
        "application/vnd.openxmlformats-officedocument."
        "wordprocessingml.document"
    ),

    DocumentFormat.XLSX: (
        "application/vnd.openxmlformats-officedocument."
        "spreadsheetml.sheet"
    ),

    DocumentFormat.CSV: "text/csv",
    DocumentFormat.TXT: "text/plain",
    DocumentFormat.EML: "message/rfc822",
    DocumentFormat.HTML: "text/html",
    DocumentFormat.JSON: "application/json",
    DocumentFormat.XML: "application/xml",
    DocumentFormat.JPEG: "image/jpeg",
    DocumentFormat.PNG: "image/png",
    DocumentFormat.WEBP: "image/webp",
    DocumentFormat.TIFF: "image/tiff",
    DocumentFormat.BMP: "image/bmp",
}


# EML requires independent MIME-aware validation.
# XML receives mandatory streaming security validation
# before its text encoding is checked.

TEXT_FORMATS = frozenset({
    DocumentFormat.TXT,
    DocumentFormat.CSV,
    DocumentFormat.HTML,
    DocumentFormat.JSON,
    DocumentFormat.XML,
})


BLOCKED_ARCHIVE_EXTENSIONS = (
    ".exe",
    ".dll",
    ".bat",
    ".cmd",
    ".ps1",
    ".vbs",
    ".js",
    ".jar",
    ".msi",
    ".com",
    ".scr",
    ".zip",
    ".rar",
    ".7z",
    ".bin",
)


WINDOWS_RESERVED_NAMES = frozenset({
    "CON",
    "PRN",
    "AUX",
    "NUL",
    "COM1",
    "COM2",
    "COM3",
    "COM4",
    "COM5",
    "COM6",
    "COM7",
    "COM8",
    "COM9",
    "LPT1",
    "LPT2",
    "LPT3",
    "LPT4",
    "LPT5",
    "LPT6",
    "LPT7",
    "LPT8",
    "LPT9",
})


# ============================================================
# SECURITY EXCEPTIONS
# ============================================================

class DocumentValidationError(Exception):
    pass


class UnsupportedDocumentError(DocumentValidationError):
    pass


class DocumentSizeLimitError(DocumentValidationError):
    pass


class DocumentSignatureError(DocumentValidationError):
    pass


class UnsafeDocumentError(DocumentValidationError):
    pass


class DocumentArchiveError(DocumentValidationError):
    pass


# ============================================================
# VALIDATION RESULT
# ============================================================

class DocumentValidationResult(BaseModel):

    model_config = ConfigDict(
        extra="forbid",
        frozen=True,
    )

    filename: str

    extension: str

    document_format: DocumentFormat

    mime_type: str

    file_size_bytes: int

    file_hash: str

    detected_encoding: str | None = None

    archive_entries: int | None = None

    uncompressed_size_bytes: int | None = None

    validation_passed: bool = True


# ============================================================
# FILENAME VALIDATION
# ============================================================

def contains_control_characters(value: str) -> bool:

    return any(
        ord(character) < 32
        or ord(character) == 127
        for character in value
    )


def is_reserved_windows_name(value: str) -> bool:

    base_name = value.split(".", 1)[0]

    return (
        base_name.rstrip(" ").upper()
        in WINDOWS_RESERVED_NAMES
    )


def normalize_filename(filename: str) -> str:

    if not isinstance(filename, str):

        raise DocumentValidationError(
            "Filename must be a string."
        )

    if contains_control_characters(filename):

        raise UnsafeDocumentError(
            "Filename contains control characters."
        )

    filename = filename.replace("\\", "/")

    filename = filename.rsplit("/", 1)[-1].strip()

    filename = unicodedata.normalize(
        "NFC",
        filename,
    )

    if not filename or filename in {".", ".."}:

        raise DocumentValidationError(
            "Filename is empty or invalid."
        )

    if len(filename) > MAX_FILENAME_LENGTH:

        raise DocumentValidationError(
            "Filename exceeds the allowed length."
        )

    if re.search(r'[<>:"|?*]', filename):

        raise UnsafeDocumentError(
            "Filename contains prohibited characters."
        )

    if filename.endswith("."):

        raise UnsafeDocumentError(
            "Filename contains an unsafe trailing dot."
        )

    if is_reserved_windows_name(filename):

        raise UnsafeDocumentError(
            "Filename uses a reserved device name."
        )

    return filename


# ============================================================
# FILE HASH
# ============================================================

def generate_document_hash(file_bytes: bytes) -> str:

    return hashlib.sha256(file_bytes).hexdigest()


# ============================================================
# BASIC FILE VALIDATION
# ============================================================

def validate_file_content(file_bytes: bytes) -> None:

    if not isinstance(file_bytes, bytes):

        raise DocumentValidationError(
            "Document content must be bytes."
        )

    if not file_bytes:

        raise DocumentValidationError(
            "Document is empty."
        )

    if len(file_bytes) > MAX_FILE_SIZE_BYTES:

        raise DocumentSizeLimitError(
            "Document exceeds the maximum upload size."
        )


def detect_document_format(
    filename: str,
) -> tuple[str, DocumentFormat]:

    extension = PurePosixPath(filename).suffix.lower()

    document_format = SUPPORTED_EXTENSIONS.get(
        extension
    )

    if document_format is None:

        raise UnsupportedDocumentError(
            "Unsupported document format."
        )

    return extension, document_format


# ============================================================
# TEXT ENCODING VALIDATION
# ============================================================

def decode_document_text(
    file_bytes: bytes,
) -> tuple[str, str]:

    if file_bytes.startswith(
        (b"\xff\xfe\x00\x00", b"\x00\x00\xfe\xff")
    ):

        encoding = "utf-32"

    elif file_bytes.startswith(
        (b"\xff\xfe", b"\xfe\xff")
    ):

        encoding = "utf-16"

    else:

        encoding = "utf-8-sig"

    try:

        text = file_bytes.decode(
            encoding,
            errors="strict",
        )

    except UnicodeDecodeError:

        raise DocumentSignatureError(
            "Unsupported or invalid text encoding."
        ) from None

    if "\x00" in text:

        raise UnsafeDocumentError(
            "Text document contains null characters."
        )

    if any(
        ord(character) < 32
        and character not in "\n\r\t"
        for character in text
    ):

        raise UnsafeDocumentError(
            "Text document contains binary control data."
        )

    if not text.strip():

        raise DocumentValidationError(
            "Text document has no readable content."
        )

    return text, encoding


# ============================================================
# INTERNATIONAL EMAIL VALIDATION
# ============================================================

def validate_email_content(
    file_bytes: bytes,
) -> None:

    """
    Validate the outer RFC 5322 email structure.

    Do not decode the entire email using a single
    character encoding.

    Individual MIME parts are decoded by the
    dedicated email extraction engine.
    """

    validate_file_content(file_bytes)

    if not file_bytes.strip():

        raise DocumentValidationError(
            "Email document has no readable content."
        )

    # UTF-16 and UTF-32 are not supported as
    # encodings for the entire EML container.

    if file_bytes.startswith(
        (
            b"\xff\xfe",
            b"\xfe\xff",
            b"\x00\x00\xfe\xff",
        )
    ):

        raise DocumentSignatureError(
            "Unsupported email container encoding."
        )

    # Binary attachments must be transported
    # using a supported MIME representation.

    if b"\x00" in file_bytes:

        raise UnsafeDocumentError(
            "Email contains null bytes."
        )

    # Permit legacy ISO-2022 escape sequences.
    # Other unexpected raw ASCII control bytes
    # remain prohibited.

    for value in file_bytes:

        if (
            value < 32
            and value not in (
                9,
                10,
                13,
                27,
            )
        ) or value == 127:

            raise UnsafeDocumentError(
                "Email contains prohibited control bytes."
            )

    physical_lines = (
        file_bytes.count(b"\n")
        + file_bytes.count(b"\r")
        - file_bytes.count(b"\r\n")
    )

    if not file_bytes.endswith(
        (b"\n", b"\r")
    ):

        physical_lines += 1

    if physical_lines > MAX_EMAIL_PHYSICAL_LINES:

        raise DocumentSizeLimitError(
            "Email exceeds the physical line limit."
        )

    # Only inspect the bounded outer header region.
    # Do not decode or modify the original MIME body.

    header_sample = file_bytes[
        :MAX_EMAIL_HEADER_BYTES + 4
    ]

    normalized_sample = (
        header_sample
        .replace(b"\r\n", b"\n")
        .replace(b"\r", b"\n")
    )

    separator_position = normalized_sample.find(
        b"\n\n"
    )

    if separator_position < 0:

        if len(file_bytes) > MAX_EMAIL_HEADER_BYTES:

            raise DocumentSizeLimitError(
                "Email header section exceeds its limit."
            )

        raise DocumentSignatureError(
            "Email header and body separator is missing."
        )

    # Check the original byte length as well as
    # the normalized header length.

    original_separator = re.search(
        rb"(?:\r\n|\r|\n)(?:\r\n|\r|\n)",
        header_sample,
    )

    # Determine the actual separator using explicit
    # newline combinations to avoid treating CRLF
    # as two separate line endings.

    separator_matches = [
        match.start()
        for match in re.finditer(
            rb"\r\n\r\n|\n\n|\r\r|\r\n\n|\n\r\n",
            header_sample,
        )
    ]

    if not separator_matches:

        raise DocumentSignatureError(
            "Email header separator is invalid."
        )

    if min(separator_matches) > MAX_EMAIL_HEADER_BYTES:

        raise DocumentSizeLimitError(
            "Email header section exceeds its limit."
        )

    header_bytes = normalized_sample[
        :separator_position
    ]

    if not header_bytes.strip():

        raise DocumentSignatureError(
            "Email header section is empty."
        )

    header_lines = header_bytes.split(b"\n")

    if len(header_lines) > MAX_EMAIL_HEADER_LINES:

        raise DocumentSizeLimitError(
            "Email contains too many header lines."
        )

    previous_header_exists = False

    recognized_headers = set()

    for line in header_lines:

        if len(line) > MAX_EMAIL_HEADER_LINE_BYTES:

            raise DocumentSizeLimitError(
                "Email header line exceeds its limit."
            )

        if any(
            (
                value < 32
                and value != 9
            )
            or value == 127
            for value in line
        ):

            raise UnsafeDocumentError(
                "Email header contains unsafe control bytes."
            )

        # Folded RFC email headers begin with
        # a space or horizontal tab.

        if line.startswith(
            (b" ", b"\t")
        ):

            if not previous_header_exists:

                raise DocumentSignatureError(
                    "Invalid email header continuation."
                )

            continue

        if not EMAIL_HEADER_PATTERN.match(line):

            raise DocumentSignatureError(
                "Invalid email header structure."
            )

        header_name = (
            line.split(b":", 1)[0].lower()
        )

        if header_name in EMAIL_IDENTIFICATION_HEADERS:

            recognized_headers.add(
                header_name
            )

        previous_header_exists = True

    if not recognized_headers:

        raise DocumentSignatureError(
            "No recognizable email headers were found."
        )

    # Validation confirms the outer email structure,
    # not sender identity, attachment safety or
    # authenticity of the email contents.


# ============================================================
# BINARY FILE SIGNATURE VALIDATION
# ============================================================

def validate_binary_signature(
    file_bytes: bytes,
    document_format: DocumentFormat,
) -> None:

    valid = False

    if document_format == DocumentFormat.PDF:

        valid = file_bytes.startswith(b"%PDF-")

    elif document_format == DocumentFormat.JPEG:

        valid = file_bytes.startswith(
            b"\xff\xd8\xff"
        )

    elif document_format == DocumentFormat.PNG:

        valid = file_bytes.startswith(
            b"\x89PNG\r\n\x1a\n"
        )

    elif document_format == DocumentFormat.WEBP:

        valid = (
            len(file_bytes) >= 12
            and file_bytes[:4] == b"RIFF"
            and file_bytes[8:12] == b"WEBP"
        )

    elif document_format == DocumentFormat.TIFF:

        valid = file_bytes.startswith(
            (
                b"II\x2a\x00",
                b"MM\x00\x2a",
            )
        )

    elif document_format == DocumentFormat.BMP:

        valid = file_bytes.startswith(b"BM")

    elif document_format in {
        DocumentFormat.DOCX,
        DocumentFormat.XLSX,
    }:

        valid = file_bytes.startswith(
            b"PK\x03\x04"
        )

    if not valid:

        raise DocumentSignatureError(
            "File signature does not match its extension."
        )


# ============================================================
# ORIGINAL ARCHIVE PATH VALIDATION
# ============================================================

def get_original_archive_name(
    entry: zipfile.ZipInfo,
) -> str:

    original_name = getattr(
        entry,
        "orig_filename",
        entry.filename,
    )

    if not isinstance(original_name, str):

        raise UnsafeDocumentError(
            "Invalid original archive filename."
        )

    return original_name


def validate_archive_path(name: str) -> None:

    if not isinstance(name, str) or not name:

        raise UnsafeDocumentError(
            "Archive contains an empty or invalid path."
        )

    if len(name) > MAX_ARCHIVE_PATH_LENGTH:

        raise UnsafeDocumentError(
            "Archive path exceeds the allowed length."
        )

    if contains_control_characters(name):

        raise UnsafeDocumentError(
            "Archive path contains control characters."
        )

    if (
        "\\" in name
        or name.startswith("/")
        or re.search(r'[<>:"|?*]', name)
    ):

        raise UnsafeDocumentError(
            "Unsafe archive entry path detected."
        )

    path = name[:-1] if name.endswith("/") else name

    parts = path.split("/")

    for part in parts:

        if not part or part in {".", ".."}:

            raise UnsafeDocumentError(
                "Archive contains an unsafe path segment."
            )

        if part.endswith((" ", ".")):

            raise UnsafeDocumentError(
                "Archive path contains an ambiguous segment."
            )

        if is_reserved_windows_name(part):

            raise UnsafeDocumentError(
                "Archive contains a reserved device name."
            )


def get_normalized_archive_key(
    entry: zipfile.ZipInfo,
) -> str:

    original_name = get_original_archive_name(entry)

    return unicodedata.normalize(
        "NFC",
        original_name.rstrip("/").casefold(),
    )


# ============================================================
# ARCHIVE ENTRY SECURITY
# ============================================================

def validate_archive_entry(
    entry: zipfile.ZipInfo,
) -> None:

    original_name = get_original_archive_name(entry)

    validate_archive_path(original_name)

    validate_archive_path(entry.filename)

    if original_name != entry.filename:

        raise UnsafeDocumentError(
            "Archive filename was unexpectedly normalized."
        )

    unix_mode = entry.external_attr >> 16

    if stat.S_ISLNK(unix_mode):

        raise UnsafeDocumentError(
            "Archive contains a symbolic link."
        )

    if entry.create_system == 3:

        file_type = stat.S_IFMT(unix_mode)

        if file_type not in {
            0,
            stat.S_IFREG,
            stat.S_IFDIR,
        }:

            raise UnsafeDocumentError(
                "Archive contains an unsupported special file."
            )

        if (
            file_type == stat.S_IFDIR
            and not entry.is_dir()
        ):

            raise UnsafeDocumentError(
                "Archive directory metadata is inconsistent."
            )

        if (
            file_type == stat.S_IFREG
            and entry.is_dir()
        ):

            raise UnsafeDocumentError(
                "Archive file metadata is inconsistent."
            )

    if entry.flag_bits & 0x1:

        raise UnsafeDocumentError(
            "Encrypted archive entries are not supported."
        )

    if entry.compress_type not in {
        zipfile.ZIP_STORED,
        zipfile.ZIP_DEFLATED,
    }:

        raise UnsafeDocumentError(
            "Unsupported archive compression method."
        )

    if (
        entry.file_size < 0
        or entry.compress_size < 0
    ):

        raise DocumentArchiveError(
            "Archive contains invalid size metadata."
        )

    if entry.file_size > MAX_ARCHIVE_ENTRY_BYTES:

        raise DocumentSizeLimitError(
            "Archive entry exceeds the size limit."
        )

    if entry.is_dir() and entry.file_size != 0:

        raise UnsafeDocumentError(
            "Archive directory contains unexpected data."
        )

    if entry.file_size > 0:

        ratio = (
            entry.file_size
            / max(entry.compress_size, 1)
        )

        if ratio > MAX_COMPRESSION_RATIO:

            raise UnsafeDocumentError(
                "Suspicious archive compression ratio."
            )

    lowered = original_name.casefold()

    if (
        lowered.endswith(BLOCKED_ARCHIVE_EXTENSIONS)
        or "vbaproject" in lowered
        or "vbadata" in lowered
        or "activex/" in lowered
        or "embeddings/" in lowered
        or "externallinks/" in lowered
        or "macrosheets/" in lowered
    ):

        raise UnsafeDocumentError(
            "Archive contains prohibited active "
            "or embedded content."
        )


# ============================================================
# ARCHIVE PATH COLLISION PROTECTION
# ============================================================

def validate_archive_paths(
    entries: list[zipfile.ZipInfo],
) -> None:

    seen_paths: dict[str, bool] = {}

    for entry in entries:

        validate_archive_entry(entry)

        normalized_key = get_normalized_archive_key(
            entry
        )

        if normalized_key in seen_paths:

            raise UnsafeDocumentError(
                "Duplicate archive entry detected."
            )

        seen_paths[normalized_key] = entry.is_dir()

    for path in seen_paths:

        parts = path.split("/")

        for index in range(1, len(parts)):

            parent = "/".join(parts[:index])

            if (
                parent in seen_paths
                and not seen_paths[parent]
            ):

                raise UnsafeDocumentError(
                    "Archive contains a file-directory collision."
                )


# ============================================================
# SAFE INTERNAL OFFICE XML VALIDATION
# ============================================================

def validate_xml_content(file_bytes: bytes):

    """
    Parse internal Office XML safely.

    Word and Excel archive validation require the
    parsed XML tree for content type and relationship
    inspection.

    Standalone XML documents use the dedicated
    streaming XML security engine instead.
    """

    try:

        return ElementTree.fromstring(
            file_bytes,
            forbid_dtd=True,
            forbid_entities=True,
            forbid_external=True,
        )

    except Exception:

        raise UnsafeDocumentError(
            "Invalid or unsafe XML content."
        ) from None


# ============================================================
# OFFICE CONTENT TYPE VALIDATION
# ============================================================

def validate_office_content_types(
    root,
    expected_part: str,
    expected_type: str,
) -> bool:

    valid_main_type = False

    for element in root:

        content_type = element.attrib.get(
            "ContentType",
            "",
        )

        lowered_type = content_type.lower()

        if any(
            token in lowered_type
            for token in (
                "macroenabled",
                "vbaproject",
                "activex",
                "oleobject",
            )
        ):

            raise UnsafeDocumentError(
                "Active Office content detected."
            )

        if (
            element.attrib.get("PartName")
            == expected_part
            and content_type == expected_type
        ):

            valid_main_type = True

    return valid_main_type


# ============================================================
# OFFICE RELATIONSHIP VALIDATION
# ============================================================

def validate_office_relationships(root) -> None:

    for element in root:

        target_mode = element.attrib.get(
            "TargetMode",
            "",
        ).strip().lower()

        relationship_type = element.attrib.get(
            "Type",
            "",
        ).lower()

        if target_mode == "external":

            # Hyperlinks remain inert evidence text.
            # They must never be fetched automatically.

            if not relationship_type.endswith(
                "/hyperlink"
            ):

                raise UnsafeDocumentError(
                    "External document resource "
                    "is not supported."
                )


# ============================================================
# OFFICE ARCHIVE VALIDATION
# ============================================================

def validate_office_archive(
    file_bytes: bytes,
    document_format: DocumentFormat,
) -> tuple[int, int]:

    if document_format not in {
        DocumentFormat.DOCX,
        DocumentFormat.XLSX,
    }:

        raise UnsupportedDocumentError(
            "Unsupported Office document format."
        )

    try:

        with zipfile.ZipFile(
            io.BytesIO(file_bytes),
            mode="r",
        ) as archive:

            entries = archive.infolist()

            if not entries:

                raise DocumentArchiveError(
                    "Office archive is empty."
                )

            if len(entries) > MAX_ARCHIVE_ENTRIES:

                raise DocumentSizeLimitError(
                    "Archive contains too many entries."
                )

            validate_archive_paths(entries)

            total_size = 0

            for entry in entries:

                total_size += entry.file_size

                if total_size > MAX_UNCOMPRESSED_BYTES:

                    raise DocumentSizeLimitError(
                        "Archive exceeds decompression limits."
                    )

            names = {
                entry.filename
                for entry in entries
                if not entry.is_dir()
            }

            required_files = {
                "[Content_Types].xml",
                "_rels/.rels",
            }

            if document_format == DocumentFormat.DOCX:

                required_files.add(
                    "word/document.xml"
                )

                expected_part = "/word/document.xml"

                expected_type = (
                    "application/vnd.openxmlformats-"
                    "officedocument.wordprocessingml."
                    "document.main+xml"
                )

            else:

                required_files.add(
                    "xl/workbook.xml"
                )

                expected_part = "/xl/workbook.xml"

                expected_type = (
                    "application/vnd.openxmlformats-"
                    "officedocument.spreadsheetml."
                    "sheet.main+xml"
                )

            if not required_files.issubset(names):

                raise DocumentSignatureError(
                    "Office document structure is invalid."
                )

            actual_total = 0

            valid_main_type = False

            for entry in entries:

                with archive.open(entry) as stream:

                    content = stream.read(
                        MAX_ARCHIVE_ENTRY_BYTES + 1
                    )

                if (
                    len(content) > MAX_ARCHIVE_ENTRY_BYTES
                    or len(content) != entry.file_size
                ):

                    raise DocumentArchiveError(
                        "Invalid archive entry size."
                    )

                actual_total += len(content)

                if actual_total > MAX_UNCOMPRESSED_BYTES:

                    raise DocumentSizeLimitError(
                        "Decompression limit exceeded."
                    )

                if entry.is_dir():

                    continue

                lowered = entry.filename.lower()

                if lowered.endswith((".xml", ".rels")):

                    root = validate_xml_content(content)

                    if entry.filename == "[Content_Types].xml":

                        valid_main_type = (
                            validate_office_content_types(
                                root,
                                expected_part,
                                expected_type,
                            )
                        )

                    if lowered.endswith(".rels"):

                        validate_office_relationships(root)

            if not valid_main_type:

                raise DocumentSignatureError(
                    "Office document content type is invalid."
                )

            return len(entries), actual_total

    except DocumentValidationError:

        raise

    except (
        zipfile.BadZipFile,
        RuntimeError,
        OSError,
        ValueError,
        NotImplementedError,
        EOFError,
    ):

        raise DocumentArchiveError(
            "Office archive is corrupted or unreadable."
        ) from None


# ============================================================
# UNIVERSAL DOCUMENT VALIDATOR
# ============================================================

class DocumentValidator:

    def validate(
        self,
        filename: str,
        file_bytes: bytes,
    ) -> DocumentValidationResult:

        filename = normalize_filename(filename)

        validate_file_content(file_bytes)

        extension, document_format = (
            detect_document_format(filename)
        )

        detected_encoding = None

        archive_entries = None

        uncompressed_size = None

        file_hash = generate_document_hash(file_bytes)

        # ----------------------------------------------------
        # INTERNATIONAL EMAIL VALIDATION
        # ----------------------------------------------------

        if document_format == DocumentFormat.EML:

            validate_email_content(file_bytes)

            # MIME parts may use different encodings.
            # No single encoding is assumed.

            detected_encoding = None

        # ----------------------------------------------------
        # MANDATORY STANDALONE XML SECURITY VALIDATION
        # ----------------------------------------------------

        elif document_format == DocumentFormat.XML:

            # Lazy import prevents a circular dependency
            # because xml_security imports the shared
            # document validation exceptions.

            from backend.services.xml_security import (
                XMLSecurityReport,
                validate_xml_security,
            )

            # Streaming security validation must happen
            # before building an XML extraction tree.

            security_report = validate_xml_security(
                filename=filename,
                file_bytes=file_bytes,
            )

            # Fail closed if the security report is invalid
            # or does not correspond to the current document.

            if (
                not isinstance(
                    security_report,
                    XMLSecurityReport,
                )
                or security_report.security_passed is not True
                or security_report.filename != filename
                or security_report.file_size_bytes
                != len(file_bytes)
                or security_report.file_hash != file_hash
            ):

                raise UnsafeDocumentError(
                    "XML security report validation failed."
                )

            # Preserve the existing text encoding contract.

            _, detected_encoding = decode_document_text(
                file_bytes
            )

        # ----------------------------------------------------
        # OTHER TEXT DOCUMENT VALIDATION
        # ----------------------------------------------------

        elif document_format in TEXT_FORMATS:

            _, detected_encoding = decode_document_text(
                file_bytes
            )

        # ----------------------------------------------------
        # BINARY DOCUMENT VALIDATION
        # ----------------------------------------------------

        else:

            validate_binary_signature(
                file_bytes,
                document_format,
            )

        # ----------------------------------------------------
        # OFFICE ARCHIVE SECURITY VALIDATION
        # ----------------------------------------------------

        if document_format in {
            DocumentFormat.DOCX,
            DocumentFormat.XLSX,
        }:

            archive_entries, uncompressed_size = (
                validate_office_archive(
                    file_bytes,
                    document_format,
                )
            )

        # ----------------------------------------------------
        # FINAL VALIDATION RESULT
        # ----------------------------------------------------

        return DocumentValidationResult(
            filename=filename,
            extension=extension,
            document_format=document_format,
            mime_type=MIME_TYPES[document_format],
            file_size_bytes=len(file_bytes),
            file_hash=file_hash,
            detected_encoding=detected_encoding,
            archive_entries=archive_entries,
            uncompressed_size_bytes=uncompressed_size,
        )


# ============================================================
# PUBLIC INTERFACE
# ============================================================

document_validator = DocumentValidator()


def validate_document(
    filename: str,
    file_bytes: bytes,
) -> DocumentValidationResult:

    return document_validator.validate(
        filename,
        file_bytes,
    )


def get_supported_formats() -> list[str]:

    return sorted(SUPPORTED_EXTENSIONS.keys())