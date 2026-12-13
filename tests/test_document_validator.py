
import io
import hashlib
import stat
import zipfile

import pytest

from docx import Document
from openpyxl import Workbook

from backend.models.document import DocumentFormat

from backend.services.document_validator import (
    validate_document,
    normalize_filename,
    generate_document_hash,
    decode_document_text,
    get_supported_formats,
    validate_archive_entry,
    DocumentValidationError,
    UnsupportedDocumentError,
    DocumentSizeLimitError,
    DocumentSignatureError,
    UnsafeDocumentError,
    DocumentArchiveError,
    MAX_FILE_SIZE_BYTES,
    MAX_ARCHIVE_ENTRIES,
    MAX_ARCHIVE_ENTRY_BYTES,
)


# ============================================================
# SYNTHETIC DOCUMENT HELPERS
# ============================================================

def create_word_document():
    document = Document()

    document.add_paragraph(
        "International refund request: EUR 150"
    )

    table = document.add_table(rows=1, cols=2)

    table.rows[0].cells[0].text = "Currency"
    table.rows[0].cells[1].text = "EUR"

    buffer = io.BytesIO()
    document.save(buffer)

    return buffer.getvalue()


def create_excel_document():
    workbook = Workbook()

    sheet = workbook.active
    sheet.title = "Transactions"

    sheet.append(["Currency", "Amount"])
    sheet.append(["JPY", 15000])

    buffer = io.BytesIO()

    workbook.save(buffer)
    workbook.close()

    return buffer.getvalue()


def create_archive(
    entries,
    compression=zipfile.ZIP_DEFLATED,
):
    buffer = io.BytesIO()

    with zipfile.ZipFile(
        buffer,
        "w",
        compression=compression,
    ) as archive:

        for name, content in entries:

            entry = zipfile.ZipInfo(name)

            # Preserve the exact synthetic archive path,
            # including backslashes, on every OS.
            entry.filename = name
            entry.orig_filename = name

            entry.create_system = 3
            entry.compress_type = compression

            archive.writestr(entry, content)

    return buffer.getvalue()


# ============================================================
# TEST 01: VALID TEXT DOCUMENT
# ============================================================

def test_valid_text_document():
    result = validate_document(
        "refund.txt",
        b"Refund pending: USD 100",
    )

    assert result.validation_passed
    assert result.document_format == DocumentFormat.TXT
    assert result.mime_type == "text/plain"


# ============================================================
# TEST 02: MULTILINGUAL TEXT
# ============================================================

@pytest.mark.parametrize(
    "text",
    [
        "Refund pending",
        "பணம் திரும்ப வரவில்லை",
        "रिफंड नहीं मिला",
        "返金されていません",
        "尚未收到退款",
        "لم يتم استرداد المبلغ",
        "Remboursement en attente",
        "Rückerstattung ausstehend",
    ],
    ids=[
        "English",
        "Tamil",
        "Hindi",
        "Japanese",
        "Chinese",
        "Arabic",
        "French",
        "German",
    ],
)
def test_multilingual_text(text):
    content = text.encode("utf-8")

    result = validate_document(
        "international.txt",
        content,
    )

    decoded, encoding = decode_document_text(content)

    assert result.validation_passed
    assert result.detected_encoding == "utf-8-sig"
    assert decoded == text
    assert encoding == "utf-8-sig"


# ============================================================
# TEST 03: INTERNATIONAL TEXT ENCODINGS
# ============================================================

@pytest.mark.parametrize(
    "encoding",
    [
        "utf-8-sig",
        "utf-16",
        "utf-32",
    ],
)
def test_text_encodings(encoding):
    original = "International refund: 日本円"

    decoded, detected = decode_document_text(
        original.encode(encoding)
    )

    assert decoded == original
    assert detected == encoding


# ============================================================
# TEST 04: WORD DOCUMENT
# ============================================================

def test_valid_word_document():
    result = validate_document(
        "refund.docx",
        create_word_document(),
    )

    assert result.validation_passed
    assert result.document_format == DocumentFormat.DOCX
    assert result.archive_entries > 0
    assert result.uncompressed_size_bytes > 0


# ============================================================
# TEST 05: EXCEL DOCUMENT
# ============================================================

def test_valid_excel_document():
    result = validate_document(
        "transactions.xlsx",
        create_excel_document(),
    )

    assert result.validation_passed
    assert result.document_format == DocumentFormat.XLSX
    assert result.archive_entries > 0


# ============================================================
# TEST 06: TEXT-BASED FORMATS
# ============================================================

@pytest.mark.parametrize(
    "filename,content,expected_format",
    [
        (
            "transactions.csv",
            b"Currency,Amount\nUSD,100",
            DocumentFormat.CSV,
        ),
        (
            "message.eml",
            b"Subject: Refund\n\nRefund pending",
            DocumentFormat.EML,
        ),
        (
            "receipt.html",
            b"<html><body>USD 100</body></html>",
            DocumentFormat.HTML,
        ),
        (
            "receipt.htm",
            b"<html><body>EUR 150</body></html>",
            DocumentFormat.HTML,
        ),
        (
            "transaction.json",
            b'{"currency":"USD","amount":100}',
            DocumentFormat.JSON,
        ),
        (
            "invoice.xml",
            b"<invoice><amount>100</amount></invoice>",
            DocumentFormat.XML,
        ),
    ],
)
def test_text_based_formats(
    filename,
    content,
    expected_format,
):
    result = validate_document(filename, content)

    assert result.validation_passed
    assert result.document_format == expected_format


# ============================================================
# TEST 07: BINARY SIGNATURE DETECTION
# ============================================================

@pytest.mark.parametrize(
    "filename,content,expected_format",
    [
        (
            "receipt.pdf",
            b"%PDF-1.7\nSynthetic",
            DocumentFormat.PDF,
        ),
        (
            "receipt.jpg",
            b"\xff\xd8\xffsynthetic",
            DocumentFormat.JPEG,
        ),
        (
            "receipt.jpeg",
            b"\xff\xd8\xffsynthetic",
            DocumentFormat.JPEG,
        ),
        (
            "receipt.png",
            b"\x89PNG\r\n\x1a\nsynthetic",
            DocumentFormat.PNG,
        ),
        (
            "receipt.webp",
            b"RIFF\x00\x00\x00\x00WEBP",
            DocumentFormat.WEBP,
        ),
        (
            "receipt.tiff",
            b"II\x2a\x00synthetic",
            DocumentFormat.TIFF,
        ),
        (
            "receipt.tif",
            b"MM\x00\x2asynthetic",
            DocumentFormat.TIFF,
        ),
        (
            "receipt.bmp",
            b"BMsynthetic",
            DocumentFormat.BMP,
        ),
    ],
)
def test_binary_signature_detection(
    filename,
    content,
    expected_format,
):
    result = validate_document(filename, content)

    assert result.document_format == expected_format
    assert result.validation_passed


# ============================================================
# TEST 08: UNSUPPORTED FILE FORMATS
# ============================================================

@pytest.mark.parametrize(
    "filename",
    [
        "program.exe",
        "script.js",
        "archive.zip",
        "macro.docm",
        "macro.xlsm",
        "legacy.doc",
        "legacy.xls",
        "unknown.xyz",
        "no_extension",
    ],
)
def test_unsupported_formats(filename):
    with pytest.raises(UnsupportedDocumentError):
        validate_document(
            filename,
            b"Synthetic content",
        )


# ============================================================
# TEST 09: INVALID BINARY SIGNATURES
# ============================================================

@pytest.mark.parametrize(
    "filename",
    [
        "fake.pdf",
        "fake.jpg",
        "fake.png",
        "fake.webp",
        "fake.tiff",
        "fake.bmp",
        "fake.docx",
        "fake.xlsx",
    ],
)
def test_invalid_binary_signatures(filename):
    with pytest.raises(DocumentSignatureError):
        validate_document(
            filename,
            b"MZ synthetic executable",
        )


# ============================================================
# TEST 10: EMPTY FILE
# ============================================================

def test_empty_file():
    with pytest.raises(DocumentValidationError):
        validate_document("empty.txt", b"")


# ============================================================
# TEST 11: INVALID CONTENT TYPE
# ============================================================

def test_invalid_content_type():
    with pytest.raises(DocumentValidationError):
        validate_document(
            "refund.txt",
            "Not bytes",
        )


# ============================================================
# TEST 12: FILE SIZE LIMIT
# ============================================================

def test_file_size_limit():
    with pytest.raises(DocumentSizeLimitError):
        validate_document(
            "large.txt",
            b"A" * (MAX_FILE_SIZE_BYTES + 1),
        )


# ============================================================
# TEST 13: NULL BYTE PROTECTION
# ============================================================

def test_null_byte_protection():
    with pytest.raises(UnsafeDocumentError):
        validate_document(
            "binary.txt",
            b"Refund\x00pending",
        )


# ============================================================
# TEST 14: BINARY CONTROL CHARACTERS
# ============================================================

def test_binary_control_characters():
    with pytest.raises(UnsafeDocumentError):
        validate_document(
            "binary.txt",
            b"Refund\x01pending",
        )


# ============================================================
# TEST 15: INVALID TEXT ENCODING
# ============================================================

def test_invalid_text_encoding():
    with pytest.raises(DocumentSignatureError):
        validate_document(
            "invalid.txt",
            b"\x80\x81\x82",
        )


# ============================================================
# TEST 16: WHITESPACE DOCUMENT
# ============================================================

def test_whitespace_document():
    with pytest.raises(DocumentValidationError):
        validate_document(
            "blank.txt",
            b"   \n\t",
        )


# ============================================================
# TEST 17: FILENAME NORMALIZATION
# ============================================================

def test_filename_normalization():
    assert normalize_filename(
        r"C:\Users\Test\refund.txt"
    ) == "refund.txt"

    assert normalize_filename(
        "/documents/refund.txt"
    ) == "refund.txt"


# ============================================================
# TEST 18: INVALID FILENAMES
# ============================================================

@pytest.mark.parametrize(
    "filename",
    [
        "",
        " ",
        ".",
        "..",
        "A" * 256,
    ],
)
def test_invalid_filenames(filename):
    with pytest.raises(DocumentValidationError):
        normalize_filename(filename)


# ============================================================
# TEST 19: UNSAFE FILENAMES
# ============================================================

@pytest.mark.parametrize(
    "filename",
    [
        "refund\x00.txt",
        "refund\n.txt",
        "refund?.txt",
        "refund*.txt",
        "refund|.txt",
    ],
)
def test_unsafe_filenames(filename):
    with pytest.raises(UnsafeDocumentError):
        normalize_filename(filename)


# ============================================================
# TEST 20: CASE INSENSITIVE EXTENSION
# ============================================================

def test_case_insensitive_extension():
    result = validate_document(
        "REFUND.TXT",
        b"Refund pending",
    )

    assert result.extension == ".txt"


# ============================================================
# TEST 21: SHA-256 FINGERPRINT
# ============================================================

def test_document_fingerprint():
    content = b"Refund pending: USD 100"

    expected = hashlib.sha256(content).hexdigest()

    assert generate_document_hash(content) == expected

    result = validate_document(
        "refund.txt",
        content,
    )

    assert result.file_hash == expected
    assert len(result.file_hash) == 64


# ============================================================
# TEST 22: CORRUPTED OFFICE ARCHIVE
# ============================================================

def test_corrupted_office_archive():
    with pytest.raises(DocumentArchiveError):
        validate_document(
            "corrupted.docx",
            b"PK\x03\x04invalid archive",
        )


# ============================================================
# TEST 23: INCORRECT OFFICE FORMAT
# ============================================================

def test_incorrect_office_format():
    with pytest.raises(DocumentSignatureError):
        validate_document(
            "fake.docx",
            create_excel_document(),
        )


# ============================================================
# TEST 24: MISSING OFFICE STRUCTURE
# ============================================================

def test_missing_office_structure():
    content = create_archive([
        ("random.txt", "Synthetic content"),
    ])

    with pytest.raises(DocumentSignatureError):
        validate_document(
            "invalid.docx",
            content,
        )


# ============================================================
# TEST 25: ARCHIVE PATH TRAVERSAL
# ============================================================

@pytest.mark.parametrize(
    "entry_name",
    [
        "../unsafe.txt",
        "word/../../unsafe.txt",
        "/absolute.txt",
        "C:/unsafe.txt",
        r"word\unsafe.txt",
    ],
)
def test_archive_path_traversal(entry_name):
    content = create_archive([
        (entry_name, "Synthetic content"),
    ])

    # Verify that the ZIP writer preserved the original
    # entry name before testing the security validator.
    with zipfile.ZipFile(
        io.BytesIO(content),
        "r",
    ) as archive:

        entries = archive.infolist()

        assert len(entries) == 1
        assert entries[0].orig_filename == entry_name

        # Windows may normalize ZipInfo.filename when
        # reading the archive. Test the original path
        # directly as well as the full document.
        entry = entries[0]
        entry.filename = entry.orig_filename

        with pytest.raises(UnsafeDocumentError):
            validate_archive_entry(entry)

    # All malicious archive fixtures must be rejected.
    # Windows may normalize the backslash during reading,
    # in which case the incomplete Office structure
    # still causes the document to be rejected.
    if "\\" in entry_name:
        with pytest.raises(
            (UnsafeDocumentError, DocumentSignatureError)
        ):
            validate_document(
                "unsafe.docx",
                content,
            )
    else:
        with pytest.raises(UnsafeDocumentError):
            validate_document(
                "unsafe.docx",
                content,
            )


# ============================================================
# TEST 26: ARCHIVE SYMBOLIC LINK
# ============================================================

def test_archive_symbolic_link():
    entry = zipfile.ZipInfo("word/link.txt")

    entry.create_system = 3

    entry.external_attr = (
        stat.S_IFLNK | 0o777
    ) << 16

    with pytest.raises(UnsafeDocumentError):
        validate_archive_entry(entry)


# ============================================================
# TEST 27: ENCRYPTED ARCHIVE ENTRY
# ============================================================

def test_encrypted_archive_entry():
    entry = zipfile.ZipInfo("word/encrypted.xml")

    entry.flag_bits = 0x1

    with pytest.raises(UnsafeDocumentError):
        validate_archive_entry(entry)


# ============================================================
# TEST 28: UNSUPPORTED COMPRESSION
# ============================================================

def test_unsupported_compression():
    entry = zipfile.ZipInfo("word/document.xml")

    entry.compress_type = zipfile.ZIP_BZIP2

    with pytest.raises(UnsafeDocumentError):
        validate_archive_entry(entry)


# ============================================================
# TEST 29: ARCHIVE ENTRY SIZE LIMIT
# ============================================================

def test_archive_entry_size_limit():
    entry = zipfile.ZipInfo("word/document.xml")

    entry.file_size = MAX_ARCHIVE_ENTRY_BYTES + 1

    with pytest.raises(DocumentSizeLimitError):
        validate_archive_entry(entry)


# ============================================================
# TEST 30: ARCHIVE ENTRY COUNT LIMIT
# ============================================================

def test_archive_entry_count_limit():
    entries = [
        (f"entry_{index}.txt", "A")
        for index in range(MAX_ARCHIVE_ENTRIES + 1)
    ]

    content = create_archive(entries)

    with pytest.raises(DocumentSizeLimitError):
        validate_document(
            "large.docx",
            content,
        )


# ============================================================
# TEST 31: SUSPICIOUS COMPRESSION RATIO
# ============================================================

def test_suspicious_compression_ratio():
    content = create_archive([
        ("word/document.xml", "A" * 1000000),
    ])

    with pytest.raises(UnsafeDocumentError):
        validate_document(
            "compressed.docx",
            content,
        )


# ============================================================
# TEST 32: DUPLICATE ARCHIVE ENTRIES
# ============================================================

def test_duplicate_archive_entries():
    content = create_archive([
        ("word/document.xml", "First"),
        ("WORD/DOCUMENT.XML", "Second"),
    ])

    with pytest.raises(UnsafeDocumentError):
        validate_document(
            "duplicate.docx",
            content,
        )


# ============================================================
# TEST 33: PROHIBITED EMBEDDED CONTENT
# ============================================================

@pytest.mark.parametrize(
    "entry_name",
    [
        "word/vbaProject.bin",
        "word/activeX/control.xml",
        "word/embeddings/object.xml",
        "xl/externalLinks/link.xml",
        "xl/macrosheets/sheet.xml",
        "word/program.exe",
        "word/script.js",
        "word/archive.zip",
    ],
)
def test_prohibited_embedded_content(entry_name):
    content = create_archive([
        (entry_name, "Synthetic content"),
    ])

    with pytest.raises(UnsafeDocumentError):
        validate_document(
            "unsafe.docx",
            content,
        )


# ============================================================
# TEST 34: UNSAFE XML
# ============================================================

@pytest.mark.parametrize(
    "content",
    [
        b'<!DOCTYPE x><x>test</x>',
        b'<!DOCTYPE x [<!ENTITY a "test">]><x>&a;</x>',
        b"<invoice><amount></invoice>",
    ],
)
def test_unsafe_xml(content):
    with pytest.raises(UnsafeDocumentError):
        validate_document(
            "unsafe.xml",
            content,
        )


# ============================================================
# TEST 35: UNSAFE OFFICE XML
# ============================================================

def test_unsafe_office_xml():
    original = create_word_document()

    entries = []

    with zipfile.ZipFile(
        io.BytesIO(original)
    ) as archive:

        for name in archive.namelist():

            content = archive.read(name)

            if name == "word/document.xml":
                content = b"<!DOCTYPE x><x>test</x>"

            entries.append((name, content))

    modified = create_archive(entries)

    with pytest.raises(UnsafeDocumentError):
        validate_document(
            "unsafe.docx",
            modified,
        )


# ============================================================
# TEST 36: EXTERNAL OFFICE RESOURCES
# ============================================================

def test_external_office_resources():
    original = create_word_document()

    entries = []

    relationship_xml = b"""
    <Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">
        <Relationship
            Id="rIdExternal"
            Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/image"
            Target="https://example.invalid/image.png"
            TargetMode="External"
        />
    </Relationships>
    """

    relationship_name = (
        "word/_rels/document.xml.rels"
    )

    with zipfile.ZipFile(
        io.BytesIO(original)
    ) as archive:

        for name in archive.namelist():

            if name == relationship_name:
                continue

            entries.append(
                (name, archive.read(name))
            )

    entries.append(
        (relationship_name, relationship_xml)
    )

    modified = create_archive(entries)

    with pytest.raises(UnsafeDocumentError):
        validate_document(
            "external.docx",
            modified,
        )


# ============================================================
# TEST 37: SUPPORTED EXTENSIONS
# ============================================================

def test_supported_extensions():
    formats = get_supported_formats()

    assert len(formats) == 17

    assert ".docx" in formats
    assert ".xlsx" in formats
    assert ".pdf" in formats
    assert ".eml" in formats
    assert ".xml" in formats

    assert ".exe" not in formats
    assert ".docm" not in formats

    assert formats == sorted(formats)


# ============================================================
# TEST 38: VALIDATION RESULT SERIALIZATION
# ============================================================

def test_validation_serialization():
    result = validate_document(
        "refund.txt",
        b"Refund pending",
    )

    serialized = result.model_dump_json()

    restored = type(result).model_validate_json(
        serialized
    )

    assert restored == result


# ============================================================
# TEST 39: RAW CONTENT EXCLUSION
# ============================================================

def test_raw_content_exclusion():
    result = validate_document(
        "private.txt",
        b"SYNTHETIC_PRIVATE_CONTENT",
    )

    serialized = result.model_dump_json()

    assert "SYNTHETIC_PRIVATE_CONTENT" not in serialized


# ============================================================
# TEST 40: INTEGRATION REPORT
# ============================================================

def test_document_security_integration_report():
    documents = [
        (
            "refund.txt",
            b"Refund pending: USD 100",
        ),
        (
            "refund.docx",
            create_word_document(),
        ),
        (
            "transactions.xlsx",
            create_excel_document(),
        ),
        (
            "invoice.xml",
            b"<invoice><amount>100</amount></invoice>",
        ),
    ]

    for filename, content in documents:

        result = validate_document(
            filename,
            content,
        )

        assert result.validation_passed

    print("\nRETRIVO DOCUMENT SECURITY REPORT")

    print("Supported extensions: 17")
    print("Valid integration documents: 4")
    print("Filename protection: ENABLED")
    print("File size protection: ENABLED")
    print("Signature validation: ENABLED")
    print("Archive protection: ENABLED")
    print("XML protection: ENABLED")
    print("SHA-256 fingerprinting: ENABLED")
    print("Real API calls: 0")
