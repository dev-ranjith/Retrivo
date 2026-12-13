
import io
import zipfile

import pytest

from docx import Document
from openpyxl import Workbook

from backend.services.document_validator import (
    validate_document,
    UnsafeDocumentError,
    DocumentSizeLimitError,
    MAX_ARCHIVE_PATH_LENGTH,
)

from backend.models.document import DocumentFormat


# ============================================================
# DOCUMENT FIXTURES
# ============================================================

@pytest.fixture(scope="module")
def valid_word():

    document = Document()

    document.add_paragraph(
        "International refund: USD 100"
    )

    buffer = io.BytesIO()

    document.save(buffer)

    return buffer.getvalue()


@pytest.fixture(scope="module")
def valid_excel():

    workbook = Workbook()

    workbook.active.append(
        ["Currency", "Amount"]
    )

    workbook.active.append(
        ["JPY", 15000]
    )

    buffer = io.BytesIO()

    workbook.save(buffer)
    workbook.close()

    return buffer.getvalue()


# ============================================================
# SYNTHETIC ARCHIVE HELPER
# ============================================================

def inject_entries(original, entries):

    buffer = io.BytesIO()

    with zipfile.ZipFile(
        io.BytesIO(original),
        "r",
    ) as source:

        with zipfile.ZipFile(
            buffer,
            "w",
            compression=zipfile.ZIP_DEFLATED,
        ) as target:

            for name in source.namelist():

                target.writestr(
                    name,
                    source.read(name),
                )

            for name, content in entries:

                entry = zipfile.ZipInfo(name)

                # Preserve original archive paths
                # across operating systems.

                entry.filename = name
                entry.orig_filename = name

                entry.create_system = 3

                entry.compress_type = (
                    zipfile.ZIP_DEFLATED
                )

                target.writestr(
                    entry,
                    content,
                )

    return buffer.getvalue()


# ============================================================
# VALID DOCUMENT REGRESSION
# ============================================================

def test_valid_word_after_hardening(valid_word):

    result = validate_document(
        "valid.docx",
        valid_word,
    )

    assert result.validation_passed

    assert (
        result.document_format
        == DocumentFormat.DOCX
    )


def test_valid_excel_after_hardening(valid_excel):

    result = validate_document(
        "valid.xlsx",
        valid_excel,
    )

    assert result.validation_passed

    assert (
        result.document_format
        == DocumentFormat.XLSX
    )


# ============================================================
# ORIGINAL ARCHIVE PATH PROTECTION
# ============================================================

@pytest.mark.parametrize(
    "unsafe_path",
    [
        r"word\unsafe.txt",
        "word/test\x00.txt",
        "../unsafe.txt",
        "word/./unsafe.txt",
        "word//unsafe.txt",
        "/absolute.txt",
        "C:/unsafe.txt",
        "word/../../unsafe.txt",
        "word/unsafe.txt.",
        "word/unsafe.txt ",
        "word/control\n.txt",
        "word/control\t.txt",
        "word/unsafe?.txt",
        "word/unsafe*.txt",
        "word/unsafe|.txt",
        "word/unsafe:stream.txt",
    ],
    ids=[
        "backslash",
        "null-byte",
        "parent-traversal",
        "dot-segment",
        "repeated-separator",
        "absolute-path",
        "drive-path",
        "nested-traversal",
        "trailing-dot",
        "trailing-space",
        "newline",
        "tab",
        "question-mark",
        "asterisk",
        "pipe",
        "alternate-data-stream",
    ],
)
def test_unsafe_original_archive_paths(
    valid_word,
    unsafe_path,
):

    modified = inject_entries(
        valid_word,
        [
            (
                unsafe_path,
                b"Synthetic security test",
            )
        ],
    )

    with zipfile.ZipFile(
        io.BytesIO(modified),
        "r",
    ) as archive:

        assert (
            archive.infolist()[-1].orig_filename
            == unsafe_path
        )

    with pytest.raises(UnsafeDocumentError):

        validate_document(
            "unsafe.docx",
            modified,
        )


# ============================================================
# EXCEL BACKSLASH PROTECTION
# ============================================================

def test_excel_original_backslash(valid_excel):

    modified = inject_entries(
        valid_excel,
        [
            (
                r"xl\unsafe.txt",
                b"Synthetic test",
            )
        ],
    )

    with pytest.raises(UnsafeDocumentError):

        validate_document(
            "unsafe.xlsx",
            modified,
        )


# ============================================================
# WINDOWS RESERVED DEVICE NAMES
# ============================================================

@pytest.mark.parametrize(
    "device_name",
    [
        "CON",
        "PRN",
        "AUX",
        "NUL",
        "COM1",
        "COM9",
        "LPT1",
        "LPT9",
        "con",
        "nul",
    ],
)
def test_reserved_device_names(
    valid_word,
    device_name,
):

    modified = inject_entries(
        valid_word,
        [
            (
                f"word/{device_name}.txt",
                b"Synthetic test",
            )
        ],
    )

    with pytest.raises(UnsafeDocumentError):

        validate_document(
            "unsafe.docx",
            modified,
        )


# ============================================================
# UNICODE PATH COLLISION
# ============================================================

def test_unicode_normalized_collision(valid_word):

    modified = inject_entries(
        valid_word,
        [
            (
                "word/caf\u00e9.txt",
                b"First",
            ),
            (
                "word/cafe\u0301.txt",
                b"Second",
            ),
        ],
    )

    with pytest.raises(
        UnsafeDocumentError,
        match="Duplicate archive entry",
    ):

        validate_document(
            "unsafe.docx",
            modified,
        )


# ============================================================
# CASE INSENSITIVE COLLISION
# ============================================================

def test_case_insensitive_collision(valid_word):

    modified = inject_entries(
        valid_word,
        [
            (
                "word/document.XML",
                b"<test/>",
            )
        ],
    )

    with pytest.raises(
        UnsafeDocumentError,
        match="Duplicate archive entry",
    ):

        validate_document(
            "unsafe.docx",
            modified,
        )


# ============================================================
# FILE-DIRECTORY COLLISION
# ============================================================

@pytest.mark.parametrize(
    "entries",
    [
        [
            ("word/collision", b"File"),
            ("word/collision/child.txt", b"Child"),
        ],
        [
            ("word/collision/child.txt", b"Child"),
            ("word/collision", b"File"),
        ],
        [
            ("word/COLLISION", b"File"),
            ("word/collision/child.txt", b"Child"),
        ],
    ],
    ids=[
        "parent-first",
        "child-first",
        "case-insensitive",
    ],
)
def test_file_directory_collision(
    valid_word,
    entries,
):

    modified = inject_entries(
        valid_word,
        entries,
    )

    with pytest.raises(
        UnsafeDocumentError,
        match="file-directory collision",
    ):

        validate_document(
            "unsafe.docx",
            modified,
        )


# ============================================================
# ARCHIVE PATH LENGTH LIMIT
# ============================================================

def test_archive_path_length_limit(valid_word):

    long_path = (
        "word/"
        + "A" * MAX_ARCHIVE_PATH_LENGTH
        + ".txt"
    )

    modified = inject_entries(
        valid_word,
        [
            (
                long_path,
                b"Synthetic test",
            )
        ],
    )

    with pytest.raises(
        UnsafeDocumentError,
        match="path exceeds",
    ):

        validate_document(
            "unsafe.docx",
            modified,
        )


# ============================================================
# VALID INTERNATIONAL ARCHIVE PATHS
# ============================================================

@pytest.mark.parametrize(
    "international_path",
    [
        "word/evidence.txt",
        "word/caf\u00e9.txt",
        "word/\u65e5\u672c\u8a9e.txt",
        "word/\u0ba4\u0bae\u0bbf\u0bb4\u0bcd.txt",
        "word/\u0627\u0644\u0639\u0631\u0628\u064a\u0629.txt",
    ],
    ids=[
        "English",
        "French",
        "Japanese",
        "Tamil",
        "Arabic",
    ],
)
def test_valid_international_archive_paths(
    valid_word,
    international_path,
):

    modified = inject_entries(
        valid_word,
        [
            (
                international_path,
                b"International evidence",
            )
        ],
    )

    result = validate_document(
        "international.docx",
        modified,
    )

    assert result.validation_passed


# ============================================================
# AGGREGATE DECOMPRESSION LIMIT
# ============================================================

def test_aggregate_decompression_limit(
    valid_word,
    monkeypatch,
):

    import backend.services.document_validator as validator

    baseline = validate_document(
        "valid.docx",
        valid_word,
    )

    monkeypatch.setattr(
        validator,
        "MAX_UNCOMPRESSED_BYTES",
        baseline.uncompressed_size_bytes + 100,
    )

    modified = inject_entries(
        valid_word,
        [
            ("word/extra1.txt", b"A" * 80),
            ("word/extra2.txt", b"B" * 80),
        ],
    )

    with pytest.raises(DocumentSizeLimitError):

        validate_document(
            "oversized.docx",
            modified,
        )


# ============================================================
# RESERVED UPLOAD FILENAMES
# ============================================================

@pytest.mark.parametrize(
    "filename",
    [
        "CON.txt",
        "NUL.txt",
        "AUX.txt",
        "PRN.txt",
        "COM1.txt",
        "LPT1.txt",
        "refund.txt.",
    ],
)
def test_reserved_upload_filenames(filename):

    with pytest.raises(UnsafeDocumentError):

        validate_document(
            filename,
            b"Refund pending",
        )


# ============================================================
# INTERNATIONAL UPLOAD FILENAMES
# ============================================================

@pytest.mark.parametrize(
    "filename",
    [
        "refund.txt",
        "caf\u00e9.txt",
        "\u8fd4\u91d1.txt",
        "\u0ba4\u0bae\u0bbf\u0bb4\u0bcd.txt",
        "\u0627\u0633\u062a\u0631\u062f\u0627\u062f.txt",
    ],
)
def test_international_upload_filenames(filename):

    result = validate_document(
        filename,
        b"International refund evidence",
    )

    assert result.validation_passed
    assert result.filename == filename


# ============================================================
# INTEGRATION REPORT
# ============================================================

def test_archive_security_integration_report(
    valid_word,
    valid_excel,
):

    assert validate_document(
        "valid.docx",
        valid_word,
    ).validation_passed

    assert validate_document(
        "valid.xlsx",
        valid_excel,
    ).validation_passed

    print("\nRETRIVO ARCHIVE SECURITY REPORT")

    print("Original filename validation: ENABLED")
    print("Cross-platform path protection: ENABLED")
    print("Null-byte protection: ENABLED")
    print("Unicode collision protection: ENABLED")
    print("Reserved device protection: ENABLED")
    print("File-directory protection: ENABLED")
    print("Aggregate decompression protection: ENABLED")
    print("International filename support: ENABLED")
    print("Real API calls: 0")
