
from __future__ import annotations

import codecs
import hashlib

from dataclasses import replace
from email import policy
from email.message import EmailMessage
from unittest.mock import patch

import pytest

import backend.services.email_security as security
import backend.services.email_extractor as extractor

from backend.services.email_security import (
    EmailSecurityValidator,
    EmailSecurityError,
    EmailResourceLimitError,
    EmailStructureError,
    EmailTransferEncodingError,
    EmailAttachmentSecurityError,
    EmailCharsetSecurityError,
    validate_email_security,
    validate_charset,
    normalize_attachment_filename,
    is_blocked_attachment_filename,
    is_archive_filename,
    detect_executable_signature,
    detect_archive_signature,
)

from backend.services.email_extractor import (
    EmailContentError,
    extract_email_document,
    extract_email_evidence,
)

from backend.services.document_validator import (
    DocumentValidationError,
    UnsupportedDocumentError,
)

from backend.models.document import DocumentStatus


# ============================================================
# TEST HELPERS
# ============================================================

def create_email(
    body="Refund pending: USD 150.50",
    charset="utf-8",
    cte=None,
):

    message = EmailMessage()

    message["From"] = "merchant@example.com"
    message["To"] = "customer@example.com"
    message["Subject"] = "Refund confirmation"

    options = {
        "charset": charset,
    }

    if cte is not None:
        options["cte"] = cte

    message.set_content(body, **options)

    return message


def serialize(message):

    return message.as_bytes(policy=policy.SMTP)


def validate(message, filename="sample.eml"):

    return validate_email_security(
        filename,
        serialize(message),
    )


def warning_codes(report):

    return {
        warning.code
        for warning in report.warnings
    }


def create_attachment_email(
    filename,
    payload=b"sample attachment",
    maintype="application",
    subtype="octet-stream",
):

    message = create_email()

    message.add_attachment(
        payload,
        maintype=maintype,
        subtype=subtype,
        filename=filename,
    )

    return message


def create_raw_email(
    body=b"Refund pending.",
    encoding="7bit",
    charset="utf-8",
):

    return (
        b"From: merchant@example.com\r\n"
        b"To: customer@example.com\r\n"
        b"Subject: Refund confirmation\r\n"
        b"MIME-Version: 1.0\r\n"
        + (
            f"Content-Type: text/plain; "
            f"charset={charset}\r\n"
        ).encode("ascii")
        + (
            f"Content-Transfer-Encoding: "
            f"{encoding}\r\n"
        ).encode("ascii")
        + b"\r\n"
        + body
    )


@pytest.fixture
def sample_email():

    return create_email()


@pytest.fixture
def sample_bytes(sample_email):

    return serialize(sample_email)


# ============================================================
# BASIC SECURITY VALIDATION
# ============================================================

def test_valid_email(sample_email):

    report = validate(sample_email)

    assert report.security_passed is True


def test_independent_validator(sample_bytes):

    validator = EmailSecurityValidator()

    report = validator.validate(
        "sample.eml",
        sample_bytes,
    )

    assert report.security_passed


def test_filename_preserved(sample_email):

    report = validate(
        sample_email,
        "refund.eml",
    )

    assert report.filename == "refund.eml"


def test_file_fingerprint(sample_bytes):

    report = validate_email_security(
        "sample.eml",
        sample_bytes,
    )

    assert report.file_hash == (
        hashlib.sha256(sample_bytes).hexdigest()
    )


def test_file_size(sample_bytes):

    report = validate_email_security(
        "sample.eml",
        sample_bytes,
    )

    assert report.file_size_bytes == len(sample_bytes)


def test_single_mime_part(sample_email):

    report = validate(sample_email)

    assert report.mime_parts == 1


def test_single_text_body(sample_email):

    report = validate(sample_email)

    assert report.text_body_count == 1


def test_no_attachments(sample_email):

    report = validate(sample_email)

    assert report.attachment_count == 0
    assert report.attachments == ()


def test_decoded_bytes_recorded(sample_email):

    report = validate(sample_email)

    assert report.total_decoded_bytes > 0


def test_header_count_recorded(sample_email):

    report = validate(sample_email)

    assert report.total_headers >= 3


def test_authenticity_not_verified(sample_email):

    report = validate(sample_email)

    assert (
        "EMAIL_AUTHENTICITY_NOT_VERIFIED"
        in warning_codes(report)
    )


# ============================================================
# INTERNATIONAL CHARACTER ENCODINGS
# ============================================================

@pytest.mark.parametrize(
    "charset,body",
    [
        ("utf-8", "Refund pending"),
        ("utf-8", "பணம் திரும்பவில்லை"),
        ("utf-8", "धनवापसी लंबित"),
        ("utf-8", "返金待ち"),
        ("utf-8", "退款处理中"),
        ("utf-8", "استرداد معلق"),
        ("utf-8", "환불 대기"),
        ("utf-8", "รอการคืนเงิน"),
        ("iso-8859-1", "Remboursement confirmé"),
        ("windows-1252", "Refund €150"),
        ("iso-2022-jp", "返金待ち"),
        ("shift_jis", "返金待ち"),
        ("koi8-r", "Возврат"),
    ],
)
def test_international_charsets(charset, body):

    message = create_email(
        body=body,
        charset=charset,
    )

    report = validate(message)

    assert report.security_passed

    assert (
        codecs.lookup(charset).name
        in report.charsets
    )


@pytest.mark.parametrize(
    "charset",
    [
        "utf-8",
        "ascii",
        "iso-8859-1",
        "windows-1252",
        "shift_jis",
        "iso-2022-jp",
        "koi8-r",
        "utf-16",
        "utf-32",
    ],
)
def test_supported_charset_lookup(charset):

    assert validate_charset(charset) == (
        codecs.lookup(charset).name
    )


@pytest.mark.parametrize(
    "charset",
    [
        "",
        "unknown-charset",
        "invalid-encoding",
        "a" * 101,
        "utf 8",
        "../utf-8",
        "base64_codec",
        "hex_codec",
    ],
)
def test_invalid_charset_lookup(charset):

    with pytest.raises(EmailCharsetSecurityError):

        validate_charset(charset)


def test_unknown_charset_warning():

    raw = create_raw_email(
        charset="unknown-charset",
    )

    report = validate_email_security(
        "unknown.eml",
        raw,
    )

    assert (
        "UNSUPPORTED_EMAIL_CHARSET"
        in warning_codes(report)
    )


def test_unknown_charset_blocks_evidence():

    raw = create_raw_email(
        charset="unknown-charset",
    )

    document = extract_email_document(
        "unknown.eml",
        raw,
    )

    assert document.status == DocumentStatus.PARTIAL

    assert not document.ready_for_analysis

    with pytest.raises(EmailContentError):

        extract_email_evidence(
            "unknown.eml",
            raw,
        )


# ============================================================
# TRANSFER ENCODING SECURITY
# ============================================================

@pytest.mark.parametrize(
    "cte",
    [
        "7bit",
        "8bit",
        "base64",
        "quoted-printable",
    ],
)
def test_supported_transfer_encodings(cte):

    message = create_email(cte=cte)

    report = validate(message)

    assert report.security_passed

    assert cte in report.transfer_encodings


@pytest.mark.parametrize(
    "payload",
    [
        b"%%%INVALID%%%",
        b"AAAA!",
        b"A",
        b"abc",
        b"====",
        b"YWJj$",
    ],
)
def test_malformed_base64(payload):

    raw = create_raw_email(
        body=payload,
        encoding="base64",
    )

    with pytest.raises(EmailTransferEncodingError):

        validate_email_security(
            "invalid.eml",
            raw,
        )


@pytest.mark.parametrize(
    "payload",
    [
        b"Refund=ZZ",
        b"Refund=G1",
        b"Refund=1G",
        b"Refund=",
        b"Refund=A",
    ],
)
def test_malformed_quoted_printable(payload):

    raw = create_raw_email(
        body=payload,
        encoding="quoted-printable",
    )

    with pytest.raises(EmailTransferEncodingError):

        validate_email_security(
            "invalid.eml",
            raw,
        )


@pytest.mark.parametrize(
    "encoding",
    [
        "binary",
        "unknown",
        "uuencode",
        "x-uuencode",
        "rot13",
    ],
)
def test_unsupported_transfer_encoding(encoding):

    raw = create_raw_email(
        encoding=encoding,
    )

    with pytest.raises(EmailTransferEncodingError):

        validate_email_security(
            "invalid.eml",
            raw,
        )


def test_valid_base64():

    raw = create_raw_email(
        body=b"UmVmdW5kIHBlbmRpbmcu",
        encoding="base64",
    )

    report = validate_email_security(
        "valid.eml",
        raw,
    )

    assert report.security_passed


def test_valid_quoted_printable():

    raw = create_raw_email(
        body=b"Refund=20pending.",
        encoding="quoted-printable",
    )

    report = validate_email_security(
        "valid.eml",
        raw,
    )

    assert report.security_passed


def test_non_ascii_7bit_rejected():

    raw = create_raw_email(
        body="Refund €150".encode("utf-8"),
        encoding="7bit",
    )

    with pytest.raises(EmailTransferEncodingError):

        validate_email_security(
            "invalid.eml",
            raw,
        )


# ============================================================
# ATTACHMENT FILENAME SECURITY
# ============================================================

@pytest.mark.parametrize(
    "filename",
    [
        "sample.exe",
        "sample.dll",
        "sample.bat",
        "sample.cmd",
        "sample.ps1",
        "sample.vbs",
        "sample.vbe",
        "sample.js",
        "sample.jse",
        "sample.msi",
        "sample.scr",
        "sample.com",
        "sample.jar",
        "sample.hta",
        "sample.lnk",
        "sample.sh",
        "sample.cpl",
        "sample.reg",
        "sample.pif",
        "sample.wsf",
        "sample.wsh",
        "sample.apk",
        "receipt.EXE",
        "receipt.pdf.exe",
        "receipt.exe.pdf",
        "receipt.ExE",
        "receipt.exe ",
        "receipt.exe.",
        "receipt.ex\u200be",
        "receipt.ｅｘｅ",
    ],
)
def test_blocked_attachment_filenames(filename):

    assert is_blocked_attachment_filename(
        filename
    )


@pytest.mark.parametrize(
    "filename",
    [
        "receipt.pdf",
        "invoice.docx",
        "statement.xlsx",
        "receipt.csv",
        "receipt.txt",
        "receipt.png",
        "receipt.jpeg",
        "invoice.json",
        "invoice.xml",
        "receipt.webp",
        "請求書.pdf",
        "ரசீது.pdf",
    ],
)
def test_legitimate_attachment_filenames(filename):

    assert not is_blocked_attachment_filename(
        filename
    )


@pytest.mark.parametrize(
    "filename,expected",
    [
        ("receipt.pdf", "receipt.pdf"),
        ("../receipt.pdf", "receipt.pdf"),
        ("../../receipt.pdf", "receipt.pdf"),
        ("C:\\Users\\receipt.pdf", "receipt.pdf"),
        ("/tmp/receipt.pdf", "receipt.pdf"),
        (" receipt.pdf ", "receipt.pdf"),
        ("receipt\u200b.pdf", "receipt.pdf"),
        ("receipt\x00.pdf", "receipt.pdf"),
        ("receipt.ｅｘｅ", "receipt.exe"),
        ("請求書.pdf", "請求書.pdf"),
        ("", None),
        (None, None),
    ],
)
def test_filename_normalization(filename, expected):

    assert normalize_attachment_filename(
        filename
    ) == expected


@pytest.mark.parametrize(
    "filename",
    [
        "receipt.exe",
        "receipt.pdf.exe",
        "receipt.exe.pdf",
        "receipt.ps1",
        "receipt.js",
        "receipt.apk",
        "receipt.ｅｘｅ",
        "receipt.ex\u200be",
    ],
)
def test_unsafe_attachment_rejected(filename):

    message = create_attachment_email(
        filename
    )

    with pytest.raises(EmailAttachmentSecurityError):

        validate(message)


# ============================================================
# ATTACHMENT MIME SECURITY
# ============================================================

@pytest.mark.parametrize(
    "mime_type",
    [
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
    ],
)
def test_blocked_attachment_mime_types(mime_type):

    maintype, subtype = mime_type.split("/", 1)

    message = create_attachment_email(
        "receipt.pdf",
        maintype=maintype,
        subtype=subtype,
    )

    with pytest.raises(EmailAttachmentSecurityError):

        validate(message)


# ============================================================
# EXECUTABLE SIGNATURE DETECTION
# ============================================================

@pytest.mark.parametrize(
    "payload",
    [
        b"MZ",
        b"\x7fELF",
        b"\xfe\xed\xfa\xce",
        b"\xce\xfa\xed\xfe",
        b"\xfe\xed\xfa\xcf",
        b"\xcf\xfa\xed\xfe",
        b"#!",
    ],
)
def test_executable_signature_detection(payload):

    assert detect_executable_signature(payload)


@pytest.mark.parametrize(
    "payload",
    [
        b"%PDF-1.7",
        b"Refund pending",
        b"\x89PNG\r\n\x1a\n",
        b"\xff\xd8\xff",
        b"",
    ],
)
def test_non_executable_signatures(payload):

    assert not detect_executable_signature(
        payload
    )


@pytest.mark.parametrize(
    "payload",
    [
        b"MZ" + b"placeholder",
        b"\x7fELF" + b"placeholder",
        b"\xfe\xed\xfa\xce" + b"placeholder",
        b"#!placeholder",
    ],
)
def test_disguised_executable_rejected(payload):

    message = create_attachment_email(
        "receipt.pdf",
        payload=payload,
        maintype="application",
        subtype="pdf",
    )

    with pytest.raises(EmailAttachmentSecurityError):

        validate(message)


# ============================================================
# ARCHIVE IDENTIFICATION
# ============================================================

@pytest.mark.parametrize(
    "filename",
    [
        "documents.zip",
        "documents.rar",
        "documents.7z",
        "documents.tar",
        "documents.gz",
        "documents.tar.gz",
        "documents.bz2",
        "documents.xz",
        "documents.iso",
        "documents.ZIP",
    ],
)
def test_archive_filename_detection(filename):

    assert is_archive_filename(filename)


@pytest.mark.parametrize(
    "payload",
    [
        b"PK\x03\x04",
        b"PK\x05\x06",
        b"PK\x07\x08",
        b"Rar!\x1a\x07\x00",
        b"7z\xbc\xaf\x27\x1c",
        b"\x1f\x8b",
        b"BZh",
        b"\xfd7zXZ\x00",
        b"\x00" * 257 + b"ustar",
    ],
)
def test_archive_signature_detection(payload):

    assert detect_archive_signature(payload)


def test_archive_attachment_warning():

    message = create_attachment_email(
        "documents.zip",
        payload=b"PK\x03\x04placeholder",
        maintype="application",
        subtype="zip",
    )

    report = validate(message)

    assert report.security_passed

    assert report.attachment_count == 1

    assert report.attachments[0].archive_detected

    assert (
        "ARCHIVE_ATTACHMENT_DETECTED"
        in warning_codes(report)
    )


def test_disguised_archive_warning():

    message = create_attachment_email(
        "receipt.pdf",
        payload=b"PK\x03\x04placeholder",
        maintype="application",
        subtype="pdf",
    )

    report = validate(message)

    assert report.attachments[0].archive_detected

    assert (
        "ARCHIVE_ATTACHMENT_DETECTED"
        in warning_codes(report)
    )


# ============================================================
# ATTACHMENT REPORT INTEGRITY
# ============================================================

def test_attachment_metadata():

    payload = b"Reference,Amount\n000123,150.50"

    message = create_attachment_email(
        "receipt.csv",
        payload=payload,
        maintype="text",
        subtype="csv",
    )

    report = validate(message)

    assert report.attachment_count == 1

    attachment = report.attachments[0]

    assert attachment.filename == "receipt.csv"

    assert attachment.content_type == "text/csv"

    assert attachment.size_bytes == len(payload)

    assert attachment.sha256 == (
        hashlib.sha256(payload).hexdigest()
    )

    assert attachment.executable_detected is False


def test_attachment_source_path():

    message = create_attachment_email(
        "receipt.pdf"
    )

    report = validate(message)

    assert report.attachments[0].source_path


def test_attachment_not_verified():

    message = create_attachment_email(
        "receipt.pdf"
    )

    report = validate(message)

    assert (
        "ATTACHMENT_NOT_VERIFIED"
        in warning_codes(report)
    )


def test_multiple_attachments():

    message = create_email()

    for filename in [
        "receipt.pdf",
        "invoice.csv",
        "statement.txt",
    ]:

        message.add_attachment(
            b"sample",
            maintype="application",
            subtype="octet-stream",
            filename=filename,
        )

    report = validate(message)

    assert report.attachment_count == 3

    assert len(report.attachments) == 3


# ============================================================
# MIME STRUCTURE SECURITY
# ============================================================

def test_multipart_alternative():

    message = create_email()

    message.add_alternative(
        "<p>Refund pending.</p>",
        subtype="html",
    )

    report = validate(message)

    assert report.security_passed

    assert report.mime_parts == 3

    assert report.text_body_count == 2


def test_multipart_depth():

    message = create_email()

    message.add_alternative(
        "<p>Refund pending.</p>",
        subtype="html",
    )

    report = validate(message)

    assert report.maximum_mime_depth >= 1


def test_missing_multipart_boundary():

    raw = (
        b"From: merchant@example.com\r\n"
        b"Subject: Refund\r\n"
        b"Content-Type: multipart/mixed\r\n"
        b"\r\n"
        b"Refund pending."
    )

    with pytest.raises(EmailStructureError):

        validate_email_security(
            "invalid.eml",
            raw,
        )


def test_missing_closing_boundary():

    raw = (
        b"From: merchant@example.com\r\n"
        b"Subject: Refund\r\n"
        b"Content-Type: multipart/mixed; "
        b'boundary="sample-boundary"\r\n'
        b"\r\n"
        b"--sample-boundary\r\n"
        b"Content-Type: text/plain\r\n"
        b"\r\n"
        b"Refund pending.\r\n"
    )

    with pytest.raises(EmailStructureError):

        validate_email_security(
            "invalid.eml",
            raw,
        )


@pytest.mark.parametrize(
    "header",
    [
        b"Content-Type: text/plain\r\n",
        b"Content-Transfer-Encoding: 7bit\r\n",
        b"Content-Disposition: inline\r\n",
        b"MIME-Version: 1.0\r\n",
    ],
)
def test_duplicate_singleton_headers(header):

    raw = (
        b"From: merchant@example.com\r\n"
        b"Subject: Refund\r\n"
        + header
        + header
        + b"\r\n"
        + b"Refund pending."
    )

    with pytest.raises(EmailStructureError):

        validate_email_security(
            "duplicate.eml",
            raw,
        )


def test_duplicate_subject_warning():

    raw = (
        b"From: merchant@example.com\r\n"
        b"Subject: First subject\r\n"
        b"Subject: Second subject\r\n"
        b"Content-Type: text/plain\r\n"
        b"\r\n"
        b"Refund pending."
    )

    report = validate_email_security(
        "duplicate.eml",
        raw,
    )

    assert (
        "DUPLICATE_EMAIL_HEADER"
        in warning_codes(report)
    )


# ============================================================
# SECURITY RESOURCE LIMITS
# ============================================================

def test_mime_part_limit(monkeypatch):

    monkeypatch.setattr(
        security,
        "MAX_MIME_PARTS",
        1,
    )

    message = create_email()

    message.add_alternative(
        "<p>Refund pending.</p>",
        subtype="html",
    )

    with pytest.raises(EmailResourceLimitError):

        validate(message)


def test_mime_depth_limit(monkeypatch):

    monkeypatch.setattr(
        security,
        "MAX_MIME_DEPTH",
        0,
    )

    message = create_email()

    message.add_alternative(
        "<p>Refund pending.</p>",
        subtype="html",
    )

    with pytest.raises(EmailResourceLimitError):

        validate(message)


def test_total_header_limit(monkeypatch):

    monkeypatch.setattr(
        security,
        "MAX_TOTAL_HEADERS",
        2,
    )

    with pytest.raises(EmailResourceLimitError):

        validate(create_email())


def test_header_character_limit(monkeypatch):

    monkeypatch.setattr(
        security,
        "MAX_HEADER_CHARACTERS",
        5,
    )

    with pytest.raises(EmailResourceLimitError):

        validate(create_email())


def test_attachment_count_limit(monkeypatch):

    monkeypatch.setattr(
        security,
        "MAX_ATTACHMENTS",
        0,
    )

    message = create_attachment_email(
        "receipt.pdf"
    )

    with pytest.raises(EmailResourceLimitError):

        validate(message)


def test_attachment_byte_limit(monkeypatch):

    monkeypatch.setattr(
        security,
        "MAX_ATTACHMENT_BYTES",
        5,
    )

    message = create_attachment_email(
        "receipt.pdf",
        payload=b"1234567890",
    )

    with pytest.raises(EmailResourceLimitError):

        validate(message)


def test_total_decoded_byte_limit(monkeypatch):

    monkeypatch.setattr(
        security,
        "MAX_TOTAL_DECODED_BYTES",
        5,
    )

    with pytest.raises(EmailResourceLimitError):

        validate(create_email())


def test_body_byte_limit(monkeypatch):

    monkeypatch.setattr(
        security,
        "MAX_BODY_BYTES",
        5,
    )

    with pytest.raises(EmailResourceLimitError):

        validate(create_email())


def test_raw_line_limit(monkeypatch):

    monkeypatch.setattr(
        security,
        "MAX_RAW_LINES",
        2,
    )

    with pytest.raises(EmailResourceLimitError):

        validate(create_email())


def test_raw_header_candidate_limit(monkeypatch):

    monkeypatch.setattr(
        security,
        "MAX_RAW_HEADER_CANDIDATES",
        1,
    )

    with pytest.raises(EmailResourceLimitError):

        validate(create_email())


def test_raw_boundary_line_limit(monkeypatch):

    monkeypatch.setattr(
        security,
        "MAX_BOUNDARY_LINES",
        1,
    )

    message = create_email()

    message.add_alternative(
        "<p>Refund pending.</p>",
        subtype="html",
    )

    with pytest.raises(EmailResourceLimitError):

        validate(message)


# ============================================================
# INVALID DOCUMENT INPUTS
# ============================================================

def test_empty_email():

    with pytest.raises(DocumentValidationError):

        validate_email_security(
            "empty.eml",
            b"",
        )


def test_wrong_document_format():

    with pytest.raises(UnsupportedDocumentError):

        validate_email_security(
            "sample.txt",
            b"Refund pending.",
        )


def test_unsupported_extension():

    with pytest.raises(DocumentValidationError):

        validate_email_security(
            "sample.exe",
            b"Refund pending.",
        )


def test_missing_email_headers():

    with pytest.raises(DocumentValidationError):

        validate_email_security(
            "invalid.eml",
            b"Refund pending.",
        )


# ============================================================
# MANDATORY SECURITY INTEGRATION
# ============================================================

def test_security_gate_called(sample_bytes):

    with patch.object(
        extractor,
        "validate_email_security",
        wraps=validate_email_security,
    ) as gate:

        document = extract_email_document(
            "sample.eml",
            sample_bytes,
        )

        gate.assert_called_once()

    assert document.ready_for_analysis


def test_security_rejection_prevents_extraction():

    message = create_attachment_email(
        "receipt.exe"
    )

    with patch.object(
        extractor,
        "BytesParser",
    ) as parser:

        with pytest.raises(EmailAttachmentSecurityError):

            extract_email_document(
                "unsafe.eml",
                serialize(message),
            )

        parser.assert_not_called()


def test_malformed_encoding_prevents_extraction():

    raw = create_raw_email(
        body=b"%%%INVALID%%%",
        encoding="base64",
    )

    with patch.object(
        extractor,
        "BytesParser",
    ) as parser:

        with pytest.raises(EmailTransferEncodingError):

            extract_email_document(
                "invalid.eml",
                raw,
            )

        parser.assert_not_called()


@pytest.mark.parametrize(
    "changes",
    [
        {"security_passed": False},
        {"file_hash": "0" * 64},
        {"filename": "different.eml"},
        {"file_size_bytes": 0},
    ],
)
def test_security_report_integrity(
    sample_bytes,
    changes,
):

    report = validate_email_security(
        "sample.eml",
        sample_bytes,
    )

    invalid_report = replace(
        report,
        **changes,
    )

    with patch.object(
        extractor,
        "validate_email_security",
        return_value=invalid_report,
    ):

        with patch.object(
            extractor,
            "BytesParser",
        ) as parser:

            with pytest.raises(EmailStructureError):

                extract_email_document(
                    "sample.eml",
                    sample_bytes,
                )

            parser.assert_not_called()


def test_authenticity_warning_is_informational(
    sample_bytes,
):

    document = extract_email_document(
        "sample.eml",
        sample_bytes,
    )

    assert document.status == DocumentStatus.COMPLETED

    assert document.ready_for_analysis

    assert any(
        warning.code == "EMAIL_AUTHENTICITY_NOT_VERIFIED"
        for warning in document.warnings
    )


def test_attachment_warning_blocks_analysis():

    message = create_attachment_email(
        "receipt.pdf"
    )

    document = extract_email_document(
        "attachment.eml",
        serialize(message),
    )

    assert document.status == DocumentStatus.PARTIAL

    assert not document.ready_for_analysis

    assert any(
        warning.code == "ATTACHMENT_NOT_VERIFIED"
        for warning in document.warnings
    )


# ============================================================
# EVIDENCE SECURITY
# ============================================================

@pytest.mark.parametrize(
    "filename",
    [
        "receipt.exe",
        "receipt.pdf.exe",
        "receipt.ps1",
        "receipt.js",
        "receipt.apk",
    ],
)
def test_unsafe_attachment_evidence_rejected(filename):

    message = create_attachment_email(
        filename
    )

    with pytest.raises(EmailAttachmentSecurityError):

        extract_email_evidence(
            "unsafe.eml",
            serialize(message),
        )


def test_malformed_base64_evidence_rejected():

    raw = create_raw_email(
        body=b"%%%INVALID%%%",
        encoding="base64",
    )

    with pytest.raises(EmailTransferEncodingError):

        extract_email_evidence(
            "invalid.eml",
            raw,
        )


def test_unprocessed_attachment_evidence_blocked():

    message = create_attachment_email(
        "receipt.pdf"
    )

    with pytest.raises(EmailContentError):

        extract_email_evidence(
            "attachment.eml",
            serialize(message),
        )


def test_valid_evidence_not_automatically_verified(
    sample_bytes,
):

    evidence = extract_email_evidence(
        "sample.eml",
        sample_bytes,
    )

    assert evidence.verified is False

    assert evidence.metadata.extraction_complete


# ============================================================
# FINAL SECURITY INTEGRATION REPORT
# ============================================================

def test_final_email_security_report():

    message = create_email(
        "USD 150.50\n"
        "JPY 15000\n"
        "KWD 12.345\n"
        "Reference: 000123"
    )

    raw = serialize(message)

    report = validate_email_security(
        "international.eml",
        raw,
    )

    document = extract_email_document(
        "international.eml",
        raw,
    )

    assert report.security_passed

    assert document.ready_for_analysis

    assert report.file_hash == document.file_hash

    assert "USD 150.50" in document.extracted_text

    assert "JPY 15000" in document.extracted_text

    assert "KWD 12.345" in document.extracted_text

    assert "000123" in document.extracted_text

    print("\n" + "=" * 65)
    print("RETRIVO | EMAIL SECURITY TEST REPORT")
    print("=" * 65)

    print("Email security validation: ENABLED")
    print("International encodings: ENABLED")
    print("Transfer encoding validation: ENABLED")
    print("Executable detection: ENABLED")
    print("Archive identification: ENABLED")
    print("Attachment validation: ENABLED")
    print("MIME structure validation: ENABLED")
    print("Resource limits: ENABLED")
    print("SHA-256 integrity: ENABLED")
    print("Mandatory security gate: ENABLED")
    print("Evidence security: ENABLED")
    print("Real API calls: 0")
    print("=" * 65)
