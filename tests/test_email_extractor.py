
import hashlib
import json

from email import policy
from email.message import EmailMessage

import pytest

import backend.services.email_extractor as engine

from backend.services.email_security import (
    EmailAttachmentSecurityError,
    EmailStructureError as EmailSecurityStructureError,
)

from backend.services.email_extractor import (
    EmailExtractor,
    EmailContentError,
    EmailResourceLimitError,
    SafeEmailHTMLParser,
    normalize_email_text,
    contains_unsafe_controls,
    safe_attachment_name,
    extract_email_document,
    extract_email_evidence,
)

from backend.services.document_validator import (
    DocumentValidationError,
    UnsupportedDocumentError,
)

from backend.models.document import (
    DocumentFormat,
    DocumentStatus,
    ContentType,
)

from backend.agents.state import (
    EvidenceType,
    ExtractionMethod,
)


# ============================================================
# TEST HELPERS
# ============================================================

def create_email(
    body="Your refund of USD 150.50 is pending.",
    subject="Refund update",
    subtype="plain",
    charset="utf-8",
):

    message = EmailMessage()

    message["From"] = "support@example.com"
    message["To"] = "customer@example.com"
    message["Subject"] = subject
    message["Date"] = "Wed, 09 Dec 2026 10:30:00 +0530"
    message["Message-ID"] = "<refund-000123@example.com>"

    message.set_content(
        body,
        subtype=subtype,
        charset=charset,
    )

    return message


def serialize(message):

    return message.as_bytes(
        policy=policy.SMTP
    )


def extract(message, filename="sample.eml"):

    return extract_email_document(
        filename,
        serialize(message),
    )


def warning_codes(document):

    return {
        warning.code
        for warning in document.warnings
    }


@pytest.fixture
def sample_email():

    return create_email()


@pytest.fixture
def sample_bytes(sample_email):

    return serialize(sample_email)


# ============================================================
# BASIC EMAIL EXTRACTION
# ============================================================

def test_valid_email(sample_email):

    result = extract(sample_email)

    assert result.status == DocumentStatus.COMPLETED
    assert result.ready_for_analysis
    assert result.document_format == DocumentFormat.EML


def test_plain_text_body(sample_email):

    result = extract(sample_email)

    assert (
        "Your refund of USD 150.50 is pending."
        in result.extracted_text
    )


def test_sender_preservation(sample_email):

    result = extract(sample_email)

    assert (
        "support@example.com"
        in result.extracted_text
    )


def test_recipient_preservation(sample_email):

    result = extract(sample_email)

    assert (
        "customer@example.com"
        in result.extracted_text
    )


def test_subject_preservation(sample_email):

    result = extract(sample_email)

    assert (
        "Subject: Refund update"
        in result.extracted_text
    )


def test_message_id_preservation(sample_email):

    result = extract(sample_email)

    assert (
        "refund-000123@example.com"
        in result.extracted_text
    )


def test_date_header_preservation(sample_email):

    result = extract(sample_email)

    assert "Date:" in result.extracted_text
    assert "2026" in result.extracted_text
    assert "+0530" in result.extracted_text


def test_no_tables_in_plain_email(sample_email):

    result = extract(sample_email)

    assert result.tables == []


def test_independent_extractor(sample_bytes):

    extractor = EmailExtractor()

    result = extractor.extract(
        "sample.eml",
        sample_bytes,
    )

    assert result.ready_for_analysis


# ============================================================
# EMAIL HEADERS
# ============================================================

@pytest.mark.parametrize(
    "header,value",
    [
        ("Cc", "accounts@example.com"),
        ("Bcc", "audit@example.com"),
        ("Reply-To", "refund@example.com"),
        ("Sender", "agent@example.com"),
        ("Return-Path", "<bounce@example.com>"),
        ("In-Reply-To", "<previous@example.com>"),
        ("References", "<first@example.com>"),
        ("Resent-From", "forward@example.com"),
        ("Resent-To", "receiver@example.com"),
        ("Resent-Date", "Wed, 09 Dec 2026 10:30:00 +0000"),
        ("Authentication-Results", "example.com; dkim=pass"),
    ],
)
def test_additional_headers(header, value):

    message = create_email()

    message[header] = value

    result = extract(message)

    assert f"{header}:" in result.extracted_text


def test_multiple_recipients():

    message = create_email()

    message.replace_header(
        "To",
        "first@example.com, second@example.com",
    )

    result = extract(message)

    assert "first@example.com" in result.extracted_text
    assert "second@example.com" in result.extracted_text


def test_duplicate_header_warning():

    raw = (
        b"From: support@example.com\r\n"
        b"To: customer@example.com\r\n"
        b"Subject: First subject\r\n"
        b"Subject: Second subject\r\n"
        b"Content-Type: text/plain\r\n"
        b"\r\n"
        b"Refund pending."
    )

    result = extract_email_document(
        "duplicate.eml",
        raw,
    )

    assert result.status == DocumentStatus.PARTIAL

    assert (
        "DUPLICATE_EMAIL_HEADER"
        in warning_codes(result)
    )


def test_authentication_not_assumed():

    message = create_email()

    message["Authentication-Results"] = (
        "example.com; dkim=pass; spf=pass"
    )

    result = extract(message)

    assert any(
        "not been independently verified"
        in uncertainty.lower()
        for uncertainty in result.uncertainties
    )


# ============================================================
# INTERNATIONAL FINANCIAL DATA
# ============================================================

@pytest.mark.parametrize(
    "currency,amount",
    [
        ("INR", "1500.00"),
        ("USD", "150.50"),
        ("EUR", "99.99"),
        ("GBP", "75.00"),
        ("JPY", "15000"),
        ("KWD", "12.345"),
        ("AED", "250.00"),
        ("CHF", "100.00"),
        ("SGD", "50.25"),
        ("BRL", "200.50"),
        ("CAD", "125.00"),
        ("AUD", "85.00"),
        ("KRW", "150000"),
        ("BHD", "10.125"),
        ("OMR", "25.750"),
    ],
)
def test_currency_precision(currency, amount):

    value = f"{currency} {amount}"

    result = extract(
        create_email(value)
    )

    assert result.ready_for_analysis
    assert value in result.extracted_text


@pytest.mark.parametrize(
    "symbol",
    ["₹", "$", "€", "£", "¥", "₩"],
)
def test_currency_symbols(symbol):

    value = f"{symbol}150.00"

    result = extract(
        create_email(value)
    )

    assert value in result.extracted_text


@pytest.mark.parametrize(
    "reference",
    [
        "000123",
        "000000",
        "00123456789",
        "123456789012345678901234567890",
    ],
)
def test_reference_preservation(reference):

    result = extract(
        create_email(
            f"Reference: {reference}"
        )
    )

    assert reference in result.extracted_text


@pytest.mark.parametrize(
    "value",
    [
        "09/12/2026",
        "12/09/2026",
        "2026-12-09",
        "09.12.2026",
        "2026年12月9日",
    ],
)
def test_original_date_values(value):

    result = extract(
        create_email(value)
    )

    assert value in result.extracted_text


def test_multiple_currencies():

    values = [
        "USD 150.50",
        "JPY 15000",
        "KWD 12.345",
        "EUR 99.99",
    ]

    result = extract(
        create_email(
            "\n".join(values)
        )
    )

    assert all(
        value in result.extracted_text
        for value in values
    )


# ============================================================
# MULTILINGUAL EMAILS
# ============================================================

@pytest.mark.parametrize(
    "text",
    [
        "Refund pending",
        "பணம் திரும்பவில்லை",
        "धनवापसी लंबित",
        "返金待ち",
        "退款处理中",
        "استرداد معلق",
        "Remboursement en attente",
        "Rückerstattung ausstehend",
        "Reembolso pendiente",
        "Возврат ожидается",
        "환불 대기",
        "รอการคืนเงิน",
    ],
)
def test_multilingual_body(text):

    result = extract(
        create_email(text)
    )

    assert result.ready_for_analysis
    assert text in result.extracted_text


@pytest.mark.parametrize(
    "subject",
    [
        "பணம் திரும்பவில்லை",
        "返金待ち",
        "退款处理中",
        "استرداد معلق",
        "Remboursement confirmé",
        "환불 대기",
    ],
)
def test_multilingual_subject(subject):

    result = extract(
        create_email(
            subject=subject
        )
    )

    assert result.ready_for_analysis

    assert (
        f"Subject: {subject}"
        in result.extracted_text
    )


@pytest.mark.parametrize(
    "charset,text",
    [
        ("utf-8", "返金待ち"),
        ("iso-8859-1", "Remboursement confirmé"),
        ("windows-1252", "Refund €150"),
        ("iso-2022-jp", "返金待ち"),
        ("shift_jis", "返金待ち"),
        ("koi8-r", "Возврат"),
    ],
)
def test_character_encodings(charset, text):

    result = extract(
        create_email(
            body=text,
            charset=charset,
        )
    )

    assert result.ready_for_analysis
    assert text in result.extracted_text


@pytest.mark.parametrize(
    "cte",
    [
        "base64",
        "quoted-printable",
        "8bit",
        "7bit",
    ],
)
def test_transfer_encodings(cte):

    message = create_email()

    message.set_content(
        "Refund pending: USD 150.50",
        cte=cte,
    )

    result = extract(message)

    assert result.ready_for_analysis

    assert (
        "USD 150.50"
        in result.extracted_text
    )


def test_unknown_charset():

    raw = (
        b"From: support@example.com\r\n"
        b"Subject: Refund\r\n"
        b"Content-Type: text/plain; charset=unknown-charset\r\n"
        b"\r\n"
        b"Refund pending."
    )

    result = extract_email_document(
        "unknown.eml",
        raw,
    )

    assert result.status == DocumentStatus.PARTIAL

    assert (
        "EMAIL_CHARSET_UNCERTAIN"
        in warning_codes(result)
    )


# ============================================================
# TEXT NORMALIZATION
# ============================================================

@pytest.mark.parametrize(
    "value,expected",
    [
        ("A\r\nB", "A\nB"),
        ("A\rB", "A\nB"),
        ("A\nB", "A\nB"),
        ("Cafe\u0301", "Café"),
        ("000123", "000123"),
        ("USD 150.50", "USD 150.50"),
    ],
)
def test_text_normalization(value, expected):

    assert normalize_email_text(value) == expected


@pytest.mark.parametrize(
    "value",
    [None, 100, [], {}],
)
def test_invalid_normalization_input(value):

    with pytest.raises(EmailContentError):

        normalize_email_text(value)


@pytest.mark.parametrize(
    "value",
    [
        "A\x00B",
        "A\x01B",
        "A\x07B",
        "A\x1bB",
        "A\x7fB",
    ],
)
def test_unsafe_control_detection(value):

    assert contains_unsafe_controls(value)


@pytest.mark.parametrize(
    "value",
    [
        "Refund pending",
        "A\nB",
        "A\rB",
        "A\tB",
        "返金待ち",
        "USD 150.50",
    ],
)
def test_legitimate_text_controls(value):

    assert not contains_unsafe_controls(value)


# ============================================================
# HTML EMAIL EXTRACTION
# ============================================================

def test_html_body():

    result = extract(
        create_email(
            "<h1>Refund confirmed</h1>"
            "<p>USD 150.50</p>",
            subtype="html",
        )
    )

    assert result.ready_for_analysis

    assert "Refund confirmed" in result.extracted_text
    assert "USD 150.50" in result.extracted_text


def test_html_entities():

    result = extract(
        create_email(
            "<p>Refund &amp; payment</p>"
            "<p>&euro;150</p>",
            subtype="html",
        )
    )

    assert "Refund & payment" in result.extracted_text
    assert "€150" in result.extracted_text


def test_html_table_values():

    result = extract(
        create_email(
            "<table>"
            "<tr><td>USD</td><td>150.50</td></tr>"
            "<tr><td>JPY</td><td>15000</td></tr>"
            "</table>",
            subtype="html",
        )
    )

    assert all(
        value in result.extracted_text
        for value in [
            "USD",
            "150.50",
            "JPY",
            "15000",
        ]
    )


@pytest.mark.parametrize(
    "tag",
    [
        "script",
        "style",
        "iframe",
        "object",
        "noscript",
        "template",
        "svg",
        "canvas",
        "head",
    ],
)
def test_ignored_html_content(tag):

    result = extract(
        create_email(
            "<p>Refund pending</p>"
            f"<{tag}>HIDDEN_CONTENT</{tag}>",
            subtype="html",
        )
    )

    assert "Refund pending" in result.extracted_text

    assert (
        "HIDDEN_CONTENT"
        not in result.extracted_text
    )


@pytest.mark.parametrize(
    "html",
    [
        "<script>test</script>",
        "<iframe src='https://example.com'></iframe>",
        "<object>test</object>",
        "<embed src='https://example.com'>",
        "<form action='https://example.com'></form>",
        "<p onclick='test()'>Click</p>",
    ],
)
def test_active_html_detection(html):

    result = extract(
        create_email(
            "<p>Refund pending</p>" + html,
            subtype="html",
        )
    )

    assert result.status == DocumentStatus.PARTIAL

    assert (
        "EMAIL_ACTIVE_HTML_CONTENT"
        in warning_codes(result)
    )


def test_external_link_warning():

    result = extract(
        create_email(
            "<p>Refund pending</p>"
            "<a href='https://example.com'>Details</a>",
            subtype="html",
        )
    )

    assert result.ready_for_analysis

    assert (
        "EMAIL_EXTERNAL_CONTENT_NOT_LOADED"
        in warning_codes(result)
    )


def test_html_image_warning():

    result = extract(
        create_email(
            "<p>Receipt attached</p>"
            "<img src='https://example.com/receipt.png'>",
            subtype="html",
        )
    )

    assert result.status == DocumentStatus.PARTIAL

    assert (
        "EMAIL_HTML_IMAGES_NOT_EXTRACTED"
        in warning_codes(result)
    )


def test_html_image_description():

    result = extract(
        create_email(
            "<p>Refund receipt</p>"
            "<img src='receipt.png' alt='USD 150.50'>",
            subtype="html",
        )
    )

    assert "USD 150.50" in result.extracted_text

    assert not result.ready_for_analysis


def test_html_parser_tag_limit(monkeypatch):

    monkeypatch.setattr(
        engine,
        "MAX_HTML_TAGS",
        2,
    )

    parser = SafeEmailHTMLParser()

    with pytest.raises(EmailResourceLimitError):

        parser.feed(
            "<p>A</p><p>B</p>"
        )


# ============================================================
# MULTIPART AND FORWARDED EMAILS
# ============================================================

def test_multipart_alternative():

    message = create_email(
        "Refund pending."
    )

    message.add_alternative(
        "<p>Refund pending.</p>",
        subtype="html",
    )

    result = extract(message)

    assert result.ready_for_analysis

    assert (
        "EMAIL_ALTERNATIVE_REPRESENTATIONS"
        in warning_codes(result)
    )


def test_conflicting_alternative_content_preserved():

    message = create_email(
        "Refund pending."
    )

    message.add_alternative(
        "<p>Refund completed.</p>",
        subtype="html",
    )

    result = extract(message)

    assert "Refund pending." in result.extracted_text
    assert "Refund completed." in result.extracted_text

    assert (
        "EMAIL_ALTERNATIVE_REPRESENTATIONS"
        in warning_codes(result)
    )


def test_forwarded_email():

    original = create_email(
        "Original refund confirmation",
        subject="Original message",
    )

    outer = EmailMessage()

    outer["From"] = "customer@example.com"
    outer["To"] = "support@example.com"
    outer["Subject"] = "Forwarded email"

    outer.set_content(
        "Forwarding the original message."
    )

    outer.make_mixed()

    forwarded = EmailMessage()

    forwarded.set_type("message/rfc822")

    forwarded.set_payload([original])

    outer.attach(forwarded)

    result = extract(outer)

    assert (
        "Original refund confirmation"
        in result.extracted_text
    )

    assert (
        "Forwarding the original message."
        in result.extracted_text
    )

    assert any(
        "/forwarded/" in block.source.source_path
        for block in result.content_blocks
    )


def test_quoted_email_thread():

    text = (
        "Please process my refund.\n"
        "\n"
        "> Previous message:\n"
        "> Your refund is pending.\n"
    )

    result = extract(
        create_email(text)
    )

    assert "Please process my refund." in result.extracted_text
    assert "> Your refund is pending." in result.extracted_text


# ============================================================
# ATTACHMENT IDENTIFICATION
# ============================================================

@pytest.mark.parametrize(
    "filename,maintype,subtype",
    [
        ("receipt.pdf", "application", "pdf"),
        ("receipt.csv", "text", "csv"),
        ("receipt.png", "image", "png"),
        ("receipt.jpg", "image", "jpeg"),
        ("receipt.txt", "text", "plain"),
        ("invoice.json", "application", "json"),
        ("invoice.xml", "application", "xml"),
        ("invoice.zip", "application", "zip"),
    ],
)
def test_attachment_identification(
    filename,
    maintype,
    subtype,
):

    message = create_email()

    message.add_attachment(
        b"sample attachment",
        maintype=maintype,
        subtype=subtype,
        filename=filename,
    )

    result = extract(message)

    assert filename in result.extracted_text

    assert result.status == DocumentStatus.PARTIAL

    assert (
        "EMAIL_ATTACHMENT_NOT_EXTRACTED"
        in warning_codes(result)
    )


def test_attachment_metadata():

    payload = b"Reference,Amount\n000123,150.50"

    message = create_email()

    message.add_attachment(
        payload,
        maintype="text",
        subtype="csv",
        filename="receipt.csv",
    )

    result = extract(message)

    block = next(
        block
        for block in result.content_blocks
        if block.source.section_name == "email_attachment"
    )

    metadata = json.loads(block.text)

    assert metadata["filename"] == "receipt.csv"

    assert metadata["size_bytes"] == len(payload)

    assert metadata["sha256"] == (
        hashlib.sha256(payload).hexdigest()
    )

    assert metadata["content_extracted"] is False


def test_attachment_content_not_extracted():

    message = create_email()

    message.add_attachment(
        b"PRIVATE_ATTACHMENT_CONTENT",
        maintype="application",
        subtype="octet-stream",
        filename="sample.bin",
    )

    result = extract(message)

    assert (
        "PRIVATE_ATTACHMENT_CONTENT"
        not in result.extracted_text
    )


@pytest.mark.parametrize(
    "filename",
    [
        "sample.exe",
        "sample.dll",
        "sample.bat",
        "sample.cmd",
        "sample.ps1",
        "sample.vbs",
        "sample.js",
        "sample.msi",
        "sample.scr",
        "sample.com",
        "sample.jar",
        "sample.hta",
        "sample.lnk",
        "sample.sh",
    ],
)
def test_potentially_unsafe_attachment(filename):

    message = create_email()

    message.add_attachment(
        b"placeholder",
        maintype="application",
        subtype="octet-stream",
        filename=filename,
    )

    with pytest.raises(EmailAttachmentSecurityError):

        extract(message)

    with pytest.raises(EmailAttachmentSecurityError):

        extract_email_evidence(
            "unsafe.eml",
            serialize(message),
        )


@pytest.mark.parametrize(
    "filename,expected",
    [
        ("receipt.pdf", "receipt.pdf"),
        ("../receipt.pdf", "receipt.pdf"),
        ("../../receipt.pdf", "receipt.pdf"),
        ("C:\\Users\\receipt.pdf", "receipt.pdf"),
        ("/tmp/receipt.pdf", "receipt.pdf"),
        ("  receipt.pdf  ", "receipt.pdf"),
        ("receipt\u200b.pdf", "receipt.pdf"),
        ("receipt\x00.pdf", "receipt.pdf"),
        ("請求書.pdf", "請求書.pdf"),
        ("", None),
        (None, None),
    ],
)
def test_safe_attachment_names(filename, expected):

    assert safe_attachment_name(filename) == expected


def test_attachment_filename_length():

    filename = "a" * 300

    assert len(
        safe_attachment_name(filename)
    ) == 255


def test_attachment_evidence_blocked():

    message = create_email()

    message.add_attachment(
        b"sample receipt",
        maintype="application",
        subtype="pdf",
        filename="receipt.pdf",
    )

    with pytest.raises(EmailContentError):

        extract_email_evidence(
            "attachment.eml",
            serialize(message),
        )


# ============================================================
# RESOURCE LIMITS
# ============================================================

def test_mime_part_limit(monkeypatch):

    monkeypatch.setattr(
        engine,
        "MAX_MIME_PARTS",
        1,
    )

    message = create_email()

    message.add_alternative(
        "<p>Refund pending</p>",
        subtype="html",
    )

    result = extract(message)

    assert result.status == DocumentStatus.FAILED

    assert result.failure.error_code == (
        "EMAIL_RESOURCE_LIMIT_EXCEEDED"
    )


def test_mime_depth_limit(monkeypatch):

    monkeypatch.setattr(
        engine,
        "MAX_MIME_DEPTH",
        0,
    )

    message = create_email()

    message.add_alternative(
        "<p>Refund pending</p>",
        subtype="html",
    )

    result = extract(message)

    assert result.status == DocumentStatus.FAILED

    assert result.failure.error_code == (
        "EMAIL_RESOURCE_LIMIT_EXCEEDED"
    )


def test_header_count_limit(monkeypatch):

    monkeypatch.setattr(
        engine,
        "MAX_HEADERS",
        2,
    )

    result = extract(
        create_email()
    )

    assert result.status == DocumentStatus.FAILED


def test_header_length_limit(monkeypatch):

    monkeypatch.setattr(
        engine,
        "MAX_HEADER_CHARACTERS",
        10,
    )

    result = extract(
        create_email()
    )

    assert result.status == DocumentStatus.FAILED


def test_attachment_count_limit(monkeypatch):

    monkeypatch.setattr(
        engine,
        "MAX_ATTACHMENTS",
        1,
    )

    message = create_email()

    for filename in ["first.pdf", "second.pdf"]:

        message.add_attachment(
            b"sample",
            maintype="application",
            subtype="pdf",
            filename=filename,
        )

    result = extract(message)

    assert result.status == DocumentStatus.FAILED


def test_attachment_size_limit(monkeypatch):

    monkeypatch.setattr(
        engine,
        "MAX_ATTACHMENT_BYTES",
        5,
    )

    message = create_email()

    message.add_attachment(
        b"1234567890",
        maintype="application",
        subtype="octet-stream",
        filename="sample.bin",
    )

    result = extract(message)

    assert result.status == DocumentStatus.FAILED


def test_decoded_payload_limit(monkeypatch):

    monkeypatch.setattr(
        engine,
        "MAX_TOTAL_DECODED_BYTES",
        5,
    )

    result = extract(
        create_email()
    )

    assert result.status == DocumentStatus.FAILED


def test_body_character_limit(monkeypatch):

    monkeypatch.setattr(
        engine,
        "MAX_BODY_CHARACTERS",
        10,
    )

    result = extract(
        create_email("A" * 100)
    )

    assert result.truncated

    assert result.status == DocumentStatus.PARTIAL

    assert not result.ready_for_analysis


def test_total_character_limit(monkeypatch):

    monkeypatch.setattr(
        engine,
        "MAX_EXTRACTED_CHARACTERS",
        50,
    )

    result = extract(
        create_email()
    )

    assert result.truncated

    assert len(result.extracted_text) <= 50


def test_content_block_limit(monkeypatch):

    monkeypatch.setattr(
        engine,
        "MAX_CONTENT_BLOCKS",
        2,
    )

    result = extract(
        create_email()
    )

    assert result.truncated

    assert len(result.content_blocks) <= 2


def test_warning_limit(monkeypatch):

    monkeypatch.setattr(
        engine,
        "MAX_WARNINGS",
        1,
    )

    result = extract(
        create_email(
            "<script>test</script>"
            "<img src='https://example.com/image.png'>"
            "<p>Refund pending</p>",
            subtype="html",
        )
    )

    assert len(result.warnings) <= 1

    assert not result.ready_for_analysis


def test_truncated_evidence_blocked(monkeypatch):

    monkeypatch.setattr(
        engine,
        "MAX_BODY_CHARACTERS",
        5,
    )

    with pytest.raises(EmailContentError):

        extract_email_evidence(
            "limited.eml",
            serialize(
                create_email()
            ),
        )


# ============================================================
# INVALID AND INCOMPLETE DOCUMENTS
# ============================================================

def test_empty_file():

    with pytest.raises(DocumentValidationError):

        extract_email_document(
            "empty.eml",
            b"",
        )


def test_wrong_document_format():

    with pytest.raises(UnsupportedDocumentError):

        extract_email_document(
            "sample.txt",
            b"Refund pending.",
        )


def test_unsupported_extension():

    with pytest.raises(DocumentValidationError):

        extract_email_document(
            "sample.exe",
            b"Refund pending.",
        )


def test_empty_email_body():

    result = extract(
        create_email("")
    )

    assert result.status == DocumentStatus.FAILED

    assert not result.ready_for_analysis


def test_whitespace_email_body():

    result = extract(
        create_email("   \n   ")
    )

    assert result.status == DocumentStatus.FAILED


def test_empty_html_body():

    result = extract(
        create_email(
            "<html><body></body></html>",
            subtype="html",
        )
    )

    assert not result.ready_for_analysis


def test_missing_multipart_boundary():

    raw = (
        b"From: support@example.com\r\n"
        b"Subject: Refund\r\n"
        b"Content-Type: multipart/mixed\r\n"
        b"\r\n"
        b"Refund pending."
    )

    with pytest.raises(EmailSecurityStructureError):

        extract_email_document(
            "invalid.eml",
            raw,
        )

    with pytest.raises(EmailSecurityStructureError):

        extract_email_evidence(
            "invalid.eml",
            raw,
        )


# ============================================================
# SOURCE TRACKING
# ============================================================

def test_header_source_locations(sample_email):

    result = extract(sample_email)

    headers = [
        block
        for block in result.content_blocks
        if block.content_type == ContentType.EMAIL_HEADER
    ]

    assert headers

    assert all(
        block.source.section_name == "email_header"
        for block in headers
    )

    assert all(
        "/headers/" in block.source.source_path
        for block in headers
    )


def test_body_source_locations(sample_email):

    result = extract(sample_email)

    bodies = [
        block
        for block in result.content_blocks
        if block.content_type == ContentType.EMAIL_BODY
    ]

    assert bodies

    assert all(
        block.source.source_path
        for block in bodies
    )


def test_html_source_location():

    result = extract(
        create_email(
            "<p>Refund pending</p>",
            subtype="html",
        )
    )

    assert any(
        block.source.section_name == "email_html_body"
        for block in result.content_blocks
    )


def test_attachment_source_location():

    message = create_email()

    message.add_attachment(
        b"receipt",
        maintype="application",
        subtype="pdf",
        filename="receipt.pdf",
    )

    result = extract(message)

    assert any(
        block.source.section_name == "email_attachment"
        for block in result.content_blocks
    )


# ============================================================
# DOCUMENT METADATA
# ============================================================

def test_document_metadata(sample_bytes):

    result = extract_email_document(
        "refund.eml",
        sample_bytes,
    )

    metadata = result.metadata

    assert metadata.document_type == "email"

    assert metadata.original_filename == "refund.eml"

    assert metadata.extraction_method == (
        ExtractionMethod.DOCUMENT_PARSER
    )

    assert metadata.extraction_complete is True


def test_document_fingerprint(sample_bytes):

    result = extract_email_document(
        "refund.eml",
        sample_bytes,
    )

    expected = hashlib.sha256(
        sample_bytes
    ).hexdigest()

    assert result.file_hash == expected

    assert result.metadata.file_hash == expected


def test_file_size(sample_bytes):

    result = extract_email_document(
        "refund.eml",
        sample_bytes,
    )

    assert result.file_size_bytes == len(
        sample_bytes
    )


def test_processing_time(sample_email):

    result = extract(sample_email)

    assert result.processing_time_seconds >= 0


def test_no_ocr_required(sample_email):

    result = extract(sample_email)

    assert result.requires_ocr is False


def test_authenticity_uncertainty(sample_email):

    result = extract(sample_email)

    assert any(
        "authenticity" in uncertainty.lower()
        for uncertainty in result.uncertainties
    )


# ============================================================
# EVIDENCE CONVERSION
# ============================================================

def test_email_evidence_conversion(sample_bytes):

    evidence = extract_email_evidence(
        "refund.eml",
        sample_bytes,
    )

    assert evidence.evidence_type == EvidenceType.EMAIL

    assert evidence.extracted_text

    assert evidence.verified is False

    assert evidence.metadata.extraction_complete


def test_custom_evidence_type(sample_bytes):

    evidence = extract_email_evidence(
        "refund.eml",
        sample_bytes,
        evidence_type=EvidenceType.REFUND_CONFIRMATION,
    )

    assert evidence.evidence_type == (
        EvidenceType.REFUND_CONFIRMATION
    )


def test_evidence_fingerprint(sample_bytes):

    evidence = extract_email_evidence(
        "refund.eml",
        sample_bytes,
    )

    assert evidence.metadata.file_hash == (
        hashlib.sha256(sample_bytes).hexdigest()
    )


def test_active_html_evidence_blocked():

    message = create_email(
        "<p>Refund pending</p>"
        "<script>test</script>",
        subtype="html",
    )

    with pytest.raises(EmailContentError):

        extract_email_evidence(
            "active.eml",
            serialize(message),
        )


def test_failed_email_evidence_blocked():

    with pytest.raises(EmailContentError):

        extract_email_evidence(
            "empty.eml",
            serialize(
                create_email("")
            ),
        )


# ============================================================
# SERIALIZATION AND PRIVACY
# ============================================================

def test_json_serialization(sample_email):

    result = extract(sample_email)

    parsed = json.loads(
        result.model_dump_json()
    )

    assert parsed["document_format"] == "eml"

    assert parsed["status"] == "completed"


def test_raw_file_not_serialized(sample_email):

    result = extract(sample_email)

    serialized = result.model_dump(
        mode="json"
    )

    assert "file_bytes" not in serialized

    assert "raw_file" not in serialized


def test_document_summary(sample_email):

    result = extract(sample_email)

    summary = result.get_summary()

    assert summary["format"] == "eml"

    assert summary["ready_for_analysis"] is True

    assert summary["tables"] == 0

    assert summary["warnings"] == 1

    assert warning_codes(result) == {
        "EMAIL_AUTHENTICITY_NOT_VERIFIED"
    }

    assert result.ready_for_analysis

    assert result.status == DocumentStatus.COMPLETED


# ============================================================
# FINAL INTEGRATION REPORT
# ============================================================

def test_email_integration_report():

    message = create_email(
        "Refund status: Pending\n"
        "USD 150.50\n"
        "JPY 15000\n"
        "KWD 12.345\n"
        "Reference: 000123"
    )

    result = extract(message)

    assert result.ready_for_analysis

    assert result.status == DocumentStatus.COMPLETED

    print("\nRETRIVO EMAIL EXTRACTION REPORT")

    print("Plain-text extraction: ENABLED")
    print("HTML extraction: ENABLED")
    print("International data: ENABLED")
    print("Multilingual support: ENABLED")
    print("MIME decoding: ENABLED")
    print("Attachment identification: ENABLED")
    print("Source tracking: ENABLED")
    print("Resource limits: ENABLED")
    print("Evidence conversion: ENABLED")
    print("Real API calls: 0")
