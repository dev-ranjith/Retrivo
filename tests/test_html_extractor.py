
from __future__ import annotations

import hashlib
import unicodedata

import pytest

import backend.services.html_extractor as engine

from backend.services.html_extractor import (
    HTMLExtractor,
    HTMLContentError,
    extract_html_document,
    extract_html_evidence,
    normalize_html_text,
    contains_unsafe_controls,
)

from backend.services.html_security import (
    HTMLURISecurityError,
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

def extract(html, filename="sample.html"):

    return extract_html_document(
        filename,
        html.encode("utf-8"),
    )


def warning_codes(document):

    return {
        warning.code
        for warning in document.warnings
    }


def create_table(rows):

    return (
        "<table>"
        + "".join(
            "<tr>"
            + "".join(
                f"<td>{value}</td>"
                for value in row
            )
            + "</tr>"
            for row in rows
        )
        + "</table>"
    )


@pytest.fixture
def sample_html():

    return """
    <!DOCTYPE html>
    <html>
        <body>
            <h1>Refund Confirmation</h1>
            <p>Reference: 00012345</p>
            <p>Amount: USD 150.50</p>
            <p>Status: Pending</p>
        </body>
    </html>
    """


@pytest.fixture
def sample_bytes(sample_html):

    return sample_html.encode("utf-8")


# ============================================================
# BASIC HTML EXTRACTION
# ============================================================

def test_standard_html(sample_html):

    document = extract(sample_html)

    assert document.status == DocumentStatus.COMPLETED

    assert document.ready_for_analysis


def test_independent_extractor(sample_bytes):

    extractor = HTMLExtractor()

    document = extractor.extract(
        "receipt.html",
        sample_bytes,
    )

    assert document.ready_for_analysis


@pytest.mark.parametrize(
    "filename",
    [
        "receipt.html",
        "receipt.htm",
        "receipt.HTML",
        "receipt.HTM",
    ],
)
def test_supported_extensions(filename):

    document = extract(
        "<p>Refund pending</p>",
        filename,
    )

    assert document.document_format == DocumentFormat.HTML

    assert document.ready_for_analysis


def test_filename_preservation():

    document = extract(
        "<p>Refund pending</p>",
        "refund-confirmation.html",
    )

    assert document.filename == "refund-confirmation.html"


def test_html_fragment():

    document = extract(
        "<p>Refund pending</p>"
    )

    assert document.ready_for_analysis

    assert document.extracted_text == "Refund pending"


def test_multiple_paragraphs():

    document = extract(
        "<p>First paragraph</p>"
        "<p>Second paragraph</p>"
    )

    assert document.extracted_text == (
        "First paragraph\n\nSecond paragraph"
    )


def test_inline_elements():

    document = extract(
        "<p>Refund <strong>pending</strong> "
        "for <em>order 123</em></p>"
    )

    assert document.extracted_text == (
        "Refund pending for order 123"
    )


@pytest.mark.parametrize(
    "tag",
    [
        "h1",
        "h2",
        "h3",
        "h4",
        "h5",
        "h6",
    ],
)
def test_heading_extraction(tag):

    document = extract(
        f"<{tag}>Refund Confirmation</{tag}>"
    )

    assert document.ready_for_analysis

    assert document.content_blocks[0].content_type == (
        ContentType.HEADING
    )


def test_paragraph_content_type():

    document = extract(
        "<p>Refund pending</p>"
    )

    assert document.content_blocks[0].content_type == (
        ContentType.PARAGRAPH
    )


def test_line_breaks():

    document = extract(
        "<p>Refund<br>Pending</p>"
    )

    assert "Refund" in document.extracted_text

    assert "Pending" in document.extracted_text


def test_list_content():

    document = extract(
        "<ul>"
        "<li>Receipt</li>"
        "<li>Invoice</li>"
        "<li>Refund confirmation</li>"
        "</ul>"
    )

    assert document.ready_for_analysis

    for value in [
        "Receipt",
        "Invoice",
        "Refund confirmation",
    ]:

        assert value in document.extracted_text


def test_head_content_excluded():

    document = extract(
        "<html>"
        "<head><title>PRIVATE_TITLE</title></head>"
        "<body><p>Refund pending</p></body>"
        "</html>"
    )

    assert "PRIVATE_TITLE" not in document.extracted_text

    assert "Refund pending" in document.extracted_text


def test_comments_excluded():

    document = extract(
        "<p>Refund pending</p>"
        "<!-- PRIVATE_COMMENT -->"
    )

    assert "PRIVATE_COMMENT" not in document.extracted_text

    assert document.ready_for_analysis


# ============================================================
# INTERNATIONAL CURRENCY PRESERVATION
# ============================================================

@pytest.mark.parametrize(
    "amount",
    [
        "USD 150.50",
        "EUR 99.99",
        "GBP 75.25",
        "JPY 15000",
        "KWD 12.345",
        "BHD 10.125",
        "OMR 20.750",
        "INR 2500.00",
        "AED 500.75",
        "SGD 120.50",
        "AUD 250.00",
        "CAD 180.25",
        "CHF 99.95",
        "CNY 1500.50",
        "KRW 25000",
        "THB 1500.75",
        "BRL 450.50",
        "ZAR 750.00",
        "MXN 1200.25",
        "NZD 300.50",
    ],
)
def test_international_currency_preservation(amount):

    document = extract(
        f"<p>Refund amount: {amount}</p>"
    )

    assert document.ready_for_analysis

    assert amount in document.extracted_text


@pytest.mark.parametrize(
    "amount",
    [
        "$150.50",
        "\u20ac99.99",
        "\u00a375.25",
        "\u00a515000",
        "\u20b92500.00",
        "\u20a925000",
        "R$450.50",
        "CHF 99.95",
    ],
)
def test_currency_symbols(amount):

    document = extract(
        f"<p>{amount}</p>"
    )

    assert amount in document.extracted_text

    assert document.ready_for_analysis


@pytest.mark.parametrize(
    "amount",
    [
        "1,250.50",
        "1.250,50",
        "1 250,50",
        "12.345",
        "0.001",
        "150.00",
        "150",
        "000150.50",
    ],
)
def test_financial_precision(amount):

    document = extract(
        f"<p>Amount: {amount}</p>"
    )

    assert amount in document.extracted_text


def test_multiple_currencies_preserved():

    document = extract(
        "<p>USD 150.50</p>"
        "<p>JPY 15000</p>"
        "<p>KWD 12.345</p>"
    )

    for amount in [
        "USD 150.50",
        "JPY 15000",
        "KWD 12.345",
    ]:

        assert amount in document.extracted_text


# ============================================================
# REFERENCES AND INTERNATIONAL DATES
# ============================================================

@pytest.mark.parametrize(
    "reference",
    [
        "00012345",
        "000000001",
        "ORD-2026-001",
        "REF/2026/0001",
        "TXN_000123",
        "ABCD-1234-EFGH",
        "INV-000000",
        "001234567890123456789",
    ],
)
def test_reference_preservation(reference):

    document = extract(
        f"<p>Reference: {reference}</p>"
    )

    assert reference in document.extracted_text


@pytest.mark.parametrize(
    "date",
    [
        "2026-12-10",
        "10/12/2026",
        "12/10/2026",
        "10-12-2026",
        "10 December 2026",
        "December 10, 2026",
        "2026-12-10T14:30:00+05:30",
        "2026-12-10T09:00:00Z",
    ],
)
def test_date_preservation(date):

    document = extract(
        f"<p>Transaction date: {date}</p>"
    )

    assert date in document.extracted_text


# ============================================================
# MULTILINGUAL HTML DOCUMENTS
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
        "환불 대기",
        "รอการคืนเงิน",
        "Возврат средств",
        "Remboursement confirmé",
        "Reembolso pendiente",
        "Rückerstattung ausstehend",
        "Rimborso in sospeso",
        "Reembolso pendente",
        "Terugbetaling in behandeling",
        "Para iadesi bekleniyor",
        "Hoàn tiền đang chờ xử lý",
        "Pengembalian dana tertunda",
        "Εκκρεμεί επιστροφή χρημάτων",
        "Очікується повернення коштів",
    ],
)
def test_multilingual_content(text):

    document = extract(
        f"<p>{text}</p>"
    )

    expected = unicodedata.normalize(
        "NFC",
        text,
    )

    assert expected in document.extracted_text

    assert document.ready_for_analysis


def test_mixed_language_document():

    values = [
        "Refund pending",
        "返金待ち",
        "பணம் திரும்பவில்லை",
        "استرداد معلق",
    ]

    html = "".join(
        f"<p>{value}</p>"
        for value in values
    )

    document = extract(html)

    for value in values:

        assert value in document.extracted_text


@pytest.mark.parametrize(
    "encoding",
    [
        "utf-8",
        "utf-8-sig",
        "utf-16",
        "utf-32",
    ],
)
def test_supported_document_encodings(encoding):

    text = "<p>返金待ち</p>"

    document = extract_html_document(
        "international.html",
        text.encode(encoding),
    )

    assert "返金待ち" in document.extracted_text

    assert document.ready_for_analysis


def test_unicode_normalization():

    document = extract(
        "<p>Cafe\u0301</p>"
    )

    assert "Café" in document.extracted_text


# ============================================================
# HTML ENTITIES
# ============================================================

@pytest.mark.parametrize(
    "entity,expected",
    [
        ("&amp;", "&"),
        ("&lt;", "<"),
        ("&gt;", ">"),
        ("&quot;", '"'),
        ("&apos;", "'"),
        ("&euro;", "\u20ac"),
        ("&pound;", "\u00a3"),
        ("&yen;", "\u00a5"),
        ("&copy;", "\u00a9"),
        ("&reg;", "\u00ae"),
        ("&#65;", "A"),
        ("&#x41;", "A"),
        ("&#8364;", "\u20ac"),
        ("&#x20B9;", "\u20b9"),
    ],
)
def test_html_entity_decoding(entity, expected):

    document = extract(
        f"<p>Value: {entity}</p>"
    )

    assert expected in document.extracted_text


def test_escaped_markup_is_text():

    document = extract(
        "<p>&lt;script&gt;sample&lt;/script&gt;</p>"
    )

    assert "<script>sample</script>" in (
        document.extracted_text
    )

    assert "HTML_ACTIVE_CONTENT" not in (
        warning_codes(document)
    )


def test_nonbreaking_space():

    document = extract(
        "<p>USD&nbsp;150.50</p>"
    )

    assert "150.50" in document.extracted_text

    assert "USD" in document.extracted_text


# ============================================================
# TEXT NORMALIZATION
# ============================================================

@pytest.mark.parametrize(
    "original,expected",
    [
        ("  Refund pending  ", "Refund pending"),
        ("Refund    pending", "Refund pending"),
        ("Refund\tpending", "Refund pending"),
        ("Refund\r\nPending", "Refund\nPending"),
        ("Refund\rPending", "Refund\nPending"),
        ("Refund\n\nPending", "Refund\nPending"),
        ("Cafe\u0301", "Café"),
        ("", ""),
        ("   ", ""),
    ],
)
def test_text_normalization(original, expected):

    assert normalize_html_text(
        original
    ) == expected


@pytest.mark.parametrize(
    "text",
    [
        "Refund pending",
        "Refund\nPending",
        "Refund\tPending",
        "Refund\rPending",
        "返金待ち",
    ],
)
def test_safe_text_controls(text):

    assert not contains_unsafe_controls(text)


@pytest.mark.parametrize(
    "text",
    [
        "Refund\x00Pending",
        "Refund\x01Pending",
        "Refund\x07Pending",
        "Refund\x1bPending",
        "Refund\x7fPending",
        "Refund\u0085Pending",
    ],
)
def test_unsafe_text_controls(text):

    assert contains_unsafe_controls(text)


def test_decoded_control_character_warning():

    document = extract(
        "<p>Refund&#x81;Pending</p>"
    )

    assert "HTML_UNSAFE_TEXT_CONTROLS" in (
        warning_codes(document)
    )

    assert not document.ready_for_analysis


# ============================================================
# STRUCTURED TABLE EXTRACTION
# ============================================================

def test_basic_table():

    document = extract(
        create_table([
            ["Reference", "Amount"],
            ["000123", "150.50"],
        ])
    )

    assert document.ready_for_analysis

    assert len(document.tables) == 1

    assert document.tables[0].rows == [
        ["Reference", "Amount"],
        ["000123", "150.50"],
    ]


def test_table_headers():

    document = extract(
        "<table>"
        "<tr><th>Reference</th><th>Amount</th></tr>"
        "<tr><td>000123</td><td>150.50</td></tr>"
        "</table>"
    )

    table = document.tables[0]

    assert table.headers == [
        "Reference",
        "Amount",
    ]

    assert table.rows == [
        ["000123", "150.50"],
    ]


def test_table_caption():

    document = extract(
        "<table>"
        "<caption>Refund Transactions</caption>"
        "<tr><td>USD 150.50</td></tr>"
        "</table>"
    )

    assert document.tables[0].title == (
        "Refund Transactions"
    )


def test_multiple_tables():

    document = extract(
        create_table([["USD", "150.50"]])
        + create_table([["JPY", "15000"]])
    )

    assert len(document.tables) == 2

    assert document.ready_for_analysis


def test_empty_table_cell():

    document = extract(
        "<table>"
        "<tr><td>000123</td><td></td></tr>"
        "</table>"
    )

    assert document.tables[0].rows == [
        ["000123", None],
    ]


def test_multilingual_table():

    document = extract(
        create_table([
            ["返金", "JPY 15000"],
            ["退款", "CNY 250.50"],
            ["பணம்", "INR 150.00"],
        ])
    )

    assert document.ready_for_analysis

    assert len(document.tables[0].rows) == 3


def test_table_financial_precision():

    document = extract(
        create_table([
            ["000123", "USD", "150.00"],
            ["000456", "KWD", "12.345"],
            ["000789", "JPY", "15000"],
        ])
    )

    assert document.tables[0].rows == [
        ["000123", "USD", "150.00"],
        ["000456", "KWD", "12.345"],
        ["000789", "JPY", "15000"],
    ]


def test_table_content_blocks():

    document = extract(
        create_table([
            ["Reference", "Amount"],
            ["000123", "150.50"],
        ])
    )

    assert any(
        block.content_type == ContentType.TABLE
        for block in document.content_blocks
    )


def test_table_source_location():

    document = extract(
        create_table([
            ["USD", "150.50"],
        ])
    )

    assert document.tables[0].source.source_path == (
        "html/tables/1"
    )


def test_table_with_inline_elements():

    document = extract(
        "<table>"
        "<tr>"
        "<td><strong>USD</strong> 150.50</td>"
        "</tr>"
        "</table>"
    )

    assert document.tables[0].rows == [
        ["USD 150.50"],
    ]


def test_table_with_sections():

    document = extract(
        "<table>"
        "<thead>"
        "<tr><th>Amount</th></tr>"
        "</thead>"
        "<tbody>"
        "<tr><td>150.50</td></tr>"
        "</tbody>"
        "</table>"
    )

    assert document.tables[0].headers == ["Amount"]

    assert document.tables[0].rows == [["150.50"]]


def test_irregular_table():

    document = extract(
        create_table([
            ["A", "B"],
            ["C"],
        ])
    )

    assert "HTML_IRREGULAR_TABLE" in (
        warning_codes(document)
    )

    assert document.status == DocumentStatus.PARTIAL


@pytest.mark.parametrize(
    "attribute",
    [
        'colspan="2"',
        'rowspan="2"',
        'colspan="3"',
        'rowspan="3"',
    ],
)
def test_merged_table_cells(attribute):

    document = extract(
        "<table>"
        f"<tr><td {attribute}>Refund</td></tr>"
        "</table>"
    )

    assert "HTML_MERGED_TABLE_CELLS" in (
        warning_codes(document)
    )

    assert not document.ready_for_analysis


def test_nested_table():

    document = extract(
        "<table>"
        "<tr><td>Outer content"
        "<table>"
        "<tr><td>Inner content</td></tr>"
        "</table>"
        "</td></tr>"
        "</table>"
    )

    assert "HTML_NESTED_TABLE" in (
        warning_codes(document)
    )

    assert not document.ready_for_analysis


def test_implicit_table_row():

    document = extract(
        "<table><td>Refund</td></table>"
    )

    assert "HTML_IMPLICIT_TABLE_ROW" in (
        warning_codes(document)
    )

    assert not document.ready_for_analysis


# ============================================================
# ACTIVE CONTENT HANDLING
# ============================================================

@pytest.mark.parametrize(
    "tag",
    [
        "script",
        "iframe",
        "object",
    ],
)
def test_active_content_exclusion(tag):

    document = extract(
        "<p>Visible refund</p>"
        f"<{tag}>EXCLUDED_CONTENT</{tag}>"
    )

    assert "EXCLUDED_CONTENT" not in (
        document.extracted_text
    )

    assert "HTML_ACTIVE_CONTENT" in (
        warning_codes(document)
    )

    assert not document.ready_for_analysis


def test_void_embed_does_not_hide_following_text():

    document = extract(
        "<embed src='receipt.pdf'>"
        "<p>Visible refund details</p>"
    )

    assert "Visible refund details" in (
        document.extracted_text
    )

    assert "HTML_ACTIVE_CONTENT" in (
        warning_codes(document)
    )


@pytest.mark.parametrize(
    "attribute",
    [
        "onclick",
        "onload",
        "onerror",
        "onmouseover",
        "onfocus",
        "onsubmit",
    ],
)
def test_event_handler_detection(attribute):

    document = extract(
        f'<p {attribute}="sample()">Refund</p>'
    )

    assert "HTML_ACTIVE_CONTENT" in (
        warning_codes(document)
    )

    assert not document.ready_for_analysis


@pytest.mark.parametrize(
    "uri",
    [
        "javascript:sample()",
        "JAVASCRIPT:sample()",
        "java&#x09;script:sample()",
        "&#106;avascript:sample()",
        "vbscript:sample()",
    ],
)
def test_active_resource_uri(uri):

    with pytest.raises(HTMLURISecurityError):

        extract(
            f'<a href="{uri}">Refund details</a>'
        )

    with pytest.raises(HTMLURISecurityError):

        extract_html_evidence(
            "sample.html",
            f'<a href="{uri}">Refund details</a>'.encode("utf-8"),
        )


@pytest.mark.parametrize(
    "uri",
    [
        "https://example.com/receipt",
        "http://example.com/receipt",
        "/receipt.html",
        "receipt.html",
        "mailto:support@example.com",
    ],
)
def test_linked_resource_warning(uri):

    document = extract(
        f'<a href="{uri}">View receipt</a>'
    )

    assert "HTML_RESOURCES_NOT_LOADED" in (
        warning_codes(document)
    )

    assert "View receipt" in document.extracted_text


def test_ordinary_link_remains_analyzable():

    document = extract(
        '<a href="https://example.com">'
        "View refund"
        "</a>"
    )

    assert document.ready_for_analysis


def test_meta_refresh():

    document = extract(
        '<meta http-equiv="refresh" '
        'content="0;url=https://example.com">'
        "<p>Refund pending</p>"
    )

    assert "HTML_REDIRECT_IGNORED" in (
        warning_codes(document)
    )

    assert not document.ready_for_analysis


def test_form_content():

    document = extract(
        "<form>"
        "<p>Refund request</p>"
        "</form>"
    )

    assert "HTML_ACTIVE_CONTENT" in (
        warning_codes(document)
    )

    assert not document.ready_for_analysis


# ============================================================
# HIDDEN CONTENT AND CSS
# ============================================================

@pytest.mark.parametrize(
    "attribute",
    [
        "hidden",
        'hidden="hidden"',
        'hidden=""',
        'aria-hidden="true"',
        'aria-hidden="TRUE"',
        'style="display:none"',
        'style="display: none"',
        'style="DISPLAY:NONE"',
        'style="visibility:hidden"',
        'style="visibility:collapse"',
        'style="display:none!important"',
        'style="color:red; display:none;"',
    ],
)
def test_hidden_content(attribute):

    document = extract(
        "<p>Visible refund</p>"
        f"<div {attribute}>HIDDEN_AMOUNT</div>"
    )

    assert "HIDDEN_AMOUNT" not in (
        document.extracted_text
    )

    assert "HTML_HIDDEN_CONTENT" in (
        warning_codes(document)
    )

    assert not document.ready_for_analysis


def test_nested_hidden_content():

    document = extract(
        "<div hidden>"
        "<section>"
        "<p>HIDDEN_AMOUNT</p>"
        "</section>"
        "</div>"
        "<p>Visible refund</p>"
    )

    assert "HIDDEN_AMOUNT" not in (
        document.extracted_text
    )

    assert "Visible refund" in (
        document.extracted_text
    )


def test_aria_hidden_false():

    document = extract(
        '<p aria-hidden="false">Refund</p>'
    )

    assert "Refund" in document.extracted_text

    assert "HTML_HIDDEN_CONTENT" not in (
        warning_codes(document)
    )


def test_css_class_warning():

    document = extract(
        '<p class="receipt">Refund pending</p>'
    )

    assert "HTML_CSS_NOT_EVALUATED" in (
        warning_codes(document)
    )

    assert not document.ready_for_analysis


def test_inline_css_warning():

    document = extract(
        '<p style="color:blue">Refund pending</p>'
    )

    assert "HTML_CSS_NOT_EVALUATED" in (
        warning_codes(document)
    )


def test_stylesheet_warning():

    document = extract(
        '<link rel="stylesheet" href="style.css">'
        "<p>Refund pending</p>"
    )

    assert "HTML_CSS_NOT_EVALUATED" in (
        warning_codes(document)
    )

    assert not document.ready_for_analysis


def test_style_content_excluded():

    document = extract(
        "<style>.sample {color:red;}</style>"
        "<p>Refund pending</p>"
    )

    assert ".sample" not in document.extracted_text

    assert "Refund pending" in document.extracted_text


# ============================================================
# IMAGES AND COMPLEX CONTENT
# ============================================================

def test_image_warning():

    document = extract(
        "<p>Refund receipt</p>"
        '<img src="receipt.png">'
    )

    assert "HTML_IMAGE_NOT_EXTRACTED" in (
        warning_codes(document)
    )

    assert document.status == DocumentStatus.PARTIAL


def test_image_alt_text():

    document = extract(
        "<p>Refund receipt</p>"
        '<img src="receipt.png" alt="Payment receipt">'
    )

    assert "Payment receipt" in (
        document.extracted_text
    )


def test_image_metadata():

    document = extract(
        "<p>Refund receipt</p>"
        '<img src="receipt.png">'
    )

    assert "HTML images" in (
        document.metadata.unreadable_sections
    )


@pytest.mark.parametrize(
    "html",
    [
        "<input value='Refund'>",
        "<select><option>Refund</option></select>",
        "<textarea>Refund</textarea>",
        "<video></video>",
        "<audio></audio>",
        "<picture></picture>",
    ],
)
def test_complex_content(html):

    document = extract(
        "<p>Visible receipt</p>" + html
    )

    assert "HTML_COMPLEX_CONTENT" in (
        warning_codes(document)
    )

    assert not document.ready_for_analysis


@pytest.mark.parametrize(
    "tag",
    [
        "template",
        "svg",
        "canvas",
        "noscript",
    ],
)
def test_non_text_content_exclusion(tag):

    document = extract(
        "<p>Visible refund</p>"
        f"<{tag}>EXCLUDED_CONTENT</{tag}>"
    )

    assert "EXCLUDED_CONTENT" not in (
        document.extracted_text
    )

    assert "HTML_NON_TEXT_CONTENT" in (
        warning_codes(document)
    )


# ============================================================
# MALFORMED HTML HANDLING
# ============================================================

def test_unclosed_element():

    document = extract(
        "<p>Refund pending"
    )

    assert "HTML_UNCLOSED_ELEMENTS" in (
        warning_codes(document)
    )

    assert not document.ready_for_analysis


def test_unmatched_closing_tag():

    document = extract(
        "<p>Refund pending</p></section>"
    )

    assert "HTML_UNMATCHED_END_TAG" in (
        warning_codes(document)
    )

    assert not document.ready_for_analysis


def test_implicit_element_closure():

    document = extract(
        "<div><p>Refund pending</div>"
    )

    assert "HTML_IMPLICIT_TAG_CLOSURE" in (
        warning_codes(document)
    )

    assert not document.ready_for_analysis


def test_unclosed_table():

    document = extract(
        "<table><tr><td>Refund</td></tr>"
    )

    assert "HTML_UNCLOSED_TABLE" in (
        warning_codes(document)
    )

    assert not document.ready_for_analysis


def test_valid_doctype():

    document = extract(
        "<!DOCTYPE html>"
        "<p>Refund pending</p>"
    )

    assert document.ready_for_analysis


# ============================================================
# RESOURCE LIMITS
# ============================================================

def test_tag_limit(monkeypatch):

    monkeypatch.setattr(
        engine,
        "MAX_HTML_TAGS",
        2,
    )

    document = extract(
        "<p>First</p><p>Second</p>"
    )

    assert document.status == DocumentStatus.FAILED

    assert document.failure.error_code == (
        "HTML_RESOURCE_LIMIT_EXCEEDED"
    )


def test_depth_limit(monkeypatch):

    monkeypatch.setattr(
        engine,
        "MAX_HTML_DEPTH",
        2,
    )

    document = extract(
        "<div><div><p>Refund</p></div></div>"
    )

    assert document.status == DocumentStatus.FAILED

    assert not document.ready_for_analysis


def test_character_limit(monkeypatch):

    monkeypatch.setattr(
        engine,
        "MAX_EXTRACTED_CHARACTERS",
        10,
    )

    document = extract(
        "<p>Refund pending for order 123</p>"
    )

    assert document.truncated

    assert len(document.extracted_text) <= 10

    assert not document.ready_for_analysis


def test_content_block_limit(monkeypatch):

    monkeypatch.setattr(
        engine,
        "MAX_CONTENT_BLOCKS",
        2,
    )

    document = extract(
        "<p>First</p>"
        "<p>Second</p>"
        "<p>Third</p>"
    )

    assert len(document.content_blocks) <= 2

    assert document.truncated

    assert not document.ready_for_analysis


def test_table_count_limit(monkeypatch):

    monkeypatch.setattr(
        engine,
        "MAX_TABLES",
        1,
    )

    document = extract(
        create_table([["First"]])
        + create_table([["Second"]])
    )

    assert len(document.tables) <= 1

    assert document.truncated

    assert not document.ready_for_analysis


def test_table_row_limit(monkeypatch):

    monkeypatch.setattr(
        engine,
        "MAX_TABLE_ROWS",
        2,
    )

    document = extract(
        create_table([
            ["First"],
            ["Second"],
            ["Third"],
        ])
    )

    assert len(document.tables[0].rows) <= 2

    assert document.truncated

    assert not document.ready_for_analysis


def test_table_column_limit(monkeypatch):

    monkeypatch.setattr(
        engine,
        "MAX_TABLE_COLUMNS",
        2,
    )

    document = extract(
        create_table([
            ["A", "B", "C"],
        ])
    )

    assert len(document.tables[0].rows[0]) <= 2

    assert document.truncated

    assert not document.ready_for_analysis


def test_table_cell_character_limit(monkeypatch):

    monkeypatch.setattr(
        engine,
        "MAX_CELL_CHARACTERS",
        5,
    )

    document = extract(
        create_table([
            ["1234567890"],
        ])
    )

    assert document.tables[0].rows[0][0] == "12345"

    assert document.truncated

    assert not document.ready_for_analysis


def test_table_caption_limit():

    caption = "A" * 300

    document = extract(
        "<table>"
        f"<caption>{caption}</caption>"
        "<tr><td>Refund</td></tr>"
        "</table>"
    )

    assert len(document.tables[0].title) <= 255

    assert document.truncated

    assert not document.ready_for_analysis


def test_warning_limit(monkeypatch):

    monkeypatch.setattr(
        engine,
        "MAX_WARNINGS",
        1,
    )

    document = extract(
        "<p>Refund pending</p>"
        "<script>Ignored</script>"
        "<div hidden>Hidden</div>"
        '<img src="receipt.png">'
    )

    assert len(document.warnings) <= 1

    assert not document.ready_for_analysis


def test_warning_deduplication():

    document = extract(
        "<p>Refund pending</p>"
        "<script>First</script>"
        "<script>Second</script>"
    )

    codes = [
        warning.code
        for warning in document.warnings
    ]

    assert codes.count("HTML_ACTIVE_CONTENT") == 1


# ============================================================
# EMPTY AND INVALID DOCUMENTS
# ============================================================

@pytest.mark.parametrize(
    "html",
    [
        "<html><body></body></html>",
        "<p></p>",
        "<div>   </div>",
        "<!-- Comment only -->",
        "<head><title>Title only</title></head>",
        "<script>sample()</script>",
        "<table></table>",
        "<div hidden>Hidden only</div>",
    ],
)
def test_no_readable_content(html):

    document = extract(html)

    assert document.status == DocumentStatus.FAILED

    assert document.failure.error_code == (
        "NO_READABLE_HTML_CONTENT"
    )

    assert not document.ready_for_analysis


def test_empty_file():

    with pytest.raises(DocumentValidationError):

        extract_html_document(
            "empty.html",
            b"",
        )


def test_wrong_document_format():

    with pytest.raises(UnsupportedDocumentError):

        extract_html_document(
            "receipt.txt",
            b"Refund pending",
        )


def test_unsupported_extension():

    with pytest.raises(DocumentValidationError):

        extract_html_document(
            "receipt.exe",
            b"<p>Refund</p>",
        )


def test_invalid_utf8():

    with pytest.raises(DocumentValidationError):

        extract_html_document(
            "invalid.html",
            b"<p>\xff\xfe</p>",
        )


# ============================================================
# DOCUMENT METADATA AND INTEGRITY
# ============================================================

def test_sha256_fingerprint(sample_bytes):

    document = extract_html_document(
        "sample.html",
        sample_bytes,
    )

    assert document.file_hash == (
        hashlib.sha256(sample_bytes).hexdigest()
    )


def test_file_size(sample_bytes):

    document = extract_html_document(
        "sample.html",
        sample_bytes,
    )

    assert document.file_size_bytes == len(sample_bytes)


def test_document_format(sample_html):

    document = extract(sample_html)

    assert document.document_format == DocumentFormat.HTML


def test_metadata_document_type(sample_html):

    document = extract(sample_html)

    assert document.metadata.document_type == "html"


def test_metadata_extraction_method(sample_html):

    document = extract(sample_html)

    assert document.metadata.extraction_method == (
        ExtractionMethod.DOCUMENT_PARSER
    )


def test_metadata_extraction_complete(sample_html):

    document = extract(sample_html)

    assert document.metadata.extraction_complete is True


def test_partial_metadata():

    document = extract(
        "<p>Refund</p><script>Ignored</script>"
    )

    assert document.metadata.extraction_complete is False


def test_metadata_original_filename():

    document = extract(
        "<p>Refund pending</p>",
        "refund.html",
    )

    assert document.metadata.original_filename == (
        "refund.html"
    )


def test_metadata_fingerprint(sample_html):

    document = extract(sample_html)

    assert document.metadata.file_hash == document.file_hash


def test_metadata_mime_type(sample_html):

    document = extract(sample_html)

    assert document.metadata.mime_type == "text/html"


def test_source_tracking(sample_html):

    document = extract(sample_html)

    for index, block in enumerate(
        document.content_blocks,
        start=1,
    ):

        assert block.source.source_path == (
            f"html/blocks/{index}"
        )

        assert block.source.paragraph_number == index


def test_authenticity_uncertainty(sample_html):

    document = extract(sample_html)

    assert any(
        "authenticity" in uncertainty.lower()
        for uncertainty in document.uncertainties
    )


def test_static_processing_uncertainty(sample_html):

    document = extract(sample_html)

    assert any(
        "static source" in uncertainty.lower()
        for uncertainty in document.uncertainties
    )


def test_processing_time(sample_html):

    document = extract(sample_html)

    assert document.processing_time_seconds >= 0


def test_no_ocr_requirement(sample_html):

    document = extract(sample_html)

    assert document.requires_ocr is False


def test_document_serialization(sample_html):

    document = extract(sample_html)

    serialized = document.model_dump(
        mode="json"
    )

    assert serialized["filename"] == "sample.html"

    assert serialized["extracted_text"]


def test_document_summary(sample_html):

    document = extract(sample_html)

    summary = document.get_summary()

    assert summary["ready_for_analysis"] is True

    assert summary["warnings"] == 1

    assert warning_codes(document) == {
        "HTML_AUTHENTICITY_NOT_VERIFIED",
    }

    assert summary["character_count"] > 0


# ============================================================
# EVIDENCE CONVERSION
# ============================================================

def test_evidence_conversion(sample_bytes):

    evidence = extract_html_evidence(
        "receipt.html",
        sample_bytes,
    )

    assert "USD 150.50" in evidence.extracted_text


def test_default_evidence_type(sample_bytes):

    evidence = extract_html_evidence(
        "receipt.html",
        sample_bytes,
    )

    assert evidence.evidence_type == EvidenceType.OTHER


@pytest.mark.parametrize(
    "evidence_type",
    [
        EvidenceType.RECEIPT,
        EvidenceType.INVOICE,
        EvidenceType.POLICY_DOCUMENT,
        EvidenceType.PAYMENT_CONFIRMATION,
        EvidenceType.REFUND_CONFIRMATION,
        EvidenceType.OTHER,
    ],
)
def test_custom_evidence_type(
    sample_bytes,
    evidence_type,
):

    evidence = extract_html_evidence(
        "receipt.html",
        sample_bytes,
        evidence_type=evidence_type,
    )

    assert evidence.evidence_type == evidence_type


def test_evidence_remains_unverified(sample_bytes):

    evidence = extract_html_evidence(
        "receipt.html",
        sample_bytes,
    )

    assert evidence.verified is False


def test_evidence_confidence(sample_bytes):

    evidence = extract_html_evidence(
        "receipt.html",
        sample_bytes,
    )

    assert evidence.confidence == 0


def test_evidence_fingerprint(sample_bytes):

    evidence = extract_html_evidence(
        "receipt.html",
        sample_bytes,
    )

    assert evidence.metadata.file_hash == (
        hashlib.sha256(sample_bytes).hexdigest()
    )


def test_evidence_source_name(sample_bytes):

    evidence = extract_html_evidence(
        "receipt.html",
        sample_bytes,
    )

    assert evidence.source_name == "receipt.html"


@pytest.mark.parametrize(
    "html",
    [
        "<p>Refund</p><script>Ignored</script>",
        "<p>Refund</p><div hidden>Hidden</div>",
        "<p>Refund</p><img src='receipt.png'>",
        "<p>Refund",
        "<p></p>",
        "<p class='receipt'>Refund</p>",
        "<p onclick='sample()'>Refund</p>",
        "<table><tr><td colspan='2'>Refund</td></tr></table>",
    ],
)
def test_incomplete_evidence_blocked(html):

    with pytest.raises(HTMLContentError):

        extract_html_evidence(
            "receipt.html",
            html.encode("utf-8"),
        )


def test_truncated_evidence_blocked(monkeypatch):

    monkeypatch.setattr(
        engine,
        "MAX_EXTRACTED_CHARACTERS",
        5,
    )

    with pytest.raises(HTMLContentError):

        extract_html_evidence(
            "receipt.html",
            b"<p>Refund pending</p>",
        )


def test_evidence_serialization(sample_bytes):

    evidence = extract_html_evidence(
        "receipt.html",
        sample_bytes,
    )

    serialized = evidence.model_dump(
        mode="json"
    )

    assert serialized["verified"] is False

    assert serialized["extracted_text"]


# ============================================================
# FINAL INTEGRATION REPORT
# ============================================================

def test_html_extraction_integration_report():

    html = """
    <!DOCTYPE html>
    <html>
        <body>
            <h1>International Refund Statement</h1>
            <p>Reference: 00012345</p>
            <p>Refund pending</p>

            <table>
                <caption>Transactions</caption>

                <tr>
                    <th>Reference</th>
                    <th>Currency</th>
                    <th>Amount</th>
                </tr>

                <tr>
                    <td>000001</td>
                    <td>USD</td>
                    <td>150.50</td>
                </tr>

                <tr>
                    <td>000002</td>
                    <td>JPY</td>
                    <td>15000</td>
                </tr>

                <tr>
                    <td>000003</td>
                    <td>KWD</td>
                    <td>12.345</td>
                </tr>
            </table>

            <p>返金待ち</p>
            <p>பணம் திரும்பவில்லை</p>
            <p>استرداد معلق</p>
        </body>
    </html>
    """

    raw = html.encode("utf-8")

    document = extract_html_document(
        "international.html",
        raw,
    )

    evidence = extract_html_evidence(
        "international.html",
        raw,
    )

    assert document.ready_for_analysis

    assert len(document.tables) == 1

    assert len(document.tables[0].rows) == 3

    assert "00012345" in document.extracted_text

    assert "150.50" in document.extracted_text

    assert "15000" in document.extracted_text

    assert "12.345" in document.extracted_text

    assert "返金待ち" in document.extracted_text

    assert evidence.verified is False

    assert evidence.metadata.file_hash == (
        document.file_hash
    )

    print("\n" + "=" * 65)
    print("RETRIVO | HTML EXTRACTION INTEGRATION REPORT")
    print("=" * 65)

    print("HTML extraction: PASSED")
    print("International currencies: PASSED")
    print("Multilingual content: PASSED")
    print("Structured tables: PASSED")
    print("Reference preservation: PASSED")
    print("Financial precision: PASSED")
    print("SHA-256 integrity: PASSED")
    print("Evidence conversion: PASSED")
    print("Automatic evidence verification: DISABLED")
    print("AI API calls: 0")
    print("Additional cost: INR 0")

    print("=" * 65)
