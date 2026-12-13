from __future__ import annotations

import hashlib

from dataclasses import replace
from unittest.mock import patch

import pytest

import backend.services.html_security as security
import backend.services.html_extractor as extractor

from backend.services.html_security import (
    HTMLSecurityValidator,
    HTMLSecurityError,
    HTMLResourceLimitError,
    HTMLStructureError,
    HTMLAttributeSecurityError,
    HTMLURISecurityError,
    HTMLEmbeddedContentError,
    validate_html_security,
    normalize_security_value,
    normalize_security_uri,
    get_uri_scheme,
    is_unsafe_uri,
    is_embedded_uri,
)

from backend.services.html_extractor import (
    HTMLContentError,
    extract_html_document,
    extract_html_evidence,
)

from backend.services.document_validator import (
    DocumentValidationError,
    UnsupportedDocumentError,
)

from backend.models.document import (
    DocumentStatus,
    DocumentFormat,
)


# ============================================================
# TEST HELPERS
# ============================================================

def validate(html, filename="sample.html", encoding="utf-8"):

    return validate_html_security(
        filename,
        html.encode(encoding),
    )


def extract(html, filename="sample.html"):

    return extract_html_document(
        filename,
        html.encode("utf-8"),
    )


def warning_codes(report):

    return {
        warning.code
        for warning in report.warnings
    }


def make_table(rows=1, columns=1, value="Refund"):

    return (
        "<table>"
        + "".join(
            "<tr>"
            + "".join(
                f"<td>{value}</td>"
                for _ in range(columns)
            )
            + "</tr>"
            for _ in range(rows)
        )
        + "</table>"
    )


@pytest.fixture
def sample_html():

    return (
        "<!DOCTYPE html>"
        "<html>"
        "<body>"
        "<h1>Refund Confirmation</h1>"
        "<p>Reference: 00012345</p>"
        "<p>Amount: USD 150.50</p>"
        "</body>"
        "</html>"
    )


@pytest.fixture
def sample_bytes(sample_html):

    return sample_html.encode("utf-8")


@pytest.fixture
def sample_report(sample_bytes):

    return validate_html_security(
        "sample.html",
        sample_bytes,
    )


# ============================================================
# BASIC DOCUMENT SECURITY
# ============================================================

def test_standard_html(sample_html):

    report = validate(sample_html)

    assert report.security_passed is True


def test_independent_validator(sample_bytes):

    validator = HTMLSecurityValidator()

    report = validator.validate(
        "sample.html",
        sample_bytes,
    )

    assert report.security_passed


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

    report = validate(
        "<p>Refund pending</p>",
        filename,
    )

    assert report.security_passed


def test_filename_preservation():

    report = validate(
        "<p>Refund</p>",
        "refund-confirmation.html",
    )

    assert report.filename == "refund-confirmation.html"


def test_file_fingerprint(sample_bytes):

    report = validate_html_security(
        "sample.html",
        sample_bytes,
    )

    assert report.file_hash == (
        hashlib.sha256(sample_bytes).hexdigest()
    )


def test_file_size(sample_bytes):

    report = validate_html_security(
        "sample.html",
        sample_bytes,
    )

    assert report.file_size_bytes == len(sample_bytes)


def test_clean_document_warning(sample_report):

    assert warning_codes(sample_report) == {
        "HTML_AUTHENTICITY_NOT_VERIFIED",
    }


def test_clean_document_flags(sample_report):

    assert not sample_report.active_content_detected

    assert not sample_report.external_resources_detected

    assert not sample_report.hidden_content_detected

    assert not sample_report.embedded_content_detected

    assert not sample_report.css_detected


def test_report_tag_count():

    report = validate(
        "<div><p>Refund</p></div>"
    )

    assert report.total_tags == 4


def test_report_depth():

    report = validate(
        "<div><section><p>Refund</p></section></div>"
    )

    assert report.maximum_depth == 3


def test_report_attribute_count():

    report = validate(
        '<p id="refund" title="Receipt">Refund</p>'
    )

    assert report.total_attributes == 2


def test_report_text_count():

    report = validate(
        "<p>Refund</p>"
    )

    assert report.total_text_characters == 6


def test_report_comment_count():

    report = validate(
        "<!-- Refund --><p>Receipt</p>"
    )

    assert report.total_comment_characters > 0


# ============================================================
# INTERNATIONAL DOCUMENTS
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
def test_international_languages(text):

    report = validate(
        f"<p>{text}</p>"
    )

    assert report.security_passed

    document = extract(
        f"<p>{text}</p>"
    )

    assert text in document.extracted_text

    assert document.ready_for_analysis


@pytest.mark.parametrize(
    "encoding",
    [
        "utf-8",
        "utf-8-sig",
        "utf-16",
        "utf-32",
    ],
)
def test_international_encodings(encoding):

    report = validate(
        "<p>返金待ち</p>",
        encoding=encoding,
    )

    assert report.security_passed

    assert report.detected_encoding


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
def test_international_currency_documents(amount):

    html = f"<p>Refund amount: {amount}</p>"

    report = validate(html)

    document = extract(html)

    assert report.security_passed

    assert amount in document.extracted_text

    assert document.ready_for_analysis


# ============================================================
# SECURITY VALUE NORMALIZATION
# ============================================================

@pytest.mark.parametrize(
    "original,expected",
    [
        ("JAVASCRIPT", "javascript"),
        (" Java Script ", "javascript"),
        ("java\tscript", "javascript"),
        ("java\nscript", "javascript"),
        ("java\rscript", "javascript"),
        ("java\u200bscript", "javascript"),
        ("java\u200dscript", "javascript"),
        ("ｊａｖａｓｃｒｉｐｔ", "javascript"),
        (" HTTPS ", "https"),
        ("REFUND", "refund"),
    ],
)
def test_security_value_normalization(
    original,
    expected,
):

    assert normalize_security_value(
        original
    ) == expected


@pytest.mark.parametrize(
    "original,expected",
    [
        ("JAVASCRIPT:sample()", "javascript:sample()"),
        ("java\tscript:sample()", "javascript:sample()"),
        ("java\u200bscript:sample()", "javascript:sample()"),
        ("%6Aavascript:sample()", "javascript:sample()"),
        ("%256Aavascript:sample()", "javascript:sample()"),
        ("%25256Aavascript:sample()", "javascript:sample()"),
        (" HTTPS://EXAMPLE.COM ", "https://example.com"),
    ],
)
def test_uri_normalization(original, expected):

    assert normalize_security_uri(
        original
    ) == expected


@pytest.mark.parametrize(
    "uri,expected",
    [
        ("https://example.com", "https"),
        ("http://example.com", "http"),
        ("mailto:support@example.com", "mailto"),
        ("javascript:sample()", "javascript"),
        ("file:///receipt.txt", "file"),
        ("data:text/plain,Refund", "data"),
        ("blob:https://example.com/123", "blob"),
    ],
)
def test_uri_scheme_detection(uri, expected):

    assert get_uri_scheme(uri) == expected


@pytest.mark.parametrize(
    "uri",
    [
        "javascript:sample()",
        "vbscript:sample()",
        "file:///receipt.txt",
        "filesystem:https://example.com/receipt",
        "data:text/plain,Refund",
        "blob:https://example.com/123",
    ],
)
def test_unsafe_uri_detection(uri):

    assert is_unsafe_uri(uri)


@pytest.mark.parametrize(
    "uri",
    [
        "https://example.com",
        "http://example.com",
        "mailto:support@example.com",
        "/receipt.html",
        "receipt.html",
        "#refund",
    ],
)
def test_safe_uri_detection(uri):

    assert not is_unsafe_uri(uri)


@pytest.mark.parametrize(
    "uri",
    [
        "data:text/plain,Refund",
        "DATA:text/plain,Refund",
        "blob:https://example.com/123",
        "BLOB:https://example.com/123",
    ],
)
def test_embedded_uri_detection(uri):

    assert is_embedded_uri(uri)


# ============================================================
# DUPLICATE ATTRIBUTE PROTECTION
# ============================================================

@pytest.mark.parametrize(
    "html",
    [
        '<p id="a" id="b">Refund</p>',
        '<p ID="a" id="b">Refund</p>',
        '<a href="a" href="b">Refund</a>',
        '<img src="a.png" src="b.png">',
        '<p class="a" class="b">Refund</p>',
        '<p style="color:red" style="color:blue">Refund</p>',
        '<div hidden hidden>Refund</div>',
        '<p title="a" TITLE="b">Refund</p>',
    ],
)
def test_duplicate_attributes_rejected(html):

    with pytest.raises(HTMLAttributeSecurityError):

        validate(html)


def test_distinct_attributes_allowed():

    report = validate(
        '<p id="refund" title="Receipt">Refund</p>'
    )

    assert report.security_passed


# ============================================================
# UNSAFE URI PROTECTION
# ============================================================

@pytest.mark.parametrize(
    "uri",
    [
        "javascript:sample()",
        "JAVASCRIPT:sample()",
        "JavaScript:sample()",
        "java&#x09;script:sample()",
        "java&#x0A;script:sample()",
        "java&#x0D;script:sample()",
        "&#106;avascript:sample()",
        "&#x6A;avascript:sample()",
        "java\u200bscript:sample()",
        "java\u200dscript:sample()",
        "ｊａｖａｓｃｒｉｐｔ:sample()",
        "%6Aavascript:sample()",
        "%256Aavascript:sample()",
        "%25256Aavascript:sample()",
        "vbscript:sample()",
        "VBSCRIPT:sample()",
        "file:///receipt.txt",
        "FILE:///receipt.txt",
        "filesystem:https://example.com/receipt",
    ],
)
def test_unsafe_resource_uris(uri):

    with pytest.raises(HTMLURISecurityError):

        validate(
            f'<a href="{uri}">Refund</a>'
        )


@pytest.mark.parametrize(
    "attribute",
    [
        "href",
        "src",
        "action",
        "formaction",
        "background",
        "poster",
        "data",
        "cite",
        "longdesc",
        "manifest",
        "xlink:href",
        "codebase",
    ],
)
def test_unsafe_resource_attributes(attribute):

    with pytest.raises(HTMLURISecurityError):

        validate(
            f'<div {attribute}="javascript:sample()">'
            "Refund"
            "</div>"
        )


@pytest.mark.parametrize(
    "html",
    [
        '<img srcset="javascript:sample() 1x">',
        '<img srcset="safe.png 1x, file:///receipt 2x">',
        '<a ping="https://example.com file:///receipt">Refund</a>',
        '<object archive="safe.jar file:///receipt"></object>',
    ],
)
def test_multiple_resource_uri_rejection(html):

    with pytest.raises(HTMLURISecurityError):

        validate(html)


# ============================================================
# EMBEDDED CONTENT PROTECTION
# ============================================================

@pytest.mark.parametrize(
    "html",
    [
        '<img src="data:image/png;base64,AAAA">',
        '<img src="DATA:image/png;base64,AAAA">',
        '<a href="data:text/plain,Refund">Refund</a>',
        '<img src="blob:https://example.com/123">',
        '<iframe srcdoc="Refund"></iframe>',
        '<iframe SRCDOC="Refund"></iframe>',
        '<iframe srcdoc=""></iframe>',
        '<img srcset="data:image/png;base64,AAAA 1x">',
        '<img srcset="blob:https://example.com/123 1x">',
        '<object data="data:text/plain,Refund"></object>',
    ],
)
def test_embedded_content_rejected(html):

    with pytest.raises(HTMLEmbeddedContentError):

        validate(html)


# ============================================================
# ACTIVE CONTENT DETECTION
# ============================================================

@pytest.mark.parametrize(
    "tag",
    [
        "script",
        "iframe",
        "object",
        "form",
        "applet",
    ],
)
def test_active_tags(tag):

    report = validate(
        "<p>Refund</p>"
        f"<{tag}>Ignored</{tag}>"
    )

    assert report.active_content_detected

    assert "HTML_ACTIVE_CONTENT" in (
        warning_codes(report)
    )


def test_active_void_embed():

    report = validate(
        '<embed src="receipt.pdf">'
        "<p>Refund</p>"
    )

    assert report.active_content_detected


@pytest.mark.parametrize(
    "attribute",
    [
        "onclick",
        "onload",
        "onerror",
        "onmouseover",
        "onfocus",
        "onsubmit",
        "onchange",
        "oninput",
        "onkeydown",
        "onpointerdown",
        "ONCLICK",
    ],
)
def test_event_handler_detection(attribute):

    report = validate(
        f'<p {attribute}="sample()">Refund</p>'
    )

    assert report.active_content_detected

    assert "HTML_ACTIVE_CONTENT" in (
        warning_codes(report)
    )


def test_meta_refresh_detection():

    report = validate(
        '<meta http-equiv="refresh" '
        'content="0;url=https://example.com">'
        "<p>Refund</p>"
    )

    assert report.active_content_detected

    assert "HTML_REDIRECT_IGNORED" in (
        warning_codes(report)
    )


def test_escaped_script_is_not_active():

    report = validate(
        "<p>&lt;script&gt;sample&lt;/script&gt;</p>"
    )

    assert not report.active_content_detected


def test_comment_script_is_not_active():

    report = validate(
        "<!-- <script>sample()</script> -->"
        "<p>Refund</p>"
    )

    assert not report.active_content_detected


# ============================================================
# HIDDEN CONTENT PROTECTION
# ============================================================

@pytest.mark.parametrize(
    "attribute",
    [
        "hidden",
        'hidden=""',
        'hidden="hidden"',
        'aria-hidden="true"',
        'aria-hidden="TRUE"',
        'aria-hidden=" true "',
        'style="display:none"',
        'style="display: none"',
        'style="DISPLAY:NONE"',
        'style="visibility:hidden"',
        'style="visibility:collapse"',
        'style="opacity:0"',
        'style="content-visibility:hidden"',
        'style="color:red; display:none;"',
        'style="display:/**/none"',
    ],
)
def test_hidden_content_detection(attribute):

    report = validate(
        "<p>Visible refund</p>"
        f"<div {attribute}>Hidden amount</div>"
    )

    assert report.hidden_content_detected

    assert "HTML_HIDDEN_CONTENT" in (
        warning_codes(report)
    )


@pytest.mark.parametrize(
    "attribute",
    [
        'aria-hidden="false"',
        'style="display:block"',
        'style="visibility:visible"',
        'style="opacity:1"',
        'style="color:blue"',
    ],
)
def test_nonhidden_content(attribute):

    report = validate(
        f"<p {attribute}>Refund</p>"
    )

    assert not report.hidden_content_detected


# ============================================================
# EXTERNAL RESOURCE DETECTION
# ============================================================

@pytest.mark.parametrize(
    "uri",
    [
        "https://example.com/receipt",
        "http://example.com/receipt",
        "/receipt.html",
        "receipt.html",
        "mailto:support@example.com",
        "//example.com/receipt",
        "#refund",
    ],
)
def test_external_resource_detection(uri):

    report = validate(
        f'<a href="{uri}">Refund</a>'
    )

    assert report.external_resources_detected

    assert "HTML_RESOURCES_NOT_LOADED" in (
        warning_codes(report)
    )


def test_external_image_detection():

    report = validate(
        '<img src="receipt.png" alt="Receipt">'
    )

    assert report.external_resources_detected

    assert "HTML_IMAGE_NOT_EXTRACTED" in (
        warning_codes(report)
    )


def test_base_uri_warning():

    report = validate(
        '<base href="https://example.com/">'
        "<p>Refund</p>"
    )

    assert "HTML_BASE_URI_IGNORED" in (
        warning_codes(report)
    )


def test_blank_resource_uri():

    report = validate(
        '<a href="">Refund</a>'
    )

    assert report.security_passed


# ============================================================
# CSS SECURITY
# ============================================================

@pytest.mark.parametrize(
    "html",
    [
        '<p class="receipt">Refund</p>',
        '<p style="color:red">Refund</p>',
        '<style>p {color:red;}</style><p>Refund</p>',
        '<link rel="stylesheet" href="style.css">',
    ],
)
def test_css_detection(html):

    report = validate(html)

    assert report.css_detected

    assert "HTML_CSS_NOT_EVALUATED" in (
        warning_codes(report)
    )


@pytest.mark.parametrize(
    "style",
    [
        "width:expression(sample())",
        "background:javascript:sample()",
        "background:vbscript:sample()",
        "-moz-binding:url(sample.xml)",
        "behavior:url(sample.htc)",
    ],
)
def test_suspicious_inline_css(style):

    report = validate(
        f'<p style="{style}">Refund</p>'
    )

    assert report.active_content_detected

    assert "HTML_SUSPICIOUS_CSS" in (
        warning_codes(report)
    )


@pytest.mark.parametrize(
    "css",
    [
        "p {background:url(receipt.png);}",
        "@import url(style.css);",
    ],
)
def test_css_resource_detection(css):

    report = validate(
        f"<style>{css}</style>"
        "<p>Refund</p>"
    )

    assert report.external_resources_detected

    assert "HTML_CSS_RESOURCES_NOT_LOADED" in (
        warning_codes(report)
    )


# ============================================================
# COMPLEX HTML CONTENT
# ============================================================

@pytest.mark.parametrize(
    "tag",
    [
        "svg",
        "math",
        "canvas",
        "template",
        "noscript",
        "video",
        "audio",
        "picture",
        "textarea",
        "select",
    ],
)
def test_complex_content_detection(tag):

    report = validate(
        f"<{tag}>Refund</{tag}>"
    )

    assert "HTML_COMPLEX_CONTENT" in (
        warning_codes(report)
    )


def test_complex_input_detection():

    report = validate(
        '<input value="Refund">'
    )

    assert "HTML_COMPLEX_CONTENT" in (
        warning_codes(report)
    )


# ============================================================
# TABLE STRUCTURE SECURITY
# ============================================================

def test_basic_table_report():

    report = validate(
        make_table(rows=2, columns=3)
    )

    assert report.table_count == 1

    assert report.table_rows == 2

    assert report.table_cells == 6


def test_multiple_tables():

    report = validate(
        make_table() + make_table()
    )

    assert report.table_count == 2


def test_table_character_count():

    report = validate(
        make_table(value="Refund")
    )

    assert report.table_characters == 6


def test_nested_table_warning():

    report = validate(
        "<table><tr><td>"
        "<table><tr><td>Refund</td></tr></table>"
        "</td></tr></table>"
    )

    assert report.table_count == 2

    assert "HTML_NESTED_TABLE" in (
        warning_codes(report)
    )


@pytest.mark.parametrize(
    "attribute",
    [
        'colspan="2"',
        'colspan="3"',
        'rowspan="2"',
        'rowspan="3"',
    ],
)
def test_merged_table_cells(attribute):

    report = validate(
        f"<table><tr><td {attribute}>"
        "Refund"
        "</td></tr></table>"
    )

    assert "HTML_MERGED_TABLE_CELLS" in (
        warning_codes(report)
    )


@pytest.mark.parametrize(
    "attribute",
    [
        'colspan="0"',
        'colspan="-1"',
        'colspan="abc"',
        'colspan="1.5"',
        'colspan=""',
        'rowspan="0"',
        'rowspan="-1"',
        'rowspan="abc"',
        'rowspan="1.5"',
        'rowspan=""',
        'colspan="１２"',
    ],
)
def test_invalid_table_spans(attribute):

    with pytest.raises(HTMLSecurityError):

        validate(
            f"<table><tr><td {attribute}>"
            "Refund"
            "</td></tr></table>"
        )


@pytest.mark.parametrize(
    "attribute",
    [
        'colspan="101"',
        'rowspan="5001"',
        'colspan="999999999"',
        'rowspan="999999999"',
    ],
)
def test_excessive_table_spans(attribute):

    with pytest.raises(HTMLSecurityError):

        validate(
            f"<table><tr><td {attribute}>"
            "Refund"
            "</td></tr></table>"
        )


# ============================================================
# RESOURCE LIMIT PROTECTION
# ============================================================

@pytest.mark.parametrize(
    "limit,value,html",
    [
        (
            "MAX_HTML_TAGS",
            2,
            "<p>First</p><p>Second</p>",
        ),
        (
            "MAX_HTML_DEPTH",
            2,
            "<div><section><p>Refund</p></section></div>",
        ),
        (
            "MAX_ATTRIBUTES_PER_TAG",
            1,
            '<p id="a" title="b">Refund</p>',
        ),
        (
            "MAX_TOTAL_ATTRIBUTES",
            2,
            '<p id="a"></p><p id="b"></p><p id="c"></p>',
        ),
        (
            "MAX_ATTRIBUTE_CHARACTERS",
            5,
            '<p title="123456789">Refund</p>',
        ),
        (
            "MAX_TOTAL_ATTRIBUTE_CHARACTERS",
            10,
            '<p title="123456789"></p>'
            '<p title="123456789"></p>',
        ),
        (
            "MAX_TEXT_CHARACTERS",
            5,
            "<p>Refund pending</p>",
        ),
        (
            "MAX_COMMENT_CHARACTERS",
            5,
            "<!-- Refund pending --><p>Receipt</p>",
        ),
        (
            "MAX_TABLES",
            1,
            make_table() + make_table(),
        ),
        (
            "MAX_TOTAL_TABLE_ROWS",
            2,
            make_table(rows=3),
        ),
        (
            "MAX_TOTAL_TABLE_CELLS",
            3,
            make_table(rows=2, columns=2),
        ),
        (
            "MAX_TOTAL_TABLE_CHARACTERS",
            5,
            make_table(value="Refund pending"),
        ),
        (
            "MAX_TABLE_COLUMNS",
            2,
            make_table(columns=3),
        ),
        (
            "MAX_CELL_CHARACTERS",
            5,
            make_table(value="Refund pending"),
        ),
        (
            "MAX_SECURITY_WARNINGS",
            1,
            "<script>Ignored</script>"
            "<div hidden>Hidden</div>",
        ),
    ],
)
def test_resource_limit_protection(
    monkeypatch,
    limit,
    value,
    html,
):

    monkeypatch.setattr(
        security,
        limit,
        value,
    )

    with pytest.raises(HTMLResourceLimitError):

        validate(html)


def test_uri_length_limit(monkeypatch):

    monkeypatch.setattr(
        security,
        "MAX_URI_CHARACTERS",
        10,
    )

    with pytest.raises(HTMLSecurityError):

        validate(
            '<a href="https://example.com/receipt">'
            "Refund"
            "</a>"
        )


def test_aggregate_table_limits(monkeypatch):

    monkeypatch.setattr(
        security,
        "MAX_TOTAL_TABLE_CELLS",
        3,
    )

    with pytest.raises(HTMLResourceLimitError):

        validate(
            make_table(columns=2)
            + make_table(columns=2)
        )


def test_nested_cell_character_limit(monkeypatch):

    monkeypatch.setattr(
        security,
        "MAX_CELL_CHARACTERS",
        5,
    )

    with pytest.raises(HTMLResourceLimitError):

        validate(
            "<table><tr><td>"
            "<strong>123</strong>"
            "<em>456</em>"
            "</td></tr></table>"
        )


# ============================================================
# MALFORMED HTML SECURITY
# ============================================================

@pytest.mark.parametrize(
    "html,expected_warning",
    [
        (
            "<p>Refund",
            "HTML_UNCLOSED_ELEMENTS",
        ),
        (
            "<p>Refund</p></section>",
            "HTML_UNMATCHED_END_TAG",
        ),
        (
            "<div><p>Refund</div>",
            "HTML_IMPLICIT_TAG_CLOSURE",
        ),
        (
            "<?sample instruction?><p>Refund</p>",
            "HTML_PROCESSING_INSTRUCTION",
        ),
    ],
)
def test_malformed_html_warnings(
    html,
    expected_warning,
):

    report = validate(html)

    assert expected_warning in (
        warning_codes(report)
    )


def test_valid_doctype():

    report = validate(
        "<!DOCTYPE html><p>Refund</p>"
    )

    assert "HTML_UNRECOGNIZED_DECLARATION" not in (
        warning_codes(report)
    )


def test_void_elements_do_not_increase_depth():

    report = validate(
        "<div><br><hr><p>Refund</p></div>"
    )

    assert report.maximum_depth == 2


def test_warning_deduplication():

    report = validate(
        "<script>First</script>"
        "<script>Second</script>"
    )

    codes = [
        warning.code
        for warning in report.warnings
    ]

    assert codes.count(
        "HTML_ACTIVE_CONTENT"
    ) == 1


# ============================================================
# UNICODE SECURITY
# ============================================================

@pytest.mark.parametrize(
    "text",
    [
        "Refund\u200bPending",
        "Refund\u200dPending",
        "Refund\u202ePending",
        "Refund\u2066Pending",
    ],
)
def test_invisible_text_warning(text):

    report = validate(
        f"<p>{text}</p>"
    )

    assert "HTML_INVISIBLE_TEXT_CHARACTERS" in (
        warning_codes(report)
    )


def test_decoded_unsafe_control():

    report = validate(
        "<p>Refund&#x81;Pending</p>"
    )

    assert "HTML_UNSAFE_TEXT_CONTROLS" in (
        warning_codes(report)
    )


# ============================================================
# INVALID DOCUMENT PROTECTION
# ============================================================

def test_empty_file():

    with pytest.raises(DocumentValidationError):

        validate_html_security(
            "empty.html",
            b"",
        )


def test_invalid_utf8():

    with pytest.raises(DocumentValidationError):

        validate_html_security(
            "sample.html",
            b"<p>\xff\xfe</p>",
        )


def test_wrong_document_format():

    with pytest.raises(UnsupportedDocumentError):

        validate_html_security(
            "receipt.txt",
            b"Refund pending",
        )


def test_unsupported_extension():

    with pytest.raises(DocumentValidationError):

        validate_html_security(
            "receipt.exe",
            b"<p>Refund</p>",
        )


# ============================================================
# MANDATORY SECURITY GATE
# ============================================================

def test_security_validator_invoked(sample_bytes):

    with patch.object(
        extractor,
        "validate_html_security",
        wraps=validate_html_security,
    ) as validator:

        document = extract_html_document(
            "sample.html",
            sample_bytes,
        )

    validator.assert_called_once_with(
        "sample.html",
        sample_bytes,
    )

    assert document.ready_for_analysis


@pytest.mark.parametrize(
    "html,expected_error",
    [
        (
            '<p id="a" id="b">Refund</p>',
            HTMLAttributeSecurityError,
        ),
        (
            '<a href="javascript:sample()">Refund</a>',
            HTMLURISecurityError,
        ),
        (
            '<a href="java\u200bscript:sample()">Refund</a>',
            HTMLURISecurityError,
        ),
        (
            '<a href="file:///receipt">Refund</a>',
            HTMLURISecurityError,
        ),
        (
            '<img src="data:image/png;base64,AAAA">',
            HTMLEmbeddedContentError,
        ),
        (
            '<iframe srcdoc="Refund"></iframe>',
            HTMLEmbeddedContentError,
        ),
        (
            '<table><tr><td colspan="0">Refund</td></tr></table>',
            HTMLSecurityError,
        ),
    ],
)
def test_unsafe_documents_blocked_before_extraction(
    html,
    expected_error,
):

    with patch.object(
        extractor,
        "UniversalHTMLParser",
    ) as parser:

        with pytest.raises(expected_error):

            extract(html)

        parser.assert_not_called()


# ============================================================
# SECURITY REPORT INTEGRITY
# ============================================================

@pytest.mark.parametrize(
    "changes",
    [
        {"security_passed": False},
        {"file_hash": "invalid-fingerprint"},
        {"filename": "different.html"},
        {"file_size_bytes": 1},
        {"embedded_content_detected": True},
    ],
)
def test_invalid_security_report_rejected(
    sample_bytes,
    sample_report,
    changes,
):

    invalid_report = replace(
        sample_report,
        **changes,
    )

    with patch.object(
        extractor,
        "validate_html_security",
        return_value=invalid_report,
    ):

        with patch.object(
            extractor,
            "UniversalHTMLParser",
        ) as parser:

            with pytest.raises(HTMLSecurityError):

                extract_html_document(
                    "sample.html",
                    sample_bytes,
                )

            parser.assert_not_called()


# ============================================================
# SECURITY WARNING INTEGRATION
# ============================================================

def test_clean_document_remains_analyzable(sample_html):

    document = extract(sample_html)

    assert document.status == DocumentStatus.COMPLETED

    assert document.document_format == DocumentFormat.HTML

    assert document.ready_for_analysis


def test_authenticity_warning_propagation(sample_html):

    document = extract(sample_html)

    assert "HTML_AUTHENTICITY_NOT_VERIFIED" in (
        warning_codes(document)
    )


def test_active_content_blocks_analysis():

    document = extract(
        "<p>Refund</p>"
        "<script>Ignored</script>"
    )

    assert document.status == DocumentStatus.PARTIAL

    assert not document.ready_for_analysis

    assert "Ignored" not in document.extracted_text


def test_hidden_content_blocks_analysis():

    document = extract(
        "<p>Refund</p>"
        "<div hidden>Hidden amount</div>"
    )

    assert document.status == DocumentStatus.PARTIAL

    assert not document.ready_for_analysis

    assert "Hidden amount" not in document.extracted_text


def test_additional_css_hidden_detection():

    document = extract(
        "<p>Refund</p>"
        '<div style="opacity:0">Hidden amount</div>'
    )

    assert "HTML_HIDDEN_CONTENT" in (
        warning_codes(document)
    )

    assert not document.ready_for_analysis


def test_external_link_remains_analyzable():

    document = extract(
        '<a href="https://example.com/receipt">'
        "Refund"
        "</a>"
    )

    assert document.ready_for_analysis

    assert "HTML_RESOURCES_NOT_LOADED" in (
        warning_codes(document)
    )


def test_security_warning_source_tracking():

    document = extract(
        "<p>Refund</p>"
        "<script>Ignored</script>"
    )

    warning = next(
        item
        for item in document.warnings
        if item.code == "HTML_ACTIVE_CONTENT"
    )

    assert warning.source is not None

    assert warning.source.section_name == (
        "html_security"
    )

    assert warning.source.source_path


# ============================================================
# EVIDENCE SECURITY
# ============================================================

def test_clean_evidence_conversion(sample_bytes):

    evidence = extract_html_evidence(
        "sample.html",
        sample_bytes,
    )

    assert evidence.extracted_text

    assert evidence.verified is False

    assert evidence.confidence == 0


def test_evidence_fingerprint(sample_bytes):

    evidence = extract_html_evidence(
        "sample.html",
        sample_bytes,
    )

    assert evidence.metadata.file_hash == (
        hashlib.sha256(sample_bytes).hexdigest()
    )


def test_evidence_security_warning(sample_bytes):

    evidence = extract_html_evidence(
        "sample.html",
        sample_bytes,
    )

    assert any(
        "authenticity" in warning.lower()
        for warning in evidence.metadata.warnings
    )


@pytest.mark.parametrize(
    "html",
    [
        "<p>Refund</p><script>Ignored</script>",
        "<p>Refund</p><div hidden>Hidden</div>",
        '<p class="receipt">Refund</p>',
        '<p onclick="sample()">Refund</p>',
        '<p>Refund</p><img src="receipt.png">',
        '<p>Refund</p><div style="opacity:0">Hidden</div>',
        "<p>Refund",
        "<table><tr><td colspan='2'>Refund</td></tr></table>",
    ],
)
def test_incomplete_evidence_blocked(html):

    with pytest.raises(HTMLContentError):

        extract_html_evidence(
            "sample.html",
            html.encode("utf-8"),
        )


@pytest.mark.parametrize(
    "html,expected_error",
    [
        (
            '<a href="javascript:sample()">Refund</a>',
            HTMLURISecurityError,
        ),
        (
            '<a href="file:///receipt">Refund</a>',
            HTMLURISecurityError,
        ),
        (
            '<img src="data:image/png;base64,AAAA">',
            HTMLEmbeddedContentError,
        ),
        (
            '<iframe srcdoc="Refund"></iframe>',
            HTMLEmbeddedContentError,
        ),
        (
            '<p id="a" id="b">Refund</p>',
            HTMLAttributeSecurityError,
        ),
    ],
)
def test_unsafe_evidence_blocked(
    html,
    expected_error,
):

    with pytest.raises(expected_error):

        extract_html_evidence(
            "sample.html",
            html.encode("utf-8"),
        )


# ============================================================
# FINAL SECURITY INTEGRATION REPORT
# ============================================================

def test_html_security_integration_report():

    html = (
        "<!DOCTYPE html>"
        "<html>"
        "<body>"
        "<h1>International Refund Statement</h1>"
        "<p>Reference: 00012345</p>"
        "<p>返金待ち</p>"
        "<p>பணம் திரும்பவில்லை</p>"
        "<p>استرداد معلق</p>"
        "<table>"
        "<tr><th>Currency</th><th>Amount</th></tr>"
        "<tr><td>USD</td><td>150.50</td></tr>"
        "<tr><td>JPY</td><td>15000</td></tr>"
        "<tr><td>KWD</td><td>12.345</td></tr>"
        "</table>"
        "</body>"
        "</html>"
    )

    raw = html.encode("utf-8")

    report = validate_html_security(
        "international.html",
        raw,
    )

    document = extract_html_document(
        "international.html",
        raw,
    )

    evidence = extract_html_evidence(
        "international.html",
        raw,
    )

    assert report.security_passed

    assert document.ready_for_analysis

    assert report.table_count == 1

    assert report.table_rows == 4

    assert report.table_cells == 8

    assert report.file_hash == document.file_hash

    assert evidence.metadata.file_hash == (
        document.file_hash
    )

    assert evidence.verified is False

    assert "00012345" in document.extracted_text

    assert "150.50" in document.extracted_text

    assert "15000" in document.extracted_text

    assert "12.345" in document.extracted_text

    assert "返金待ち" in document.extracted_text

    with pytest.raises(HTMLURISecurityError):

        validate(
            '<a href="javascript:sample()">Refund</a>'
        )

    with pytest.raises(HTMLEmbeddedContentError):

        validate(
            '<iframe srcdoc="Refund"></iframe>'
        )

    print("\n" + "=" * 65)
    print("RETRIVO | HTML SECURITY INTEGRATION REPORT")
    print("=" * 65)

    print("Document validation: PASSED")
    print("International languages: PASSED")
    print("International currencies: PASSED")
    print("Unsafe URI protection: PASSED")
    print("Embedded content protection: PASSED")
    print("Structured table security: PASSED")
    print("Fingerprint integrity: PASSED")
    print("Mandatory security integration: PASSED")
    print("Evidence protection: PASSED")
    print("Automatic evidence verification: DISABLED")
    print("AI API calls: 0")
    print("Additional cost: INR 0")

    print("=" * 65)