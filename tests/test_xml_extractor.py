from __future__ import annotations

import hashlib
import importlib
import json

import pytest

from backend.agents.state import (
    EvidenceType,
    ExtractionMethod,
)

from backend.models.document import (
    ContentType,
    DocumentFormat,
    DocumentStatus,
)

from backend.services.document_validator import (
    DocumentValidationError,
    UnsupportedDocumentError,
)

from backend.services.xml_extractor import (
    XMLContentError,
    XMLExtractor,
    XMLStructureError,
    XMLSecurityError,
    XMLResourceLimitError,
    extract_xml_document,
    extract_xml_evidence,
    parse_xml_document,
)


engine = importlib.import_module(
    "backend.services.xml_extractor"
)


# ============================================================
# TEST UTILITIES
# ============================================================

def extract(
    text,
    filename="sample.xml",
    encoding="utf-8",
):

    return extract_xml_document(
        filename,
        text.encode(encoding),
    )


def records(document):

    return [
        json.loads(block.text)
        for block in document.content_blocks
    ]


def warning_codes(document):

    return {
        warning.code
        for warning in document.warnings
    }


def assert_failed(document, expected_code=None):

    assert document.status == DocumentStatus.FAILED

    assert document.failure is not None

    assert not document.ready_for_analysis

    assert document.extracted_text == ""

    assert document.content_blocks == []

    assert document.metadata.extraction_complete is False

    if expected_code is not None:

        assert document.failure.error_code == expected_code


def assert_rejected(text):

    try:

        document = extract(text)

    except DocumentValidationError:

        return

    assert_failed(document)


def create_elements(count):

    return (
        "<root>"
        + "<a/>" * (count - 1)
        + "</root>"
    )


# ============================================================
# BASIC XML EXTRACTION
# ============================================================

@pytest.mark.parametrize(
    "text",
    [
        "<receipt/>",
        "<receipt></receipt>",
        "<receipt>Refund pending</receipt>",
        "<receipt><amount>100</amount></receipt>",
        '<receipt currency="USD"/>',
        '<receipt id="001" amount="150.50"/>',
        "<a><b><c>value</c></b></a>",
        "<root><item/><item/></root>",
        '<?xml version="1.0"?><receipt/>',
        "<receipt>  Refund pending  </receipt>",
        "<receipt>\nRefund pending\n</receipt>",
        "<receipt>\tRefund pending\t</receipt>",
        "<receipt>0</receipt>",
        "<receipt>false</receipt>",
        "<receipt>null</receipt>",
    ],
)
def test_valid_xml_documents(text):

    document = extract(text)

    assert document.status == DocumentStatus.COMPLETED

    assert document.ready_for_analysis

    assert document.failure is None

    assert document.document_format == DocumentFormat.XML

    assert document.metadata.extraction_complete is True

    assert not document.requires_ocr

    assert not document.truncated


def test_extractor_instance():

    extractor = XMLExtractor()

    document = extractor.extract(
        "receipt.xml",
        b"<receipt>100</receipt>",
    )

    assert document.ready_for_analysis


def test_basic_extraction_method():

    document = extract("<receipt>100</receipt>")

    assert (
        document.metadata.extraction_method
        == ExtractionMethod.DOCUMENT_PARSER
    )


def test_structured_content_type():

    document = extract(
        "<receipt><amount>100</amount></receipt>"
    )

    for block in document.content_blocks:

        assert block.content_type == ContentType.STRUCTURED_DATA

        assert (
            block.extraction_method
            == ExtractionMethod.DOCUMENT_PARSER
        )


def test_element_record_structure():

    document = extract(
        '<receipt currency="USD">100</receipt>'
    )

    record = records(document)[0]

    assert set(record) == {
        "path",
        "tag",
        "local_name",
        "namespace",
        "attributes",
        "text",
        "tail",
    }

    assert record["tag"] == "receipt"

    assert record["local_name"] == "receipt"

    assert record["namespace"] is None

    assert record["text"] == "100"

    assert record["tail"] is None

    assert record["attributes"] == {
        "currency": "USD",
    }


# ============================================================
# INTERNATIONAL FINANCIAL DOCUMENTS
# ============================================================

CURRENCIES = [
    ("USD", "150.50"),
    ("EUR", "99.99"),
    ("GBP", "75.25"),
    ("INR", "2500.00"),
    ("JPY", "15000"),
    ("KWD", "12.345"),
    ("BHD", "10.125"),
    ("OMR", "25.750"),
    ("JOD", "15.250"),
    ("TND", "100.125"),
    ("AED", "500.75"),
    ("SAR", "250.50"),
    ("CHF", "99.95"),
    ("SGD", "120.50"),
    ("AUD", "150.25"),
    ("CAD", "200.50"),
    ("NZD", "300.00"),
    ("CNY", "1000.50"),
    ("HKD", "500.25"),
    ("KRW", "150000"),
    ("THB", "2500.50"),
    ("IDR", "1500000"),
    ("VND", "250000"),
    ("MYR", "100.50"),
    ("ZAR", "500.25"),
]


@pytest.mark.parametrize(
    "currency,amount",
    CURRENCIES,
)
def test_international_currency_elements(
    currency,
    amount,
):

    document = extract(
        f'<payment currency="{currency}">'
        f"<amount>{amount}</amount>"
        "</payment>"
    )

    data = records(document)

    assert document.ready_for_analysis

    assert data[0]["attributes"]["currency"] == currency

    assert data[1]["text"] == amount


@pytest.mark.parametrize(
    "currency,amount",
    CURRENCIES,
)
def test_international_currency_attributes(
    currency,
    amount,
):

    document = extract(
        f'<payment currency="{currency}" '
        f'amount="{amount}"/>'
    )

    record = records(document)[0]

    assert document.ready_for_analysis

    assert record["attributes"]["currency"] == currency

    assert record["attributes"]["amount"] == amount


@pytest.mark.parametrize(
    "amount",
    [
        "0",
        "0.00",
        "-150.50",
        "+150.50",
        "000150.00",
        "12.345",
        "12.34567890",
        "99999999999999999999999.99",
        "1,500.50",
        "1.500,50",
        "1 500,50",
        "1e10",
        "1E-10",
        "150.000000",
        "0.00000001",
    ],
)
def test_financial_text_preservation(amount):

    document = extract(
        f"<amount>{amount}</amount>"
    )

    assert document.ready_for_analysis

    assert records(document)[0]["text"] == amount


def test_multiple_currencies_preserved():

    document = extract(
        """
        <payments>
            <payment currency="USD">100.50</payment>
            <payment currency="EUR">75.25</payment>
            <payment currency="JPY">15000</payment>
        </payments>
        """
    )

    data = records(document)

    assert document.ready_for_analysis

    assert data[1]["attributes"]["currency"] == "USD"

    assert data[2]["attributes"]["currency"] == "EUR"

    assert data[3]["attributes"]["currency"] == "JPY"

    assert data[1]["text"] == "100.50"

    assert data[2]["text"] == "75.25"

    assert data[3]["text"] == "15000"


# ============================================================
# MULTILINGUAL DOCUMENTS
# ============================================================

LANGUAGES = [
    ("English", "Refund pending"),
    ("Tamil", "பணம் திரும்பப்பெறுதல்"),
    ("Hindi", "धनवापसी"),
    ("Telugu", "డబ్బు తిరిగి చెల్లింపు"),
    ("Kannada", "ಹಣ ಮರುಪಾವತಿ"),
    ("Malayalam", "പണം തിരികെ നൽകൽ"),
    ("Bengali", "টাকা ফেরত"),
    ("Japanese", "返金待ち"),
    ("Chinese", "退款处理中"),
    ("Korean", "환불 대기"),
    ("Arabic", "استرداد"),
    ("Russian", "Возврат"),
    ("French", "Remboursement"),
    ("Spanish", "Reembolso"),
    ("German", "Rückerstattung"),
    ("Italian", "Rimborso"),
    ("Portuguese", "Reembolso"),
    ("Dutch", "Terugbetaling"),
    ("Greek", "Επιστροφή χρημάτων"),
    ("Turkish", "Para iadesi"),
    ("Thai", "คืนเงิน"),
    ("Vietnamese", "Hoàn tiền"),
    ("Indonesian", "Pengembalian dana"),
    ("Polish", "Zwrot pieniędzy"),
    ("Swedish", "Återbetalning"),
]


@pytest.mark.parametrize(
    "language,value",
    LANGUAGES,
)
def test_multilingual_element_text(
    language,
    value,
):

    document = extract(
        f'<receipt language="{language}">'
        f"<status>{value}</status>"
        "</receipt>"
    )

    assert document.ready_for_analysis

    assert records(document)[1]["text"] == value


@pytest.mark.parametrize(
    "language,value",
    LANGUAGES,
)
def test_multilingual_attributes(
    language,
    value,
):

    document = extract(
        f'<receipt language="{language}" '
        f'status="{value}"/>'
    )

    assert document.ready_for_analysis

    record = records(document)[0]

    assert record["attributes"]["status"] == value


# ============================================================
# ENCODING COMPATIBILITY
# ============================================================

@pytest.mark.parametrize(
    "encoding",
    [
        "utf-8",
        "utf-8-sig",
        "utf-16",
    ],
)
@pytest.mark.parametrize(
    "value",
    [
        "Refund pending",
        "பணம்",
        "返金待ち",
        "استرداد",
        "退款处理中",
    ],
)
def test_supported_encodings(
    encoding,
    value,
):

    document = extract(
        f"<receipt>{value}</receipt>",
        encoding=encoding,
    )

    assert document.ready_for_analysis

    assert records(document)[0]["text"] == value


# ============================================================
# NESTED XML STRUCTURES
# ============================================================

def test_nested_source_paths():

    document = extract(
        "<order>"
        "<payment>"
        "<transaction>"
        "<amount>150.50</amount>"
        "</transaction>"
        "</payment>"
        "</order>"
    )

    data = records(document)

    assert document.ready_for_analysis

    assert len(data) == 4

    assert data[-1]["path"] == (
        "/order[1]/payment[1]"
        "/transaction[1]/amount[1]"
    )


def test_nested_element_order():

    document = extract(
        "<root><a><b/></a><c/></root>"
    )

    assert [
        item["tag"]
        for item in records(document)
    ] == [
        "root",
        "a",
        "b",
        "c",
    ]


@pytest.mark.parametrize(
    "count",
    [1, 2, 5, 10, 25, 50],
)
def test_repeated_sibling_paths(count):

    document = extract(
        "<root>"
        + "<item/>" * count
        + "</root>"
    )

    assert document.ready_for_analysis

    data = records(document)

    for index, item in enumerate(
        data[1:],
        start=1,
    ):

        assert item["path"] == (
            f"/root[1]/item[{index}]"
        )


def test_independent_sibling_counters():

    document = extract(
        "<root><a/><b/><a/><b/></root>"
    )

    assert [
        item["path"]
        for item in records(document)[1:]
    ] == [
        "/root[1]/a[1]",
        "/root[1]/b[1]",
        "/root[1]/a[2]",
        "/root[1]/b[2]",
    ]


def test_source_location_matches_record():

    document = extract(
        "<root><item>100</item></root>"
    )

    for block in document.content_blocks:

        record = json.loads(block.text)

        assert block.source.source_path == record["path"]

        assert block.source.section_name == "xml"


# ============================================================
# XML NAMESPACES
# ============================================================

@pytest.mark.parametrize(
    "namespace",
    [
        "urn:receipt",
        "urn:payment:transaction",
        "https://example.com/invoice",
        "https://example.com/payment/v1",
        "http://example.org/receipt",
    ],
)
def test_default_namespace(namespace):

    document = extract(
        f'<receipt xmlns="{namespace}">'
        "<amount>100</amount>"
        "</receipt>"
    )

    assert document.ready_for_analysis

    for item in records(document):

        assert item["namespace"] == namespace


@pytest.mark.parametrize(
    "prefix",
    [
        "inv",
        "pay",
        "receipt",
        "ns1",
        "transaction",
    ],
)
def test_prefixed_namespace(prefix):

    document = extract(
        f'<{prefix}:receipt '
        f'xmlns:{prefix}="urn:receipt">'
        f"<{prefix}:amount>100</{prefix}:amount>"
        f"</{prefix}:receipt>"
    )

    assert document.ready_for_analysis

    data = records(document)

    assert data[0]["tag"] == "{urn:receipt}receipt"

    assert data[1]["tag"] == "{urn:receipt}amount"

    assert data[1]["local_name"] == "amount"


def test_multiple_namespaces():

    document = extract(
        '<a:receipt xmlns:a="urn:receipt" '
        'xmlns:b="urn:payment">'
        '<b:amount b:currency="USD">100</b:amount>'
        "</a:receipt>"
    )

    data = records(document)

    assert document.ready_for_analysis

    assert data[0]["namespace"] == "urn:receipt"

    assert data[1]["namespace"] == "urn:payment"

    assert data[1]["attributes"] == {
        "{urn:payment}currency": "USD",
    }


def test_namespace_path_escaping():

    document = extract(
        '<receipt xmlns="https://example.com/invoice"/>'
    )

    record = records(document)[0]

    assert "~1" in record["path"]


def test_namespace_reset():

    document = extract(
        '<root xmlns="urn:root">'
        '<child xmlns=""/>'
        "</root>"
    )

    data = records(document)

    assert data[0]["namespace"] == "urn:root"

    assert data[1]["namespace"] is None


def test_namespaced_sibling_identity():

    document = extract(
        '<root xmlns:a="urn:a" xmlns:b="urn:b">'
        "<a:item/><b:item/><a:item/>"
        "</root>"
    )

    paths = [
        item["path"]
        for item in records(document)[1:]
    ]

    assert paths == [
        "/root[1]/{urn:a}item[1]",
        "/root[1]/{urn:b}item[1]",
        "/root[1]/{urn:a}item[2]",
    ]


# ============================================================
# ATTRIBUTE EXTRACTION
# ============================================================

@pytest.mark.parametrize(
    "value",
    [
        "",
        "000123",
        "150.00",
        "Refund pending",
        "2026-12-10",
        "USD",
        "true",
        "false",
        "null",
    ],
)
def test_attribute_value_preservation(value):

    document = extract(
        f'<receipt value="{value}"/>'
    )

    assert document.ready_for_analysis

    assert records(document)[0]["attributes"]["value"] == value


def test_multiple_attributes():

    document = extract(
        '<receipt id="001" amount="150.50" '
        'currency="USD" status="pending"/>'
    )

    assert records(document)[0]["attributes"] == {
        "id": "001",
        "amount": "150.50",
        "currency": "USD",
        "status": "pending",
    }


def test_xml_language_attribute():

    document = extract(
        '<receipt xml:lang="ta">பணம்</receipt>'
    )

    assert records(document)[0]["attributes"] == {
        "{http://www.w3.org/XML/1998/namespace}lang": "ta",
    }


# ============================================================
# MIXED CONTENT AND CDATA
# ============================================================

def test_mixed_content():

    document = extract(
        "<message>Refund <strong>pending</strong>"
        " since Monday.</message>"
    )

    data = records(document)

    assert document.ready_for_analysis

    assert data[0]["text"] == "Refund "

    assert data[1]["text"] == "pending"

    assert data[1]["tail"] == " since Monday."


def test_multiple_mixed_content_elements():

    document = extract(
        "<message>Start<a>First</a>Middle"
        "<b>Second</b>End</message>"
    )

    data = records(document)

    assert data[0]["text"] == "Start"

    assert data[1]["text"] == "First"

    assert data[1]["tail"] == "Middle"

    assert data[2]["text"] == "Second"

    assert data[2]["tail"] == "End"


@pytest.mark.parametrize(
    "value",
    [
        "Amount < 100",
        "Amount > 100",
        "Refund & payment",
        '{"amount":150.50}',
        "<receipt>100</receipt>",
        "பணம் திரும்பப்பெறுதல்",
        "返金待ち",
    ],
)
def test_cdata_preservation(value):

    document = extract(
        "<receipt><![CDATA["
        + value
        + "]]></receipt>"
    )

    assert document.ready_for_analysis

    assert records(document)[0]["text"] == value


@pytest.mark.parametrize(
    "encoded,expected",
    [
        ("&amp;", "&"),
        ("&lt;", "<"),
        ("&gt;", ">"),
        ("&quot;", '"'),
        ("&apos;", "'"),
        ("&#65;", "A"),
        ("&#x42;", "B"),
        ("&#x1F600;", "😀"),
        ("&#x20AC;", "€"),
        ("&#x20B9;", "₹"),
    ],
)
def test_standard_character_references(
    encoded,
    expected,
):

    document = extract(
        f"<receipt>{encoded}</receipt>"
    )

    assert document.ready_for_analysis

    assert records(document)[0]["text"] == expected


# ============================================================
# DATE AND IDENTIFIER PRESERVATION
# ============================================================

@pytest.mark.parametrize(
    "value",
    [
        "2026-12-10",
        "10/12/2026",
        "12/10/2026",
        "2026-12-10T10:30:00Z",
        "2026-12-10T10:30:00+05:30",
        "000000123",
        "001-002-003",
        "REF-000123",
        "TXN-000000",
        "0000",
    ],
)
def test_original_values_preserved(value):

    document = extract(
        f"<value>{value}</value>"
    )

    assert records(document)[0]["text"] == value


# ============================================================
# MALFORMED XML REJECTION
# ============================================================

MALFORMED_DOCUMENTS = [
    "<receipt>",
    "<receipt></payment>",
    "<receipt/><payment/>",
    '<receipt id="1" id="2"/>',
    "<receipt id=123/>",
    "<receipt>&unknown;</receipt>",
    "<inv:receipt/>",
    "<a><b></a></b>",
    "<receipt/>invalid",
    "<receipt>&#0;</receipt>",
    "<receipt>&#x0;</receipt>",
    "<receipt>&#xD800;</receipt>",
    "<receipt>&#x110000;</receipt>",
    "<receipt><</receipt>",
    "<receipt>&</receipt>",
    "<receipt>&amp</receipt>",
    "<receipt><!-- invalid -- comment --></receipt>",
    "<receipt><![CDATA[unterminated</receipt>",
    "<receipt attr='unterminated/>",
    "<receipt><item></receipt>",
    "<1receipt/>",
    "<receipt></receipt",
    "</receipt>",
    "<receipt/ >",
    "<receipt><item/></receipt><extra/>",
]


@pytest.mark.parametrize(
    "text",
    MALFORMED_DOCUMENTS,
)
def test_malformed_xml_rejected(text):

    assert_rejected(text)


@pytest.mark.parametrize(
    "text",
    [
        "<receipt>",
        "<a></b>",
        "<a/><b/>",
        "<a>&unknown;</a>",
        "<a><b></a></b>",
    ],
)
def test_direct_parser_structure_errors(text):

    with pytest.raises(XMLStructureError):

        parse_xml_document(
            text.encode("utf-8")
        )


# ============================================================
# XML SECURITY
# ============================================================

SECURITY_DOCUMENTS = [
    "<!DOCTYPE receipt><receipt/>",
    (
        '<!DOCTYPE receipt ['
        '<!ENTITY sample "test">'
        ']><receipt>&sample;</receipt>'
    ),
    (
        '<!DOCTYPE receipt ['
        '<!ENTITY sample SYSTEM "file:///nonexistent">'
        ']><receipt>&sample;</receipt>'
    ),
    (
        '<!DOCTYPE receipt SYSTEM '
        '"https://example.invalid/sample.dtd">'
        '<receipt/>'
    ),
    (
        '<!DOCTYPE receipt ['
        '<!ENTITY a "sample">'
        '<!ENTITY b "&a;&a;&a;">'
        ']><receipt>&b;</receipt>'
    ),
    (
        '<!DOCTYPE receipt ['
        '<!ENTITY % external SYSTEM '
        '"https://example.invalid/test.dtd">'
        '%external;'
        ']><receipt/>'
    ),
    (
        '<?xml version="1.0"?>'
        '<!DOCTYPE receipt><receipt/>'
    ),
]


@pytest.mark.parametrize(
    "text",
    SECURITY_DOCUMENTS,
)
def test_prohibited_xml_rejected(text):

    assert_rejected(text)


@pytest.mark.parametrize(
    "text",
    SECURITY_DOCUMENTS,
)
def test_direct_parser_security_errors(text):

    with pytest.raises(XMLSecurityError):

        parse_xml_document(
            text.encode("utf-8")
        )


# ============================================================
# UNICODE SECURITY
# ============================================================

INVISIBLE_CHARACTERS = [
    "\u200b",
    "\u200c",
    "\u200d",
    "\u200e",
    "\u200f",
    "\u202a",
    "\u202b",
    "\u202c",
    "\u202d",
    "\u202e",
    "\u2066",
    "\u2067",
    "\u2068",
    "\u2069",
    "\ufeff",
]


@pytest.mark.parametrize(
    "character",
    INVISIBLE_CHARACTERS,
)
def test_invisible_text_warning(character):

    document = extract(
        "<receipt>Refund"
        + character
        + "Pending</receipt>"
    )

    assert document.status == DocumentStatus.PARTIAL

    assert not document.ready_for_analysis

    assert (
        "XML_INVISIBLE_TEXT_CHARACTERS"
        in warning_codes(document)
    )


@pytest.mark.parametrize(
    "character",
    INVISIBLE_CHARACTERS,
)
def test_invisible_attribute_warning(character):

    document = extract(
        '<receipt status="Refund'
        + character
        + 'Pending"/>'
    )

    assert document.status == DocumentStatus.PARTIAL

    assert not document.ready_for_analysis

    assert (
        "XML_INVISIBLE_TEXT_CHARACTERS"
        in warning_codes(document)
    )


@pytest.mark.parametrize(
    "codepoint",
    [
        127,
        128,
        129,
        133,
        143,
        159,
    ],
)
def test_unsafe_control_warning(codepoint):

    document = extract(
        f"<receipt>Refund&#{codepoint};Pending</receipt>"
    )

    assert document.status == DocumentStatus.PARTIAL

    assert not document.ready_for_analysis

    assert (
        "XML_UNSAFE_TEXT_CONTROLS"
        in warning_codes(document)
    )


@pytest.mark.parametrize(
    "value",
    [
        "😀",
        "🚀",
        "€",
        "₹",
        "¥",
        "£",
        "₩",
        "é",
        "e\u0301",
        "Refund\nPending",
        "Refund\tPending",
    ],
)
def test_valid_unicode(value):

    document = extract(
        f"<receipt>{value}</receipt>"
    )

    assert document.ready_for_analysis

    assert records(document)[0]["text"] == value


def test_warning_deduplication():

    document = extract(
        "<root>"
        "<a>Refund\u200b</a>"
        "<b>Pending\u200b</b>"
        "</root>"
    )

    codes = [
        warning.code
        for warning in document.warnings
    ]

    assert codes.count(
        "XML_INVISIBLE_TEXT_CHARACTERS"
    ) == 1


# ============================================================
# RESOURCE LIMITS
# ============================================================

@pytest.mark.parametrize(
    "depth",
    [1, 5, 10, 20, 32, 63, 64],
)
def test_supported_nesting_depth(depth):

    document = extract(
        "<a>" * depth
        + "value"
        + "</a>" * depth
    )

    assert document.ready_for_analysis

    assert len(document.content_blocks) == depth


@pytest.mark.parametrize(
    "depth",
    [65, 66, 100, 200],
)
def test_excessive_nesting_rejected(depth):

    assert_rejected(
        "<a>" * depth
        + "value"
        + "</a>" * depth
    )


@pytest.mark.parametrize(
    "count",
    [0, 1, 10, 50, 99, 100],
)
def test_supported_attribute_count(count):

    attributes = " ".join(
        f'a{i}="value"'
        for i in range(count)
    )

    document = extract(
        f"<receipt {attributes}/>"
    )

    assert document.ready_for_analysis

    assert len(
        records(document)[0]["attributes"]
    ) == count


@pytest.mark.parametrize(
    "count",
    [101, 150, 200],
)
def test_excessive_attribute_count(count):

    attributes = " ".join(
        f'a{i}="value"'
        for i in range(count)
    )

    assert_rejected(
        f"<receipt {attributes}/>"
    )


@pytest.mark.parametrize(
    "length",
    [1, 100, 9999, 10000],
)
def test_supported_attribute_length(length):

    document = extract(
        '<receipt value="'
        + "a" * length
        + '"/>'
    )

    assert document.ready_for_analysis

    assert len(
        records(document)[0]["attributes"]["value"]
    ) == length


@pytest.mark.parametrize(
    "length",
    [10001, 15000, 20000],
)
def test_excessive_attribute_length(length):

    assert_rejected(
        '<receipt value="'
        + "a" * length
        + '"/>'
    )


@pytest.mark.parametrize(
    "length",
    [1, 100, 999, 1000],
)
def test_supported_tag_length(length):

    document = extract(
        "<" + "a" * length + "/>"
    )

    assert document.ready_for_analysis


@pytest.mark.parametrize(
    "length",
    [1001, 1500, 2000],
)
def test_excessive_tag_length(length):

    assert_rejected(
        "<" + "a" * length + "/>"
    )


@pytest.mark.parametrize(
    "length",
    [1, 100, 1000, 10000, 40000],
)
def test_supported_text_length(length):

    document = extract(
        "<receipt>"
        + "a" * length
        + "</receipt>"
    )

    assert document.ready_for_analysis

    assert len(
        records(document)[0]["text"]
    ) == length


@pytest.mark.parametrize(
    "length",
    [50001, 60000, 100000],
)
def test_excessive_text_length(length):

    assert_rejected(
        "<receipt>"
        + "a" * length
        + "</receipt>"
    )


def test_excessive_source_path():

    assert_rejected(
        "<" + "a" * 700 + ">"
        + "<" + "b" * 700 + ">"
        + "<" + "c" * 700 + "/>"
        + "</" + "b" * 700 + ">"
        + "</" + "a" * 700 + ">"
    )


def test_excessive_element_count():

    assert_rejected(
        create_elements(20001)
    )


@pytest.mark.parametrize(
    "constant,limit,text",
    [
        (
            "MAX_XML_ELEMENTS",
            3,
            "<root><a/><b/><c/></root>",
        ),
        (
            "MAX_TOTAL_ATTRIBUTES",
            2,
            '<root a="1"><child b="2" c="3"/></root>',
        ),
        (
            "MAX_TOTAL_TEXT_CHARACTERS",
            5,
            "<root><a>abc</a><b>def</b></root>",
        ),
        (
            "MAX_SOURCE_PATH_CHARACTERS",
            10,
            "<root><child/></root>",
        ),
        (
            "MAX_XML_DEPTH",
            2,
            "<a><b><c/></b></a>",
        ),
        (
            "MAX_ATTRIBUTES_PER_ELEMENT",
            2,
            '<root a="1" b="2" c="3"/>',
        ),
    ],
)
def test_aggregate_resource_limits(
    constant,
    limit,
    text,
    monkeypatch,
):

    monkeypatch.setattr(
        engine,
        constant,
        limit,
    )

    document = extract(text)

    assert_failed(
        document,
        "XML_RESOURCE_LIMIT_EXCEEDED",
    )


# ============================================================
# CORRECTED OUTPUT BOUNDARY TESTS
# ============================================================

@pytest.mark.parametrize(
    "count",
    [500, 501, 600, 1000],
)
def test_production_output_limits(count):

    document = extract(
        create_elements(count)
    )

    assert document.status == DocumentStatus.PARTIAL

    assert document.truncated

    assert not document.ready_for_analysis

    assert len(
        document.content_blocks
    ) <= engine.MAX_CONTENT_BLOCKS

    assert len(
        document.extracted_text
    ) <= engine.MAX_EXTRACTED_CHARACTERS

    assert (
        "XML_EXTRACTION_LIMIT_REACHED"
        in warning_codes(document)
    )

    for block in document.content_blocks:

        assert isinstance(
            json.loads(block.text),
            dict,
        )


@pytest.mark.parametrize(
    "limit",
    [1, 5, 10, 25, 50],
)
def test_isolated_block_boundary(
    limit,
    monkeypatch,
):

    monkeypatch.setattr(
        engine,
        "MAX_CONTENT_BLOCKS",
        limit,
    )

    document = extract(
        create_elements(limit)
    )

    assert document.ready_for_analysis

    assert document.status == DocumentStatus.COMPLETED

    assert not document.truncated

    assert len(document.content_blocks) == limit


@pytest.mark.parametrize(
    "limit",
    [1, 5, 10, 25, 50],
)
def test_isolated_block_overflow(
    limit,
    monkeypatch,
):

    monkeypatch.setattr(
        engine,
        "MAX_CONTENT_BLOCKS",
        limit,
    )

    document = extract(
        create_elements(limit + 1)
    )

    assert document.status == DocumentStatus.PARTIAL

    assert document.truncated

    assert not document.ready_for_analysis

    assert len(document.content_blocks) == limit


@pytest.mark.parametrize(
    "length",
    [49999, 50000],
)
def test_large_element_output_limit(length):

    document = extract(
        "<receipt>"
        + "a" * length
        + "</receipt>"
    )

    assert document.truncated

    assert not document.ready_for_analysis

    assert len(document.extracted_text) <= 50000

    for block in document.content_blocks:

        assert isinstance(
            json.loads(block.text),
            dict,
        )


def test_production_limits_unchanged():

    assert engine.MAX_CONTENT_BLOCKS == 500

    assert engine.MAX_EXTRACTED_CHARACTERS == 50000


# ============================================================
# INVALID FILE VALIDATION
# ============================================================

@pytest.mark.parametrize(
    "filename,raw",
    [
        ("empty.xml", b""),
        ("blank.xml", b" "),
        ("blank.xml", b"\n\t"),
        ("invalid.xml", b"\x00"),
        ("invalid.xml", b"\xff\xfe\xff"),
        ("receipt.exe", b"<receipt/>"),
        ("receipt.bin", b"<receipt/>"),
    ],
)
def test_invalid_files_rejected(
    filename,
    raw,
):

    with pytest.raises(DocumentValidationError):

        extract_xml_document(
            filename,
            raw,
        )


@pytest.mark.parametrize(
    "filename,raw",
    [
        (
            "receipt.txt",
            b"Refund pending",
        ),
        (
            "receipt.csv",
            b"amount,currency\n100,USD",
        ),
        (
            "receipt.json",
            b'{"amount":100}',
        ),
        (
            "receipt.html",
            b"<html><body>Refund pending</body></html>",
        ),
    ],
)
def test_wrong_document_format(
    filename,
    raw,
):

    with pytest.raises(UnsupportedDocumentError):

        extract_xml_document(
            filename,
            raw,
        )


# ============================================================
# DOCUMENT METADATA
# ============================================================

def test_document_metadata():

    raw = b'<receipt currency="USD">150.50</receipt>'

    document = extract_xml_document(
        "receipt.xml",
        raw,
    )

    expected_hash = hashlib.sha256(raw).hexdigest()

    assert document.filename == "receipt.xml"

    assert document.file_size_bytes == len(raw)

    assert document.file_hash == expected_hash

    assert document.metadata.file_hash == expected_hash

    assert document.metadata.document_type == "xml"

    assert document.metadata.file_extension == ".xml"

    assert document.metadata.original_filename == "receipt.xml"

    assert document.metadata.extraction_complete is True

    assert document.processing_time_seconds >= 0


def test_authenticity_warning():

    document = extract("<receipt>100</receipt>")

    assert warning_codes(document) == {
        "XML_AUTHENTICITY_NOT_VERIFIED",
    }

    assert document.ready_for_analysis


def test_contextual_uncertainties():

    document = extract("<receipt>100</receipt>")

    assert len(document.uncertainties) >= 3

    assert document.metadata.uncertainties


def test_no_ocr_required():

    document = extract("<receipt>100</receipt>")

    assert document.requires_ocr is False


def test_no_inferred_tables():

    document = extract(
        "<root><row><amount>100</amount></row></root>"
    )

    assert document.tables == []


def test_document_summary():

    document = extract(
        "<receipt><amount>100</amount></receipt>"
    )

    summary = document.get_summary()

    assert summary["format"] == "xml"

    assert summary["status"] == "completed"

    assert summary["content_blocks"] == 2

    assert summary["ready_for_analysis"] is True


def test_json_serialization():

    document = extract("<receipt>100</receipt>")

    serialized = document.model_dump_json()

    data = json.loads(serialized)

    assert data["document_format"] == "xml"

    assert data["status"] == "completed"


def test_raw_document_not_serialized():

    document = extract("<receipt>100</receipt>")

    data = document.model_dump()

    assert "file_bytes" not in data

    assert "raw_bytes" not in data

    assert "raw_document" not in data


# ============================================================
# EVIDENCE CONVERSION
# ============================================================

@pytest.mark.parametrize(
    "evidence_type",
    [
        EvidenceType.RECEIPT,
        EvidenceType.INVOICE,
        EvidenceType.PAYMENT_CONFIRMATION,
        EvidenceType.REFUND_CONFIRMATION,
        EvidenceType.BANK_STATEMENT,
        EvidenceType.CONTRACT,
        EvidenceType.OTHER,
    ],
)
def test_valid_evidence_conversion(evidence_type):

    raw = b'<receipt currency="USD">150.50</receipt>'

    evidence = extract_xml_evidence(
        "receipt.xml",
        raw,
        evidence_type=evidence_type,
    )

    assert evidence.evidence_type == evidence_type

    assert evidence.extracted_text

    assert evidence.verified is False

    assert evidence.confidence == 0

    assert evidence.metadata.file_hash == (
        hashlib.sha256(raw).hexdigest()
    )


@pytest.mark.parametrize(
    "text",
    MALFORMED_DOCUMENTS + SECURITY_DOCUMENTS,
)
def test_invalid_evidence_rejected(text):

    with pytest.raises(
        (
            XMLContentError,
            DocumentValidationError,
        )
    ):

        extract_xml_evidence(
            "receipt.xml",
            text.encode("utf-8"),
        )


@pytest.mark.parametrize(
    "text",
    [
        "<receipt>Pending\u200b</receipt>",
        "<receipt>Pending&#127;</receipt>",
        create_elements(500),
        "<receipt>" + "a" * 49999 + "</receipt>",
    ],
)
def test_partial_or_truncated_evidence_rejected(text):

    with pytest.raises(XMLContentError):

        extract_xml_evidence(
            "receipt.xml",
            text.encode("utf-8"),
        )


def test_evidence_metadata_independent():

    document = extract(
        "<receipt>100</receipt>"
    )

    evidence = document.to_evidence_record(
        evidence_type=EvidenceType.RECEIPT,
    )

    assert evidence.metadata is not document.metadata

    assert evidence.metadata.file_hash == document.file_hash


# ============================================================
# ERROR HANDLING
# ============================================================

@pytest.mark.parametrize(
    "error,expected_code",
    [
        (
            XMLSecurityError("Security failure"),
            "XML_SECURITY_VALIDATION_FAILED",
        ),
        (
            XMLResourceLimitError("Resource failure"),
            "XML_RESOURCE_LIMIT_EXCEEDED",
        ),
        (
            XMLStructureError("Structure failure"),
            "INVALID_XML_STRUCTURE",
        ),
        (
            XMLContentError("Content failure"),
            "INVALID_XML_CONTENT",
        ),
        (
            RuntimeError("Unexpected failure"),
            "XML_EXTRACTION_FAILED",
        ),
    ],
)
def test_extraction_error_handling(
    error,
    expected_code,
    monkeypatch,
):

    def failing_parser(*args, **kwargs):

        raise error

    monkeypatch.setattr(
        engine,
        "parse_xml_document",
        failing_parser,
    )

    document = extract(
        "<receipt>100</receipt>"
    )

    assert_failed(
        document,
        expected_code,
    )


def test_failed_extraction_clears_partial_content(
    monkeypatch,
):

    monkeypatch.setattr(
        engine,
        "MAX_XML_ELEMENTS",
        2,
    )

    document = extract(
        "<root><a>100</a><b>200</b></root>"
    )

    assert_failed(
        document,
        "XML_RESOURCE_LIMIT_EXCEEDED",
    )


# ============================================================
# FINAL XML INTEGRATION
# ============================================================

def test_xml_extraction_integration_report():

    raw = """
    <inv:invoice
        xmlns:inv="urn:invoice"
        xmlns:pay="urn:payment"
        id="000123">
        <pay:payment currency="KWD">
            <pay:amount>12.345</pay:amount>
            <pay:status>Refund pending</pay:status>
            <pay:reference>000456</pay:reference>
            <pay:description>பணம் திரும்பப்பெறுதல்</pay:description>
        </pay:payment>
    </inv:invoice>
    """.encode("utf-8")

    document = extract_xml_document(
        "invoice.xml",
        raw,
    )

    assert document.ready_for_analysis

    assert document.failure is None

    assert document.status == DocumentStatus.COMPLETED

    assert "000123" in document.extracted_text

    assert "000456" in document.extracted_text

    assert "12.345" in document.extracted_text

    assert "KWD" in document.extracted_text

    assert "பணம் திரும்பப்பெறுதல்" in document.extracted_text

    assert document.file_hash == (
        hashlib.sha256(raw).hexdigest()
    )

    evidence = document.to_evidence_record(
        evidence_type=EvidenceType.INVOICE,
    )

    assert evidence.verified is False

    assert evidence.confidence == 0

    assert evidence.metadata.file_hash == document.file_hash