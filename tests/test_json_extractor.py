from __future__ import annotations

import hashlib
import json

import pytest

import backend.services.json_extractor as engine

from backend.services.json_extractor import (
    JSONExtractor,
    JSONNumber,
    JSONContentError,
    JSONStructureError,
    JSONResourceLimitError,
    JSONDuplicateKeyError,
    JSONNumberError,
    extract_json_document,
    extract_json_evidence,
    parse_json_document,
    parse_json_number,
    validate_json_structure,
    validate_object_pairs,
    serialize_json_value,
    escape_json_pointer,
    create_source_path,
    normalize_json_text,
    contains_unsafe_controls,
    contains_invalid_unicode,
    contains_invisible_characters,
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

def extract(text, filename="sample.json", encoding="utf-8"):

    return extract_json_document(
        filename,
        text.encode(encoding),
    )


def extract_object(value):

    return extract(
        json.dumps(
            value,
            ensure_ascii=False,
        )
    )


def warning_codes(document):

    return {
        warning.code
        for warning in document.warnings
    }


def extracted_records(document):

    return [
        json.loads(block.text)
        for block in document.content_blocks
    ]


def assert_failed(document, error_code=None):

    assert document.status == DocumentStatus.FAILED

    assert not document.ready_for_analysis

    assert document.failure is not None

    assert document.metadata.extraction_complete is False

    assert document.extracted_text == ""

    assert document.content_blocks == []

    if error_code is not None:

        assert document.failure.error_code == error_code


@pytest.fixture
def sample_bytes():

    return (
        b'{"reference":"00012345",'
        b'"currency":"USD",'
        b'"amount":150.50}'
    )


@pytest.fixture
def sample_document(sample_bytes):

    return extract_json_document(
        "receipt.json",
        sample_bytes,
    )


# ============================================================
# BASIC DOCUMENT EXTRACTION
# ============================================================

def test_basic_json_document():

    document = extract(
        '{"status":"Refund pending"}'
    )

    assert document.status == DocumentStatus.COMPLETED

    assert document.ready_for_analysis

    assert "Refund pending" in document.extracted_text


def test_independent_extractor(sample_bytes):

    extractor = JSONExtractor()

    document = extractor.extract(
        "receipt.json",
        sample_bytes,
    )

    assert document.ready_for_analysis


@pytest.mark.parametrize(
    "filename",
    [
        "receipt.json",
        "receipt.JSON",
        "receipt.Json",
        "refund-confirmation.json",
        "transaction_history.json",
        "refund records.json",
    ],
)
def test_supported_filenames(filename):

    document = extract(
        '{"status":"Refund pending"}',
        filename,
    )

    assert document.ready_for_analysis

    assert document.filename == filename


def test_document_format(sample_document):

    assert (
        sample_document.document_format
        == DocumentFormat.JSON
    )


def test_document_status(sample_document):

    assert (
        sample_document.status
        == DocumentStatus.COMPLETED
    )


def test_document_has_no_failure(sample_document):

    assert sample_document.failure is None


def test_document_not_truncated(sample_document):

    assert sample_document.truncated is False


def test_document_does_not_require_ocr(sample_document):

    assert sample_document.requires_ocr is False


def test_document_has_no_tables(sample_document):

    assert sample_document.tables == []


def test_document_content_blocks(sample_document):

    assert len(sample_document.content_blocks) == 3


def test_content_block_type(sample_document):

    assert all(
        block.content_type == ContentType.STRUCTURED_DATA
        for block in sample_document.content_blocks
    )


def test_extraction_method(sample_document):

    assert (
        sample_document.metadata.extraction_method
        == ExtractionMethod.DOCUMENT_PARSER
    )


def test_block_extraction_method(sample_document):

    assert all(
        block.extraction_method
        == ExtractionMethod.DOCUMENT_PARSER
        for block in sample_document.content_blocks
    )


def test_authenticity_warning(sample_document):

    assert warning_codes(sample_document) == {
        "JSON_AUTHENTICITY_NOT_VERIFIED",
    }


def test_document_uncertainties(sample_document):

    assert sample_document.uncertainties

    assert any(
        "authenticity" in item.lower()
        for item in sample_document.uncertainties
    )


def test_processing_time(sample_document):

    assert sample_document.processing_time_seconds >= 0


# ============================================================
# JSON DATA TYPES
# ============================================================

@pytest.mark.parametrize(
    "value",
    [
        True,
        False,
        None,
        "",
        "Refund pending",
        "00012345",
        0,
        1,
        -1,
        150,
        -150,
        12.345,
        0.000001,
        {},
        [],
    ],
)
def test_json_leaf_types(value):

    document = extract_object(
        {"value": value}
    )

    assert document.ready_for_analysis

    records = extracted_records(document)

    assert len(records) == 1

    assert records[0]["path"] == "/value"

    assert records[0]["value"] == value


@pytest.mark.parametrize(
    "value",
    [
        True,
        False,
        None,
        123,
        -123,
        12.345,
        "",
        "Refund",
        {},
        [],
    ],
)
def test_root_json_values(value):

    document = extract_object(value)

    assert document.ready_for_analysis

    records = extracted_records(document)

    assert records[0]["path"] == ""

    assert records[0]["value"] == value


def test_root_array():

    document = extract(
        '[100,200,300]'
    )

    assert document.ready_for_analysis

    assert extracted_records(document) == [
        {"path": "/0", "value": 100},
        {"path": "/1", "value": 200},
        {"path": "/2", "value": 300},
    ]


def test_root_object():

    document = extract(
        '{"amount":100,"status":"pending"}'
    )

    assert document.ready_for_analysis

    assert extracted_records(document) == [
        {"path": "/amount", "value": 100},
        {"path": "/status", "value": "pending"},
    ]


# ============================================================
# NESTED STRUCTURES
# ============================================================

def test_nested_object():

    document = extract_object({
        "order": {
            "refund": {
                "amount": 150,
            },
        },
    })

    assert document.ready_for_analysis

    assert extracted_records(document) == [
        {
            "path": "/order/refund/amount",
            "value": 150,
        },
    ]


def test_nested_arrays():

    document = extract_object({
        "transactions": [
            [100, 200],
            [300, 400],
        ],
    })

    assert document.ready_for_analysis

    assert extracted_records(document) == [
        {"path": "/transactions/0/0", "value": 100},
        {"path": "/transactions/0/1", "value": 200},
        {"path": "/transactions/1/0", "value": 300},
        {"path": "/transactions/1/1", "value": 400},
    ]


def test_array_of_objects():

    document = extract_object({
        "transactions": [
            {
                "id": "001",
                "amount": 100,
            },
            {
                "id": "002",
                "amount": 200,
            },
        ],
    })

    assert document.ready_for_analysis

    assert len(document.content_blocks) == 4

    assert "/transactions/0/id" in document.extracted_text

    assert "/transactions/1/amount" in document.extracted_text


def test_nested_empty_containers():

    document = extract_object({
        "refund": {},
        "transactions": [],
    })

    assert document.ready_for_analysis

    assert extracted_records(document) == [
        {"path": "/refund", "value": {}},
        {"path": "/transactions", "value": []},
    ]


def test_object_order_preservation():

    document = extract(
        '{"z":1,"a":2,"m":3}'
    )

    assert [
        record["path"]
        for record in extracted_records(document)
    ] == [
        "/z",
        "/a",
        "/m",
    ]


def test_array_order_preservation():

    document = extract(
        '[3,1,2]'
    )

    assert [
        record["value"]
        for record in extracted_records(document)
    ] == [
        3,
        1,
        2,
    ]


# ============================================================
# EXACT FINANCIAL PRECISION
# ============================================================

@pytest.mark.parametrize(
    "number",
    [
        "0",
        "-0",
        "0.0",
        "-0.00",
        "1",
        "-1",
        "150",
        "150.00",
        "150.50",
        "-150.50",
        "12.345",
        "0.00000001",
        "0.000000000000000001",
        "99999999999999999999",
        "123456789.123456789",
        "12345678901234567890.123456789",
        "1e10",
        "1E10",
        "1e+10",
        "1E+20",
        "1e-10",
        "1.25e-10",
        "-1.25E-10",
        "100.000000000000000000",
    ],
)
def test_exact_numeric_representation(number):

    document = extract(
        '{"amount":' + number + '}'
    )

    assert document.ready_for_analysis

    assert (
        f'"value":{number}'
        in document.extracted_text
    )


@pytest.mark.parametrize(
    "reference",
    [
        "00012345",
        "00000000",
        "001",
        "000001",
        "01234567890123456789",
        "REF-000123",
        "TXN-2026-000001",
        "ORD/000123",
        "INV_000123",
        "000123.00",
    ],
)
def test_transaction_reference_preservation(reference):

    document = extract_object({
        "reference": reference,
    })

    assert document.ready_for_analysis

    assert (
        extracted_records(document)[0]["value"]
        == reference
    )


# ============================================================
# INTERNATIONAL CURRENCIES
# ============================================================

@pytest.mark.parametrize(
    "currency,amount",
    [
        ("USD", "150.50"),
        ("EUR", "99.99"),
        ("GBP", "75.25"),
        ("INR", "2500.00"),
        ("JPY", "15000"),
        ("KWD", "12.345"),
        ("BHD", "10.125"),
        ("OMR", "20.750"),
        ("AED", "500.75"),
        ("SGD", "120.50"),
        ("AUD", "250.00"),
        ("CAD", "180.25"),
        ("CHF", "99.95"),
        ("CNY", "1500.50"),
        ("KRW", "25000"),
        ("THB", "1500.75"),
        ("BRL", "450.50"),
        ("ZAR", "750.00"),
        ("MXN", "1200.25"),
        ("NZD", "300.50"),
        ("VND", "250000"),
        ("IDR", "150000"),
        ("CLP", "12000"),
        ("TND", "25.125"),
        ("JOD", "15.750"),
    ],
)
def test_international_currency_precision(
    currency,
    amount,
):

    text = (
        '{"currency":"'
        + currency
        + '","amount":'
        + amount
        + '}'
    )

    document = extract(text)

    assert document.ready_for_analysis

    assert currency in document.extracted_text

    assert (
        f'"value":{amount}'
        in document.extracted_text
    )


@pytest.mark.parametrize(
    "amount",
    [
        "$150.50",
        "€99.99",
        "£75.25",
        "₹2500.00",
        "¥15000",
        "₩25000",
        "₽1500.50",
        "฿1500.75",
        "₫250000",
        "د.ك 12.345",
        "1.234,56 EUR",
        "1,234.56 USD",
    ],
)
def test_currency_symbol_preservation(amount):

    document = extract_object({
        "amount": amount,
    })

    assert document.ready_for_analysis

    assert (
        extracted_records(document)[0]["value"]
        == amount
    )


def test_multiple_currencies_preserved_separately():

    document = extract(
        '{"payments":['
        '{"currency":"USD","amount":100.50},'
        '{"currency":"JPY","amount":15000},'
        '{"currency":"KWD","amount":12.345}'
        ']}'
    )

    assert document.ready_for_analysis

    assert len(document.content_blocks) == 6

    assert "/payments/0/currency" in document.extracted_text

    assert "/payments/1/currency" in document.extracted_text

    assert "/payments/2/currency" in document.extracted_text

    assert '"value":100.50' in document.extracted_text

    assert '"value":15000' in document.extracted_text

    assert '"value":12.345' in document.extracted_text


def test_missing_currency_not_invented():

    document = extract(
        '{"amount":150.50}'
    )

    assert document.ready_for_analysis

    assert len(document.content_blocks) == 1

    assert "currency" not in document.extracted_text


# ============================================================
# MULTILINGUAL DOCUMENTS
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
        "Bayaran balik belum selesai",
        "Zwrot środków",
        "Återbetalning väntar",
        "Tilbagebetaling afventer",
        "Hyvitys odottaa",
    ],
)
def test_multilingual_text(text):

    document = extract_object({
        "status": text,
    })

    assert document.ready_for_analysis

    assert text in document.extracted_text

    assert (
        extracted_records(document)[0]["value"]
        == text
    )


@pytest.mark.parametrize(
    "key",
    [
        "refund",
        "பணம்",
        "धनवापसी",
        "返金",
        "退款",
        "استرداد",
        "환불",
        "Возврат",
        "remboursement",
        "Rückerstattung",
    ],
)
def test_multilingual_keys(key):

    document = extract_object({
        key: "pending",
    })

    assert document.ready_for_analysis

    assert (
        document.content_blocks[0].source.source_path
        == "/" + key
    )


@pytest.mark.parametrize(
    "encoding",
    [
        "utf-8",
        "utf-8-sig",
        "utf-16",
        "utf-32",
    ],
)
def test_document_encodings(encoding):

    document = extract(
        '{"status":"返金待ち"}',
        encoding=encoding,
    )

    assert document.ready_for_analysis

    assert "返金待ち" in document.extracted_text


def test_unicode_escape_decoding():

    document = extract(
        r'{"status":"\u8fd4\u91d1"}'
    )

    assert document.ready_for_analysis

    assert (
        extracted_records(document)[0]["value"]
        == "返金"
    )


def test_valid_unicode_surrogate_pair():

    document = extract(
        r'{"status":"\ud83d\ude00"}'
    )

    assert document.ready_for_analysis

    assert (
        extracted_records(document)[0]["value"]
        == "\U0001f600"
    )


# ============================================================
# INTERNATIONAL DATE PRESERVATION
# ============================================================

@pytest.mark.parametrize(
    "date",
    [
        "2026-12-10",
        "10/12/2026",
        "12/10/2026",
        "2026/12/10",
        "10.12.2026",
        "2026-12-10T10:30:00Z",
        "2026-12-10T10:30:00+05:30",
        "2026-12-10T10:30:00-08:00",
        "2026-12-10T10:30:00.123Z",
        "December 10, 2026",
        "10 décembre 2026",
        "2026年12月10日",
    ],
)
def test_date_preservation(date):

    document = extract_object({
        "transaction_date": date,
    })

    assert document.ready_for_analysis

    assert (
        extracted_records(document)[0]["value"]
        == date
    )


# ============================================================
# JSON POINTER SOURCE TRACKING
# ============================================================

@pytest.mark.parametrize(
    "original,expected",
    [
        ("amount", "amount"),
        ("order/id", "order~1id"),
        ("refund~status", "refund~0status"),
        ("~/", "~0~1"),
        ("/", "~1"),
        ("~", "~0"),
        ("", ""),
        ("a/b/c", "a~1b~1c"),
        ("a~b~c", "a~0b~0c"),
        ("返金", "返金"),
    ],
)
def test_json_pointer_escaping(
    original,
    expected,
):

    assert escape_json_pointer(original) == expected


@pytest.mark.parametrize(
    "key,expected_path",
    [
        ("order/id", "/order~1id"),
        ("refund~status", "/refund~0status"),
        ("", "/"),
        ("/", "/~1"),
        ("~", "/~0"),
        ("0", "/0"),
        ("返金", "/返金"),
        ("refund amount", "/refund amount"),
    ],
)
def test_source_path_metadata(
    key,
    expected_path,
):

    document = extract_object({
        key: "pending",
    })

    assert document.ready_for_analysis

    assert (
        document.content_blocks[0].source.source_path
        == expected_path
    )

    assert (
        extracted_records(document)[0]["path"]
        == expected_path
    )


def test_source_section_name():

    document = extract(
        '{"amount":150}'
    )

    assert (
        document.content_blocks[0].source.section_name
        == "json"
    )


def test_nested_source_path_creation():

    assert create_source_path(
        "/order",
        "refund/amount",
    ) == "/order/refund~1amount"


def test_root_source_path():

    document = extract("123")

    assert extracted_records(document)[0]["path"] == ""

    assert (
        document.content_blocks[0].source.source_path
        is None
    )


# ============================================================
# DUPLICATE KEY PROTECTION
# ============================================================

@pytest.mark.parametrize(
    "text",
    [
        '{"amount":100,"amount":200}',
        '{"id":"001","id":"002"}',
        '{"a":1,"a":1}',
        '{"":1,"":2}',
        '{"order":{"id":"001","id":"002"}}',
        '[{"amount":100,"amount":200}]',
        '{"a":{"b":{"c":1,"c":2}}}',
        r'{"amount":100,"\u0061mount":200}',
        r'{"caf\u00e9":1,"cafe\u0301":2}',
        r'{"\u00e9":1,"e\u0301":2}',
    ],
)
def test_duplicate_keys_rejected(text):

    document = extract(text)

    assert_failed(
        document,
        "JSON_DUPLICATE_KEY",
    )


def test_duplicate_key_parser_exception():

    with pytest.raises(JSONDuplicateKeyError):

        parse_json_document(
            '{"amount":100,"amount":200}'
        )


def test_distinct_case_sensitive_keys():

    document = extract(
        '{"amount":100,"Amount":200}'
    )

    assert document.ready_for_analysis

    assert len(document.content_blocks) == 2


def test_repeated_keys_in_separate_objects():

    document = extract(
        '[{"id":"001"},{"id":"002"}]'
    )

    assert document.ready_for_analysis

    assert len(document.content_blocks) == 2


def test_object_pair_validation():

    assert validate_object_pairs([
        ("amount", 100),
        ("currency", "USD"),
    ]) == {
        "amount": 100,
        "currency": "USD",
    }


# ============================================================
# MALFORMED JSON PROTECTION
# ============================================================

@pytest.mark.parametrize(
    "text",
    [
        '{"amount":}',
        '{"amount":100',
        '{"amount":100,}',
        '[1,2,3,]',
        '{"amount":100]',
        '[1,2,3}',
        '{"amount":01}',
        '{"amount":+100}',
        '{"amount":.5}',
        '{"amount":1.}',
        '{"amount":1e}',
        '{"amount":1e+}',
        '{"amount":--100}',
        '{"amount":0x10}',
        '{"amount":"unterminated}',
        '{"amount":100}{"amount":200}',
        '{"amount":/* comment */100}',
        '{"amount":100}//comment',
        "{'amount':100}",
        '{amount:100}',
        '{"amount" 100}',
        '{"a":1 "b":2}',
        '[1 2 3]',
        '{"value":True}',
        '{"value":False}',
        '{"value":None}',
        '{"value":undefined}',
        '{"value":NULL}',
        '{"value":TRUE}',
        '{"value":FALSE}',
        '{"value":"\\q"}',
        '{"value":"\\uZZZZ"}',
        '{"value":"\\u123"}',
        "}",
        "]",
        "{",
        "[",
        "Refund pending",
    ],
)
def test_malformed_json_rejected(text):

    document = extract(text)

    assert_failed(
        document,
        "INVALID_JSON_STRUCTURE",
    )


@pytest.mark.parametrize(
    "text",
    [
        "{",
        "[",
        "}",
        "]",
        "{]",
        "[}",
        '"unterminated',
        '{"value":"unterminated}',
    ],
)
def test_structure_validation_rejects_invalid_input(text):

    with pytest.raises(JSONStructureError):

        validate_json_structure(text)


@pytest.mark.parametrize(
    "text",
    [
        "{}",
        "[]",
        '{"value":"{[]}"}',
        '{"value":"\\"quoted\\""}',
        '{"value":"\\\\path"}',
        '{"a":[{"b":100}]}',
        '"Refund"',
        "123",
        "true",
        "null",
    ],
)
def test_structure_validation_accepts_valid_input(text):

    validate_json_structure(text)


# ============================================================
# INVALID NUMERIC VALUES
# ============================================================

@pytest.mark.parametrize(
    "number",
    [
        "NaN",
        "Infinity",
        "-Infinity",
    ],
)
def test_nonfinite_numbers_rejected(number):

    document = extract(
        '{"amount":' + number + '}'
    )

    assert_failed(
        document,
        "INVALID_JSON_NUMBER",
    )


@pytest.mark.parametrize(
    "number",
    [
        "NaN",
        "Infinity",
        "-Infinity",
    ],
)
def test_nonfinite_parser_exception(number):

    with pytest.raises(JSONNumberError):

        parse_json_document(number)


@pytest.mark.parametrize(
    "number",
    [
        "150.00",
        "12.345",
        "-0.00",
        "1.25e-10",
        "99999999999999999999",
    ],
)
def test_exact_number_parser(number):

    result = parse_json_number(number)

    assert isinstance(result, JSONNumber)

    assert result.raw_value == number


# ============================================================
# JSON SERIALIZATION
# ============================================================

@pytest.mark.parametrize(
    "value,expected",
    [
        (None, "null"),
        (True, "true"),
        (False, "false"),
        ("Refund", '"Refund"'),
        ("", '""'),
        ({}, "{}"),
        ([], "[]"),
        (JSONNumber("150.00"), "150.00"),
        (JSONNumber("12.345"), "12.345"),
        (JSONNumber("-0.00"), "-0.00"),
    ],
)
def test_exact_leaf_serialization(
    value,
    expected,
):

    assert serialize_json_value(value) == expected


@pytest.mark.parametrize(
    "value",
    [
        {"amount": 100},
        [1, 2, 3],
        object(),
        100,
        12.345,
    ],
)
def test_unsupported_leaf_serialization(value):

    with pytest.raises(JSONContentError):

        serialize_json_value(value)


# ============================================================
# UNICODE SECURITY
# ============================================================

@pytest.mark.parametrize(
    "character",
    [
        "\u200b",
        "\u200c",
        "\u200d",
        "\u202a",
        "\u202b",
        "\u202e",
        "\u2066",
        "\u2067",
        "\u2069",
        "\ufeff",
    ],
)
def test_invisible_unicode_detection(character):

    assert contains_invisible_characters(character)


@pytest.mark.parametrize(
    "escape",
    [
        r"\u200b",
        r"\u200c",
        r"\u200d",
        r"\u202e",
        r"\u2066",
        r"\u2069",
        r"\ufeff",
    ],
)
def test_invisible_unicode_warning(escape):

    document = extract(
        '{"status":"Refund'
        + escape
        + 'Pending"}'
    )

    assert document.status == DocumentStatus.PARTIAL

    assert not document.ready_for_analysis

    assert (
        "JSON_INVISIBLE_TEXT_CHARACTERS"
        in warning_codes(document)
    )


@pytest.mark.parametrize(
    "escape",
    [
        r"\u0000",
        r"\u0001",
        r"\u0007",
        r"\u001b",
        r"\u007f",
        r"\u0081",
    ],
)
def test_unsafe_control_warning(escape):

    document = extract(
        '{"status":"Refund'
        + escape
        + 'Pending"}'
    )

    assert document.status == DocumentStatus.PARTIAL

    assert not document.ready_for_analysis

    assert (
        "JSON_UNSAFE_TEXT_CONTROLS"
        in warning_codes(document)
    )


@pytest.mark.parametrize(
    "escape",
    [
        r"\ud800",
        r"\ud801",
        r"\udbff",
        r"\udc00",
        r"\udfff",
    ],
)
def test_invalid_unicode_surrogates(escape):

    document = extract(
        '{"status":"' + escape + '"}'
    )

    assert_failed(
        document,
        "INVALID_JSON_STRUCTURE",
    )


@pytest.mark.parametrize(
    "text",
    [
        r'{"ref\u0000und":100}',
        r'{"ref\u0001und":100}',
        r'{"ref\u007fund":100}',
        r'{"\ud800":100}',
        r'{"\udfff":100}',
    ],
)
def test_invalid_unicode_keys(text):

    document = extract(text)

    assert_failed(
        document,
        "INVALID_JSON_STRUCTURE",
    )


def test_invisible_unicode_key():

    document = extract(
        r'{"ref\u200bund":100}'
    )

    assert document.status == DocumentStatus.PARTIAL

    assert not document.ready_for_analysis

    assert (
        "JSON_INVISIBLE_TEXT_CHARACTERS"
        in warning_codes(document)
    )


@pytest.mark.parametrize(
    "text",
    [
        "Refund\nPending",
        "Refund\rPending",
        "Refund\tPending",
    ],
)
def test_permitted_whitespace(text):

    document = extract_object({
        "status": text,
    })

    assert document.ready_for_analysis

    assert (
        extracted_records(document)[0]["value"]
        == text
    )


def test_unicode_normalization_helper():

    assert normalize_json_text(
        "cafe\u0301"
    ) == "caf\u00e9"


def test_original_unicode_value_preservation():

    original = "cafe\u0301"

    document = extract_object({
        "merchant": original,
    })

    assert document.ready_for_analysis

    assert (
        extracted_records(document)[0]["value"]
        == original
    )


def test_control_detection_helper():

    assert contains_unsafe_controls("\x00")

    assert not contains_unsafe_controls("\n\r\t")


def test_invalid_unicode_detection_helper():

    assert contains_invalid_unicode("\ud800")

    assert not contains_invalid_unicode("返金")


# ============================================================
# RESOURCE LIMIT PROTECTION
# ============================================================

def test_maximum_nesting_depth():

    document = extract(
        "[" * 64 + "0" + "]" * 64
    )

    assert document.ready_for_analysis


def test_excessive_nesting_depth():

    document = extract(
        "[" * 65 + "0" + "]" * 65
    )

    assert_failed(
        document,
        "JSON_RESOURCE_LIMIT_EXCEEDED",
    )


def test_nesting_limit_before_parsing(monkeypatch):

    monkeypatch.setattr(
        engine,
        "MAX_JSON_DEPTH",
        2,
    )

    with pytest.raises(JSONResourceLimitError):

        validate_json_structure(
            "[[[0]]]"
        )


def test_brackets_inside_strings_not_counted():

    document = extract_object({
        "description": "[" * 100,
    })

    assert document.ready_for_analysis


def test_numeric_length_boundary():

    document = extract(
        '{"amount":' + "9" * 256 + '}'
    )

    assert document.ready_for_analysis


def test_excessive_numeric_length():

    document = extract(
        '{"amount":' + "9" * 257 + '}'
    )

    assert_failed(
        document,
        "JSON_RESOURCE_LIMIT_EXCEEDED",
    )


def test_key_length_boundary():

    document = extract_object({
        "a" * 1000: 100,
    })

    assert document.ready_for_analysis


def test_excessive_key_length():

    document = extract_object({
        "a" * 1001: 100,
    })

    assert_failed(
        document,
        "JSON_RESOURCE_LIMIT_EXCEEDED",
    )


def test_excessive_string_length():

    document = extract_object({
        "description": "a" * 50001,
    })

    assert_failed(
        document,
        "JSON_RESOURCE_LIMIT_EXCEEDED",
    )


def test_excessive_array_size():

    document = extract_object(
        list(range(10001))
    )

    assert_failed(
        document,
        "JSON_RESOURCE_LIMIT_EXCEEDED",
    )


def test_excessive_object_size():

    document = extract_object({
        f"key_{index}": index
        for index in range(5001)
    })

    assert_failed(
        document,
        "JSON_RESOURCE_LIMIT_EXCEEDED",
    )


def test_total_node_limit(monkeypatch):

    monkeypatch.setattr(
        engine,
        "MAX_JSON_NODES",
        3,
    )

    document = extract(
        '[1,2,3]'
    )

    assert_failed(
        document,
        "JSON_RESOURCE_LIMIT_EXCEEDED",
    )


def test_source_path_limit(monkeypatch):

    monkeypatch.setattr(
        engine,
        "MAX_SOURCE_PATH_CHARACTERS",
        10,
    )

    document = extract(
        '{"order":{"refund":{"amount":100}}}'
    )

    assert_failed(
        document,
        "JSON_RESOURCE_LIMIT_EXCEEDED",
    )


def test_encoded_string_resource_limit(monkeypatch):

    monkeypatch.setattr(
        engine,
        "MAX_STRING_CHARACTERS",
        2,
    )

    with pytest.raises(JSONResourceLimitError):

        validate_json_structure(
            '"' + "a" * 25 + '"'
        )


def test_content_block_boundary():

    document = extract_object(
        list(range(500))
    )

    assert document.ready_for_analysis

    assert len(document.content_blocks) == 500

    assert not document.truncated


def test_content_block_truncation():

    document = extract_object(
        list(range(501))
    )

    assert document.status == DocumentStatus.PARTIAL

    assert document.truncated

    assert not document.ready_for_analysis

    assert len(document.content_blocks) == 500

    assert (
        "JSON_EXTRACTION_LIMIT_REACHED"
        in warning_codes(document)
    )


def test_extracted_character_limit():

    document = extract_object({
        "description": "a" * 49999,
    })

    assert document.status == DocumentStatus.PARTIAL

    assert document.truncated

    assert not document.ready_for_analysis

    assert len(document.extracted_text) <= 50000


def test_validation_continues_after_truncation(monkeypatch):

    monkeypatch.setattr(
        engine,
        "MAX_CONTENT_BLOCKS",
        1,
    )

    document = extract(
        r'[1,2,"\ud800"]'
    )

    assert_failed(
        document,
        "INVALID_JSON_STRUCTURE",
    )


def test_failure_clears_previously_extracted_content():

    document = extract(
        r'{"valid":100,"invalid":"\ud800"}'
    )

    assert_failed(
        document,
        "INVALID_JSON_STRUCTURE",
    )


def test_warning_deduplication():

    document = extract(
        r'["a\u200b","b\u200b","c\u200b"]'
    )

    codes = [
        warning.code
        for warning in document.warnings
    ]

    assert codes.count(
        "JSON_INVISIBLE_TEXT_CHARACTERS"
    ) == 1


# ============================================================
# DOCUMENT VALIDATION
# ============================================================

@pytest.mark.parametrize(
    "raw",
    [
        b"",
        b" ",
        b"\n",
        b"\t",
        b"\r\n",
        b"\xff\xfe\xff",
        b'{"amount":\x00}',
        b'{"amount":\xff}',
    ],
)
def test_invalid_raw_document(raw):

    with pytest.raises(DocumentValidationError):

        extract_json_document(
            "sample.json",
            raw,
        )


def test_wrong_document_format():

    with pytest.raises(UnsupportedDocumentError):

        extract_json_document(
            "receipt.txt",
            b"Refund pending",
        )


def test_unsupported_extension():

    with pytest.raises(DocumentValidationError):

        extract_json_document(
            "receipt.exe",
            b'{"amount":100}',
        )


# ============================================================
# DOCUMENT METADATA
# ============================================================

def test_document_fingerprint(
    sample_bytes,
    sample_document,
):

    assert sample_document.file_hash == (
        hashlib.sha256(sample_bytes).hexdigest()
    )


def test_metadata_fingerprint(
    sample_bytes,
    sample_document,
):

    assert sample_document.metadata.file_hash == (
        hashlib.sha256(sample_bytes).hexdigest()
    )


def test_file_size(
    sample_bytes,
    sample_document,
):

    assert (
        sample_document.file_size_bytes
        == len(sample_bytes)
    )


def test_original_filename(sample_document):

    assert (
        sample_document.metadata.original_filename
        == "receipt.json"
    )


def test_document_type(sample_document):

    assert (
        sample_document.metadata.document_type
        == "json"
    )


def test_mime_type(sample_document):

    assert (
        sample_document.metadata.mime_type
        == "application/json"
    )


def test_metadata_extraction_complete(sample_document):

    assert (
        sample_document.metadata.extraction_complete
        is True
    )


def test_partial_metadata():

    document = extract(
        r'{"status":"Refund\u200bPending"}'
    )

    assert (
        document.metadata.extraction_complete
        is False
    )


def test_metadata_warning_propagation(sample_document):

    assert any(
        "authenticity" in warning.lower()
        for warning in sample_document.metadata.warnings
    )


def test_warning_source_tracking():

    document = extract(
        r'{"refund":{"status":"Pending\u200b"}}'
    )

    warning = next(
        item
        for item in document.warnings
        if item.code == "JSON_INVISIBLE_TEXT_CHARACTERS"
    )

    assert warning.source is not None

    assert (
        warning.source.source_path
        == "/refund/status"
    )


# ============================================================
# EVIDENCE CONVERSION
# ============================================================

def test_evidence_conversion(sample_bytes):

    evidence = extract_json_evidence(
        "receipt.json",
        sample_bytes,
    )

    assert evidence.extracted_text

    assert evidence.source_name == "receipt.json"


def test_evidence_type(sample_bytes):

    evidence = extract_json_evidence(
        "receipt.json",
        sample_bytes,
        evidence_type=EvidenceType.RECEIPT,
    )

    assert evidence.evidence_type == EvidenceType.RECEIPT


def test_default_evidence_type(sample_bytes):

    evidence = extract_json_evidence(
        "receipt.json",
        sample_bytes,
    )

    assert evidence.evidence_type == EvidenceType.OTHER


def test_evidence_fingerprint(sample_bytes):

    evidence = extract_json_evidence(
        "receipt.json",
        sample_bytes,
    )

    assert evidence.metadata.file_hash == (
        hashlib.sha256(sample_bytes).hexdigest()
    )


def test_automatic_verification_disabled(sample_bytes):

    evidence = extract_json_evidence(
        "receipt.json",
        sample_bytes,
    )

    assert evidence.verified is False


def test_no_artificial_confidence(sample_bytes):

    evidence = extract_json_evidence(
        "receipt.json",
        sample_bytes,
    )

    assert evidence.confidence == 0


def test_evidence_text_preservation(sample_bytes):

    evidence = extract_json_evidence(
        "receipt.json",
        sample_bytes,
    )

    assert "00012345" in evidence.extracted_text

    assert '"value":150.50' in evidence.extracted_text


def test_evidence_warning_propagation(sample_bytes):

    evidence = extract_json_evidence(
        "receipt.json",
        sample_bytes,
    )

    assert any(
        "authenticity" in warning.lower()
        for warning in evidence.metadata.warnings
    )


@pytest.mark.parametrize(
    "text",
    [
        '{"amount":100,"amount":200}',
        '{"amount":NaN}',
        '{"amount":Infinity}',
        '{"amount":}',
        '{"amount":100',
        r'{"status":"\ud800"}',
        r'{"status":"Refund\u200bPending"}',
        r'{"status":"Refund\u0000Pending"}',
        "[" * 65 + "0" + "]" * 65,
    ],
)
def test_invalid_evidence_blocked(text):

    with pytest.raises(JSONContentError):

        extract_json_evidence(
            "sample.json",
            text.encode("utf-8"),
        )


def test_truncated_evidence_blocked():

    raw = json.dumps(
        list(range(501))
    ).encode("utf-8")

    with pytest.raises(JSONContentError):

        extract_json_evidence(
            "sample.json",
            raw,
        )


# ============================================================
# SERIALIZATION AND DOCUMENT SUMMARY
# ============================================================

def test_document_json_serialization(sample_document):

    serialized = sample_document.model_dump_json()

    restored = json.loads(serialized)

    assert restored["filename"] == "receipt.json"

    assert restored["document_format"] == "json"


def test_evidence_json_serialization(sample_bytes):

    evidence = extract_json_evidence(
        "receipt.json",
        sample_bytes,
    )

    restored = json.loads(
        evidence.model_dump_json()
    )

    assert restored["verified"] is False

    assert restored["confidence"] == 0


def test_raw_document_not_serialized(sample_document):

    serialized = sample_document.model_dump()

    assert "file_bytes" not in serialized

    assert "raw_bytes" not in serialized

    assert "raw_document" not in serialized


def test_document_summary(sample_document):

    summary = sample_document.get_summary()

    assert summary["ready_for_analysis"] is True

    assert summary["warnings"] == 1

    assert summary["content_blocks"] == 3

    assert summary["character_count"] > 0


# ============================================================
# FINAL INTEGRATION REPORT
# ============================================================

def test_json_extraction_integration_report():

    raw = (
        '{"order_id":"00012345",'
        '"customer":{"language":"Tamil"},'
        '"status":"Refund pending",'
        '"transactions":['
        '{"currency":"USD","amount":150.50},'
        '{"currency":"JPY","amount":15000},'
        '{"currency":"KWD","amount":12.345}'
        '],'
        '"date":"10/12/2026",'
        '"confirmed":false,'
        '"notes":null}'
    ).encode("utf-8")

    document = extract_json_document(
        "international-refund.json",
        raw,
    )

    evidence = extract_json_evidence(
        "international-refund.json",
        raw,
    )

    assert document.ready_for_analysis

    assert document.status == DocumentStatus.COMPLETED

    assert document.file_hash == (
        hashlib.sha256(raw).hexdigest()
    )

    assert (
        evidence.metadata.file_hash
        == document.file_hash
    )

    assert evidence.verified is False

    assert evidence.confidence == 0

    assert "00012345" in document.extracted_text

    assert '"value":150.50' in document.extracted_text

    assert '"value":15000' in document.extracted_text

    assert '"value":12.345' in document.extracted_text

    assert "10/12/2026" in document.extracted_text

    assert "/transactions/0/amount" in document.extracted_text

    assert "/transactions/1/amount" in document.extracted_text

    assert "/transactions/2/amount" in document.extracted_text

    assert_failed(
        extract('{"amount":100,"amount":200}'),
        "JSON_DUPLICATE_KEY",
    )

    assert_failed(
        extract('{"amount":NaN}'),
        "INVALID_JSON_NUMBER",
    )

    print("\n" + "=" * 65)
    print("RETRIVO | JSON EXTRACTION INTEGRATION REPORT")
    print("=" * 65)

    print("JSON document extraction: PASSED")
    print("Nested structures: PASSED")
    print("Financial precision: PASSED")
    print("International currencies: PASSED")
    print("Transaction references: PASSED")
    print("Date preservation: PASSED")
    print("JSON Pointer tracking: PASSED")
    print("Duplicate key protection: PASSED")
    print("Invalid number protection: PASSED")
    print("Fingerprint integrity: PASSED")
    print("Evidence conversion: PASSED")
    print("Automatic verification: DISABLED")
    print("AI API calls: 0")
    print("Additional cost: INR 0")

    print("=" * 65)