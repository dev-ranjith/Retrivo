from __future__ import annotations

import hashlib
import importlib
import json

from dataclasses import replace
from unittest.mock import patch

import pytest

from backend.services.json_security import (
    JSONSecurityError,
    JSONStructureError,
    JSONDuplicateKeyError,
    JSONResourceLimitError,
    JSONNumberSecurityError,
    JSONUnicodeSecurityError,
    JSONSecurityReport,
    validate_json_security,
)

from backend.services.document_validator import (
    DocumentValidationError,
    UnsupportedDocumentError,
)

from backend.services.json_extractor import (
    JSONContentError,
    extract_json_document,
    extract_json_evidence,
)

from backend.models.document import DocumentStatus

from backend.agents.state import EvidenceType


security = importlib.import_module(
    "backend.services.json_security"
)

extractor = importlib.import_module(
    "backend.services.json_extractor"
)


# ============================================================
# TEST UTILITIES
# ============================================================

def validate(
    text,
    filename="sample.json",
    encoding="utf-8",
):

    return validate_json_security(
        filename,
        text.encode(encoding),
    )


def extract(
    text,
    filename="sample.json",
    encoding="utf-8",
):

    return extract_json_document(
        filename,
        text.encode(encoding),
    )


def warning_codes(result):

    return {
        warning.code
        for warning in result.warnings
    }


def assert_failed(
    document,
    expected_code=None,
):

    assert document.status == DocumentStatus.FAILED

    assert document.failure is not None

    assert not document.ready_for_analysis

    assert document.extracted_text == ""

    assert document.content_blocks == []

    assert document.metadata.extraction_complete is False

    if expected_code is not None:

        assert (
            document.failure.error_code
            == expected_code
        )


# ============================================================
# BASIC SECURITY VALIDATION
# ============================================================

@pytest.mark.parametrize(
    "text,root_type",
    [
        ("{}", "object"),
        ("[]", "array"),
        ('"Refund"', "string"),
        ('""', "string"),
        ("0", "number"),
        ("-0", "number"),
        ("123", "number"),
        ("150.50", "number"),
        ("true", "boolean"),
        ("false", "boolean"),
        ("null", "null"),
        ('{"amount":100}', "object"),
        ("[1,2,3]", "array"),
        ('{"nested":{"value":null}}', "object"),
        ('[{},[],true,false,null]', "array"),
    ],
)
def test_valid_root_types(text, root_type):

    report = validate(text)

    assert isinstance(
        report,
        JSONSecurityReport,
    )

    assert report.security_passed is True

    assert report.root_type == root_type

    assert report.total_nodes >= 1


def test_security_report_metadata():

    raw = b'{"amount":150.50}'

    report = validate_json_security(
        "receipt.json",
        raw,
    )

    assert report.filename == "receipt.json"

    assert report.file_size_bytes == len(raw)

    assert report.file_hash == (
        hashlib.sha256(raw).hexdigest()
    )

    assert report.detected_encoding

    assert report.security_passed is True


def test_clean_document_warnings():

    report = validate(
        '{"amount":100}'
    )

    assert warning_codes(report) == {
        "JSON_AUTHENTICITY_NOT_VERIFIED",
    }

    assert not report.invisible_characters_detected

    assert not report.unsafe_controls_detected


def test_security_report_counters():

    report = validate(
        '{"order":{"items":[1,2,true,null],"id":"001"}}'
    )

    assert report.total_nodes == 8

    assert report.total_objects == 2

    assert report.total_arrays == 1

    assert report.total_keys == 3

    assert report.total_strings == 4

    assert report.total_numbers == 2

    assert report.total_booleans == 1

    assert report.total_nulls == 1

    assert report.maximum_depth == 3

    assert report.maximum_object_keys == 2

    assert report.maximum_array_items == 4

    assert report.total_string_characters == 15

    assert report.total_number_characters == 2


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
def test_international_financial_security(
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

    report = validate(text)

    assert report.security_passed

    assert report.total_numbers == 1

    document = extract(text)

    assert document.ready_for_analysis

    assert currency in document.extracted_text

    assert (
        f'"value":{amount}'
        in document.extracted_text
    )


# ============================================================
# MULTILINGUAL SECURITY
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
    ("French", "Remboursement confirmé"),
    ("Spanish", "Reembolso pendiente"),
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
def test_multilingual_security(
    language,
    value,
):

    text = json.dumps(
        {
            "language": language,
            "status": value,
        },
        ensure_ascii=False,
    )

    report = validate(text)

    assert report.security_passed

    document = extract(text)

    assert document.ready_for_analysis

    assert value in document.extracted_text


# ============================================================
# ENCODING COMPATIBILITY
# ============================================================

@pytest.mark.parametrize(
    "encoding",
    [
        "utf-8",
        "utf-8-sig",
        "utf-16",
        "utf-32",
    ],
)
@pytest.mark.parametrize(
    "text",
    [
        '{"amount":150.50}',
        '{"status":"Refund pending"}',
        '{"status":"返金待ち"}',
        '{"status":"பணம்"}',
        '{"status":"استرداد"}',
    ],
)
def test_supported_encodings(
    encoding,
    text,
):

    report = validate(
        text,
        encoding=encoding,
    )

    assert report.security_passed

    assert report.detected_encoding

    document = extract(
        text,
        encoding=encoding,
    )

    assert document.ready_for_analysis


# ============================================================
# DUPLICATE KEY SECURITY
# ============================================================

DUPLICATE_DOCUMENTS = [
    '{"amount":100,"amount":200}',
    '{"id":"001","id":"002"}',
    '{"":1,"":2}',
    '{"a":null,"a":true}',
    '{"a":[],"a":{}}',
    '{"order":{"id":1,"id":2}}',
    '[{"id":1,"id":2}]',
    '{"a":{"b":{"c":1,"c":2}}}',
    r'{"amount":1,"\u0061mount":2}',
    r'{"\u0061":1,"a":2}',
    r'{"caf\u00e9":1,"cafe\u0301":2}',
    r'{"\u00e9":1,"e\u0301":2}',
]


@pytest.mark.parametrize(
    "text",
    DUPLICATE_DOCUMENTS,
)
def test_duplicate_keys_rejected(text):

    with pytest.raises(
        JSONDuplicateKeyError
    ):

        validate(text)


@pytest.mark.parametrize(
    "text",
    [
        '{"amount":1,"Amount":2}',
        '[{"id":1},{"id":2}]',
        '{"a":{"id":1},"b":{"id":2}}',
        '{"a":1,"a ":2}',
        '{"a":1,"A":2}',
    ],
)
def test_distinct_keys_accepted(text):

    assert validate(text).security_passed


# ============================================================
# VALID NUMERIC REPRESENTATIONS
# ============================================================

VALID_NUMBERS = [
    "0",
    "-0",
    "1",
    "-1",
    "150.00",
    "-150.50",
    "12.345",
    "0.00000001",
    "99999999999999999999",
    "123456789.123456789",
    "1.25e-10",
    "1E+20",
    "1e0",
    "1e+0",
    "1e-0",
    "1e1000",
    "1e-1000",
    "1e+00001000",
    "1e-00001000",
    "9" * 256,
]


@pytest.mark.parametrize(
    "number",
    VALID_NUMBERS,
)
def test_valid_numbers(number):

    report = validate(
        '{"amount":' + number + '}'
    )

    assert report.security_passed

    assert report.total_numbers == 1

    assert (
        report.total_number_characters
        == len(number)
    )

    document = extract(
        '{"amount":' + number + '}'
    )

    assert document.ready_for_analysis

    assert (
        '"value":' + number
        in document.extracted_text
    )


# ============================================================
# INVALID NUMERIC REPRESENTATIONS
# ============================================================

INVALID_NUMBERS = [
    "NaN",
    "Infinity",
    "-Infinity",
    "01",
    "-01",
    "00",
    "1.",
    "1e",
    "1e+",
    "1e-",
    "--1",
    "1..2",
    "1e1001",
    "1e-1001",
    "1e+00001001",
    "1e-00001001",
    "1e999999999999999999",
    "1e-999999999999999999",
]


@pytest.mark.parametrize(
    "number",
    INVALID_NUMBERS,
)
def test_invalid_numbers_rejected(number):

    with pytest.raises(
        JSONNumberSecurityError
    ):

        validate(
            '{"amount":' + number + '}'
        )


# ============================================================
# MALFORMED JSON SECURITY
# ============================================================

MALFORMED_DOCUMENTS = [
    '{"amount":}',
    '{"amount":100',
    '{"amount":100,}',
    '[1,2,3,]',
    '{"amount":100]',
    '[1,2,3}',
    '{"amount":+100}',
    '{"amount":.5}',
    '{"amount":"unterminated}',
    '{"amount":100}{"amount":200}',
    '{"amount":/* comment */100}',
    "{'amount':100}",
    '{amount:100}',
    '{"amount" 100}',
    '{"a":1 "b":2}',
    '[1 2 3]',
    '{"value":True}',
    '{"value":False}',
    '{"value":None}',
    '{"value":undefined}',
    '{"value":null null}',
    r'{"value":"\q"}',
    r'{"value":"\x41"}',
    r'{"value":"\uZZZZ"}',
    r'{"value":"\u123"}',
    '{"a":1}}',
    '[[1]',
    '{"a":1,, "b":2}',
    '[,1]',
    '{"a":1} trailing',
]


@pytest.mark.parametrize(
    "text",
    MALFORMED_DOCUMENTS,
)
def test_malformed_json_rejected(text):

    with pytest.raises(
        JSONStructureError
    ):

        validate(text)


# ============================================================
# UNICODE SECURITY
# ============================================================

INVISIBLE_CHARACTERS = [
    r"\u200b",
    r"\u200c",
    r"\u200d",
    r"\u200e",
    r"\u200f",
    r"\u202a",
    r"\u202b",
    r"\u202c",
    r"\u202d",
    r"\u202e",
    r"\u2066",
    r"\u2067",
    r"\u2068",
    r"\u2069",
    r"\ufeff",
]


@pytest.mark.parametrize(
    "character",
    INVISIBLE_CHARACTERS,
)
def test_invisible_unicode_warning(
    character,
):

    text = (
        '{"status":"Refund'
        + character
        + 'Pending"}'
    )

    report = validate(text)

    assert report.security_passed

    assert report.invisible_characters_detected

    assert (
        "JSON_INVISIBLE_TEXT_CHARACTERS"
        in warning_codes(report)
    )

    document = extract(text)

    assert document.status == DocumentStatus.PARTIAL

    assert not document.ready_for_analysis


UNSAFE_CONTROLS = [
    r"\u0000",
    r"\u0001",
    r"\u0002",
    r"\u0007",
    r"\u0008",
    r"\u000b",
    r"\u000c",
    r"\u001b",
    r"\u001f",
    r"\u007f",
    r"\u0081",
    r"\u009f",
]


@pytest.mark.parametrize(
    "character",
    UNSAFE_CONTROLS,
)
def test_unsafe_value_controls(
    character,
):

    text = (
        '{"status":"Refund'
        + character
        + 'Pending"}'
    )

    report = validate(text)

    assert report.unsafe_controls_detected

    assert (
        "JSON_UNSAFE_TEXT_CONTROLS"
        in warning_codes(report)
    )

    document = extract(text)

    assert document.status == DocumentStatus.PARTIAL

    assert not document.ready_for_analysis


@pytest.mark.parametrize(
    "character",
    UNSAFE_CONTROLS,
)
def test_unsafe_key_controls(
    character,
):

    text = (
        '{"ref'
        + character
        + 'und":100}'
    )

    with pytest.raises(
        JSONUnicodeSecurityError
    ):

        validate(text)


INVALID_SURROGATES = [
    r"\ud800",
    r"\ud801",
    r"\udbff",
    r"\udc00",
    r"\udfff",
]


@pytest.mark.parametrize(
    "character",
    INVALID_SURROGATES,
)
def test_invalid_surrogate_values(
    character,
):

    with pytest.raises(
        JSONUnicodeSecurityError
    ):

        validate(
            '{"status":"'
            + character
            + '"}'
        )


@pytest.mark.parametrize(
    "character",
    INVALID_SURROGATES,
)
def test_invalid_surrogate_keys(
    character,
):

    with pytest.raises(
        JSONUnicodeSecurityError
    ):

        validate(
            '{"'
            + character
            + '":100}'
        )


@pytest.mark.parametrize(
    "text",
    [
        r'{"value":"\ud83d\ude00"}',
        r'{"value":"\ud83d\ude80"}',
        r'{"value":"\ud834\udd1e"}',
        '{"value":"😀"}',
        '{"value":"🚀"}',
        r'{"value":"Refund\nPending"}',
        r'{"value":"Refund\rPending"}',
        r'{"value":"Refund\tPending"}',
    ],
)
def test_valid_unicode(text):

    report = validate(text)

    assert report.security_passed

    assert not report.unsafe_controls_detected


# ============================================================
# SOURCE PATH SECURITY
# ============================================================

@pytest.mark.parametrize(
    "value,expected",
    [
        ("amount", "amount"),
        ("order/id", "order~1id"),
        ("refund~status", "refund~0status"),
        ("~/", "~0~1"),
        ("/", "~1"),
        ("~", "~0"),
        ("", ""),
        ("பணம்", "பணம்"),
    ],
)
def test_json_pointer_escaping(
    value,
    expected,
):

    assert (
        security.escape_json_pointer(value)
        == expected
    )


def test_nested_warning_source_path():

    report = validate(
        r'{"refund":{"status":"Pending\u200b"}}'
    )

    warning = next(
        warning
        for warning in report.warnings
        if warning.code
        == "JSON_INVISIBLE_TEXT_CHARACTERS"
    )

    assert (
        warning.source_path
        == "/refund/status"
    )


def test_escaped_warning_source_path():

    report = validate(
        r'{"order/id":"Pending\u200b"}'
    )

    warning = next(
        warning
        for warning in report.warnings
        if warning.code
        == "JSON_INVISIBLE_TEXT_CHARACTERS"
    )

    assert warning.source_path == "/order~1id"


# ============================================================
# RESOURCE LIMIT BOUNDARIES
# ============================================================

@pytest.mark.parametrize(
    "depth",
    [1, 10, 32, 63, 64],
)
def test_supported_nesting_depth(depth):

    text = (
        "[" * depth
        + "0"
        + "]" * depth
    )

    report = validate(text)

    assert report.maximum_depth == depth


@pytest.mark.parametrize(
    "depth",
    [65, 66, 100, 200],
)
def test_excessive_nesting_rejected(
    depth,
):

    text = (
        "[" * depth
        + "0"
        + "]" * depth
    )

    with pytest.raises(
        JSONResourceLimitError
    ):

        validate(text)


@pytest.mark.parametrize(
    "length",
    [1, 100, 255, 256],
)
def test_supported_number_length(length):

    assert validate(
        "9" * length
    ).security_passed


@pytest.mark.parametrize(
    "length",
    [257, 300, 1000],
)
def test_excessive_number_length(length):

    with pytest.raises(
        JSONResourceLimitError
    ):

        validate("9" * length)


@pytest.mark.parametrize(
    "length",
    [1, 100, 999, 1000],
)
def test_supported_key_length(length):

    text = json.dumps(
        {"a" * length: 1}
    )

    assert validate(text).security_passed


@pytest.mark.parametrize(
    "length",
    [1001, 1500, 2000],
)
def test_excessive_key_length(length):

    text = json.dumps(
        {"a" * length: 1}
    )

    with pytest.raises(
        JSONResourceLimitError
    ):

        validate(text)


@pytest.mark.parametrize(
    "length",
    [1, 1000, 49999, 50000],
)
def test_supported_string_length(length):

    text = json.dumps(
        "a" * length
    )

    assert validate(text).security_passed


@pytest.mark.parametrize(
    "length",
    [50001, 60000],
)
def test_excessive_string_length(length):

    text = json.dumps(
        "a" * length
    )

    with pytest.raises(
        JSONResourceLimitError
    ):

        validate(text)


@pytest.mark.parametrize(
    "size",
    [0, 1, 100, 9999, 10000],
)
def test_supported_array_size(size):

    text = json.dumps(
        list(range(size))
    )

    report = validate(text)

    assert report.maximum_array_items == size


@pytest.mark.parametrize(
    "size",
    [10001, 11000],
)
def test_excessive_array_size(size):

    text = json.dumps(
        list(range(size))
    )

    with pytest.raises(
        JSONResourceLimitError
    ):

        validate(text)


@pytest.mark.parametrize(
    "size",
    [0, 1, 100, 4999, 5000],
)
def test_supported_object_size(size):

    text = json.dumps({
        f"key_{index}": index
        for index in range(size)
    })

    report = validate(text)

    assert report.maximum_object_keys == size


@pytest.mark.parametrize(
    "size",
    [5001, 6000],
)
def test_excessive_object_size(size):

    text = json.dumps({
        f"key_{index}": index
        for index in range(size)
    })

    with pytest.raises(
        JSONResourceLimitError
    ):

        validate(text)


# ============================================================
# AGGREGATE RESOURCE PROTECTION
# ============================================================

@pytest.mark.parametrize(
    "constant,limit,text",
    [
        (
            "MAX_JSON_NODES",
            3,
            "[1,2,3]",
        ),
        (
            "MAX_TOTAL_KEYS",
            2,
            '{"a":1,"b":{"c":2}}',
        ),
        (
            "MAX_TOTAL_STRING_CHARACTERS",
            5,
            '["abc","def"]',
        ),
        (
            "MAX_TOTAL_NUMBER_CHARACTERS",
            5,
            "[123,456]",
        ),
        (
            "MAX_SOURCE_PATH_CHARACTERS",
            10,
            '{"order":{"refund":{"amount":100}}}',
        ),
        (
            "MAX_SECURITY_WARNINGS",
            1,
            r'["\u200b","\u0000"]',
        ),
        (
            "MAX_ENCODED_STRING_CHARACTERS",
            10,
            '"12345678901"',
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
        security,
        constant,
        limit,
    )

    with pytest.raises(
        JSONResourceLimitError
    ):

        validate(text)


def test_actual_node_limit_boundary():

    text = json.dumps([
        [0] * 9999,
        [0] * 9998,
    ])

    report = validate(text)

    assert report.total_nodes == 20000


def test_actual_node_limit_exceeded():

    text = json.dumps([
        [0] * 9999,
        [0] * 9999,
    ])

    with pytest.raises(
        JSONResourceLimitError
    ):

        validate(text)


def test_actual_aggregate_string_limit():

    text = json.dumps(
        ["a" * 50000] * 41
    )

    with pytest.raises(
        JSONResourceLimitError
    ):

        validate(text)


def test_actual_aggregate_numeric_limit():

    text = (
        "["
        + ",".join(
            ["9" * 256] * 2000
        )
        + "]"
    )

    with pytest.raises(
        JSONResourceLimitError
    ):

        validate(text)


def test_actual_source_path_limit():

    text = json.dumps({
        "a" * 700: {
            "b" * 700: {
                "c" * 700: 100,
            },
        },
    })

    with pytest.raises(
        JSONResourceLimitError
    ):

        validate(text)


# ============================================================
# INVALID FILE SECURITY
# ============================================================

@pytest.mark.parametrize(
    "filename,raw",
    [
        ("empty.json", b""),
        ("blank.json", b" "),
        ("blank.json", b"\n\t"),
        ("invalid.json", b"\xff\xfe\xff"),
        ("invalid.json", b"\x00"),
        ("receipt.exe", b'{"amount":100}'),
        ("receipt.bin", b'{"amount":100}'),
    ],
)
def test_invalid_files_rejected(
    filename,
    raw,
):

    with pytest.raises(
        DocumentValidationError
    ):

        validate_json_security(
            filename,
            raw,
        )


@pytest.mark.parametrize(
    "filename,raw",
    [
        ("receipt.txt", b"Refund pending"),
        ("receipt.csv", b"amount,currency\n100,USD"),
        ("receipt.xml", b"<receipt><amount>100</amount></receipt>"),
        ("receipt.html", b"<html><body>Refund pending</body></html>"),
    ],
)
def test_wrong_document_format(filename, raw):

    with pytest.raises(UnsupportedDocumentError):

        validate_json_security(
            filename,
            raw,
        )


# ============================================================
# PRE-PARSING SECURITY
# ============================================================

def test_no_complete_tree_parsing():

    original_loads = json.loads

    decoded_tokens = []

    def guarded_loads(
        value,
        *args,
        **kwargs,
    ):

        assert isinstance(value, str)

        assert value.startswith('"')

        assert value.endswith('"')

        decoded_tokens.append(value)

        return original_loads(
            value,
            *args,
            **kwargs,
        )

    with patch.object(
        security.json,
        "loads",
        side_effect=guarded_loads,
    ):

        report = validate(
            '{"refund":{"amount":150.50,'
            '"currency":"USD","items":[1,2,3]}}'
        )

    assert report.security_passed

    assert decoded_tokens


# ============================================================
# WARNING DEDUPLICATION
# ============================================================

def test_warning_deduplication():

    report = validate(
        r'["a\u200b","b\u200b","c\u200b"]'
    )

    codes = [
        warning.code
        for warning in report.warnings
    ]

    assert codes.count(
        "JSON_INVISIBLE_TEXT_CHARACTERS"
    ) == 1

    assert codes.count(
        "JSON_AUTHENTICITY_NOT_VERIFIED"
    ) == 1


# ============================================================
# MANDATORY SECURITY INTEGRATION
# ============================================================

def test_security_called_before_parser():

    execution_order = []

    original_security = (
        extractor.validate_json_security
    )

    original_parser = (
        extractor.parse_json_document
    )

    def tracked_security(*args, **kwargs):

        execution_order.append("security")

        return original_security(
            *args,
            **kwargs,
        )

    def tracked_parser(*args, **kwargs):

        execution_order.append("parser")

        return original_parser(
            *args,
            **kwargs,
        )

    with patch.object(
        extractor,
        "validate_json_security",
        side_effect=tracked_security,
    ):

        with patch.object(
            extractor,
            "parse_json_document",
            side_effect=tracked_parser,
        ):

            document = extract(
                '{"amount":150.50}'
            )

    assert execution_order == [
        "security",
        "parser",
    ]

    assert document.ready_for_analysis


# ============================================================
# UNSAFE DOCUMENT PARSER BLOCKING
# ============================================================

BLOCKED_DOCUMENTS = [
    (
        '{"amount":100,"amount":200}',
        "JSON_DUPLICATE_KEY",
    ),
    (
        r'{"caf\u00e9":1,"cafe\u0301":2}',
        "JSON_DUPLICATE_KEY",
    ),
    (
        '{"amount":NaN}',
        "INVALID_JSON_NUMBER",
    ),
    (
        '{"amount":Infinity}',
        "INVALID_JSON_NUMBER",
    ),
    (
        '{"amount":-Infinity}',
        "INVALID_JSON_NUMBER",
    ),
    (
        '{"amount":1e1001}',
        "INVALID_JSON_NUMBER",
    ),
    (
        '{"amount":1e-1001}',
        "INVALID_JSON_NUMBER",
    ),
    (
        '{"amount":01}',
        "INVALID_JSON_STRUCTURE",
    ),
    (
        '{"amount":}',
        "INVALID_JSON_STRUCTURE",
    ),
    (
        '{"amount":100,}',
        "INVALID_JSON_STRUCTURE",
    ),
    (
        r'{"status":"\ud800"}',
        "INVALID_JSON_STRUCTURE",
    ),
    (
        r'{"ref\u0000und":100}',
        "INVALID_JSON_STRUCTURE",
    ),
    (
        "[" * 65 + "0" + "]" * 65,
        "JSON_RESOURCE_LIMIT_EXCEEDED",
    ),
    (
        "9" * 257,
        "JSON_RESOURCE_LIMIT_EXCEEDED",
    ),
    (
        json.dumps(list(range(10001))),
        "JSON_RESOURCE_LIMIT_EXCEEDED",
    ),
    (
        json.dumps("a" * 50001),
        "JSON_RESOURCE_LIMIT_EXCEEDED",
    ),
]


@pytest.mark.parametrize(
    "text,error_code",
    BLOCKED_DOCUMENTS,
)
def test_unsafe_document_blocks_parser(
    text,
    error_code,
):

    with patch.object(
        extractor,
        "parse_json_document",
    ) as parser_mock:

        document = extract(text)

        parser_mock.assert_not_called()

    assert_failed(
        document,
        error_code,
    )


# ============================================================
# SECURITY REPORT INTEGRITY
# ============================================================

@pytest.mark.parametrize(
    "field,value",
    [
        ("security_passed", False),
        ("file_hash", "0" * 64),
        ("filename", "different.json"),
        ("file_size_bytes", 999),
        ("detected_encoding", "invalid"),
        ("root_type", "unknown"),
        ("total_nodes", 0),
        ("total_nodes", 100),
        ("total_objects", -1),
        ("total_arrays", -1),
        ("total_keys", -1),
        ("total_strings", 0),
        ("total_numbers", -1),
        ("total_booleans", -1),
        ("total_nulls", -1),
        ("total_string_characters", -1),
        ("total_number_characters", -1),
        ("maximum_depth", -1),
        ("maximum_object_keys", -1),
        ("maximum_array_items", -1),
    ],
)
def test_tampered_security_report(
    field,
    value,
):

    raw = b'{"amount":150.50}'

    valid_report = validate_json_security(
        "sample.json",
        raw,
    )

    tampered_report = replace(
        valid_report,
        **{field: value},
    )

    with patch.object(
        extractor,
        "validate_json_security",
        return_value=tampered_report,
    ):

        with patch.object(
            extractor,
            "parse_json_document",
        ) as parser_mock:

            document = extract_json_document(
                "sample.json",
                raw,
            )

            parser_mock.assert_not_called()

    assert_failed(
        document,
        "JSON_SECURITY_VALIDATION_FAILED",
    )


@pytest.mark.parametrize(
    "report",
    [
        None,
        {},
        [],
        True,
        "invalid-report",
    ],
)
def test_invalid_report_objects(report):

    with patch.object(
        extractor,
        "validate_json_security",
        return_value=report,
    ):

        with patch.object(
            extractor,
            "parse_json_document",
        ) as parser_mock:

            document = extract(
                '{"amount":100}'
            )

            parser_mock.assert_not_called()

    assert_failed(
        document,
        "JSON_SECURITY_VALIDATION_FAILED",
    )


@pytest.mark.parametrize(
    "field,value",
    [
        ("total_nodes", 20001),
        ("maximum_depth", 65),
        ("maximum_object_keys", 5001),
        ("maximum_array_items", 10001),
    ],
)
def test_security_report_resource_limits(
    field,
    value,
):

    report = validate(
        '{"amount":100}'
    )

    report = replace(
        report,
        **{field: value},
    )

    with patch.object(
        extractor,
        "validate_json_security",
        return_value=report,
    ):

        with patch.object(
            extractor,
            "parse_json_document",
        ) as parser_mock:

            document = extract(
                '{"amount":100}'
            )

            parser_mock.assert_not_called()

    assert_failed(
        document,
        "JSON_RESOURCE_LIMIT_EXCEEDED",
    )


# ============================================================
# SECURITY ENGINE FAILURE HANDLING
# ============================================================

@pytest.mark.parametrize(
    "error,error_code",
    [
        (
            JSONSecurityError(
                "Security failure"
            ),
            "JSON_SECURITY_VALIDATION_FAILED",
        ),
        (
            RuntimeError(
                "Unexpected failure"
            ),
            "JSON_EXTRACTION_FAILED",
        ),
        (
            ValueError(
                "Invalid internal state"
            ),
            "JSON_EXTRACTION_FAILED",
        ),
    ],
)
def test_security_engine_failure(
    error,
    error_code,
):

    with patch.object(
        extractor,
        "validate_json_security",
        side_effect=error,
    ):

        with patch.object(
            extractor,
            "parse_json_document",
        ) as parser_mock:

            document = extract(
                '{"amount":100}'
            )

            parser_mock.assert_not_called()

    assert_failed(
        document,
        error_code,
    )


# ============================================================
# PARSER CONSISTENCY
# ============================================================

@pytest.mark.parametrize(
    "parsed_value",
    [
        [],
        {},
        None,
        True,
        "incorrect",
        {"a": None, "b": None},
    ],
)
def test_parser_consistency_failure(
    parsed_value,
):

    with patch.object(
        extractor,
        "parse_json_document",
        return_value=parsed_value,
    ):

        document = extract(
            '{"amount":100}'
        )

    assert_failed(
        document,
        "JSON_SECURITY_VALIDATION_FAILED",
    )


# ============================================================
# EVIDENCE ELIGIBILITY
# ============================================================

@pytest.mark.parametrize(
    "text,error_code",
    BLOCKED_DOCUMENTS,
)
def test_unsafe_evidence_rejected(
    text,
    error_code,
):

    with pytest.raises(
        JSONContentError
    ):

        extract_json_evidence(
            "receipt.json",
            text.encode("utf-8"),
        )


@pytest.mark.parametrize(
    "text",
    [
        r'{"status":"Pending\u200b"}',
        r'{"status":"Pending\u0000"}',
        json.dumps(list(range(501))),
        json.dumps({
            "description": "a" * 49999,
        }),
    ],
)
def test_partial_evidence_rejected(text):

    with pytest.raises(
        JSONContentError
    ):

        extract_json_evidence(
            "receipt.json",
            text.encode("utf-8"),
        )


def test_valid_evidence_security():

    raw = b'{"amount":150.50,"currency":"USD"}'

    evidence = extract_json_evidence(
        "receipt.json",
        raw,
        evidence_type=EvidenceType.RECEIPT,
    )

    assert evidence.extracted_text

    assert (
        evidence.evidence_type
        == EvidenceType.RECEIPT
    )

    assert evidence.metadata.file_hash == (
        hashlib.sha256(raw).hexdigest()
    )

    assert evidence.verified is False

    assert evidence.confidence == 0


# ============================================================
# OUTPUT LIMIT SECURITY
# ============================================================

def test_output_block_boundary():

    document = extract(
        json.dumps(list(range(500)))
    )

    assert document.ready_for_analysis

    assert len(
        document.content_blocks
    ) == 500


def test_output_block_limit():

    document = extract(
        json.dumps(list(range(501)))
    )

    assert document.status == DocumentStatus.PARTIAL

    assert document.truncated

    assert not document.ready_for_analysis

    assert len(
        document.content_blocks
    ) == 500

    assert (
        "JSON_EXTRACTION_LIMIT_REACHED"
        in warning_codes(document)
    )


def test_output_character_limit():

    document = extract(
        json.dumps({
            "description": "a" * 49999,
        })
    )

    assert document.status == DocumentStatus.PARTIAL

    assert document.truncated

    assert not document.ready_for_analysis

    assert len(
        document.extracted_text
    ) <= 50000


# ============================================================
# FINAL SECURITY INTEGRATION
# ============================================================

def test_json_security_integration_report():

    raw = (
        '{"transaction":{'
        '"reference":"000123",'
        '"amount":12.345,'
        '"currency":"KWD",'
        '"status":"Refund pending"'
        '}}'
    ).encode("utf-8")

    report = validate_json_security(
        "transaction.json",
        raw,
    )

    document = extract_json_document(
        "transaction.json",
        raw,
    )

    assert report.security_passed

    assert document.ready_for_analysis

    assert report.file_hash == document.file_hash

    assert "000123" in document.extracted_text

    assert "12.345" in document.extracted_text

    assert "KWD" in document.extracted_text

    assert (
        "JSON_AUTHENTICITY_NOT_VERIFIED"
        in warning_codes(document)
    )

    assert document.failure is None