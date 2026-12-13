from dataclasses import FrozenInstanceError, replace
from hashlib import sha256
from unittest.mock import patch

import pytest

import backend.services.xml_security as security
import backend.services.xml_extractor as extractor

from backend.services.xml_security import (
    XMLSecurityError,
    XMLSecurityReport,
    validate_xml_security,
)

from backend.services.document_validator import (
    DocumentValidationError,
    UnsafeDocumentError,
    validate_document,
)

from backend.services.xml_extractor import (
    XMLContentError,
    extract_xml_document,
    extract_xml_evidence,
)

from backend.models.document import (
    DocumentFormat,
    DocumentStatus,
)


# ============================================================
# TEST FIXTURES
# ============================================================

VALID_XML = (
    b'<receipt id="001">'
    b"<amount>150.25</amount>"
    b"<currency>USD</currency>"
    b"</receipt>"
)


def validate(content, filename="receipt.xml"):

    return validate_xml_security(
        filename=filename,
        file_bytes=content,
    )


def warning_codes(report):

    return {
        warning.code
        for warning in report.warnings
    }


# ============================================================
# VALID XML DOCUMENTS
# ============================================================

@pytest.mark.parametrize(
    "content",
    [
        b"<r/>",
        b"<r></r>",
        b"<r>Receipt</r>",
        b"<r><a/></r>",
        b"<r><a><b/></a></r>",
        b"<r><a>1</a><a>2</a></r>",
        b'<r id="001"/>',
        b'<r id="001" currency="USD"/>',
        b"<r>Before<a>Inside</a>After</r>",
        b"<r><![CDATA[Amount < 500]]></r>",
        b"<r>&amp;</r>",
        b"<r>&lt;</r>",
        b"<r>&gt;</r>",
        b"<r>&quot;</r>",
        b"<r>&apos;</r>",
        b"<r>&#65;</r>",
        b"<r>&#x41;</r>",
        b'<?xml version="1.0"?><r/>',
        b'<?xml version="1.0" encoding="UTF-8"?><r/>',
        b"<r>\n\tReceipt\n</r>",
        b" \n<r/>\n ",
        b'<r xmlns="urn:receipt"/>',
        b'<x:r xmlns:x="urn:receipt"/>',
        b'<r xmlns:x="urn:test" x:id="001"/>',
        b'<r xml:lang="en"/>',
        b'<r xml:space="preserve"> A </r>',
        b"<r><!-- comment --></r>",
        b"<?custom instruction?><r/>",
        b"<r><?custom instruction?></r>",
        b'<r href="#receipt"/>',
    ],
)
def test_valid_xml_documents(content):

    report = validate(content)

    assert isinstance(
        report,
        XMLSecurityReport,
    )

    assert report.security_passed is True
    assert report.total_elements >= 1
    assert report.maximum_depth >= 1
    assert report.file_size_bytes == len(content)


# ============================================================
# MALFORMED XML DOCUMENTS
# ============================================================

@pytest.mark.parametrize(
    "content",
    [
        b"",
        b" ",
        b"\n\t",
        b"not XML",
        b"<",
        b"<r",
        b"<r>",
        b"</r>",
        b"<r><a></r>",
        b"<r></a>",
        b"<r/><a/>",
        b"<r/>extra",
        b"extra<r/>",
        b"<r><a>",
        b'<r id="1" id="2"/>',
        b"<r id=1/>",
        b'<r id="1/>',
        b"<r>&unknown;</r>",
        b"<r>&</r>",
        b"<r>&#0;</r>",
        b"<r>&#xD800;</r>",
        b"<r>&#x110000;</r>",
        b"<r>\x00</r>",
        b"<r>\x01</r>",
        b"<r>\xff</r>",
        b"<r><!-- invalid -- comment --></r>",
        b"<r><![CDATA[unfinished</r>",
        b"<x:r/>",
        b"<r xmlns:x=''><x:a/></r>",
        b'<?xml version="1.1"?><r/>',
    ],
)
def test_malformed_xml_rejected(content):

    with pytest.raises(DocumentValidationError):

        validate(content)


# ============================================================
# DTD AND ENTITY SECURITY
# ============================================================

@pytest.mark.parametrize(
    "content",
    [
        b"<!DOCTYPE r><r/>",

        b'<!DOCTYPE r SYSTEM "external.dtd"><r/>',

        (
            b'<!DOCTYPE r PUBLIC '
            b'"example" "external.dtd"><r/>'
        ),

        (
            b'<!DOCTYPE r [<!ENTITY x "test">]>'
            b"<r>&x;</r>"
        ),

        (
            b'<!DOCTYPE r ['
            b'<!ENTITY x SYSTEM "file:///secret.txt">'
            b"]><r>&x;</r>"
        ),

        (
            b'<!DOCTYPE r ['
            b'<!ENTITY x SYSTEM "https://example.com/x">'
            b"]><r>&x;</r>"
        ),

        (
            b'<!DOCTYPE r ['
            b'<!ENTITY % x SYSTEM "external.dtd">'
            b"%x;]><r/>"
        ),

        (
            b'<!DOCTYPE r ['
            b'<!ENTITY a "1234567890">'
            b'<!ENTITY b "&a;&a;&a;&a;">'
            b"]><r>&b;</r>"
        ),

        (
            b'<!DOCTYPE r ['
            b'<!NOTATION x SYSTEM "external">'
            b"]><r/>"
        ),
    ],
)
def test_dtd_and_entities_rejected(content):

    with pytest.raises(XMLSecurityError):

        validate(content)


# ============================================================
# UNSAFE URI SECURITY
# ============================================================

@pytest.mark.parametrize(
    "uri",
    [
        "javascript:alert(1)",
        "JAVASCRIPT:alert(1)",
        "JavaScript:alert(1)",
        "vbscript:example",
        "file:///secret.txt",
        "FILE:///secret.txt",
        "data:text/plain,test",
        "blob:https://example.com/test",
        "filesystem:https://example.com/test",
        "java&#x09;script:alert(1)",
        "java&#x0A;script:alert(1)",
        "java&#x0D;script:alert(1)",
        "java&#x200B;script:alert(1)",
    ],
)
@pytest.mark.parametrize(
    "attribute",
    [
        "href",
        "src",
        "url",
        "uri",
        "action",
        "poster",
        "background",
    ],
)
def test_unsafe_resource_uri_rejected(
    uri,
    attribute,
):

    content = (
        f'<r {attribute}="{uri}"/>'
    ).encode("utf-8")

    with pytest.raises(XMLSecurityError):

        validate(content)


# ============================================================
# EXTERNAL RESOURCE REFERENCES
# ============================================================

@pytest.mark.parametrize(
    "uri",
    [
        "https://example.com",
        "http://example.com",
        "https://example.com/receipt.xml",
        "relative.xml",
        "../receipt.xml",
        "//example.com/receipt.xml",
    ],
)
def test_external_resources_not_loaded(uri):

    content = (
        f'<r href="{uri}"/>'
    ).encode("utf-8")

    report = validate(content)

    assert report.security_passed
    assert report.external_resources_detected

    assert (
        "XML_EXTERNAL_RESOURCE_NOT_LOADED"
        in warning_codes(report)
    )


@pytest.mark.parametrize(
    "reference",
    [
        "#receipt",
        "#invoice",
        "#transaction001",
    ],
)
def test_internal_references(reference):

    content = (
        f'<r href="{reference}"/>'
    ).encode("utf-8")

    report = validate(content)

    assert report.security_passed
    assert not report.external_resources_detected


# ============================================================
# XINCLUDE SECURITY
# ============================================================

@pytest.mark.parametrize(
    "content",
    [
        (
            b'<r xmlns:xi="http://www.w3.org/2001/XInclude">'
            b'<xi:include href="secret.xml"/>'
            b"</r>"
        ),

        (
            b'<r xmlns:x="http://www.w3.org/2001/XInclude">'
            b'<x:include href="secret.xml"/>'
            b"</r>"
        ),

        (
            b'<include xmlns="http://www.w3.org/2001/XInclude" '
            b'href="secret.xml"/>'
        ),

        (
            b'<r xmlns:xi="http://www.w3.org/2001/XInclude">'
            b"<xi:fallback/>"
            b"</r>"
        ),
    ],
)
def test_xinclude_rejected(content):

    with pytest.raises(XMLSecurityError):

        validate(content)


# ============================================================
# PROCESSING INSTRUCTIONS
# ============================================================

@pytest.mark.parametrize(
    "content",
    [
        b'<?xml-stylesheet href="style.xsl"?><r/>',

        (
            b'<?xml-stylesheet type="text/xsl" '
            b'href="https://example.com/style.xsl"?>'
            b"<r/>"
        ),

        b"<r><?xml-stylesheet href='style.xsl'?></r>",
    ],
)
def test_external_stylesheets_rejected(content):

    with pytest.raises(XMLSecurityError):

        validate(content)


@pytest.mark.parametrize(
    "content",
    [
        b"<?custom instruction?><r/>",
        b"<r><?custom instruction?></r>",
        b"<r/><?custom instruction?>",
    ],
)
def test_inert_processing_instructions(content):

    report = validate(content)

    assert report.security_passed
    assert report.processing_instructions == 1

    assert (
        "XML_PROCESSING_INSTRUCTION_NOT_EXECUTED"
        in warning_codes(report)
    )


# ============================================================
# INTERNATIONAL CURRENCY SUPPORT
# ============================================================

@pytest.mark.parametrize(
    "currency,amount",
    [
        ("USD", "150.25"),
        ("EUR", "125.50"),
        ("GBP", "99.99"),
        ("INR", "1500.00"),
        ("JPY", "5000"),
        ("KRW", "10000"),
        ("CNY", "250.50"),
        ("AUD", "120.25"),
        ("CAD", "200.00"),
        ("CHF", "89.95"),
        ("SGD", "150.00"),
        ("HKD", "300.50"),
        ("AED", "250.00"),
        ("SAR", "100.00"),
        ("KWD", "12.345"),
        ("BHD", "15.250"),
        ("OMR", "20.125"),
        ("JOD", "30.750"),
        ("TND", "45.125"),
        ("BRL", "200.50"),
        ("MXN", "300.25"),
        ("ZAR", "150.00"),
        ("NZD", "120.00"),
        ("SEK", "500.50"),
        ("NOK", "450.25"),
        ("DKK", "350.00"),
        ("PLN", "200.00"),
        ("TRY", "750.50"),
        ("THB", "1500.00"),
        ("VND", "500000"),
    ],
)
def test_international_currencies(
    currency,
    amount,
):

    content = (
        "<receipt>"
        f"<currency>{currency}</currency>"
        f"<amount>{amount}</amount>"
        "</receipt>"
    ).encode("utf-8")

    report = validate(content)

    assert report.security_passed
    assert report.total_elements == 3

    document = extract_xml_document(
        "receipt.xml",
        content,
    )

    assert document.ready_for_analysis
    assert currency in document.extracted_text
    assert amount in document.extracted_text


# ============================================================
# MULTILINGUAL XML SUPPORT
# ============================================================

@pytest.mark.parametrize(
    "text",
    [
        "English receipt",
        "\u0ba4\u0bae\u0bbf\u0bb4\u0bcd",
        "\u0939\u093f\u0928\u094d\u0926\u0940",
        "\u0c24\u0c46\u0c32\u0c41\u0c17\u0c41",
        "\u0c95\u0ca8\u0ccd\u0ca8\u0ca1",
        "\u0d2e\u0d32\u0d2f\u0d3e\u0d33\u0d02",
        "\u09ac\u09be\u0982\u09b2\u09be",
        "\u65e5\u672c\u8a9e",
        "\u4e2d\u6587",
        "\ud55c\uad6d\uc5b4",
        "\u0627\u0644\u0639\u0631\u0628\u064a\u0629",
        "\u05e2\u05d1\u05e8\u05d9\u05ea",
        "\u0420\u0443\u0441\u0441\u043a\u0438\u0439",
        "\u0395\u03bb\u03bb\u03b7\u03bd\u03b9\u03ba\u03ac",
        "Fran\u00e7ais",
        "Espa\u00f1ol",
        "Portugu\u00eas",
        "Deutsch",
        "Italiano",
        "T\u00fcrk\u00e7e",
        "Ti\u1ebfng Vi\u1ec7t",
        "\u0e44\u0e17\u0e22",
        "\u10e5\u10d0\u10e0\u10d7\u10e3\u10da\u10d8",
        "\u0531\u0580\u0574\u0565\u0576\u0565\u0580\u0565\u0576",
        "\U0001f4b3 Receipt",
    ],
)
@pytest.mark.parametrize(
    "encoding",
    [
        "utf-8",
        "utf-8-sig",
        "utf-16",
    ],
)
def test_multilingual_xml(
    text,
    encoding,
):

    content = (
        f"<receipt>{text}</receipt>"
    ).encode(encoding)

    report = validate(content)

    assert report.security_passed

    document = extract_xml_document(
        "receipt.xml",
        content,
    )

    assert document.ready_for_analysis
    assert text in document.extracted_text


# ============================================================
# XML NAMESPACE SUPPORT
# ============================================================

@pytest.mark.parametrize(
    "content,expected_root",
    [
        (
            b"<receipt/>",
            "receipt",
        ),

        (
            b'<receipt xmlns="urn:test"/>',
            "{urn:test}receipt",
        ),

        (
            b'<x:receipt xmlns:x="urn:test"/>',
            "{urn:test}receipt",
        ),

        (
            b'<a:r xmlns:a="urn:a" xmlns:b="urn:b"/>',
            "{urn:a}r",
        ),

        (
            b'<r xmlns="https://example.com/schema"/>',
            "{https://example.com/schema}r",
        ),
    ],
)
def test_namespace_root_names(
    content,
    expected_root,
):

    report = validate(content)

    assert report.root_tag == expected_root
    assert report.security_passed


def test_namespace_declaration_count():

    report = validate(
        b'<r xmlns:a="urn:a" xmlns:b="urn:b"/>'
    )

    assert report.namespace_declarations == 2

    assert set(report.unique_namespaces) == {
        "urn:a",
        "urn:b",
    }


def test_namespace_is_not_external_resource():

    report = validate(
        b'<r xmlns="https://example.com/schema"/>'
    )

    assert not report.external_resources_detected


# ============================================================
# UNICODE SECURITY WARNINGS
# ============================================================

@pytest.mark.parametrize(
    "character",
    [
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
        "\u2060",
        "\u2066",
        "\u2067",
        "\u2068",
        "\u2069",
        "\ufeff",
    ],
)
def test_invisible_unicode_warning(character):

    content = (
        f"<r>100{character}USD</r>"
    ).encode("utf-8")

    report = validate(content)

    assert report.security_passed
    assert report.invisible_characters_detected

    assert (
        "XML_INVISIBLE_TEXT_CHARACTERS"
        in warning_codes(report)
    )


@pytest.mark.parametrize(
    "character",
    [
        "\u007f",
        "\u0080",
        "\u0081",
        "\u0085",
        "\u009f",
    ],
)
def test_control_character_warning(character):

    content = (
        f"<r>100{character}USD</r>"
    ).encode("utf-8")

    report = validate(content)

    assert report.security_passed
    assert report.unsafe_controls_detected

    assert (
        "XML_UNSAFE_TEXT_CONTROLS"
        in warning_codes(report)
    )


# ============================================================
# COMMENT SECURITY
# ============================================================

@pytest.mark.parametrize(
    "content,count",
    [
        (b"<r><!-- one --></r>", 1),

        (
            b"<r><!-- one --><!-- two --></r>",
            2,
        ),

        (
            b"<!-- before --><r/><!-- after -->",
            2,
        ),
    ],
)
def test_xml_comments(content, count):

    report = validate(content)

    assert report.total_comments == count

    assert (
        "XML_COMMENTS_NOT_EXTRACTED"
        in warning_codes(report)
    )


# ============================================================
# DIGITAL SIGNATURE DETECTION
# ============================================================

@pytest.mark.parametrize(
    "content",
    [
        (
            b'<r xmlns:ds="http://www.w3.org/2000/09/xmldsig#">'
            b"<ds:Signature/>"
            b"</r>"
        ),

        (
            b'<Signature xmlns="http://www.w3.org/2000/09/xmldsig#"/>'
        ),

        (
            b'<r xmlns:x="http://www.w3.org/2000/09/xmldsig#">'
            b"<x:Signature/>"
            b"</r>"
        ),
    ],
)
def test_digital_signature_detection(content):

    report = validate(content)

    assert report.security_passed
    assert report.digital_signature_detected

    assert (
        "XML_DIGITAL_SIGNATURE_NOT_VERIFIED"
        in warning_codes(report)
    )


def test_signature_name_without_namespace():

    report = validate(
        b"<r><Signature/></r>"
    )

    assert not report.digital_signature_detected


# ============================================================
# SECURITY REPORT ACCURACY
# ============================================================

def test_security_report_metadata():

    report = validate(VALID_XML)

    assert report.filename == "receipt.xml"

    assert report.file_hash == (
        sha256(VALID_XML).hexdigest()
    )

    assert report.file_size_bytes == len(VALID_XML)
    assert report.root_tag == "receipt"
    assert report.total_elements == 3
    assert report.maximum_depth == 2
    assert report.total_attributes == 1
    assert report.maximum_attributes_per_element == 1
    assert report.total_text_characters == 12


def test_security_report_is_immutable():

    report = validate(VALID_XML)

    with pytest.raises(FrozenInstanceError):

        report.security_passed = False


def test_security_report_authenticity_warning():

    report = validate(b"<r/>")

    assert (
        "XML_AUTHENTICITY_NOT_VERIFIED"
        in warning_codes(report)
    )


def test_security_report_warning_collection():

    report = validate(
        b"<r><!-- comment --></r>"
    )

    assert isinstance(
        report.warnings,
        tuple,
    )


def test_security_report_deterministic_hash():

    first = validate(VALID_XML)
    second = validate(VALID_XML)

    assert first.file_hash == second.file_hash


def test_different_documents_different_hashes():

    first = validate(b"<r>100</r>")
    second = validate(b"<r>200</r>")

    assert first.file_hash != second.file_hash


# ============================================================
# RESOURCE LIMITS
# ============================================================

@pytest.mark.parametrize(
    "depth",
    [
        1,
        2,
        10,
        32,
        63,
        64,
    ],
)
def test_allowed_xml_depth(depth):

    content = (
        b"<r>" * depth
        + b"</r>" * depth
    )

    report = validate(content)

    assert report.maximum_depth == depth


@pytest.mark.parametrize(
    "depth",
    [
        65,
        66,
        100,
        200,
        500,
    ],
)
def test_excessive_xml_depth(depth):

    content = (
        b"<r>" * depth
        + b"</r>" * depth
    )

    with pytest.raises(XMLSecurityError):

        validate(content)


@pytest.mark.parametrize(
    "count",
    [
        1,
        10,
        50,
        99,
        100,
    ],
)
def test_allowed_attribute_count(count):

    attributes = " ".join(
        f'a{i}="1"'
        for i in range(count)
    )

    content = (
        f"<r {attributes}/>"
    ).encode("utf-8")

    report = validate(content)

    assert report.total_attributes == count


@pytest.mark.parametrize(
    "count",
    [
        101,
        110,
        150,
        200,
    ],
)
def test_excessive_attribute_count(count):

    attributes = " ".join(
        f'a{i}="1"'
        for i in range(count)
    )

    content = (
        f"<r {attributes}/>"
    ).encode("utf-8")

    with pytest.raises(XMLSecurityError):

        validate(content)


@pytest.mark.parametrize(
    "length",
    [
        1,
        100,
        1000,
        49999,
        50000,
    ],
)
def test_allowed_text_length(length):

    content = (
        b"<r>"
        + b"A" * length
        + b"</r>"
    )

    report = validate(content)

    assert report.total_text_characters == length


@pytest.mark.parametrize(
    "length",
    [
        50001,
        60000,
        100000,
    ],
)
def test_excessive_text_length(length):

    content = (
        b"<r>"
        + b"A" * length
        + b"</r>"
    )

    with pytest.raises(XMLSecurityError):

        validate(content)


@pytest.mark.parametrize(
    "length",
    [
        1,
        100,
        1000,
        10000,
    ],
)
def test_allowed_attribute_length(length):

    content = (
        b'<r value="'
        + b"A" * length
        + b'"/>'
    )

    report = validate(content)

    assert report.total_text_characters == length


@pytest.mark.parametrize(
    "length",
    [
        10001,
        15000,
        20000,
    ],
)
def test_excessive_attribute_length(length):

    content = (
        b'<r value="'
        + b"A" * length
        + b'"/>'
    )

    with pytest.raises(XMLSecurityError):

        validate(content)


@pytest.mark.parametrize(
    "limit_name,limit,content",
    [
        (
            "MAX_XML_ELEMENTS",
            2,
            b"<r><a/><b/></r>",
        ),

        (
            "MAX_XML_DEPTH",
            2,
            b"<r><a><b/></a></r>",
        ),

        (
            "MAX_TOTAL_ATTRIBUTES",
            2,
            b'<r a="1"><b c="2" d="3"/></r>',
        ),

        (
            "MAX_ATTRIBUTES_PER_ELEMENT",
            1,
            b'<r a="1" b="2"/>',
        ),

        (
            "MAX_TOTAL_TEXT_CHARACTERS",
            3,
            b"<r>1234</r>",
        ),

        (
            "MAX_TAG_CHARACTERS",
            3,
            b"<receipt/>",
        ),

        (
            "MAX_SOURCE_PATH_CHARACTERS",
            5,
            b"<receipt/>",
        ),
    ],
)
def test_configured_resource_limits(
    monkeypatch,
    limit_name,
    limit,
    content,
):

    monkeypatch.setattr(
        security,
        limit_name,
        limit,
    )

    with pytest.raises(XMLSecurityError):

        validate(content)


# ============================================================
# FILE INPUT VALIDATION
# ============================================================

@pytest.mark.parametrize(
    "filename",
    [
        "",
        ".",
        "..",
        "receipt.pdf",
        "receipt.json",
        "receipt.xml.exe",
        "receipt\x00.xml",
        "receipt\n.xml",
        "receipt?.xml",
        "receipt*.xml",
        "receipt|.xml",
        "receipt<.xml",
        "receipt>.xml",
        "receipt.xml.",
        "a" * 256 + ".xml",
    ],
)
def test_invalid_filenames(filename):

    with pytest.raises(DocumentValidationError):

        validate(
            VALID_XML,
            filename,
        )


@pytest.mark.parametrize(
    "filename",
    [
        "receipt.xml",
        "receipt.XML",
        "invoice.Xml",
        "refund confirmation.xml",
        "\u0ba4\u0bae\u0bbf\u0bb4\u0bcd.xml",
        "\u65e5\u672c\u8a9e.xml",
    ],
)
def test_valid_filenames(filename):

    report = validate(
        VALID_XML,
        filename,
    )

    assert report.security_passed


@pytest.mark.parametrize(
    "content",
    [
        None,
        "",
        "<r/>",
        123,
        [],
        {},
        bytearray(b"<r/>"),
    ],
)
def test_invalid_file_content_types(content):

    with pytest.raises(DocumentValidationError):

        validate(content)


# ============================================================
# UNIVERSAL VALIDATOR INTEGRATION
# ============================================================

def test_validator_accepts_safe_xml():

    result = validate_document(
        "receipt.xml",
        VALID_XML,
    )

    assert result.validation_passed

    assert (
        result.document_format
        == DocumentFormat.XML
    )


@pytest.mark.parametrize(
    "content",
    [
        b"<!DOCTYPE r><r/>",

        b'<r href="javascript:alert(1)"/>',

        b'<r href="file:///secret.txt"/>',

        b'<r src="data:text/plain,test"/>',

        b'<?xml-stylesheet href="style.xsl"?><r/>',

        (
            b'<r xmlns:xi="http://www.w3.org/2001/XInclude">'
            b'<xi:include href="secret.xml"/>'
            b"</r>"
        ),

        b"<r>" * 65 + b"</r>" * 65,
    ],
)
def test_validator_rejects_unsafe_xml(content):

    with pytest.raises(DocumentValidationError):

        validate_document(
            "receipt.xml",
            content,
        )


@pytest.mark.parametrize(
    "changes",
    [
        {"security_passed": False},
        {"filename": "different.xml"},
        {"file_hash": "invalid-hash"},
        {"file_size_bytes": 999999},
    ],
)
def test_validator_rejects_tampered_report(changes):

    report = replace(
        validate(VALID_XML),
        **changes,
    )

    with patch(
        "backend.services.xml_security.validate_xml_security",
        return_value=report,
    ):

        with pytest.raises(UnsafeDocumentError):

            validate_document(
                "receipt.xml",
                VALID_XML,
            )


# ============================================================
# EXTRACTOR SECURITY INTEGRATION
# ============================================================

@pytest.mark.parametrize(
    "content",
    [
        b"<r/>",
        b"<r><amount>100</amount></r>",
        b'<r id="001"/>',
        b"<r>Before<a/>After</r>",
        b"<r><![CDATA[Receipt]]></r>",
        b'<r xmlns="urn:test"/>',
        b'<r href="#receipt"/>',
        b'<r href="https://example.com"/>',
    ],
)
def test_completed_documents_are_eligible(content):

    document = extract_xml_document(
        "receipt.xml",
        content,
    )

    assert (
        document.status
        == DocumentStatus.COMPLETED
    )

    assert document.ready_for_analysis
    assert document.metadata.extraction_complete

    evidence = extract_xml_evidence(
        "receipt.xml",
        content,
    )

    assert evidence.extracted_text
    assert evidence.verified is False


@pytest.mark.parametrize(
    "content,expected_warning",
    [
        (
            b"<r><!-- comment --></r>",
            "XML_COMMENTS_NOT_EXTRACTED",
        ),

        (
            b"<?custom instruction?><r/>",
            "XML_PROCESSING_INSTRUCTION_NOT_EXECUTED",
        ),

        (
            "<r>100\u200bUSD</r>".encode("utf-8"),
            "XML_INVISIBLE_TEXT_CHARACTERS",
        ),

        (
            "<r>100\u007fUSD</r>".encode("utf-8"),
            "XML_UNSAFE_TEXT_CONTROLS",
        ),

        (
            b'<r xmlns:ds="http://www.w3.org/2000/09/xmldsig#">'
            b"<ds:Signature/></r>",
            "XML_DIGITAL_SIGNATURE_NOT_VERIFIED",
        ),

        (
            b"<r>" + b"<item>100</item>" * 600 + b"</r>",
            "XML_EXTRACTION_LIMIT_REACHED",
        ),
    ],
)
def test_partial_documents_are_not_eligible(
    content,
    expected_warning,
):

    document = extract_xml_document(
        "receipt.xml",
        content,
    )

    assert (
        document.status
        == DocumentStatus.PARTIAL
    )

    assert not document.ready_for_analysis
    assert not document.metadata.extraction_complete

    assert expected_warning in {
        warning.code
        for warning in document.warnings
    }

    with pytest.raises(XMLContentError):

        extract_xml_evidence(
            "receipt.xml",
            content,
        )


def test_external_resource_warning_propagation():

    document = extract_xml_document(
        "receipt.xml",
        b'<r href="https://example.com"/>',
    )

    assert document.ready_for_analysis

    assert (
        "XML_EXTERNAL_RESOURCE_NOT_LOADED"
        in {
            warning.code
            for warning in document.warnings
        }
    )

    assert document.metadata.warnings
    assert document.metadata.uncertainties


# ============================================================
# SECURITY REPORT TAMPERING
# ============================================================

@pytest.mark.parametrize(
    "changes",
    [
        {"security_passed": False},
        {"filename": "different.xml"},
        {"file_hash": "invalid-hash"},
        {"file_size_bytes": 999999},
        {"root_tag": ""},
        {"total_elements": 0},
        {"maximum_depth": 0},
        {"total_attributes": -1},
        {"total_text_characters": -1},
        {"maximum_attributes_per_element": -1},
        {"maximum_depth": 999},
        {"maximum_attributes_per_element": 999},
    ],
)
def test_extractor_rejects_invalid_report(changes):

    report = replace(
        validate(VALID_XML),
        **changes,
    )

    with patch.object(
        extractor,
        "validate_xml_security",
        return_value=report,
    ):

        with pytest.raises(UnsafeDocumentError):

            extract_xml_document(
                "receipt.xml",
                VALID_XML,
            )


@pytest.mark.parametrize(
    "changes",
    [
        {"root_tag": "different"},
        {"total_elements": 4},
        {"maximum_depth": 3},
        {"total_attributes": 2},
        {"total_text_characters": 999},
        {"maximum_attributes_per_element": 0},
    ],
)
def test_extraction_integrity_mismatch(changes):

    report = replace(
        validate(VALID_XML),
        **changes,
    )

    with patch.object(
        extractor,
        "validate_xml_security",
        return_value=report,
    ):

        document = extract_xml_document(
            "receipt.xml",
            VALID_XML,
        )

    assert (
        document.status
        == DocumentStatus.FAILED
    )

    assert document.failure is not None

    assert (
        document.failure.error_code
        == "XML_SECURITY_VALIDATION_FAILED"
    )

    assert document.extracted_text == ""
    assert document.content_blocks == []
    assert not document.ready_for_analysis


# ============================================================
# SECURITY GATE EXECUTION ORDER
# ============================================================

@pytest.mark.parametrize(
    "content",
    [
        b"<!DOCTYPE r><r/>",

        b'<r href="javascript:alert(1)"/>',

        b'<r href="file:///secret.txt"/>',

        b'<?xml-stylesheet href="style.xsl"?><r/>',

        b"<r>" * 65 + b"</r>" * 65,
    ],
)
def test_unsafe_xml_never_reaches_parser(content):

    with patch.object(
        extractor,
        "parse_xml_document",
    ) as parser:

        with pytest.raises(DocumentValidationError):

            extract_xml_document(
                "receipt.xml",
                content,
            )

        parser.assert_not_called()


def test_invalid_security_report_never_reaches_parser():

    report = replace(
        validate(VALID_XML),
        security_passed=False,
    )

    with patch.object(
        extractor,
        "validate_xml_security",
        return_value=report,
    ):

        with patch.object(
            extractor,
            "parse_xml_document",
        ) as parser:

            with pytest.raises(UnsafeDocumentError):

                extract_xml_document(
                    "receipt.xml",
                    VALID_XML,
                )

            parser.assert_not_called()


# ============================================================
# WARNING DEDUPLICATION
# ============================================================

def test_duplicate_security_warnings():

    content = (
        "<r>"
        "<a>100\u200bUSD</a>"
        "<b>200\u200bUSD</b>"
        "<c>300\u200bUSD</c>"
        "</r>"
    ).encode("utf-8")

    document = extract_xml_document(
        "receipt.xml",
        content,
    )

    codes = [
        warning.code
        for warning in document.warnings
    ]

    assert (
        codes.count(
            "XML_INVISIBLE_TEXT_CHARACTERS"
        ) == 1
    )


def test_authenticity_warning_not_duplicated():

    document = extract_xml_document(
        "receipt.xml",
        VALID_XML,
    )

    codes = [
        warning.code
        for warning in document.warnings
    ]

    assert (
        codes.count(
            "XML_AUTHENTICITY_NOT_VERIFIED"
        ) == 1
    )


# ============================================================
# FINAL EVIDENCE INTEGRITY
# ============================================================

def test_evidence_hash_preserved():

    evidence = extract_xml_evidence(
        "receipt.xml",
        VALID_XML,
    )

    assert evidence.metadata.file_hash == (
        sha256(VALID_XML).hexdigest()
    )


def test_evidence_authenticity_not_assumed():

    evidence = extract_xml_evidence(
        "receipt.xml",
        VALID_XML,
    )

    assert evidence.verified is False
    assert evidence.confidence == 0


def test_document_metadata_consistency():

    document = extract_xml_document(
        "receipt.xml",
        VALID_XML,
    )

    assert (
        document.file_hash
        == document.metadata.file_hash
    )

    assert (
        document.filename
        == document.metadata.original_filename
    )

    assert (
        document.file_size_bytes
        == len(VALID_XML)
    )


def test_security_engine_independent_of_tree_parser():

    with patch.object(
        extractor,
        "parse_xml_document",
        side_effect=AssertionError(
            "Tree parser must not be called."
        ),
    ):

        report = validate(VALID_XML)

    assert report.security_passed


def test_security_engine_independent_of_general_validator():

    with patch(
        "backend.services.document_validator.validate_document",
        side_effect=AssertionError(
            "General validator must not be called."
        ),
    ):

        report = validate(VALID_XML)

    assert report.security_passed