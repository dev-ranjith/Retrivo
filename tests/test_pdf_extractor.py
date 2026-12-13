
import hashlib
import json

from io import BytesIO

import pytest

from pypdf import PdfWriter
from pypdf.generic import (
    DictionaryObject,
    NameObject,
    DecodedStreamObject,
)

from backend.agents.state import EvidenceType

from backend.services.pdf_extractor import (
    MAX_FILE_SIZE_BYTES,
    MAX_PDF_PAGES,
    PDFValidationError,
    PDFExtractionError,
    PDFEncryptedError,
    PDFSizeLimitError,
    PDFPageLimitError,
    PDFNoTextError,
    validate_pdf_file,
    generate_pdf_hash,
    extract_pdf_text,
    extract_pdf_evidence,
)


# ============================================================
# SYNTHETIC PDF GENERATOR
# ============================================================

def create_pdf(
    page_texts,
    password=None,
):

    writer = PdfWriter()

    for text in page_texts:

        page = writer.add_blank_page(
            width=595,
            height=842,
        )

        if not text:

            continue

        font = DictionaryObject({

            NameObject("/Type"):
                NameObject("/Font"),

            NameObject("/Subtype"):
                NameObject("/Type1"),

            NameObject("/BaseFont"):
                NameObject("/Helvetica"),

        })

        page[NameObject("/Resources")] = (
            DictionaryObject({

                NameObject("/Font"):
                    DictionaryObject({

                        NameObject("/F1"): font

                    })

            })
        )

        commands = [
            "BT",
            "/F1 12 Tf",
            "50 780 Td",
            "16 TL",
        ]

        for index, line in enumerate(
            text.splitlines()
        ):

            escaped_line = (
                line.replace("\\", "\\\\")
                .replace("(", "\\(")
                .replace(")", "\\)")
            )

            if index > 0:

                commands.append("T*")

            commands.append(
                f"({escaped_line}) Tj"
            )

        commands.append("ET")

        stream = DecodedStreamObject()

        stream.set_data(
            "\n".join(commands).encode("ascii")
        )

        page.replace_contents(stream)

    if password:

        writer.encrypt(password)

    buffer = BytesIO()

    writer.write(buffer)

    return buffer.getvalue()


# ============================================================
# SYNTHETIC RECEIPT
# ============================================================

SAMPLE_RECEIPT = (
    "PAYMENT RECEIPT\n"
    "Merchant: Sample Store\n"
    "Order ID: TEST-2026-001\n"
    "Payment Date: 2026-12-01\n"
    "Amount Paid: INR 3000\n"
    "Payment Status: Successful"
)


SAMPLE_REFUND = (
    "REFUND CONFIRMATION\n"
    "Order ID: TEST-2026-001\n"
    "Refund Date: 2026-12-05\n"
    "Refund Amount: INR 1000\n"
    "Refund Status: Processed"
)


# ============================================================
# TEST 01: VALID PDF
# ============================================================

def test_valid_pdf():

    pdf = create_pdf([SAMPLE_RECEIPT])

    assert validate_pdf_file(
        pdf,
        "receipt.pdf",
    ) == "receipt.pdf"


# ============================================================
# TEST 02: EMPTY PDF CONTENT
# ============================================================

def test_empty_pdf_content():

    with pytest.raises(PDFValidationError):

        validate_pdf_file(
            b"",
            "empty.pdf",
        )


# ============================================================
# TEST 03: INVALID CONTENT TYPE
# ============================================================

def test_invalid_content_type():

    with pytest.raises(PDFValidationError):

        validate_pdf_file(
            "not bytes",
            "receipt.pdf",
        )


# ============================================================
# TEST 04: INVALID FILE EXTENSION
# ============================================================

def test_invalid_file_extension():

    pdf = create_pdf([SAMPLE_RECEIPT])

    with pytest.raises(PDFValidationError):

        validate_pdf_file(
            pdf,
            "receipt.txt",
        )


# ============================================================
# TEST 05: INVALID FILE SIGNATURE
# ============================================================

def test_invalid_file_signature():

    with pytest.raises(PDFValidationError):

        validate_pdf_file(
            b"This is not a PDF.",
            "receipt.pdf",
        )


# ============================================================
# TEST 06: CASE INSENSITIVE EXTENSION
# ============================================================

def test_case_insensitive_extension():

    pdf = create_pdf([SAMPLE_RECEIPT])

    assert validate_pdf_file(
        pdf,
        "RECEIPT.PDF",
    ) == "RECEIPT.PDF"


# ============================================================
# TEST 07: FILENAME PATH REMOVAL
# ============================================================

def test_filename_path_removal():

    pdf = create_pdf([SAMPLE_RECEIPT])

    filename = validate_pdf_file(
        pdf,
        r"C:\private\documents\receipt.pdf",
    )

    assert filename == "receipt.pdf"


# ============================================================
# TEST 08: INVALID FILENAME
# ============================================================

def test_invalid_filename():

    pdf = create_pdf([SAMPLE_RECEIPT])

    with pytest.raises(PDFValidationError):

        validate_pdf_file(
            pdf,
            "",
        )


# ============================================================
# TEST 09: FILE SIZE LIMIT
# ============================================================

def test_file_size_limit():

    oversized_pdf = (
        b"%PDF-"
        + b"0" * MAX_FILE_SIZE_BYTES
    )

    with pytest.raises(PDFSizeLimitError):

        validate_pdf_file(
            oversized_pdf,
            "large.pdf",
        )


# ============================================================
# TEST 10: SHA-256 FINGERPRINT
# ============================================================

def test_pdf_fingerprint():

    pdf = create_pdf([SAMPLE_RECEIPT])

    expected = hashlib.sha256(
        pdf
    ).hexdigest()

    assert generate_pdf_hash(pdf) == expected

    assert len(expected) == 64


# ============================================================
# TEST 11: RECEIPT TEXT EXTRACTION
# ============================================================

def test_receipt_text_extraction():

    pdf = create_pdf([SAMPLE_RECEIPT])

    result = extract_pdf_text(
        pdf,
        "receipt.pdf",
    )

    assert result.total_pages == 1

    assert result.pages_with_text == 1

    assert result.pages_without_text == 0

    assert not result.requires_ocr

    assert "INR 3000" in result.extracted_text

    assert "TEST-2026-001" in result.extracted_text

    assert "Sample Store" in result.extracted_text


# ============================================================
# TEST 12: MULTIPAGE EXTRACTION
# ============================================================

def test_multipage_extraction():

    pdf = create_pdf([
        SAMPLE_RECEIPT,
        SAMPLE_REFUND,
    ])

    result = extract_pdf_text(
        pdf,
        "transaction_documents.pdf",
    )

    assert result.total_pages == 2

    assert result.pages_with_text == 2

    assert "[Page 1]" in result.extracted_text

    assert "[Page 2]" in result.extracted_text

    assert "INR 3000" in result.extracted_text

    assert "INR 1000" in result.extracted_text


# ============================================================
# TEST 13: BLANK PDF DETECTION
# ============================================================

def test_blank_pdf_detection():

    pdf = create_pdf([""])

    result = extract_pdf_text(
        pdf,
        "blank.pdf",
    )

    assert result.total_pages == 1

    assert result.pages_with_text == 0

    assert result.pages_without_text == 1

    assert result.requires_ocr

    assert result.extracted_text == ""


# ============================================================
# TEST 14: PARTIALLY EXTRACTABLE PDF
# ============================================================

def test_partially_extractable_pdf():

    pdf = create_pdf([
        SAMPLE_RECEIPT,
        "",
    ])

    result = extract_pdf_text(
        pdf,
        "partial.pdf",
    )

    assert result.total_pages == 2

    assert result.pages_with_text == 1

    assert result.pages_without_text == 1

    assert result.requires_ocr

    assert len(result.warnings) >= 1


# ============================================================
# TEST 15: ENCRYPTED PDF
# ============================================================

def test_encrypted_pdf():

    pdf = create_pdf(
        [SAMPLE_RECEIPT],
        password="synthetic-password",
    )

    with pytest.raises(PDFEncryptedError):

        extract_pdf_text(
            pdf,
            "encrypted.pdf",
        )


# ============================================================
# TEST 16: CORRUPTED PDF
# ============================================================

def test_corrupted_pdf():

    corrupted = b"%PDF-1.7\nInvalid PDF content"

    with pytest.raises(PDFExtractionError):

        extract_pdf_text(
            corrupted,
            "corrupted.pdf",
        )


# ============================================================
# TEST 17: PAGE LIMIT
# ============================================================

def test_page_limit():

    pdf = create_pdf(
        [""] * (MAX_PDF_PAGES + 1)
    )

    with pytest.raises(PDFPageLimitError):

        extract_pdf_text(
            pdf,
            "too_many_pages.pdf",
        )


# ============================================================
# TEST 18: EXTRACTED TEXT LIMIT
# ============================================================

def test_extracted_text_limit():

    long_text = "\n".join(
        ["A" * 100] * 600
    )

    pdf = create_pdf([long_text])

    with pytest.raises(PDFSizeLimitError):

        extract_pdf_text(
            pdf,
            "large_text.pdf",
        )


# ============================================================
# TEST 19: PAGE METADATA
# ============================================================

def test_page_metadata():

    pdf = create_pdf([
        SAMPLE_RECEIPT,
        SAMPLE_REFUND,
    ])

    result = extract_pdf_text(
        pdf,
        "metadata.pdf",
    )

    assert len(result.pages) == 2

    assert result.pages[0].page_number == 1

    assert result.pages[1].page_number == 2

    for page in result.pages:

        assert page.has_text

        assert page.character_count == len(
            page.text
        )


# ============================================================
# TEST 20: CHARACTER COUNT
# ============================================================

def test_character_count():

    pdf = create_pdf([SAMPLE_RECEIPT])

    result = extract_pdf_text(
        pdf,
        "receipt.pdf",
    )

    assert result.character_count == len(
        result.extracted_text
    )


# ============================================================
# TEST 21: EVIDENCE CONVERSION
# ============================================================

def test_evidence_conversion():

    pdf = create_pdf([SAMPLE_RECEIPT])

    evidence = extract_pdf_evidence(
        pdf,
        "receipt.pdf",
        EvidenceType.RECEIPT,
    )

    assert evidence.evidence_type == (
        EvidenceType.RECEIPT
    )

    assert evidence.source_name == "receipt.pdf"

    assert "INR 3000" in evidence.extracted_text

    assert evidence.evidence_id.startswith("ev_")


# ============================================================
# TEST 22: EVIDENCE VERIFICATION DEFAULTS
# ============================================================

def test_evidence_verification_defaults():

    pdf = create_pdf([SAMPLE_RECEIPT])

    evidence = extract_pdf_evidence(
        pdf,
        "receipt.pdf",
        EvidenceType.RECEIPT,
    )

    assert evidence.verified is False

    assert evidence.confidence == 0.0

    assert evidence.extracted_facts == []


# ============================================================
# TEST 23: BLANK EVIDENCE REJECTION
# ============================================================

def test_blank_evidence_rejection():

    pdf = create_pdf([""])

    with pytest.raises(PDFNoTextError):

        extract_pdf_evidence(
            pdf,
            "blank.pdf",
        )


# ============================================================
# TEST 24: INCOMPLETE EVIDENCE REJECTION
# ============================================================

def test_incomplete_evidence_rejection():

    pdf = create_pdf([
        SAMPLE_RECEIPT,
        "",
    ])

    with pytest.raises(PDFNoTextError):

        extract_pdf_evidence(
            pdf,
            "partial.pdf",
        )


# ============================================================
# TEST 25: JSON SERIALIZATION
# ============================================================

def test_json_serialization():

    pdf = create_pdf([SAMPLE_RECEIPT])

    result = extract_pdf_text(
        pdf,
        "receipt.pdf",
    )

    serialized = result.model_dump_json()

    restored = json.loads(serialized)

    assert restored["filename"] == "receipt.pdf"

    assert restored["total_pages"] == 1

    assert restored["requires_ocr"] is False


# ============================================================
# TEST 26: PDF INTEGRATION REPORT
# ============================================================

def test_pdf_integration_report():

    pdf = create_pdf([
        SAMPLE_RECEIPT,
        SAMPLE_REFUND,
    ])

    result = extract_pdf_text(
        pdf,
        "synthetic_transaction.pdf",
    )

    evidence = extract_pdf_evidence(
        pdf,
        "synthetic_transaction.pdf",
        EvidenceType.RECEIPT,
    )

    report = {
        "project": "Retrivo",
        "component": "PDF Extraction Engine",
        "filename": result.filename,
        "file_size_bytes": result.file_size_bytes,
        "total_pages": result.total_pages,
        "pages_with_text": result.pages_with_text,
        "pages_without_text": result.pages_without_text,
        "extracted_characters": result.character_count,
        "requires_ocr": result.requires_ocr,
        "payment_text_detected": (
            "INR 3000" in result.extracted_text
        ),
        "refund_text_detected": (
            "INR 1000" in result.extracted_text
        ),
        "evidence_created": bool(
            evidence.evidence_id
        ),
        "evidence_verified": evidence.verified,
        "sha256_generated": (
            len(result.file_hash) == 64
        ),
        "ai_api_calls": 0,
        "documents_saved_to_disk": 0,
    }

    print("\nRETRIVO PDF EXTRACTION REPORT")

    print(json.dumps(report, indent=4))

    assert report["total_pages"] == 2

    assert report["pages_with_text"] == 2

    assert report["payment_text_detected"]

    assert report["refund_text_detected"]

    assert report["evidence_created"]

    assert not report["evidence_verified"]

    assert report["sha256_generated"]

    assert not report["requires_ocr"]
