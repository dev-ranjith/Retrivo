import hashlib
import json
import re
import time

from io import BytesIO

from PIL import Image, ImageDraw, ImageFont

from backend.services.scanned_pdf_extractor import (
    extract_scanned_pdf,
    ScannedPDFStatus,
    ScannedPageStatus,
)


def create_synthetic_receipt():

    image = Image.new(
        "RGB",
        (1200, 1600),
        "white",
    )

    draw = ImageDraw.Draw(image)

    try:

        title_font = ImageFont.truetype(
            "arial.ttf",
            52,
        )

        body_font = ImageFont.truetype(
            "arial.ttf",
            38,
        )

    except OSError:

        title_font = ImageFont.load_default(
            size=52
        )

        body_font = ImageFont.load_default(
            size=38
        )

    draw.text(
        (80, 80),
        "REFUND RECEIPT",
        font=title_font,
        fill="black",
    )

    draw.line(
        (80, 170, 1120, 170),
        fill="black",
        width=4,
    )

    lines = [
        "Merchant: Demo Retail Store",
        "Receipt ID: RTRV-2026-001",
        "Purchase Date: 2026-11-20",
        "Refund Date: 2026-11-25",
        "Currency: EUR",
        "Original Payment: 250.75",
        "Refund Received: 100.25",
        "Pending Refund: 150.50",
        "Refund Status: PENDING",
        "Payment Method: Credit Card",
        "Synthetic test document only.",
    ]

    y = 230

    for line in lines:

        draw.text(
            (80, y),
            line,
            font=body_font,
            fill="black",
        )

        y += 95

    output = BytesIO()

    image.save(
        output,
        format="PDF",
        resolution=150,
    )

    image.close()

    return output.getvalue()


def normalize_text(text):

    return re.sub(
        r"\s+",
        " ",
        text,
    ).casefold().strip()


def main():

    print("\n===== RETRIVO LIVE SCANNED PDF TEST =====\n")

    print("Document: Synthetic refund receipt")
    print("Personal information: None")
    print("Expected vision pages: 1")
    print("Provider: Existing AI vision engine")

    consent = input(
        "\nAuthorize sending the synthetic receipt "
        "to the configured AI provider? (yes/no): "
    ).strip().lower()

    if consent != "yes":

        print("Cancelled. No external AI request made.")

        return

    pdf_bytes = create_synthetic_receipt()

    started_at = time.perf_counter()

    try:

        result = extract_scanned_pdf(
            filename="synthetic_refund_receipt.pdf",
            file_bytes=pdf_bytes,
            allow_ai_vision=True,
        )

    except Exception as error:

        print("\n===== EXTRACTION FAILED =====")

        print("Error type:", type(error).__name__)

        raise SystemExit(1) from None

    elapsed = time.perf_counter() - started_at

    print("\n===== EXTRACTED TEXT =====\n")

    print(
        result.extracted_text
        or "No readable text returned."
    )

    print("\n===== EXTRACTION METADATA =====\n")

    print(
        json.dumps(
            {
                "status": result.status.value,
                "total_pages": result.total_pages,
                "requested_pages": result.requested_pages,
                "completed_pages": result.completed_pages,
                "partial_pages": result.partial_pages,
                "failed_pages": result.failed_pages,
                "unprocessed_pages": result.unprocessed_pages,
                "vision_requests": result.vision_requests,
                "total_characters": result.total_characters,
                "extraction_complete": (
                    result.extraction_complete
                ),
                "verified": result.verified,
                "elapsed_seconds": round(elapsed, 2),
            },
            indent=2,
        )
    )

    for page in result.pages:

        print("\n===== PAGE DETAILS =====\n")

        print("Page:", page.page_number)
        print("Status:", page.status.value)
        print("Model:", page.model_id)
        print("Provider:", page.provider)
        print("Confidence:", page.confidence)
        print("Usable:", page.usable)
        print("Warnings:", page.warnings)
        print("Uncertainties:", page.uncertainties)
        print("Unreadable:", page.unreadable_sections)
        print("Error code:", page.error_code)

    text = normalize_text(
        result.extracted_text
    )

    checks = {
        "Receipt title": (
            "refund receipt" in text
        ),
        "Merchant name": (
            "demo retail store" in text
        ),
        "Receipt reference": (
            "rtrv-2026-001" in text
        ),
        "Purchase date": (
            "2026-11-20" in text
        ),
        "Refund date": (
            "2026-11-25" in text
        ),
        "Currency preserved": (
            "eur" in text
        ),
        "Original payment": (
            "250.75" in text
        ),
        "Refund received": (
            "100.25" in text
        ),
        "Pending refund": (
            "150.50" in text
        ),
        "Refund status": (
            "pending" in text
        ),
        "Payment method": (
            "credit card" in text
        ),
        "Document identity": (
            result.file_hash
            == hashlib.sha256(pdf_bytes).hexdigest()
        ),
        "Original file size": (
            result.file_size_bytes == len(pdf_bytes)
        ),
        "Correct page selection": (
            result.requested_pages == [1]
        ),
        "Single vision request": (
            result.vision_requests == 1
        ),
        "Extraction completed": (
            result.status == ScannedPDFStatus.COMPLETED
        ),
        "Page extraction completed": (
            len(result.pages) == 1
            and result.pages[0].status
            == ScannedPageStatus.COMPLETED
        ),
        "Extraction completeness": (
            result.extraction_complete is True
        ),
        "No false authenticity claim": (
            result.verified is False
        ),
        "Text length integrity": (
            result.total_characters
            == len(result.extracted_text)
        ),
    }

    print("\n===== LIVE VALIDATION =====\n")

    for name, passed in checks.items():

        status = "PASS" if passed else "FAIL"

        print(f"[{status}] {name}")

    total = len(checks)

    passed = sum(checks.values())

    failed = total - passed

    print("\n===== FINAL REPORT =====\n")

    print(f"Total checks : {total}")
    print(f"Passed       : {passed}")
    print(f"Failed       : {failed}")
    print(f"Pass rate    : {passed / total * 100:.2f}%")
    print(f"Duration     : {elapsed:.2f} seconds")

    if failed:

        print("\nLIVE EXTRACTION REQUIRES REVIEW")

        raise SystemExit(1)

    print("\nLIVE SCANNED PDF EXTRACTION PASSED")


if __name__ == "__main__":

    main()