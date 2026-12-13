import hashlib
import math

from io import BytesIO
from unittest.mock import patch

import pytest

from PIL import Image, ImageDraw, ImageChops
from pypdf import PdfWriter
from pypdf.generic import (
    NameObject,
    DictionaryObject,
    DecodedStreamObject,
)

from backend.services.pdf_renderer import (
    PDFRenderer,
    PDFRenderingError,
    PDFRenderingLimitError,
    PDFRenderingValidationError,
    PDFRenderingIntegrityError,
    render_pdf_pages,
    calculate_render_scale,
    validate_page_selection,
    validate_render_dpi,
    get_pdf_renderer_capabilities,
)

from backend.services.document_validator import (
    DocumentValidationError,
)


# ============================================================
# TEST DOCUMENT FACTORIES
# ============================================================

def create_pdf(
    pages=1,
    width=595,
    height=842,
    password=None,
    rotation=0,
):

    writer = PdfWriter()

    for _ in range(pages):

        page = writer.add_blank_page(
            width=width,
            height=height,
        )

        if rotation:
            page.rotate(rotation)

    if password is not None:
        writer.encrypt(password)

    output = BytesIO()

    writer.write(output)

    return output.getvalue()


def create_text_pdf():

    writer = PdfWriter()

    page = writer.add_blank_page(
        width=595,
        height=842,
    )

    font = DictionaryObject({
        NameObject("/Type"): NameObject("/Font"),
        NameObject("/Subtype"): NameObject("/Type1"),
        NameObject("/BaseFont"): NameObject("/Helvetica"),
    })

    font_reference = writer._add_object(font)

    page[NameObject("/Resources")] = DictionaryObject({
        NameObject("/Font"): DictionaryObject({
            NameObject("/F1"): font_reference,
        }),
    })

    stream = DecodedStreamObject()

    stream.set_data(
        b"BT /F1 24 Tf 50 750 Td "
        b"(Refund pending USD 150.25) Tj ET"
    )

    page[NameObject("/Contents")] = (
        writer._add_object(stream)
    )

    output = BytesIO()

    writer.write(output)

    return output.getvalue()


def create_scanned_pdf():

    with Image.new(
        "RGB",
        (800, 1100),
        "white",
    ) as image:

        draw = ImageDraw.Draw(image)

        draw.text(
            (50, 50),
            "REFUND RECEIPT",
            fill="black",
        )

        draw.text(
            (50, 100),
            "USD 150.25",
            fill="black",
        )

        draw.rectangle(
            (50, 150, 700, 250),
            outline="black",
            width=5,
        )

        output = BytesIO()

        image.save(
            output,
            format="PDF",
            resolution=150,
        )

        return output.getvalue()


@pytest.fixture(scope="module")
def pdf_bytes():

    return create_pdf()


@pytest.fixture(scope="module")
def rendered_result(pdf_bytes):

    return render_pdf_pages(
        "receipt.pdf",
        pdf_bytes,
        [1],
    )


# ============================================================
# BASIC RENDERING
# ============================================================

def test_renderer_instance():

    assert isinstance(
        PDFRenderer(),
        PDFRenderer,
    )


def test_single_page(rendered_result):

    assert rendered_result.total_pages == 1

    assert len(rendered_result.rendered_pages) == 1

    assert rendered_result.requested_pages == [1]


def test_filename(rendered_result):

    assert rendered_result.filename == "receipt.pdf"


def test_original_hash(rendered_result, pdf_bytes):

    assert rendered_result.file_hash == (
        hashlib.sha256(pdf_bytes).hexdigest()
    )


def test_original_size(rendered_result, pdf_bytes):

    assert rendered_result.file_size_bytes == len(
        pdf_bytes
    )


def test_processing_time(rendered_result):

    assert rendered_result.processing_time_seconds >= 0


def test_page_number(rendered_result):

    assert rendered_result.rendered_pages[0].page_number == 1


def test_png_format(rendered_result):

    page = rendered_result.rendered_pages[0]

    assert page.image_format == "PNG"

    assert page.mime_type == "image/png"

    assert page.image_bytes.startswith(
        b"\x89PNG\r\n\x1a\n"
    )


def test_image_hash(rendered_result):

    page = rendered_result.rendered_pages[0]

    assert page.image_hash == hashlib.sha256(
        page.image_bytes
    ).hexdigest()


def test_image_size(rendered_result):

    page = rendered_result.rendered_pages[0]

    assert page.image_size_bytes == len(
        page.image_bytes
    )

    assert page.image_size_bytes <= 8 * 1024 * 1024


def test_total_rendered_size(rendered_result):

    assert rendered_result.total_rendered_bytes == sum(
        page.image_size_bytes
        for page in rendered_result.rendered_pages
    )


# ============================================================
# IMAGE INTEGRITY
# ============================================================

def test_image_decoding(rendered_result):

    page = rendered_result.rendered_pages[0]

    with Image.open(
        BytesIO(page.image_bytes)
    ) as image:

        assert image.format == "PNG"

        assert image.mode == "RGB"

        assert image.size == (
            page.width,
            page.height,
        )

        image.verify()


def test_image_metadata_removed(rendered_result):

    page = rendered_result.rendered_pages[0]

    with Image.open(
        BytesIO(page.image_bytes)
    ) as image:

        assert not image.info


def test_image_dimensions(rendered_result):

    page = rendered_result.rendered_pages[0]

    assert 1 <= page.width <= 2048

    assert 1 <= page.height <= 2048

    assert page.width * page.height <= 4194304


def assert_nonblank_image(image_bytes):

    with Image.open(BytesIO(image_bytes)) as image:

        rgb = image.convert("RGB")

        try:

            background = Image.new(
                "RGB",
                rgb.size,
                "white",
            )

            try:

                difference = ImageChops.difference(
                    rgb,
                    background,
                )

                try:

                    assert difference.getbbox() is not None

                finally:

                    difference.close()

            finally:

                background.close()

        finally:

            rgb.close()


def test_real_text_rendering():

    result = render_pdf_pages(
        "text.pdf",
        create_text_pdf(),
        [1],
    )

    assert_nonblank_image(
        result.rendered_pages[0].image_bytes
    )


def test_scanned_image_rendering():

    result = render_pdf_pages(
        "scan.pdf",
        create_scanned_pdf(),
        [1],
    )

    assert_nonblank_image(
        result.rendered_pages[0].image_bytes
    )


# ============================================================
# PAGE SELECTION
# ============================================================

@pytest.mark.parametrize(
    "selection,expected",
    [
        ([1], [1]),
        ([2], [2]),
        ([5], [5]),
        ([5, 1], [1, 5]),
        ([3, 2, 1], [1, 2, 3]),
        ([5, 4, 3, 2, 1], [1, 2, 3, 4, 5]),
    ],
)
def test_page_selection(selection, expected):

    assert validate_page_selection(
        selection,
        5,
    ) == expected


@pytest.mark.parametrize(
    "selection",
    [
        [],
        [0],
        [-1],
        [6],
        [1, 1],
        [True],
        [False],
        [1.0],
        [1.5],
        ["1"],
        [None],
        [1, "2"],
        None,
        {},
        "1",
        1,
        (1,),
        {1},
    ],
)
def test_invalid_page_selection(selection):

    with pytest.raises(
        PDFRenderingValidationError
    ):

        validate_page_selection(
            selection,
            5,
        )


def test_page_selection_limit():

    with pytest.raises(
        PDFRenderingLimitError
    ):

        validate_page_selection(
            list(range(1, 12)),
            30,
        )


def test_maximum_page_selection():

    selection = list(range(1, 11))

    assert validate_page_selection(
        selection,
        30,
    ) == selection


@pytest.mark.parametrize(
    "selection",
    [
        [1],
        [5],
        [1, 3, 5],
        [5, 3, 1],
        [2, 4],
        [1, 2, 3, 4, 5],
    ],
)
def test_actual_page_selection(selection):

    result = render_pdf_pages(
        "multipage.pdf",
        create_pdf(pages=5),
        selection,
    )

    assert result.total_pages == 5

    assert result.requested_pages == sorted(
        selection
    )

    assert [
        page.page_number
        for page in result.rendered_pages
    ] == sorted(selection)


# ============================================================
# DPI VALIDATION
# ============================================================

@pytest.mark.parametrize(
    "dpi",
    [
        72,
        73,
        96,
        100,
        120,
        150,
        175,
        200,
        225,
        250,
        299,
        300,
    ],
)
def test_valid_dpi(dpi):

    assert validate_render_dpi(dpi) == dpi


@pytest.mark.parametrize(
    "dpi",
    [
        -300,
        -1,
        0,
        1,
        71,
        301,
        600,
        1000,
        True,
        False,
        150.0,
        150.5,
        "150",
        None,
        [],
        {},
        float("inf"),
        float("nan"),
    ],
)
def test_invalid_dpi(dpi):

    with pytest.raises(
        PDFRenderingValidationError
    ):

        validate_render_dpi(dpi)


@pytest.mark.parametrize(
    "dpi",
    [72, 96, 150, 200, 300],
)
def test_actual_dpi(pdf_bytes, dpi):

    result = render_pdf_pages(
        "dpi.pdf",
        pdf_bytes,
        [1],
        dpi=dpi,
    )

    page = result.rendered_pages[0]

    assert page.requested_dpi == dpi

    assert 0 < page.effective_dpi <= dpi


# ============================================================
# PAGE DIMENSIONS
# ============================================================

@pytest.mark.parametrize(
    "width,height",
    [
        (595, 842),
        (612, 792),
        (842, 595),
        (100, 100),
        (1000, 1000),
        (3000, 4000),
        (4000, 3000),
        (10000, 10000),
        (100, 10000),
        (10000, 100),
    ],
)
@pytest.mark.parametrize(
    "dpi",
    [72, 150, 300],
)
def test_safe_render_scale(
    width,
    height,
    dpi,
):

    scale, reduced = calculate_render_scale(
        width,
        height,
        dpi,
    )

    assert scale > 0

    assert math.isfinite(scale)

    pixel_width = math.ceil(width * scale)

    pixel_height = math.ceil(height * scale)

    assert 1 <= pixel_width <= 2048

    assert 1 <= pixel_height <= 2048

    assert pixel_width * pixel_height <= 4194304

    assert reduced == (scale < dpi / 72.0)


@pytest.mark.parametrize(
    "width,height",
    [
        (0, 100),
        (100, 0),
        (0, 0),
        (-100, 100),
        (100, -100),
        (-100, -100),
        (float("inf"), 100),
        (100, float("inf")),
        (float("-inf"), 100),
        (100, float("-inf")),
        (float("nan"), 100),
        (100, float("nan")),
    ],
)
def test_invalid_dimensions(width, height):

    with pytest.raises(
        PDFRenderingValidationError
    ):

        calculate_render_scale(
            width,
            height,
            150,
        )


@pytest.mark.parametrize(
    "width,height",
    [
        (3000, 4000),
        (4000, 3000),
        (5000, 5000),
    ],
)
def test_actual_resolution_reduction(
    width,
    height,
):

    result = render_pdf_pages(
        "large.pdf",
        create_pdf(
            width=width,
            height=height,
        ),
        [1],
        dpi=300,
    )

    page = result.rendered_pages[0]

    assert page.resolution_reduced

    assert page.effective_dpi < 300

    assert page.width <= 2048

    assert page.height <= 2048

    assert result.warnings


@pytest.mark.parametrize(
    "rotation",
    [0, 90, 180, 270],
)
def test_rotated_pdf(rotation):

    result = render_pdf_pages(
        "rotated.pdf",
        create_pdf(rotation=rotation),
        [1],
    )

    page = result.rendered_pages[0]

    if rotation in (90, 270):

        assert page.width > page.height

    else:

        assert page.height > page.width


# ============================================================
# DOCUMENT PAGE LIMITS
# ============================================================

@pytest.mark.parametrize(
    "pages",
    [1, 5, 10, 20, 29, 30],
)
def test_allowed_pdf_page_count(pages):

    result = render_pdf_pages(
        "boundary.pdf",
        create_pdf(pages=pages),
        [pages],
        dpi=72,
    )

    assert result.total_pages == pages

    assert result.rendered_pages[0].page_number == pages


@pytest.mark.parametrize(
    "pages",
    [31, 35, 50],
)
def test_excessive_pdf_page_count(pages):

    with pytest.raises(
        PDFRenderingLimitError
    ):

        render_pdf_pages(
            "oversized.pdf",
            create_pdf(pages=pages),
            [1],
        )


def test_ten_rendered_pages():

    result = render_pdf_pages(
        "ten.pdf",
        create_pdf(
            pages=10,
            width=200,
            height=200,
        ),
        list(range(1, 11)),
        dpi=72,
    )

    assert len(result.rendered_pages) == 10


def test_eleven_rendered_pages():

    with pytest.raises(
        PDFRenderingLimitError
    ):

        render_pdf_pages(
            "eleven.pdf",
            create_pdf(pages=11),
            list(range(1, 12)),
        )


# ============================================================
# INVALID DOCUMENTS
# ============================================================

@pytest.mark.parametrize(
    "content",
    [
        b"",
        b"Not a PDF",
        b"\x00\x00\x00",
        b"%PDF-1.7\nInvalid PDF content",
        b"%PDF-1.4\n",
    ],
)
def test_invalid_pdf(content):

    with pytest.raises(
        (
            DocumentValidationError,
            PDFRenderingError,
        )
    ):

        render_pdf_pages(
            "invalid.pdf",
            content,
            [1],
        )


@pytest.mark.parametrize(
    "filename",
    [
        "document.txt",
        "document.exe",
        "document.docx",
        "document.png",
        "document.zip",
    ],
)
def test_wrong_document_extension(
    pdf_bytes,
    filename,
):

    with pytest.raises(
        (
            DocumentValidationError,
            PDFRenderingError,
        )
    ):

        render_pdf_pages(
            filename,
            pdf_bytes,
            [1],
        )


@pytest.mark.parametrize(
    "password",
    [
        "secret",
        "secure-password-123",
        "refund-document",
    ],
)
def test_password_protected_pdf(password):

    content = create_pdf(
        password=password
    )

    with pytest.raises(
        PDFRenderingError
    ):

        render_pdf_pages(
            "encrypted.pdf",
            content,
            [1],
        )


# ============================================================
# RESOURCE LIMIT ENFORCEMENT
# ============================================================

def test_rendered_image_byte_limit(pdf_bytes):

    with patch(
        "backend.services.pdf_renderer."
        "MAX_RENDERED_PAGE_BYTES",
        10,
    ):

        with pytest.raises(
            PDFRenderingLimitError
        ):

            render_pdf_pages(
                "receipt.pdf",
                pdf_bytes,
                [1],
            )


def test_aggregate_image_byte_limit(pdf_bytes):

    with patch(
        "backend.services.pdf_renderer."
        "MAX_TOTAL_RENDERED_BYTES",
        10,
    ):

        with pytest.raises(
            PDFRenderingLimitError
        ):

            render_pdf_pages(
                "receipt.pdf",
                pdf_bytes,
                [1],
            )


def test_pixel_limit():

    with patch(
        "backend.services.pdf_renderer."
        "MAX_RENDER_PIXELS",
        100,
    ):

        with pytest.raises(
            PDFRenderingLimitError
        ):

            calculate_render_scale(
                595,
                842,
                150,
            )


# ============================================================
# DOCUMENT IDENTITY VALIDATION
# ============================================================

@pytest.mark.parametrize(
    "field,value",
    [
        ("file_hash", "a" * 64),
        ("file_size_bytes", 1),
    ],
)
def test_document_identity_mismatch(
    pdf_bytes,
    field,
    value,
):


    from backend.services.document_validator import (
        validate_document,
    )

    validation = validate_document(
        "receipt.pdf",
        pdf_bytes,
    )

    invalid_validation = validation.model_copy(
        update={field: value},
    )

    with patch(
        "backend.services.pdf_renderer.validate_document",
        return_value=invalid_validation,
    ):

        with patch(
            "backend.services.pdf_renderer.pdfium.PdfDocument"
        ) as parser:

            with pytest.raises(
                PDFRenderingIntegrityError
            ):

                render_pdf_pages(
                    "receipt.pdf",
                    pdf_bytes,
                    [1],
                )

            parser.assert_not_called()


def test_validation_failure_blocks_parser(pdf_bytes):

    with patch(
        "backend.services.pdf_renderer.validate_document",
        side_effect=DocumentValidationError(
            "Invalid document"
        ),
    ):

        with patch(
            "backend.services.pdf_renderer.pdfium.PdfDocument"
        ) as parser:

            with pytest.raises(
                DocumentValidationError
            ):

                render_pdf_pages(
                    "receipt.pdf",
                    pdf_bytes,
                    [1],
                )

            parser.assert_not_called()


# ============================================================
# ERROR REDACTION
# ============================================================

def test_parser_error_redaction(pdf_bytes):

    sensitive_message = (
        "Private document content and credentials"
    )

    with patch(
        "backend.services.pdf_renderer.pdfium.PdfDocument",
        side_effect=RuntimeError(
            sensitive_message
        ),
    ):

        with pytest.raises(
            PDFRenderingError
        ) as error:

            render_pdf_pages(
                "receipt.pdf",
                pdf_bytes,
                [1],
            )

        assert sensitive_message not in str(
            error.value
        )


# ============================================================
# RESOURCE CLEANUP
# ============================================================

def test_document_closed_after_success(pdf_bytes):

    from unittest.mock import MagicMock

    document = MagicMock()

    document.__len__.return_value = 1

    actual_result = render_pdf_pages(
        "receipt.pdf",
        pdf_bytes,
        [1],
    )

    with patch(
        "backend.services.pdf_renderer.pdfium.PdfDocument",
        return_value=document,
    ):

        with patch(
            "backend.services.pdf_renderer.render_single_page",
            return_value=actual_result.rendered_pages[0],
        ):

            render_pdf_pages(
                "receipt.pdf",
                pdf_bytes,
                [1],
            )

    document.close.assert_called_once()


def test_document_closed_after_failure(pdf_bytes):

    from unittest.mock import MagicMock

    document = MagicMock()

    document.__len__.return_value = 1

    with patch(
        "backend.services.pdf_renderer.pdfium.PdfDocument",
        return_value=document,
    ):

        with patch(
            "backend.services.pdf_renderer.render_single_page",
            side_effect=PDFRenderingError(
                "Rendering failed"
            ),
        ):

            with pytest.raises(
                PDFRenderingError
            ):

                render_pdf_pages(
                    "receipt.pdf",
                    pdf_bytes,
                    [1],
                )

    document.close.assert_called_once()


# ============================================================
# PRIVACY AND SERIALIZATION
# ============================================================

def test_raw_pdf_not_serialized(rendered_result):

    serialized = rendered_result.model_dump()

    assert "file_bytes" not in serialized


def test_raw_image_not_serialized(rendered_result):

    serialized = rendered_result.model_dump()

    assert "image_bytes" not in (
        serialized["rendered_pages"][0]
    )


def test_raw_image_not_in_repr(rendered_result):

    page = rendered_result.rendered_pages[0]

    assert "image_bytes=" not in repr(page)


def test_json_serialization(rendered_result):

    import json

    serialized = json.loads(
        rendered_result.model_dump_json()
    )

    assert serialized["filename"] == "receipt.pdf"

    assert "image_bytes" not in (
        serialized["rendered_pages"][0]
    )


def test_frozen_page_metadata(rendered_result):

    from pydantic import ValidationError

    page = rendered_result.rendered_pages[0]

    with pytest.raises(ValidationError):

        page.width = 999


# ============================================================
# INTERNATIONAL FILENAMES
# ============================================================

@pytest.mark.parametrize(
    "filename",
    [
        "receipt.pdf",
        "refund.PDF",
        "\u0bb0\u0b9a\u0bc0\u0ba4\u0bc1.pdf",
        "\u8fd4\u91d1.pdf",
        "\u9000\u6b3e.pdf",
        "\ud658\ubd88.pdf",
        "\u0627\u0633\u062a\u0631\u062f\u0627\u062f.pdf",
        "\u0412\u043e\u0437\u0432\u0440\u0430\u0442.pdf",
        "Remboursement.pdf",
        "R\u00fcckerstattung.pdf",
    ],
)
def test_international_filename(
    pdf_bytes,
    filename,
):

    result = render_pdf_pages(
        filename,
        pdf_bytes,
        [1],
        dpi=72,
    )

    assert result.filename == filename

    assert result.file_hash == hashlib.sha256(
        pdf_bytes
    ).hexdigest()


# ============================================================
# PUBLIC CAPABILITIES
# ============================================================

@pytest.mark.parametrize(
    "key,expected",
    [
        ("rendering_engine", "PDFium"),
        ("local_rendering", True),
        ("gpu_required", False),
        ("output_format", "PNG"),
        ("maximum_pdf_pages", 30),
        ("maximum_render_pages", 10),
        ("maximum_render_dimension", 2048),
        ("maximum_render_pixels", 4194304),
        ("maximum_rendered_page_bytes", 8388608),
        ("maximum_total_rendered_bytes", 26214400),
        ("default_dpi", 150),
        ("minimum_dpi", 72),
        ("maximum_dpi", 300),
        ("document_identity_validation", True),
        ("page_selection_validation", True),
        ("automatic_resolution_reduction", True),
        ("image_metadata_stripping", True),
        ("image_bytes_excluded_from_serialization", True),
        ("raw_file_persistence", False),
        ("external_ai_calls", False),
        ("ocr_supported", False),
        ("process_isolation", False),
    ],
)
def test_capabilities(key, expected):

    capabilities = get_pdf_renderer_capabilities()

    assert capabilities[key] == expected