from __future__ import annotations

import hashlib
import math
import time

from io import BytesIO
from threading import RLock
from functools import wraps

import pypdfium2 as pdfium

from pydantic import BaseModel, ConfigDict, Field

from backend.models.document import DocumentFormat

from backend.services.document_validator import (
    validate_document,
)


# ============================================================
# CONFIGURATION
# ============================================================

_pdfium_lock = RLock()


def synchronize_pdfium(function):

    @wraps(function)
    def wrapped(*args, **kwargs):

        with _pdfium_lock:
            return function(*args, **kwargs)

    return wrapped


MAX_PDF_PAGES = 30

MAX_RENDER_PAGES = 10

MAX_RENDER_DIMENSION = 2048

MAX_RENDER_PIXELS = 4_194_304

MAX_RENDERED_PAGE_BYTES = 8 * 1024 * 1024

MAX_TOTAL_RENDERED_BYTES = 25 * 1024 * 1024

DEFAULT_RENDER_DPI = 150

MIN_RENDER_DPI = 72

MAX_RENDER_DPI = 300


# ============================================================
# CUSTOM EXCEPTIONS
# ============================================================

class PDFRenderingError(Exception):
    pass


class PDFRenderingLimitError(PDFRenderingError):
    pass


class PDFRenderingValidationError(PDFRenderingError):
    pass


class PDFRenderingIntegrityError(PDFRenderingError):
    pass


# ============================================================
# DATA MODELS
# ============================================================

class RenderedPDFPage(BaseModel):

    model_config = ConfigDict(
        extra="forbid",
        frozen=True,
    )

    page_number: int = Field(ge=1)

    width: int = Field(ge=1)

    height: int = Field(ge=1)

    requested_dpi: int

    effective_dpi: float = Field(gt=0)

    image_format: str = "PNG"

    mime_type: str = "image/png"

    image_size_bytes: int = Field(gt=0)

    image_hash: str

    resolution_reduced: bool = False

    image_bytes: bytes = Field(
        exclude=True,
        repr=False,
    )


class PDFRenderingResult(BaseModel):

    model_config = ConfigDict(
        extra="forbid",
        frozen=True,
    )

    filename: str

    file_hash: str

    file_size_bytes: int = Field(gt=0)

    total_pages: int = Field(ge=1)

    requested_pages: list[int]

    rendered_pages: list[RenderedPDFPage]

    total_rendered_bytes: int = Field(ge=0)

    processing_time_seconds: float = Field(ge=0)

    warnings: list[str] = Field(
        default_factory=list
    )


# ============================================================
# PAGE SELECTION VALIDATION
# ============================================================

def validate_page_selection(
    page_numbers: list[int],
    total_pages: int,
) -> list[int]:

    if not isinstance(page_numbers, list):

        raise PDFRenderingValidationError(
            "Page selection must be a list."
        )

    if not page_numbers:

        raise PDFRenderingValidationError(
            "Select at least one PDF page."
        )

    if len(page_numbers) > MAX_RENDER_PAGES:

        raise PDFRenderingLimitError(
            "Maximum rendering page count exceeded."
        )

    validated = []

    seen = set()

    for page_number in page_numbers:

        if type(page_number) is not int:

            raise PDFRenderingValidationError(
                "Page numbers must be integers."
            )

        if not 1 <= page_number <= total_pages:

            raise PDFRenderingValidationError(
                "Page number is outside the document."
            )

        if page_number in seen:

            raise PDFRenderingValidationError(
                "Duplicate page numbers are not allowed."
            )

        seen.add(page_number)

        validated.append(page_number)

    return sorted(validated)


# ============================================================
# DPI VALIDATION
# ============================================================

def validate_render_dpi(
    dpi: int,
) -> int:

    if type(dpi) is not int:

        raise PDFRenderingValidationError(
            "Rendering DPI must be an integer."
        )

    if not MIN_RENDER_DPI <= dpi <= MAX_RENDER_DPI:

        raise PDFRenderingValidationError(
            "Rendering DPI is outside supported limits."
        )

    return dpi


# ============================================================
# SAFE RENDERING SCALE
# ============================================================

def calculate_render_scale(
    width_points: float,
    height_points: float,
    dpi: int,
) -> tuple[float, bool]:

    validate_render_dpi(dpi)

    if (
        not math.isfinite(width_points)
        or not math.isfinite(height_points)
        or width_points <= 0
        or height_points <= 0
    ):

        raise PDFRenderingValidationError(
            "Invalid PDF page dimensions."
        )

    requested_scale = dpi / 72.0

    dimension_scale = (
        MAX_RENDER_DIMENSION - 1
    ) / max(
        width_points,
        height_points,
    )

    scale = min(
        requested_scale,
        dimension_scale,
    )

    if not math.isfinite(scale) or scale <= 0:

        raise PDFRenderingLimitError(
            "Unable to calculate a safe rendering scale."
        )

    width_pixels = math.ceil(
        width_points * scale
    )

    height_pixels = math.ceil(
        height_points * scale
    )

    if (
        width_pixels < 1
        or height_pixels < 1
        or width_pixels > MAX_RENDER_DIMENSION
        or height_pixels > MAX_RENDER_DIMENSION
        or width_pixels * height_pixels
        > MAX_RENDER_PIXELS
    ):

        raise PDFRenderingLimitError(
            "Calculated rendering dimensions "
            "exceed supported limits."
        )

    resolution_reduced = (
        scale < requested_scale
    )

    return scale, resolution_reduced


# ============================================================
# SINGLE PAGE RENDERING
# ============================================================

@synchronize_pdfium
def render_single_page(
    document,
    page_number: int,
    dpi: int,
) -> RenderedPDFPage:

    page = None

    bitmap = None

    image = None

    rgb_image = None

    try:

        page = document[page_number - 1]

        width_points, height_points = (
            page.get_size()
        )

        scale, resolution_reduced = (
            calculate_render_scale(
                width_points,
                height_points,
                dpi,
            )
        )

        bitmap = page.render(
            scale=scale,
            rotation=0,
        )

        image = bitmap.to_pil()

        width, height = image.size

        if (
            width < 1
            or height < 1
            or width > MAX_RENDER_DIMENSION
            or height > MAX_RENDER_DIMENSION
            or width * height > MAX_RENDER_PIXELS
        ):

            raise PDFRenderingLimitError(
                "Rendered image dimensions "
                "exceed supported limits."
            )

        rgb_image = image.convert("RGB")

        # Do not copy source image metadata
        # into the generated PNG.

        rgb_image.info.clear()

        with BytesIO() as output:

            rgb_image.save(
                output,
                format="PNG",
                compress_level=6,
            )

            image_bytes = output.getvalue()

        if not image_bytes:

            raise PDFRenderingIntegrityError(
                "Rendered page contains no image data."
            )

        if len(image_bytes) > MAX_RENDERED_PAGE_BYTES:

            raise PDFRenderingLimitError(
                "Rendered page exceeds the image size limit."
            )

        if not image_bytes.startswith(
            b"\x89PNG\r\n\x1a\n"
        ):

            raise PDFRenderingIntegrityError(
                "Invalid rendered PNG signature."
            )

        return RenderedPDFPage(
            page_number=page_number,
            width=width,
            height=height,
            requested_dpi=dpi,
            effective_dpi=round(scale * 72, 6),
            image_size_bytes=len(image_bytes),
            image_hash=hashlib.sha256(
                image_bytes
            ).hexdigest(),
            resolution_reduced=resolution_reduced,
            image_bytes=image_bytes,
        )

    except PDFRenderingError:

        raise

    except Exception:

        raise PDFRenderingError(
            "PDF page rendering failed."
        ) from None

    finally:

        if rgb_image is not None:

            rgb_image.close()

        if image is not None:

            image.close()

        if bitmap is not None:

            bitmap.close()

        if page is not None:

            page.close()


# ============================================================
# PDF RENDERING ENGINE
# ============================================================

class PDFRenderer:

    @synchronize_pdfium
    def render(
        self,
        filename: str,
        file_bytes: bytes,
        page_numbers: list[int],
        *,
        dpi: int = DEFAULT_RENDER_DPI,
    ) -> PDFRenderingResult:

        started_at = time.perf_counter()

        validation = validate_document(
            filename=filename,
            file_bytes=file_bytes,
        )

        if validation.validation_passed is not True:

            raise PDFRenderingValidationError(
                "Document validation failed."
            )

        if validation.document_format != DocumentFormat.PDF:

            raise PDFRenderingValidationError(
                "Only PDF documents can be rendered."
            )

        actual_hash = hashlib.sha256(
            file_bytes
        ).hexdigest()

        if (
            validation.file_hash != actual_hash
            or validation.file_size_bytes != len(file_bytes)
        ):

            raise PDFRenderingIntegrityError(
                "PDF document identity mismatch."
            )

        dpi = validate_render_dpi(dpi)

        document = None

        rendered_pages = []

        warnings = []

        total_rendered_bytes = 0

        try:

            document = pdfium.PdfDocument(
                file_bytes
            )

            total_pages = len(document)

            if total_pages < 1:

                raise PDFRenderingValidationError(
                    "PDF contains no pages."
                )

            if total_pages > MAX_PDF_PAGES:

                raise PDFRenderingLimitError(
                    "PDF exceeds the maximum page count."
                )

            selected_pages = validate_page_selection(
                page_numbers,
                total_pages,
            )

            for page_number in selected_pages:

                rendered_page = render_single_page(
                    document,
                    page_number,
                    dpi,
                )

                total_rendered_bytes += (
                    rendered_page.image_size_bytes
                )

                if (
                    total_rendered_bytes
                    > MAX_TOTAL_RENDERED_BYTES
                ):

                    raise PDFRenderingLimitError(
                        "Total rendered image size "
                        "exceeds supported limits."
                    )

                if rendered_page.resolution_reduced:

                    warnings.append(
                        f"Page {page_number}: "
                        "Rendering resolution was reduced "
                        "to satisfy resource limits."
                    )

                rendered_pages.append(
                    rendered_page
                )

            actual_page_numbers = [
                page.page_number
                for page in rendered_pages
            ]

            if actual_page_numbers != selected_pages:

                raise PDFRenderingIntegrityError(
                    "Rendered page selection mismatch."
                )

            return PDFRenderingResult(
                filename=validation.filename,
                file_hash=actual_hash,
                file_size_bytes=len(file_bytes),
                total_pages=total_pages,
                requested_pages=selected_pages,
                rendered_pages=rendered_pages,
                total_rendered_bytes=total_rendered_bytes,
                processing_time_seconds=(
                    time.perf_counter() - started_at
                ),
                warnings=warnings,
            )

        except PDFRenderingError:

            raise

        except Exception:

            raise PDFRenderingError(
                "Unable to render the PDF document."
            ) from None

        finally:

            if document is not None:

                document.close()


# ============================================================
# GLOBAL INSTANCE
# ============================================================

pdf_renderer = PDFRenderer()


# ============================================================
# PUBLIC API
# ============================================================

def render_pdf_pages(
    filename: str,
    file_bytes: bytes,
    page_numbers: list[int],
    *,
    dpi: int = DEFAULT_RENDER_DPI,
) -> PDFRenderingResult:

    return pdf_renderer.render(
        filename=filename,
        file_bytes=file_bytes,
        page_numbers=page_numbers,
        dpi=dpi,
    )


def get_pdf_renderer_capabilities() -> dict:

    return {
        "rendering_engine": "PDFium",
        "local_rendering": True,
        "gpu_required": False,
        "output_format": "PNG",
        "maximum_pdf_pages": MAX_PDF_PAGES,
        "maximum_render_pages": MAX_RENDER_PAGES,
        "maximum_render_dimension": MAX_RENDER_DIMENSION,
        "maximum_render_pixels": MAX_RENDER_PIXELS,
        "maximum_rendered_page_bytes": (
            MAX_RENDERED_PAGE_BYTES
        ),
        "maximum_total_rendered_bytes": (
            MAX_TOTAL_RENDERED_BYTES
        ),
        "default_dpi": DEFAULT_RENDER_DPI,
        "minimum_dpi": MIN_RENDER_DPI,
        "maximum_dpi": MAX_RENDER_DPI,
        "document_identity_validation": True,
        "page_selection_validation": True,
        "automatic_resolution_reduction": True,
        "image_metadata_stripping": True,
        "image_bytes_excluded_from_serialization": True,
        "raw_file_persistence": False,
        "external_ai_calls": False,
        "ocr_supported": False,
        "thread_synchronization": True,
        "process_isolation": False,
    }