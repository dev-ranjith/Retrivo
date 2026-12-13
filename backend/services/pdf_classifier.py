from __future__ import annotations

import hashlib
import time
import unicodedata

from enum import Enum
from io import BytesIO

from pydantic import BaseModel, ConfigDict, Field
from pypdf import PdfReader

from backend.models.document import DocumentFormat

from backend.services.document_validator import (
    validate_document,
)


# ============================================================
# CONFIGURATION
# ============================================================

MAX_PDF_PAGES = 30
MAX_PAGE_TEXT_CHARACTERS = 50000
MAX_PAGE_OPERATIONS = 100000
MAX_RESOURCE_DEPTH = 15
MAX_RESOURCE_OBJECTS = 1000


# ============================================================
# EXCEPTIONS
# ============================================================

class PDFClassificationError(Exception):
    pass


class PDFClassificationLimitError(PDFClassificationError):
    pass


class PDFClassificationIntegrityError(PDFClassificationError):
    pass


# ============================================================
# PAGE TYPES
# ============================================================

class PDFPageType(str, Enum):

    TEXT = "text"

    SCANNED_IMAGE = "scanned_image"

    MIXED_CONTENT = "mixed_content"

    BLANK = "blank"

    UNCERTAIN = "uncertain"


# ============================================================
# DATA MODELS
# ============================================================

class PDFPageClassification(BaseModel):

    model_config = ConfigDict(
        extra="forbid",
        frozen=True,
    )

    page_number: int = Field(ge=1)

    page_type: PDFPageType

    text_character_count: int = Field(ge=0)

    meaningful_character_count: int = Field(ge=0)

    image_count: int = Field(ge=0)

    form_count: int = Field(ge=0)

    has_text: bool

    has_images: bool

    has_graphics: bool

    requires_vision: bool

    requires_review: bool

    reasons: list[str] = Field(
        default_factory=list
    )

    warnings: list[str] = Field(
        default_factory=list
    )


class PDFClassificationResult(BaseModel):

    model_config = ConfigDict(
        extra="forbid",
        frozen=True,
    )

    filename: str

    file_hash: str

    file_size_bytes: int = Field(gt=0)

    total_pages: int = Field(ge=1)

    pages: list[PDFPageClassification]

    text_pages: list[int]

    scanned_pages: list[int]

    mixed_pages: list[int]

    blank_pages: list[int]

    uncertain_pages: list[int]

    vision_candidate_pages: list[int]

    requires_vision: bool

    requires_review: bool

    processing_time_seconds: float = Field(ge=0)

    warnings: list[str] = Field(
        default_factory=list
    )


# ============================================================
# TEXT INSPECTION
# ============================================================

def count_meaningful_characters(
    text: str,
) -> int:

    return sum(
        1
        for character in text
        if unicodedata.category(character)[0]
        in ("L", "N", "M")
    )


def contains_unsafe_text(
    text: str,
) -> bool:

    return any(
        unicodedata.category(character) == "Cs"
        or character == "\ufffd"
        or (
            unicodedata.category(character) == "Cc"
            and character not in ("\n", "\r", "\t")
        )
        for character in text
    )


# ============================================================
# PDF RESOURCE INSPECTION
# ============================================================

class ResourceInspector:

    def __init__(self):

        self.image_count = 0

        self.form_count = 0

        self.object_count = 0

        self.uncertain = False

        self.visited = set()

    def inspect(
        self,
        resources,
        depth: int = 0,
    ) -> None:

        if resources is None:
            return

        if depth > MAX_RESOURCE_DEPTH:

            raise PDFClassificationLimitError(
                "PDF resource nesting limit exceeded."
            )

        resources = resources.get_object()

        xobjects = resources.get("/XObject")

        if xobjects is None:
            return

        xobjects = xobjects.get_object()

        for reference in xobjects.values():

            self.object_count += 1

            if self.object_count > MAX_RESOURCE_OBJECTS:

                raise PDFClassificationLimitError(
                    "PDF resource object limit exceeded."
                )

            if hasattr(reference, "idnum"):

                identity = (
                    reference.idnum,
                    reference.generation,
                )

            else:

                identity = id(reference)

            if identity in self.visited:
                continue

            self.visited.add(identity)

            obj = reference.get_object()

            subtype = str(
                obj.get("/Subtype", "")
            )

            if subtype == "/Image":

                self.image_count += 1

            elif subtype == "/Form":

                self.form_count += 1

                nested_resources = obj.get(
                    "/Resources"
                )

                if nested_resources is not None:

                    self.inspect(
                        nested_resources,
                        depth + 1,
                    )

            else:

                self.uncertain = True


# ============================================================
# CONTENT STREAM INSPECTION
# ============================================================

GRAPHICS_OPERATORS = {
    b"S",
    b"s",
    b"f",
    b"F",
    b"f*",
    b"B",
    b"B*",
    b"b",
    b"b*",
    b"sh",
}

TEXT_OPERATORS = {
    b"Tj",
    b"TJ",
    b"'",
    b'"',
}


def inspect_page_operations(
    page,
) -> dict:

    contents = page.get_contents()

    if contents is None:

        return {
            "operation_count": 0,
            "has_graphics": False,
            "has_text_operators": False,
            "inline_image_count": 0,
            "has_xobject_calls": False,
            "has_invisible_text": False,
        }

    operations = contents.operations

    if len(operations) > MAX_PAGE_OPERATIONS:

        raise PDFClassificationLimitError(
            "PDF page operation limit exceeded."
        )

    has_graphics = False

    has_text_operators = False

    inline_image_count = 0

    has_xobject_calls = False

    has_invisible_text = False

    for operands, operator in operations:

        if operator in GRAPHICS_OPERATORS:

            has_graphics = True

        if operator in TEXT_OPERATORS:

            has_text_operators = True

        if operator == b"INLINE IMAGE":

            inline_image_count += 1

        if operator == b"Do":

            has_xobject_calls = True

        if operator == b"Tr" and operands:

            if operands[0] in (3, 7):

                has_invisible_text = True

    return {
        "operation_count": len(operations),
        "has_graphics": has_graphics,
        "has_text_operators": has_text_operators,
        "inline_image_count": inline_image_count,
        "has_xobject_calls": has_xobject_calls,
        "has_invisible_text": has_invisible_text,
    }


# ============================================================
# SINGLE PAGE CLASSIFICATION
# ============================================================

def classify_pdf_page(
    page,
    page_number: int,
) -> PDFPageClassification:

    warnings = []

    reasons = []

    uncertain = False

    try:

        text = page.extract_text() or ""

    except Exception:

        text = ""

        uncertain = True

        warnings.append(
            "Page text extraction failed."
        )

    if len(text) > MAX_PAGE_TEXT_CHARACTERS:

        raise PDFClassificationLimitError(
            "PDF page text limit exceeded."
        )

    meaningful_count = count_meaningful_characters(
        text
    )

    has_text = meaningful_count > 0

    if contains_unsafe_text(text):

        uncertain = True

        warnings.append(
            "Page contains potentially unreliable "
            "extracted characters."
        )

    inspector = ResourceInspector()

    try:

        inspector.inspect(
            page.get("/Resources")
        )

        operations = inspect_page_operations(page)

    except PDFClassificationLimitError:

        raise

    except Exception:

        uncertain = True

        warnings.append(
            "Page structure could not be fully inspected."
        )

        operations = {
            "operation_count": 0,
            "has_graphics": False,
            "has_text_operators": False,
            "inline_image_count": 0,
            "has_xobject_calls": False,
            "has_invisible_text": False,
        }

    image_count = (
        inspector.image_count
        + operations["inline_image_count"]
    )

    has_images = image_count > 0

    has_graphics = operations["has_graphics"]

    if inspector.uncertain:

        uncertain = True

        warnings.append(
            "Unrecognized PDF resource detected."
        )

    if operations["has_invisible_text"]:

        uncertain = True

        warnings.append(
            "Potential invisible text layer detected."
        )

    if inspector.form_count:

        uncertain = True

        warnings.append(
            "Form XObjects require visual verification."
        )

    if page.get("/Annots"):

        uncertain = True

        warnings.append(
            "Page contains annotations or form fields."
        )

    if (
        operations["has_text_operators"]
        and not has_text
    ):

        uncertain = True

        warnings.append(
            "Text drawing operations exist without "
            "reliable extracted text."
        )

    if (
        operations["has_xobject_calls"]
        and not has_images
        and not inspector.form_count
    ):

        uncertain = True

        warnings.append(
            "Unresolved external object drawing operation."
        )

    # --------------------------------------------------------
    # CLASSIFICATION DECISION
    # --------------------------------------------------------

    if uncertain:

        page_type = PDFPageType.UNCERTAIN

        reasons.append(
            "Page content requires further verification."
        )

    elif has_text and (has_images or has_graphics):

        page_type = PDFPageType.MIXED_CONTENT

        reasons.append(
            "Page contains extracted text and "
            "potential visual information."
        )

    elif has_images and not has_text:

        page_type = PDFPageType.SCANNED_IMAGE

        reasons.append(
            "Image resources exist without "
            "meaningful extracted text."
        )

    elif has_text:

        page_type = PDFPageType.TEXT

        reasons.append(
            "Meaningful text was extracted."
        )

    elif (
        has_graphics
        or operations["operation_count"] > 0
        or bool(text.strip())
    ):

        page_type = PDFPageType.UNCERTAIN

        reasons.append(
            "Nonempty page content cannot be "
            "reliably classified as text."
        )

    else:

        page_type = PDFPageType.BLANK

        reasons.append(
            "No readable text or drawing "
            "operations were detected."
        )

    requires_vision = page_type in (
        PDFPageType.SCANNED_IMAGE,
        PDFPageType.MIXED_CONTENT,
        PDFPageType.UNCERTAIN,
    )

    requires_review = page_type in (
        PDFPageType.BLANK,
        PDFPageType.UNCERTAIN,
    )

    return PDFPageClassification(
        page_number=page_number,
        page_type=page_type,
        text_character_count=len(text),
        meaningful_character_count=meaningful_count,
        image_count=image_count,
        form_count=inspector.form_count,
        has_text=has_text,
        has_images=has_images,
        has_graphics=has_graphics,
        requires_vision=requires_vision,
        requires_review=requires_review,
        reasons=reasons,
        warnings=warnings,
    )


# ============================================================
# PDF CLASSIFICATION ENGINE
# ============================================================

class PDFClassifier:

    def classify(
        self,
        filename: str,
        file_bytes: bytes,
    ) -> PDFClassificationResult:

        started_at = time.perf_counter()

        validation = validate_document(
            filename=filename,
            file_bytes=file_bytes,
        )

        if validation.validation_passed is not True:

            raise PDFClassificationError(
                "Document validation failed."
            )

        if validation.document_format != DocumentFormat.PDF:

            raise PDFClassificationError(
                "Only PDF documents can be classified."
            )

        actual_hash = hashlib.sha256(
            file_bytes
        ).hexdigest()

        if (
            validation.file_hash != actual_hash
            or validation.file_size_bytes != len(file_bytes)
        ):

            raise PDFClassificationIntegrityError(
                "PDF document identity mismatch."
            )

        classifications = []

        try:

            with BytesIO(file_bytes) as stream:

                reader = PdfReader(
                    stream,
                    strict=False,
                )

                if reader.is_encrypted:

                    raise PDFClassificationError(
                        "Encrypted PDFs are not supported."
                    )

                total_pages = len(reader.pages)

                if total_pages < 1:

                    raise PDFClassificationError(
                        "PDF contains no pages."
                    )

                if total_pages > MAX_PDF_PAGES:

                    raise PDFClassificationLimitError(
                        "PDF page count limit exceeded."
                    )

                for index, page in enumerate(
                    reader.pages,
                    start=1,
                ):

                    classification = classify_pdf_page(
                        page,
                        index,
                    )

                    classifications.append(
                        classification
                    )

        except PDFClassificationError:

            raise

        except Exception:

            raise PDFClassificationError(
                "Unable to classify the PDF document."
            ) from None

        if len(classifications) != total_pages:

            raise PDFClassificationIntegrityError(
                "PDF classification page count mismatch."
            )

        groups = {
            page_type: []
            for page_type in PDFPageType
        }

        for page in classifications:

            groups[page.page_type].append(
                page.page_number
            )

        vision_candidates = [
            page.page_number
            for page in classifications
            if page.requires_vision
        ]

        warnings = [
            "Page classification is heuristic and "
            "does not establish document authenticity."
        ]

        if groups[PDFPageType.BLANK]:

            warnings.append(
                "Apparently blank pages require review "
                "before evidence is considered complete."
            )

        if groups[PDFPageType.UNCERTAIN]:

            warnings.append(
                "Some pages require additional "
                "visual verification."
            )

        return PDFClassificationResult(
            filename=validation.filename,
            file_hash=actual_hash,
            file_size_bytes=len(file_bytes),
            total_pages=total_pages,
            pages=classifications,
            text_pages=groups[PDFPageType.TEXT],
            scanned_pages=groups[PDFPageType.SCANNED_IMAGE],
            mixed_pages=groups[PDFPageType.MIXED_CONTENT],
            blank_pages=groups[PDFPageType.BLANK],
            uncertain_pages=groups[PDFPageType.UNCERTAIN],
            vision_candidate_pages=vision_candidates,
            requires_vision=bool(vision_candidates),
            requires_review=any(
                page.requires_review
                for page in classifications
            ),
            processing_time_seconds=(
                time.perf_counter() - started_at
            ),
            warnings=warnings,
        )


# ============================================================
# GLOBAL INSTANCE
# ============================================================

pdf_classifier = PDFClassifier()


# ============================================================
# PUBLIC API
# ============================================================

def classify_pdf_document(
    filename: str,
    file_bytes: bytes,
) -> PDFClassificationResult:

    return pdf_classifier.classify(
        filename=filename,
        file_bytes=file_bytes,
    )


def get_pdf_classifier_capabilities() -> dict:

    return {
        "supported_format": "PDF",
        "classification_engine": "pypdf",
        "classification_strategy": "heuristic",
        "supported_page_types": [
            page_type.value
            for page_type in PDFPageType
        ],
        "maximum_pdf_pages": MAX_PDF_PAGES,
        "maximum_page_text_characters": (
            MAX_PAGE_TEXT_CHARACTERS
        ),
        "maximum_page_operations": MAX_PAGE_OPERATIONS,
        "maximum_resource_depth": MAX_RESOURCE_DEPTH,
        "maximum_resource_objects": MAX_RESOURCE_OBJECTS,
        "text_page_detection": True,
        "image_resource_detection": True,
        "mixed_content_detection": True,
        "blank_page_detection": True,
        "uncertain_page_detection": True,
        "inline_image_detection": True,
        "nested_resource_inspection": True,
        "invisible_text_indicator_detection": True,
        "document_identity_validation": True,
        "multilingual_character_support": True,
        "vision_candidate_selection": True,
        "encrypted_pdf_support": False,
        "external_ai_calls": False,
        "raw_file_persistence": False,
        "gpu_required": False,
        "process_isolation": False,
        "ocr_supported": False,
    }