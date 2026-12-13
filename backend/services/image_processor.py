
import hashlib
import warnings

from io import BytesIO

from PIL import Image, ImageOps, UnidentifiedImageError

from pydantic import BaseModel, Field

from backend.core.config import settings

from backend.agents.evidence_agent import (
    normalize_source_name,
    EvidenceProcessingError,
)


# ============================================================
# CONFIGURATION
# ============================================================

MAX_FILE_SIZE_BYTES = (
    settings.max_upload_size_mb * 1024 * 1024
)

MAX_IMAGE_PIXELS = 20_000_000

MAX_IMAGE_DIMENSION = 12000

MAX_PROCESSED_DIMENSION = 2048

MIN_IMAGE_DIMENSION = 32

SUPPORTED_FORMATS = frozenset({
    "JPEG",
    "PNG",
    "WEBP",
})

SUPPORTED_EXTENSIONS = {
    ".jpg": "JPEG",
    ".jpeg": "JPEG",
    ".png": "PNG",
    ".webp": "WEBP",
}


# ============================================================
# CUSTOM EXCEPTIONS
# ============================================================

class ImageProcessingError(Exception):
    pass


class ImageValidationError(ImageProcessingError):
    pass


class ImageSizeLimitError(ImageProcessingError):
    pass


class UnsupportedImageError(ImageProcessingError):
    pass


# ============================================================
# IMAGE METADATA
# ============================================================

class ImageMetadata(BaseModel):

    filename: str

    original_format: str

    original_width: int = Field(ge=1)

    original_height: int = Field(ge=1)

    original_size_bytes: int = Field(ge=1)

    original_hash: str

    processed_width: int = Field(ge=1)

    processed_height: int = Field(ge=1)

    processed_size_bytes: int = Field(ge=1)

    processed_format: str = "PNG"

    mime_type: str = "image/png"

    resized: bool

    metadata_removed: bool = True


# ============================================================
# PROCESSED IMAGE RESULT
# ============================================================

class ProcessedImage(BaseModel):

    metadata: ImageMetadata

    image_bytes: bytes = Field(
        exclude=True,
        repr=False,
    )


# ============================================================
# FILE VALIDATION
# ============================================================

def validate_image_file(
    file_bytes: bytes,
    filename: str,
) -> tuple[str, str]:

    if not isinstance(file_bytes, bytes):

        raise ImageValidationError(
            "Image content must be bytes."
        )

    if not file_bytes:

        raise ImageValidationError(
            "Image file cannot be empty."
        )

    if len(file_bytes) > MAX_FILE_SIZE_BYTES:

        raise ImageSizeLimitError(
            "Image exceeds the upload size limit."
        )

    try:

        filename = normalize_source_name(
            filename
        )

    except EvidenceProcessingError:

        raise ImageValidationError(
            "Invalid image filename."
        ) from None

    if "." not in filename:

        raise UnsupportedImageError(
            "Image filename requires an extension."
        )

    extension = (
        "." + filename.rsplit(".", 1)[-1].lower()
    )

    expected_format = SUPPORTED_EXTENSIONS.get(
        extension
    )

    if expected_format is None:

        raise UnsupportedImageError(
            "Only JPEG, PNG and WEBP are supported."
        )

    return filename, expected_format


# ============================================================
# IMAGE FINGERPRINT
# ============================================================

def generate_image_hash(
    file_bytes: bytes,
) -> str:

    return hashlib.sha256(
        file_bytes
    ).hexdigest()


# ============================================================
# DIMENSION VALIDATION
# ============================================================

def validate_image_dimensions(
    width: int,
    height: int,
) -> None:

    if (
        width < MIN_IMAGE_DIMENSION
        or height < MIN_IMAGE_DIMENSION
    ):

        raise ImageValidationError(
            "Image dimensions are too small."
        )

    if (
        width > MAX_IMAGE_DIMENSION
        or height > MAX_IMAGE_DIMENSION
    ):

        raise ImageSizeLimitError(
            "Image dimensions exceed the allowed limit."
        )

    if width * height > MAX_IMAGE_PIXELS:

        raise ImageSizeLimitError(
            "Image pixel count exceeds the allowed limit."
        )


# ============================================================
# IMAGE MODE NORMALIZATION
# ============================================================

def normalize_image_mode(
    image: Image.Image,
) -> Image.Image:

    # Preserve visible content when removing
    # transparent backgrounds.

    if (
        image.mode in ("RGBA", "LA")
        or "transparency" in image.info
    ):

        rgba = image.convert("RGBA")

        background = Image.new(
            "RGBA",
            rgba.size,
            (255, 255, 255, 255),
        )

        background.alpha_composite(rgba)

        return background.convert("RGB")

    return image.convert("RGB")


# ============================================================
# IMAGE PROCESSOR
# ============================================================

class ImageProcessor:

    def process(
        self,
        file_bytes: bytes,
        filename: str,
    ) -> ProcessedImage:

        filename, expected_format = (
            validate_image_file(
                file_bytes,
                filename,
            )
        )

        original_hash = generate_image_hash(
            file_bytes
        )

        try:

            with warnings.catch_warnings():

                warnings.simplefilter(
                    "error",
                    Image.DecompressionBombWarning,
                )

                # First pass: validate the image
                # before decoding pixel data.

                with Image.open(
                    BytesIO(file_bytes)
                ) as source:

                    original_format = source.format

                    if (
                        original_format
                        not in SUPPORTED_FORMATS
                    ):

                        raise UnsupportedImageError(
                            "Unsupported image format."
                        )

                    if (
                        original_format
                        != expected_format
                    ):

                        raise ImageValidationError(
                            "Image format does not match "
                            "its file extension."
                        )

                    original_width, original_height = (
                        source.size
                    )

                    validate_image_dimensions(
                        original_width,
                        original_height,
                    )

                    if getattr(source, "n_frames", 1) != 1:

                        raise UnsupportedImageError(
                            "Animated images are not supported."
                        )

                    source.verify()

                # Second pass: decode and process.

                with Image.open(
                    BytesIO(file_bytes)
                ) as source:

                    source.load()

                    oriented = ImageOps.exif_transpose(
                        source
                    )

                    normalized = normalize_image_mode(
                        oriented
                    )

                    original_oriented_size = (
                        normalized.size
                    )

                    normalized.thumbnail(
                        (
                            MAX_PROCESSED_DIMENSION,
                            MAX_PROCESSED_DIMENSION,
                        ),
                        Image.Resampling.LANCZOS,
                    )

                    resized = (
                        normalized.size
                        != original_oriented_size
                    )

                    # Create a fresh image without
                    # inherited EXIF or other metadata.

                    clean_image = Image.new(
                        "RGB",
                        normalized.size,
                    )

                    clean_image.paste(normalized)

                    processed_width = clean_image.width

                    processed_height = clean_image.height

                    with BytesIO() as output:

                        clean_image.save(
                            output,
                            format="PNG",
                            optimize=True,
                        )

                        processed_bytes = (
                            output.getvalue()
                        )

                    clean_image.close()

        except ImageProcessingError:

            raise

        except (
            Image.DecompressionBombError,
            Image.DecompressionBombWarning,
        ):

            raise ImageSizeLimitError(
                "Image exceeds safe processing limits."
            ) from None

        except (
            UnidentifiedImageError,
            OSError,
            ValueError,
            SyntaxError,
        ):

            raise ImageValidationError(
                "Image is invalid or corrupted."
            ) from None

        if len(processed_bytes) > MAX_FILE_SIZE_BYTES:

            raise ImageSizeLimitError(
                "Processed image exceeds the size limit."
            )

        metadata = ImageMetadata(
            filename=filename,
            original_format=original_format,
            original_width=original_width,
            original_height=original_height,
            original_size_bytes=len(file_bytes),
            original_hash=original_hash,
            processed_width=processed_width,
            processed_height=processed_height,
            processed_size_bytes=len(processed_bytes),
            resized=resized,
        )

        return ProcessedImage(
            metadata=metadata,
            image_bytes=processed_bytes,
        )


# ============================================================
# GLOBAL PROCESSOR
# ============================================================

image_processor = ImageProcessor()


# ============================================================
# PUBLIC PROCESSING FUNCTION
# ============================================================

def process_image(
    file_bytes: bytes,
    filename: str,
) -> ProcessedImage:

    return image_processor.process(
        file_bytes,
        filename,
    )
