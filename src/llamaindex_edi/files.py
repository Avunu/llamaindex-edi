# Copyright (c) 2026 Avunu LLC. MIT License, see LICENSE.

"""Which files are worth importing. Pure: decided from the file name and size alone."""

import os

# An image this small, of one of these types, is a logo or a signature, not a document.
INLINE_IMAGE_EXTENSIONS = ("png", "jpg", "jpeg", "gif")
INLINE_IMAGE_MAX_BYTES = 15 * 1024


def is_candidate_file(file_name: str | None, allowed_extensions: str | None) -> bool:
    """True when the file's extension is one of the comma-separated allowed_extensions, ignoring case and dots.

    Whether an image is inline, or too small to be a document, is decided later, by is_small_image and the app.
    """
    return extension(file_name) in parse_extensions(allowed_extensions)


def parse_extensions(raw: str | None) -> set[str]:
    """The comma-separated extensions in raw, lowercased and without dots."""
    parts = (part.strip().lstrip(".").lower() for part in (raw or "").split(","))
    return {part for part in parts if part}


def extension(file_name: str | None) -> str:
    """The lowercased extension of file_name without its dot, or ""."""
    return os.path.splitext(file_name or "")[1].lstrip(".").lower()


def is_small_image(file_name: str | None, file_size: int | None) -> bool:
    """True for an image under INLINE_IMAGE_MAX_BYTES. An unknown size is not small."""
    if file_size is None:
        return False
    return extension(file_name) in INLINE_IMAGE_EXTENSIONS and file_size < INLINE_IMAGE_MAX_BYTES
