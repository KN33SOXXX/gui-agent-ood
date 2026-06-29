"""Screenshot utilities."""

import os


def screenshot_exists(path: str) -> bool:
    return bool(path) and os.path.exists(path)


def infer_image_size(path: str) -> tuple[int, int]:
    """Return (width, height) if available."""
    try:
        from PIL import Image
        img = Image.open(path)
        return img.size
    except Exception:
        return (0, 0)
