"""ponytail: simple image crop around a point."""

import logging
from pathlib import Path
from typing import Optional

logger = logging.getLogger(__name__)


def crop_around_point(image_path: str, x_norm: float, y_norm: float,
                      margin_ratio: float = 0.15, output_path: Optional[str] = None) -> Optional[str]:
    """Crop image around normalized coordinate (0-1). Returns output path or None."""
    try:
        from PIL import Image
    except ImportError:
        logger.debug("PIL not available")
        return None

    img = Image.open(image_path)
    w, h = img.size
    cx, cy = int(x_norm * w), int(y_norm * h)
    margin_x, margin_y = int(w * margin_ratio), int(h * margin_ratio)
    left, top = max(0, cx - margin_x), max(0, cy - margin_y)
    right, bottom = min(w, cx + margin_x), min(h, cy + margin_y)

    if right <= left or bottom <= top:
        return None

    crop = img.crop((left, top, right, bottom))
    if output_path is None:
        stem = Path(image_path).stem
        output_path = str(Path(image_path).parent / f"{stem}_crop.png")
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    crop.save(output_path)
    return output_path
