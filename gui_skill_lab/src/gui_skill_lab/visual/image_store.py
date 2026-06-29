"""ponytail: minimal image store — tracks image paths and copies."""

import shutil
from pathlib import Path
import logging

logger = logging.getLogger(__name__)


class ImageStore:
    """Track and copy images from source to destination."""

    def __init__(self, base_dir: str):
        self.base_dir = Path(base_dir)
        self.base_dir.mkdir(parents=True, exist_ok=True)

    def copy(self, src_path: str, dest_name: str) -> str:
        src = Path(src_path)
        if not src.exists():
            logger.warning(f"Source image not found: {src_path}")
            return ""
        dst = self.base_dir / dest_name
        shutil.copy2(str(src), str(dst))
        return str(dst)
