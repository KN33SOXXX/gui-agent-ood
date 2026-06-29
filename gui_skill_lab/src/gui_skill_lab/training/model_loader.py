"""ponytail: minimal model loader, config-driven, dry-run supported."""

import logging
from pathlib import Path
from typing import Optional

logger = logging.getLogger(__name__)


def load_model_and_processor(model_config: dict):
    """Load model + processor. Returns None placeholders on dry-run."""
    model_path = model_config.get("model_name_or_path", "")
    dry_run = model_config.get("_dry_run", False)

    if dry_run:
        logger.info(f"[DRY-RUN] Would load model from {model_path}")
        return None, None

    if not model_path or not Path(model_path).exists():
        raise FileNotFoundError(
            f"Model path not found: {model_path}. "
            "Set model_name_or_path in config or use --dry-run."
        )

    try:
        from transformers import AutoModelForVision2Seq, AutoProcessor
    except ImportError:
        raise ImportError(
            "transformers not available. Install with: pip install transformers accelerate"
        )

    model_type = model_config.get("model_type", "qwen_vl")
    logger.info(f"Loading {model_type} model from {model_path}")

    processor = AutoProcessor.from_pretrained(
        model_path, trust_remote_code=model_config.get("trust_remote_code", True)
    )
    model = AutoModelForVision2Seq.from_pretrained(
        model_path,
        trust_remote_code=model_config.get("trust_remote_code", True),
        torch_dtype="auto",
    )
    return model, processor


def check_training_deps():
    """Verify training deps are available. Raises if missing."""
    missing = []
    for pkg in ["torch", "transformers", "peft"]:
        try:
            __import__(pkg)
        except ImportError:
            missing.append(pkg)
    if missing:
        raise ImportError(
            f"Missing training deps: {', '.join(missing)}. "
            f"Install: pip install {' '.join(missing)}"
        )
