"""LoRA utilities — setup, merge, save."""

import logging

logger = logging.getLogger(__name__)


def setup_lora(model, lora_config: dict):
    """Apply LoRA to model. Returns peft model."""
    try:
        from peft import LoraConfig, get_peft_model, TaskType
    except ImportError:
        raise ImportError("peft not available. Install: pip install peft")

    lora_cfg = LoraConfig(
        r=lora_config.get("lora_r", 64),
        lora_alpha=lora_config.get("lora_alpha", 128),
        lora_dropout=lora_config.get("lora_dropout", 0.05),
        task_type=TaskType.CAUSAL_LM,
        target_modules=lora_config.get("target_modules", ["q_proj", "v_proj", "k_proj", "o_proj"]),
    )
    model = get_peft_model(model, lora_cfg)
    model.print_trainable_parameters()
    return model


def save_lora(model, processor, output_dir: str):
    """Save LoRA adapter and processor."""
    from pathlib import Path
    out = Path(output_dir) / "adapter_model"
    out.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(out))
    if processor:
        processor.save_pretrained(str(out))
    logger.info(f"LoRA adapter saved to {out}")
