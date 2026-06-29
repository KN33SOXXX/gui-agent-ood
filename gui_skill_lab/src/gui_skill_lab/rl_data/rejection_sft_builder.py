"""Rejection SFT data builder — from rollouts to SFT jsonl."""

import json
import logging
from pathlib import Path

logger = logging.getLogger(__name__)


def build_rejection_sft(rollout_dir: str, output_path: str,
                        selection_cfg: dict = None, dry_run: bool = False) -> str:
    """Select successful/partial episodes from rollouts and build SFT data."""
    selection_cfg = selection_cfg or {}
    include_statuses = selection_cfg.get("include_status", ["success", "partial"])
    min_reward = selection_cfg.get("min_total_reward", 0.5)

    if dry_run:
        logger.info(f"[DRY-RUN] Would build rejection SFT from {rollout_dir} -> {output_path}")
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        Path(output_path).touch()
        return output_path

    rollout_path = Path(rollout_dir)
    if not rollout_path.exists():
        logger.error(f"Rollout dir not found: {rollout_dir}")
        return ""

    samples = []
    episodes_dir = rollout_path / "episodes"
    if episodes_dir.exists():
        for ep_file in episodes_dir.glob("*.json"):
            try:
                ep = json.loads(ep_file.read_text())
                if ep.get("final_status") in include_statuses and ep.get("total_reward", 0) >= min_reward:
                    for step in ep.get("steps", []):
                        samples.append({
                            "sample_type": "rejection_sft",
                            "instruction": ep["task_instruction"],
                            "observation_path": step.get("observation_path", ""),
                            "selected_skill": step.get("selected_skill"),
                            "parsed_action": step.get("parsed_action"),
                            "reward": step.get("reward", 0),
                            "metadata": {"episode_id": ep["episode_id"], "env": ep.get("env")},
                        })
            except Exception as e:
                logger.warning(f"Skip {ep_file}: {e}")

    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w") as f:
        for s in samples:
            f.write(json.dumps(s, ensure_ascii=False) + "\n")

    logger.info(f"Rejection SFT: {len(samples)} samples -> {output_path}")
    return output_path
