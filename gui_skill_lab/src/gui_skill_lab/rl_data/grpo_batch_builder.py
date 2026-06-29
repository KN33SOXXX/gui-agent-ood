"""GRPO batch builder — groups rollouts by task for group-based RL."""

import json
import logging
from pathlib import Path

logger = logging.getLogger(__name__)


def build_grpo_batches(rollout_dir: str, output_path: str,
                       dry_run: bool = False) -> str:
    """Group rollouts by task_id for GRPO training."""
    if dry_run:
        logger.info(f"[DRY-RUN] Would build GRPO batches from {rollout_dir} -> {output_path}")
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        Path(output_path).touch()
        return output_path

    rollout_path = Path(rollout_dir)
    if not rollout_path.exists():
        logger.error(f"Rollout dir not found: {rollout_dir}")
        return ""

    groups = {}
    episodes_dir = rollout_path / "episodes"
    if episodes_dir.exists():
        for ep_file in episodes_dir.glob("*.json"):
            try:
                ep = json.loads(ep_file.read_text())
                tid = ep.get("task_id", "")
                groups.setdefault(tid, []).append(ep)
            except Exception as e:
                logger.warning(f"Skip {ep_file}: {e}")

    batches = []
    for tid, eps in groups.items():
        if len(eps) >= 2:
            batches.append({
                "group_id": f"grp_{tid}",
                "task_id": tid,
                "instruction": eps[0]["task_instruction"],
                "rollouts": [{"episode_id": e["episode_id"], "reward": e["total_reward"]} for e in eps],
            })

    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w") as f:
        for b in batches:
            f.write(json.dumps(b, ensure_ascii=False) + "\n")

    logger.info(f"GRPO batches: {len(batches)} -> {output_path}")
    return output_path
