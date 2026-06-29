"""Preference pair builder — constructs DPO pairs from rollouts."""

import json
import logging
from pathlib import Path

logger = logging.getLogger(__name__)


def build_preference_pairs(rollout_dir: str, output_path: str,
                           dry_run: bool = False) -> str:
    """Pair successful vs failed episodes for the same task."""
    if dry_run:
        logger.info(f"[DRY-RUN] Would build preference pairs from {rollout_dir} -> {output_path}")
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        Path(output_path).touch()
        return output_path

    rollout_path = Path(rollout_dir)
    if not rollout_path.exists():
        logger.error(f"Rollout dir not found: {rollout_dir}")
        return ""

    episodes_by_task = {}
    episodes_dir = rollout_path / "episodes"
    if episodes_dir.exists():
        for ep_file in episodes_dir.glob("*.json"):
            try:
                ep = json.loads(ep_file.read_text())
                tid = ep.get("task_id", "")
                episodes_by_task.setdefault(tid, []).append(ep)
            except Exception as e:
                logger.warning(f"Skip {ep_file}: {e}")

    pairs = []
    for tid, eps in episodes_by_task.items():
        success = [e for e in eps if e.get("final_status") == "success"]
        fail = [e for e in eps if e.get("final_status") in ("fail", "false_done")]
        if success and fail:
            pairs.append({
                "pair_id": f"pair_{tid}",
                "task_id": tid,
                "instruction": eps[0]["task_instruction"],
                "chosen": {
                    "trajectory_ref": success[0]["episode_id"],
                    "reward": success[0]["total_reward"],
                },
                "rejected": {
                    "trajectory_ref": fail[0]["episode_id"],
                    "reward": fail[0]["total_reward"],
                },
            })

    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w") as f:
        for p in pairs:
            f.write(json.dumps(p, ensure_ascii=False) + "\n")

    logger.info(f"Preference pairs: {len(pairs)} -> {output_path}")
    return output_path
