"""Report builder — generates summary.md from eval results."""

from pathlib import Path
from datetime import datetime


def build_report(eval_cfg: dict, metrics: dict, output_dir: Path):
    lines = [
        f"# {eval_cfg.get('suite_name', 'Evaluation')}",
        f"Generated: {datetime.now().isoformat()}",
        "",
        "## Models",
    ]
    for m in eval_cfg.get("models", []):
        lines.append(f"- {m['name']}: {m['path']}")

    lines.extend(["", "## Results"])
    for model_name, m in metrics.items():
        lines.append(f"### {model_name}")
        lines.append(f"- Success rate: {m.get('success_rate', 'N/A')}")
        lines.append(f"- Episodes: {m.get('num_results', 0)}")

    lines.extend(["", "## Environments"])
    for env_cfg in eval_cfg.get("environments", []):
        lines.append(f"- {env_cfg['name']} / {env_cfg.get('split', 'test')}")

    out = output_dir / "summary.md"
    out.write_text("\n".join(lines) + "\n")
    return str(out)
