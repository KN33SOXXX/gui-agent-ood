"""CLI entry point for gui_skill_lab — all experiment stages."""

import argparse
import json
import sys
import yaml
from pathlib import Path
from datetime import datetime

from gui_skill_lab.utils.logging import setup_logging
from gui_skill_lab.utils.config import load_config, save_config_snapshot
from gui_skill_lab.utils.io import read_jsonl, read_json, write_jsonl, write_json
from gui_skill_lab.mas.pipeline import inspect_datasets, segment_trajectories as do_segment, extract_skills
from gui_skill_lab.schemas.trajectory import UnifiedTrajectory
from gui_skill_lab.schemas.skill import MultimodalSkillPackage
from gui_skill_lab.schemas.segment import ProceduralSegment
from gui_skill_lab.sft.data_builder import build_sft_data

import logging
logger = logging.getLogger(__name__)


# ── helpers ──────────────────────────────────────────────────────────────────

def _parse_bool(v):
    if isinstance(v, bool): return v
    return str(v).lower() in ("1", "true", "yes", "y")


# ── existing commands (unchanged logic, just kept) ──────────────────────────

def cmd_inspect(args):
    cfg = load_config(args.config)
    reports = inspect_datasets(cfg)
    for r in reports:
        print(f"\n=== {r.dataset_name} ===")
        print(f"  Discovered: {r.num_discovered}")
        print(f"  Loadable: {r.num_loadable}")
        print(f"  Platform: {r.platform}")
        print(f"  Avg trajectory length: {r.avg_trajectory_length}")
        print(f"  Missing screenshots: {r.num_missing_screenshots}")
        print(f"  Missing DOM: {r.num_missing_dom}")
        if r.domain_distribution:
            print(f"  Domains: {dict(list(r.domain_distribution.items())[:10])}")
        if r.action_type_distribution:
            print(f"  Action types: {dict(sorted(r.action_type_distribution.items(), key=lambda x: -x[1])[:15])}")


def cmd_segment(args):
    cfg = load_config(args.config)
    from gui_skill_lab.datasets.registry import get_adapter
    from gui_skill_lab.sampling.filters import filter_by_min_steps, filter_by_completion

    all_trajs = []
    for ds_cfg in cfg["datasets"]:
        adapter_cls = get_adapter(ds_cfg["name"])
        adapter = adapter_cls(**{k: v for k, v in ds_cfg.items() if k != "name"})
        for traj in adapter.iter_trajectories(limit=ds_cfg.get("max_trajectories")):
            all_trajs.append(traj)

    seg_cfg = cfg._data.get("segmentation", {})
    all_trajs = [t for t in all_trajs if filter_by_min_steps(t, seg_cfg.get("min_segment_steps", 2))]
    segments = do_segment(cfg, all_trajs)

    output = args.output or "outputs/segments_smoke.jsonl"
    with open(output, "w") as f:
        for seg in segments:
            f.write(json.dumps(seg.model_dump(mode="json"), ensure_ascii=False) + "\n")

    print(f"\nSegmented {len(all_trajs)} trajectories -> {len(segments)} segments")
    print(f"Segments saved to: {output}")


def cmd_extract_skills(args):
    cfg = load_config(args.config)
    if args.output:
        cfg._data.setdefault("project", {})["output_dir"] = args.output
    summary = extract_skills(cfg)
    print(f"\n=== Skill Extraction ===")
    for k, v in summary.items():
        if k != "output_path":
            print(f"  {k}: {v}")
    print(f"  Output: {summary['output_path']}")


# ── Stage 2: enhanced build-sft-data ────────────────────────────────────────

def cmd_build_sft(args):
    import yaml
    cfg = load_config(args.config)

    # load skillbank
    skillbank_dir = Path(args.skillbank)
    skills = []
    if skillbank_dir.exists():
        for f in sorted(skillbank_dir.glob("skills/*/skill.json")):
            try:
                skills.append(MultimodalSkillPackage(**read_json(str(f))))
            except Exception as e:
                logger.warning(f"Skip {f}: {e}")

    if not skills:
        print("No skills found. Run extract-skills first.", file=sys.stderr)
        sys.exit(1)

    # load segments from skillbank dir (saved during extract-skills)
    seg_file = skillbank_dir / "segments.json"
    all_trajs = []
    all_segments = []
    if seg_file.exists():
        all_segments = [ProceduralSegment(**s) for s in read_json(str(seg_file))]
    else:
        # fallback: regenerate from config datasets
        ds_list = cfg._data.get("datasets", [])
        if not ds_list:
            ds_list = [
                {"name": "synthetic_opencua", "root": "tests/fixtures/tiny_dataset",
                 "platform": "desktop_ubuntu", "max_trajectories": 5},
                {"name": "synthetic_mind2web", "root": "tests/fixtures/tiny_dataset",
                 "platform": "web", "max_trajectories": 5},
            ]
        for ds_cfg in ds_list:
            from gui_skill_lab.datasets.registry import get_adapter
            adapter_cls = get_adapter(ds_cfg["name"])
            adapter = adapter_cls(**{k: v for k, v in ds_cfg.items() if k != "name"})
            for traj in adapter.iter_trajectories(limit=ds_cfg.get("max_trajectories")):
                all_trajs.append(traj)
        all_segments = do_segment(cfg, all_trajs)

    output = args.output or "outputs/sft/skill_sft_v0.jsonl"
    result = build_sft_data(all_trajs, all_segments, skills, output,
                            random_seed=cfg._data.get("project", {}).get("random_seed", 42))

    # stats
    samples = list(read_jsonl(result))
    stats = {
        "num_samples": len(samples),
        "num_skill_selection": sum(1 for s in samples if s.get("sample_type") == "skill_selection"),
        "num_state_recognition": sum(1 for s in samples if s.get("sample_type") == "state_recognition"),
        "num_next_action": sum(1 for s in samples if s.get("sample_type") == "next_action"),
        "num_failure_rejection": sum(1 for s in samples if s.get("sample_type") == "failure_rejection"),
        "num_unique_skills": len(skills),
        "num_unique_trajectories": len(all_trajs),
        "missing_image_count": sum(1 for s in samples if not s.get("observation_path")),
    }
    out_dir = Path(output).parent
    write_json(str(out_dir / "stats.json"), stats)

    manifest = {"timestamp": datetime.now().isoformat(), "output": output, "skillbank": args.skillbank}
    write_json(str(out_dir / "data_manifest.json"), manifest)
    save_config_snapshot(cfg, str(out_dir))

    print(f"\nSFT data built: {len(samples)} samples -> {result}")
    print(f"  skill_selection: {stats['num_skill_selection']}")
    print(f"  state_recognition: {stats['num_state_recognition']}")
    print(f"  next_action: {stats['num_next_action']}")
    print(f"  failure_rejection: {stats['num_failure_rejection']}")


# ── Stage 3: train-sft ──────────────────────────────────────────────────────

def cmd_train_sft(args):
    cfg = load_config(args.config)
    model_cfg = cfg._data.get("model", {})
    data_cfg = cfg._data.get("data", {})
    training_cfg = cfg._data.get("training", {})
    runtime = {**cfg._data.get("runtime", {}),
               "dry_run": _parse_bool(args.dry_run), "smoke": _parse_bool(args.smoke)}

    from gui_skill_lab.training.sft_trainer import run_sft_training
    out = run_sft_training(model_cfg, data_cfg, training_cfg, runtime)
    print(f"\nSFT training output: {out}")


# ── Stage 4: infer-on-sample ────────────────────────────────────────────────

def cmd_infer_on_sample(args):
    dry_run = _parse_bool(args.dry_run)
    from gui_skill_lab.inference.policy_runner import PolicyRunner
    from gui_skill_lab.inference.action_parser import parse_model_output

    runner = PolicyRunner(args.skillbank, args.model, dry_run=dry_run)

    # load sample
    sample_path = args.sample
    sample = None
    if Path(sample_path).exists():
        for i, s in enumerate(read_jsonl(sample_path)):
            if i == args.index:
                sample = s
                break
    if sample is None:
        sample = {"instruction": "test task", "observation_path": ""}

    result = runner.step(
        instruction=sample.get("instruction", "test task"),
        observation_path=sample.get("observation_path", ""),
        observation_summary=sample.get("observation_path", ""),
    )
    print(f"\nInference result:")
    print(f"  Selected skill: {result.get('selected_skill')}")
    print(f"  State: {result.get('state_id')}")
    print(f"  Subgoal: {result.get('subgoal', '')[:100]}")
    print(f"  Candidate skills: {result.get('candidate_skills', [])}")


# ── Stage 5: rollout ────────────────────────────────────────────────────────

def cmd_rollout(args):
    cfg = load_config(args.config)
    env_cfg = cfg._data.get("env", {})
    agent_cfg = cfg._data.get("agent", {})
    sampling_cfg = cfg._data.get("sampling", {})
    output_cfg = cfg._data.get("output", {})
    runtime = {**cfg._data.get("runtime", {}),
               "dry_run": _parse_bool(args.dry_run), "smoke": _parse_bool(args.smoke)}

    dry_run = runtime["dry_run"]
    smoke = runtime["smoke"]

    from gui_skill_lab.envs.env_registry import get_env
    from gui_skill_lab.inference.policy_runner import PolicyRunner
    from gui_skill_lab.rollout.rollout_manager import RolloutManager

    env_cls = get_env(env_cfg["name"])
    env = env_cls(dry_run=dry_run, **{k: v for k, v in env_cfg.items() if k != "name"})

    skillbank_path = agent_cfg.get("skillbank_path", "outputs/skillbank_v0")
    runner = PolicyRunner(skillbank_path, agent_cfg.get("model_path", ""),
                          top_k_skills=agent_cfg.get("top_k_skills", 5),
                          use_state_cards=agent_cfg.get("use_state_cards", True),
                          dry_run=dry_run)

    output_dir = output_cfg.get("rollout_dir",
        f"outputs/rollouts/{env_cfg['name']}_{datetime.now().strftime('%Y%m%d_%H%M%S')}")

    manager = RolloutManager(env, runner, sampling_cfg, output_dir, dry_run=dry_run, smoke=smoke)
    out = manager.run()
    print(f"\nRollout output: {out}")


# ── Stage 6: RL data builders ───────────────────────────────────────────────

def cmd_build_rejection_sft(args):
    from gui_skill_lab.rl_data.rejection_sft_builder import build_rejection_sft
    out = build_rejection_sft(args.rollouts, args.output,
                               dry_run=_parse_bool(args.dry_run))
    print(f"Rejection SFT data: {out}")


def cmd_build_preference_data(args):
    from gui_skill_lab.rl_data.preference_pair_builder import build_preference_pairs
    out = build_preference_pairs(args.rollouts, args.output,
                                  dry_run=_parse_bool(args.dry_run))
    print(f"Preference data: {out}")


def cmd_build_grpo_data(args):
    from gui_skill_lab.rl_data.grpo_batch_builder import build_grpo_batches
    out = build_grpo_batches(args.rollouts, args.output,
                              dry_run=_parse_bool(args.dry_run))
    print(f"GRPO data: {out}")


# ── Stage 6b: RL training ───────────────────────────────────────────────────

def _rl_train_common(args, trainer_fn):
    cfg = load_config(args.config)
    model_cfg = cfg._data.get("model", {})
    data_cfg = cfg._data.get("data", {})
    training_cfg = cfg._data.get("training", {})
    runtime = {"dry_run": _parse_bool(args.dry_run), "smoke": _parse_bool(args.smoke)}
    out = trainer_fn(model_cfg, data_cfg, training_cfg, runtime)
    print(f"Training output: {out}")


def cmd_train_rejection_sft(args):
    from gui_skill_lab.training.sft_trainer import run_sft_training
    _rl_train_common(args, run_sft_training)


def cmd_train_dpo(args):
    from gui_skill_lab.training.dpo_trainer import run_dpo_training
    _rl_train_common(args, run_dpo_training)


def cmd_train_grpo(args):
    from gui_skill_lab.training.dpo_trainer import run_grpo_training
    _rl_train_common(args, run_grpo_training)


# ── Stage 8: eval ───────────────────────────────────────────────────────────

def cmd_eval(args):
    cfg = load_config(args.config)
    from gui_skill_lab.evaluation.evaluator import run_evaluation
    out = run_evaluation(cfg._data.get("eval", {}),
                          dry_run=_parse_bool(args.dry_run),
                          smoke=_parse_bool(args.smoke))
    print(f"\nEvaluation output: {out}")


# ── Stage 9: run-experiment ─────────────────────────────────────────────────

def cmd_run_experiment(args):
    from gui_skill_lab.experiment.runner import run_experiment
    out = run_experiment(args.config)
    print(f"\nExperiment output: {out}")


# ── main ────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="gui_skill_lab — full experiment framework")
    sub = parser.add_subparsers(dest="command")

    # Stage 1
    p = sub.add_parser("inspect-dataset")
    p.add_argument("--config", required=True)
    p.set_defaults(func=lambda a: cmd_inspect(a))

    p = sub.add_parser("segment-trajectories")
    p.add_argument("--config", required=True); p.add_argument("--output")
    p.set_defaults(func=lambda a: cmd_segment(a))

    p = sub.add_parser("extract-skills")
    p.add_argument("--config", required=True); p.add_argument("--output")
    p.set_defaults(func=lambda a: cmd_extract_skills(a))

    # Stage 2
    p = sub.add_parser("build-sft-data")
    p.add_argument("--config", required=True)
    p.add_argument("--skillbank", required=True)
    p.add_argument("--output")
    p.set_defaults(func=lambda a: cmd_build_sft(a))

    # Stage 3
    p = sub.add_parser("train-sft")
    p.add_argument("--config", required=True)
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--smoke", action="store_true")
    p.set_defaults(func=lambda a: cmd_train_sft(a))

    # Stage 4
    p = sub.add_parser("infer-on-sample")
    p.add_argument("--skillbank", required=True)
    p.add_argument("--model", required=True)
    p.add_argument("--sample", required=True)
    p.add_argument("--index", type=int, default=0)
    p.add_argument("--dry-run", action="store_true")
    p.set_defaults(func=lambda a: cmd_infer_on_sample(a))

    # Stage 5
    p = sub.add_parser("rollout")
    p.add_argument("--config", required=True)
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--smoke", action="store_true")
    p.set_defaults(func=lambda a: cmd_rollout(a))

    # Stage 6
    p = sub.add_parser("build-rejection-sft-data")
    p.add_argument("--rollouts", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--dry-run", action="store_true")
    p.set_defaults(func=lambda a: cmd_build_rejection_sft(a))

    p = sub.add_parser("build-preference-data")
    p.add_argument("--rollouts", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--dry-run", action="store_true")
    p.set_defaults(func=lambda a: cmd_build_preference_data(a))

    p = sub.add_parser("build-grpo-data")
    p.add_argument("--rollouts", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--dry-run", action="store_true")
    p.set_defaults(func=lambda a: cmd_build_grpo_data(a))

    p = sub.add_parser("train-rejection-sft")
    p.add_argument("--config", required=True)
    p.add_argument("--dry-run", action="store_true"); p.add_argument("--smoke", action="store_true")
    p.set_defaults(func=lambda a: cmd_train_rejection_sft(a))

    p = sub.add_parser("train-dpo")
    p.add_argument("--config", required=True)
    p.add_argument("--dry-run", action="store_true"); p.add_argument("--smoke", action="store_true")
    p.set_defaults(func=lambda a: cmd_train_dpo(a))

    p = sub.add_parser("train-grpo")
    p.add_argument("--config", required=True)
    p.add_argument("--dry-run", action="store_true"); p.add_argument("--smoke", action="store_true")
    p.set_defaults(func=lambda a: cmd_train_grpo(a))

    # Stage 8
    p = sub.add_parser("eval")
    p.add_argument("--config", required=True)
    p.add_argument("--dry-run", action="store_true"); p.add_argument("--smoke", action="store_true")
    p.set_defaults(func=lambda a: cmd_eval(a))

    # Stage 9
    p = sub.add_parser("run-experiment")
    p.add_argument("--config", required=True)
    p.set_defaults(func=lambda a: cmd_run_experiment(a))

    args = parser.parse_args()
    setup_logging()
    if hasattr(args, 'func'):
        args.func(args)
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
