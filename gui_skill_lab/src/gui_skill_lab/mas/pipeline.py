"""Full MAS extraction pipeline — orchestrates all 9 stages."""

import logging
from pathlib import Path
from typing import Optional

from gui_skill_lab.utils.config import Config, save_config_snapshot
from gui_skill_lab.datasets.registry import get_adapter
from gui_skill_lab.sampling.filters import filter_by_min_steps, filter_by_completion
from gui_skill_lab.sampling.stratified_sampler import stratified_sample
from gui_skill_lab.mas.trajectory_segmenter import TrajectorySegmenter
from gui_skill_lab.mas.procedure_clusterer import ProcedureClusterer
from gui_skill_lab.mas.contrastive_procedure_miner import ContrastiveProcedureMiner
from gui_skill_lab.mas.skill_draft_agent import SkillDraftAgent
from gui_skill_lab.mas.visual_grounding_agent import VisualGroundingAgent
from gui_skill_lab.mas.counterfactual_failure_critic import CounterfactualFailureCritic
from gui_skill_lab.mas.offline_skill_utility_agent import OfflineSkillUtilityAgent
from gui_skill_lab.mas.skill_library_manager import SkillLibraryManager
from gui_skill_lab.schemas.dataset import DatasetInspectionReport
from gui_skill_lab.utils.hashing import hash_text

logger = logging.getLogger(__name__)


def inspect_datasets(cfg: Config) -> list[DatasetInspectionReport]:
    reports = []
    for ds_cfg in cfg["datasets"]:
        adapter_cls = get_adapter(ds_cfg["name"])
        adapter = adapter_cls(**{k: v for k, v in ds_cfg.items() if k != "name"})

        items = adapter.discover()
        if not items:
            reports.append(DatasetInspectionReport(dataset_name=ds_cfg["name"]))
            continue

        loadable = 0
        domains = {}
        apps = {}
        total_steps = 0
        missing_screenshots = 0
        missing_dom = 0
        action_types = {}

        limit = ds_cfg.get("max_trajectories", len(items))
        for item in items[:limit]:
            try:
                traj = adapter.load_trajectory(item)
                loadable += 1
                total_steps += len(traj.steps)
                dom = traj.domain or "unknown"
                domains[dom] = domains.get(dom, 0) + 1
                if traj.app:
                    apps[traj.app] = apps.get(traj.app, 0) + 1

                for step in traj.steps:
                    if step.action:
                        at = step.action.action_type
                        action_types[at] = action_types.get(at, 0) + 1
                    if step.observation:
                        if step.observation.screenshot_path:
                            if not Path(step.observation.screenshot_path).exists():
                                missing_screenshots += 1
                        if step.observation.dom_path and not step.observation.text_summary:
                            missing_dom += 1
            except Exception as e:
                logger.warning(f"Failed to load item from {ds_cfg['name']}: {e}")

        avg_len = total_steps / loadable if loadable else 0
        reports.append(DatasetInspectionReport(
            dataset_name=ds_cfg["name"],
            num_discovered=len(items),
            num_loadable=loadable,
            platform=ds_cfg.get("platform", ""),
            domain_distribution=domains,
            app_distribution=apps,
            avg_trajectory_length=round(avg_len, 1),
            num_missing_screenshots=missing_screenshots,
            num_missing_ui_trees=0,
            num_missing_dom=missing_dom,
            action_type_distribution=action_types,
        ))
    return reports


def segment_trajectories(cfg: Config, trajectories: list) -> list:
    seg_cfg = cfg._data.get("segmentation", {})
    segmenter = TrajectorySegmenter(
        min_segment_steps=seg_cfg.get("min_segment_steps", 2),
        max_segment_steps=seg_cfg.get("max_segment_steps", 15),
        drop_trivial_segments=seg_cfg.get("drop_trivial_segments", True),
    )
    return segmenter.run(trajectories)


def extract_skills(cfg: Config) -> str:
    output_dir = cfg._data.get("project", {}).get("output_dir", "outputs/skillbank_v0")
    save_config_snapshot(cfg, output_dir)

    # Stage 1: load trajectories
    all_trajs = []
    for ds_cfg in cfg["datasets"]:
        adapter_cls = get_adapter(ds_cfg["name"])
        adapter = adapter_cls(**{k: v for k, v in ds_cfg.items() if k != "name"})
        count = 0
        max_t = ds_cfg.get("max_trajectories")
        for traj in adapter.iter_trajectories(limit=max_t):
            all_trajs.append(traj)
            count += 1
        logger.info(f"Loaded {count} trajectories from {ds_cfg['name']}")

    # sampling
    sampling_cfg = cfg._data.get("sampling", {})
    all_trajs = [t for t in all_trajs if filter_by_min_steps(t, cfg._data.get("segmentation", {}).get("min_segment_steps", 2))]
    if sampling_cfg.get("prefer_success", True):
        all_trajs = [t for t in all_trajs if filter_by_completion(t, True)]
    max_total = sampling_cfg.get("max_total_trajectories", len(all_trajs))
    all_trajs = stratified_sample(all_trajs, max_total, cfg._data.get("project", {}).get("random_seed", 42))
    logger.info(f"After sampling: {len(all_trajs)} trajectories")

    # Stage 2: segmentation
    segments = segment_trajectories(cfg, all_trajs)
    logger.info(f"Stage 2 - Segmentation: {len(segments)} segments")

    # Stage 3: clustering
    clust_cfg = cfg._data.get("clustering", {})
    clusterer = ProcedureClusterer(
        min_cluster_size=clust_cfg.get("min_cluster_size", 2),
        enable_cross_source_alignment=clust_cfg.get("enable_cross_source_alignment", True),
    )
    clusters = clusterer.run(segments)
    logger.info(f"Stage 3 - Clustering: {len(clusters)} clusters")

    # Stage 4: contrastive mining
    contrastive_cfg = cfg._data.get("contrastive_mining", {})
    miner = ContrastiveProcedureMiner(
        enable_positive_pairs=contrastive_cfg.get("enable_positive_pairs", True),
        enable_weak_negatives=contrastive_cfg.get("enable_weak_negatives", True),
        enable_hard_negatives=contrastive_cfg.get("enable_hard_negatives", True),
        random_seed=cfg._data.get("project", {}).get("random_seed", 42),
    )
    clusters = miner.run(clusters, segments)
    logger.info(f"Stage 4 - Contrastive Mining: {len(clusters)} enriched clusters")

    # Stage 5: skill drafting
    max_skills = cfg._data.get("mas", {}).get("max_skills", len(clusters))
    clusters = clusters[:max_skills]
    drafter = SkillDraftAgent()
    skills = drafter.run(clusters, segments)
    logger.info(f"Stage 5 - Skill Draft: {len(skills)} draft skills")

    # Stage 6: visual grounding
    vis_cfg = cfg._data.get("visual_grounding", {})
    if vis_cfg.get("enabled", True):
        grounder = VisualGroundingAgent(
            copy_images_to_skillbank=vis_cfg.get("copy_images_to_skillbank", True),
            generate_focus_crops=vis_cfg.get("generate_focus_crops", True),
            crop_margin_ratio=vis_cfg.get("crop_margin_ratio", 0.20),
            max_keyframes_per_state=vis_cfg.get("max_keyframes_per_state", 3),
            allow_text_only_fallback=vis_cfg.get("allow_text_only_fallback", True),
        )
        skills = grounder.run(skills, segments, output_dir)
        logger.info(f"Stage 6 - Visual Grounding: {len(skills)} skills")
    else:
        for s in skills:
            s.metadata["visual_evidence"] = "disabled"

    # Stage 7: counterfactual failure criticism
    critic = CounterfactualFailureCritic()
    skills = critic.run(skills)
    logger.info(f"Stage 7 - Failure Critic: reviewed {len(skills)} skills")

    # Stage 8: utility scoring
    util_cfg = cfg._data.get("utility", {})
    if util_cfg.get("enabled", True):
        scorer = OfflineSkillUtilityAgent(min_overall_score=util_cfg.get("min_overall_score", 0.3))
        skills = scorer.run(skills)
        logger.info(f"Stage 8 - Utility Scoring: scored {len(skills)} skills")

    # Stage 9: library management
    audit_cfg = cfg._data.get("audit", {})
    manager = SkillLibraryManager(
        min_overall_score=util_cfg.get("min_overall_score", 0.3),
        block_test_split=audit_cfg.get("block_test_split", True),
        fail_on_raw_replay=audit_cfg.get("fail_on_raw_replay", True),
        fail_on_missing_source_ids=audit_cfg.get("fail_on_missing_source_ids", True),
    )
    output_path = manager.run(skills, output_dir)
    logger.info(f"Stage 9 - Library Manager: exported to {output_path}")

    # ponytail: save segments alongside SkillBank for downstream SFT build
    import json
    with open(Path(output_dir) / "segments.json", "w") as f:
        json.dump([s.model_dump(mode="json") for s in segments], f, ensure_ascii=False)

    # Summary
    num_grounded = sum(1 for s in skills if s.metadata.get("visual_evidence") != "missing")
    return {
        "output_path": output_path,
        "num_trajectories": len(all_trajs),
        "num_segments": len(segments),
        "num_clusters": len(clusters),
        "num_drafted_skills": len(skills),
        "num_visually_grounded": num_grounded,
        "num_audited": len(skills),
    }
