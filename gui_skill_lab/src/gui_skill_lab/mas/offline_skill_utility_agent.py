"""Offline skill utility agent — heuristic quality scoring."""

import logging
from gui_skill_lab.mas.base_agent import HeuristicAgent
from gui_skill_lab.schemas.skill import MultimodalSkillPackage

logger = logging.getLogger(__name__)


class OfflineSkillUtilityAgent(HeuristicAgent):
    name = "offline_skill_utility_agent"

    def __init__(self, min_overall_score: float = 0.3):
        self.min_score = min_overall_score

    def run(self, skills: list[MultimodalSkillPackage]) -> list[MultimodalSkillPackage]:
        for skill in skills:
            scores = self._score_skill(skill)
            skill.utility_scores = scores

        below = [s for s in skills if s.utility_scores.get("overall", 0) < self.min_score]
        if below:
            logger.warning(f"Utility: {len(below)}/{len(skills)} skills below threshold {self.min_score}")

        logger.info(f"UtilityAgent: scored {len(skills)} skills")
        return skills

    def _score_skill(self, skill: MultimodalSkillPackage) -> dict:
        # ponytail: simple heuristic scoring
        num_sources = len(skill.source_segment_ids)
        num_examples = len(skill.examples)
        has_visual = skill.metadata.get("visual_evidence") != "missing"
        has_negatives = len(skill.negatives) > 0
        has_failure_modes = len(skill.failure_modes) > 0
        num_platforms = len(skill.platform_scope)

        coverage = min(1.0, num_sources / 10)
        consistency = min(1.0, num_examples / 5) if num_examples > 1 else 0.3
        specificity = 0.5 + 0.1 * min(5, len(skill.procedure))
        transfer_potential = min(1.0, num_platforms / 3) * 0.7 + (0.3 if has_visual else 0)
        visual_quality = 0.7 if has_visual else 0.1
        neg_robustness = 0.6 if has_negatives else 0.2
        failure_awareness = 0.7 if has_failure_modes else 0.3

        overall = (coverage * 0.2 + consistency * 0.15 + specificity * 0.15 +
                   transfer_potential * 0.15 + visual_quality * 0.15 +
                   neg_robustness * 0.1 + failure_awareness * 0.1)

        return {
            "coverage": round(coverage, 2),
            "consistency": round(consistency, 2),
            "specificity": round(specificity, 2),
            "transfer_potential": round(transfer_potential, 2),
            "visual_grounding_quality": round(visual_quality, 2),
            "negative_robustness": round(neg_robustness, 2),
            "overall": round(overall, 2),
        }
