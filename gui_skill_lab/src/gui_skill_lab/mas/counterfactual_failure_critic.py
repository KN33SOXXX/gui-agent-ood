"""Counterfactual failure critic — generates wrong-action cases and safety checks."""

import logging
from gui_skill_lab.mas.base_agent import HeuristicAgent
from gui_skill_lab.schemas.skill import MultimodalSkillPackage

logger = logging.getLogger(__name__)


class CounterfactualFailureCritic(HeuristicAgent):
    name = "counterfactual_failure_critic"

    # ponytail: rule-based criticism, LLM-backed later
    WRONG_ACTION_TEMPLATES = [
        ("wrong_skill_for_state", "Applying {skill_name} when the UI does not match its preconditions",
         "reject_skill"),
        ("wrong_action", "Executing CLICK instead of TYPE in form-context",
         "act_directly"),
        ("premature_done", "Declaring task done before verifying completion",
         "reject_skill"),
        ("over_specific_replay", "Replaying exact coordinates from source trajectory on different resolution",
         "choose_other_skill"),
    ]

    def run(self, skills: list[MultimodalSkillPackage]) -> list[MultimodalSkillPackage]:
        for skill in skills:
            skill.negatives = self._generate_negatives(skill)
            skill.when_not_to_use = self._enrich_when_not_to_use(skill)
            skill.failure_modes = self._enrich_failure_modes(skill)
            self._check_over_specific(skill)
            self._check_safety(skill)
        logger.info(f"FailureCritic: reviewed {len(skills)} skills")
        return skills

    def _generate_negatives(self, skill: MultimodalSkillPackage) -> list[dict]:
        negatives = list(skill.negatives)
        for idx, (ntype, desc, preferred) in enumerate(self.WRONG_ACTION_TEMPLATES):
            negatives.append({
                "negative_id": f"neg_{skill.skill_id}_{idx}",
                "type": ntype,
                "instruction": f"User wants to perform an action using {skill.name}",
                "state_ref": "Current UI state",
                "wrong_skill_id": skill.skill_id,
                "why_wrong": desc.format(skill_name=skill.name),
                "preferred_behavior": preferred,
            })
        return negatives

    def _enrich_when_not_to_use(self, skill: MultimodalSkillPackage) -> list[str]:
        existing = list(skill.when_not_to_use)
        if not skill.keyframes:
            existing.append("This skill has no visual evidence — do not anchor on reference images")
        if len(skill.source_segment_ids) < 3:
            existing.append("Skill has limited provenance (<3 source segments) — use with caution")
        existing.append("Do NOT replay exact coordinates from source trajectories")
        return existing

    def _enrich_failure_modes(self, skill: MultimodalSkillPackage) -> list[str]:
        existing = list(skill.failure_modes)
        existing.append("Reference-image anchoring: assuming current UI must exactly match keyframe")
        existing.append("Overly specific replay: copying exact pixel positions from source")
        return existing

    def _check_over_specific(self, skill: MultimodalSkillPackage):
        all_patterns = [ex.get("action_pattern", []) for ex in skill.examples]
        if len(set(map(tuple, all_patterns))) == 1 and len(all_patterns) > 1:
            logger.warning(f"[{skill.skill_id}] All examples have identical action pattern — may be over-specific")
            skill.metadata["risk_over_specific"] = True

    def _check_safety(self, skill: MultimodalSkillPackage):
        proc_text = " ".join(skill.procedure).lower()
        if any(w in proc_text for w in ["delete", "remove", "erase", "uninstall",
                                         "clear all", "wipe"]):
            logger.warning(f"[{skill.skill_id}] Potentially destructive skill — verify safety")
            skill.metadata["risk_destructive"] = True
