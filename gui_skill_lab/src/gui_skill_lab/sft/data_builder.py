"""Skill-conditioned training data builder — builds SFT jsonl from trajectories + SkillBank."""

import json
import logging
import random
from pathlib import Path
from typing import Optional
from gui_skill_lab.schemas.skill import MultimodalSkillPackage
from gui_skill_lab.schemas.trajectory import UnifiedTrajectory
from gui_skill_lab.schemas.segment import ProceduralSegment

logger = logging.getLogger(__name__)

# ponytail: strip leading "N. " or "- " from procedure step text
def _clean_subgoal(text: str) -> str:
    if not text:
        return text
    s = text.strip()
    # remove "1. " / "1) " prefix
    while s and s[0].isdigit():
        s = s[1:]
    while s and s[0] in ". )-":
        s = s[1:]
    return s.strip()


def _build_skill_candidate(skill: MultimodalSkillPackage) -> dict:
    return {
        "skill_id": skill.skill_id,
        "name": skill.name,
        "description": skill.description[:200],
        "when_to_use": skill.when_to_use[:3],
    }


def _build_state_candidate(sc) -> dict:
    return {
        "state_id": sc.state_id,
        "visible_cues": sc.visible_cues[:3],
        "verification_cues": sc.verification_cues[:3],
    }


def build_sft_data(trajectories: list[UnifiedTrajectory],
                   segments: list[ProceduralSegment],
                   skills: list[MultimodalSkillPackage],
                   output_path: str,
                   random_seed: int = 42) -> str:
    rng = random.Random(random_seed)
    samples = []

    seg_map = {s.segment_id: s for s in segments}
    all_skill_names = {s.skill_id: s.name for s in skills}

    for skill in skills:
        if not skill.source_segment_ids:
            continue

        skill_segs = [seg_map[sid] for sid in skill.source_segment_ids if sid in seg_map]
        if not skill_segs:
            continue

        # ponytail: build distractors from other real skills
        other_skills = [_build_skill_candidate(s) for s in skills if s.skill_id != skill.skill_id]
        all_state_candidates = [_build_state_candidate(sc) for sc in skill.state_cards]

        # A. skill_selection samples
        for seg in skill_segs[:3]:
            obs_path = _first_screenshot_path(seg)
            candidates = [_build_skill_candidate(skill)]
            # add 1-2 distractor skills
            if other_skills:
                distractors = rng.sample(other_skills, min(2, len(other_skills)))
                candidates.extend(distractors)
            rng.shuffle(candidates)
            samples.append({
                "sample_type": "skill_selection",
                "instruction": seg.instruction[:500],
                "observation_path": obs_path,
                "history": [],
                "candidate_skills": candidates,
                "target": {
                    "selected_skill": skill.name,
                    "applicable": True,
                },
                "metadata": {
                    "dataset": seg.dataset,
                    "trajectory_id": seg.trajectory_id,
                    "segment_id": seg.segment_id,
                    "source": "positive",
                },
            })

        # B. state_recognition — all skill state_cards as candidates
        for sc in skill.state_cards[:2]:
            for seg in skill_segs[:2]:
                obs_path = _first_screenshot_path(seg)
                # use all state_cards of this skill as candidate pool
                candidates = list(all_state_candidates)
                rng.shuffle(candidates)
                samples.append({
                    "sample_type": "state_recognition",
                    "instruction": seg.instruction[:500],
                    "observation_path": obs_path,
                    "skill_id": skill.skill_id,
                    "state_card_candidates": candidates,
                    "target": {
                        "matched_state_id": sc.state_id,
                        "verification_status": "not_started",
                    },
                    "metadata": {},
                })

        # C. next_action prediction
        for seg in skill_segs[:3]:
            if not seg.steps or not seg.steps[0].action:
                continue
            obs_path = _first_screenshot_path(seg)
            action = seg.steps[0].action
            action_repr = f"{action.action_type}"
            if action.x is not None:
                action_repr += f"({action.x:.2f},{action.y:.2f})"
            subgoal = _clean_subgoal(skill.procedure[0]) if skill.procedure else ""
            samples.append({
                "sample_type": "next_action",
                "instruction": seg.instruction[:500],
                "observation_path": obs_path,
                "history": [],
                "selected_skill": skill.name,
                "matched_state_card": skill.state_cards[0].state_id if skill.state_cards else "",
                "target": {
                    "subgoal": subgoal,
                    "action": action_repr,
                },
                "metadata": {},
            })

        # D. failure_rejection
        for neg in skill.negatives[:3]:
            # ponytail: handle both `why_wrong` (critic-generated) and `why_different` (draft-generated)
            reason = neg.get("why_wrong") or neg.get("why_different", "Skill not applicable for this state")
            samples.append({
                "sample_type": "failure_rejection",
                "instruction": neg.get("instruction", "")[:500],
                "observation_path": "",
                "wrong_skill": neg.get("wrong_skill_id", skill.skill_id),
                "wrong_state_card": "",
                "target": {
                    "applicable": False,
                    "reason": reason[:300],
                    "preferred_behavior": neg.get("preferred_behavior", "reject_skill"),
                },
                "metadata": {},
            })

    rng.shuffle(samples)
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w") as f:
        for sample in samples:
            f.write(json.dumps(sample, ensure_ascii=False) + "\n")

    logger.info(f"SFT builder: wrote {len(samples)} samples to {output_path}")
    return output_path


def _first_screenshot_path(seg: ProceduralSegment) -> str:
    if seg.steps:
        for step in seg.steps:
            if step.observation and step.observation.screenshot_path:
                return step.observation.screenshot_path
    return ""
