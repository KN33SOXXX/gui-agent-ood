"""Skill retriever — selects top-k skills for a task/state."""

import logging
from typing import Optional
from gui_skill_lab.schemas.skill import MultimodalSkillPackage

logger = logging.getLogger(__name__)


class SkillRetriever:
    """ponytail: keyword-based retrieval, embedding-based later."""

    def __init__(self, skills: list[MultimodalSkillPackage], top_k: int = 5):
        self.skills = {s.skill_id: s for s in skills}
        self.top_k = top_k

    def retrieve(self, instruction: str, observation_summary: Optional[str] = None,
                 history: Optional[list] = None) -> list[MultimodalSkillPackage]:
        """Score skills by keyword overlap with instruction."""
        query = (instruction + " " + (observation_summary or "")).lower()
        scored = []
        for sid, skill in self.skills.items():
            text = " ".join([
                skill.name, skill.description,
                *skill.when_to_use, *skill.procedure,
            ]).lower()
            score = sum(1 for word in query.split() if word in text)
            # ponytail: bonus for platform/domain overlap
            scored.append((score, skill))
        scored.sort(key=lambda x: -x[0])
        # ponytail: if all zero-score, return first top_k
        if scored and scored[0][0] == 0:
            return [s for _, s in scored[:self.top_k]]
        return [s for _, s in scored[:self.top_k]]
