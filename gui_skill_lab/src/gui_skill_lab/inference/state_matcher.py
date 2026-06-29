"""State matcher — matches current observation to skill state cards."""

import logging
from typing import Optional
from gui_skill_lab.schemas.skill import StateCard, MultimodalSkillPackage

logger = logging.getLogger(__name__)


class StateMatcher:
    """ponytail: keyword-based state matching, VLM-based later."""

    def match(self, skill: MultimodalSkillPackage,
              observation_summary: str = "",
              observation_path: Optional[str] = None) -> Optional[StateCard]:
        """Find the most relevant state card for the current observation."""
        if not skill.state_cards:
            return None

        obs_lower = observation_summary.lower()
        best_card = None
        best_score = 0

        for card in skill.state_cards:
            cues_text = " ".join(card.visible_cues + card.verification_cues).lower()
            score = sum(1 for word in obs_lower.split() if word in cues_text)
            if score > best_score:
                best_score = score
                best_card = card

        return best_card or skill.state_cards[0]
