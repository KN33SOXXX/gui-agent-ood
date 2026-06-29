"""Policy runner — orchestrates skill-conditioned inference."""

import logging
from typing import Optional
from gui_skill_lab.inference.skill_retriever import SkillRetriever
from gui_skill_lab.inference.state_matcher import StateMatcher
from gui_skill_lab.inference.prompt_builder import PromptBuilder
from gui_skill_lab.inference.action_parser import parse_model_output

logger = logging.getLogger(__name__)


class PolicyRunner:
    """Runs skill-conditioned policy: retrieve skill -> match state -> predict action."""

    def __init__(self, skillbank_path: str, model_path: str, top_k_skills: int = 5,
                 use_state_cards: bool = True, dry_run: bool = False):
        self.skillbank_path = skillbank_path
        self.model_path = model_path
        self.top_k = top_k_skills
        self.use_state_cards = use_state_cards
        self.dry_run = dry_run

        self.retriever = None
        self.matcher = StateMatcher() if use_state_cards else None
        self.builder = PromptBuilder()

        self._load_skillbank()  # always load, only model call is skipped in dry-run

    def _load_skillbank(self):
        import json
        from pathlib import Path
        from gui_skill_lab.schemas.skill import MultimodalSkillPackage

        skillbank_dir = Path(self.skillbank_path)
        skills = []
        if skillbank_dir.exists():
            for f in sorted(skillbank_dir.glob("skills/*/skill.json")):
                try:
                    data = json.loads(f.read_text())
                    skills.append(MultimodalSkillPackage(**data))
                except Exception as e:
                    logger.warning(f"Skip {f}: {e}")
        self.retriever = SkillRetriever(skills, top_k=self.top_k)
        logger.info(f"Loaded {len(skills)} skills from {self.skillbank_path}")

    def step(self, instruction: str, observation_path: Optional[str] = None,
             observation_summary: str = "", history: Optional[list] = None) -> dict:
        """Single inference step. Returns parsed output dict."""
        # Retrieve skills (always, even in dry-run)
        candidate_skills = []
        if self.retriever:
            candidate_skills = self.retriever.retrieve(instruction, observation_summary, history)

        if self.dry_run:
            skill = candidate_skills[0] if candidate_skills else None
            return {
                "selected_skill": skill.skill_id if skill else "no_skill_matched",
                "state_id": "dry_run_state",
                "subgoal": skill.procedure[0][:200] if skill and skill.procedure else "",
                "action": None,
                "raw_text": "[DRY-RUN] Retrieval tested, model call skipped",
                "candidate_skills": [s.skill_id for s in candidate_skills[:self.top_k]],
            }

        # Match state
        skill = candidate_skills[0] if candidate_skills else None

        state_card = None
        if skill and self.matcher:
            state_card = self.matcher.match(skill, observation_summary, observation_path)

        # Build prompt
        prompt = self.builder.build(
            instruction, observation_path, skill, state_card,
            history=history, candidate_skills=candidate_skills,
        )

        return {
            "selected_skill": skill.skill_id if skill else None,
            "state_id": state_card.state_id if state_card else None,
            "subgoal": skill.procedure[0][:200] if skill and skill.procedure else "",
            "action": None,
            "prompt": prompt,
            "candidate_skills": [s.skill_id for s in candidate_skills],
        }
