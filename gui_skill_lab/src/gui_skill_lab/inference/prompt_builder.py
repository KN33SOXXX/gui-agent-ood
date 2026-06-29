"""Prompt builder — constructs VLM input from task, skill, state, history."""

from typing import Optional
from gui_skill_lab.schemas.skill import MultimodalSkillPackage, StateCard


class PromptBuilder:
    """Build prompts for the skill-conditioned VLM."""

    SYSTEM_PROMPT = (
        "You are a GUI agent. Given a task instruction, current screenshot, "
        "and a selected procedural skill, you must:\n"
        "1. Determine if the skill is applicable.\n"
        "2. Match the current UI to a skill state card.\n"
        "3. Predict the next subgoal and action.\n\n"
        "Output format:\n"
        "SELECT_SKILL: <skill_id or none>\n"
        "STATE: <state_id or unknown>\n"
        "SUBGOAL: <short subgoal>\n"
        "ACTION: CLICK(x,y) / TYPE(text) / SCROLL(direction) / HOTKEY(...) / WAIT / DONE / FAIL\n"
    )

    def build(self, instruction: str, observation_path: Optional[str] = None,
              skill: Optional[MultimodalSkillPackage] = None,
              state_card: Optional[StateCard] = None,
              history: Optional[list] = None,
              candidate_skills: Optional[list] = None) -> dict:
        """Return a dict with 'system', 'user', 'images' keys."""
        parts = [f"Task: {instruction}"]

        if skill:
            parts.append(f"\nSelected Skill: {skill.name}")
            parts.append(f"Description: {skill.description}")
            parts.append("Procedure:")
            for step in skill.procedure:
                parts.append(f"  {step}")
            parts.append(f"Preconditions: {', '.join(skill.preconditions or [])}")

        if state_card:
            parts.append(f"\nMatched State: {state_card.name}")
            if state_card.visible_cues:
                parts.append(f"Expected visible cues: {', '.join(state_card.visible_cues)}")

        if candidate_skills:
            parts.append(f"\nAvailable skills: {', '.join(s['name'] if isinstance(s, dict) else s.name for s in candidate_skills[:5])}")

        if history:
            parts.append("\nRecent history:")
            for h in history[-3:]:
                parts.append(f"  {h}")

        parts.append("\nPredict the next action:")

        return {
            "system": self.SYSTEM_PROMPT,
            "user": "\n".join(parts),
            "images": [observation_path] if observation_path else [],
        }
