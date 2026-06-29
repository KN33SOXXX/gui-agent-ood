"""Retrieval stubs for future skill retrieval."""

import logging

logger = logging.getLogger(__name__)


class SkillIndex:
    """Stub: skill index for retrieval. Placeholder for embedding-based index."""

    def __init__(self):
        self._skills = {}

    def add(self, skill_id: str, skill_data: dict):
        self._skills[skill_id] = skill_data

    def search(self, query: str, top_k: int = 5) -> list[str]:
        logger.warning("SkillIndex.search is a stub — full retrieval not yet implemented")
        return list(self._skills.keys())[:top_k]


class SkillRetriever:
    """Stub: retrieves relevant skills for a given context."""

    def retrieve(self, instruction: str, observation: str,
                 top_k: int = 5) -> list[str]:
        logger.warning("SkillRetriever.retrieve is a stub")
        return []
