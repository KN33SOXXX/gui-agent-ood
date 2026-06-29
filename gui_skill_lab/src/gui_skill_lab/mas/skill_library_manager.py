"""Skill library manager — merge, prune, version, tag, and export SkillBank."""

import json
import shutil
import logging
from pathlib import Path
from gui_skill_lab.mas.base_agent import HeuristicAgent
from gui_skill_lab.schemas.skill import MultimodalSkillPackage
from gui_skill_lab.utils.hashing import hash_text

logger = logging.getLogger(__name__)


class SkillLibraryManager(HeuristicAgent):
    name = "skill_library_manager"

    def __init__(self, min_overall_score: float = 0.3, block_test_split: bool = True,
                 fail_on_raw_replay: bool = True, fail_on_missing_source_ids: bool = True):
        self.min_score = min_overall_score
        self.block_test = block_test_split
        self.fail_raw_replay = fail_on_raw_replay
        self.fail_missing_source = fail_on_missing_source_ids

    def run(self, skills: list[MultimodalSkillPackage], output_dir: str) -> str:
        out = Path(output_dir)
        out.mkdir(parents=True, exist_ok=True)

        # clean stale exports from previous runs
        for stale_dir in ["skills", "keyframes"]:
            sd = out / stale_dir
            if sd.exists():
                shutil.rmtree(sd)

        # audit
        audited = self._audit(skills)

        # prune low-utility
        kept, pruned = self._prune(audited)
        logger.info(f"LibraryManager: kept {len(kept)}, pruned {len(pruned)}")

        # export
        self._export_skillbank(kept, pruned, out)

        # build indices
        self._build_indices(kept, out)

        logger.info(f"SkillBank-v0 exported to {output_dir}")
        return str(out)

    def _audit(self, skills: list[MultimodalSkillPackage]) -> list[MultimodalSkillPackage]:
        for skill in skills:
            warnings = skill.metadata.get("audit_warnings", [])

            if not skill.source_trajectory_ids:
                msg = f"Missing source trajectory IDs for {skill.skill_id}"
                if self.fail_missing_source:
                    warnings.append(msg)
                logger.warning(msg)

            if not skill.source_segment_ids:
                msg = f"Missing source segment IDs for {skill.skill_id}"
                if self.fail_missing_source:
                    warnings.append(msg)
                logger.warning(msg)

            if len(set(tuple(ex.get("action_pattern", [])) for ex in skill.examples)) == 1 and len(skill.examples) > 1:
                warnings.append("Potential raw replay: all examples same pattern")

            if self.block_test and any(tid and "test" in str(tid).lower() for tid in skill.source_trajectory_ids):
                warnings.append("Test split leakage detected")

            skill.metadata["audit_warnings"] = warnings
        return skills

    def _prune(self, skills: list[MultimodalSkillPackage]) -> tuple[list, list]:
        kept, pruned = [], []
        for s in skills:
            overall = s.utility_scores.get("overall", 0)
            warnings = s.metadata.get("audit_warnings", [])
            if overall < self.min_score or any("leakage" in w.lower() for w in warnings):
                pruned.append(s)
            else:
                kept.append(s)
        return kept, pruned

    def _export_skillbank(self, skills: list[MultimodalSkillPackage],
                          pruned: list[MultimodalSkillPackage], out: Path):
        skills_dir = out / "skills"
        skills_dir.mkdir(parents=True, exist_ok=True)

        # copy keyframe images
        keyframes_dir = out / "keyframes"
        keyframes_dir.mkdir(parents=True, exist_ok=True)

        import shutil
        for skill in skills:
            skill_dir = skills_dir / skill.skill_id
            skill_dir.mkdir(parents=True, exist_ok=True)
            kf_dir = skill_dir / "keyframes"
            kf_dir.mkdir(parents=True, exist_ok=True)

            # skill.json
            skill_json = skill.model_dump(mode="json", exclude_defaults=False)
            with open(skill_dir / "skill.json", "w") as f:
                json.dump(skill_json, f, indent=2, ensure_ascii=False)

            # SKILL.md
            self._write_skill_md(skill, skill_dir / "SKILL.md")

            # state_cards.json
            with open(skill_dir / "state_cards.json", "w") as f:
                json.dump([sc.model_dump() for sc in skill.state_cards], f, indent=2, ensure_ascii=False)

            # copy keyframe images if they exist
            for kf in skill.keyframes:
                for attr in ["full_frame_path", "focus_crop_path"]:
                    src = getattr(kf, attr, None)
                    if src and Path(src).exists():
                        dst = kf_dir / Path(src).name
                        try:
                            shutil.copy2(src, str(dst))
                        except shutil.SameFileError:
                            pass

        # prune report
        if pruned:
            with open(out / "pruned_skills.json", "w") as f:
                json.dump([{"skill_id": s.skill_id, "name": s.name,
                           "overall": s.utility_scores.get("overall"),
                           "warnings": s.metadata.get("audit_warnings", [])}
                          for s in pruned], f, indent=2)
            logger.info(f"Pruned {len(pruned)} skills; report at {out / 'pruned_skills.json'}")

    def _build_indices(self, skills: list[MultimodalSkillPackage], out: Path):
        # manifest.json
        manifest = {
            "version": "v0",
            "num_skills": len(skills),
            "skills": [{"skill_id": s.skill_id, "name": s.name,
                       "platform_scope": s.platform_scope,
                       "utility_scores": s.utility_scores} for s in skills],
        }
        with open(out / "manifest.json", "w") as f:
            json.dump(manifest, f, indent=2)

        # skill_index.json
        skill_index = {s.skill_id: {"name": s.name, "description": s.description,
                                     "procedure_type": s.metadata.get("procedure_type"),
                                     "num_segments": len(s.source_segment_ids)}
                       for s in skills}
        with open(out / "skill_index.json", "w") as f:
            json.dump(skill_index, f, indent=2)

        # tag_index.json
        tags = {}
        for s in skills:
            pt = s.metadata.get("procedure_type", "unknown")
            tags.setdefault(pt, []).append(s.skill_id)
            for plat in s.platform_scope:
                tags.setdefault(f"platform:{plat}", []).append(s.skill_id)
            visual = s.metadata.get("visual_evidence", "missing")
            tags.setdefault(f"visual:{visual}", []).append(s.skill_id)
        with open(out / "tag_index.json", "w") as f:
            json.dump(tags, f, indent=2)

        # source_index.json
        source_index = {}
        for s in skills:
            for tid in s.source_trajectory_ids:
                source_index.setdefault(tid, []).append(s.skill_id)
        with open(out / "source_index.json", "w") as f:
            json.dump(source_index, f, indent=2)

        # audit_report.json
        audit = {
            "total_skills": len(skills),
            "warnings": [
                {"skill_id": s.skill_id, "warnings": s.metadata.get("audit_warnings", [])}
                for s in skills if s.metadata.get("audit_warnings")
            ],
        }
        with open(out / "audit_report.json", "w") as f:
            json.dump(audit, f, indent=2)

    def _write_skill_md(self, skill: MultimodalSkillPackage, path: Path):
        lines = [f"# {skill.name}", "", f"**ID**: `{skill.skill_id}`", "",
                 f"{skill.description}", "",
                 "## When to Use"]
        for item in skill.when_to_use:
            lines.append(f"- {item}")
        lines.append("")
        lines.append("## When NOT to Use")
        for item in skill.when_not_to_use:
            lines.append(f"- {item}")
        lines.append("")
        lines.append("## Preconditions")
        for item in skill.preconditions:
            lines.append(f"- {item}")
        lines.append("")
        lines.append("## Procedure")
        for item in skill.procedure:
            lines.append(f"{item}")
        lines.append("")
        lines.append("## Verification")
        for item in skill.verification:
            lines.append(f"- {item}")
        lines.append("")
        lines.append("## Failure Modes")
        for item in skill.failure_modes:
            lines.append(f"- {item}")
        lines.append("")
        lines.append(f"## Metadata")
        lines.append(f"- Platforms: {', '.join(skill.platform_scope)}")
        lines.append(f"- Source datasets: {', '.join(skill.source_datasets)}")
        lines.append(f"- Source segments: {len(skill.source_segment_ids)}")
        if skill.utility_scores:
            lines.append(f"- Utility: {skill.utility_scores.get('overall', 'N/A')}")

        with open(path, "w") as f:
            f.write("\n".join(lines) + "\n")
