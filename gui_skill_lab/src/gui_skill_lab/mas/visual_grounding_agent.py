"""Visual grounding & state-card agent — binds screenshots/keyframes to procedure states."""

import logging
import os
import shutil
from pathlib import Path
from typing import Optional
from gui_skill_lab.mas.base_agent import HeuristicAgent
from gui_skill_lab.schemas.skill import MultimodalSkillPackage, StateCard, KeyframeBundle
from gui_skill_lab.schemas.segment import ProceduralSegment
from gui_skill_lab.schemas.trajectory import UnifiedStep
from gui_skill_lab.utils.hashing import hash_text

logger = logging.getLogger(__name__)


class VisualGroundingAgent(HeuristicAgent):
    name = "visual_grounding_agent"

    def __init__(self, copy_images_to_skillbank: bool = True,
                 generate_focus_crops: bool = True,
                 crop_margin_ratio: float = 0.20,
                 max_keyframes_per_state: int = 3,
                 allow_text_only_fallback: bool = True):
        self.copy_images = copy_images_to_skillbank
        self.generate_crops = generate_focus_crops
        self.crop_margin = crop_margin_ratio
        self.max_keyframes = max_keyframes_per_state
        self.text_only_fallback = allow_text_only_fallback

    def run(self, skills: list[MultimodalSkillPackage],
            segments: list[ProceduralSegment],
            output_dir: str) -> list[MultimodalSkillPackage]:
        seg_map = {s.segment_id: s for s in segments}
        out = Path(output_dir)

        for skill in skills:
            try:
                self._ground_skill(skill, seg_map, out)
            except Exception as e:
                logger.warning(f"Visual grounding failed for {skill.skill_id}: {e}")

        logger.info(f"VisualGrounding: processed {len(skills)} skills")
        return skills

    def _ground_skill(self, skill: MultimodalSkillPackage,
                      seg_map: dict[str, ProceduralSegment],
                      output_dir: Path):
        has_any_image = False

        # ponytail: each procedure step -> one state card
        for step_idx, step_text in enumerate(skill.procedure):
            step_ref = f"step_{step_idx + 1}"
            sc = self._build_state_card(skill, step_text, step_ref)
            skill.state_cards.append(sc)

            # find keyframe-bearing segments
            source_segs = [seg_map[sid] for sid in skill.source_segment_ids if sid in seg_map]
            for seg in source_segs[:self.max_keyframes]:
                kf = self._build_keyframe(skill, sc, seg, step_idx, output_dir)
                if kf:
                    skill.keyframes.append(kf)
                    sc.keyframe_ids.append(kf.keyframe_id)
                    has_any_image = True

        if not has_any_image:
            skill.metadata["visual_evidence"] = "missing"
        else:
            skill.metadata["visual_evidence"] = "present"

    def _build_state_card(self, skill: MultimodalSkillPackage,
                          step_text: str, step_ref: str) -> StateCard:
        state_id = f"{skill.skill_id}_{step_ref}"
        return StateCard(
            state_id=state_id,
            name=f"State: {step_text[:80]}",
            procedure_step_ref=step_ref,
            when_to_use=[f"During execution of step: {step_text[:100]}"],
            when_not_to_use=["When UI state doesn't match expected layout"],
            visible_cues=[f"UI elements needed for: {step_text[:100]}"],
            verification_cues=[f"Verify step outcome for: {step_text[:100]}"],
            expected_action_types=self._infer_action_types(step_text),
            risk_notes=["UI element may be differently positioned across platforms"],
            metadata={"step_description": step_text},
        )

    def _infer_action_types(self, step_text: str) -> list[str]:
        t = step_text.lower()
        actions = []
        if "click" in t:
            actions.append("CLICK")
        if "type" in t or "enter" in t or "input" in t:
            actions.append("TYPE")
        if "scroll" in t:
            actions.append("SCROLL")
        if "drag" in t:
            actions.append("DRAG")
        if "key" in t or "shortcut" in t or "press" in t:
            actions.append("HOTKEY")
        if "right-click" in t or "context" in t:
            actions.append("RIGHT_CLICK")
        return actions or ["UNKNOWN"]

    def _build_keyframe(self, skill: MultimodalSkillPackage,
                        state_card: StateCard,
                        segment: ProceduralSegment,
                        step_idx: int,
                        output_dir: str) -> Optional[KeyframeBundle]:
        # ponytail: pick a step from the segment that matches this procedure step
        target_step = None
        if step_idx < len(segment.steps):
            target_step = segment.steps[step_idx]
        elif segment.steps:
            target_step = segment.steps[0]

        if not target_step or not target_step.observation:
            return None

        obs = target_step.observation
        if not obs.screenshot_path or not os.path.exists(obs.screenshot_path):
            return None

        kf_id = f"kf_{skill.skill_id}_{state_card.state_id}_{segment.segment_id}"
        kf_dir = Path(output_dir) / "keyframes"
        kf_dir.mkdir(parents=True, exist_ok=True)

        # copy full frame
        if self.copy_images:
            ext = os.path.splitext(obs.screenshot_path)[1] or ".png"
            full_dst = kf_dir / f"{state_card.state_id}_full{ext}"
            shutil.copy2(obs.screenshot_path, str(full_dst))
            full_path = str(full_dst)
        else:
            full_path = obs.screenshot_path

        # focus crop from action coordinate
        focus_path = None
        crop_bbox = None
        if self.generate_crops and target_step.action:
            action = target_step.action
            if action.x is not None and action.y is not None:
                try:
                    from PIL import Image
                    img = Image.open(obs.screenshot_path)
                    w, h = img.size
                    cx, cy = int(action.x * w), int(action.y * h)
                    margin_x = int(w * self.crop_margin)
                    margin_y = int(h * self.crop_margin)
                    left = max(0, cx - margin_x)
                    top = max(0, cy - margin_y)
                    right = min(w, cx + margin_x)
                    bottom = min(h, cy + margin_y)
                    if right > left and bottom > top:
                        crop = img.crop((left, top, right, bottom))
                        crop_dst = kf_dir / f"{state_card.state_id}_crop{ext}"
                        crop.save(str(crop_dst))
                        focus_path = str(crop_dst)
                        crop_bbox = [left / w, top / h, (right - left) / w, (bottom - top) / h]
                except ImportError:
                    logger.debug("PIL not available, skipping crop generation")
                except Exception as e:
                    logger.warning(f"Crop failed: {e}")

        visual_cue = f"Action area near ({target_step.action.x:.3f},{target_step.action.y:.3f})" if (
            target_step.action and target_step.action.x is not None) else "Visual cue from source trajectory"

        return KeyframeBundle(
            keyframe_id=kf_id,
            state_id=state_card.state_id,
            source_trajectory_id=segment.trajectory_id,
            source_segment_id=segment.segment_id,
            source_step_id=target_step.step_id,
            full_frame_path=full_path,
            focus_crop_path=focus_path,
            crop_bbox=crop_bbox,
            visual_cue=visual_cue,
            verification_cue=f"Verify UI matches the visual reference for: {state_card.name}",
            metadata={"step_index": step_idx, "segment_type": segment.segment_type},
        )
