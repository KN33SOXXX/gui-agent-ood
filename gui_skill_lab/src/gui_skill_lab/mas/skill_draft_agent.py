"""Skill draft agent — generates textual procedural skill from clusters."""

import logging
from gui_skill_lab.mas.base_agent import HeuristicAgent
from gui_skill_lab.schemas.procedure import ProcedureCluster
from gui_skill_lab.schemas.skill import MultimodalSkillPackage
from gui_skill_lab.schemas.segment import ProceduralSegment
from gui_skill_lab.utils.hashing import hash_text

logger = logging.getLogger(__name__)


# ponytail: template-based skill generation, LLM-backed later
_PROCEDURE_TEMPLATES = {
    "form_fill_submit": {
        "name": "Form Fill and Submit",
        "desc": "Fill in form fields by typing values then clicking the submit button.",
        "when_to_use": ["A visible form with input fields and a submit button"],
        "when_not_to_use": ["Modal dialogs that require selection, not typing",
                            "Search bars with auto-complete"],
        "preconditions": ["Form fields are visible and editable",
                          "Submit button is present and clickable"],
        "procedure": ["1. Identify the first input field",
                      "2. Type the required value into the field",
                      "3. Repeat for remaining fields",
                      "4. Click the submit/confirm button"],
        "verification": ["Check that all fields are filled",
                         "Confirm the form was successfully submitted (page change or success message)"],
        "failure_modes": ["Wrong field filled", "Premature submit before all fields filled",
                          "Validation error on incorrect value format"],
    },
    "search_filter_sort": {
        "name": "Search, Filter, and Sort",
        "desc": "Enter a query, apply filters, and sort results to find desired items.",
        "when_to_use": ["A search bar and filter/sort controls are visible"],
        "when_not_to_use": ["Direct navigation to a known item",
                            "When no search interface is present"],
        "preconditions": ["Search input is present and typable",
                          "Filter or sort controls are accessible"],
        "procedure": ["1. Type the search query into the search field",
                      "2. Apply desired filters (click filter options)",
                      "3. Click sort control to order results",
                      "4. Review the filtered/sorted results"],
        "verification": ["Results match the search query",
                         "Filters are visibly applied",
                         "Sort order is correct"],
        "failure_modes": ["Empty search query", "Wrong filter combination returns no results",
                          "Over-filtering excludes the target item"],
    },
    "browse_select": {
        "name": "Browse and Select Item",
        "desc": "Scroll through a list and click to select the target item.",
        "when_to_use": ["A scrollable list or grid of items is visible"],
        "when_not_to_use": ["Item is already visible without scrolling",
                            "Item needs to be typed into a search"],
        "preconditions": ["List/grid is scrollable", "Target item exists in the list"],
        "procedure": ["1. Scroll to bring more items into view",
                      "2. Scan items for the target",
                      "3. Click the target item to select it"],
        "verification": ["Target item is selected/highlighted",
                         "Expected action occurs (detail view opens, checkbox checked, etc.)"],
        "failure_modes": ["Scrolling past the target", "Wrong item selected",
                          "Item not in the list at all"],
    },
    "input_interaction": {
        "name": "Click-to-Focus Input",
        "desc": "Click on an input area and type content.",
        "when_to_use": ["An input field that needs focus before typing"],
        "when_not_to_use": ["Pre-focused inputs that accept typing directly"],
        "preconditions": ["Input field is visible", "Input field accepts text input"],
        "procedure": ["1. Click on the input field to focus it",
                      "2. Type the desired content"],
        "verification": ["Text appears in the input field", "Cursor is active in the field"],
        "failure_modes": ["Wrong field focused", "Field is read-only",
                          "Auto-complete interferes with typing"],
    },
    "keyboard_shortcut": {
        "name": "Keyboard Shortcut",
        "desc": "Invoke a keyboard shortcut to trigger an action.",
        "when_to_use": ["A keyboard shortcut is the most efficient way to perform an action"],
        "when_not_to_use": ["When the shortcut might conflict with system shortcuts",
                            "When a GUI button is clearer and safer"],
        "preconditions": ["The application supports the shortcut",
                          "No conflicting modal is open"],
        "procedure": ["1. Ensure the correct window is focused",
                      "2. Press the key combination"],
        "verification": ["The expected action occurs (menu opens, dialog appears, etc.)"],
        "failure_modes": ["Wrong window focused", "Shortcut intercepted by OS",
                          "Shortcut not supported in this app version"],
    },
    "multi_click_navigate": {
        "name": "Multi-Click Navigation",
        "desc": "Navigate through multiple clicks to reach a target state.",
        "when_to_use": ["A multi-step menu or navigation flow is required"],
        "when_not_to_use": ["Direct navigation via URL or keyboard shortcut is available"],
        "preconditions": ["All navigation elements are clickable and visible"],
        "procedure": ["1. Click the first navigation element",
                      "2. Wait for the next view to load",
                      "3. Click subsequent navigation elements",
                      "4. Reach the target view"],
        "verification": ["Each click leads to the expected view",
                         "Final target view is reached"],
        "failure_modes": ["Clicking too fast before UI loads", "Wrong menu item selected",
                          "Navigation dead-end"],
    },
    "context_menu_action": {
        "name": "Context Menu Action",
        "desc": "Right-click to open a context menu and select an action.",
        "when_to_use": ["Right-click context menu provides the needed action"],
        "when_not_to_use": ["Action is available in the main toolbar or menu bar"],
        "preconditions": ["Target element supports right-click context menu"],
        "procedure": ["1. Right-click on the target element",
                      "2. Wait for context menu to appear",
                      "3. Click the desired menu item"],
        "verification": ["Context menu appears at correct location",
                         "Selected action takes effect"],
        "failure_modes": ["Right-click on wrong element", "Context menu not supported",
                          "Menu item disabled/grayed out"],
    },
    "drag_operation": {
        "name": "Drag Operation",
        "desc": "Click and drag an element to a new position.",
        "when_to_use": ["An element needs to be repositioned via drag"],
        "when_not_to_use": ["There is a dedicated move/relocate button"],
        "preconditions": ["Element is draggable", "Target position is reachable"],
        "procedure": ["1. Click and hold on the element",
                      "2. Drag to the target position",
                      "3. Release to drop"],
        "verification": ["Element is at the new position", "UI updates to reflect the change"],
        "failure_modes": ["Dropped in wrong position", "Element not draggable",
                          "Drag interrupted mid-operation"],
    },
    "text_shortcut": {
        "name": "Type and Shortcut",
        "desc": "Type text followed by a keyboard shortcut.",
        "when_to_use": ["Text input followed by an action shortcut (e.g., Ctrl+Enter to submit)"],
        "when_not_to_use": ["When clicking submit is clearer"],
        "preconditions": ["Text field is focused", "Shortcut works in the current context"],
        "procedure": ["1. Type the text", "2. Press the shortcut key combination"],
        "verification": ["Text is entered", "Shortcut action takes effect"],
        "failure_modes": ["Text not fully typed before shortcut",
                          "Shortcut not recognized"],
    },
}

_DEFAULT_TEMPLATE = {
    "name": "Generic Procedure",
    "desc": "A sequence of GUI actions to accomplish a sub-goal.",
    "when_to_use": ["The UI supports the required actions"],
    "when_not_to_use": ["The required UI elements are not available"],
    "preconditions": ["Required UI elements are present"],
    "procedure": ["1. Execute the action sequence following the UI flow",
                  "2. Verify each step succeeds before proceeding"],
    "verification": ["The expected UI state is reached after the procedure"],
    "failure_modes": ["UI element not found", "Action blocked by modal/dialog",
                      "Unexpected UI state change"],
}


class SkillDraftAgent(HeuristicAgent):
    name = "skill_draft_agent"

    def run(self, clusters: list[ProcedureCluster],
            segments: list[ProceduralSegment]) -> list[MultimodalSkillPackage]:
        seg_map = {s.segment_id: s for s in segments}
        skills = []

        for cluster in clusters:
            skill = self._draft_skill(cluster, seg_map)
            skills.append(skill)

        logger.info(f"SkillDraft: {len(clusters)} clusters -> {len(skills)} draft skills")
        return skills

    def _draft_skill(self, cluster: ProcedureCluster,
                     seg_map: dict[str, ProceduralSegment]) -> MultimodalSkillPackage:
        template = _PROCEDURE_TEMPLATES.get(cluster.procedure_type, _DEFAULT_TEMPLATE)

        # ponytail: enrich from cluster data
        skill_id = f"skill_{cluster.cluster_id}"
        segs = [seg_map[sid] for sid in cluster.segment_ids if sid in seg_map]

        source_traj_ids = list(set(s.trajectory_id for s in segs))
        source_seg_ids = list(set(s.segment_id for s in segs))
        datasets = list(set(s.dataset for s in segs))
        platforms = cluster.platforms or list(set(s.platform for s in segs))
        apps = [s.metadata.get("trajectory_app", "") for s in segs if s.metadata.get("trajectory_app")]
        websites = [s.metadata.get("trajectory_website", "") for s in segs if s.metadata.get("trajectory_website")]

        # examples
        examples = []
        for seg in segs[:3]:
            examples.append({
                "instruction": seg.instruction,
                "action_pattern": seg.action_pattern,
                "platform": seg.platform,
                "steps_count": len(seg.steps),
            })

        # negatives from cluster
        negatives = []
        for nid in cluster.hard_negative_ids[:3]:
            ns = seg_map.get(nid)
            if ns:
                negatives.append({
                    "negative_id": nid,
                    "type": "hard_negative",
                    "instruction": ns.instruction[:200],
                    "why_wrong": f"{ns.segment_type or 'different'} procedure instead of {cluster.procedure_type}",
                    "why_different": f"Different procedure type: {ns.segment_type} vs {cluster.procedure_type}",
                })

        return MultimodalSkillPackage(
            skill_id=skill_id,
            name=template["name"],
            description=template["desc"],
            platform_scope=platforms,
            domain_scope=cluster.domains,
            app_scope=apps,
            source_datasets=datasets,
            source_trajectory_ids=source_traj_ids,
            source_segment_ids=source_seg_ids,
            when_to_use=template["when_to_use"],
            when_not_to_use=template["when_not_to_use"],
            preconditions=template["preconditions"],
            procedure=template["procedure"],
            verification=template["verification"],
            failure_modes=template["failure_modes"],
            examples=examples,
            negatives=negatives,
            metadata={"procedure_type": cluster.procedure_type,
                      "cluster_id": cluster.cluster_id,
                      "num_source_segments": len(cluster.segment_ids)},
        )
