"""SFT data formatters — converts samples to training format."""

from typing import Optional


def format_chat_sample(sample: dict, system_prompt: str = "") -> dict:
    """Format a sample into conversation format for VLM training."""
    sft_type = sample.get("sample_type", "unknown")

    if sft_type == "skill_selection":
        user_msg = (
            f"Instruction: {sample['instruction']}\n"
            f"Available skills: {', '.join(sample['candidate_skills'])}\n"
            f"Select the most applicable skill for the current state."
        )
        assistant_msg = (
            f"Selected skill: {sample['target']['selected_skill']}\n"
            f"Applicable: {sample['target']['applicable']}"
        )
    elif sft_type == "state_recognition":
        user_msg = (
            f"Instruction: {sample['instruction']}\n"
            f"Current skill: {sample.get('skill_id', '')}\n"
            f"Which state card matches the current UI?"
        )
        assistant_msg = (
            f"Matched state: {sample['target']['matched_state_id']}\n"
            f"Cues: {', '.join(sample['target']['visible_cues'])}\n"
            f"Status: {sample['target']['verification_status']}"
        )
    elif sft_type == "next_action":
        user_msg = (
            f"Instruction: {sample['instruction']}\n"
            f"Selected skill: {sample.get('selected_skill', '')}\n"
            f"Current state: {sample.get('matched_state_card', '')}\n"
            f"Predict the next subgoal and action."
        )
        assistant_msg = (
            f"Subgoal: {sample['target']['subgoal']}\n"
            f"Action: {sample['target']['action']}"
        )
    elif sft_type == "failure_rejection":
        user_msg = (
            f"Instruction: {sample['instruction']}\n"
            f"Proposed skill: {sample.get('wrong_skill', '')}\n"
            f"Is this skill applicable?"
        )
        assistant_msg = (
            f"Applicable: {sample['target']['applicable']}\n"
            f"Reason: {sample['target']['reason']}\n"
            f"Preferred behavior: {sample['target']['preferred_behavior']}"
        )
    else:
        user_msg = json.dumps(sample, ensure_ascii=False)
        assistant_msg = ""

    messages = []
    if system_prompt:
        messages.append({"role": "system", "content": system_prompt})
    messages.append({"role": "user", "content": user_msg})
    messages.append({"role": "assistant", "content": assistant_msg})

    return {"messages": messages, "sample_type": sft_type}
