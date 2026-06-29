"""Test action parser."""

from gui_skill_lab.inference.action_parser import parse_model_output, parse_action_text


def test_parse_click():
    text = "ACTION: CLICK(0.42,0.51)"
    result = parse_model_output(text)
    assert result["action"].action_type == "CLICK"
    assert result["action"].x == 0.42
    assert result["action"].y == 0.51


def test_parse_type():
    text = "ACTION: TYPE(hello world)"
    result = parse_model_output(text)
    assert result["action"].action_type == "TYPE"
    assert result["action"].text == "hello world"


def test_parse_done():
    result = parse_model_output("ACTION: DONE")
    assert result["action"].action_type == "DONE"


def test_parse_scroll():
    text = "ACTION: SCROLL(down)"
    result = parse_model_output(text)
    assert result["action"].action_type == "SCROLL"
    assert result["action"].direction == "down"


def test_parse_hotkey():
    text = "ACTION: HOTKEY(ctrl+c)"
    result = parse_model_output(text)
    assert result["action"].action_type == "HOTKEY"
    assert result["action"].keys == ["ctrl", "c"]


def test_parse_full_output():
    text = """SELECT_SKILL: skill_abc
STATE: state_xyz
SUBGOAL: Click the search button
ACTION: CLICK(0.5,0.3)"""
    result = parse_model_output(text)
    assert result["selected_skill"] == "skill_abc"
    assert result["state_id"] == "state_xyz"
    assert "search" in result["subgoal"].lower()
    assert result["action"].action_type == "CLICK"


def test_parse_unknown_action():
    result = parse_model_output("ACTION: WEIRD_ACTION(x)")
    assert result["action"].action_type == "UNKNOWN"


def test_parse_empty():
    result = parse_model_output("no structured output here")
    assert result["selected_skill"] is None
    assert result["action"] is None
