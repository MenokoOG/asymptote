"""Tests for the agent-tool wrapper around prompt Big-O analysis.

These tests call agent_tool directly. They never import the mcp package,
because it may not be installed.
"""
import json
import os

import agent_tool

SAMPLES = os.path.join(os.path.dirname(os.path.dirname(__file__)), "examples", "prompts")

# file: (variables, tokens, calls, total tokens). Each value was worked out by
# hand from the sample files, with the steps written in prompt_complexity.py.
EXPECTED = {
    "summarize.prompt": (["document"], "O(n)", "O(1)", "O(n)"),
    "batch.yaml": (["items"], "O(k*m)", "O(1)", "O(k*m)"),
    "chain.py": (["sentence"], "O(n)", "O(k)", "O(k*n)"),
}


def test_schemas_are_separate_and_unchanged():
    assert agent_tool.ASYMPTOTE_PROMPT_TOOL["name"] == "analyze_prompt_complexity"
    assert agent_tool.ASYMPTOTE_PROMPT_TOOL["input_schema"]["required"] == ["path"]
    assert agent_tool.ASYMPTOTE_TOOL["name"] == "analyze_complexity"


def test_run_prompt_tool_on_samples():
    result = agent_tool.run_prompt_tool(path=SAMPLES)
    assert result["ok"] is True
    assert result["summary"]["prompts_found"] == 3
    found = {
        os.path.basename(p["file"]): (p["variables"], p["tokens"], p["calls"], p["total_tokens"])
        for p in result["prompts"]
    }
    assert found == EXPECTED
    assert all(p["justification"] for p in result["prompts"])
    json.dumps(result)  # the result must be JSON-safe


def test_run_prompt_tool_missing_path(tmp_path):
    result = agent_tool.run_prompt_tool(path=str(tmp_path / "missing"))
    assert result["ok"] is False
    assert "not found" in result["error"]


def test_run_prompt_tool_requires_path():
    assert agent_tool.run_prompt_tool(path=None)["ok"] is False
    assert agent_tool.run_prompt_tool(path="")["ok"] is False


def test_existing_run_tool_still_works():
    result = agent_tool.run_tool(code="def f(xs):\n    for x in xs:\n        print(x)\n")
    assert result["ok"] is True
    assert result["summary"]["functions_analyzed"] == 1
