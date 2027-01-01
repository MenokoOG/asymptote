"""Asymptote agent-tool wrapper.

Exposes the Asymptote engine as a single agent-callable function plus a
JSON-Schema tool definition. Any agent runtime (Claude tool-use, an OpenAI
function-calling loop, a local model via Ollama/LM Studio, or the MCP server
in ./mcp/server.py) can import ASYMPTOTE_TOOL and dispatch to run_tool().

Design note: this file has ONE responsibility, adapt the engine to the
agent tool-call contract. The code analysis logic lives in asymptote.py and
the prompt analysis logic lives in prompt_complexity.py.
"""
from __future__ import annotations

import os
from typing import Any

import asymptote
import prompt_complexity

# JSON-Schema definition an agent registers as a callable tool.
ASYMPTOTE_TOOL: dict[str, Any] = {
    "name": "analyze_complexity",
    "description": (
        "Estimate the time and space complexity (Big-O) of Python source code. "
        "Returns a per-function estimate with a confidence score and an explicit "
        "list of unknowns. Static heuristic, not a proof."
    ),
    "input_schema": {
        "type": "object",
        "properties": {
            "code": {
                "type": "string",
                "description": "Python source to analyze. Provide this or 'path'.",
            },
            "path": {
                "type": "string",
                "description": "Absolute path to a .py file or directory. Provide this or 'code'.",
            },
        },
        "additionalProperties": False,
    },
}


# JSON-Schema definition for prompt Big-O analysis. A second tool, kept apart
# from ASYMPTOTE_TOOL so that existing callers see no change.
ASYMPTOTE_PROMPT_TOOL: dict[str, Any] = {
    "name": "analyze_prompt_complexity",
    "description": (
        "Estimate how the cost of prompts grows with their inputs (Big-O). For each "
        "prompt found under 'path' it reports the input variables, the token growth "
        "of one rendered prompt, the model-call growth per run, and the total token "
        "growth. Prompt files (.prompt, .md, .txt, .yaml, .yml, .json) and prompt "
        "strings in Python source are read. Token counts are estimates. Static "
        "heuristic, not a proof."
    ),
    "input_schema": {
        "type": "object",
        "properties": {
            "path": {
                "type": "string",
                "description": "Absolute path to a prompt file or a directory to search.",
            },
        },
        "required": ["path"],
        "additionalProperties": False,
    },
}


def run_tool(code: str | None = None, path: str | None = None) -> dict[str, Any]:
    """Dispatch an `analyze_complexity` tool call. Returns a JSON-safe dict.

    Exactly one of `code` or `path` must be supplied.
    """
    if bool(code) == bool(path):
        return {"ok": False, "error": "Provide exactly one of 'code' or 'path'."}

    try:
        if code is not None:
            reports = {"<inline>": asymptote.analyze_source(code)}
        else:
            reports = asymptote.analyze_path(path)  # type: ignore[arg-type]
    except SyntaxError as exc:
        return {"ok": False, "error": f"Syntax error: {exc.msg} (line {exc.lineno})"}
    except (OSError, ValueError) as exc:
        return {"ok": False, "error": str(exc)}

    payload = {p: [r.as_dict() for r in rs] for p, rs in reports.items()}
    functions = [r for rs in payload.values() for r in rs]
    return {
        "ok": True,
        "summary": {
            "functions_analyzed": len(functions),
            "low_confidence": sum(1 for f in functions if f["confidence"] < 0.6),
        },
        "results": payload,
        "disclaimer": "Static heuristic estimate. Unknowns are stated, not hidden.",
    }


def run_prompt_tool(path: str | None = None) -> dict[str, Any]:
    """Dispatch an `analyze_prompt_complexity` tool call. Returns a JSON-safe dict.

    `path` may be a prompt file or a directory. Every prompt found inside it is
    estimated. Token counts are estimates, not the output of a model tokenizer.
    """
    if not path:
        return {"ok": False, "error": "Provide 'path'."}
    if not os.path.exists(path):
        return {"ok": False, "error": f"Path not found: {path}"}

    try:
        scan = prompt_complexity.scan_prompts(path)
    except (OSError, ValueError) as exc:
        return {"ok": False, "error": str(exc)}

    return {
        "ok": True,
        "summary": {
            "prompts_found": len(scan.prompts),
            "low_confidence": sum(1 for r in scan.prompts if r.confidence < 0.6),
            "files_not_read": len(scan.errors),
        },
        "token_method": prompt_complexity.TOKEN_METHOD,
        "prompts": [r.as_dict() for r in scan.prompts],
        "errors": scan.errors,
        "disclaimer": (
            "Static heuristic estimate. Token counts are estimates, "
            "not model tokenizer output."
        ),
    }


if __name__ == "__main__":
    import json
    import sys

    if len(sys.argv) < 2:
        print(json.dumps(ASYMPTOTE_TOOL, indent=2))
    else:
        print(json.dumps(run_tool(path=sys.argv[1]), indent=2))
