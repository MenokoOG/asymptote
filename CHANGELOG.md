# Changelog

All notable changes to this project are documented here.
Format: [Keep a Changelog](https://keepachangelog.com/en/1.0.0/).
This project adheres to [Semantic Versioning](https://semver.org/).

## [Unreleased]
### Added
- GitHub Actions CI (ruff, mypy, pytest).
- `.gitattributes` enforcing LF line endings.

### Changed
- Removed brand and em dash text from the README, LICENSE, docstrings and comments.
- Fixed lint and type findings (nested ifs, optional types, an unused `_qualname` attribute). No behavior change.
- Stopped tracking `.github/instructions/`. It stays local.

## [0.2.0] - 2026-12-31
### Added
- Prompt Big O (`prompt_complexity.py`, run with `python asymptote.py <path> --prompts`).
  It estimates, for each prompt found, the token growth of one rendered prompt,
  the model-call growth per run, and the total token growth, over named input
  variables. Prompt files (`.prompt`, `.md`, `.txt`, YAML, JSON) and prompt strings
  in Python source are read. Token counts are estimates: `ceil(characters / 4)`
  for fixed text, not a model tokenizer.
- Agent-tool entry point `run_prompt_tool()` and the `ASYMPTOTE_PROMPT_TOOL`
  schema in `agent_tool.py`. The existing `ASYMPTOTE_TOOL` and `run_tool()` are unchanged.
- MCP tool `analyze_prompt_complexity(path)` in `mcp/server.py`, documented in `mcp/README.md`.
- Sample prompts in `examples/prompts/`, with tests in `tests/test_prompt_complexity.py`
  and `tests/test_agent_tool_prompts.py`.
- README section "Prompt Big O" with the definition, the estimate method, detection rules,
  a worked example and limits.

### Changed
- The `asymptote.py` usage line lists `--prompts`. Code analysis behaves as before.

## [0.1.0] - 2026-07-24
### Added
- **Asymptote** engine (`asymptote.py`): static AST-based time & space Big-O
  estimator with a `Cost` algebra, per-function confidence scores, and
  explicit unknowns. CLI (`--json` mode) included.
- Agent-tool wrapper (`agent_tool.py`): JSON-Schema tool definition
  (`ASYMPTOTE_TOOL`) + `run_tool()` dispatcher for function-calling models.
- MCP server (`mcp/`): FastMCP wrapper exposing `analyze_complexity` over
  stdio (local) and streamable-http (cloud). Works with both frontier APIs
  and self-hosted / open models. Dockerfile + deployment guide included.
- Test suite (`tests/`) + GitHub Actions CI (pyflakes + pytest, py3.10/3.12).
- Reference examples with known complexities (`examples/sample.py`).

[0.2.0]: https://example.com/asymptote/releases/tag/v0.2.0
[0.1.0]: https://example.com/asymptote/releases/tag/v0.1.0
