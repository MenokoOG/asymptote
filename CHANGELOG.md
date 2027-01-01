# Changelog

All notable changes to this project are documented here.
Format: [Keep a Changelog](https://keepachangelog.com/en/1.0.0/).
This project adheres to [Semantic Versioning](https://semver.org/).

## [Unreleased]
### Added
- GitHub Actions CI (ruff, mypy, pytest).
- `.gitattributes` enforcing LF line endings.
- Prompt Big O: `python asymptote.py <path> --prompts` estimates how the tokens and
  model calls of each prompt grow with its inputs. It reads prompt files and Python
  source (`prompt_complexity.py`). Token counts are estimates.
- A warning when a loop keeps adding to the text it sends, such as chat history.
- `run_prompt_tool()` and `ASYMPTOTE_PROMPT_TOOL` in `agent_tool.py`, and the MCP tool
  `analyze_prompt_complexity(path)`. The existing tools are unchanged.
- Sample prompts in `examples/prompts/`.

### Changed
- Pinned `mcp` below 2. Version 2 renamed the class that `mcp/server.py` uses, so new installs failed.
- Removed brand and em dash text from the README, LICENSE, docstrings and comments.
- Fixed lint and type findings (nested ifs, optional types, an unused `_qualname` attribute). No behavior change.
- Stopped tracking `.github/instructions/`. It stays local.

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

[0.1.0]: https://example.com/asymptote/releases/tag/v0.1.0
