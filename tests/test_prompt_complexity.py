"""Tests for prompt Big-O analysis."""
import json
import os

import pytest

import asymptote
import prompt_complexity

SAMPLES = os.path.join(os.path.dirname(os.path.dirname(__file__)), "examples", "prompts")

# file: (variables, tokens, calls, total tokens)
EXPECTED = {
    "summarize.prompt": (["document"], "O(n)", "O(1)", "O(n)"),
    "batch.yaml": (["items"], "O(k*m)", "O(1)", "O(k*m)"),
    "chain.py": (["sentence"], "O(n)", "O(k)", "O(k*n)"),
}


def _shape(report):
    return (report.variables, report.tokens, report.calls, report.total_tokens)


@pytest.mark.parametrize("name", EXPECTED)
def test_samples(name):
    reports = prompt_complexity.analyze_prompts(os.path.join(SAMPLES, name))
    assert len(reports) == 1
    assert _shape(reports[0]) == EXPECTED[name]
    assert reports[0].justification


def test_cli_json(capsys):
    assert asymptote.main([SAMPLES, "--prompts", "--json"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert "estimate" in payload["token_method"]
    found = {
        os.path.basename(p["file"]): (p["variables"], p["tokens"], p["calls"], p["total_tokens"])
        for p in payload["prompts"]
    }
    assert found == EXPECTED


def test_cli_text(capsys):
    assert asymptote.main([SAMPLES, "--prompts"]) == 0
    out = capsys.readouterr().out
    assert "Found 3 prompt(s)" in out
    assert "estimates" in out


def _analyze(tmp_path, name, content):
    path = tmp_path / name
    path.write_text(content, encoding="utf-8")
    return prompt_complexity.analyze_prompts(str(path))


def test_justification_shows_terms_before_dropping_constants(tmp_path):
    report = _analyze(tmp_path, "a.prompt", "abcd{x}efgh{y}{x}")[0]
    assert report.tokens == "O(n_x + n_y)"
    assert "2 + 2*n_x + 1*n_y" in report.justification[0]


@pytest.mark.parametrize("body,calls", [
    ("    for i in range(3):\n        llm(PROMPT)\n", "O(1)"),
    ("    for i in range(max_retries):\n        llm(PROMPT)\n", "O(r)"),
    ("    for a in docs:\n        for b in docs:\n            llm(PROMPT)\n", "O(k^2)"),
    ("    return [llm(PROMPT) for d in docs]\n", "O(k)"),
    ("    llm(PROMPT)\n    run(docs)\n", "O(d)"),
])
def test_call_growth(tmp_path, body, calls):
    source = 'PROMPT = "Say hello to {name}"\ndef run(docs):\n' + body
    assert _analyze(tmp_path, "a.py", source)[0].calls == calls


def test_caller_loop_and_joined_collection(tmp_path):
    source = (
        "def one(docs):\n"
        "    prompt = f\"Compare these: {', '.join(docs)}\"\n"
        "    return client.create(messages=[{'role': 'user', 'content': prompt}])\n"
        "def many(groups):\n"
        "    for g in groups:\n"
        "        one(g)\n"
    )
    report = _analyze(tmp_path, "a.py", source)[0]
    assert (report.tokens, report.calls) == ("O(k*m)", "O(k_groups)")


def test_skips_virtualenv_and_plain_documents(tmp_path):
    (tmp_path / ".venv").mkdir()
    (tmp_path / ".venv" / "x.prompt").write_text("{x}", encoding="utf-8")
    (tmp_path / "notes.md").write_text("Just some notes.", encoding="utf-8")
    assert prompt_complexity.analyze_prompts(str(tmp_path)) == []


def test_json_messages(tmp_path):
    content = json.dumps({"messages": [{"role": "user", "content": "Explain $topic now"}]})
    report = _analyze(tmp_path, "a.json", content)[0]
    assert (report.variables, report.tokens) == (["topic"], "O(n)")
