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


def _scan(tmp_path, files, folder="project"):
    for name, content in files.items():
        path = tmp_path / folder / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")
    return prompt_complexity.scan_prompts(str(tmp_path / folder))


@pytest.mark.parametrize("name,content", [
    ("README.md", "Write {{ name }} or $name in your template."),
    ("NOTES.md", "Run echo $HOME to see your folder."),
    ("prompts/README.md", "These files use {name}."),
    ("ci.yml", "run: echo ${{ github.ref }} and ${HOME} here"),
    ("log.py", 'print("Processing {item} of {total} files".format(item=1, total=2))\n'),
    ("shell.py", 'def f(x):\n    subprocess.call("git commit now please " + x)\n'),
    ("db.py", 'def f(x):\n    db.create("a new row for " + x)\n'),
    ("load.py", 'def f(x):\n    load_model("weights stored under " + x)\n'),
])
def test_ordinary_text_is_not_a_prompt(tmp_path, name, content):
    assert _scan(tmp_path, {name: content}).prompts == []


def test_project_name_does_not_make_documents_prompts(tmp_path):
    files = {"terms.txt": "All rights reserved.", "notes.md": "Plan for {name}."}
    assert _scan(tmp_path, files, "prompt-engineering").prompts == []
    assert len(_scan(tmp_path, {"greet.md": "Say hello to {name}."}, "prompts").prompts) == 1


@pytest.mark.parametrize("call", [
    "client.messages.create(prompt)", "openai.responses.create(prompt)", "self.llm.invoke(prompt)",
    "model.generate(prompt)", "call_model(prompt)", "ask(prompt)",
])
def test_known_model_calls_are_counted(tmp_path, call):
    source = f'def f(self, docs, t):\n    for d in docs:\n        prompt = f"Read {{t}} now"\n        {call}\n'
    assert _analyze(tmp_path, "a.py", source)[0].calls == "O(k)"


def test_template_loop_and_call_loop_keep_separate_symbols(tmp_path):
    source = (
        'T = "Label: {% for x in xs %}{{ x }}{% endfor %} thanks"\n'
        "def f(docs, client):\n    for d in docs:\n        client.generate(T)\n"
    )
    report = _analyze(tmp_path, "a.py", source)[0]
    assert (report.tokens, report.calls, report.total_tokens) == (
        "O(k*m)", "O(k_docs)", "O(k*k_docs*m)")


def test_while_else_runs_once(tmp_path):
    source = (
        "def f(client, a):\n    while a:\n        a -= 1\n"
        '    else:\n        client.generate("say hello to them")\n'
    )
    assert _analyze(tmp_path, "a.py", source)[0].calls == "O(1)"


def test_literals_never_reach_the_report(tmp_path):
    source = (
        "def f(client, get):\n    for x in get('sk-FAKE1'):\n"
        "        client.generate(f\"use {get('sk-FAKE2')} and {', '.join(get('sk-FAKE3'))} now\")\n"
    )
    scan = _scan(tmp_path, {
        "a.py": source,
        "b.prompt": "{{ get('sk-FAKE4') }} {% for x in ['sk-FAKE5'] %}{{ x }}{% endfor %}",
    })
    assert len(scan.prompts) == 2
    assert "sk-FAKE" not in prompt_complexity.to_json(scan) + prompt_complexity.format_text(scan)


def test_unreadable_file_is_an_error_not_a_prompt(tmp_path, monkeypatch):
    files = {"bad.py": "def f(:\n", "good.prompt": "Say hello to {name}"}
    scan = _scan(tmp_path, files)
    assert [os.path.basename(p.file) for p in scan.prompts] == ["good.prompt"]
    assert [os.path.basename(e["file"]) for e in scan.errors] == ["bad.py"]
    assert "Could not read" in prompt_complexity.format_text(scan)

    def boom(*_args):
        raise KeyError("odd node")
    monkeypatch.setattr(prompt_complexity, "_analyze_python", boom)
    scan = prompt_complexity.scan_prompts(str(tmp_path / "project"))
    assert len(scan.prompts) == 1 and "KeyError" in scan.errors[0]["error"]


@pytest.mark.parametrize("body,name", [
    ("    for q in qs:\n        h += q\n        client.generate('answer using: ' + h)\n", "h"),
    ("    for q in qs:\n        h = h + q\n        p = f'answer using {h} now'\n        client.generate(p)\n", "h"),
    (("    log = [{'role': 'system', 'content': 'You are a helper'}]\n    for q in qs:\n"
      "        log.append(q)\n        client.chat(messages=log)\n"), "log"),
])
def test_resent_history_is_flagged(tmp_path, body, name):
    report = _analyze(tmp_path, "a.py", "def f(client, qs, h):\n" + body)[0]
    assert report.confidence <= 0.5
    assert any(f"'{name}' grows" in u and "square" in u for u in report.unknowns)


@pytest.mark.parametrize("body", [
    "    for q in qs:\n        h = ''\n        h += q\n        client.generate('answer using: ' + h)\n",
    "    for q in qs:\n        n += 1\n        client.generate(f'this is step {n} now')\n",
    "    for q in qs:\n        h += q\n    client.generate('answer using: ' + h)\n",
])
def test_bounded_input_is_not_flagged(tmp_path, body):
    report = _analyze(tmp_path, "a.py", "def f(client, qs, h, n):\n" + body)[0]
    assert not any("grows on each pass" in u for u in report.unknowns)
