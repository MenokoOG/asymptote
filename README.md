# Asymptote

**Static time & space complexity (Big-O) estimator for Python, built for agents.**

> *For people who enjoy algorithms.* Asymptote is named for the curve that
> complexity is really about, the line your runtime approaches as `n` grows.

Point it at a `.py` file or a directory and it reports, per function, the
estimated **time** and **space** Big-O, a **confidence** score, the
**evidence** behind the call, and, crucially, the **unknowns** it could not
determine. Use it from the CLI, as an agent tool, or as an MCP server.

---

## Why "unknowns" instead of false certainty

The exact complexity of an arbitrary program is **undecidable**, it reduces
to the halting problem. Asymptote is a *heuristic*, and it says so. Rather than
bluff, it lowers its confidence and names its blind spots (recursion depth,
cross-function calls) so you can judge the estimate instead of trusting a
label. Unknown data should increase your discipline, not the tool's confidence.

## Install

Zero runtime dependencies: Python 3.10+ standard library only.

```bash
git clone https://github.com/MenokoOG/asymptote
cd asymptote
```

## CLI usage

```bash
python asymptote.py examples/sample.py          # human-readable report
python asymptote.py examples/sample.py --json    # machine-readable JSON
python asymptote.py .                             # analyze a whole tree
python asymptote.py examples/prompts --prompts    # estimate Big O of prompts
```

## Agent-tool usage

`agent_tool.py` exposes a JSON-Schema tool definition (`ASYMPTOTE_TOOL`) and a
`run_tool()` dispatcher. Register the schema with any function-calling model
and route the call to `run_tool`:

```python
from agent_tool import ASYMPTOTE_TOOL, run_tool

result = run_tool(code="def f(xs):\n    return sorted(xs)")
# {"ok": True, "summary": {...}, "results": {...}}
```

## MCP server (local & cloud, frontier & self-hosted)

Run Asymptote as a Model Context Protocol tool so your model, frontier
(Claude, GPT) or fully local (Ollama, LM Studio, vLLM), gets two new tools:
`analyze_complexity(code | path)` for code and `analyze_prompt_complexity(path)`
for prompts. See [`mcp/README.md`](mcp/README.md) for
stdio (local) and HTTP/Docker (cloud) setup.

## How it works (the cost algebra)

Asymptote walks the AST and composes a small `Cost` term
`(degree, logs, exp, fact)` over the input size `n`:

- **Sequential** statements → dominant term wins
- **Nested** loops → terms multiply, raising the polynomial degree
- **`sorted()` / `.sort()`** → contributes an `n log n` term
- **`while` with `// 2`** → recognized as divide-and-conquer → `log n`
- **Recursion**, 1 self-call → `O(n)` (or `O(log n)` if halving);
  2+ self-calls → `O(2^n)` (or `O(n log n)` if halving)

## Prompt Big O

Asymptote can also estimate how the cost of a prompt grows as its inputs grow.
It finds prompts in prompt files and in Python source, then states their growth
in Big-O terms over named input variables, such as the size of inserted text,
the number of items, or the number of loop iterations.

"Big O of a prompt" has no standard meaning. The definition below is the one
this project uses. It is a heuristic, and it is written down here so you can
check it.

### Definition

For each prompt, Asymptote reports three growth expressions:

- **tokens**: the size of one rendered prompt, as a function of its inputs.
- **calls**: the number of model calls per run of the surrounding Python code.
  Loops, comprehensions, retries, recursion and callers in the same module all
  count toward this.
- **total tokens**: calls times tokens. This assumes each call receives one
  rendered prompt.

The symbols are:

| Symbol | Meaning |
|---|---|
| `n` | size of an inserted text, measured in tokens |
| `k` | number of items or loop iterations |
| `m` | size of each item, measured in tokens |
| `r` | retry limit |
| `d` | recursion depth |

When a prompt has more than one input, the input name is added to the symbol,
for example `n_title`. Sizes are assumed to be at least 1.

### Token estimate

Fixed text is counted as `ceil(characters / 4)`. The ceiling is applied to each
group of fixed text separately: the text outside loops, and the text inside each
loop body.

**These token counts are estimates.** They are not the output of any model's
tokenizer. They also ignore output length, chat history and context limits.
Inserted values stay as symbols, so their real size depends on the input.

### Detection

Asymptote walks the folder you give it and reads these file types:

| Type | What counts as a prompt |
|---|---|
| `.prompt` | The whole file is one template. |
| `.md`, `.txt` | The whole file, when its name contains `prompt` or it sits in a folder named `prompt`, `prompts` or `prompt_templates`. README, CHANGELOG, LICENSE, CONTRIBUTING and SECURITY files never count. |
| `.yaml`, `.yml` | Values with a space under prompt-like keys (`prompt`, `template`, `system`, `user`, `content`, `instructions`, `messages`). In a prompt file or folder, any value with a placeholder as well. |
| `.json` | The same rules as YAML, applied to strings. |
| `.py` | String literals, f-strings and `+` concatenations that are passed to a model call or bound to a name containing `prompt`. Common names such as `content` or `template` count only when the file also makes a model call. |

Recognized placeholders are Jinja-style `{{ name }}` and `{% for x in xs %}`,
Python `{name}`, and `$name` or `${name}`.

A file you name directly is always read as a prompt file, whatever it is called.

A model call is a call to `generate`, `generate_content`, `ainvoke`, `acomplete`,
`completion`, `acompletion`, `chat`, `ask`, `run_prompt` or `llm`, or to a name such as
`call_model`. Names that other libraries share, such as `create`, `call`, `invoke` and
`send`, count only on something that looks like a model client, for example
`client.messages.create`. `subprocess.call` does not count.

Files that cannot be read are listed as errors, not as prompts. Literal values from
your code are never printed, because they may be secrets.

Asymptote skips `.git`, `.venv`, `venv`, `__pycache__`, `node_modules`,
`site-packages`, cache folders, and any folder that contains `pyvenv.cfg`. It
also skips files larger than 1 MB.

### Worked example

`examples/prompts/batch.yaml` holds this template:

```yaml
name: batch_classify
template: |
  Label each support ticket below as billing, bug or other.
  {% for item in items %}
  Ticket: {{ item }}
  {% endfor %}
  Return one label per ticket.
```

The counts below are written out before any constant is dropped.

1. Fixed text outside the loop is 58 characters before the loop and 30 after
   it, so 58 + 30 = 88 characters. ceil(88 / 4) = 22 tokens.
2. Fixed text inside the loop is `"\nTicket: "` (9 characters) and `"\n"`
   (1 character), so 9 + 1 = 10 characters per item. ceil(10 / 4) = ceil(2.5)
   = 3 tokens per item, which gives 3k tokens for k items.
3. Each item inserts `item`, which is m tokens, so k items give k * m tokens.
4. Tokens per render = 22 + 3k + 1 * k * m.
5. Drop the constant 22. The term 3k is dominated by k * m, because m is at
   least 1. Result: **tokens = O(k * m)**.
6. The template is rendered once per run, so calls = 1 = **O(1)**.
7. Total = calls * tokens = 1 * (22 + 3k + k * m). Dropping the constant and
   the dominated term gives **total = O(k * m)**.

`examples/prompts/chain.py` shows call growth. Its `call_model` runs once per
item, so calls = 1k = O(k). Each call renders a prompt of 12 + 1n tokens, so the
total is k * (12 + n) = 12k + kn, which gives **O(k * n)**.

### Usage

```bash
python asymptote.py examples/prompts --prompts          # human-readable report
python asymptote.py examples/prompts --prompts --json   # machine-readable JSON
```

This is real output. Path separators follow your operating system.

```text
==============================================================================
  ASYMPTOTE - PROMPT COMPLEXITY REPORT
==============================================================================
Token counts are estimates: ceil(characters / 4) for fixed text; not a model tokenizer.

 examples/prompts/batch.yaml:2 (key 'template')
    variables   : items
    tokens O(k*m) | calls O(1) | total O(k*m) | confidence 100%
    why     : tokens per render = 22 + 3*k + 1*k*m (fixed text is estimated)
    why     : drop constant factors and dominated terms -> O(k*m)
    why     : calls = 1 -> O(1)
    why     : total tokens = calls x tokens -> O(k*m)
    evidence: template loop over 'items'
    evidence: template file: one model call per render is assumed

 examples/prompts/chain.py:6 (PROMPT)
    variables   : sentence
    tokens O(n) | calls O(k) | total O(k*n) | confidence 100%
    why     : tokens per render = 12 + 1*n (fixed text is estimated)
    why     : drop constant factors and dominated terms -> O(n)
    why     : calls = 1*k -> O(k)
    why     : total tokens = calls x tokens -> O(k*n)
    evidence: for loop repeats line 12 k times
    evidence: 1 model call site(s) take this prompt

 examples/prompts/summarize.prompt:1 (whole file)
    variables   : document
    tokens O(n) | calls O(1) | total O(n) | confidence 100%
    why     : tokens per render = 18 + 1*n (fixed text is estimated)
    why     : drop constant factors and dominated terms -> O(n)
    why     : calls = 1 -> O(1)
    why     : total tokens = calls x tokens -> O(n)
    evidence: template file: one model call per render is assumed

------------------------------------------------------------------------------
Found 3 prompt(s). '~' marks low-confidence estimates.
==============================================================================
```

A `~` before a path marks a low-confidence estimate, below 60%. The JSON output
has the same fields as a list under `prompts`, plus `token_method` and `errors`.

### Limits

- Token counts are estimates (`ceil(characters / 4)`). They are not model
  tokenizer output, so real counts will differ.
- Output length, context truncation and the context window are not modeled.
- Chat history is not modeled, but it is flagged. When a loop adds to a text or list and
  sends all of it each time, total tokens can grow with `k^2`. The report says so and
  drops to 50% confidence or lower.
- Prompts built piece by piece at run time are only partly read. Growth from a
  prompt that is extended with `+=` after creation is not counted, and Asymptote
  reports that as an unknown.
- Calls are counted only within the same module. Calls from other files, calls
  through `map()`, and calls through callbacks are not counted.
- A template file counts as one model call per render. Asymptote does not trace
  which Python code loads it.
- Every conditional branch in a template is counted, so the token count is an
  upper bound. `{% include %}`, `{% extends %}`, `{% macro %}` and filters are
  not followed.
- The standard library has no YAML parser, so YAML is read line by line.
  Multi-line quoted or plain values are only partly read.
- Model calls are recognized by name, so a client with an unusual name can be missed.
- Retry limits (`r`) and recursion depth (`d`) stay symbolic. Asymptote does not
  know their values.
- Confidence drops by 0.1 for each unknown, to a minimum of 0.2.

### Related work

The idea of Big O for tokens is not new. Sypherd et al. describe it as Big-O_tok in
[Incorporating Token Usage into Prompting Strategy Evaluation](https://arxiv.org/abs/2505.14880)
(2025), as a way to compare prompting strategies. Asymptote applies the same idea to
the prompt files and Python code in a project, and adds the number of model calls.

It lives here because it uses the same AST approach, confidence score, evidence and
unknowns as the code analysis, and adds no dependency.

## Known limits (stated, not hidden)

- Python only (v0.1). The AST approach ports to other languages via a
  language-specific front end feeding the same `Cost` algebra.
- Cross-function costs are **not** inlined, they are listed as unknowns.
- Loop bounds are assumed to scale with `n`; a loop over a true constant is
  over-counted. Confidence and evidence flag the ambiguous cases.
- Memoized recursion is reported at its un-memoized upper bound.
- Prompt Big O (see above) is a separate estimate with its own limits.

Asymptote is a **decision aid**, not an oracle. Read the evidence, not just
the label.

## Development

```bash
pip install -r requirements-dev.txt
python -m pyflakes asymptote.py agent_tool.py mcp tests examples
python -m pytest
```

## License

MIT, see [`LICENSE`](LICENSE).

---

The design philosophy is that *unknown data must increase decision discipline, not
model confidence*. Driven by **LAHA: Love All Humans Always.**
