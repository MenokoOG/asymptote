"""Static Big-O estimates for prompts (Asymptote ``--prompts``).

DEFINITION
----------
"Prompt Big O" is how the cost of a prompt grows as its inputs grow:

- tokens       : size of ONE rendered prompt, as a function of its inputs.
- calls        : model calls per run of the surrounding Python code (loops,
                 retries, recursion, chains of calls).
- total_tokens : calls x tokens, assuming each call gets one rendered prompt.

Symbols: ``n`` is the size of an inserted text, ``k`` the number of items or
iterations, ``m`` the size of each item, ``r`` a retry limit and ``d`` a
recursion depth. With several inputs the name is appended (``n_title``).
All sizes are assumed to be at least 1, so ``k`` is covered by ``k*m``.

TOKEN ESTIMATE METHOD
---------------------
Fixed text is counted as ceil(characters / 4). This is an ESTIMATE, not the
output of any model's tokenizer. Input sizes are measured in tokens.

LIMITS
------
This is a heuristic. It does not see output length, conversation history,
context truncation, prompts built piece by piece at run time, calls made from
other modules, ``map()``-style iteration, or which Python code loads a template
file. YAML is read line by line (no YAML parser in the standard library), so
multi-line quoted or plain scalars are only partly read. Text that grows inside
a loop and is sent again on every pass is flagged as an unknown, not modeled.
"""
from __future__ import annotations

import ast
import json
import math
import os
import re
import textwrap
from dataclasses import asdict, dataclass, field

TOKEN_METHOD = "estimate: ceil(characters / 4) for fixed text; not a model tokenizer"

TEMPLATE_EXTENSIONS = (".prompt", ".md", ".txt", ".yaml", ".yml", ".json")
SKIP_DIRS = {
    ".git", ".venv", "venv", ".env", "__pycache__", "node_modules",
    "site-packages", ".tox", ".pytest_cache", ".mypy_cache", ".ruff_cache",
}
_PROMPT_KEYS = {"prompt", "template", "system", "user", "content", "instructions", "messages"}
_PROMPT_DIRS = {"prompt", "prompts", "prompt_templates", "prompt-templates"}
_PROJECT_DOCS = {"readme", "changelog", "license", "contributing", "security"}
# Names that mean a model call on their own.
_MODEL_CALLS = {
    "generate", "generate_content", "ainvoke", "acomplete", "completion",
    "acompletion", "chat", "ask", "run_prompt", "llm",
}
# Names other libraries use too (subprocess.call, db.create). These count only
# when the object they are called on looks like a model client.
_SHARED_CALLS = {"create", "call", "invoke", "complete", "predict", "send", "send_message", "stream"}
_CLIENT_WORDS = {
    "client", "openai", "anthropic", "claude", "gpt", "gemini", "bedrock", "ollama",
    "llm", "model", "chat", "messages", "completions", "responses", "chain", "agent",
    "assistant", "ai",
}
_MODEL_VERBS = {"call", "ask", "run", "query", "invoke", "prompt"}
# Calls that keep the size of what they wrap, so the wrapped name is the input.
_WRAPPERS = {"str", "repr", "list", "tuple", "set", "sorted", "reversed", "enumerate", "zip", "dumps"}
_VIEWS = {"items", "values", "keys", "strip", "lower", "upper", "copy"}
_MAX_BYTES = 1_000_000

_JINJA = re.compile(r"\{#.*?#\}|\{%-?\s*(.*?)\s*-?%\}|\{\{-?\s*(.*?)\s*-?\}\}", re.DOTALL)
_BRACE = re.compile(
    r"(?<![{$])\{([A-Za-z_]\w*)(?:\.\w+|\[[^\]{}]*\])*(?:![rsa])?(?::[^{}\s\"']*)?\}(?!\})"
)
_DOLLAR = re.compile(r"(?<!\$)\$(?:\{([A-Za-z_]\w*)\}|([A-Za-z_]\w*))")
_FOR = re.compile(r"for\s+([\w\s,()]+?)\s+in\s+(.+)", re.DOTALL)

# A monomial is a sorted tuple of symbols; () is the constant term.
Terms = dict[tuple[str, ...], int]


@dataclass
class PromptReport:
    """Estimate for a single prompt."""

    file: str
    line: int
    location: str
    variables: list[str] = field(default_factory=list)
    tokens: str = "O(1)"
    calls: str = "O(1)"
    total_tokens: str = "O(1)"
    justification: list[str] = field(default_factory=list)
    confidence: float = 1.0
    evidence: list[str] = field(default_factory=list)
    unknowns: list[str] = field(default_factory=list)

    def as_dict(self) -> dict:
        return asdict(self)


@dataclass
class PromptScan:
    """Prompts found, plus the files that could not be read."""

    prompts: list[PromptReport] = field(default_factory=list)
    errors: list[dict[str, str]] = field(default_factory=list)


# ---------------------------------------------------------------- algebra

def _add(terms: Terms, mono: tuple[str, ...], coefficient: int) -> None:
    key = tuple(sorted(mono))
    terms[key] = terms.get(key, 0) + coefficient


def _product(mono: tuple[str, ...]) -> str:
    parts = []
    for symbol in dict.fromkeys(mono):
        power = mono.count(symbol)
        parts.append(symbol if power == 1 else f"{symbol}^{power}")
    return "*".join(parts)


def _covers(big: tuple[str, ...], small: tuple[str, ...]) -> bool:
    return all(big.count(s) >= small.count(s) for s in small)


def _label(terms: Terms) -> str:
    """Drop constant factors and dominated terms."""
    keys = [k for k in terms if k]
    top = [k for k in keys if not any(o != k and _covers(o, k) for o in keys)]
    if not top:
        return "O(1)"
    return "O(" + " + ".join(_product(k) for k in sorted(top, key=lambda k: (len(k), k))) + ")"


def _sum_text(terms: Terms) -> str:
    """The expression before constants are dropped."""
    out = []
    for mono in sorted(terms, key=lambda k: (len(k), k)):
        out.append(f"{terms[mono]}*{_product(mono)}" if mono else str(terms[mono]))
    return " + ".join(out) or "0"


# ---------------------------------------------------------------- templates

def _estimate(chars: int) -> int:
    return math.ceil(chars / 4)


def _root(expression: str) -> str | None:
    """First variable name of a template expression, or None for a literal."""
    match = re.match(r"\s*\(?\s*([A-Za-z_]\w*)", expression)
    if not match or match.group(1) in {"true", "false", "none", "True", "False", "None"}:
        return None
    return match.group(1)


def _parse_template(text: str, format_only: bool) -> tuple[list, list[str]]:
    """Split text into ("text", str), ("var", name), ("for", items, collection),
    ("end",) and ("cond", name) parts. Also return unknowns."""
    unknowns: list[str] = []
    parts: list = []
    jinja = not format_only and ("{%" in text or re.search(r"\{\{\s*[A-Za-z_]", text) is not None)
    if jinja:
        pattern = _JINJA
    elif format_only:
        # Doubled braces are literal braces for str.format.
        text = text.replace("{{", "  ").replace("}}", "  ")
        pattern = _BRACE
    else:
        pattern = re.compile(f"{_BRACE.pattern}|{_DOLLAR.pattern}")
    position = 0
    for match in pattern.finditer(text):
        parts.append(("text", text[position:match.start()]))
        position = match.end()
        if not jinja:
            parts.append(("var", next(g for g in match.groups() if g)))
            continue
        tag, expression = match.group(1), match.group(2)
        if expression is not None:
            name = _root(expression)
            if name and name != "loop":
                parts.append(("var", name))
            if "|" in expression or "(" in expression:
                unknowns.append(f"filter or call on '{name or 'a literal'}' may change the inserted size")
        elif tag:
            loop = _FOR.match(tag)
            word = tag.split()[0]
            if loop:
                items = re.findall(r"[A-Za-z_]\w*", loop.group(1))
                parts.append(("for", items, loop.group(2).strip()))
            elif word == "endfor":
                parts.append(("end",))
            elif word in {"if", "elif"}:
                for name in re.findall(r"(?<![.\w'\"])[A-Za-z_]\w*", tag[len(word):]):
                    if name not in {"and", "or", "not", "in", "is", "none", "true", "false",
                                    "loop", "defined"}:
                        parts.append(("cond", name))
                unknowns.append("conditional branches are all counted (upper bound)")
            elif word in {"include", "extends", "import", "from", "macro", "call", "set"}:
                unknowns.append(f"'{{% {word} %}}' content is not followed")
    parts.append(("text", text[position:]))
    return parts, list(dict.fromkeys(unknowns))


def _token_report(report: PromptReport, parts: list) -> tuple[Terms, list[str]]:
    """Fill variables, tokens and justification from parsed parts.

    Also return the collections that the prompt loops over or joins.
    """
    # Pass 1: find which names are outer inputs, to decide on symbol suffixes.
    bound: list[set[str]] = []
    scalars: list[str] = []
    collections: list[str] = []
    for part in parts:
        hidden: set[str] = set().union(*bound)
        if part[0] == "for":
            source = part[2]
            counted = re.match(r"range\(\s*([A-Za-z_]\w*|\d+)", source)
            name = counted.group(1) if counted else _root(source)
            if name and not name.isdigit() and name not in hidden:
                collections.append(name)
            bound.append(set(part[1]))
        elif part[0] == "end" and bound:
            bound.pop()
        elif part[0] == "var" and part[1] not in hidden:
            scalars.append(part[1])
        elif part[0] == "join":
            collections.append(part[1])
    scalars = list(dict.fromkeys(scalars))
    collections = list(dict.fromkeys(collections))

    def sym(letter: str, name: str, group: list[str]) -> str:
        return letter if len(group) <= 1 else f"{letter}_{name}"

    terms: Terms = {}
    chars: dict[tuple[str, ...], int] = {}
    # Each frame: (symbols of enclosing loops, constant multiplier, loop names)
    stack: list[tuple[tuple[str, ...], int, dict[str, str | None]]] = [((), 1, {})]
    names: list[str] = []
    for part in parts:
        mono, times, local = stack[-1]
        kind = part[0]
        if kind == "text":
            chars[mono] = chars.get(mono, 0) + len(part[1]) * times
        elif kind == "var":
            name = part[1]
            if name not in local:
                names.append(name)
                _add(terms, mono + (sym("n", name, scalars),), times)
            elif local[name] is not None:
                _add(terms, mono + (str(local[name]),), times)
        elif kind == "join":
            names.append(part[1])
            _add(terms, mono + (sym("k", part[1], collections),
                                sym("m", part[1], collections)), times)
        elif kind == "cond" and part[1] not in local:
            names.append(part[1])
        elif kind == "for":
            source = part[2]
            counted = re.match(r"range\(\s*([A-Za-z_]\w*|\d+)", source)
            name = counted.group(1) if counted else _root(source)
            inner = dict(local)
            new_mono, new_times, item = mono, times, None
            if name is None or name.isdigit():
                if name and name.isdigit():
                    new_times = times * int(name)
                else:
                    report.unknowns.append("loop over a literal assumed to have a fixed size")
            elif name in local:
                # Loop over part of an outer item: a further, unnamed dimension.
                new_mono = mono + (f"j_{name}",)
                item = f"m_{name}"
            else:
                names.append(name)
                new_mono = mono + (sym("k", name, collections),)
                item = None if counted else sym("m", name, collections)
                report.evidence.append(f"template loop over '{name}'")
            inner.update({target: item for target in part[1]})
            stack.append((new_mono, new_times, inner))
        elif kind == "end" and len(stack) > 1:
            stack.pop()
    if len(stack) > 1:
        report.unknowns.append("unclosed '{% for %}' loop")

    for mono, count in chars.items():
        if count:
            _add(terms, mono, _estimate(count))
    report.variables = list(dict.fromkeys(names))
    report.tokens = _label(terms)
    report.justification.append(f"tokens per render = {_sum_text(terms)} (fixed text is estimated)")
    report.justification.append(f"drop constant factors and dominated terms -> {report.tokens}")
    return terms, collections


def _finish(report: PromptReport, tokens: Terms, calls: Terms) -> PromptReport:
    total: Terms = {}
    for call_mono, call_count in calls.items():
        for token_mono, token_count in tokens.items():
            _add(total, call_mono + token_mono, call_count * token_count)
    report.calls = _label(calls)
    report.total_tokens = _label(total)
    report.justification.append(f"calls = {_sum_text(calls)} -> {report.calls}")
    report.justification.append(f"total tokens = calls x tokens -> {report.total_tokens}")
    report.unknowns = list(dict.fromkeys(report.unknowns))
    report.confidence = max(0.2, round(1.0 - 0.1 * len(report.unknowns), 2))
    return report


def _template_report(text: str, path: str, line: int, location: str) -> PromptReport:
    report = PromptReport(file=path, line=line, location=location)
    parts, unknowns = _parse_template(text, format_only=False)
    report.unknowns.extend(unknowns)
    tokens, _ = _token_report(report, parts)
    report.evidence.append("template file: one model call per render is assumed")
    return _finish(report, tokens, {(): 1})


def _has_placeholder(text: str) -> bool:
    return any(p[0] != "text" for p in _parse_template(text, format_only=False)[0])


def _is_prompt_path(relative: str) -> bool:
    """True when the file name says prompt, or a folder is a prompt folder.

    README, CHANGELOG and similar project documents never count.
    """
    *folders, name = re.split(r"[\\/]", relative.lower())
    if os.path.splitext(name)[0] in _PROJECT_DOCS:
        return False
    return "prompt" in name or any(f in _PROMPT_DIRS for f in folders)


def _looks_like_prompt(key: str, value: str, prompt_path: bool) -> bool:
    """A placeholder alone is not enough: CI and config files use them too."""
    key = key.lower()
    if key in _PROMPT_KEYS or "prompt" in key:
        return " " in value.strip()
    return prompt_path and _has_placeholder(value)


# ---------------------------------------------------------------- YAML / JSON

def _yaml_scalars(source: str):
    """Yield (line, key, value) for scalar and block values, line by line."""
    lines = source.splitlines()
    entry = re.compile(r"^(\s*(?:-\s+)?)(?:([\w.-]+)\s*:(?:\s+|$))?(.*)$")
    index = 0
    parent = ""
    while index < len(lines):
        raw = lines[index]
        index += 1
        if not raw.strip() or raw.lstrip().startswith("#"):
            continue
        match = entry.match(raw)
        if not match:
            continue
        prefix, key, value = match.group(1), match.group(2) or "", match.group(3).strip()
        if key and not value:
            parent = key
            continue
        if not key and "-" not in prefix:
            continue
        key = key or parent
        start = index
        if re.fullmatch(r"[|>][+-]?\d?", value):
            indent = len(prefix)
            if prefix.strip() == "-" and not match.group(2):
                indent = len(prefix) - len(prefix.lstrip())
            block = []
            while index < len(lines) and (
                not lines[index].strip()
                or len(lines[index]) - len(lines[index].lstrip()) > indent
            ):
                block.append(lines[index])
                index += 1
            value = textwrap.dedent("\n".join(block)).strip()
        elif value[:1] in {"'", '"'}:
            value = value[1:value.rfind(value[0])] if value.rfind(value[0]) > 0 else value[1:]
        else:
            value = re.split(r"\s#", value)[0]
        yield start, key, value


def _json_strings(node: object, where: str = "", key: str = ""):
    if isinstance(node, dict):
        for name, child in node.items():
            yield from _json_strings(child, f"{where}.{name}" if where else name, name)
    elif isinstance(node, list):
        for number, child in enumerate(node):
            yield from _json_strings(child, f"{where}[{number}]", key)
    elif isinstance(node, str):
        yield where, key, node


def _analyze_template_file(path: str, source: str, relative: str) -> list[PromptReport]:
    extension = os.path.splitext(path)[1].lower()
    prompt_path = _is_prompt_path(relative)
    if extension in {".yaml", ".yml"}:
        return [
            _template_report(value, path, line, f"key '{key}'")
            for line, key, value in _yaml_scalars(source)
            if _looks_like_prompt(key, value, prompt_path)
        ]
    if extension == ".json":
        try:
            data = json.loads(source)
        except (ValueError, RecursionError):
            if not prompt_path:
                return []  # many tools allow comments in their JSON config
            raise
        reports = []
        for where, key, value in _json_strings(data):
            if _looks_like_prompt(key, value, prompt_path):
                offset = source.find(json.dumps(value))
                line = source.count("\n", 0, offset) + 1 if offset >= 0 else 1
                reports.append(_template_report(value, path, line, where or "<root>"))
        return reports
    if extension != ".prompt" and not prompt_path:
        return []
    return [_template_report(source, path, 1, "whole file")]


# ---------------------------------------------------------------- Python source

_FUNCTIONS = (ast.FunctionDef, ast.AsyncFunctionDef)
_COMPREHENSIONS = (ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)


def _name_of(node: ast.AST) -> str:
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        return node.attr
    if isinstance(node, ast.Call):
        return _name_of(node.func)
    return ""


def _input_name(node: ast.AST | None) -> str:
    """A short name for an input. Never includes a literal, which may be a secret."""
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, (ast.Attribute, ast.Subscript)):
        root = _input_name(node.value)
        return node.attr if root == "self" and isinstance(node, ast.Attribute) else root
    if isinstance(node, ast.Call):
        name = _name_of(node.func)
        if name in _WRAPPERS and node.args:
            return _input_name(node.args[0])
        if name in _VIEWS and isinstance(node.func, ast.Attribute):
            return _input_name(node.func.value)
        return name or "value"
    if isinstance(node, (ast.BinOp, ast.BoolOp, ast.IfExp, ast.Await, ast.Starred)):
        for child in ast.iter_child_nodes(node):
            found = _input_name(child)
            if found != "value":
                return found
    return "value"


def _is_model_call(node: ast.Call) -> bool:
    name = _name_of(node.func).lower()
    words = set(name.split("_"))
    if name in _MODEL_CALLS or "llm" in words or ("model" in words and words & _MODEL_VERBS):
        return True
    if name not in _SHARED_CALLS or not isinstance(node.func, ast.Attribute):
        return False
    owner = " ".join(
        n.id if isinstance(n, ast.Name) else n.attr
        for n in ast.walk(node.func.value) if isinstance(n, (ast.Name, ast.Attribute))
    )
    return not _CLIENT_WORDS.isdisjoint(re.split(r"[\s_]+", owner.lower()))


class _Module:
    def __init__(self, tree: ast.Module) -> None:
        self.nodes = list(ast.walk(tree))
        self.parents = {c: p for p in self.nodes for c in ast.iter_child_nodes(p)}
        self.symbols: dict[str, str] = {}
        self.calls = [n for n in self.nodes if isinstance(n, ast.Call)]
        self.model_calls = [c for c in self.calls if _is_model_call(c)]
        self.assigns = [n for n in self.nodes if isinstance(n, (ast.Assign, ast.AnnAssign))]

    def ancestors(self, node: ast.AST):
        while node in self.parents:
            node = self.parents[node]
            yield node

    def scope(self, node: ast.AST) -> ast.AST | None:
        return next((a for a in self.ancestors(node) if isinstance(a, _FUNCTIONS)), None)

    def symbol(self, letter: str, source: str) -> str:
        """The first loop collection is plain ``k``; later ones carry a name."""
        if letter != "k":
            return letter
        if source not in self.symbols:
            self.symbols[source] = "k" if not self.symbols else f"k_{source}"
        return self.symbols[source]

    def loop_factor(self, source: ast.expr | None, report: PromptReport) -> tuple[str, int]:
        """(symbol or "", constant multiplier) for one loop."""
        if source is None:
            report.unknowns.append("while loop bound depends on run-time data")
            return "r", 1
        if isinstance(source, (ast.List, ast.Tuple, ast.Set)):
            return "", max(1, len(source.elts))
        if isinstance(source, ast.Call) and _name_of(source) in {"range", "enumerate"}:
            if not source.args:
                return self.symbol("k", "items"), 1
            if _name_of(source) == "range":
                bounds = [a.value for a in source.args
                          if isinstance(a, ast.Constant) and isinstance(a.value, int)]
                if len(bounds) == len(source.args):
                    return "", max(1, len(range(*bounds[:3])))
                last = source.args[min(1, len(source.args) - 1)]
                if isinstance(last, ast.Call) and last.args:
                    last = last.args[0]
                name = _input_name(last)
                if re.search(r"retr|attempt|tries", name, re.IGNORECASE):
                    return "r", 1
                return self.symbol("k", name), 1
            return self.loop_factor(source.args[0], report)
        return self.symbol("k", _input_name(source)), 1

    def multiplier(self, node: ast.AST, report: PromptReport, seen: frozenset) -> Terms:
        """How many times ``node`` runs, as Terms."""
        mono: list[str] = []
        times = 1
        child = node
        function = None

        def apply(source: ast.expr | None, kind: str) -> None:
            nonlocal times
            symbol, count = self.loop_factor(source, report)
            times *= count
            if symbol:
                mono.append(symbol)
            report.evidence.append(
                f"{kind} repeats line {getattr(node, 'lineno', 0)} {symbol or count} times"
            )

        for parent in self.ancestors(node):
            if isinstance(parent, (ast.For, ast.AsyncFor)) and child in parent.body:
                apply(parent.iter, "for loop")
            elif isinstance(parent, ast.While) and child not in parent.orelse:
                apply(None, "while loop")
            elif isinstance(parent, _COMPREHENSIONS):
                generators = parent.generators
                if not (isinstance(child, ast.comprehension) and child is generators[0]):
                    for generator in generators:
                        apply(generator.iter, "comprehension")
            elif isinstance(parent, _FUNCTIONS):
                function = parent
                break
            child = parent

        base: Terms = {tuple(mono): times}
        if function is None or function in seen:
            return base

        if any(re.search(r"retry|backoff", ast.unparse(d), re.IGNORECASE) for d in function.decorator_list):
            mono.append("r")
            report.evidence.append(f"retry decorator on {function.name}()")
            report.unknowns.append("retry limit taken as r")

        own: list[ast.Call] = []
        outside: list[ast.Call] = []
        for call in self.calls:
            func = call.func
            is_self = (isinstance(func, ast.Attribute) and isinstance(func.value, ast.Name)
                       and func.value.id == "self")
            if (isinstance(func, ast.Name) or is_self) and _name_of(func) == function.name:
                (own if function in self.ancestors(call) else outside).append(call)
        if own:
            mono.append("2^d" if len(own) > 1 else "d")
            report.evidence.append(f"recursion: {len(own)} self-call(s) in {function.name}()")
            report.unknowns.append("recursion depth depends on run-time data")

        base = {tuple(sorted(mono)): times}
        if not outside:
            return base
        result: Terms = {}
        for call in outside:
            outer = self.multiplier(call, report, seen | {function})
            for outer_mono, outer_count in outer.items():
                _add(result, outer_mono + tuple(mono), outer_count * times)
        return result


def _python_parts(node: ast.expr) -> list | None:
    """Parts for an f-string or a string concatenation, else None."""
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return [("text", node.value)]
    if isinstance(node, ast.JoinedStr):
        parts: list = []
        for value in node.values:
            if isinstance(value, ast.FormattedValue):
                parts.append(_value_part(value.value))
            else:
                parts.extend(_python_parts(value) or [])
        return parts
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
        left, right = _python_parts(node.left), _python_parts(node.right)
        if left is None and right is None:
            return None
        return (left or [_value_part(node.left)]) + (right or [_value_part(node.right)])
    return None


def _value_part(node: ast.expr) -> tuple:
    if (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
            and node.func.attr == "join" and node.args):
        return ("join", _input_name(node.args[0]))
    return ("var", _input_name(node))


def _binding_name(module: _Module, node: ast.AST) -> str:
    """The variable, keyword or dict key that a string is directly given to."""
    parent = module.parents.get(node)
    while isinstance(parent, ast.Attribute) or (
        isinstance(parent, ast.Call) and _name_of(parent.func) in {"format", "dedent", "strip"}
    ):
        node, parent = parent, module.parents.get(parent)
    if isinstance(parent, ast.Assign):
        return _name_of(parent.targets[0])
    if isinstance(parent, ast.AnnAssign):
        return _name_of(parent.target)
    if isinstance(parent, ast.keyword):
        return parent.arg or ""
    if isinstance(parent, ast.Dict) and node in parent.values:
        key = parent.keys[parent.values.index(node)]  # type: ignore[arg-type]
        return str(key.value) if isinstance(key, ast.Constant) else ""
    return ""


def _names_in(node: ast.AST) -> set[str]:
    return {n.id for n in ast.walk(node) if isinstance(n, ast.Name)}


def _growing_inputs(module: _Module, call: ast.Call) -> list[str]:
    """Inputs of a model call that get longer on each pass of a loop around it.

    This is the chat-history pattern: each call sends everything so far, so the
    total grows with the square of the number of passes.
    """
    scope = module.scope(call)
    sent = set().union(*(_names_in(a) for a in [*call.args, *(k.value for k in call.keywords)]), set())
    local = [a for a in module.assigns if a.value is not None and module.scope(a) is scope]
    grew = True
    while grew:  # follow prompt = "..." + history back to history
        grew = False
        for assign in local:
            targets = assign.targets if isinstance(assign, ast.Assign) else [assign.target]
            value = assign.value.value if isinstance(assign.value, ast.Await) else assign.value
            if isinstance(value, ast.Call) and _is_model_call(value):
                continue
            if value is not None and any(isinstance(t, ast.Name) and t.id in sent for t in targets):
                new = _names_in(value) - sent
                sent |= new
                grew = grew or bool(new)
    found: list[str] = []
    for loop in module.ancestors(call):
        if loop is scope:
            break
        if not isinstance(loop, (ast.For, ast.AsyncFor, ast.While)):
            continue
        added: set[str] = set()
        reset: set[str] = set()
        for node in (n for statement in loop.body for n in ast.walk(statement)):
            if isinstance(node, ast.AugAssign) and isinstance(node.target, ast.Name):
                if isinstance(node.op, ast.Add) and not (
                    isinstance(node.value, ast.Constant) and not isinstance(node.value.value, str)
                ):
                    added.add(node.target.id)
            elif isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name):
                name = node.targets[0].id
                if isinstance(node.value, ast.BinOp) and name in _names_in(node.value):
                    added.add(name)
                elif name not in _names_in(node.value):
                    reset.add(name)
            elif (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
                  and node.func.attr in {"append", "extend", "insert"}
                  and isinstance(node.func.value, ast.Name)):
                added.add(node.func.value.id)
        found += sorted((added - reset) & sent)
    return list(dict.fromkeys(found))


def _find_uses(module: _Module, prompt: ast.AST) -> tuple[list[ast.Call], list[str]]:
    """Model calls that receive the prompt, and unknowns about how it is built."""
    names: set[tuple[ast.AST | None, str]] = set()
    unknowns: list[str] = []

    def carries(expression: ast.AST, scope: ast.AST | None) -> bool:
        for child in ast.walk(expression):
            if child is prompt:
                return True
            if isinstance(child, ast.Name) and ((scope, child.id) in names
                                                or (None, child.id) in names):
                return True
        return False

    changed = True
    while changed:
        changed = False
        for assign in module.assigns:
            if assign.value is None:
                continue
            value = assign.value.value if isinstance(assign.value, ast.Await) else assign.value
            if isinstance(value, ast.Call) and _is_model_call(value):
                continue  # the result is model output, not the prompt
            scope = module.scope(assign)
            if not carries(value, scope):
                continue
            targets = assign.targets if isinstance(assign, ast.Assign) else [assign.target]
            for target in targets:
                if isinstance(target, ast.Name) and (scope, target.id) not in names:
                    names.add((scope, target.id))
                    changed = True

    for node in module.nodes:
        if (isinstance(node, ast.AugAssign) and isinstance(node.target, ast.Name)
                and {(module.scope(node), node.target.id), (None, node.target.id)} & names):
            unknowns.append("prompt is extended after creation; that growth is not counted")
    calls = []
    for call in module.model_calls:
        scope = module.scope(call)
        arguments = [*call.args, *(k.value for k in call.keywords)]
        if any(carries(argument, scope) for argument in arguments):
            calls.append(call)
            parent = module.parents.get(call)
            if isinstance(parent, ast.Await):
                parent = module.parents.get(parent)
            if isinstance(parent, ast.Assign):
                outputs = {_name_of(t) for t in parent.targets}
                if any(isinstance(c, ast.Name) and c.id in outputs
                       for a in arguments for c in ast.walk(a)):
                    unknowns.append("model output feeds back into the input; its growth is unknown")
    return calls, unknowns


def _analyze_python(path: str, source: str) -> list[PromptReport]:
    tree = ast.parse(source, filename=path)
    module = _Module(tree)
    reports: list[PromptReport] = []
    consumed: set[ast.AST] = set()
    for node in module.nodes:  # breadth-first, so outer expressions come first
        if node in consumed or not isinstance(node, (ast.Constant, ast.JoinedStr, ast.BinOp)):
            continue
        if isinstance(module.parents.get(node), ast.Expr):
            continue  # docstring or bare string
        parts = _python_parts(node)
        if parts is None:
            continue
        text = "".join(p[1] for p in parts if p[0] == "text")
        binding = _binding_name(module, node)
        calls: list[ast.Call] = []
        unknowns: list[str] = []
        if module.model_calls and " " in text.strip():
            calls, unknowns = _find_uses(module, node)
        # Names such as "content" or "user" are common, so they need a model call nearby.
        named = (binding.isidentifier() and "prompt" in binding.lower()) or (
            bool(module.model_calls)
            and (binding.lower() in _PROMPT_KEYS or "template" in binding.lower()))
        is_format = (isinstance(module.parents.get(node), ast.Attribute)
                     and getattr(module.parents[node], "attr", "") == "format") or any(
            isinstance(n, ast.Attribute) and n.attr == "format"
            and _name_of(n.value) == binding and binding for n in module.nodes)
        if isinstance(node, ast.Constant):
            parts, template_unknowns = _parse_template(text, bool(is_format))
            unknowns += template_unknowns
        if not (named and " " in text.strip()) and not (calls and len(text.split()) >= 2):
            continue
        consumed.update(ast.walk(node))
        report = PromptReport(file=path, line=node.lineno,  # type: ignore[attr-defined]
                              location=binding or "string literal")
        report.unknowns.extend(unknowns)
        token_terms, used = _token_report(report, parts)
        # One symbol table per prompt: a call loop over a different collection
        # must not reuse a symbol that the template already uses.
        module.symbols = {c: "k" if len(used) == 1 else f"k_{c}" for c in used}
        call_terms: Terms = {}
        for call in calls:
            for mono, count in module.multiplier(call, report, frozenset()).items():
                _add(call_terms, mono, count)
        if not calls:
            call_terms = {(): 1}
            report.unknowns.append("no model call found that takes this prompt; one call assumed")
        else:
            report.evidence.append(f"{len(calls)} model call site(s) take this prompt")
        growing = list(dict.fromkeys(g for call in calls for g in _growing_inputs(module, call)))
        for name in growing:
            report.unknowns.append(
                f"'{name}' grows on each pass of the loop and is sent again every time, so total "
                "tokens can grow with the square of the loop count; the estimate does not include this")
        _finish(report, token_terms, call_terms)
        if growing:
            report.confidence = min(report.confidence, 0.5)
        reports.append(report)
    return sorted(reports, key=lambda r: r.line)


# ---------------------------------------------------------------- entry points

def _analyze_one(path: str, relative: str, scan: PromptScan) -> None:
    """Add one file's prompts to the scan. A bad file is recorded, never fatal."""
    extension = os.path.splitext(path)[1].lower()
    if extension != ".py" and extension not in TEMPLATE_EXTENSIONS:
        return
    try:
        if os.path.getsize(path) > _MAX_BYTES:
            return
        with open(path, encoding="utf-8-sig") as handle:
            source = handle.read()
        if extension == ".py":
            scan.prompts.extend(_analyze_python(path, source))
        else:
            scan.prompts.extend(_analyze_template_file(path, source, relative))
    except Exception as exc:  # noqa: BLE001 - one odd file must not stop the scan
        scan.errors.append({"file": path, "error": f"{type(exc).__name__}: {exc}"})


def scan_prompts(target: str) -> PromptScan:
    """Find and estimate every prompt in a file or directory tree."""
    scan = PromptScan()
    if os.path.isfile(target):
        # A file named directly is taken at its word, whatever it is called.
        _analyze_one(target, os.path.join("prompts", "prompt"), scan)
        return scan
    # The target's own name counts only when it is exactly a prompt folder, so
    # a project called "prompt-engineering" does not turn every document into one.
    own = os.path.basename(os.path.abspath(target))
    prefix = own if own.lower() in _PROMPT_DIRS else ""
    for root, dirs, files in os.walk(target):
        dirs[:] = sorted(d for d in dirs if d not in SKIP_DIRS
                         and not os.path.isfile(os.path.join(root, d, "pyvenv.cfg")))
        for name in sorted(files):
            path = os.path.join(root, name)
            _analyze_one(path, os.path.join(prefix, os.path.relpath(path, target)), scan)
    return scan


def analyze_prompts(target: str) -> list[PromptReport]:
    """The prompts only. Use scan_prompts() to see unreadable files as well."""
    return scan_prompts(target).prompts


def to_json(scan: PromptScan) -> str:
    return json.dumps(
        {"token_method": TOKEN_METHOD, "prompts": [r.as_dict() for r in scan.prompts],
         "errors": scan.errors}, indent=2
    )


def format_text(scan: PromptScan) -> str:
    lines = ["", "=" * 78, "  ASYMPTOTE - PROMPT COMPLEXITY REPORT", "=" * 78,
             f"Token counts are estimates: {TOKEN_METHOD.removeprefix('estimate: ')}."]
    for r in scan.prompts:
        flag = "~" if r.confidence < 0.6 else " "
        lines.append(f"\n{flag}{r.file}:{r.line} ({r.location})")
        lines.append(f"    variables   : {', '.join(r.variables) or '(none)'}")
        lines.append(f"    tokens {r.tokens} | calls {r.calls} | total {r.total_tokens} "
                     f"| confidence {r.confidence:.0%}")
        lines.extend(f"    why     : {j}" for j in r.justification)
        lines.extend(f"    evidence: {e}" for e in r.evidence)
        lines.extend(f"    unknown : {u}" for u in r.unknowns)
    lines.append("\n" + "-" * 78)
    lines.append(f"Found {len(scan.prompts)} prompt(s). '~' marks low-confidence estimates.")
    lines.extend(f"Could not read {e['file']}: {e['error']}" for e in scan.errors)
    lines.append("=" * 78)
    return "\n".join(lines)
