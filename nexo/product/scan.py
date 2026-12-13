"""Conservative SDK call detection from parsed source, without importing a project."""
from __future__ import annotations

import ast
from collections import defaultdict
from pathlib import PurePosixPath
import posixpath
import re
from unicodedata import normalize
import warnings as diagnostics

from tree_sitter import Language, Parser
import tree_sitter_typescript as typescript

LANG = {False: Language(typescript.language_typescript()), True: Language(typescript.language_tsx())}
PROVIDERS = {"openai": "openai", "@anthropic-ai/sdk": "anthropic", "anthropic": "anthropic"}
CLIENTS = {
    "openai.OpenAI", "openai.AsyncOpenAI", "openai.AzureOpenAI", "openai.AsyncAzureOpenAI",
    "anthropic.Anthropic", "anthropic.AsyncAnthropic",
}
ENDPOINTS = {
    "openai": {"chat.completions.create", "chat.completions.parse", "beta.chat.completions.parse",
               "ChatCompletion.create", "responses.create", "responses.parse", "responses.stream"},
    "anthropic": {"messages.create", "messages.parse", "messages.stream", "beta.messages.create"},
}
LABELS = ("envios", "pagos", "devoluciones", "cuenta")
MODEL = re.compile(r"(?:gpt-[0-9]|chatgpt-[0-9]|o[134]|claude-[a-z0-9])[a-z0-9.-]{0,56}")
SECRET = re.compile(r"(?:^|[^a-z])sk-|gh[pousr]_|github_pat_|AKIA|[A-Za-z0-9]{40,}", re.I)
MAX_CANDIDATES = 512
MODEL_SETTINGS = {"ANTHROPIC_MODEL": "anthropic", "OPENAI_MODEL": "openai"}


def _ts(node, assigned=""):
    """Lower relevant TS syntax to the Python visitor's small AST vocabulary."""
    if not node:
        return ast.Constant(None)
    kind = node.type
    field = node.child_by_field_name
    children = node.named_children
    def text(n):
        return n.text.decode() if n else ""

    if kind in {"identifier", "this", "shorthand_property_identifier", "type_identifier"}:
        return ast.Name(text(node), ast.Load())
    if kind in {"string", "template_string"}:
        parts = [text(c) for c in children if c.type == "string_fragment"]
        if len(parts) == len(children):
            return ast.Constant("".join(parts))
        return ast.Tuple([ast.Constant(p) for p in parts], ast.Load())
    if kind == "import_statement":
        source = text(field("source"))[1:-1]
        names = []
        for item in children[0].named_children:
            if item.type == "identifier":
                default = {"openai": "OpenAI", "@anthropic-ai/sdk": "Anthropic"}.get(source, "default")
                names.append(ast.alias(default, text(item)))
            elif item.type == "namespace_import":
                names.append(ast.alias("", text(item.named_children[-1])))
            elif item.type == "named_imports":
                for spec in item.named_children:
                    if spec.type == "import_specifier":
                        names.append(ast.alias(text(spec.child_by_field_name("name")),
                                               text(spec.child_by_field_name("alias")) or None))
        return ast.ImportFrom(source, names, 0)
    if kind in {"member_expression", "nested_type_identifier"}:
        return ast.Attribute(_ts(children[0]), text(children[-1]), ast.Load())
    if kind == "union_type":
        # A nullable SDK factory still declares the type of its non-null result.
        members = [c for c in children if text(c) not in {"null", "undefined"}]
        if len(members) == 1:
            return _ts(members[0])
    if kind in {"await_expression", "as_expression", "non_null_expression",
                "parenthesized_expression", "type_annotation", "satisfies_expression"} and children:
        return _ts(children[0])
    if kind in {"call_expression", "new_expression"}:
        args = field("arguments")
        target = _ts(field("function") or field("constructor"))
        params = [_ts(c) for c in args.named_children if c.type != "comment"] if args else []
        if isinstance(target, ast.Name) and target.id == "require" and params:
            module = getattr(params[0], "value", None)
            if module in PROVIDERS:
                return ast.Name({"openai": "openai.OpenAI", "anthropic": "anthropic.Anthropic"}[
                    PROVIDERS[module]], ast.Load())
        return ast.Call(target, params, [], lineno=node.start_point.row + 1)
    if kind == "object":
        keys, values = [], []
        for c in children:
            if c.type == "pair":
                keys.append(ast.Constant(text(c.child_by_field_name("key")).strip("'\"")))
                values.append(_ts(c.child_by_field_name("value")))
            elif c.type == "shorthand_property_identifier":
                keys.append(ast.Constant(text(c)))
                values.append(_ts(c))
            elif c.type == "spread_element":
                keys.append(None)
                values.append(_ts(c.named_children[0]))
        return ast.Dict(keys, values)
    if kind in {"variable_declarator", "assignment_expression"}:
        name, value = field("name") or field("left"), field("value") or field("right")
        obj = _ts(value, text(name))
        return obj if isinstance(obj, ast.FunctionDef) else ast.Assign([_ts(name)], obj)
    if kind in {"function_declaration", "arrow_function", "function_expression", "method_definition"}:
        params = field("parameters")
        args = [ast.arg(text(a.child_by_field_name("pattern")), _ts(a.child_by_field_name("type")))
                for a in (params.named_children if params else []) if a.type != "comment"]
        if field("parameter"):
            args.append(ast.arg(text(field("parameter"))))
        body = field("body")
        content = _ts(body)
        if body and body.type != "statement_block":
            content = ast.Return(content)
        return ast.FunctionDef(assigned or text(field("name")), ast.arguments([], args, None, [], [], None, []),
                               [content], [], _ts(field("return_type")))
    if kind == "return_statement" and children:
        return ast.Return(_ts(children[-1]))
    if kind == "class_declaration":
        return ast.ClassDef(text(field("name")), [], [], [_ts(field("body"))], [])
    return ast.Tuple([_ts(c) for c in children if c.type != "comment"], ast.Load())


def _path(node):
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        return f"{_path(node.value)}.{node.attr}"
    return ""


def _module(path):
    module = posixpath.splitext(path)[0].replace("/", ".")
    return module.removesuffix(".__init__").removesuffix(".index")


class _Index(ast.NodeVisitor):
    """Index static bindings and call sites, including relative imports across files."""

    def __init__(self, path):
        self.path = path
        self.scope = _module(path)
        self.symbols = {}
        self.calls = []
        self.functions = {}
        self.defaults = defaultdict(set)
        self.cls = ""

    def visit_Import(self, node):
        for a in node.names:
            name = a.asname or a.name.partition(".")[0]
            self.symbols[self.scope, name] = a.name if a.asname else name

    def visit_ImportFrom(self, node):
        module = node.module or ""
        if module.startswith(".") or node.level:
            base = posixpath.dirname(self.path)
            if node.level:
                module = "../" * (node.level - 1) + module.replace(".", "/")
            module = posixpath.normpath(posixpath.join(base, module))
            if module.endswith((".ts", ".tsx", ".js", ".py")):
                module = posixpath.splitext(module)[0]
            module = module.replace("/", ".")
        module = PROVIDERS.get(module, module)
        for a in node.names:
            self.symbols[self.scope, a.asname or a.name] = f"{module}.{a.name}" if a.name else module

    def visit_ClassDef(self, node):
        prev, cls = self.scope, self.cls
        self.scope = self.cls = f"{prev}.{node.name}"
        self.generic_visit(node)
        self.scope, self.cls = prev, cls

    def visit_FunctionDef(self, node):
        prev = self.scope
        self.scope = f"{prev}.{node.name}"
        self.symbols[prev, node.name] = self.scope
        self.functions[self.scope] = [a.arg for a in node.args.posonlyargs + node.args.args]
        for arg in node.args.args + node.args.posonlyargs + node.args.kwonlyargs:
            annotation = arg.annotation
            if isinstance(annotation, ast.Constant) and isinstance(annotation.value, str):
                annotation = ast.Name(annotation.value, ast.Load())
            self.symbols[self.scope, arg.arg] = ast.Call(annotation, [], []) if _path(annotation) else None
        for child in node.body:
            self.visit(child)
        # Multiple returns from a cached factory can hide the constructor.
        # Treat its declared SDK type like a typed parameter, never a union of clients.
        if not self.path.endswith(".py") and _path(node.returns) and self.symbols.get((self.scope, "return")) is None:
            self.symbols[self.scope, "return"] = ast.Call(node.returns, [], [])
        self.scope = prev

    visit_AsyncFunctionDef = visit_FunctionDef

    def visit_Return(self, node):
        key = self.scope, "return"
        self.symbols[key] = node.value if key not in self.symbols else None
        self.generic_visit(node)

    def visit_Assign(self, node):
        for target in node.targets:
            name = _path(target)
            if name:
                owner = self.cls if self.cls and name.startswith(("self.", "this.")) else self.scope
                # Multiple assignments need control-flow analysis. Be conservative.
                key = owner, name
                self.symbols[key] = None if key in self.symbols else node.value
        self.generic_visit(node)

    def visit_AnnAssign(self, node):
        self.visit_Assign(ast.Assign([node.target], node.value))

    def visit_Call(self, node):
        self.calls.append((self.scope, node))
        self.generic_visit(node)

    def visit_Dict(self, node):
        # Only an explicit provider setting with a literal schema default is
        # useful as context. The effective value can still be overridden.
        for key, value in zip(node.keys, node.values):
            provider = MODEL_SETTINGS.get(getattr(key, "value", None))
            if not provider:
                continue
            if (isinstance(value, ast.Call) and isinstance(value.func, ast.Attribute)
                    and value.func.attr == "preprocess" and len(value.args) == 2):
                value = value.args[1]
            default = None
            if (isinstance(value, ast.Call) and isinstance(value.func, ast.Attribute)
                    and value.func.attr == "default" and len(value.args) == 1
                    and isinstance(value.args[0], ast.Constant)):
                model = value.args[0].value
                if (isinstance(model, str) and MODEL.fullmatch(model) and not SECRET.search(model)
                        and model.startswith("claude-") == (provider == "anthropic")):
                    default = model
            self.defaults[provider].add(default)
        self.generic_visit(node)


class _Resolver:
    def __init__(self, indexes):
        self.bind = {k: v for idx in indexes for k, v in idx.symbols.items()}
        self.functions = {k: v for idx in indexes for k, v in idx.functions.items()}
        self.callers = defaultdict(set)
        self.defaults = defaultdict(set)
        for idx in indexes:
            for provider, values in idx.defaults.items():
                self.defaults[provider].update(values)

    def lookup(self, node, scope):
        key = _path(node)
        while scope and key:
            if (scope, key) in self.bind:
                return self.bind[scope, key], scope
            scope = scope.rpartition(".")[0]
        return node, scope

    def symbol(self, node, scope, depth=0):
        if depth > 16:
            return ""
        value, owner = self.lookup(node, scope)
        if isinstance(value, str):
            module, _, name = value.rpartition(".")
            if (module, name) in self.bind and value not in self.functions:
                return self.symbol(ast.Name(name, ast.Load()), module, depth+1)
            return value
        if value is not node:
            return self.symbol(value, owner, depth+1)
        if isinstance(node, ast.Attribute):
            root = self.symbol(node.value, scope, depth+1)
            if (root, node.attr) in self.bind:
                return self.symbol(ast.Name(node.attr, ast.Load()), root, depth+1)
            return root + "." + node.attr
        if isinstance(node, ast.Call):
            target = self.symbol(node.func, scope, depth+1)
            if target in CLIENTS:
                return target.partition(".")[0]
            if target in self.functions:
                return self.symbol(self.bind.get((target, "return")), target, depth+1)
        if isinstance(node, ast.Name) and node.id in CLIENTS:
            return node.id
        return ""

    def resolve(self, node, scope):
        for _ in range(12):
            value, owner = self.lookup(node, scope)
            if value is node:
                break
            if isinstance(value, str):
                owner, _, attr = value.rpartition(".")
                value = ast.Name(attr, ast.Load())
            node, scope = value, owner
        return node, scope

    def literals(self, nodes, scope):
        seen, words = set(), []
        todo = [(n, scope) for n in nodes]
        while todo and len(seen) < 384:
            n, owner = self.resolve(*todo.pop())
            if not isinstance(n, ast.AST) or id(n) in seen:
                continue
            seen.add(id(n))
            if isinstance(n, ast.Constant) and isinstance(n.value, str):
                words.append(n.value[:2048])
            elif isinstance(n, (ast.Dict, ast.List, ast.Tuple, ast.Set, ast.JoinedStr)):
                todo += [(c, owner) for c in ast.iter_child_nodes(n)]
        return normalize("NFKD", " ".join(words).lower()).encode("ascii", "ignore").decode()

    def wrappers(self, scope):
        stack, seen = [scope], set()
        while stack and len(seen) < 8:
            name = stack.pop(0)
            if name in self.functions and name not in seen:
                seen.add(name)
                stack.extend(sorted(self.callers[name])[:8])
                short = name.rpartition(".")[2]
                if re.fullmatch(r"[\w$]{1,56}", short) and not SECRET.search(short):
                    yield short

    def describe(self, path, scope, node, provider, endpoint):
        args = {}

        def merge(option):
            obj, _ = self.resolve(option, scope)
            if not isinstance(obj, ast.Dict):
                args.clear()
                return
            for k, v in zip(obj.keys, obj.values):
                if isinstance(k, ast.Constant):
                    args[k.value] = v
                elif not k:
                    args.clear()

        if node.args:
            merge(node.args[0])
        for kw in node.keywords:
            if kw.arg:
                args[kw.arg] = kw.value
            else:
                merge(kw.value)
        model, _ = self.resolve(args.get("model"), scope)
        model = getattr(model, "value", None)
        if not isinstance(model, str) or not MODEL.fullmatch(model) or SECRET.search(model):
            model = None
        wrappers = list(self.wrappers(scope))
        prompt = self.literals([args.get(k) for k in ("messages", "instructions", "input",
                               "system", "response_format", "text", "output_config")], scope)
        classification = re.search(r"clasific|classif|etiqueta|categor[iy]|enum", prompt + " " +
                                   " ".join(wrappers).lower())
        support = classification and all(re.search(rf"\b{key}\b", prompt) for key in LABELS)
        task = "support_classification" if support else "classification" if classification else "other"
        structured = any(k in args for k in ("response_format", "text_format", "output_config"))
        contract = (" | ".join(LABELS) if support else "Label needs review" if classification
                    else "Structured output" if structured else "Output needs review")
        evidence = f"{provider}.{endpoint}"
        if support:
            evidence += " · The prompt specifies four support labels"
        if not model:
            evidence += " · Check the dynamic or unrecognized model"
        result = dict(path=path, line=node.lineno, provider=provider, model=model, task=task,
                      contract=contract, evidence=evidence, wrappers=wrappers, dynamic=not model,
                      confidence="low" if not model else "high" if support else "medium")
        defaults = self.defaults[provider]
        if not model and len(defaults) == 1 and None not in defaults:
            result["configured_default"] = next(iter(defaults))
        return result

    def link_wrappers(self, indexes):
        # An untyped parameter is an SDK client only if all observed calls agree.
        passed = defaultdict(set)
        for idx in indexes:
            for scope, node in idx.calls:
                target = self.symbol(node.func, scope)
                if target in self.functions:
                    self.callers[target].add(scope)
                    params = self.functions[target]
                    values = dict(zip(params, node.args))
                    values.update((kw.arg, kw.value) for kw in node.keywords)
                    for param in params[:32]:
                        if self.bind.get((target, param)) is None:
                            passed[target, param].add(self.symbol(values.get(param), scope))
        for key, values in passed.items():
            if len(values) == 1 and next(iter(values)) in ENDPOINTS:
                self.bind[key] = next(iter(values))

    def candidates(self, indexes):
        self.link_wrappers(indexes)
        for idx in indexes:
            for scope, node in idx.calls:
                target = self.symbol(node.func, scope)
                provider, _, endpoint = target.partition(".")
                if endpoint in ENDPOINTS.get(provider, ()):
                    yield self.describe(idx.path, scope, node, provider, endpoint)


def scan_files(files: dict[str, str], *, warnings: list[str] | None = None) -> list[dict]:
    """Return redacted metadata. Unknown types and syntax errors never execute a fallback."""
    # Python and TypeScript commonly share basenames, but never bindings.
    groups = defaultdict(list)
    for path, code in files.items():
        if SECRET.search(path):
            continue
        extension = PurePosixPath(path).suffix
        try:
            if extension == ".py":
                with diagnostics.catch_warnings():
                    diagnostics.simplefilter("ignore")
                    tree = ast.parse(code)
            elif extension in {".ts", ".tsx", ".cts", ".mts"}:
                root = Parser(LANG[extension == ".tsx"]).parse(code.encode()).root_node
                if root.has_error:
                    raise SyntaxError
                tree = _ts(root)
            else:
                continue
            idx = _Index(path)
            idx.visit(tree)
            groups[extension == ".py"].append(idx)
        except (SyntaxError, ValueError, RecursionError):
            if warnings is not None:
                warnings.append("Skipped a file with invalid or deeply nested syntax.")
    calls = []
    for indexes in groups.values():
        for call in _Resolver(indexes).candidates(indexes):
            if len(calls) >= MAX_CANDIDATES:
                if warnings is not None:
                    warnings.append(f"Showing the first {MAX_CANDIDATES:,} calls.")
                return calls
            calls.append(call)
    return calls
