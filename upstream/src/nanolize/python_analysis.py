# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Static Python facts. These are review signals, not proof of dead code or equivalence."""

from __future__ import annotations

import ast
import hashlib


class _BodyFacts(ast.NodeVisitor):
    def __init__(self):
        self.branches = 0
        self.nesting = 0
        self.max_nesting = 0
        self.generator = False

    def visit_FunctionDef(self, node):
        pass  # A nested function has its own complexity, not its parent's.

    visit_AsyncFunctionDef = visit_FunctionDef
    visit_ClassDef = visit_FunctionDef
    visit_Lambda = visit_FunctionDef

    def generic_visit(self, node):
        if isinstance(node, (ast.Yield, ast.YieldFrom)):
            self.generator = True
        nested = isinstance(
            node,
            (ast.If, ast.For, ast.AsyncFor, ast.While, ast.Try, ast.With, ast.AsyncWith, ast.Match),
        )
        if isinstance(
            node, (ast.If, ast.For, ast.AsyncFor, ast.While, ast.IfExp, ast.ExceptHandler)
        ):
            self.branches += 1
        elif isinstance(node, ast.BoolOp):
            self.branches += len(node.values) - 1
        elif isinstance(node, ast.Match):
            self.branches += len(node.cases)
        elif isinstance(node, ast.comprehension):
            self.branches += 1 + len(node.ifs)
        if nested:
            self.nesting += 1
            self.max_nesting = max(self.max_nesting, self.nesting)
        super().generic_visit(node)
        if nested:
            self.nesting -= 1


def _body(node):
    statements = node.body
    if (
        statements
        and isinstance(statements[0], ast.Expr)
        and isinstance(statements[0].value, ast.Constant)
        and isinstance(statements[0].value.value, str)
    ):
        return statements[1:]
    return statements


def analyze_python(text: str, filename: str) -> dict:
    tree = ast.parse(text, filename=filename)
    functions, contracts, imports = [], {}, []
    symbols, registrations = [], []
    explicit_exports = None
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(
            isinstance(t, ast.Name) and t.id == "__all__" for t in node.targets
        ):
            try:
                value = ast.literal_eval(node.value)
                if isinstance(value, (list, tuple)) and all(isinstance(x, str) for x in value):
                    explicit_exports = set(value)
            except (ValueError, TypeError):
                pass

    def exposed(name):
        return (
            name in explicit_exports if explicit_exports is not None else not name.startswith("_")
        )

    def signature(node, generator):
        args = ast.dump(node.args, include_attributes=False)
        returns = ast.dump(node.returns, include_attributes=False) if node.returns else ""
        decorators = ",".join(ast.dump(d, include_attributes=False) for d in node.decorator_list)
        kind = "async" if isinstance(node, ast.AsyncFunctionDef) else "sync"
        # Preserve generator/lazy behavior in the review surface as well.
        return f"{kind}|{args}|{returns}|{decorators}|generator={generator}"

    def statement_children(node):
        for child in ast.iter_child_nodes(node):
            if isinstance(child, ast.stmt):
                yield child
            elif isinstance(child, (ast.ExceptHandler, ast.match_case)):
                yield from statement_children(child)

    def visit_scope(nodes, prefix="", public_parent=True):
        for node in nodes:
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                name = prefix + node.name
                symbols.append({"name": name, "kind": "function", "line": node.lineno,
                                "end_line": node.end_lineno,
                                "description": (ast.get_docstring(node) or "")[:2000]})
                body = _body(node)
                facts = _BodyFacts()
                for statement in body:
                    facts.visit(statement)
                normalized = ast.dump(
                    ast.Module(body=body, type_ignores=[]), include_attributes=False
                )
                functions.append(
                    {
                        "name": name,
                        "line": node.lineno,
                        "end_line": node.end_lineno,
                        "lines": node.end_lineno - node.lineno + 1,
                        "branches": facts.branches,
                        "nesting": facts.max_nesting,
                        "body_hash": hashlib.sha256(normalized.encode()).hexdigest(),
                        "body_statements": len(body),
                        "body_nodes": sum(1 for statement in body for _ in ast.walk(statement)),
                    }
                )
                is_public = public_parent and (
                    exposed(node.name)
                    if not prefix
                    else (not node.name.startswith("_") or node.name.startswith("__"))
                )
                if is_public:
                    contracts[name] = signature(node, facts.generator)
                # Analyze nested definitions separately, without exposing them.
                visit_scope(body, prefix=name + ".<locals>.", public_parent=False)
            elif isinstance(node, ast.ClassDef):
                name = prefix + node.name
                symbols.append({"name": name, "kind": "class", "line": node.lineno,
                                "end_line": node.end_lineno,
                                "description": (ast.get_docstring(node) or "")[:2000]})
                is_public = public_parent and (
                    exposed(node.name) if not prefix else not node.name.startswith("_")
                )
                if is_public:
                    contracts[name] = (
                        "class|"
                        + ",".join(
                            ast.dump(n, include_attributes=False)
                            for n in node.bases + node.decorator_list
                        )
                        + str(
                            [
                                (k.arg, ast.dump(k.value, include_attributes=False))
                                for k in node.keywords
                            ]
                        )
                    )
                    # Class annotations include dataclass constructor fields.
                    for statement in node.body:
                        if (
                            isinstance(statement, ast.AnnAssign)
                            and isinstance(statement.target, ast.Name)
                            and not statement.target.id.startswith("_")
                        ):
                            contracts[name + "." + statement.target.id] = ast.dump(
                                statement, include_attributes=False
                            )
                visit_scope(node.body, name + ".", is_public)
            else:
                # Definitions under conditional imports/feature switches matter.
                children = list(statement_children(node))
                visit_scope(children, prefix, public_parent)

    visit_scope(tree.body)
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imports.extend({"module": a.name, "level": 0, "line": node.lineno}
                           for a in node.names)
        elif isinstance(node, ast.ImportFrom):
            imports.append(
                {
                    "module": node.module or "",
                    "level": node.level,
                    "names": [a.name for a in node.names],
                    "line": node.lineno,
                }
            )
        elif isinstance(node, ast.Call):
            function = node.func
            if isinstance(function, ast.Attribute) and function.attr in {"register", "register_module"}:
                registrations.append({"line": node.lineno, "registry": ast.unparse(function.value),
                                      "expression": ast.unparse(node)[:1000]})
    return {
        "functions": functions,
        "contracts": contracts,
        "imports": imports,
        "symbols": symbols,
        "registrations": registrations,
        "has_main_guard": any(
            isinstance(node, ast.If) and isinstance(node.test, ast.Compare)
            and isinstance(node.test.left, ast.Name) and node.test.left.id == "__name__"
            and any(isinstance(operator, ast.Eq) for operator in node.test.ops)
            and any(isinstance(value, ast.Constant) and value.value == "__main__"
                    for value in node.test.comparators)
            for node in tree.body
        ),
        "dynamic_surface": any(
            isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)) and n.name == "__getattr__"
            for n in tree.body
        ),
    }
