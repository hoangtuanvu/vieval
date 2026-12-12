"""The promise to an air-gapped team: the evaluation side needs Python and nothing else.

Every module imports only the standard library at module level. Third-party imports may appear
inside functions of vieval/bench/ alone: they download public sets on the connected side.
"""

import ast
import sys
from pathlib import Path

PKG = Path(__file__).resolve().parents[1] / "vieval"


def top_level_imports(tree):
    for node in tree.body:
        if isinstance(node, ast.Import):
            yield from (a.name.split(".")[0] for a in node.names)
        elif isinstance(node, ast.ImportFrom) and node.level == 0:
            yield node.module.split(".")[0]


def nested_imports(tree):
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            for sub in ast.walk(node):
                if isinstance(sub, ast.Import):
                    yield from (a.name.split(".")[0] for a in sub.names)
                elif isinstance(sub, ast.ImportFrom) and sub.level == 0:
                    yield sub.module.split(".")[0]


def test_every_module_imports_only_the_standard_library_at_load_time():
    stdlib = set(sys.stdlib_module_names)
    offenders = {}
    for path in PKG.rglob("*.py"):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        bad = sorted(set(top_level_imports(tree)) - stdlib - {"vieval"})
        if bad:
            offenders[str(path.relative_to(PKG))] = bad
    assert offenders == {}


def test_third_party_imports_live_only_in_the_connected_side_preparers():
    stdlib = set(sys.stdlib_module_names)
    for path in PKG.rglob("*.py"):
        if "bench" in path.relative_to(PKG).parts:
            continue
        tree = ast.parse(path.read_text(encoding="utf-8"))
        assert set(nested_imports(tree)) - stdlib - {"vieval"} == set(), path.name
