"""Dependency rule: each layer imports only itself and layers inside it; ``domain`` is numpy-only."""

import ast
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1] / "cxe"
ALLOWED = {
    "domain": {"domain"},
    "indices": {"domain", "indices"},
    "application": {"domain", "application"},
    "adapters": {"domain", "application", "indices", "adapters"},
    "interfaces": {"domain", "application", "indices", "adapters", "interfaces"},
}
THIRD_PARTY = {
    "domain": {"numpy"},
    "indices": {"numpy", "numba"},
    "application": {"numpy"},
}
STDLIB = set(sys.stdlib_module_names)


def _imports(path: Path) -> set[str]:
    names: set[str] = set()
    for node in ast.walk(ast.parse(path.read_text())):
        if isinstance(node, ast.Import):
            names.update(a.name for a in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
            names.add(node.module)
    return names


@pytest.mark.parametrize("layer", sorted(ALLOWED))
def test_layer_imports(layer):
    files = list((ROOT / layer).rglob("*.py"))
    assert files, f"layer {layer} has no module"
    for path in files:
        for name in _imports(path):
            parts = name.split(".")
            if parts[0] == "cxe":
                assert len(parts) > 1, f"{path} imports the cxe package root"
                assert parts[1] in ALLOWED[layer], f"{path} imports {name}"
            elif layer in THIRD_PARTY:
                assert parts[0] in STDLIB | THIRD_PARTY[layer], f"{path} imports {name}"


def test_every_module_has_a_docstring():
    for path in ROOT.rglob("*.py"):
        assert ast.get_docstring(ast.parse(path.read_text())), f"{path} has no module docstring"
