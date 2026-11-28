# Copyright (c) 2026 Avunu LLC. MIT License, see LICENSE.

"""The package stays framework-free, and only client.py talks to LlamaCloud."""

import ast
import unittest
from pathlib import Path

import llamaindex_edi

PACKAGE = Path(llamaindex_edi.__file__).parent
FRAMEWORKS = {"frappe", "odoo", "erpnext"}


def _imported(path: Path) -> set[str]:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    names: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            names |= {alias.name.split(".")[0] for alias in node.names}
        elif isinstance(node, ast.ImportFrom) and not node.level:
            names.add((node.module or "").split(".")[0])
    return names


class TestPackage(unittest.TestCase):
    def test_no_module_imports_a_framework(self):
        for path in sorted(PACKAGE.glob("*.py")):
            with self.subTest(module=path.name):
                self.assertFalse(_imported(path) & FRAMEWORKS)

    def test_only_the_client_imports_llama_cloud(self):
        importers = {path.name for path in PACKAGE.glob("*.py") if "llama_cloud" in _imported(path)}
        self.assertEqual(importers, {"client.py"})
