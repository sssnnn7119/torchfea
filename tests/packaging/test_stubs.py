"""Keep public Python names and completion signatures aligned without loading LibTorch."""

import ast
import unittest
from pathlib import Path

PACKAGE = Path(__file__).resolve().parents[2] / "python" / "torchfea"


def parse(path):
    return ast.parse(path.read_text(encoding="utf-8"))


def functions(node):
    return {
        f.name: f
        for f in node.body
        if isinstance(f, ast.FunctionDef) and not f.name.startswith("_")
    }


def arguments(function):
    args = function.args
    return (
        [a.arg for a in args.args],
        [a.arg for a in args.kwonlyargs],
        len(args.defaults),
    )


class StubTest(unittest.TestCase):
    def check_functions(self, src, stub):
        signatures = functions(stub)
        for name, method in functions(src).items():
            with self.subTest(method=name):
                self.assertIn(name, signatures)
                self.assertEqual(arguments(method), arguments(signatures[name]))
                self.assertIsNotNone(signatures[name].returns)

    def test_public_modules(self):
        for file in PACKAGE.rglob("*.py"):
            if file.name.startswith("_"):
                continue
            with self.subTest(module=file.relative_to(PACKAGE)):
                src, stub = parse(file), parse(file.with_suffix(".pyi"))
                self.check_functions(src, stub)
                classes = {c.name: c for c in stub.body if isinstance(c, ast.ClassDef)}
                for cls in src.body:
                    if isinstance(cls, ast.ClassDef) and not cls.name.startswith("_"):
                        with self.subTest(model=cls.name):
                            self.assertIn(cls.name, classes)
                            self.check_functions(cls, classes[cls.name])

    def test_reexports(self):
        def exports(file):
            return {
                (s.module, n.name, n.asname)
                for s in parse(file).body
                if isinstance(s, ast.ImportFrom)
                for n in s.names
            }

        self.assertEqual(
            exports(PACKAGE / "__init__.py"), exports(PACKAGE / "__init__.pyi")
        )
        self.assertTrue((PACKAGE / "py.typed").is_file())


if __name__ == "__main__":
    unittest.main()
