"""Check Python documentation contracts outside Ruff's public API rules."""

from __future__ import annotations

import ast
import importlib.util
import re
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

from exp.tests.repo_layout_test import REPO_ROOT, _tracked_files

_FUNCTIONS = (ast.FunctionDef, ast.AsyncFunctionDef)
_MODELS = {"pydantic.BaseModel", "pydantic.main.BaseModel", "pydantic.RootModel"}
_DATACLASSES = {"dataclasses.dataclass", "pydantic.dataclasses.dataclass"}
_OVERLOADS = {"typing.overload", "typing_extensions.overload"}


@dataclass(frozen=True)
class _Declaration:
    """Facts needed after the import and inheritance graph is available.

    Attributes:
        location: Source path and first line of the class.
        name: Module-qualified class name.
        bases: Qualified names of direct base classes.
        dataclass: Whether a dataclass decorator declares fields here.
        fields: Annotated instance fields declared in this class body.
        documented: Names with descriptions in the class Attributes section.
        literals: Lines of standalone strings following the class docstring.
    """

    location: str
    name: str
    bases: set[str]
    dataclass: bool
    fields: set[str]
    documented: set[str]
    literals: tuple[int, ...]


def _imports(tree: ast.Module, package: str) -> dict[str, str]:
    """Resolve local import names without importing the modules being inspected.

    Args:
        tree: Parsed source file.
        package: Import context for relative imports.

    Returns:
        Module-level names paired with their absolute import targets.
    """
    result: dict[str, str] = {}
    for node in tree.body:
        if isinstance(node, ast.Import):
            for item in node.names:
                root = item.name.partition(".")[0]
                result[item.asname or root] = item.name if item.asname else root
        elif isinstance(node, ast.ImportFrom):
            target = "." * node.level + (node.module or "")
            if node.level:
                target = importlib.util.resolve_name(target, package)
            for item in node.names:
                result[item.asname or item.name] = f"{target}.{item.name}"
    return result


def _reference(expr: ast.expr, imports: dict[str, str], module: str) -> str:
    """Resolve the named object behind a decorator, type annotation or parameterized base.

    Args:
        expr: Expression naming the symbol.
        imports: Local names introduced by imports.
        module: Namespace for definitions in this file.

    Returns:
        Qualified Python name, or an empty string for a dynamic expression.
    """
    if isinstance(expr, ast.Call):
        return _reference(expr.func, imports, module)
    if isinstance(expr, ast.Subscript):
        return _reference(expr.value, imports, module)
    if isinstance(expr, ast.Attribute):
        return f"{_reference(expr.value, imports, module)}.{expr.attr}"
    if isinstance(expr, ast.Name):
        return imports.get(expr.id, f"{module}.{expr.id}")
    return ""


def _documented_fields(doc: str) -> set[str]:
    """Read named entries with nonempty descriptions from a Google Attributes section.

    Args:
        doc: Class docstring with its common indentation removed.

    Returns:
        Field names documented on the header line or its indented continuation.
    """
    section = re.search(r"^Attributes:[ \t]*\n((?:[ \t].*\n?|\n)*)", doc, re.MULTILINE)
    if not section:
        return set()
    return set(
        re.findall(
            r"^    (\w+)(?: \([^\n]+\))?:[ \t]*(?:\S|\n        [ \t]*\S)",
            section[1],
            re.MULTILINE,
        )
    )


def _model_violations(classes: list[_Declaration], aliases: dict[str, str]) -> list[str]:
    """Check declared fields across model subclasses and package re-exports.

    Args:
        classes: Class declarations from every file, in any order.
        aliases: Module-qualified names bound by imports.

    Returns:
        Diagnostics for incomplete field descriptions and inline strings.
    """
    models = _MODELS.copy()
    while True:
        inherited = {cls.name for cls in classes if cls.bases & models}
        exported = {name for name, target in aliases.items() if target in models}
        new = (inherited | exported) - models
        if not new:
            break
        models.update(new)

    issues: list[str] = []
    for cls in classes:
        if cls.dataclass:
            fields = cls.fields
        elif cls.bases & models:
            fields = {
                key for key in cls.fields if not key.startswith("_") and key != "model_config"
            }
        else:
            continue
        missing = sorted(fields - cls.documented)
        if missing:
            issues.append(f"{cls.location} document {', '.join(missing)} in Attributes:")
        if cls.literals:
            issues.append(
                f"{cls.location} move standalone strings at {cls.literals} to Attributes:"
            )
    return issues


def _violations(sources: Iterable[tuple[Path, str]]) -> list[str]:
    """Inspect tracked files statically, retaining only class and import metadata.

    Args:
        sources: Repository-relative paths paired with their Python source.

    Returns:
        File and line diagnostics for the missing documentation.
    """
    issues: list[str] = []
    classes: list[_Declaration] = []
    aliases: dict[str, str] = {}
    for path, source in sources:
        package = ".".join(path.parent.parts)
        module = package if path.stem == "__init__" else ".".join(path.with_suffix("").parts)
        tree = ast.parse(source, filename=str(path))
        imports = _imports(tree, package)
        aliases.update({f"{module}.{name}": ref for name, ref in imports.items()})
        if not (ast.get_docstring(tree) or "").strip():
            issues.append(f"{path}:1 add a module docstring")
        for node in ast.walk(tree):
            if not isinstance(node, (ast.ClassDef, *_FUNCTIONS)):
                continue
            decorators = {_reference(d, imports, module) for d in node.decorator_list}
            if isinstance(node, _FUNCTIONS) and (path.suffix == ".pyi" or decorators & _OVERLOADS):
                continue
            location = f"{path}:{node.lineno} {node.name}"
            doc = ast.get_docstring(node) or ""
            if not doc.strip():
                issues.append(f"{location} needs a docstring")
            if not isinstance(node, ast.ClassDef) or path.suffix == ".pyi":
                continue
            fields: set[str] = set()
            literals: list[int] = []
            for stmt in node.body[1 if ast.get_docstring(node) is not None else 0 :]:
                if isinstance(stmt, ast.AnnAssign) and isinstance(stmt.target, ast.Name):
                    annotation = _reference(stmt.annotation, imports, module)
                    if annotation not in {
                        "typing.ClassVar",
                        "typing_extensions.ClassVar",
                        "dataclasses.InitVar",
                        "dataclasses.KW_ONLY",
                    }:
                        fields.add(stmt.target.id)
                if (
                    isinstance(stmt, ast.Expr)
                    and isinstance(stmt.value, ast.Constant)
                    and isinstance(stmt.value.value, str)
                ):
                    literals.append(stmt.lineno)
            classes.append(
                _Declaration(
                    location,
                    f"{module}.{node.name}",
                    {_reference(b, imports, module) for b in node.bases},
                    bool(decorators & _DATACLASSES),
                    fields,
                    _documented_fields(doc),
                    tuple(literals),
                )
            )
    return issues + _model_violations(classes, aliases)


def test_python_docstrings_cover_private_definitions_and_model_fields() -> None:
    """Require local documentation in production code, test suites and bundled scripts."""
    issues = _violations(
        (Path(name), (REPO_ROOT / name).read_text(encoding="utf-8"))
        for name in _tracked_files()
        if name.endswith((".py", ".pyi"))
    )
    assert not issues, "\n".join(issues)


def test_nested_helpers_and_private_classes_require_docstrings() -> None:
    """Detect local and asynchronous definitions even in a private test class."""
    source = """
class _Fixture:
    async def _prepare(self):
        def nested():
            pass
"""
    issues = _violations([(Path("sample_test.py"), source)])
    assert len(issues) == 4
    for expected in ("module docstring", "_Fixture", "_prepare", "nested"):
        assert any(expected in issue for issue in issues)


def test_field_documentation_follows_model_inheritance_and_aliases() -> None:
    """Recognize a re-exported Pydantic base, overrides and undocumented fields."""
    sources = [
        (
            Path("demo/child.py"),
            '''
"""Example."""
from demo import Parent as Base
class Child(Base):
    """Child record.

    Attributes:
        empty:
        documented:
            Kept as a separate line.
    """
    inherited: str
    empty: int
    documented: int
    _private: str
    """This standalone note is invalid."""
''',
        ),
        (Path("demo/__init__.py"), '"""Public models."""\nfrom .base import Parent'),
        (
            Path("demo/base.py"),
            '''
"""Base."""
import pydantic as pd
class Parent(pd.BaseModel):
    """Parent record.

    Attributes:
        inherited: Name inherited by child records.
    """
    inherited: str
''',
        ),
    ]
    issues = _violations(sources)
    assert len(issues) == 2
    assert "empty, inherited" in issues[0]
    assert "standalone strings" in issues[1]


def test_dataclass_fields_exclude_class_and_initialization_only_annotations() -> None:
    """Class variables and constructor-only parameters do not become stored fields."""
    source = '''
"""Example."""
from dataclasses import dataclass as record, InitVar
from typing import ClassVar
@record(frozen=True)
class Limits:
    """Example limits."""
    shared: ClassVar[int]
    parameter: InitVar[str]
    amount: int
'''
    issues = _violations([(Path("demo.py"), source)])
    assert len(issues) == 1
    assert "document amount in Attributes:" in issues[0]


def test_signatures_defer_to_the_callable_implementation() -> None:
    """Skip overload signatures and stub callables while checking real implementations."""
    source = '''
"""Overloads."""
from typing import overload as variant
@variant
def render(value: int) -> str: ...
@variant
def render(value: str) -> str: ...
def render(value):
    return str(value)
'''
    issues = _violations([(Path("example.py"), source), (Path("example.pyi"), source)])
    assert issues == ["example.py:8 render needs a docstring"]
