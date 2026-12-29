"""Direct AST checks for production package dependency direction."""

from __future__ import annotations

import ast
import importlib.util
from collections.abc import Iterable
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
EXP_DIR = REPO_ROOT / "exp"
FORBIDDEN_IMPORTS = {
    "common": frozenset({"runtime", "build", "eval", "cli"}),
    "runtime": frozenset({"build", "eval", "cli"}),
    "build": frozenset({"eval", "cli"}),
    "eval": frozenset({"build", "cli"}),
}
PACKAGE_ORDER = {"common": 0, "runtime": 1, "build": 2, "eval": 2, "cli": 3}

# Types may flow through successive handoffs. Reading or executing an older
# stage directly would couple the consumer to the producer's storage and policy.
_INPUT_TYPES = {
    "analyze": "prepare.evidence_records",
    "ground": "analyze.contracts",
    "sample": "ground.contracts",
    "export": "sample.contracts",
}
_INPUT_READERS = {
    "analyze": "prepare.service.load_prepared_evidence",
    "ground": "analyze.artifacts.load_analysis",
    "sample": "ground.service.load_grounding",
    "export": "sample.service.load_suite",
}
# The record types in these helpers are imported by the contract modules,
# including indirectly through replay types and package initializers.
_BUILD_TYPE_OWNERS = {
    "prepare.evidence_records",
    "prepare.leakage",
    "prepare.replay",
    "prepare.redaction",
    "analyze.representatives",
    "analyze.tagging.questions",
    "sample.rubrics",
    "sample.replay",
}
# These operations bind individual records or transfer snapshots. Scope the
# exceptions to named symbols in their actual consumers, never an entire stage.
_BUILD_HELPERS = {
    "analyze.bundle": {
        "prepare.bundle.PrepareBundle",
        "prepare.bundle.preflight_manifests",
        "prepare.bundle.prepare_snapshot",
        "prepare.bundle.restore_prepare_snapshot",
        "prepare.bundle.verify_manifest",
    },
    "analyze.representatives": {
        "prepare.leakage.LeakageGroup",
        "prepare.leakage.Prompt",
        "prepare.leakage.form_leakage_groups",
        "prepare.replay.ReplayCorpus",
        "prepare.replay.ReplayMessage",
    },
    "sample.replay": {
        "analyze.representatives.SelectedPrompt",
        "analyze.representatives.assign_partitions",
        "prepare.leakage.form_leakage_groups",
        "prepare.replay.ReplayCorpus",
    },
    "sample.engine": {"ground.tools.normalize_tools"},
}


def _module_name(path: Path) -> str:
    """Return one production path's importable module name."""
    parts = list(path.relative_to(REPO_ROOT).with_suffix("").parts)
    if parts[-1] == "__init__":
        parts.pop()
    return ".".join(parts)


def _module_package(path: Path) -> str:
    """Return the package used to resolve relative imports in one source file."""
    module = _module_name(path)
    return module if path.name == "__init__.py" else module.rpartition(".")[0]


def _dynamic_targets(tree: ast.AST) -> Iterable[str]:
    """Yield literal dynamic import targets."""
    importlib_aliases: set[str] = set()
    function_aliases: set[str] = set()
    builtin_module_aliases: set[str] = set()
    builtin_function_aliases = {"__import__"}
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            importlib_aliases.update(
                alias.asname or alias.name for alias in node.names if alias.name == "importlib"
            )
            builtin_module_aliases.update(
                alias.asname or alias.name for alias in node.names if alias.name == "builtins"
            )
        elif isinstance(node, ast.ImportFrom) and node.module == "importlib":
            function_aliases.update(
                alias.asname or alias.name for alias in node.names if alias.name == "import_module"
            )
        elif isinstance(node, ast.ImportFrom) and node.module == "builtins":
            builtin_function_aliases.update(
                alias.asname or alias.name for alias in node.names if alias.name == "__import__"
            )
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        function = node.func
        literal_import = isinstance(function, ast.Name) and function.id in {
            *builtin_function_aliases,
            *function_aliases,
        }
        attribute_import = (
            isinstance(function, ast.Attribute)
            and isinstance(function.value, ast.Name)
            and function.value.id in importlib_aliases
            and function.attr == "import_module"
        )
        builtin_attribute_import = (
            isinstance(function, ast.Attribute)
            and isinstance(function.value, ast.Name)
            and function.value.id in builtin_module_aliases
            and function.attr == "__import__"
        )
        argument = node.args[0] if node.args else None
        if argument is None:
            argument = next(
                (keyword.value for keyword in node.keywords if keyword.arg == "name"),
                None,
            )
        if (literal_import or attribute_import or builtin_attribute_import) and isinstance(
            argument, ast.Constant
        ):
            if isinstance(argument.value, str):
                yield argument.value


def _import_targets(tree: ast.AST, package: str) -> Iterable[str]:
    """Yield static and literal dynamic import targets from one AST."""
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            yield from (alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            if node.level:
                try:
                    target = importlib.util.resolve_name(
                        "." * node.level + (node.module or ""), package
                    )
                except ImportError:
                    continue
            else:
                target = node.module or ""
            if (package == "exp.build" or package.startswith("exp.build.")) and (
                target == "exp.build" or target.startswith("exp.build.")
            ):
                # Distinguish the reader from execution in the same module, and
                # resolve imports of the form "from exp.build import prepare".
                yield from (f"{target}.{alias.name}" for alias in node.names)
                continue
            if target:
                yield target
                if target == "exp":
                    yield from (
                        f"exp.{alias.name}"
                        for alias in node.names
                        if alias.name in FORBIDDEN_IMPORTS
                    )
    for target in _dynamic_targets(tree):
        if target.startswith("."):
            try:
                yield importlib.util.resolve_name(target, package)
            except ImportError:
                continue
        else:
            yield target


def _build_import_allowed(path: Path, target: str) -> bool:
    """Check direct build imports, including the dependencies of package initializers."""
    if "tests" in path.relative_to(EXP_DIR).parts:
        return True
    owner = _module_name(path).removeprefix("exp.build.")
    if owner in {"registry", "service", "bundle"}:
        return True
    dependency = target.removeprefix("exp.build.")
    stage = owner.partition(".")[0]
    module, _, symbol = dependency.rpartition(".")
    if dependency in _BUILD_HELPERS.get(owner, set()):
        return True
    # Contract modules and package initialization cannot load stage implementations.
    contract = owner in _BUILD_TYPE_OWNERS or path.name in {
        "__init__.py",
        "contracts.py",
        "interfaces.py",
        "base.py",
    }
    if dependency.startswith("base."):
        return not contract or dependency.split(".")[1] in {"contracts", "interfaces", "errors"}
    if dependency.startswith(f"{stage}."):
        if not contract:
            return True
        return any(
            name.endswith((".contracts", ".base", ".interfaces")) or name in _BUILD_TYPE_OWNERS
            for name in (dependency, module)
        )

    if stage in _INPUT_TYPES and (
        dependency == _INPUT_TYPES[stage] or module == _INPUT_TYPES[stage]
    ):
        return symbol != "*" and not symbol.startswith("_")
    return not contract and dependency == _INPUT_READERS.get(stage)


def _violations(path: Path, source: str) -> frozenset[tuple[str, str]]:
    """Return forbidden package edges in one source string."""
    owner_parts = _module_name(path).split(".")
    owner = owner_parts[1] if len(owner_parts) > 1 and owner_parts[0] == "exp" else ""
    violations: set[tuple[str, str]] = set()
    tree = ast.parse(source, filename=str(path))
    for target in _import_targets(tree, _module_package(path)):
        parts = target.split(".")
        if len(parts) >= 2 and parts[0] == "exp" and parts[1] in FORBIDDEN_IMPORTS.get(owner, ()):
            violations.add((path.relative_to(REPO_ROOT).as_posix(), target))
        if (
            owner == "build"
            and parts[:2] == ["exp", "build"]
            and not _build_import_allowed(path, target)
        ):
            violations.add((path.relative_to(REPO_ROOT).as_posix(), target))
    return frozenset(violations)


def _production_edges() -> frozenset[tuple[str, str]]:
    """Return current cross-package production import edges."""
    edges: set[tuple[str, str]] = set()
    for path in EXP_DIR.rglob("*.py"):
        if path.name.endswith("_test.py") or path.name == "conftest.py":
            continue
        owner_parts = _module_name(path).split(".")
        if len(owner_parts) < 2 or owner_parts[0] != "exp":
            continue
        owner = owner_parts[1]
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for target in _import_targets(tree, _module_package(path)):
            parts = target.split(".")
            if len(parts) >= 2 and parts[0] == "exp" and parts[1] != owner:
                if owner in PACKAGE_ORDER and parts[1] in PACKAGE_ORDER:
                    edges.add((owner, parts[1]))
    return frozenset(edges)


def test_production_imports_follow_dependency_direction() -> None:
    """Current production code has no outward package dependency edge."""
    violations: set[tuple[str, str]] = set()
    for path in EXP_DIR.rglob("*.py"):
        if path.name.endswith("_test.py") or path.name == "conftest.py":
            continue
        violations.update(_violations(path, path.read_text(encoding="utf-8")))
    assert not violations, f"forbidden production imports: {sorted(violations)}"


def test_production_package_graph_is_acyclic() -> None:
    """Every cross-package edge points inward in the strict ownership order."""
    outward = {
        edge for edge in _production_edges() if PACKAGE_ORDER[edge[1]] >= PACKAGE_ORDER[edge[0]]
    }
    assert not outward, f"outward or cyclic production imports: {sorted(outward)}"


def test_every_forbidden_direction_is_detected() -> None:
    """Prove the import gate detects every configured forbidden dependency edge.

    Each owner and forbidden dependency pair is rendered as a synthetic import and must produce the
    exact normalized violation tuple.
    """
    for owner, dependencies in FORBIDDEN_IMPORTS.items():
        for dependency in dependencies:
            path = EXP_DIR / owner / "fixture.py"
            assert _violations(path, f"from exp.{dependency} import forbidden\n") == {
                (f"exp/{owner}/fixture.py", f"exp.{dependency}")
            }


def test_relative_and_dynamic_imports_are_detected() -> None:
    """Relative and literal dynamic imports cannot evade dependency direction checks."""
    relative = EXP_DIR / "runtime" / "nested" / "fixture.py"
    dynamic = EXP_DIR / "runtime" / "fixture.py"
    assert _violations(relative, "from ...build import forbidden\n") == {
        ("exp/runtime/nested/fixture.py", "exp.build")
    }
    assert _violations(dynamic, '__import__("exp.build")\n') == {
        ("exp/runtime/fixture.py", "exp.build")
    }
    assert _violations(dynamic, "from exp import build\n") == {
        ("exp/runtime/fixture.py", "exp.build")
    }


@pytest.mark.parametrize(
    "source",
    [
        'import importlib\nimportlib.import_module("exp.build")\n',
        'import importlib as loader\nloader.import_module(name="exp.build")\n',
        'from importlib import import_module\nimport_module("exp.build")\n',
        'from importlib import import_module as loader\nloader(name="exp.build")\n',
        'from importlib import import_module\nimport_module("...build", package=__package__)\n',
        '__import__(name="exp.build")\n',
        'from builtins import __import__ as loader\nloader("exp.build")\n',
        'import builtins as builtin_loader\nbuiltin_loader.__import__(name="exp.build")\n',
    ],
)
def test_literal_dynamic_import_forms_are_detected(source: str) -> None:
    """Positional, keyword, aliased, relative, and builtin literal imports are checked."""
    path = EXP_DIR / "runtime" / "nested" / "fixture.py"
    assert _violations(path, source) == {("exp/runtime/nested/fixture.py", "exp.build")}


@pytest.mark.parametrize(
    "source",
    [
        'name = "exp.build"\n__import__(name)\n',
        'def import_module(name):\n    return name\nimport_module("exp.build")\n',
        'loader(name="exp.build")\n',
        'import importlib\nimportlib.import_module("exp.common")\n',
    ],
)
def test_nonliteral_unrelated_and_inward_dynamic_imports_are_not_flagged(source: str) -> None:
    """The guard avoids guessing variable values, local functions, or permitted inward edges."""
    path = EXP_DIR / "runtime" / "fixture.py"
    assert not _violations(path, source)


@pytest.mark.parametrize(
    ("module", "source"),
    [
        ("prepare/service", "from exp.build.analyze.contracts import Analysis"),
        ("ground/reader", "from exp.build.prepare.service import load_prepared_evidence"),
        ("sample/engine", "from ..analyze import artifacts as upstream"),
        ("export/packages", "from exp.build import prepare as source"),
        ("export/service", "import exp.build.sample.engine as engine"),
        ("export/service", "from exp.build.sample.service import execute_sample"),
        ("ground/reader", "from exp.build.analyze.artifacts import load_analysis, read_output"),
        ("ground/reader", "from exp.build.analyze.contracts import _Internal"),
        ("sample/reader", "from exp.build.ground.service import *"),
        ("sample/reader", "from exp import build"),
        ("sample/impl/alternate", 'import importlib as i\ni.import_module("exp.build.prepare")'),
        ("sample/reader", '__import__("exp.build.registry")'),
        ("base/interfaces", "from ..ground.service import GroundStage"),
        ("base/contracts", "from .. import sample"),
        ("base/contracts", "from .publication import load_result"),
        ("pipeline", "from exp.build.export.contracts import ExportPlan"),
        ("ground/contracts", "from . import construction"),
        ("ground/contracts", "from exp.build.analyze.artifacts import load_analysis"),
        ("analyze/families/contracts", "from .clustering import cluster_features"),
        ("sample/__init__", "from .service import SampleStage"),
        ("sample/rubrics", "from .engine import sample_tasks"),
        ("analyze/tagging/questions", "from .authoring import propose_questions"),
        ("sample/replay", "from exp.build.prepare.service import execute_prepare"),
    ],
)
def test_build_stage_shortcuts_are_rejected(module: str, source: str) -> None:
    """Reject skipped stages, implementation dependencies and imports through the registry."""
    path = EXP_DIR / "build" / f"{module}.py"
    assert _violations(path, source), (module, source)


@pytest.mark.parametrize(
    ("module", "source"),
    [
        ("registry", "from exp.build.export.service import ExportStage"),
        ("bundle", "from exp.build.analyze.bundle import AnalysisBundle"),
        ("pipeline", "from exp.build.base.interfaces import Stage"),
        ("base/interfaces", "from . import contracts"),
        ("analyze/service", "from ..prepare.service import load_prepared_evidence"),
        ("ground/construction", "from exp.build.analyze.contracts import FamilyEvidence"),
        ("ground/service", "from exp.build.analyze.artifacts import load_analysis as open_input"),
        ("sample/contracts", "from ..ground.contracts import EnvironmentRef"),
        ("export/service", "from ..sample.service import load_suite"),
        ("sample/replay", "from exp.build.prepare.replay import ReplayCorpus"),
        ("sample/rubrics", "from .replay import ReplayCase"),
        ("sample/impl/alternate", "from ..contracts import SampleInput"),
    ],
)
def test_build_stage_contracts_and_composition_are_allowed(module: str, source: str) -> None:
    """Allow predecessor interfaces, independent implementations and standalone replay."""
    path = EXP_DIR / "build" / f"{module}.py"
    assert not _violations(path, source)
