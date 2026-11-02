"""T21: production isolation, checked statically."""
from __future__ import annotations

import ast
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RESEARCH = ROOT / "src" / "research"


def _imports(path: Path) -> list[tuple[int, str | None, int]]:
    tree = ast.parse(path.read_text(encoding="utf-8-sig"))
    found: list[tuple[int, str | None, int]] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            found += [(0, alias.name, node.lineno) for alias in node.names]
        elif isinstance(node, ast.ImportFrom):
            found.append((node.level, node.module, node.lineno))
    return found


def test_t21_nothing_outside_research_imports_it() -> None:
    offenders = []
    for base in ("src", "scripts", "app", "migrations"):
        for path in (ROOT / base).rglob("*.py") if (ROOT / base).exists() else []:
            if RESEARCH in path.parents or ".venv" in path.parts:
                continue
            for level, module, line in _imports(path):
                if level == 0 and module and (module == "src.research" or module.startswith("src.research.")):
                    offenders.append(f"{path.relative_to(ROOT)}:{line}")
                if module == "research" and level:
                    offenders.append(f"{path.relative_to(ROOT)}:{line}")
    assert offenders == []


def test_t21_research_imports_no_other_src_module() -> None:
    offenders = []
    for path in RESEARCH.rglob("*.py"):
        depth = len(path.relative_to(ROOT / "src").parts) - 1  # packages below src/
        for level, module, line in _imports(path):
            where = f"{path.relative_to(ROOT)}:{line}"
            if level == 0 and module and (module == "src" or module.startswith("src.")):
                if not (module == "src.research" or module.startswith("src.research.")):
                    offenders.append(where)
            elif level > depth:  # relative import climbing out of src/research
                offenders.append(where)
    assert offenders == []


def test_t21_production_never_references_research_paths() -> None:
    main = (ROOT / "src" / "main.py").read_text(encoding="utf-8")
    assert "research" not in main
    pyproject = (ROOT / "pyproject.toml").read_text(encoding="utf-8")
    deps = pyproject.split("dependencies = [", 1)[1].split("]", 1)[0]
    assert "pyarrow" not in deps and "polars" not in deps  # research extras stay optional
