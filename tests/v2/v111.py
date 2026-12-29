"""decanter v1.1.1 as a package of its own, ``decanter_v111``, for the tests to compare with.

v1.1.1 cannot be installed beside v2, because both are called ``decanter``. ``build`` writes
the package of the git tag ``v1.1.1`` to a directory and gives it the name ``decanter_v111``
in its own imports. Nothing else in it is changed. Once on a machine, from the root of the
checkout::

    python -m tests.v2.v111        # writes it to reductions_v2/refs/code

A test then takes what it needs of v1.1.1 with ``module``::

    trace_apertures = v111.module("calib.trace").trace_apertures
"""

import ast
import io
import re
import subprocess
import sys
import tarfile
from pathlib import Path

import pytest

from tests.v2 import cases

TAG, NAME = "v1.1.1", "decanter_v111"
#: Where ``decanter_v111`` is kept on a machine.
CODE = cases.REFS / "code"


def module(name=""):
    """``decanter_v111``, or its module ``name``. A test skips where the package is not built."""
    if str(CODE) not in sys.path:
        sys.path.insert(0, str(CODE))
    return pytest.importorskip(f"{NAME}.{name}".rstrip("."))


def build(destination, repository="."):
    """Write the package of ``TAG`` to ``destination / NAME``. Returns that directory."""
    package = Path(destination) / NAME
    if package.exists():
        raise FileExistsError(f"{package} is already there")
    archive = subprocess.run(
        ["git", "-C", str(repository), "archive", TAG, "decanter"], check=True, capture_output=True
    ).stdout
    with tarfile.open(fileobj=io.BytesIO(archive)) as files:
        files.extractall(destination, filter="data")
    (Path(destination) / "decanter").rename(package)
    for path in package.rglob("*.py"):
        path.write_text(_renamed(path.read_text()))
    return package


def _renamed(source):
    """``source`` with every import of ``decanter`` turned into one of ``NAME``."""
    lines = source.splitlines(keepends=True)

    def change(node, pattern, replacement):
        i = node.lineno - 1
        lines[i], count = re.subn(pattern, replacement, lines[i], count=1)
        assert count == 1, (node.lineno, lines[i])

    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.ImportFrom):
            if not node.level and node.module.split(".")[0] == "decanter":
                change(node, r"\bfrom(\s+)decanter\b", rf"from\1{NAME}")
        elif isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name == "decanter":  # the code goes on to say decanter.reduce
                    change(node, r"\bimport(\s+)decanter\b", rf"import\1{NAME} as decanter")
                else:
                    assert alias.name.split(".")[0] != "decanter", alias.name
        elif isinstance(node, ast.Constant) and isinstance(node.value, str):
            if re.fullmatch(r"decanter(\.\w+)+", node.value):  # a module named by a string
                change(node, r"(['\"])decanter\.", rf"\1{NAME}.")
    return "".join(lines)


if __name__ == "__main__":
    print(build(CODE))
