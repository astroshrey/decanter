"""``decanter_v111``, the package the tests compare with, is decanter v1.1.1 under another name."""

import subprocess
import sys
from pathlib import Path

import pytest

from tests.v2 import v111

REPOSITORY = Path(__file__).parents[2]


def test_the_package_is_the_tag_with_only_its_own_name_changed(tmp_path):
    tag = ["git", "-C", str(REPOSITORY), "rev-parse", "--quiet", "--verify", f"{v111.TAG}^{{commit}}"]
    if subprocess.run(tag, capture_output=True).returncode:
        pytest.skip(f"the tag {v111.TAG} is not in this clone")
    package = v111.build(tmp_path, REPOSITORY)
    files = sorted(p.relative_to(package) for p in package.rglob("*") if p.is_file())
    listed = ["git", "-C", str(REPOSITORY), "ls-tree", "-r", "--name-only", v111.TAG, "decanter"]
    listed = subprocess.run(listed, check=True, capture_output=True, text=True).stdout.split()
    assert [f"decanter/{file}" for file in files] == sorted(listed)
    for file in files:
        show = ["git", "-C", str(REPOSITORY), "show", f"{v111.TAG}:decanter/{file}"]
        tagged = subprocess.run(show, check=True, capture_output=True).stdout
        ours = (package / file).read_bytes()
        if file.suffix == ".py":
            ours = ours.replace(b"decanter_v111 as decanter", b"decanter")
            ours = ours.replace(b"decanter_v111", b"decanter")
        assert ours == tagged, file
    # it runs without v2's package: nothing called decanter is imported
    code = f"import sys, {v111.NAME} as old; assert old.__version__ == '1.1.1' and 'decanter' not in sys.modules"
    subprocess.run([sys.executable, "-c", code], check=True, cwd=tmp_path)
