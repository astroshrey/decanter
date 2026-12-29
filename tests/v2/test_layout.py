"""The v2 layout: step names, labels, docs, step files and the test cases.

A step's own tests go in ``tests/v2/test_<label>_<name>.py``.
"""

import importlib
import inspect
from pathlib import Path

import numpy as np
import pytest

from decanter import v2
from decanter.v2.io import read_step, write_step
from tests.v2 import cases

WORDS = "one two three four five six seven eight nine ten".split()
KINDS = {"r": "raw-frame", "s": "science", "c": "calibration"}
#: Kind, label and name of every step, from the names of the step modules.
STEPS = [
    (KINDS[path.stem[0]], *path.stem.split("_", 1))
    for path in sorted(Path(v2.__file__).parent.glob("[rcs][0-9]*_*.py"))
]
DOCS = (Path(__file__).parents[2] / "docs" / "v2.rst").read_text()
#: Public helpers beside a step's function. They read headers, which a step never does.
HELPERS = {"s1": ["sky_scale"], "r2": ["light_times", "trap_map"]}


@pytest.mark.parametrize("kind, label, name", STEPS, ids=[s[1] for s in STEPS])
def test_step_is_named_numbered_and_documented(kind, label, name):
    word = WORDS[int(label[1:]) - 1]
    module = importlib.import_module(f"decanter.v2.{label}_{name}")
    function = getattr(module, name)
    assert function is getattr(v2, name) and name in v2.__all__
    public = [n for n, f in inspect.getmembers(module, inspect.isfunction)
              if f.__module__ == module.__name__ and not n.startswith("_")]
    helpers = HELPERS.get(label, [])
    assert sorted(public) == sorted([name, *helpers]), "one public function per step module"
    assert all(f".. autofunction:: {module.__name__}.{helper}\n" in DOCS for helper in helpers)
    assert function.__doc__.startswith(f"Step {word} (``_{label}``): ")
    assert module.__doc__.startswith(f"{kind.capitalize()} step {word}: ")
    title = f"Step {word}: {name.replace('_', ' ')} (``_{label}``)"
    assert f"{title}\n{'~' * len(title)}\n\n.. autofunction:: decanter.v2.{name}\n" in DOCS


def test_step_file_round_trip(tmp_path):
    flux = np.arange(12.0).reshape(3, 4)
    mask = flux > 5
    strips = {163: np.ones((5, 2)), 164: np.zeros((6, 3))}
    path = write_step(tmp_path, "WINA00000001", "s6", flux=flux, mask=mask, strips=strips)
    assert path.name == "WINA00000001_s6.fits"
    back = read_step(tmp_path, "WINA00000001", "s6")
    assert np.array_equal(back["flux"], flux) and back["flux"].dtype == np.float64
    assert np.array_equal(back["mask"], mask) and back["mask"].dtype == bool
    assert sorted(back["strips"]) == [163, 164] and back["strips"][164].shape == (6, 3)


@pytest.mark.parametrize("case", cases.SCIENCE.values(), ids=list(cases.SCIENCE))
def test_science_case_has_every_reference(case):
    cases.need(case.tree("warp"))
    assert all(case.raw(frame).exists() for pair in case.pairs for frame in pair)
    assert case.calibration_dir.is_dir()
    order = case.orders[len(case.orders) // 2]
    paths = [
        case.product(key, source=source, frame=frame, order=order)
        for key in cases.SCIENCE_PRODUCTS
        for source in ("warp", "v111")
        if (source, key) != ("warp", "s9_wavecal")  # the OH and telluric calibration is v1.1.1's
        for frame in range(1, len(case.pairs) + 1)
    ]
    assert not [path for path in paths if not path.exists()]


DEVELOPMENT_FRAMES = {
    "Y1": 66, "Y2": 64, "Y3": 66, "Y4": 272, "Y5": 136, "Y6": 42, "W1": 190, "J1": 56,
}


@pytest.mark.parametrize("name, frames", DEVELOPMENT_FRAMES.items(), ids=list(DEVELOPMENT_FRAMES))
def test_development_night_has_its_frames_and_references(name, frames):
    case = cases.DEVELOPMENT[name]
    cases.need(case.tree("warp"))
    cases.need(case.product("s9_wavecal", source="v111"))  # written last: the tree is whole
    assert len(case.pairs) == frames  # one frame per listfile line
    assert all(case.raw(frame).exists() for pair in case.pairs for frame in pair)
    assert case.calibration_dir.is_dir()
    order = case.orders[len(case.orders) // 2]
    for frame in (1, frames):
        assert case.product("s10", frame=frame, order=order).exists()
        for key in ("s8", "s9", "s10", "sky_s9", "sky_s10"):
            path = case.product(key, source="v111", frame=frame, order=order)
            assert path.exists(), path


@pytest.mark.parametrize("case", cases.CALIBRATION.values(), ids=list(cases.CALIBRATION))
def test_calibration_case_has_every_reference(case):
    cases.need(case.root)
    kinds = ("flat_on", "flat_off", "comp", "multihole")
    assert all(path.exists() for kind in kinds for path in case.raw(kind))
    order = case.orders[len(case.orders) // 2]
    paths = [case.product(key, order=order) for key in cases.CALIBRATION_PRODUCTS]
    assert not [path for path in paths if not path.exists()]
