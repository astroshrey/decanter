"""The calibration set that a header names: found on this computer, or fetched from a made-up site."""

import tarfile

import pytest
from astropy.io import fits

import decanter
from decanter.calib import website
from decanter.v2 import night, pipeline

NAME = "calibration_LCO26c_setting1_HIRES-Y100"
OTHERS = "calibration_LCO26b_setting1_HIRES-Y100_v1", "calibration_LCO26c_setting1_HIRES-Y140_v1"


@pytest.fixture
def site(tmp_path, monkeypatch):
    """A site with two versions of the set and two other sets, and nothing on this computer."""
    page = tmp_path / "site" / "index.html"
    page.parent.mkdir()
    names = f"{NAME}_v9", f"{NAME}_v10", *OTHERS
    for name in names:
        with tarfile.open(page.parent / f"{name}.tar.gz", "w:gz") as files:
            inside = tmp_path / "input_files.txt"
            inside.write_text(name)
            files.add(inside, f"2026_12_22/{name}/input_files.txt")  # in a directory by its date
    page.write_text("".join(f'<a href="./{name}.tar.gz">{name}</a>' for name in names))
    monkeypatch.setattr(website, "SITE", page.as_uri())
    monkeypatch.setattr(website, "CAL_DATA_ROOTS", ())
    monkeypatch.setattr(pipeline, "CACHE", tmp_path / "cache")
    return page


def _frame(path, **cards):
    header = {"PERIOD": "LCO26c", "SETTING": 1, "INSTMODE": "HIRES-Y", "SLIT": 100, **cards}
    fits.PrimaryHDU(header=fits.Header(header)).writeto(path)
    return path


def test_a_set_is_fetched_once_and_the_newest(site, tmp_path):
    folder = tmp_path / "sets"
    home = website.find_set(NAME, folder)
    assert home == folder / f"{NAME}_v10" and list(folder.iterdir()) == [home]
    assert (home / "input_files.txt").read_text() == f"{NAME}_v10"
    site.unlink()  # what is here is used without the site
    assert website.find_set(NAME, folder) == home


def test_a_set_on_this_computer_is_taken(site, tmp_path, monkeypatch):
    root = tmp_path / "calibration_data"
    (root / f"{NAME}0").mkdir(parents=True)  # the 1000 micron slit is another set
    (root / f"{NAME}0" / "input_files.txt").touch()
    (root / f"{NAME}_v11").mkdir()  # without its files it is no set
    monkeypatch.setattr(website, "CAL_DATA_ROOTS", (root,))
    assert website.find_set(NAME, tmp_path / "sets").name == f"{NAME}_v10"
    (root / f"{NAME}_v11" / "input_files.txt").touch()
    assert website.find_set(NAME, tmp_path / "sets") == root / f"{NAME}_v11"


def test_a_set_that_is_nowhere_is_named(site, tmp_path):
    with pytest.raises(LookupError, match=r"LCO26c_setting2_HIRES-Y100, .*HIRES-Y100_v10, .*HIRES-Y140_v1"):
        website.find_set("calibration_LCO26c_setting2_HIRES-Y100", tmp_path)
    with pytest.raises(LookupError, match="nothing yet"):
        website.find_set("calibration_LCO27a_setting1_WIDE100", tmp_path)
    site.unlink()
    with pytest.raises(LookupError, match="cannot be reached"):
        website.find_set(NAME, tmp_path)


def test_reduce_takes_the_set_of_the_headers(site, tmp_path, monkeypatch):
    asked = []

    def calibrate(source, **settings):
        asked.append(source)
        raise StopIteration

    monkeypatch.setattr(pipeline, "calibrate", calibrate)
    frames = [_frame(tmp_path / f"WINA0000000{i}.fits") for i in (1, 2)]
    with pytest.raises(StopIteration):
        decanter.reduce([tuple(frames)])
    assert asked == [tmp_path / "cache" / "sets" / f"{NAME}_v10"]
    # a frame that is not there does not hide what the others need
    with pytest.raises(StopIteration):
        decanter.reduce([tuple(frames), (tmp_path / "WINA00000009.fits",)])
    other = _frame(tmp_path / "WINA00000003.fits", PERIOD="LCO26b")
    with pytest.raises(ValueError, match="LCO26b_setting1_HIRES-Y100 for 1, from WINA00000003 on"):
        decanter.reduce([tuple(frames), (other,)])
    with pytest.raises(ValueError, match="no frame can be read"):
        decanter.reduce([(tmp_path / "WINA00000009.fits",)])
    assert len(asked) == 2


def test_reduce_takes_no_other_set(tmp_path, monkeypatch):
    """The set of the run before, or one of two that the frames need: an error, and nothing is written."""
    begun = []
    monkeypatch.setattr(pipeline, "reduce_frame", lambda *args, **more: begun.append(args))
    here, before = ({"name": name, "c7": None} for name in (NAME, OTHERS[0].removesuffix("_v1")))
    monkeypatch.setattr(pipeline, "calibrate", lambda source, **settings: before)
    frames = [_frame(tmp_path / f"WINA0000000{i}.fits") for i in (1, 2)]
    for calibration in (before, tmp_path / "a_set"):
        with pytest.raises(ValueError, match=f"is {before['name']}, but 2 of .* WINA00000001 on, need {NAME} "):
            decanter.reduce([tuple(frames)], calibration, outdir=tmp_path / "out")
    other = _frame(tmp_path / "WINA00000003.fits", PERIOD="LCO26b")
    with pytest.raises(ValueError, match=f"is {NAME}, but 1 of .* WINA00000003 on, need {before['name']} "):
        decanter.reduce([tuple(frames), (other,)], here, outdir=tmp_path / "out")
    assert not begun and not (tmp_path / "out").exists()


@pytest.mark.parametrize("given", [None, "SET"])
def test_the_command_line_needs_no_set(given, monkeypatch):
    called = {}
    monkeypatch.setattr(night, "reduce", lambda *args, **more: called.update(args=args, **more))
    words = ["night", "list.txt", "raw", *([given] if given else []), "out", "--workers", "1"]
    monkeypatch.setattr("sys.argv", words)
    night.main()
    assert called["args"][1] == given
    assert (called["raw"].name, called["outdir"].name) == ("raw", "out")
