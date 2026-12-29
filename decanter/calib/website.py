"""The calibration set that a frame's header names, from this computer or from the WINERED site.

The WINERED team publishes one set for each run, setting, mode and slit
(:data:`SITE`). The same four stand in the header of every frame, so the header
says which set the frame needs::

    PERIOD LCO26c, SETTING 1, INSTMODE HIRES-Y, SLIT 100
        calibration_LCO26c_setting1_HIRES-Y100

No other set will do, not even the one of the same setting in the run before:
between LCO26b and LCO26c the orders moved by 14 pixels.
"""

import logging
import re
import tarfile
import tempfile
from pathlib import Path
from urllib.parse import urljoin
from urllib.request import urlopen

from decanter._localpaths import CAL_DATA_ROOTS

log = logging.getLogger(__name__)

#: The page of the WINERED team with all calibration sets.
SITE = "https://merlot.kyoto-su.ac.jp/WINERED/Magellan/Public/Calibration/index.php"


def set_name(header):
    """The calibration set that goes with a frame, by the name it has on the WINERED site."""
    return "calibration_{PERIOD}_setting{SETTING}_{INSTMODE}{SLIT}".format_map(header)


def find_set(name, folder):
    """The directory of a calibration set. It is downloaded when it is not on this computer.

    A set is looked for in ``folder`` and where WINERED data are kept
    (``decanter._localpaths``), with or without the version at the end of its name.
    When there are several versions, the newest is taken. One that is there is used
    as it is: to get a newer version from the site, delete it.

    Args:
        name: from :func:`set_name`.
        folder: where a downloaded set is kept.

    Raises:
        LookupError: the set is neither here nor on the site.
    """
    sets = [path for root in (folder, *CAL_DATA_ROOTS) for path in Path(root).glob(f"{name}*")]
    here = _newest([path for path in sets if (path / "input_files.txt").is_file()], name)
    if here:
        return here
    try:
        with urlopen(SITE, timeout=60) as page:
            text = page.read().decode()
    except OSError as error:
        raise LookupError(
            f"{name} is not on this computer, and the WINERED site cannot be reached ({error})"
        ) from error
    links = re.findall(r"""href=['"]([^'"]*/calibration_[^'"/]*)\.tar\.gz['"]""", text)
    there = _newest(links, name)
    if there is None:
        run = name.split("_")[1]
        of_run = sorted(Path(link).name for link in links if f"_{run}_" in link)
        raise LookupError(
            f"{name}, the set that the headers name, is neither on this computer nor on the WINERED "
            f"site ({SITE}). Of the run {run} the site has: {', '.join(of_run) or 'nothing yet'}. "
            "Until it is published, give the raw lamp frames of that run as the calibration."
        )
    return _download(there, Path(folder))


def _newest(sets, name):
    """Of these paths or links the one of the set ``name`` with the highest version at its end, or None."""
    ends = re.compile(re.escape(name) + r"(?:_[a-z](\d+))?")
    versions = [(int(end[1] or 0), where) for where in sets if (end := ends.fullmatch(Path(where).name))]
    return max(versions, key=lambda version: version[0])[1] if versions else None


def _download(link, folder):
    """Fetch and unpack a set from the site into a directory of its own in ``folder``."""
    folder.mkdir(parents=True, exist_ok=True)
    log.info("downloading %s", link)
    with tempfile.TemporaryDirectory(dir=folder) as new:
        with urlopen(urljoin(SITE, f"{link}.tar.gz"), timeout=60) as packed:
            with tarfile.open(fileobj=packed, mode="r|gz") as files:
                files.extractall(new, filter="data")
        # the set lies in a directory that is named after its date
        unpacked = next(Path(new).rglob("input_files.txt")).parent
        home = folder / Path(link).name
        if not home.exists():  # no other process has fetched it meanwhile
            unpacked.rename(home)
    return home
