"""The v2 test cases, and the WARP and v1.1.1 products that match each step.

Every step's test takes its input and its references from here, so all steps
are tested against the same files. Nothing here writes into a reference tree.
Paths resolve from ``$WINERED_ROOT`` (default ``~/Disk/winered``), and a test
skips when a file is not on the machine.

The cases have labels. Which stars, nights and frames they are is in the file
``KEY``, which is kept with the reference data and not in this repository.

A science case is one WARP ``-s`` reduction, which keeps the output of every
WARP step::

    case = cases.SCIENCE["quick_Y"]
    obj, sky = (read_image(case.raw(frame)) for frame in case.pairs[0])
    warp = read_image(case.product("s1"))                   # WARP's output of step one
    v111 = read_image(case.product("s1", source="v111"))    # decanter v1.1.1's

A step is tested alone by giving it the reference output of the step before
it. The v1.1.1 trees are ``mode="default"`` with every intermediate saved;
their layout is WARP's. Through step eight v1.1.1 is WARP to the bit, and its
wavelengths (steps nine and ten) are its own.

The science cases come in two tiers. ``SCIENCE`` is the quick tier: one or two
frames per mode, with every file of every step. ``DEVELOPMENT`` is eight whole
nights (892 frames), for anything that needs a time series; a frame's number is
its line in the night's listfile. Their WARP trees keep the final spectra and
the logs, and four of them (``Y1``, ``Y2``, ``Y4`` and ``Y5``) also the files
of steps two, five, eight and nine. Their v1.1.1 trees keep the files of steps
eight, nine and ten.

A calibration case is one set rebuilt from a night's raw calibration frames,
with every intermediate of ``Warp_calib.py`` kept under WARP's names.
"""

import importlib.util
import json
import warnings
from dataclasses import dataclass
from functools import cache, lru_cache

import numpy as np
import pytest
from astropy.io import fits

from decanter._localpaths import WINERED_ROOT
from decanter.calib import Calibration
from decanter.calib.aperture import ApertureSet
from decanter.v2.io import read_image
from decanter.v2.s1_sky_subtraction import GAIN, ONE_PIXEL, READ_NOISE, sky_scale

#: Counts of a single pixel over their photon noise, in variance: the gain as one pixel shows it. For
#: made-up images whose pixels have noise of their own.
PIXEL_GAIN = GAIN / ONE_PIXEL

#: v2 step outputs go to ``OUT/<case>/<frame>_s1.fits`` (``decanter.v2.io.write_step``).
OUT = WINERED_ROOT / "reductions_v2"
#: v1.1.1 trees and the calibration references.
REFS = OUT / "refs"
#: What stands behind the labels: of a case the name of its tree and its star, its night and its
#: frames, and lists of raw frames (:func:`star_frames`). Empty on a machine without the data.
KEY = json.loads((REFS / "cases.json").read_text()) if (REFS / "cases.json").is_file() else {}
#: One PNG per case and step: ``PLOTS/<case>/<case>_s1.png`` (``vplot().save``).
PLOTS = WINERED_ROOT / "qa" / "decanter_v2_validation" / "plots"
#: For ``calibrate`` and ``reduce``: the raw frames as they are. WARP and v1.1.1 do not correct them for
#: nonlinearity and persistence, and in one frame reduced by hand the second cannot be corrected.
OFF = dict(nonlinearity=False, persistence=False)

_OBJ = "{f}/intermediate_files/OBJ/"
_SKY = "{f}/intermediate_files/SKY/"
_1D = _OBJ + "8A-OBJ-1DSPEC/"

#: Reference files of each science step inside a WARP-layout tree. ``{f}`` is
#: the frame directory ``<target>_NO<i>``, ``{k}`` is ``<target>_skyNO<i>``,
#: ``{m}`` the echelle order and ``{cut}`` the free-spectral-range factor.
SCIENCE_PRODUCTS = {
    "s1": _OBJ + "1-OBJ_sky_subs/{f}_s.fits",
    "s2": _OBJ + "4-OBJ_mask/maskflat_{f}_s.fits",            # cosmic rays + static bad pixels
    "s2_cosmic_rays": _OBJ + "4-OBJ_mask/mask_{f}_s.fits",
    "s2_noise": _OBJ + "4-OBJ_mask/noise_{f}_s.fits",
    "s2_log": "reduction_log/cosmicray_log.npz",
    "s3": _OBJ + "2-OBJ_scatter_subs/{f}_ssc.fits",
    "s3_scatter": _OBJ + "2-OBJ_scatter_subs/scatter_{f}_s.fits",
    "s4": _OBJ + "3-OBJ_flat/{f}_sscf.fits",
    "s5": _OBJ + "4-OBJ_mask/{f}_sscfm.fits",
    "s6": _OBJ + "6-OBJ_transform/{f}_sscfm_m{m}trans.fits",
    "s7_centers": "reduction_log/centersearch_log.npz",
    "s7_apertures": "reduction_log/aperture_log.npz",
    "s8": _1D + "2-OBJ-1DSPEC_truncate/{f}_m{m}c.fits",       # the 2048 detector pixels
    "s8_full": _1D + "1-OBJ-1DSPEC_extract/{f}_m{m}.{m:04d}.fits",
    "s9": _1D + "4-OBJ-1DSPEC_dispcor/{f}_m{m}csw.fits",
    "s9_wavecal": "reduction_log/decanter_wavecal.json",      # v1.1.1 only
    "s10": "{f}/onedspec/VAC_flux/fsr{cut}/{f}_m{m}_fsr{cut}_VAC.fits",
    # the sky frame through the same steps
    "sky_s4": _SKY + "1-SKY_flat/{k}_f.fits",
    "sky_s5": _SKY + "2-SKY_mask/{k}_fm.fits",
    "sky_s6": _SKY + "4-SKY_transform/{k}_fm_m{m}trans.fits",
    "sky_s8": _SKY + "6-SKY_truncate/{k}_fm_m{m}trans1dcut.fits",
    "sky_s9": _SKY + "7-SKY_dispcor/{k}_fm_m{m}trans1dcutw.fits",
    "sky_s10": "{f}/sky_emission/VAC/fsr{cut}/{k}_fm_m{m}trans1dcutw_fsr{cut}_VAC.fits",
}

#: Reference files of each calibration step inside ``REFS/calib/<set>/``.
#: ``{tag}`` is ``<MODE><SLIT>_<DATE>``, ``{m}`` the echelle order.
CALIBRATION_PRODUCTS = {
    "c1_flat_on": "combined/flat_on.fits",
    "c1_flat_off": "combined/flat_off.fits",
    "c1_arc": "combined/comp.fits",
    "c1_multihole": "combined/multihole.fits",
    "c2": "set/database/apmultihole_{tag}",                   # IRAF aperture database
    "c2_order_mask": "work/aperture_{tag}.fits",
    "c2_scatter_apertures": "set/database/apflat_{tag}",
    "c3": "set/mask_flat_{tag}.fits",
    "c3_flat_off": "work/mask_flatoff_{tag}.fits",
    "c4": "set/flat_{tag}_mscmn.fits",
    "c4_scatter": "work/scatter_flat_{tag}_m.fits",
    "c5": "set/database/fcmultihole_{tag}_{m}",               # IRAF fitcoords surface
    "c5_arc": "work/comp_{tag}_fm_{m}trans.fits",             # rectified arc image
    "c6": "set/database/idcomp_{tag}_fm_ecall.{m:04d}",       # IRAF identify database
    "c6_fit": "set/database/eccomp_{tag}_fm_ecall",
    "c6_arc": "set/comp_{tag}_fm_ecall.fits",                 # arc spectra, [order, pixel]
}


@dataclass(frozen=True)
class ScienceCase:
    """One WARP reduction and its inputs. :func:`science` makes one."""

    label: str  # its name in the tests
    mode: str
    calibration: str  # the set in calibration_data/
    orders: tuple
    # from the KEY
    name: str  # the WARP tree is reductions/<name>
    target: str  # object name in WARP's file names
    night: str  # raw frames are in science_data/<night>
    pairs: tuple  # ((object frame, sky frame), ...) by listfile line; frame i is pairs[i - 1]
    following: tuple  # the next exposures at the nods of the first object frame and of its sky frame
    cut_short: tuple  # the frames that were cut short

    def raw(self, frame):
        """Path of a raw frame, by name."""
        return WINERED_ROOT / "science_data" / self.night / f"{frame}.fits"

    @property
    def calibration_dir(self):
        return WINERED_ROOT / "calibration_data" / self.calibration

    def tree(self, source="warp"):
        """Root of the WARP tree (``"warp"``) or of the v1.1.1 tree (``"v111"``)."""
        if source == "warp":
            return WINERED_ROOT / "reductions" / self.name
        return REFS / f"{self.name}_{source}"

    def product(self, key, source="warp", frame=1, order=None, cut="1.30"):
        """Path of one reference file; the keys are those of ``SCIENCE_PRODUCTS``."""
        relative = SCIENCE_PRODUCTS[key].format(
            f=f"{self.target}_NO{frame}", k=f"{self.target}_skyNO{frame}", m=order, cut=cut
        )
        return self.tree(source) / relative

    @property
    def outdir(self):
        """Where the v2 step outputs of this case go."""
        return OUT / self.name


@dataclass(frozen=True)
class CalibrationCase:
    """One calibration set rebuilt from raw frames, every intermediate kept."""

    name: str
    mode: str
    night: str  # raw frames are in science_data/<night>
    tag: str
    orders: tuple

    @property
    def root(self):
        return REFS / "calib" / self.name

    def raw(self, kind):
        """Paths of the raw frames of one kind: flat_on, flat_off, comp or multihole."""
        for line in need(self.root / "combined" / "raw_frames.txt").read_text().splitlines():
            role, night, *frames = line.replace(":", "").split()
            if role == kind:
                return [WINERED_ROOT / "science_data" / night / f"{f}.fits" for f in frames]
        raise KeyError(kind)

    def product(self, key, order=None):
        """Path of one reference file; the keys are those of ``CALIBRATION_PRODUCTS``."""
        return self.root / CALIBRATION_PRODUCTS[key].format(tag=self.tag, m=order)

    @property
    def outdir(self):
        """Where the v2 step outputs of this case go."""
        return OUT / self.name


ORDERS = {
    "HIRES-Y": tuple(range(159, 185)),
    "HIRES-J": tuple(range(131, 155)),
    "WIDE": tuple(range(42, 62)),
}


def _listfile(name):
    """The (object, sky) pairs of a night, from the listfile kept in its WARP tree."""
    path = WINERED_ROOT / "reductions" / name / f"{name}.txt"
    if not path.exists():
        return ()
    return tuple(tuple(line.split()[:2]) for line in path.read_text().splitlines() if line.strip())


def science(label, mode, calibration, frames=0):
    """The case with this label. Its frames are in the ``KEY``, or in the listfile of its night. Without
    the ``KEY`` it has ``frames`` pairs of frames that are nowhere, so that its tests are there and skip."""
    known = KEY.get("cases", {}).get(label, {})
    name = known.get("name", label)
    pairs = known.get("pairs") or _listfile(name) or [("object", "sky"), ("sky", "object")][:frames]
    return ScienceCase(
        label, mode, calibration, ORDERS[mode], name, known.get("target", label), known.get("night", label),
        tuple(map(tuple, pairs)), tuple(known.get("following", ("object", "sky"))), tuple(known.get("cut_short", ())),
    )  # fmt: skip


#: Quick tier: one or two frames per mode, every file of every step.
SCIENCE = {
    case.label: case
    for case in (
        science("quick_Y", "HIRES-Y", "calibration_LCO25b_setting2_HIRES-Y100", frames=1),
        science("quick_J", "HIRES-J", "calibration_LCO26a_setting3_HIRES-J100", frames=2),
        science("quick_W", "WIDE", "calibration_LCO24b_setting4_WIDE100", frames=2),
    )
}

#: Every frame of the quick tier, as ``(case, frame number)``, and its id in a parametrized test.
FRAMES = [(case, i) for case in SCIENCE.values() for i in range(1, len(case.pairs) + 1)]
FRAME_IDS = [f"{case.label}-NO{i}" for case, i in FRAMES]
#: The two references of every step: WARP and decanter v1.1.1.
SOURCES = ("warp", "v111")
HE = 10833.3  # red edge of the He I triplet, vacuum Angstrom
HE_ORDER = {"HIRES-Y": 163, "HIRES-J": 143, "WIDE": 52}  # HIRES-J does not have it: a middle order

#: Development tier: eight whole nights, 892 frames. ``Y4`` has the brightest star, and in ``Y1`` the
#: spectrum drifts by 4.3 km/s. The stars of the quick tier are those of ``Y6``, ``J1`` and ``W1``.
DEVELOPMENT = {
    case.label: case
    for case in (
        science("Y1", "HIRES-Y", "calibration_LCO26b_setting1_HIRES-Y100"),
        science("Y2", "HIRES-Y", "calibration_LCO24b_setting6_HIRES-Y100"),
        science("Y3", "HIRES-Y", "calibration_LCO25a_setting4_HIRES-Y100"),
        science("Y4", "HIRES-Y", "calibration_LCO25b_setting2_HIRES-Y100"),
        science("Y5", "HIRES-Y", "calibration_LCO25a_setting5_HIRES-Y100"),
        science("Y6", "HIRES-Y", "calibration_LCO25b_setting2_HIRES-Y100"),
        science("W1", "WIDE", "calibration_LCO24b_setting4_WIDE100"),
        science("J1", "HIRES-J", "calibration_LCO26a_setting3_HIRES-J100"),
    )
}

#: Nights outside the two tiers, a few frames each, for stars at other places in the slit
#: and for images without a star.
OTHER = {
    label: science(label, "HIRES-Y", f"calibration_{setting}_HIRES-Y100")
    for label, setting in (
        ("Y7", "LCO25a_setting4"),  # an object-sky-object sequence
        ("Y8", "LCO23b_setting1"),  # the star far from the middle of the slit
        ("Y9", "LCO24b_setting6"),  # the star near the end of the slit
        ("Y10", "LCO25c_setting4"),
        ("Y11", "LCO24b_setting5"),
        ("Y12", "LCO24b_setting6"),
        ("Y13", "LCO25c_setting5"),
    )
}

CALIBRATION = {
    case.name: case
    for case in (
        CalibrationCase(
            "calibration_LCO25b_setting2_HIRES-Y100", "HIRES-Y", "2025_08_06",
            "HIRES-Y100_20250806", ORDERS["HIRES-Y"],
        ),
        CalibrationCase(
            "calibration_LCO25b_setting3_HIRES-J100", "HIRES-J", "2025_08_09",
            "HIRES-J100_20250809", ORDERS["HIRES-J"],
        ),
        CalibrationCase(
            "calibration_LCO26a_setting2_WIDE100", "WIDE", "2026_06_24",
            "WIDE100_20260624", ORDERS["WIDE"],
        ),
    )
}

#: Orders of the rebuilt HIRES-J set that WARP traced on a neighbouring pinhole, and on which one.
WARP_WRONG_HOLE = {131: 1, **dict.fromkeys(range(144, 155), -1)}

#: Every HIRES-Y night with raw lamp frames: the first of nine arc frames, the pinhole frames, the
#: WARP set published for its period and setting, and whether that set was made from this night.
LAMP_NIGHTS = {
    "2023_06_04": (37550, (37577, 37578, 37579), "calibration_LCO23a_setting2_HIRES-Y100", True),
    "2023_06_11": (39055, (39082, 39083, 39084), "calibration_LCO23a_setting7_HIRES-Y100", True),
    "2024_09_23": (48220, (48247, 48248, 48249), "calibration_LCO24b_setting6_HIRES-Y100", False),
    "2025_02_07": (49995, (50012, 50013, 50014), "calibration_LCO25a_setting2_HIRES-Y100", True),
    "2025_02_13": (50810, (50837, 50838, 50839), "calibration_LCO25a_setting4_HIRES-Y100", True),
    "2025_02_14": (51030, (51053, 51054, 51055), "calibration_LCO25a_setting4_HIRES-Y100", False),
    "2025_02_15": (51210, (51234, 51235, 51236), "calibration_LCO25a_setting4_HIRES-Y100", False),
    "2025_08_06": (53000, (53026, 53027, 53028), "calibration_LCO25b_setting2_HIRES-Y100", True),
    "2025_08_07": (53540, (53561, 53562, 53563), "calibration_LCO25b_setting2_HIRES-Y100", False),
    "2025_10_02": (56755, (56780,), "calibration_LCO25c_setting4_HIRES-Y100", True),
    "2025_10_08": (57965, (57990, 57991), "calibration_LCO25c_setting5_HIRES-Y100", False),
    "2026_06_21": (58865, (58889, 58890, 58891), "calibration_LCO26a_setting1_HIRES-Y100", True),
    "2026_06_27": (61340, (61365, 61366, 61367), "calibration_LCO26a_setting4_HIRES-Y100", True),
}
#: The published sets whose raw flats are on this machine: night, first lamp-off and first lamp-on frame.
PUBLISHED_FLATS = {
    "calibration_LCO25a_setting4_HIRES-Y100": ("2025_02_13", 50767, 50787),
    "calibration_LCO25b_setting2_HIRES-Y100": ("2025_08_06", 52956, 52976),
    "calibration_LCO25c_setting4_HIRES-Y100": ("2025_10_02", 56712, 56730),
    "calibration_LCO26a_setting1_HIRES-Y100": ("2026_06_21", 58819, 58839),
}
#: Names of the WARP calibration sets on this machine.
ARCHIVE = sorted(path.name for path in (WINERED_ROOT / "calibration_data").glob("calibration_*"))


def need(path):
    """Return ``path``, or skip the test when the file is not on this machine."""
    if not path.exists():
        pytest.skip(f"not on this machine: {path}")
    return path


def archive_set(name):
    """Directory of a WARP calibration set."""
    return need(WINERED_ROOT / "calibration_data" / name)


def raw_frames(night, numbers):
    """Paths of raw frames, by night and number."""
    folder = WINERED_ROOT / "science_data" / night
    return [need(folder / f"WINA{number:08d}.fits") for number in numbers]


def star_frames(label):
    """Paths of the raw frames that the ``KEY`` has under this label."""
    if label not in KEY.get("frames", {}):
        pytest.skip(f"not on this machine: the frames {label}")
    return raw_frames(**KEY["frames"][label])


def published_flat_frames(name):
    """Paths of the raw lamp-on and lamp-off frames of a published set in ``PUBLISHED_FLATS``."""
    night, off, on = PUBLISHED_FLATS[name]
    return raw_frames(night, range(on, on + 20)), raw_frames(night, range(off, on))


def raw_pair(case, frame):
    """The raw object and sky image of a pair, and what step one has to know about them."""
    need(case.tree())  # its listfile says which frames are a pair
    paths = [need(case.raw(name)) for name in case.pairs[frame - 1]]
    headers = [fits.getheader(path) for path in paths]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # an unequal pair warns
        scale = sky_scale(*headers)
    read_noise, sky_read_noise = (READ_NOISE[header["NDR"]] for header in headers)
    known = dict(read_noise=read_noise, sky_read_noise=sky_read_noise, scale=scale)
    return *(read_image(path) for path in paths), known


def barycentric(headers):
    """Velocity of the telescope towards the star at mid exposure, one per raw header, km/s."""
    from astropy import units as u
    from astropy.coordinates import EarthLocation, SkyCoord
    from astropy.time import Time
    from astropy.utils import iers

    site = EarthLocation.from_geodetic(-70.6926 * u.deg, -29.0146 * u.deg, 2380 * u.m)
    star = SkyCoord(headers[0]["RA"], headers[0]["DEC"], unit=(u.hourangle, u.deg))
    start = Time([f"{h['DATE-OBS']}T{h['UT-STR']}" for h in headers], scale="utc", location=site)
    with (
        iers.conf.set_temp("auto_download", False),
        iers.conf.set_temp("iers_degraded_accuracy", "ignore"),
    ):
        middle = start + np.array([float(h["CXPTIME"]) for h in headers]) / 2 * u.s
        return star.radial_velocity_correction(obstime=middle).to_value(u.km / u.s)


@cache
def warp_set(case):
    """The files of the case's WARP calibration set."""
    return Calibration.from_dir(need(case.calibration_dir))


@cache
def flat(case):
    """WARP's master flat."""
    return read_image(need(warp_set(case).flat))


@cache
def slit_map(case):
    """Each pixel's echelle order (0 between the orders) and distance from the order centre."""
    orders = ApertureSet.load(warp_set(case).apdb_multihole)
    return (
        orders.apmask_array(low_lim=-30.0, upp_lim=30.0),
        orders.slitcoord_array(low_lim=-30.0, upp_lim=30.0),
    )


@lru_cache(maxsize=8)
def reference(case, frame, key, source="warp"):
    """The image of ``source`` after step ``key``, with WARP's variance and step-two mask.

    The last eight are kept, 70 MB each.
    """
    flux = read_image(need(case.product(key, source=source, frame=frame)))
    var = read_image(need(case.product("s2_noise", frame=frame))) ** 2
    mask = read_image(need(case.product("s2", frame=frame))) > 0
    return flux, var, mask


def vplot():
    """The shared plot style, ``qa/decanter_v2_validation/vplot.py``.

    One PNG per case and step, showing the step's before and after::

        vp = cases.vplot()
        fig, axes = vp.figure(ncols=2)
        ...
        vp.save(fig, cases.PLOTS, test=case.name, step="s1")
    """
    path = need(PLOTS.parent / "vplot.py")
    spec = importlib.util.spec_from_file_location("vplot", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module
