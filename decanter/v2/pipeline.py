"""The steps connected: raw frames in, calibrated spectra out.

:func:`reduce` takes frames through all of them::

    import decanter

    redux = decanter.reduce(
        "star.txt",  # the frames: a list file, a list of frames, or one frame
        raw="raw/2026_01_31",
    )
    redux.wavelength[163], redux.flux[163]  # the order with He I, [frame, row]

The flux is the number of photoelectrons that were detected in each row.
Divided by ``redux.blaze`` it is corrected for the blaze.

The headers of the frames say which calibration set they need. It comes from the
site of the WINERED team when it is not here yet, or you give one. It goes through
calibration steps one to seven once (:func:`calibrate`) and is kept for the next
run. Every frame then goes through
science steps one to ten alone (:func:`reduce_frame`), so a single image, an
epoch of a few frames and a time series are the same case::

    redux = decanter.reduce("WINA00000001.fits")  # one image, no sky frame
    redux = decanter.reduce(["WINA00000001.fits", "WINA00000002.fits"])  # an A and a B

In a list, each frame finds its sky frame by the nod positions, offsets and times
in the headers (:func:`pair_frames`).

Before that every raw frame, of the star and of the lamps, is corrected for the
nonlinear response of the detector and for its charge traps. Those remember the
light of hours, so all raw frames of the night should be in the folder of the
given ones. ``persistence=False`` leaves the second correction out, and
``nonlinearity=False, persistence=False`` both.

From the command line: :mod:`decanter.v2.night`.
"""

import hashlib
import logging
import os
import pickle
import re
import shutil
import tempfile
import threading
import traceback
import warnings
from concurrent.futures import ProcessPoolExecutor
from contextlib import nullcontext, suppress
from functools import partial
from multiprocessing import get_context, parent_process
from pathlib import Path
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from astropy.io import fits
from jax import jit
from scipy.interpolate import CubicSpline

from decanter.calib import Calibration
from decanter.calib.discover import _BUNDLED_FSR_TABLE
from decanter.calib.website import find_set, set_name
from decanter.io.fsr import load as load_fsr
from decanter.v2.archive import read_archive, read_archive_lamp
from decanter.v2.c1_frame_combination import SETTLED, frame_combination
from decanter.v2.c2_order_trace import GUESS, _order_mask, order_trace
from decanter.v2.c3_bad_pixel_map import _completed, bad_pixel_map
from decanter.v2.c4_master_flat import _for_starlight, master_flat
from decanter.v2.c5_rectification_map import SHAPE, rectification_map
from decanter.v2.c6_wavelength_solution import ARC_LINES, wavelength_solution
from decanter.v2.c7_dry_flat import WATER, dry_flat
from decanter.v2.io import read_image, read_step, write_step
from decanter.v2.noise import interpolated, sampling_factor, shared_noise
from decanter.v2.pairing import _pair
from decanter.v2.photoelectrons import blaze, under_star
from decanter.v2.r1_nonlinearity import nonlinearity
from decanter.v2.replay import night_of, replayed
from decanter.v2.s1_sky_subtraction import (
    GAIN,
    READ_NOISE,
    _exposure_time,
    sky_scale,
    sky_subtraction,
)
from decanter.v2.s2_cosmic_ray_mask import cosmic_ray_mask
from decanter.v2.s3_scattered_light import scattered_light
from decanter.v2.s4_flat_field import flat_field
from decanter.v2.s5_bad_pixels import bad_pixels
from decanter.v2.s6_rectification import rectification
from decanter.v2.s7_aperture import aperture
from decanter.v2.s8_optimal_extraction import optimal_extraction
from decanter.v2.s9_wavelength_calibration import OH_LINES, TELLURIC_LINES, wavelength_calibration
from decanter.v2.s10_order_trimming import order_trimming

log = logging.getLogger(__name__)

#: Calibrations are kept here from one run to the next, each set in a directory of its own.
#: The environment variable ``DECANTER_CACHE`` names another place.
CACHE = Path(os.environ.get("DECANTER_CACHE", Path.home() / ".cache" / "decanter"))
#: Free spectral range of every order of the three modes, vacuum Angstrom.
FREE_SPECTRAL_RANGE = {
    order: (row.lambda_min, row.lambda_max)
    for order, row in load_fsr(_BUNDLED_FSR_TABLE).items()
}
#: What each science step returns, by the names the arrays have in its step file.
RETURNS = {
    "r1": ("flux", "saturated"),
    "r2": ("flux", "var", "error"),
    **dict.fromkeys(("s1", "s2", "s3", "s4", "s5"), ("flux", "var", "mask")),
    "s6": ("flux", "var", "mask", "corr"),
    "s7": ("center",),
    "s8": ("flux", "var", "mask", "sky", "sky_var"),
    "s9": ("wavelength", "plane", "error"),
    "s10": (
        *("wavelength", "flux", "var", "mask", "corr"),
        *("trap_error", "blaze", "sky", "sky_var"),
    ),
}


class Reduction(NamedTuple):
    """What :func:`reduce` returns: the spectra of all frames, in the order the frames were given.

    The S frames of a plain list are sky frames only (:func:`pair_frames`) and have no row. The first
    four arrays are those of step ten, each ``{order: [frame, row]}``. A row is a detector row: the
    spectra have one sample for each pixel of the detector along the dispersion, no more, and were
    never resampled. In HIRES a sample is 1 / 150,000 of the wavelength in the middle of an order, in
    WIDE 1 / 60,000.

    **The flux is in photoelectrons**, those of the star that were detected in the row, without the sky.
    So an order is bright in its middle and four to six times fainter at its ends: the blaze is in it,
    as in the raw frame. ``blaze`` has it alone, and the spectrum without it, with its error, is::

        flux = redux.flux[163] / redux.blaze[163]
        error = np.sqrt(redux.var[163]) / redux.blaze[163]

    Do this before you compare frames: the two nods have different blazes, and the blaze moves a little
    with the star. What a pixel differs by from its neighbours has been corrected in both
    (:func:`~decanter.v2.photoelectrons.blaze`). The photoelectrons that the charge traps caught are
    counted as well, and those that they let go from earlier frames are not.

    **The error bars.** ``var`` is the whole variance of a row: the noise of the photoelectrons, also
    those of the sky, and of the read-out, and what the correction for the charge traps may be off by,
    squared. That is all there is to say about one row. Rows share parts of it, and there it matters
    what is asked:

    * **A sum, a mean, a line, a ratio of two bands.** Neighbouring rows share noise (``corr``), and all rows
      are off together by the error of the trap correction (``trap_error``). :func:`error_of_sum` works the
      error out, and for a fit :func:`covariance` makes the matrix, with ``var`` on its diagonal::

          errors = redux.var[163], redux.corr[163], redux.trap_error[163]
          error = decanter.error_of_sum(*errors, weight)  # of (weight * flux).sum(axis=1)

    * **One frame against others.** The noise, ``var - trap_error**2``, is new in every frame, and the trap
      error is the same in all of them: it does not go down with their number, and it is not in their
      scatter.

    The difference is large. The trap error is 1 to 2.5 % of the flux, and up to 6 % at the ends of the
    detector: one to four times the noise of a row. But it changes slowly along an order, so hardly anything
    of it is left when the spectrum is divided by its continuum: the depths of the star's lines are uncertain
    by up to 0.8 % of themselves, and what they change from frame to frame by 0.1 to 0.2 %. **The root of**
    ``var`` **is no error bar for a normalised spectrum. That of** ``var - trap_error**2`` **is.** With
    ``persistence=False`` the two are the same, and neither says that a star can lose a fifth of its light to
    the traps.

    On a bright star the noise, ``var - trap_error**2``, can be a little less than ``flux``. Neighbouring rows
    share some of it, so a single row has less than its photoelectrons say, and a sum of rows has the rest.

    **What no error bar has in it:**

    * A pattern of the detector that is the same in all frames at one nod. From row to row it is 0.15 to 0.45 %
      of the flux (three nights), and 0.25 to 0.6 % with ``persistence=False`` (five nights). It drops out when
      frames at one nod are compared, and it is what the mean of many frames ends up with.
    * A smooth curve along each order, new in every frame, because the star's profile is measured on the
      noisy frame itself: 0.1 to 0.3 % of the flux for a star with a signal to noise of 60 to 100 in a row
      (planted noise). It goes with the continuum.

    **The sky** that was subtracted under the star is ``sky``, on the same rows, in photoelectrons and with
    the blaze in it like ``flux``. It is summed over the slit with the weights of the star, so ``flux + sky``
    is what the star's spectrum would be without the subtraction.

    * With a sky frame it is that frame at the place of the star, times the ratio of the exposure times if
      they differ. In a nodded sequence that is the frame at the other nod, in an object-sky-object sequence
      the S frame next to it. What else fell there is in it too: the wings of the star at its other place, and
      with ``persistence=False`` the afterglow of the star where it stood before, up to a tenth of its light.
    * Without a sky frame it is the light of the slit beside the star, which step eight subtracts.

    The light between the orders, which has not come through the slit, is taken off it first (step three).
    Its wavelengths are those of the star. ``sky_var`` is its whole variance: the noise of the sky frame, which
    is a part of that in ``var``, and what the correction of that frame for the traps may be off by, squared.
    Its rows share more noise than those of the star, for which ``corr`` is: the error of 16 rows of sky is 1.1
    to 1.3 times what ``corr`` gives.
    """

    #: Vacuum wavelength of every row, Angstrom, at rest with respect to the air above the telescope.
    wavelength: dict
    #: The spectrum, photoelectrons in each row.
    flux: dict
    #: Its whole variance, photoelectrons squared.
    var: dict
    #: True on a row that is not a measurement.
    mask: dict
    #: Correlation of the noise of a row with the rows 1 to 21 further on, ``{order: [frame, lag]}``.
    corr: dict
    #: The part of the error that all rows and all frames have in common, in photoelectrons: what the flux is
    #: off by when the correction for the charge traps is off by its error. Its square is in ``var``. Zero
    #: with ``persistence=False``.
    trap_error: dict
    #: The blaze: how much of the star's light is detected in each row. ``flux / blaze`` is corrected for
    #: it. Its unit is that of the flat, where 1 is 10,000 ADU of lamp light in a pixel.
    blaze: dict
    #: The sky that was subtracted under the star, photoelectrons in each row.
    sky: dict
    #: Its whole variance.
    sky_var: dict
    #: The header of each object frame, as in its raw file.
    headers: list


def reduce(
    files,
    calibration=None,
    outdir=None,
    steps=("s10",),
    raw=None,
    workers=1,
    pair=True,
    nonlinearity=None,
    persistence=None,
):
    """All steps on one frame or on many: raw frames in, spectra out.

    Every frame is reduced alone, by :func:`reduce_frame`. Its Warnings are
    raised here, with the name of the frame in front. A frame that cannot be
    reduced does not stop the others: they are finished first, and then a
    ``RuntimeError`` names the frames that failed.

    Args:
        files: the path of a raw frame, or a list of them. For a list,
            :func:`pair_frames` finds the sky frame of each frame by the
            headers: A and B frames get each other, and the O frames of an
            object-sky-object sequence the S next to them, which is not
            reduced itself. To choose the sky frames yourself, give a list of
            pairs, ``(frame, sky frame)``, or a list file as WARP reads it,
            each line a frame and its sky frame. These are taken as they are,
            and a frame that stands alone in them is reduced without one.
        calibration: left out, it is the set that the headers of the frames name
            by their run, setting, mode and slit, as the WINERED team publishes
            it (:func:`~decanter.calib.website.find_set`). If it is not on this
            computer it is downloaded, once, to ``decanter.CACHE``. To choose it
            yourself, give what :func:`calibrate` takes, the directory of a WARP
            set or the raw lamp frames, or what it returned. It has to be of the
            set that the headers name. A set is calibrated on the first run and
            read from ``decanter.CACHE`` after that.
        outdir: directory for a tree as WARP lays it out, which the helium
            analysis reads. Frame ``i`` goes to ``<outdir>/<OBJECT>_NO<i>``
            (see :func:`reduce_frame`) and the Warnings to ``warnings.txt``. A
            frame that failed leaves no directory. ``outdir`` must hold no
            frames yet. Without it nothing is written.
        steps: labels of the step files to write as well, as in
            :func:`reduce_frame`.
        raw: directory in which the frames are looked for, when they are named
            without one. Such a name may leave out ``.fits``, as the names in a
            list file do; for those the default is the directory of the list
            file.
        workers: frames reduced at the same time, each in a process of its
            own, which takes up to 9 GB of memory. In a script, a call with
            more than one has to stand under ``if __name__ == "__main__":``,
            as in every Python program that starts processes.
        pair: with False every frame of a list of paths is reduced on its own.
        nonlinearity: every raw frame, of the star and of the lamps, is first
            corrected for the nonlinear response of the detector
            (:func:`~decanter.v2.nonlinearity`), unless this is False. What
            :func:`calibrate` returned was made with one setting or the other,
            which then holds for the frames too.
        persistence: what the detector's charge traps did to the frames is
            undone as well (:func:`~decanter.v2.persistence`), after the
            correction for nonlinearity, which it needs, unless this is False.
            The traps remember the light of hours, so all raw frames of the
            night are followed, also those of other stars and of the lamps: they
            have to be in the folder of the given ones. That takes a few seconds
            for each, and room for 72 MB per given frame in the folder for temporary
            files. Warnings name what is missing. How strong the traps are in the
            pixels under a star, its own afterglow says
            (:func:`~decanter.v2.afterglow.strength`), in all its frames in that
            folder, given or not. What the correction may be off by comes as
            ``trap_error``.

    Returns:
        A :class:`Reduction` with ``wavelength``, ``flux``, ``var``, ``mask``,
        ``trap_error``, ``blaze``, ``sky`` and ``sky_var``, each ``{order: [frame,
        row]}``, ``corr``, ``{order: [frame, lag]}``, and ``headers``.

    Raises:
        LookupError: the set that the headers name is neither on this computer
            nor on the site of the WINERED team.
        ValueError: the calibration is of another set than the headers name, or
            the frames need more than one. Nothing is reduced then.
        RuntimeError: some frames could not be reduced.
    """
    lines, messages = _lines(files, raw, pair)
    for message in messages:
        warnings.warn(message, stacklevel=2)
    asked = {"nonlinearity": nonlinearity, "persistence": persistence}
    asked = {step: on for step, on in asked.items() if on is not None}
    needed = _sets_of(lines)
    if calibration is None:
        if len(needed) != 1:
            found = (f"{name} for {len(of)}, from {of[0]} on" for name, of in needed.items())
            raise ValueError(
                "one call takes the frames of one calibration set. By their headers these need "
                f"{'; '.join(found) or 'none, because no frame can be read'}."
            )
        calibration = find_set(*needed, CACHE / "sets")
    if not isinstance(calibration, dict) or "c7" not in calibration:
        calibration = calibrate(calibration, **asked)
    for step, on in asked.items():
        if bool(calibration.get(step)) != on:
            raise ValueError(f"this calibration was made with {step}={not on}")
    for name, of in needed.items():
        if name != calibration["name"]:
            raise ValueError(
                f"the calibration is {calibration['name']}, but {len(of)} of the frames, from {of[0]} "
                f"on, need {name} by their headers. Leave the calibration out, and that set is taken."
            )
    if outdir is not None and any(Path(outdir).glob("*_NO*")):
        raise FileExistsError(f"{outdir} already holds frames")
    spectra, headers, failed = [], [], []
    night = nullcontext((lines, []))
    if calibration.get("persistence"):
        night = replayed(lines, calibration)
    with night as (raw, more):
        for message in more:
            messages.append(message)
            warnings.warn(message, stacklevel=2)
        results = _each_line(raw, workers, calibration, outdir, steps)
        for frames, (name, caught, error, result) in zip(lines, results, strict=True):
            log.info("%s %s", name, " ".join(path.stem for path in frames))
            for message in caught:
                messages.append(f"{name}: {message}")
                warnings.warn(messages[-1], stacklevel=2)
            if error:
                log.error(error)
                failed.append(f"{name}: FAILED, {error.splitlines()[-1]}")
            else:
                spectra.append(result[:-1])
                headers.append(result[-1])
    if outdir is not None:
        Path(outdir).mkdir(parents=True, exist_ok=True)
        text = "".join(f"{line}\n" for line in messages + failed)
        (Path(outdir) / "warnings.txt").write_text(text)
    if failed:
        count = f"{len(failed)} of {len(lines)} frames could not be reduced"
        raise RuntimeError("\n".join([count, *failed]))
    orders = spectra[0][0] if spectra else ()
    stacked = ({m: np.stack([frame[k][m] for frame in spectra]) for m in orders} for k in range(len(RETURNS["s10"])))
    return Reduction(*stacked, headers)


def _sets_of(lines):
    """The names of the calibration sets that the headers of these frames ask for, each with its frames."""
    frames = {}
    for path in sorted({path for line in lines for path in line}):
        with suppress(OSError):  # a frame that cannot be read is reported when its turn comes
            frames.setdefault(set_name(fits.getheader(path)), []).append(path.stem)
    return frames


def _lines(files, raw, pair):
    """``files`` as the lines of a list file: for each line the path of its frame, and of its sky
    frame if it has one. With them come the messages of :func:`~decanter.v2.pairing._pair`."""
    if isinstance(files, str | Path) and Path(files).suffix != ".fits":  # a list file
        raw = Path(files).parent if raw is None else raw
        files = [line.split()[:2] for line in Path(files).read_text().splitlines() if line.strip()]
    elif isinstance(files, str | Path):
        files = [files]

    def path(frame):
        name = str(frame)
        return Path("" if raw is None else raw) / (
            name if name.endswith(".fits") else name + ".fits"
        )

    files = list(files)
    if pair and all(isinstance(entry, str | Path) for entry in files):
        return _pair(path(frame) for frame in files)
    lines = [[entry] if isinstance(entry, str | Path) else entry for entry in files]
    return [tuple(path(frame) for frame in line) for line in lines], []


def _each_line(lines, workers, calibration, outdir, steps):
    """:func:`_reduce_line` on every line, in the order of the list: here, or in ``workers`` processes.

    The processes read the calibration from a file. Handed to them directly it goes into a pipe
    when a process starts, and if that process dies at once, as it does in a script without
    ``if __name__ == "__main__":``, Python waits at the pipe for ever instead of raising its error.
    """
    numbered = list(enumerate(lines, 1))
    if workers == 1:
        _share(calibration, outdir, steps)
        yield from map(_reduce_line, numbered)
    else:
        with tempfile.TemporaryDirectory() as folder:
            file = Path(folder) / "calibration.pickle"
            file.write_bytes(pickle.dumps(calibration))
            start, shared = get_context("spawn"), (file, outdir, steps)
            with ProcessPoolExecutor(workers, start, _share, shared) as pool:
                yield from pool.map(_reduce_line, numbered)


def _share(calibration, outdir, steps):
    """Keep what every line needs in the process that reduces lines."""
    global _SHARED
    if isinstance(calibration, Path):  # in one of the workers
        threading.Thread(target=_end_with_the_run, daemon=True).start()
        calibration = pickle.loads(calibration.read_bytes())
    _SHARED = calibration, outdir, steps


def _end_with_the_run():
    """End this worker when the process that started it has ended. Those of a run that was killed would
    otherwise wait for their next line for ever, and hold on to a gigabyte of memory each."""
    parent_process().join()
    os._exit(1)


def _reduce_line(numbered):
    """Reduce one line of the list. Returns its name, its Warnings, the traceback of what stopped
    it if anything did, and else its spectra and its header."""
    number, frames = numbered
    calibration, outdir, steps = _SHARED
    name, error, result = f"line {number}", None, None  # the header gives the object's name
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", UserWarning)
        try:
            header = fits.getheader(frames[0])
            name = f"{_object_name(header)}_NO{number}"
            folder = None if outdir is None else Path(outdir) / name
            spectra = reduce_frame(frames[0], calibration, *frames[1:], outdir=folder, steps=steps)
            result = *({m: np.asarray(a) for m, a in part.items()} for part in spectra), header
        except Exception:
            error = traceback.format_exc()
            if outdir is not None:
                shutil.rmtree(Path(outdir) / name, ignore_errors=True)  # whole, or not there
    return name, [str(w.message) for w in caught if w.category is UserWarning], error, result


def _object_name(header):
    """The name of the object as WARP writes it into the names of files."""
    return re.sub(r"[ '\"#/]", "_", str(header.get("OBJECT", "N/A")))


def calibrate(source, cache=None, rebuild=False, nonlinearity=True, persistence=True):
    """Calibration steps one to seven (``_c1`` to ``_c7``) for one calibration set, done once and kept.

    A set can be made from the raw lamp frames of a night::

        frames = {
            "flat_on": [...],  # paths: flat lamp on
            "flat_off": [...],  # flat lamp off
            "arc": [...],  # arc lamp
            "multihole": [...],  # flat lamp through the pinholes
        }
        calibration = decanter.calibrate(frames)

    or from a finished WARP set, as the WINERED archive has them. Such a set
    holds no raw frames. Its bad pixel map gets the pixels of odd response that
    step three finds in its flat, and the flat goes through the last move of
    step four, the fall at the ends of the slit, and through step seven. Its
    order traces and what is left of its arc frame go into steps five and six
    (:mod:`decanter.v2.archive`), and there is no step one.

    The result is kept in ``cache``, in a directory named after the set, as
    the step files ``<set>_c1.fits`` to ``<set>_c7.fits``. The next call reads
    it from there, as long as no input file and no file of the decanter
    package has changed, byte for byte. When one has, the set is calibrated
    again and the directory replaced. The first call returns what it has just
    written, read back, so that the first run and the later ones start from
    the same numbers. Anything in ``cache`` can be deleted at any time.

    Args:
        source: the raw frames, as above, in any order, or the directory of a
            WARP set.
        cache: directory in which calibrations are kept. The default is
            ``decanter.CACHE``: ``~/.cache/decanter``, or what the environment
            variable ``DECANTER_CACHE`` names.
        rebuild: calibrate again, whatever is kept.
        nonlinearity: correct the lamp frames for the nonlinear response of the
            detector first (:func:`~decanter.v2.nonlinearity`). The frames that
            are reduced with this calibration are then corrected as well. A
            published set has only the average of its lamp frames, the flat,
            which is corrected as if it were one frame. That is within 0.2 % of
            the flat of corrected frames, and the same for the whole night. The
            versions of a set with and without the two corrections are kept side
            by side.
        persistence: undo as well what the detector's charge traps did to the
            lamp frames (:func:`~decanter.v2.persistence`), after the correction
            for nonlinearity, which it needs. The other raw frames of that night
            have to be in the folder of the lamp frames. The flat of a published
            set stays as it is. With both False the raw frames are taken as they
            are, as WARP takes them.

    Returns:
        A dict for :func:`reduce` and :func:`reduce_frame`. ``"name"`` is the
        name the set has in the archive, from the headers, and
        ``"nonlinearity"`` and ``"persistence"`` the settings. ``"c2"`` to
        ``"c7"`` hold what each step returned, by the names of the arrays in
        its step file. The master frames of step one are in the step file only.
    """
    if persistence and not nonlinearity:
        raise ValueError("the correction for persistence needs that for nonlinearity: switch both off")
    cache = Path(CACHE if cache is None else cache)
    if isinstance(source, dict):
        build, name = _from_raw_frames, set_name(fits.getheader(source["flat_on"][0]))
        inputs = [(kind, Path(path)) for kind in sorted(source) for path in source[kind]]
        if persistence:
            inputs += [("night", path) for path in night_of(path for _, path in inputs)]
    else:
        build, name, inputs = _from_archive, Path(source).resolve().name, _files(source)
    inputs, code = _digest(inputs), _digest(_files(Path(__file__).parents[1]))
    folder = cache / (f"{name}_{inputs[:10]}" + ("_r2" if persistence else "_r1" * nonlinearity))
    stamp = inputs[:20] + code[:20]
    if rebuild or not _kept(folder, stamp):
        calibration = build(source, nonlinearity, persistence)
        cache.mkdir(parents=True, exist_ok=True)
        new = Path(tempfile.mkdtemp(prefix=f"{folder.name}.", dir=cache))
        for label, arrays in calibration.items():
            if label != "name":
                path = write_step(new, calibration["name"], label, **arrays)
                fits.setval(path, "MADEFROM", value=stamp, comment="input files and decanter")
        if rebuild or not _kept(folder, stamp):  # no other process has made it meanwhile
            shutil.rmtree(folder, ignore_errors=True)
            new.rename(folder)  # all files at once: nobody ever reads half a set
        else:
            shutil.rmtree(new)
    log.info("calibration in %s", folder)
    name = _kept(folder, stamp)
    steps = ("c2", "c3", "c4", "c5", "c6", "c7")
    kept = {c: read_step(folder, name, c) for c in steps}
    return {"name": name, "nonlinearity": nonlinearity, "persistence": persistence, **kept}


def _files(directory):
    """Every file under ``directory`` with its name in it, but for hidden files and Python's cache."""
    paths = sorted(path for path in Path(directory).rglob("*") if path.is_file())
    left_out = lambda path: path.name.startswith(".") or "__pycache__" in path.parts  # noqa: E731
    return [(path.relative_to(directory).as_posix(), path) for path in paths if not left_out(path)]


def _digest(files):
    """One hash of the names and of the bytes of ``files``, ``[(name, path), ...]``."""
    digest = hashlib.sha256()
    for name, path in files:
        digest.update(name.encode() + path.read_bytes())
    return digest.hexdigest()


def _kept(folder, stamp):
    """The name of the set that ``calibrate`` wrote to ``folder`` with this stamp, or None."""
    paths = list(folder.glob("*_c6.fits"))
    if len(paths) == 1 and fits.getheader(paths[0]).get("MADEFROM") == stamp:
        return paths[0].name.removesuffix("_c6.fits")
    return None


def _start(path):
    """When an exposure started, to sort by."""
    header = fits.getheader(path)
    return header["DATE-OBS"], header["UT-STR"]


def _from_raw_frames(source, nonlinearity, persistence):
    """Steps one to seven on the raw frames of a night."""
    masters = {}
    # the first lamp-on frames of the night are the unsettled ones
    lines = [tuple(sorted(map(Path, paths), key=_start)) for paths in source.values()]
    with replayed(lines) if persistence else nullcontext((lines, [])) as (raw, messages):
        for message in messages:
            warnings.warn(message, stacklevel=3)
        for kind, paths in zip(source, raw, strict=True):
            frames = np.stack([_open(path, nonlinearity)[0] for path in paths])
            read_noise = READ_NOISE[fits.getheader(paths[0])["NDR"]]
            missing = SETTLED if kind == "flat_on" else None
            parts = jit(frame_combination)(frames, read_noise=read_noise, max_missing=missing)
            of_kind = (f"{kind}_{part}" for part in ("var", "mask", "scale", "used", "scatter"))
            masters.update(zip((kind, *of_kind), parts, strict=True))
    header = fits.getheader(source["flat_on"][0])
    mode = header["INSTMODE"]

    trace, order_mask = jit(order_trace)(masters["multihole"], GUESS[mode])
    flat_on, flat_off, arc = (masters[kind] for kind in ("flat_on", "flat_off", "arc"))
    bad = jit(bad_pixel_map)(flat_on, flat_off, masters["flat_off_scatter"])
    flat = jit(master_flat)(flat_on, flat_off, bad, order_mask)
    x, y, strip_trace, row, scale = jit(rectification_map)(arc, trace, SHAPE[mode])

    # the lamp goes through science steps four to six, and its strips into step six
    lamp = jit(flat_field)(arc, masters["arc_var"], masters["arc_mask"] | bad, flat)
    flux, _, mask, _ = jit(rectification)(*jit(bad_pixels)(*lamp), x, y)
    solution, line_row, line_weight = jit(wavelength_solution)(flux, mask, row, ARC_LINES[mode])
    dry, water, water_error = jit(dry_flat)(flat, x, y, solution, WATER[mode])
    return {
        "name": set_name(header),
        "c1": masters,
        "c2": dict(trace=trace, order_mask=order_mask),
        "c3": dict(mask=bad),
        "c4": dict(flat=flat),
        "c5": dict(x=x, y=y, trace=strip_trace, row=row, scale=jnp.atleast_1d(scale)),
        "c6": dict(wavelength=solution, line_row=line_row, line_weight=line_weight),
        "c7": dict(flat=dry, water=jnp.array([water, water_error])),
    }


def _from_archive(directory, nonlinearity, persistence):
    """Steps five to seven on a finished WARP set, whose flat, bad pixels and trace stand for the others."""
    files = Calibration.from_dir(directory)
    header = fits.getheader(files.flat)
    mode = header["INSTMODE"]
    trace, arc = read_archive(directory)
    x, y, strip_trace, row, scale = jit(rectification_map)(arc, trace, SHAPE[mode])
    flux, mask, lamp_row = read_archive_lamp(directory)
    lamp, line_row, line_weight = jit(wavelength_solution)(flux, mask, lamp_row, ARC_LINES[mode])
    # the lamp spectra are WARP's, on rows of their own
    solution = {
        m: jnp.interp(row[m], lamp_row[m], lamp[m], left="extrapolate", right="extrapolate")
        for m in row
    }
    flat = read_image(files.flat)
    if nonlinearity:  # as one frame: 1 is 10,000 ADU, and the header is that of the first lamp frame
        flat = _open((1e4 * flat, header), nonlinearity)[0] / 1e4
    flat = jit(_for_starlight)(flat)
    dry, water, water_error = jit(dry_flat)(flat, x, y, solution, WATER[mode])
    return {
        "name": set_name(header),
        "c2": dict(trace=trace, order_mask=_order_mask(trace)),
        "c3": dict(mask=jit(_completed)(read_image(files.static_bp_mask) != 0, flat)),
        "c4": dict(flat=flat),
        "c5": dict(x=x, y=y, trace=strip_trace, row=row, scale=jnp.atleast_1d(scale)),
        "c6": dict(wavelength=solution, line_row=line_row, line_weight=line_weight),
        "c7": dict(flat=dry, water=jnp.array([water, water_error])),
    }


def reduce_frame(obj, calibration, sky=None, outdir=None, steps=("s10",)):
    """Science steps one to ten (``_s1`` to ``_s10``) on one frame.

    :func:`reduce` calls this for every frame. Called by hand it takes arrays
    as well as files, and ``jax.grad`` goes through it.

    Without ``sky`` the frame is reduced on its own: step three then also takes
    out the light the star scatters, and step eight the background beside the
    star.

    A Warning is raised, and the frame still reduced, when

    * the two frames were not exposed for the same time. The sky frame is then
      scaled (:func:`~decanter.v2.s1_sky_subtraction.sky_scale`);
    * both frames have the same letter in ``NODPOS``, because the star is then
      subtracted from itself;
    * the calibration is not of the set that the frame's header names;
    * the star is saturated, unless the calibration was made with
      ``nonlinearity=False``. The rows of the spectrum in which one of the three
      middle pixels of the star is saturated are flagged;
    * the telluric lines give the wavelengths to worse than 0.3 km/s, because
      there is hardly any star in the frame. When no line at all can be
      measured, the wavelengths are the arc lamp's;
    * no row of an order is a measurement, as in a pair without a star. The
      files of such an order hold zeros, with every sample flagged.

    Without the corrections for nonlinearity and persistence, which WARP does not
    have, on eight nights in the three modes, 892 frames, the wavelengths agree with
    those of v1.1.1 to 0.2 km/s (median of a night). In their unit, ADU after the
    flat, the flux is 7 to 8 % above WARP's and v1.1.1's, whose window cuts off
    the wings of the star. Between two exposures at one nod, bands of 0.75 A
    scatter 0.89 to 0.96 times as much as theirs in HIRES. In WIDE they scatter
    as much, because WARP and v1.1.1 smooth their spectra over 1.5 detector rows
    there and such a band is 4 rows wide; smoothed alike, v2 scatters 0.96 times
    as much. The scatter of single rows is 1.00 to 1.05 times the error bar, and
    that of sums of 16 rows 1.02 to 1.14 times (:func:`~decanter.error_of_sum`),
    on five nights without the two corrections and three with them, once shifts
    of the lines are taken out.

    A frame takes about 8 s. Each step is compiled on its own by JAX, once for
    each shape of its input. All orders of all modes have the same shape, so
    that costs a process a few seconds on its first frame and nothing after.
    Headers are read and Warnings raised outside of the compiled steps.
    ``jax.grad`` goes through this function, from the raw pixels and from the
    calibration to the final spectrum: give the frames as ``(image, header)``
    for that. Only the range that step ten cuts out has to be known
    beforehand, so the wavelengths of the calibration cannot be the variable.

    Args:
        obj: raw object frame: the path of its file, or ``(image, header)``.
        calibration: from :func:`calibrate`, made with ``persistence=False``: what
            the charge traps did to one frame cannot be told without the other
            frames of the night. :func:`reduce` follows those.
        sky: raw sky frame, given in the same way: the star at the other nod
            position, or off the slit. None for a frame reduced on its own.
        outdir: directory for the files of this frame, for a night
            ``<tree>/<OBJECT>_NO<line>``. Without it nothing is written. The
            spectra go where the helium analysis reads them,
            ``onedspec/VAC_flux/fsr1.30/<directory>_m<order>_fsr1.30_VAC.fits``,
            each on an even wavelength grid, the same for every frame of a
            calibration set, with as many samples as there are rows: the flux
            in the first HDU, in photoelectrons, and ``ERROR``, the root of the
            whole variance, and ``MASK`` in the next two. The one after that,
            ``CORR``, says how much noise a sample shares with the ones 1 to 21
            further on; :func:`~decanter.error_of_sum` takes it with ``ERROR**2``.
            Then come ``BLAZE``, ``SKY``, ``SKY_ERROR`` and ``TRAP_ERROR``. The last
            one is not there with ``persistence=False``. WARP's files, which have the
            same names, hold flat-fielded ADU: that is flux over ``BLAZE`` over the
            ``GAIN`` of the header. The samples are the rows read once more, with a
            cubic spline; the rows themselves are in ``<frame>_s10.fits``. In the
            header of the raw frame ``GAIN`` and ``UNITS`` are changed, and added are
            ``BUNIT``, ``CALIBSET``, ``SKYFRAME``, ``SKYSCALE`` and step nine's
            shift against the arc lamp, ``VELSHIFT`` and ``VELERROR``.
        steps: labels of the step files to write too, ``<frame>_s10.fits`` by
            default. The files of steps one to six take 0.4 GB. With a label
            of the sky frame (``"sky_s4"``, ``"sky_s5"``, ``"sky_s6"``,
            ``"sky_s8"``, ``"sky_s9"`` or ``"sky_s10"``) the sky frame goes
            through those steps as well and gets its wavelengths from its OH
            lines. It has no step seven, because it is read at the place of
            the star. ``"r2"`` and ``"sky_r2"`` are the raw frames corrected for
            nonlinearity and persistence. With ``persistence=False`` there are
            ``"r1"`` and ``"sky_r1"`` instead, corrected for nonlinearity only.

    Returns:
        ``(wavelength, flux, var, mask, corr, trap_error, blaze, sky, sky_var)``,
        the same as in a :class:`Reduction`, for one frame. The first four
        are the output of step ten, each ``{order: [row]}``: the vacuum wavelength
        of every row in Angstrom, at rest with respect to the air above the
        telescope and falling along the array; the photoelectrons detected in the
        row; their variance; and True on a row that is not a measurement. There is one
        row for each detector row, never resampled. ``corr``, ``{order: [lag]}``,
        is the correlation of the noise of a row with the rows 1 to 21 further
        on. ``var`` and ``corr`` are step eight's and step six's with the noise
        that neighbouring rows share besides
        (:func:`~decanter.v2.noise.shared_noise`), and ``var`` has the square of
        ``trap_error`` in it. That, ``{order: [row]}``, is what the flux is off by when
        the correction for the charge traps is off by its error. All frames have it in
        common, and it is zero with ``persistence=False``. The error of a sum or a mean
        of rows needs all three (:func:`~decanter.error_of_sum`). ``blaze``,
        ``{order: [row]}``, is what to divide the flux by to correct it for the
        blaze (:func:`~decanter.v2.photoelectrons.blaze`). ``sky`` and ``sky_var`` are
        the sky that was subtracted under the star and its variance.
    """
    linear, freed = calibration.get("nonlinearity"), calibration.get("persistence")
    image, header, var, trap_error, saturated = _open(obj, linear)
    name = header["FRAMEID"]
    if freed and var is None:
        raise ValueError(
            "what the charge traps did to a frame cannot be told without the other frames of the "
            "night: use decanter.reduce, or a calibration made with persistence=False"
        )
    if set_name(header) != calibration["name"]:
        _warn(
            f"{name} belongs to {set_name(header)}, but the calibration is {calibration['name']}: "
            "its orders may lie many pixels away on the detector. Leave the calibration out, and "
            "decanter.reduce takes the set that belongs to the frames."
        )
    out, cards = {}, {"PIPELINE": "decanter v2", "CALIBSET": calibration["name"]}
    cards |= {"BUNIT": "electron", "UNITS": "electrons", "GAIN": (GAIN, "photoelectrons per ADU")}
    if linear:
        cards["NONLIN"] = True, "nonlinearity corrected (_r1)"
    if freed:  # the image has been through both steps
        out["r2"] = image, var, trap_error
        cards["PERSIST"] = True, "persistence corrected (_r2)"
    elif linear:
        out["r1"] = image, saturated
    read_noise = READ_NOISE[header["NDR"]]
    if sky is None:
        frame = jit(sky_subtraction)(image, read_noise=read_noise, var=var)
    else:
        sky_image, sky_header, sky_var, sky_trap_error, sky_saturated = _open(sky, linear)
        if linear:
            saturated = saturated | sky_saturated
        if freed:
            out["sky_r2"] = sky_image, sky_var, sky_trap_error
        elif linear:
            out["sky_r1"] = sky_image, sky_saturated
        if header["NODPOS"][0] == sky_header["NODPOS"][0] != "N":  # N as in "NA"
            _warn(
                f"{name} and its sky frame {sky_header['FRAMEID']} were both taken at nod position "
                f"{header['NODPOS'][0]}: the star is subtracted from itself."
            )
        scale, sky_read_noise = sky_scale(header, sky_header), READ_NOISE[sky_header["NDR"]]
        cards |= {"SKYFRAME": sky_header["FRAMEID"], "SKYSCALE": (scale, "factor on SKYFRAME")}
        noise = dict(read_noise=read_noise, sky_read_noise=sky_read_noise, var=var, sky_var=sky_var)
        frame = jit(sky_subtraction)(image, sky_image, scale=scale, **noise)
        sky_flux, sky_var, _ = jit(sky_subtraction)(sky_image, read_noise=sky_read_noise, var=sky_var)
        if freed:  # both frames are off by the same share of their correction
            trap_error = trap_error - scale * sky_trap_error

    out["s1"] = frame
    bad, flat = calibration["c3"]["mask"], calibration["c7"]["flat"]
    out["s2"] = frame = jit(cosmic_ray_mask)(*frame, bad, flat)
    if saturated is not None and not isinstance(saturated, jax.core.Tracer):
        if saturated.sum() > 100:  # cosmic rays and hot pixels make ten at most
            _warn(
                f"{name}: {saturated.sum()} pixels are saturated. The rows of the spectrum in which "
                "they are the star's are flagged."
            )
    order_mask, alone = calibration["c2"]["order_mask"], {"degree": 2, "channels": None}
    level = jit(scattered_light, static_argnames=("degree", "channels"))
    seen = dict(background=sky is None, saturated=saturated, trap_error=trap_error)
    if sky is None:
        out["s3"] = frame = level(*frame, order_mask, **alone)
    else:
        mask, out["s3"] = frame[2], level(*frame, order_mask)
        frame = out["s3"]
        # what was subtracted: the light of the sky frame, with the hits found in the pair
        flux, var, _ = level(sky_flux, sky_var, mask, order_mask, **alone)
        off = None if sky_trap_error is None else scale * sky_trap_error
        seen["sky"] = scale * flux, scale**2 * var, off, sampling_factor(sky_header)
    out |= _to_spectra(frame, calibration, TELLURIC_LINES, sampling_factor(header), **seen)
    if sky is not None and any(label.startswith("sky") for label in steps):
        frame, center = (sky_flux, sky_var, mask), out["s7"][0]
        of_it = dict(sampling=sampling_factor(sky_header), trap_error=sky_trap_error)
        of_sky = _to_spectra(frame, calibration, OH_LINES, center=center, **of_it)
        out |= {f"sky_{label}": arrays for label, arrays in of_sky.items()}

    _, plane, error = out["s9"]
    if not isinstance(error, jax.core.Tracer) and error[0] > 0.3:
        _warn(
            f"{name}: its telluric lines give the wavelengths to {error[0]:.1f} km/s only. "
            "Is there a star in this frame?"
        )
    empty = [
        m for m, bad in out["s8"][2].items() if not isinstance(bad, jax.core.Tracer) and bad.all()
    ]
    if empty:
        _warn(
            f"{name}: no row of order{'s' * (len(empty) > 1)} {', '.join(map(str, empty))} is a "
            "measurement. In the files such an order is zero, with every sample flagged."
        )
    if outdir is not None:
        for label in steps:
            if sky is not None or not label.startswith("sky"):
                names = RETURNS[label.removeprefix("sky_")]
                arrays = dict(zip(names, out[label], strict=True))
                if not freed:  # it is zero
                    arrays.pop("trap_error", None)
                if label.startswith("sky"):  # nothing was subtracted from the sky frame
                    arrays = {name: a for name, a in arrays.items() if not name.startswith("sky")}
                write_step(outdir, name, label, **arrays)
        cards["VELSHIFT"] = float(plane[0]), "of the lines against the arc lamp (km/s)"
        cards["VELERROR"] = float(error[0]), "error of VELSHIFT (km/s)"
        header = header.copy()
        header.update(cards)
        _write_spectra(Path(outdir), header, out, calibration["c6"]["wavelength"])
    return out["s10"]


def _warn(message):
    """Raise a Warning that points at the line that called :func:`reduce_frame`."""
    warnings.warn(message, stacklevel=3)


def _open(frame, correct):
    """Image, header, variance, error of the trap correction and saturated pixels of a raw frame, from
    its path or as they are. With ``correct`` the image goes through step ``_r1``. A frame of
    :func:`~decanter.v2.replay.replayed` has been through that and step ``_r2``, and only such a frame
    has a variance and a trap correction yet."""
    if isinstance(frame, str | Path):
        header = fits.getheader(frame)
        if "PERSIST" in header:
            flux, var, trap_error, saturated = (read_image(frame, k) for k in range(4))
            return flux, header, var, trap_error, saturated != 0
        frame = read_image(frame), header
    if len(frame) == 5 or not correct:
        return *frame, *(None,) * (5 - len(frame))
    image, header = frame
    image, saturated = jit(nonlinearity)(image, header["NDR"], _exposure_time(header))
    return image, header, None, None, saturated


def _to_spectra(
    frame,
    calibration,
    lines,
    sampling=1.0,
    center=None,
    background=False,
    saturated=None,
    trap_error=None,
    sky=None,
):
    """Steps four to ten on one image: the output of each step under its label.

    Without ``center`` step seven looks for the star. A sky frame gets the place of the star. ``sky`` is
    what was subtracted from ``frame``: the image, its variance, its trap error and its
    :func:`sampling_factor`. A trap error is an image here, and in the spectra (``"trap_error"``, of the
    star and of the sky) what they change by when it is added to the frame. Between steps nine and ten
    the error bars get the noise that the rows share (``"noise"``), and what was ADU up to there becomes
    photoelectrons.
    """
    trace, solution = calibration["c5"]["trace"], calibration["c6"]["wavelength"]
    flat, x, y = calibration["c7"]["flat"], calibration["c5"]["x"], calibration["c5"]["y"]
    image, out = frame, {}
    out["s4"] = frame = jit(flat_field)(*frame, flat)
    out["s5"] = frame = jit(bad_pixels)(*frame)
    out["s6"] = flux, var, mask, corr = jit(rectification)(*frame, x, y)
    if center is None:
        center = {m: jit(aperture)(flux[m], mask[m], trace[m]) for m in trace}
        out["s7"] = (center,)
    extract = jit(optimal_extraction, static_argnames="background")

    def strips(flux, var, off=0.0):  # steps four to six on another image, with the same bad pixels
        frame = flux + jnp.nan_to_num(off), var, image[2]
        flux, var, *_ = jit(rectification)(*jit(bad_pixels)(*jit(flat_field)(*frame, flat)), x, y)
        return {m: (flux[m], var[m]) for m in trace}

    under, subtracted, sky_sampling = dict.fromkeys(trace, ()), None, sampling
    if sky is not None:  # what was subtracted, for the weights of the star
        *subtracted, sky_off, sky_sampling = sky
        under = strips(*subtracted)
    spectra = {
        m: extract(flux[m], var[m], mask[m], trace[m], center[m], background, *under[m])
        for m in trace
    }
    if saturated is not None:
        for m in trace:
            where = saturated, x[m], y[m], trace[m] + center[m]
            spectra[m] = jit(_without_saturated_rows)(spectra[m], *where)
    out["s8"] = flux, var, mask, sky, sky_var = _split(spectra)
    if trap_error is None:
        trap_error = sky_trap_error = {m: jnp.zeros_like(flux[m]) for m in trace}
    else:  # steps four to eight once more, with the same variance, mask and place of the star
        changed = strips(*image[:2], trap_error)
        if subtracted is not None:
            under = strips(*subtracted, sky_off)
        _, strip_var, strip_mask, _ = out["s6"]
        trap_error, sky_trap_error = {}, {}
        for m in trace:
            strip = changed[m][0], strip_var[m], strip_mask[m], trace[m], center[m]
            moved, _, _, moved_sky, _ = extract(*strip, background, *under[m])
            trap_error[m] = jnp.where(mask[m], 0.0, moved - flux[m])
            sky_trap_error[m] = jnp.where(mask[m], 0.0, moved_sky - sky[m])
    out["trap_error"] = trap_error, sky_trap_error
    out["s9"] = wavelength, _, _ = jit(wavelength_calibration)(
        flux, var, mask, corr, solution, lines
    )
    # photoelectrons in one count of the flat-fielded spectrum: the blaze that step four took out goes back in
    level = {m: jit(blaze)(flat, x[m], y[m], trace[m] + center[m]) for m in trace}
    electrons = {m: GAIN * level[m] for m in trace}
    out["blaze"] = level, electrons
    share = jit(shared_noise)
    sky_var = {m: share(sky[m], sky_var[m], mask[m], corr[m], sky_sampling)[0] for m in trace}
    noise = {m: share(flux[m], var[m], mask[m], corr[m], sampling, level[m]) for m in trace}
    var, corr = _split(noise)
    out["noise"] = var, corr, sky_var
    final = {}
    for m, n in electrons.items():
        kept = partial(
            order_trimming, free_spectral_range=FREE_SPECTRAL_RANGE[m], reference=solution[m]
        )
        whole, sky_whole = var[m] + trap_error[m] ** 2, sky_var[m] + sky_trap_error[m] ** 2
        spectrum = kept(wavelength[m], n * flux[m], n**2 * whole, mask[m])
        others = kept(n * trap_error[m], level[m], n * sky[m], n**2 * sky_whole)
        final[m] = *spectrum, corr[m], *others
    out["s10"] = _split(final)
    return out


def _without_saturated_rows(spectrum, saturated, x, y, star):
    """What step eight returned for an order, with the rows flagged in which one of the three middle
    pixels of the star is ``saturated``. ``x`` and ``y`` say where on the detector the pixels lie."""
    flux, var, mask, sky, sky_var = spectrum
    rows = under_star(saturated, x, y, star, 1).any(axis=1)
    flux, var, sky, sky_var = (jnp.where(rows, 0.0, a) for a in (flux, var, sky, sky_var))
    return flux, var, mask | rows, sky, sky_var


def _split(per_order):
    """``{order: (a, b, ...)}`` as ``({order: a}, {order: b}, ...)``."""
    return tuple(
        dict(zip(per_order, arrays, strict=True))
        for arrays in zip(*per_order.values(), strict=True)
    )


def _write_spectra(outdir, header, out, solution):
    """Write each order to its own file, on an even grid, where the helium analysis looks for it.

    The grid covers the rows that step ten keeps, at their arc-lamp wavelengths, with as many samples,
    so it is the same for every frame of a calibration set. The spectrum is read there with a cubic
    spline, once.
    Rows that are not a measurement are filled in from their neighbours, because the analysis
    does not know about the mask, and flagged. An order without a single good row stays zero.
    A sample between two rows is their average in part, so its noise is a little lower than theirs
    and has more in common with that of the next sample.
    """
    (flux, _, mask, sky, _), wavelength, traps = out["s8"], out["s9"][0], out["trap_error"]
    (var, corr, sky_var), (level, electrons) = out["noise"], out["blaze"]
    folder = outdir / "onedspec" / "VAC_flux" / "fsr1.30"
    folder.mkdir(parents=True, exist_ok=True)
    for m, lamp in solution.items():
        kept, *_ = order_trimming(lamp, lamp, lamp, lamp, FREE_SPECTRAL_RANGE[m])
        grid = np.linspace(kept.min(), kept.max(), kept.size)
        rising = np.argsort(wavelength[m])
        lam, bad, n = (np.asarray(a[m])[rising] for a in (wavelength, mask, electrons))
        rows = [np.asarray(a[m])[rising] for a in (flux, sky, *traps, var, sky_var)]
        if not bad.all():
            rows = [np.interp(lam, lam[~bad], a[~bad]) for a in rows]
        f, under, off, under_off = (CubicSpline(lam, n * a)(grid) for a in rows[:4])
        lower, shared = interpolated(np.asarray(corr[m]))
        v, under_v = (lower * np.interp(grid, lam, n**2 * a) for a in rows[4:])
        images = {
            "ERROR": np.sqrt(v + off**2),
            "MASK": np.interp(grid, lam, bad) > 0,
            "CORR": shared,
            "BLAZE": np.interp(grid, lam, np.asarray(level[m])[rising]),
            "SKY": under,
            "SKY_ERROR": np.sqrt(under_v + under_off**2),
        }
        if "PERSIST" in header:
            images["TRAP_ERROR"] = off
        header["CTYPE1"], header["CUNIT1"] = ("LINEAR", "vacuum wavelength"), "Angstrom"
        header["CRVAL1"], header["CRPIX1"], header["CDELT1"] = grid[0], 1.0, grid[1] - grid[0]
        hdus = [fits.PrimaryHDU(f.astype(np.float32), header)]
        for name, image in images.items():
            kind = np.uint8 if image.dtype == bool else np.float32
            hdus.append(fits.ImageHDU(image.astype(kind), name=name))
        path = folder / f"{outdir.name}_m{m}_fsr1.30_VAC.fits"
        fits.HDUList(hdus).writeto(path, overwrite=True)
