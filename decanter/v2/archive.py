"""Read a finished WARP calibration set for the v2 steps.

The sets in the WINERED archive hold finished products, not raw frames. Their
flat and bad-pixel map are plain images (:func:`decanter.v2.io.read_image`).
The order trace and the fit of the lamp lines are in IRAF databases, and of the
arc frame only the extracted spectra are left. :func:`read_archive` returns
what calibration step five, ``rectification_map``, needs in place of the arc
frame, and :func:`read_archive_lamp` what step six, ``wavelength_solution``,
needs.
"""

import numpy as np
from astropy.io import fits

from decanter.calib import Calibration
from decanter.calib.aperture import ApertureSet
from decanter.io import iraf_fc
from decanter.v2.io import read_image

#: Detector rows between which the lines are painted, and rows from one to the next.
FIRST, LAST, SPACING = 500, 1750, 60


def read_archive(directory, orders=None):
    """The order trace of a WARP calibration set, and an image to use as its arc frame.

    WARP fits a curve to the trace of each order alone, and at the ends of some
    orders it runs 0.2 to 1 pixel off. Here the orders are tied together, as in
    step two: one surface, of degree five in 1 / order and in ``y``, goes
    through all of WARP's traces and leaves out the parts more than 0.15 pixels
    away from it. On bright stars of seven sets the tied trace follows the
    light to 0.04 pixels (rms) near the ends of the orders and to 0.02 between
    them, WARP's own to 0.07 and 0.03. In the three outermost orders on either
    side both are good to 0.1.

    The set also keeps WARP's fit of its lamp frame: for each order, a surface
    that gives the rectified row of every detector pixel. The image has a line
    every 60 rows along that surface, so its lines lean as WARP found the lamp
    lines to lean. ``rectification_map`` takes one number from them, the angle
    of the slit; the shape of the lines over the detector is its own, and the
    wave that WARP's surfaces leave between the nod positions does not come
    along.

    The lines are painted between rows 500 and 1750 only, where most lamp lines
    are. There the angle agrees with the lamp frame to 60 m/s, as the
    wavelength difference it makes between the nod positions, in the eight sets
    whose lamp frame is known: six in HIRES-Y, one in HIRES-J (over the orders
    WARP traced on the centre of the slit) and one in WIDE. Nearer the ends of
    an order WARP's surfaces run off by more than 1,000 m/s.

    Args:
        directory: the calibration set, with ``input_files.txt`` in it.
        orders: the orders to read, if not all.

    Returns:
        ``(trace, arc)``: ``trace`` is ``{order: x(y)}``, the order centres
        counted from zero (WARP counts from one), and ``arc`` is the image,
        ``[y, x]``, with lines 1,000 ADU high.
    """
    _, trace, rectified_row = _open(directory, orders)
    arc = np.zeros((2048, 2048))
    y, x = np.indices(arc.shape)
    for order, centre in trace.items():
        lit = np.abs(x - centre[:, None]) < 33
        row = rectified_row(order, x[lit], y[lit])
        from_line = (row - FIRST) % SPACING - SPACING / 2
        arc[lit] = 1000 * np.exp(-(from_line**2) / 2) * ((row > FIRST) & (row < LAST))
    return trace, arc


def read_archive_lamp(directory):
    """The arc spectra of a WARP calibration set, and the detector row of each of their samples.

    WARP extracted the spectra from its own rectified orders. Their rows are
    not detector rows: in HIRES-Y they wander from them by up to 0.7 rows
    (1,400 m/s) in the middle of an order and by 2.5 near its ends. Step six
    needs detector rows, counted where a line crosses the trace, and WARP's
    surfaces tell them.

    The solution step six finds on these spectra holds for step five's map of
    the same set as well, because both count rows on the same trace. It only
    has to be read off at the rows of that map, as :func:`decanter.v2.calibrate`
    does.

    The spectra end up to eight rows before the detector does. The straight
    line on from there is within 20 m/s of the solution.

    Args:
        directory: the calibration set, with ``input_files.txt`` in it.

    Returns:
        ``(flux, mask, row)``, each ``{order: array}``: the spectrum as a strip
        one column wide, ``[sample, 1]``, its mask (nothing is masked), and the
        detector row, from zero, at which each sample crosses the trace that
        :func:`read_archive` returns.
    """
    calibration, trace, rectified_row = _open(directory)
    spectra = dict(zip(trace, read_image(calibration.comp), strict=True))
    step = fits.getheader(calibration.comp)["CDELT1"]  # rectified rows per sample
    y = np.arange(2048)
    flux, row = {}, {}
    for order, centre in trace.items():
        flux[order] = spectra[order][:, None]
        on_trace = rectified_row(order, centre, y)
        # beyond the detector the rows go on at the same pace
        ends = (np.r_[on_trace[0] - 99, on_trace, on_trace[-1] + 99], np.r_[-99, y, 2146])
        row[order] = np.interp(step * np.arange(len(flux[order])), *ends)
    return flux, {m: np.zeros(f.shape, bool) for m, f in flux.items()}, row


def _open(directory, orders=None):
    """The set, its tied traces, and WARP's surfaces as ``rectified_row(order, x, y)``, all from zero."""
    calibration = Calibration.from_dir(directory)
    apertures = ApertureSet.load(calibration.apdb_multihole)
    orders = list(apertures.echelle_orders if orders is None else orders)
    warp = np.stack([apertures.apertures[m].trace_x - 1.0 for m in orders])
    # WARP cuts an order out from 100 columns before its own trace, and counts from one
    first = {m: max(int(centre[0] + 1 - 100), 1) for m, centre in zip(orders, warp, strict=True)}

    def rectified_row(order, x, y):
        surface = iraf_fc.parse(calibration.fc_dir / f"fc{calibration.fc_refname}_{order}")
        return iraf_fc.evaluate(surface, x + 1 - first[order] + 1, y + 1) - 1

    return calibration, dict(zip(orders, _tie(warp, orders), strict=True)), rectified_row


def _tie(traces, orders):
    """One polynomial surface through the traces of all orders, ``[order, y]``."""
    across = 1 / np.array(orders, float)
    across = 2 * (across - across[-1]) / (across[0] - across[-1]) - 1
    along = np.arange(traces.shape[1]) / 1024 - 1
    terms = np.einsum("mi,yj->myij", np.vander(across, 6), np.vander(along, 6)).reshape(-1, 36)
    fitted = np.zeros(traces.shape, dtype=bool)
    fitted[:, 100:2000:20] = True
    good = fitted
    for _ in range(10):
        coef = np.linalg.lstsq(terms[good.ravel()], traces[good], rcond=None)[0]
        surface = terms.dot(coef).reshape(traces.shape)
        good = fitted & (np.abs(traces - surface) < 0.15)
    return surface
