"""The shared checks themselves, on made-up spectra with a known answer.

The checks are proven on real frames outside the repository (``tests/v2/vcheck/README.md``).
A fault found in a check after that gets a test here, so that it cannot come back.
"""

import numpy as np
from scipy.ndimage import gaussian_filter1d

from tests.v2.vcheck import s6, s9

ROWS = 4000  # rows of the made-up order; order_shift judges rows 400 to 3600 in three thirds
FIRST, MIDDLE = slice(400, 1467), slice(1467, 2534)  # the first two of those thirds


def _spectrum(row):
    """A star's spectrum with 260 narrow absorption lines, read at the rows `row` [n] -> [n] ADU."""
    rng = np.random.default_rng(1)
    centre, depth = rng.uniform(0, ROWS, 260), rng.uniform(0.1, 0.6, 260)
    dips = depth * np.exp(-0.5 * ((row[:, None] - centre) / 2.2) ** 2)
    return 5000.0 * (1 - dips).prod(axis=1)


def test_shift1d_fails_a_third_that_does_not_look_like_the_reference():
    """A third of the order 12 rows off. The order as a whole still looks like the reference, and
    until 2026-12-25 the third was left out like one without starlight (its shift counted as 0)."""
    row = np.arange(float(ROWS))
    reference = _spectrum(row)
    right = _spectrum(row + 0.02)  # lines 0.02 row lower, as an exact inverse of WARP's surface
    assert s6.shift1d(right, reference, right, reference).verdict == "pass"

    wrong = right.copy()
    wrong[MIDDLE] = _spectrum(row + 12)[MIDDLE]
    result = s6.shift1d(wrong, reference, wrong, reference)
    assert result.verdict == "fail" and np.isinf(result.value["third"])

    result = s6.shift1d(right, reference, wrong, reference)  # nod B only
    assert result.verdict == "fail" and np.isinf(result.value["third_a_minus_b"])


def test_shift1d_leaves_out_a_third_without_starlight():
    """A saturated water band takes the light of one third: nothing to compare there, no fault."""
    row = np.arange(float(ROWS))
    reference, right = _spectrum(row), _spectrum(row + 0.02)
    reference[FIRST] = right[FIRST] = 0.0
    result = s6.shift1d(right, reference, right, reference)
    assert result.verdict == "pass" and abs(result.value["third"] - 0.02) < 0.005
    assert np.isnan(s6.order_shift(reference, right)[1][0])


# --- the star against the Earth's motion -------------------------------------------------

BERV = np.linspace(400.0, -400.0, 48)  # m/s, barycentric correction through a night


def _star_night(
    lines=60, drift=0.0, active=0.0, width=2.0, step=2.0, pattern=0.005, noise=0.004, orders=5
):
    """Spectra of a star that follows the Earth exactly, with a pattern that stays on the detector rows.

    `drift` is an error of the wavelengths and `active` a motion of the strongest lines alone, both m/s,
    first third of the night minus last. `width`, sigma of a line, and `step`, from one row to the next,
    are those of HIRES, in km/s; WIDE has 4.7 and 5. -> [(wave, flux, use)] per order
    """
    rng, t = np.random.default_rng(4), np.linspace(0.75, -0.75, BERV.size)
    x = np.arange(0.0, 1800.0, step)  # km/s
    night = []
    for m in range(orders):
        centre = np.linspace(80, 1720, lines) + rng.uniform(-6, 6, lines)
        depth = rng.uniform(0.04, 0.35, lines)
        move = (-BERV + drift * t)[:, None] + active * t[:, None] * (depth > 0.28)  # [frame, line]
        at = x[None, :, None] - centre - move[:, None, :] / 1e3
        flux = (1 - depth * np.exp(-0.5 * (at / width) ** 2)).prod(axis=2)
        rows = gaussian_filter1d(rng.normal(size=x.size), 1.0)
        flux = flux * (1 + pattern * rows / rows.std()) + rng.normal(0, noise, flux.shape)
        wave = np.tile(10000.0 * (1 + 0.01 * m) * np.exp(x / s9.C_KMS), (BERV.size, 1))
        night.append((wave, 5000.0 * flux, lambda lam: np.ones(lam.size, bool)))
    return night


def _judged(night):
    shift, depth = s9.star_line_shifts(night, BERV)
    return s9.stellar_vs_barycentric(shift, BERV, depth=depth)


def test_a_pattern_on_the_rows_is_no_drift_of_the_star():
    """Until 2026-12-26 the check compared every frame with the night's median spectrum, which holds
    the pattern too: a star that followed the Earth got a drift, and one failed for it."""
    night = _star_night(lines=16, width=6.0, step=1.0, pattern=0.006)
    old = [
        s9.stellar_shifts(w[0], y, np.arange(w.shape[1]) % 1800 > 150) + BERV for w, y, _ in night
    ]
    assert np.mean([s9.first_minus_last(row)[1] for row in old]) > 90
    result = _judged(night)
    assert result.verdict == "pass" and abs(result.value["trend"]) < 30, result


def test_whole_rows_keep_the_lines():
    """v2 writes one row for each detector row since 2026-12-26. A line is then 4 to 5 samples wide in
    its window, and the check, which asked for 6, lost most of them (a star in WIDE kept 10 of 286)."""
    for width, step in ((2.0, 1.0), (2.0, 2.0), (4.7, 5.0)):
        result = _judged(_star_night(lines=30, width=width, step=step, orders=4))
        assert result.verdict == "pass" and result.value["n_lines"] > 110, (step, result)


def test_wavelengths_that_drift_fail():
    assert _judged(_star_night()).verdict == "pass"
    for drift in (-130.0, 130.0):
        result = _judged(_star_night(drift=drift))
        assert result.verdict == "fail" and abs(result.value["trend"] - drift) < 25, result
    assert _judged(_star_night(drift=65.0)).verdict == "warn"


def test_a_star_that_moves_by_itself_or_has_few_lines_does_not_fail():
    """The strongest lines of an active star move without the others, and a star that turns fast
    leaves few lines to judge by."""
    result = _judged(_star_night(active=150.0, drift=80.0))
    assert result.value["trend"] > 90 and result.verdict == "warn", result
    assert result.value["strong_minus_others"] > 3 * result.value["strong_minus_others_error"]
    # but wavelengths that drift by a lot fail, whatever the star does
    assert _judged(_star_night(active=150.0, drift=200.0)).verdict == "fail"

    result = _judged(_star_night(lines=3, drift=300.0))
    assert result.value["n_lines"] < 20 and result.verdict == "warn", result


def test_a_verdict_holds_within_the_error():
    """On a faint star small changes of the measure moved the drift from 69 to 92 m/s, with
    an error of 33, and the verdict from "warn" to "fail" and back."""
    cases = ((10, 16, "pass"), (40, 30, "warn"), (60, 16, "warn"), (92, 16, "fail"))
    for drift, error, verdict in (*cases, (92, 33, "warn"), (130, 33, "fail"), (0, np.nan, "warn")):
        for sign in (1, -1):
            assert s9.grade_measured(sign * drift, error, 45, 90) == verdict, (drift, error)
