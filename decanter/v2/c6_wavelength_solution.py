"""Calibration step six: wavelength solution (``_c6``)."""

from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from jax import lax


def _read_lines(mode):
    """The lamp lines of one mode from the list that comes with decanter, ``{order: [line, 2]}``."""
    table = np.loadtxt(Path(__file__).parents[1] / "data" / f"arc_lines_{mode}.txt")
    return {int(m): table[table[:, 0] == m, 1:] for m in np.unique(table[:, 0])}


#: The lamp lines to look for, by instrument mode: ``ARC_LINES[mode][order]`` holds, line by line,
#: about where it crosses the trace (detector row) and its vacuum wavelength. The lists are WARP's.
ARC_LINES = {mode: _read_lines(mode) for mode in ("HIRES-Y", "HIRES-J", "WIDE")}

#: The listed pattern is slid by these many detector rows, and stretched by
#: these many at the ends of the detector, to find where the lines fell.
SLIDE = np.arange(-80.0, 81.0)
STRETCH = np.arange(-10.0, 11.0, 2.0)
#: Width of a lamp line (Gaussian sigma) in detector rows. It is the same in the
#: three modes, and does for the 140 micron slit as well as for the 100.
WIDTH = 0.9
#: A line is fitted on the samples within this many line widths of its centre.
REACH = 4.0
#: Error of a line centre that is not noise (blends, line list), in detector rows.
FLOOR = 0.03
#: A line this many times its own error away from the surface is left out.
CLIP = 5.0
#: Polynomial degree of the surface along the orders and across them.
DEGREE = (4, 5)
#: Rounds in which the lines are centred, and in which the fit is reweighted.
ROUNDS = 30


def wavelength_solution(flux, mask, row, line_list):
    """Step six (``_c6``): give each row of the rectified orders its wavelength, from the arc lamp.

    The thorium-argon lamp shines in hundreds of narrow lines of known
    wavelength. The step finds the detector row of each one and puts one
    smooth surface through them all, and every row takes its wavelength from
    that surface. The lamp fills the slit, so the spectrum of an order is the
    plain mean of the good pixels of each row. Then:

    1. **Find the pattern.** ``line_list`` says on which row each line lay when
       the list was made. The lines move from run to run, all together, as the
       echelle turns a little: by up to 41 rows in the 20 archive sets. The
       listed pattern is slid by up to 80 rows and stretched by up to 10 until
       its lines stand out most. In every set they do so 3.4 times more than
       at any place further than five rows away.
    2. **Centre each line** with a Gaussian on a sloping background.
    3. **Fit one surface.** On a given row, order number times wavelength is
       nearly the same in all orders (the grating equation). It is fitted with
       a polynomial of degree four in the row and five in 1 / order: 30
       coefficients for 236 to 529 lines. A line counts by the error of its
       centre, to which 0.03 rows are added for blends (60 m/s in HIRES, 150
       in WIDE), and not at all when it is five errors off.
    4. **Do it again.** Two and three are done four times in all, each time
       from the rows where the surface puts the lines, so a line that was first
       taken for its neighbour gets another chance.

    The lines used lie on the surface to 87 to 109 m/s (rms) in HIRES-Y, 67 to
    70 in HIRES-J and 222 to 250 in WIDE. Lines left out of the fit are
    predicted to 84, 61 and 166 m/s or better (robust scatter). The solution
    was held against:

    * **WARP's published solutions**, made by a person. From the same arc
      spectra, 20 sets, this step gives the same wavelengths: to 74 m/s at
      He I, to 175 in the mean of every HIRES order, and to 500, a tenth of a
      pixel, in WIDE.
    * **Water lines in the light of stars**, at the ends of the orders, on
      seven nights. There this solution is off by 0.3 to 0.6 km/s (rms) and
      the published ones by 0.5 to 1.1.

    WARP (``auto_ecidentify``, IRAF ``ecidentify``, ``ECtoID``) counts rows on
    its own rectified orders, which in HIRES-Y wander from the detector rows by
    0.7 rows in the middle of an order. That is why its fit needs 49 to 81
    coefficients, and with so many it runs off where an order has no lamp
    lines. WARP also searches for the order numbers, but a fit cannot tell
    them: numbers that are one off fit as well. Here they are given. decanter
    v1.1.1 reads WARP's solution.

    Known limits:

    * **A solution belongs to the map of its strips.** On HIRES-Y strips made
      with WARP's map it is wrong by up to 1.4 km/s in the middle of an order,
      unless it is moved to the detector rows of that map.
    * **He I** lies in a gap of the list, between 10816.4 and 10847.4 A. The
      wavelength there moves by less than 30 m/s when a random fifth of all
      lines is left out. A thorium line in the gap that the list does not
      have, at 10837.14 A, comes out 0.13 km/s too red.
    * **The ends of the orders** have few lines, and in HIRES the lines below
      row 450 are broad. There the solution leans on the neighbouring orders.
    * The lamp is not the night: science step nine finds how far a spectrum
      has moved since.

    Args:
        flux: the arc-lamp frame as rectified orders, ``{order: [row, slit]}``
            (science step six). An extracted spectrum is a strip one pixel
            wide. All orders have the same number of rows.
        mask: True on bad pixels, which are not read.
        row: the detector row at which each strip row crosses the trace of its
            order, from zero, ``{order: [row]}`` (step five).
        line_list: the lines to look for, ``{order: [line, 2]}``: about where
            the line crosses the trace (detector row), and its vacuum
            wavelength in Angstrom. ``ARC_LINES[mode]`` in this module holds
            WARP's list for each mode.

    Returns:
        ``(wavelength, line_row, line_weight)``, each ``{order: array}``:

        * ``wavelength``, ``[row]``: vacuum Angstrom of every strip row. It
          falls with the row.
        * ``line_row``, ``[line]``: the detector row where each listed line
          was found.
        * ``line_weight``, ``[line]``: how much the line counts in the fit,
          from 1 for a bright one to 0 for one that is left out.
    """
    orders = sorted(flux)
    order = jnp.asarray(orders, float)
    count = [len(line_list[m]) for m in orders]
    of = np.repeat(np.arange(len(orders)), count)  # which order each line is in
    listed, wave = jnp.concatenate([jnp.asarray(line_list[m], float) for m in orders]).T
    rows = jnp.stack([jnp.asarray(row[m], float) for m in orders])
    spectra = jnp.stack(
        [_slit_mean(jnp.asarray(flux[m], float), jnp.asarray(mask[m], bool)) for m in orders]
    )
    everywhere = _terms(rows, order[:, None], orders)

    def surface(at, weight):
        """Wavelength of every sample, from the surface through the lines at rows ``at``."""
        terms = _terms(at, order[of], orders)
        weighted = terms.T * weight
        coef = jnp.linalg.solve(weighted @ terms, weighted @ (order[of] * wave))
        return everywhere @ coef / order[:, None]

    def place(solution, wave):
        """Row where a solution puts each line. The wavelength falls with the row."""
        return jax.vmap(jnp.interp)(-wave, -solution[of], rows[of])

    # slide and stretch the listed pattern until its lines stand out most
    first = surface(listed, jnp.ones_like(wave))
    per_row = jnp.mean(jnp.log(first[:, 0] / first[:, -1]) / (rows[:, -1] - rows[:, 0]))

    def moved(slide, stretch):
        return place(first, wave * (1 + per_row * (slide + stretch * (listed / 1024 - 1))))

    def strength(trial):
        return jnp.sum(jnp.clip(_look(spectra, rows, of, moved(*trial))[2], 0, 10))

    trials = tuple(jnp.ravel(a) for a in jnp.meshgrid(SLIDE, STRETCH))
    best = jnp.argmax(lax.map(strength, trials, batch_size=64))
    expected = moved(*(t[best] for t in trials))

    def centred(_, at):
        return at + _look(spectra, rows, of, at)[0]

    def kept(found, weight):
        """Share of each line that counts: one on the surface, zero ``CLIP`` times its error away."""

        def again(i, keep):
            off = found - place(surface(found, weight * keep), wave)
            # wide at first, or a poor first fit loses good lines
            clip = CLIP * jnp.maximum(5 - i, 1)
            return jnp.clip(1 - off**2 * weight / clip**2, 0, 1) ** 2

        return lax.fori_loop(0, ROUNDS, again, jnp.ones_like(wave))

    # centre the lines, fit the surface, and start again from where it puts them
    for _ in range(4):
        found = lax.fori_loop(0, ROUNDS, centred, expected)
        weight = _look(spectra, rows, of, found)[1]
        weight = weight * kept(found, weight)
        solution = surface(found, weight)
        expected = place(solution, wave)

    split = np.cumsum(count)[:-1]
    per_order = (solution, jnp.split(found, split), jnp.split(weight * FLOOR**2, split))
    return tuple(dict(zip(orders, values, strict=True)) for values in per_order)


def _slit_mean(flux, mask):
    """Mean of the good pixels of each row, zero in a row that has none."""
    return jnp.where(mask, 0, flux).sum(axis=1) / jnp.maximum((~mask).sum(axis=1), 1)


def _terms(row, order, orders):
    """The terms of the surface: powers of the detector row times powers of 1 / order."""
    x = row / 1024 - 1
    y = (2 / order - 1 / orders[0] - 1 / orders[-1]) / (1 / orders[0] - 1 / orders[-1])
    powers = [(i, j) for i in range(DEGREE[0] + 1) for j in range(DEGREE[1] + 1)]
    return jnp.stack([x**i * y**j for i, j in powers], axis=-1)


def _look(spectra, rows, of, at):
    """Fit a Gaussian on a sloping background to the samples around row ``at`` of each line.

    Returns how far the line is from ``at``, one over the variance of its
    centre, and its height over the noise.
    """
    samples = spectra.shape[1]
    half = int(np.ceil((REACH + 0.5) * WIDTH * samples / 2048))
    index = jax.vmap(jnp.searchsorted)(rows[of], at)[:, None] + jnp.arange(-half - 1, half + 1)
    index = jnp.clip(index, 0, samples - 1)
    data, u = spectra[of[:, None], index], (rows[of[:, None], index] - at[:, None]) / WIDTH
    near = jnp.clip(REACH + 0.5 - jnp.abs(u), 0, 1)  # fades out, so nothing jumps as the line moves
    bump = jnp.exp(-0.5 * u**2)
    # level, slope, line, line moved, line widened
    terms = jnp.stack([jnp.ones_like(u), u, bump, bump * u, bump * (u**2 - 1)], axis=-1)
    inverse = jnp.linalg.inv(jnp.einsum("lsi,ls,lsj->lij", terms, near, terms) + 1e-9 * jnp.eye(5))
    coef = jnp.einsum("lij,lsj,ls,ls->li", inverse, terms, near, data)
    left = jnp.sum(near * (data - jnp.einsum("lsi,li->ls", terms, coef)) ** 2, axis=1)
    noise = left / jnp.maximum(near.sum(axis=1) - 5, 1) + 1e-30  # variance of one sample
    height = jnp.maximum(coef[:, 2], 0)
    move = WIDTH * jnp.clip(coef[:, 3] * height / (height**2 + noise * inverse[:, 2, 2]), -1, 1)
    weight = height**2 / (noise * inverse[:, 3, 3] * WIDTH**2 + (FLOOR * height) ** 2)
    return move, weight, height / jnp.sqrt(noise * inverse[:, 2, 2])
