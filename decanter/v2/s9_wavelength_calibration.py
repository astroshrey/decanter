"""Science step nine: wavelength calibration (``_s9``)."""

from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

#: Speed of light, km/s.
C = 299792.458
#: The first look for the lines goes this far on each side of the arc-lamp wavelengths, km/s.
SEARCH = 60.0
#: A line is fitted on the rows within this many line widths of it.
REACH = 3.5
#: Rows read on each side of a line, enough for ``REACH`` at the finest sampling.
ROWS = 12
#: A line weaker than this many times its noise is left out.
MIN_SNR = 5.0
#: Scatter of good lines about the surface that is not photon noise, km/s.
LINE_SCATTER = 0.2
#: The two slopes of the surface are held to zero this loosely, km/s.
SLOPE_PRIOR = 1.0
#: Its three bends are held to zero this closely, km/s.
BEND_PRIOR = 0.05


def _read_lines(kind):
    """The lines of one kind from the list that comes with decanter, ``{order: [line, 4]}``."""
    text = (Path(__file__).parents[1] / "data" / "s9_lines.txt").read_text()
    rows = [row.split() for row in text.splitlines() if row.startswith(kind)]
    orders = sorted({int(row[1]) for row in rows})
    return {m: np.array([row[2:6] for row in rows if int(row[1]) == m], float) for m in orders}


#: Absorption lines of the air in front of the star, for the object frame.
TELLURIC_LINES = _read_lines("telluric")
#: OH airglow lines, for the sky frame.
OH_LINES = _read_lines("OH")


def wavelength_calibration(flux, var, mask, corr, solution, lines):
    """Step nine (``_s9``): give every row of the 1D spectra its vacuum wavelength.

    Replaces WARP ``waveshift_oneorder``, ``PySpecshift`` and
    ``dispcor_single``, and v1.1.1 ``waveshift``, ``wavelength.dispcor`` and
    ``wavecal``.

    The arc lamp gives every row a wavelength (calibration step six), but the
    spectrum then moves on the detector: by up to 4 km/s through a HIRES
    night, and by 4 to 17 km/s from the lamp in WIDE. This step measures that
    move on lines of known wavelength in the spectrum itself: in the object
    frame the absorption lines of the air in front of the star, in the sky
    frame the OH airglow lines. Each spectrum is solved alone, so a single
    image, an RV epoch and one frame of a time series are the same case, and
    an object frame does not need a sky frame.

    1. All lines are moved together, up to 60 km/s either way, to the shift
       at which they stand out most.
    2. Each line is fitted on its own: a sloping continuum and a Gaussian of
       fixed width. A line spans several rows whose noise is correlated, so
       the variance used is that of a sum of rows,
       ``var * (1 + 2 * corr.sum(axis=0))``.
    3. One smooth surface is put through the shifts of all lines of the frame:
       a shift at the middle of the detector, a slope along the orders, a slope
       across them, and three bends, in km/s. A line far from the surface
       counts little, so blends with stellar lines do not pull it. The orders
       without lines (165 to 177 in HIRES-Y) take their shift from the surface.

    The wavelength of a row is its arc-lamp wavelength moved by the surface.
    Nothing is resampled: the flux of step eight stays as it is and the
    wavelengths differ from frame to frame. WARP and v1.1.1 move the flux
    onto a fixed grid instead, WARP by a shift against one frame of the night
    and v1.1.1 by a model of the whole night.

    The star and the sky are solved separately because they do not move
    together: the star is not always centred in the slit, and its lines
    scatter by 0.16 km/s against the sky's.

    A line is listed at the wavelength where the fit of this step finds it in
    a model spectrum of the air, or of the airglow, at the resolution of the
    mode (``decanter/data/s9_lines.txt``). That makes blended lines usable,
    and WIDE has no others.

    Measured on lines kept from the step, the zero point of a frame scatters
    by 14 to 39 m/s through six HIRES-Y nights, 36 m/s through one of HIRES-J
    and 35 m/s through one of WIDE, and is within 65 m/s of the laboratory.
    The lines of the star itself follow the motion of the Earth: from the first
    third of a night to the last they drift by 15 m/s (rms of 44 HIRES-Y nights
    of quiet stars).

    The spectra have to be divided by the dry flat (calibration step seven). An
    ordinary flat holds the water lines of the dome's air, and those push all
    telluric lines the same way: by up to 0.12 km/s through a dry night.

    The bends are for the light of the star. On two of 46 nights (on one above
    airmass 1.7, and on the HIRES-J night in its first hour) its lines and
    those of the air in front of it bend over the detector, by up to 0.3 km/s from
    the middle orders to the outermost ones, alike at both nods. The airglow in
    the same frames does not. The likely cause is a star out of focus on the slit,
    which fills the spectrograph unevenly. The bends are held close to zero
    (``BEND_PRIOR``) because the lines of the air measure them poorly: nearly all
    lie in the outer orders, and the ones that blend with lines of the star would
    bend the surface on any night. So only about half of a strong bend is taken
    out, and what is left can move the middle orders by 0.05 km/s in HIRES-Y and
    by 0.1 km/s in HIRES-J. The other nights gain nothing and pay a little: the
    zero point scatters by 19 m/s from frame to frame, where a surface without
    bends gives 18.

    Two limits. The arc-lamp solution must come from the same rectification
    map as the spectra; otherwise the lines scatter by about 0.5 km/s about the
    surface, and ``error`` grows with them. And the step does not look at the nod:
    a map that tilts lines wrongly gives the two nods different wavelengths, as
    WARP's does (calibration step five).

    Args:
        flux: 1D spectra ``{order: [row]}`` (step eight).
        var: their variance.
        mask: True on a row that is not a measurement.
        corr: noise correlation of each row with the next ones, ``{order:
            [lag, row]}`` (step six).
        solution: arc-lamp vacuum wavelength of every row in Angstrom,
            ``{order: [row]}`` (calibration step six). It may rise or fall.
        lines: the lines to measure, ``{order: [line, 4]}``: the wavelengths
            of the two components (twice the same for a single line), the
            width of the fit (sigma, km/s), and the strength, negative for an
            absorption line; only its sign is used. ``TELLURIC_LINES`` in this
            module for the object frame, ``OH_LINES`` for the sky frame; both
            serve the three modes. An order without lines may be missing, and
            takes its shift from the surface.

    Returns:
        ``(wavelength, plane, error)``: vacuum Angstrom of every row,
        ``{order: [row]}``; the six numbers of the surface in km/s, positive
        when lines are seen redder than the arc lamp says: at the middle of
        the detector, per free spectral range along an order, from the middle
        order to the last, and the three bends (along squared, along times
        across, across squared); and their errors, which include how well the
        lines agree with each other. When no line can be measured the arc-lamp
        wavelengths come back, with an error of 1000 km/s.
    """
    orders = sorted(solution)
    order, seen, shift, weight = _line_shifts(flux, var, mask, corr, solution, lines)

    # where a wavelength falls on the detector: along its order, in free spectral ranges from
    # the middle, and across the orders, from -1 to 1
    grating = jnp.mean(jnp.stack([m * solution[m][len(solution[m]) // 2] for m in orders]))
    middle, half = (orders[0] + orders[-1]) / 2, max(orders[-1] - orders[0], 1) / 2

    def place(m, lam):
        one = jnp.ones_like(lam)
        along, across = m * (m * lam / grating - 1), one * (m - middle) / half
        return jnp.stack([one, along, across, along**2, along * across, across**2], axis=-1)

    # a surface through the shifts; a line two of its errors away from it counts half
    where = place(order, seen)
    prior = jnp.diag(jnp.array([1e-6, *[SLOPE_PRIOR**-2] * 2, *[BEND_PRIOR**-2] * 3]))
    trust = weight > 0
    for _ in range(10):
        cov = jnp.linalg.inv((where.T * weight * trust) @ where + prior)
        plane = cov @ (where.T @ (weight * trust * shift))
        off2 = weight * (shift - where @ plane) ** 2
        trust = (weight > 0) / (1 + off2 / 4)
    scatter = jnp.sum(trust * off2) / jnp.maximum(jnp.sum(trust) - 3, 1.0)

    wavelength = {m: solution[m] * jnp.exp(-place(m, solution[m]) @ plane / C) for m in orders}
    return wavelength, plane, jnp.sqrt(jnp.diag(cov) * jnp.maximum(scatter, 1.0))


def _line_shifts(flux, var, mask, corr, solution, lines):
    """How far every line falls from its true wavelength on the arc-lamp wavelengths.

    Returns, for every line, its order, the arc-lamp wavelength it is seen at, its shift in
    km/s, and the weight of the shift: one over its error squared, zero for a line that is
    too weak to use.
    """
    orders = sorted(solution)
    lines = {m: jnp.asarray(lines.get(m, np.zeros((0, 4)))) for m in orders}

    def join(values):  # all orders end to end
        return jnp.concatenate([jnp.asarray(values[m]) for m in orders])

    # a line spans several rows, so its noise is that of a sum of neighbouring rows
    noise = join({m: var[m] * (1 + 2 * jnp.sum(corr[m], axis=0)) for m in orders})
    good = ~join(mask) & (noise > 0)
    weight = jnp.where(good, 1 / jnp.where(good, noise, 1.0), 0.0)
    flux, lam = jnp.where(good, join(flux), 0.0), join(solution)
    pace = join({m: C * jnp.gradient(jnp.log(solution[m])) for m in orders})  # km/s from row to row

    # each line: its order and the rows of it, its wavelength, the row it should fall on
    count, size = [len(lines[m]) for m in orders], [len(solution[m]) for m in orders]
    order = np.repeat(np.array(orders, float), count)
    first = np.repeat(np.cumsum(size) - size, count)[:, None]
    last = np.repeat(np.cumsum(size) - 1, count)[:, None]
    middle = {m: jnp.mean(lines[m][:, :2], axis=1) for m in orders}
    nearest = {m: jnp.argmin(jnp.abs(solution[m] - middle[m][:, None]), axis=1) for m in orders}
    row, line, table = first[:, 0] + join(nearest), join(middle), join(lines)
    split = C * jnp.log(table[:, :2] / line[:, None])  # its two components
    width, sign = table[:, 2], jnp.sign(table[:, 3])
    reach = REACH * width + jnp.max(split, axis=1)

    def fit(shift):
        """Level, slope, line and line displacement around every line, by least squares."""
        centre = row + jnp.round(shift / pace[row]).astype(int)
        index = centre[:, None] + np.arange(-ROWS, ROWS + 1)
        inside = (index >= first) & (index <= last)
        index = jnp.clip(index, first, last)
        x = C * jnp.log(lam[index] / line[:, None]) - shift[:, None]
        u = (x[..., None] - split[:, None, :]) / width[:, None, None]
        bump = jnp.exp(-(u**2) / 2)
        moved = (bump * u).mean(axis=-1) / width[:, None]
        basis = jnp.stack([jnp.ones_like(x), x, bump.mean(axis=-1), moved], axis=-1)
        # a row at the edge of the window counts by the part of it that is within reach
        part = jnp.clip((reach[:, None] - jnp.abs(x)) / jnp.abs(pace[index]) + 0.5, 0.0, 1.0)
        w = weight[index] * inside * part
        normal = jnp.einsum("kri,kr,krj->kij", basis, w, basis)
        tiny = 1e-12 * jnp.trace(normal, axis1=1, axis2=2) + 1e-30
        cov = jnp.linalg.inv(normal + tiny[:, None, None] * jnp.eye(4))
        found = jnp.einsum("kij,krj,kr->ki", cov, basis, w * flux[index])
        return found[:, 2], found[:, 3], cov[:, 2, 2], cov[:, 3, 3]

    # first look: all lines moved together, to the shift at which they stand out most
    def strength(shift):
        height, _, var_height, _ = fit(jnp.full(line.shape, shift))
        return jnp.sum(jnp.clip(sign * height / jnp.sqrt(var_height), -30.0, 30.0))

    trial = jnp.linspace(-SEARCH, SEARCH, 61)
    start = trial[jnp.argmax(jax.lax.map(strength, trial))]

    # then each line on its own
    shift = jnp.full(line.shape, start)
    for _ in range(10):
        height, moved, var_height, var_moved = fit(shift)
        shift = shift + jnp.clip(moved * height / (height**2 + var_height), -width, width)
    usable = (sign * height > MIN_SNR * jnp.sqrt(var_height)) & (jnp.abs(shift - start) < reach)
    error2 = var_moved / jnp.where(usable, height, 1.0) ** 2 + LINE_SCATTER**2
    return order, line * jnp.exp(shift / C), shift, usable / error2
