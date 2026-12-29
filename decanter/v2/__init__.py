"""decanter v2: the WINERED reduction in JAX, one function per step.

The science steps take one (object, sky) pair of raw frames to wavelength-
calibrated 1D spectra. The calibration steps build what the science steps read.
Each step is one function in one module, and the number in the module name is
the number in the step's output label.

Two steps come before both, on every raw frame, unless ``nonlinearity=False`` or
``persistence=False`` leaves them out. The second needs the whole night
(:mod:`decanter.v2.replay`)::

    _r1   nonlinearity             step one
    _r2   persistence              step two

Science steps::

    _s1   sky_subtraction          step one
    _s2   cosmic_ray_mask          step two
    _s3   scattered_light          step three
    _s4   flat_field               step four
    _s5   bad_pixels               step five
    _s6   rectification            step six
    _s7   aperture                 step seven
    _s8   optimal_extraction       step eight
    _s9   wavelength_calibration   step nine
    _s10  order_trimming           step ten

Calibration steps::

    _c1   frame_combination        step one
    _c2   order_trace              step two
    _c3   bad_pixel_map            step three
    _c4   master_flat              step four
    _c5   rectification_map        step five
    _c6   wavelength_solution      step six
    _c7   dry_flat                 step seven

Six functions go with them (:mod:`decanter.v2.pipeline`,
:mod:`decanter.v2.pairing` and :mod:`decanter.v2.noise`), and ``decanter`` itself
has them too::

    redux = reduce(files)                                  # everything, for any number of frames
    calibration = calibrate(source)                        # _c1 to _c7 for one set
    pairs = pair_frames(files)                             # the sky frame of every frame
    spectra = reduce_frame(obj, calibration, sky=sky)      # _s1 to _s10 on one frame
    error = error_of_sum(var, corr, trap_error, weight)    # of a sum or a mean over rows
    matrix = covariance(var, corr, trap_error)             # of the rows of one spectrum, for a fit

What every step shares:

* **Pure functions of arrays.** Arrays in, arrays out: no file reading or
  writing, no globals, no in-place changes, float64. A step runs under
  ``jax.jit`` and its float outputs can be differentiated with ``jax.grad``.
* **Images are** ``[y, x]`` as astropy reads a raw frame: 2048 by 2048, the
  dispersion along ``y`` and the slit along ``x``. From step one on, a science
  image travels as ``flux`` (ADU), ``var`` (ADU squared) and ``mask`` (True on
  a bad pixel). A masked pixel carries zero weight in every later step: a
  value filled in for it is never trusted as a measurement. Rectification
  reads the filled values, for up to a fifth of a strip pixel (step six).
* **After rectification everything is per echelle order**: a dict
  ``{order: array}``, each rectified array ``[wavelength, slit]``.
* **The final spectra are in photoelectrons.** The steps up to nine work in
  ADU, and from step four on in ADU after the flat. What step ten cuts is the
  number of photoelectrons that were detected, with the blaze in it
  (:mod:`decanter.v2.photoelectrons`).
* **The sky frame goes through the same functions** as the sky-subtracted
  object frame (steps four, five, six, eight, nine and ten); a step never
  assumes which of the two it was given.
"""

import jax

jax.config.update("jax_enable_x64", True)

from decanter.v2.c1_frame_combination import frame_combination  # noqa: E402
from decanter.v2.c2_order_trace import order_trace  # noqa: E402
from decanter.v2.c3_bad_pixel_map import bad_pixel_map  # noqa: E402
from decanter.v2.c4_master_flat import master_flat  # noqa: E402
from decanter.v2.c5_rectification_map import rectification_map  # noqa: E402
from decanter.v2.c6_wavelength_solution import wavelength_solution  # noqa: E402
from decanter.v2.c7_dry_flat import dry_flat  # noqa: E402
from decanter.v2.noise import covariance, error_of_sum, shared_noise  # noqa: E402
from decanter.v2.pairing import pair_frames  # noqa: E402
from decanter.v2.pipeline import Reduction, calibrate, reduce, reduce_frame  # noqa: E402
from decanter.v2.r1_nonlinearity import nonlinearity  # noqa: E402
from decanter.v2.r2_persistence import persistence  # noqa: E402
from decanter.v2.s1_sky_subtraction import sky_subtraction  # noqa: E402
from decanter.v2.s2_cosmic_ray_mask import cosmic_ray_mask  # noqa: E402
from decanter.v2.s3_scattered_light import scattered_light  # noqa: E402
from decanter.v2.s4_flat_field import flat_field  # noqa: E402
from decanter.v2.s5_bad_pixels import bad_pixels  # noqa: E402
from decanter.v2.s6_rectification import rectification  # noqa: E402
from decanter.v2.s7_aperture import aperture  # noqa: E402
from decanter.v2.s8_optimal_extraction import optimal_extraction  # noqa: E402
from decanter.v2.s9_wavelength_calibration import wavelength_calibration  # noqa: E402
from decanter.v2.s10_order_trimming import order_trimming  # noqa: E402

__all__ = [
    "Reduction",
    "aperture",
    "bad_pixel_map",
    "bad_pixels",
    "calibrate",
    "cosmic_ray_mask",
    "covariance",
    "dry_flat",
    "error_of_sum",
    "flat_field",
    "frame_combination",
    "master_flat",
    "nonlinearity",
    "optimal_extraction",
    "order_trace",
    "order_trimming",
    "pair_frames",
    "persistence",
    "rectification",
    "rectification_map",
    "reduce",
    "reduce_frame",
    "scattered_light",
    "shared_noise",
    "sky_subtraction",
    "wavelength_calibration",
    "wavelength_solution",
]
