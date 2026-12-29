decanter
========

``decanter`` takes the raw frames of **WINERED**, the near-infrared echelle
spectrograph, to wavelength-calibrated spectra, in the three modes of the
instrument (HIRES-Y, HIRES-J and WIDE). It is written in JAX, and one call runs
all of it:

.. code-block:: python

   import decanter

   redux = decanter.reduce(files)
   redux.wavelength[163], redux.flux[163]   # one echelle order, [frame, row]: Angstrom, photoelectrons

``files`` is one raw frame or a list of them. In a list every frame gets its
sky frame by the nod positions, the offsets and the times in the headers
(:func:`decanter.pair_frames`): A and B frames get each other, and the O frames
of an object-sky-object sequence the S next to them. To choose the sky frames
yourself, give a list of pairs, ``(frame, sky_frame)``, or a list file as WARP
reads it.

The calibration set is the one that the headers of the frames name, by run,
setting, mode and slit. If it is not on this computer, it is downloaded from the
site of the WINERED team (:func:`~decanter.calib.website.find_set`). It is
calibrated on the first run and kept in ``decanter.CACHE``, and later runs read
it from there. A set that is not published yet is an error. Until it is, give the
raw lamp frames of the run, ``decanter.reduce(files, calibration)``. The directory
of a WARP set can stand there too, but one of another run, setting, mode or slit
than the frames is an error.

All raw frames of the night should be in the folder of the frames, those of
other stars and of the lamps too. The detector remembers light for hours, and
``decanter`` follows it through the night to undo that
(:func:`~decanter.v2.persistence`). ``persistence=False`` leaves this out.

``redux.wavelength``, ``redux.flux``, ``redux.var`` and ``redux.mask`` each
hold one array per echelle order, ``[frame, row]``, and ``redux.headers`` the
header of every frame. A row is a row of the detector, so the spectra are
sampled once per pixel and never put on a finer grid. The wavelengths are
vacuum wavelengths in Angstrom.

The flux is the number of photoelectrons of the star that were detected in the
row, and ``redux.var`` its whole variance. The blaze is still in it.
``redux.flux[163] / redux.blaze[163]`` is the spectrum without the blaze.
``redux.sky`` is the sky that was subtracted under the star, and
``redux.sky_var`` its variance.

On a bright star most of ``redux.var`` is the square of ``redux.trap_error``, what the
correction for the detector's charge traps may be off by. All rows and all frames
are off by it together. For a spectrum divided by its continuum, and for frames
against each other, the error bar is the root of
``redux.var[163] - redux.trap_error[163]**2``, over the blaze.

Neighbouring rows share some of their noise, and ``redux.corr`` says how much.
:func:`decanter.error_of_sum` works out the error of a sum or a mean of rows from
the three, and :func:`decanter.covariance` the matrix of all rows of a spectrum,
for fits.

With ``outdir`` the spectra are also written as FITS files, in a tree as WARP
lays it out, in photoelectrons too, with the blaze in the extension ``BLAZE``
and the sky in ``SKY``.

Install
-------

.. code-block:: bash

   pip install git+https://github.com/astroshrey/decanter@v2.0.0   # numpy, scipy, astropy, jax

The steps
---------

Two steps correct every raw frame for what the detector does to it. Ten science
steps then take a frame to the spectrum, and seven calibration steps make what
they read. Each step is one function of arrays in
``decanter.v2``, from ``sky_subtraction`` to ``order_trimming``. It can be
called alone, compiled with ``jax.jit`` and differentiated with ``jax.grad``.
:doc:`v2` describes every step, and what it does differently from WARP, the
reference pipeline of the instrument, and from decanter v1.1.1.

decanter v1.1.1, which runs WARP's reduction in Python and reproduces it bit
for bit, is the tag ``v1.1.1`` of the repository.

.. toctree::
   :maxdepth: 2
   :caption: Contents

   v2
