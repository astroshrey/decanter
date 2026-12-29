# decanter

[![tests](https://github.com/astroshrey/decanter/actions/workflows/tests.yml/badge.svg?branch=v2)](https://github.com/astroshrey/decanter/actions/workflows/tests.yml)
[![docs](https://readthedocs.org/projects/decanter/badge/?version=stable)](https://decanter.readthedocs.io/en/stable/)

decanter takes the raw frames of **WINERED**, the near-infrared echelle
spectrograph, to wavelength-calibrated spectra, in the three modes of the
instrument (HIRES-Y, HIRES-J and WIDE). It is written in JAX, and one call runs
all of it:

```python
import decanter

redux = decanter.reduce(files)
redux.wavelength[163], redux.flux[163]   # one echelle order, [frame, row]: Angstrom, photoelectrons
```

- `files` is one raw frame or a list of them. In a list every frame gets its
  sky frame by the nod positions, the offsets and the times in the headers: A
  and B frames get each other, and the O frames of an object-sky-object
  sequence the S next to them. A frame whose partner is missing is reported.
  `decanter.pair_frames(files)` shows the pairs without reducing anything. To
  choose them yourself, give a list of pairs, `(frame, sky_frame)`, or a list
  file as WARP reads it.
- The calibration set is the one that the headers of the frames name, by run,
  setting, mode and slit. If it is not on this computer, it is downloaded from the
  [site of the WINERED team](https://merlot.kyoto-su.ac.jp/WINERED/Magellan/Public/Calibration/index.php).
  It is calibrated on the first run and kept in `decanter.CACHE`
  (`~/.cache/decanter`, or `$DECANTER_CACHE`), and later runs read it from there.
  A set that is not published yet is an error. Until it is, give the raw lamp
  frames of the run, `decanter.reduce(files, calibration)`. The directory of a
  WARP set can stand there too, but one of another run, setting, mode or slit
  than the frames is an error.
- All raw frames of the night should be in the folder of the frames, those of
  other stars and of the lamps too: the detector remembers light for hours, and
  decanter follows it through the night to undo that ([the steps](#the-steps)).
- `redux.wavelength`, `redux.flux`, `redux.var` and `redux.mask` each hold one
  array per echelle order, `[frame, row]`, and `redux.headers` the header of
  every frame. A row is a row of the detector, so the spectra are sampled once
  per pixel (λ/150,000 in HIRES, λ/60,000 in WIDE) and never put on a finer
  grid. The wavelengths are vacuum wavelengths in Angstrom.
- The flux is the number of photoelectrons of the star that were detected in
  the row, and `redux.var` its whole variance. The blaze is still in it: an
  order is bright in its middle and four to six times fainter at its ends.
  `redux.flux[163] / redux.blaze[163]` is the spectrum without the blaze, and
  `redux.var[163]**0.5 / redux.blaze[163]` its error.
- On a bright star most of that error is `redux.trap_error`, what the correction
  for the detector's charge traps may be off by. All rows and all frames are off
  by it together, so it hardly counts when a spectrum is divided by its continuum
  or when frames are compared. The error bar for that is the root of
  `redux.var[163] - redux.trap_error[163]**2`, over the blaze.
- Neighbouring rows share some of their noise, and `redux.corr` says how much.
  The error of anything that adds up or compares rows needs all three. With a
  weight for each row,
  `decanter.error_of_sum(redux.var[163], redux.corr[163], redux.trap_error[163], weight)`
  is the error of `(weight * redux.flux[163]).sum(axis=1)` in every frame. For a
  fit, `decanter.covariance` makes the matrix of all rows of one spectrum from
  the same three, with the variance on its diagonal.
- `redux.sky` is the sky that was subtracted under the star, in photoelectrons
  as well, and `redux.sky_var` its variance.

## Install

```bash
pip install git+https://github.com/astroshrey/decanter@v2.0.0   # numpy, scipy, astropy, jax
```

From a checkout of the branch `v2`: `pip install -e .`

## A night

With `outdir` the spectra are also written as FITS files, one directory per
frame, in a tree as WARP ([Hamano et al. 2024](https://arxiv.org/abs/2401.04876))
lays it out. The flux in them is in photoelectrons too, with the error in the
extension `ERROR`, the blaze in `BLAZE` and the sky in `SKY`. WARP's own files
hold ADU after the flat field, which is flux / `BLAZE` / 1.73. `workers=4`
reduces four frames at the same time:

```python
if __name__ == "__main__":  # a script needs this line when workers is above 1
    redux = decanter.reduce("star.txt", raw="raw/2026_01_31",
                            outdir="reductions/star", workers=4)
```

The same from the command line:

```bash
python -m decanter.v2.night star.txt raw/2026_01_31 reductions/star
```

Each worker is a process of its own. It reduces one frame at a time and takes
up to 9 GB of memory. The command line starts four of them unless `--workers`
says otherwise: with 16 GB of memory, use `--workers 1`. A frame that cannot be
reduced does not stop the others.

## The steps

Ten science steps take a frame from the raw image to the spectrum:

| file | function | what it does |
|---|---|---|
| `_s1` | `sky_subtraction` | subtracts the scaled sky frame from the object frame |
| `_s2` | `cosmic_ray_mask` | flags cosmic-ray hits and adds them and the static bad pixels to the mask |
| `_s3` | `scattered_light` | subtracts the level found between the orders, from each row and each read-out channel |
| `_s4` | `flat_field` | divides by the master flat |
| `_s5` | `bad_pixels` | fills bad pixels along the dispersion and keeps them flagged |
| `_s6` | `rectification` | resamples each order onto a grid of wavelength by slit position |
| `_s7` | `aperture` | finds where the star sits along the slit, on every row of an order |
| `_s8` | `optimal_extraction` | turns a rectified order into a spectrum, one flux per wavelength row |
| `_s9` | `wavelength_calibration` | gives every row of the spectra its vacuum wavelength |
| `_s10` | `order_trimming` | keeps the part of each order inside its free spectral range |

Seven calibration steps make what they read:

| file | function | what it does |
|---|---|---|
| `_c1` | `frame_combination` | combines repeated calibration exposures into one master frame |
| `_c2` | `order_trace` | traces the centre of every echelle order across the detector |
| `_c3` | `bad_pixel_map` | flags the pixels of the detector that cannot be trusted |
| `_c4` | `master_flat` | measures what each pixel records when the slit is evenly lit |
| `_c5` | `rectification_map` | finds where on the detector each pixel of a rectified order lies |
| `_c6` | `wavelength_solution` | gives each row of the rectified orders its wavelength, from the arc lamp |
| `_c7` | `dry_flat` | takes the water lines of the dome's air out of the master flat |

Before all of them, two steps correct every raw frame, of the star and of the
lamps:

| file | function | what it does |
|---|---|---|
| `_r1` | `nonlinearity` | corrects the nonlinear response of the detector |
| `_r2` | `persistence` | undoes what the detector's charge traps do: they hold back part of the light and let it go again as an afterglow, for hours |

The second follows the light through the night, a few seconds for each raw frame,
also those of other stars and of the lamps. So all of them should be in the folder
of the frames that you give. A warning names the ones that are missing. Without
them the correction is less good, but better than none: four frames from the middle
of a night on a faint star came out 0 to 3 % too bright with nothing else in the
folder, and 22 % too faint without the correction.

How strong the traps are in the pixels under a star is set by its own afterglow, in
all its frames in that folder, also in those that you do not give. So a frame and
its sky frame give the same spectrum in every list, and what counts is the folder:
when more frames of the night come in, reduce it again. A single frame keeps the
strengths of the trap map, four change them little, and 16 give most of what a whole
night does.

`persistence=False` leaves the second step out, and `nonlinearity=False,
persistence=False` both, for a comparison with WARP, which has neither. On the
command line these are `--no-persistence` and `--no-nonlinearity`.

While the run lasts, the corrected frames are in a folder `tmp...` in the one for
temporary files (`$TMPDIR`, or `/tmp` if that is not set), 72 MB each. A run that
is killed leaves this folder behind: delete it by hand.

The correction for the traps is known to 8 %, and less well near the right edge of the
detector. What the flux is off by when the correction is, `redux.trap_error`, is 1 to
2.5 % of the flux. As a share of the flux it changes slowly along an order, and it is the
same in all frames, so very little of it is left in what is measured against the
continuum.

Each step is one function of arrays in `decanter.v2`. It can be called alone,
compiled with `jax.jit` and differentiated with `jax.grad`. With `outdir`,
`steps=("s6", "s8")` writes the output of those steps as well, as
`<frame>_s6.fits` and `<frame>_s8.fits`. The
[documentation](https://decanter.readthedocs.io/en/stable/) describes every
step, and what it does differently from WARP and from decanter v1.1.1.

## Tests

```bash
pip install -e '.[dev]'
python -m tests.v2.v111     # once: decanter v1.1.1 as a package to compare with
pytest tests
```

Most tests compare a step with WARP and with decanter v1.1.1 on WINERED frames,
which they look for under `$WINERED_ROOT`. Where the frames are not on the
machine those tests are skipped.

## decanter v1.1.1

decanter v1.1.1, which runs WARP's reduction in Python and reproduces it bit
for bit, is the tag `v1.1.1` of this repository.
