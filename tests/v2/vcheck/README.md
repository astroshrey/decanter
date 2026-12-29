# vcheck: the checks of decanter v2

One plain function per check: arrays in, a `Result` out. The functions read no files and know nothing about v2, so the
same check judges v2, v1.1.1 and WARP. Every pass and fail line is a keyword argument, and its default is the line in
`ALL_CHECKS.md` of the validation folder, `qa/decanter_v2_validation/`, which is not part of this repository.

The library is part of decanter v2 (`tests/v2/vcheck/`, there `from tests.v2.vcheck import s7s8`). The proofs, their data
and the results stay in the validation folder.

```python
from vcheck import s7s8
result = s7s8.versus_box(flux, box, star, rows)
print(result)      # s8.2 versus_box: PASS  median=1  bow_pct=0.09 ...
assert result      # False only on "fail"; "warn" lies between the two lines
```

| Module | What it tests | Functions |
| --- | --- | --- |
| `s6.py` | rectification | `flux`, `blobs`, `variance`, `impulse`, `edges`, `shift1d`, `hei_frames` |
| `s7s8.py` | aperture, optimal extraction | `nod_side`, `centre_vs_warp`, `centre_along_order`, `versus_box`, `sign_and_independence`, `noisy_bias`, `seeing_mismatch`, `nod_ratio`, `errors` |
| `s9.py` | wavelength calibration, order trimming | `zero_point_series`, `zero_point`, `order_shape`, `sky_nod_wave`, `nod_wave`, `peg`, `nod_per_order`, `stellar_vs_barycentric`, `reader_grid`, `trimming` |
| `e2e.py` | whole nights: final spectra and the He I result | `contract`, `ratio_variable`, `nod_shift`, `pair_floor`, `he_band`, `sharpness` |
| `core.py`, `io.py` | shared pieces; readers for WARP-layout trees | |

Each module's docstring shows how to get from v2's outputs to the arrays the checks take.

## Proofs

The proofs hold 1,215 cases: 443 for step six, 241 for steps seven and eight, 169 for steps nine and ten, 362 for whole
nights. Every check was run on cases that are right (v1.1.1, WARP and stand-ins on real frames) and on planted faults.
A right case must not fail. A planted fault must fail, or at least warn where the data cannot show more (marked
`must_flag`). A fault found in a check after that also gets a test in `tests/v2/test_vcheck.py`.

How to run them is in `vcheck/README.md` of the validation folder.

## What the checks cannot see

- A gain or read noise that is wrong by a little: `errors` fails from about 25 % on. Step one's own tests cover it.
- A B-nod shift below 0.24 to 0.35 sample in `nod_shift`. `zero_point_series` is the check for smaller ones.
- Smoothing in WIDE with `pair_floor`. `sharpness` warns there, and fails in HIRES.

The docstring of each check names what else it does not see.

If a check fails and you think the check is wrong, do not move the line by hand: a line is changed only together with
`ALL_CHECKS.md` and a new run of the proofs.
