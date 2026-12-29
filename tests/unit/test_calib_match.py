"""Instrument-config parsing, the calibration mismatch guard, and the
flexible from_dir() path resolution."""
from __future__ import annotations

import pytest
from astropy.io import fits

from decanter.calib import Calibration, CalibrationMismatch, InstrumentConfig


def _hdr(mode="WIDE", slit="100", setting="4", period="LCO24b"):
    h = fits.Header()
    h["INSTMODE"], h["SLIT"], h["SETTING"], h["PERIOD"] = mode, slit, setting, period
    return h


def test_instrument_config_from_header_and_tag():
    cfg = InstrumentConfig.from_header(_hdr("HIRES-J", "100", "3", "LCO26a"))
    assert (cfg.mode, cfg.slit, cfg.setting, cfg.period) == \
           ("HIRES-J", "100", "3", "LCO26a")
    assert cfg.tag == "LCO26a_setting3_HIRES-J100"


def test_instrument_config_missing_keywords():
    assert InstrumentConfig.from_header(fits.Header()).mode == "?"


@pytest.mark.parametrize("other", [
    dict(mode="HIRES-Y"), dict(slit="200"), dict(setting="2"), dict(period="LCO25a"),
])
def test_matches_rejects_differences(other):
    base = InstrumentConfig.from_header(_hdr())
    assert base.matches(InstrumentConfig.from_header(_hdr()))
    assert not base.matches(InstrumentConfig.from_header(_hdr(**other)))


def _calib(instrument):
    """Minimal Calibration carrying only an instrument config."""
    from pathlib import Path
    dummy = Path("comp_x.fits")
    return Calibration(
        flat=dummy, static_bp_mask=dummy, apdb_multihole=dummy, apdb_apsc=dummy,
        comp=dummy, fc_dir=dummy, fc_refname="x", id_dir=dummy, id_refname="x",
        fsr_table=dummy, instrument=instrument)


def test_assert_matches_passes_and_raises():
    cfg = InstrumentConfig.from_header(_hdr("WIDE", "100", "4"))
    _calib(cfg).assert_matches(_hdr("WIDE", "100", "4"))  # no raise
    with pytest.raises(CalibrationMismatch, match="wrong run, setting, mode"):
        _calib(cfg).assert_matches(_hdr("HIRES-Y", "100", "2"))


def test_assert_matches_noop_without_provenance():
    # No instrument on the calib, or no keywords on the frame -> no check.
    _calib(None).assert_matches(_hdr())
    cfg = InstrumentConfig.from_header(_hdr("WIDE", "100", "4"))
    _calib(cfg).assert_matches(fits.Header())  # frame has no INSTMODE
