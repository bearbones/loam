"""Regression tests for property-fuzzed voice synthesis edge cases.

    python3 tools/test_fuzz_voices.py
    python3 -m pytest -q tools/test_fuzz_voices.py
"""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from loam import SR, nihon, texture, winds


def test_ryuteki_short_notes_are_finite():
    """ryuteki._center sliced _if_track()[0.4*SR : (dur-0.25)*SR], which is
    empty for every note with dur <= 0.65 s, making np.median() return NaN and
    turning the entire note into NaNs."""
    for dur in (0.12, 0.25, 0.50, 0.65):
        y = nihon.ryuteki(587.33, dur, flip_at=0.5 * dur, graces=(0.4 * dur,), seed=2)
        assert y.shape == (int(dur * SR),)
        assert np.all(np.isfinite(y)), f"dur={dur}: non-finite samples"
        assert 0.0 < float(np.max(np.abs(y))) <= 1.0


def test_shakuhachi_short_notes_do_not_crash():
    """shakuhachi's 0.25 s IF-drift knot loop produced an empty knot list for
    dur <= 0.2547 s, crashing np.interp(t, kc, kv) with ValueError."""
    for dur in (0.08, 0.15, 0.25):
        y = nihon.shakuhachi(293.66, dur, komibuki=0.4, seed=1)
        assert y.shape == (int(dur * SR),)
        assert np.all(np.isfinite(y)), f"dur={dur}: non-finite samples"
        assert 0.0 < float(np.max(np.abs(y))) <= 1.0


def test_winds_shorter_than_their_fades_and_zero_release():
    """Notes shorter than the attack or release fade, and zero-release
    notes, render without slice broadcast crashes."""
    voices = (
        lambda d: winds.flute(440.0, d, seed=1),
        lambda d: winds.ney(440.0, d, seed=1),
        lambda d: winds.reedpipe(440.0, d, seed=1),
        lambda d: nihon.shakuhachi(293.66, d, seed=1),
        lambda d: nihon.hichiriki(329.63, d, seed=1),
        lambda d: nihon.ryuteki(587.33, d, seed=1),
    )
    for fn in voices:
        for dur in (0.02, 0.045):
            y = fn(dur)
            assert y.shape == (int(dur * SR),)
            assert np.all(np.isfinite(y))
            assert float(np.max(np.abs(y))) <= 1.0
    # release_s=0.0 previously indexed env[-0:] (all n samples) against shape (0,)
    for fn in (winds.flute, winds.reedpipe):
        y = fn(440.0, 0.25, release_s=0.0, seed=1)
        assert y.shape == (int(0.25 * SR),) and np.all(np.isfinite(y))


def test_caustics_circular_wrap_exceeding_one_loop():
    """caustics(..., wrap=True) promises circular tail placement, but tails
    wrapping past 2*n - i0 crashed with a slice-shape ValueError."""
    for dur_s, t60_hi in ((0.25, 0.85), (0.50, 0.85), (1.20, 1.80)):
        y = texture.caustics(dur_s, ripple_hz=2.0, lam_max=25.0,
                             t60_lo=0.40, t60_hi=t60_hi, wrap=True, seed=4)
        assert y.shape == (int(dur_s * SR), 2)
        assert np.all(np.isfinite(y))
        assert float(np.max(np.abs(y))) > 0.0
    y_short = texture.caustics(0.04, lam_max=40.0, wrap=True, seed=0)
    assert y_short.shape == (int(0.04 * SR), 2) and np.all(np.isfinite(y_short))


def test_textures_short_loops_and_fractional_ends():
    """Textures render loops shorter than wind's 0.5 s warmup, and cicada
    accepts an end time that falls between two samples."""
    stereo_fns = (
        texture.rain,
        texture.wind,
        texture.fire,
        texture.bubbles,
        texture.caustics,
    )
    for fn in stereo_fns:
        y = fn(0.15, seed=1)
        assert y.shape == (int(0.15 * SR), 2), fn.__name__
        assert np.all(np.isfinite(y))
    for dur in (0.05, 0.05 + 0.8 / SR):
        y = texture.cicada(dur, rate=400.0, jitter=0.0, seed=0)
        assert y.shape == (int(dur * SR),)
        assert np.all(np.isfinite(y))


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print(f"  PASS {name}")
    print("FUZZ VOICES: PASS")
