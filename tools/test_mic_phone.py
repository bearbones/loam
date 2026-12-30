"""loam.mic.phone and tools/mic_phone_measure.py keep their promises.
python3 tools/test_mic_phone.py

The tables are checked against a second copy typed here. Every
capability has a known answer (the table itself, a closed form, the
Fourier series of the nonlinearity, a simulated recording of a known
curve), a negative control that must fail the same check (the wall
profiles of loud.PROFILES, a filter a quarter as long, constants
fitted to the wrong kind of filter, a plain gain, the harmonics
with the band they were made from left in, a reading that skips the
clock correction or keeps the bands under the room, a recording
with its clicks gone), and an identity (a flat curve, a muted path,
a gain, the test signal as its own recording). Signals are synthetic
and at most six seconds long, the 24-second test signal of the
measuring tool apart.
Nothing is written outside a temporary directory, and no test needs
ffmpeg. Run as a script, each PASS is followed by what was measured
beside its target.
"""
import ast
import contextlib
import io
import json
import sys
import tempfile
import traceback
import unittest
import warnings
from functools import lru_cache
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares
from scipy.signal import bilinear, butter, freqs, freqz, sosfilt, sosfreqz

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))
import mic_phone_measure as measure  # noqa: E402

from loam.mic import files, loud, phone, rulers  # noqa: E402

# The four tables, typed here a second time so that the control does
# not read the constants it is checking: Hz, typical, thin, full,
# moderate.
TABLE = """
  100 -38.0 -42.8 -33.3 -23.0
  125 -32.4 -35.6 -29.3 -13.2
  160 -25.9 -27.8 -20.1  -9.6
  200 -23.5 -26.8 -17.6  -6.6
  250 -20.5 -22.7 -17.7  -6.5
  315 -18.4 -21.6 -14.2  -4.8
  400 -15.7 -20.5 -12.9  -6.8
  500 -11.2 -15.2  -7.2  -5.8
  630  -8.1 -13.1  -6.8  -3.9
  800  -5.9  -7.5  -4.8  -4.4
 1000  -3.1  -4.7  -1.9  -5.8
 1250  -1.6  -2.2   0.2  -1.9
 1600  -1.3  -2.5   0.6   0.9
 2000   0.8   0.3   1.5   2.0
 2500   1.5   0.3   2.1   0.7
 3150   1.5   0.7   2.4   0.3
 4000   2.0   1.1   3.6   3.8
 5000   1.2  -0.3   2.9   4.9
 6300  -0.6  -2.4   1.0   8.7
 8000  -1.8  -4.5  -0.2   7.4
10000  -4.3  -6.1  -1.1   1.9
12500  -8.7 -11.1  -4.6   0.1
16000 -17.2 -17.8 -14.7 -17.1
"""
NAMES = ("typical", "thin", "full", "moderate")
ROWS = np.array([[float(v) for v in line.split()]
        for line in TABLE.strip().splitlines()])
HZ = ROWS[:, 0]
WANT = {name: ROWS[:, 1 + i] for i, name in enumerate(NAMES)}
MID = (HZ >= 1000.0) & (HZ <= 4000.0)
# loud.PROFILES as it stood before the tables were added beside it
PROFILES = {
    "phone_line": dict(measure="gated", sr=48000, hp=(4, 400.0),
            lp=(1, 9000.0), ear=(1, 1500.0, 0.55), block_s=0.1,
            hop_s=0.025, gate=0.1, limit_db=None),
    "phone_knock": dict(measure="energy", hp=(2, 500.0), limit_db=-7.0),
    "laptop_220": dict(measure="momentary", hp=(4, 220.0), limit_db=-9.0),
}
FLAT = dict(db=(0.0,) * 23, below=0.0, above=0.0)
# what phone.py and the measuring tool may import beside loam itself
ALLOWED = {"numpy", "scipy", "functools"}
ALLOWED_TOOL = ALLOWED | {"argparse", "json", "os", "sys", "pathlib", "loam"}
SR = 48000
NOTES = []


def _note(what: str, measured, target) -> None:
    """Remember a measured value beside its target for the runner."""
    NOTES.append(f"{what}: {measured} (target {target})")


def _raises(kind, fn, *args, **kw) -> str:
    try:
        fn(*args, **kw)
    except kind as e:
        return str(e)
    raise AssertionError(f"{fn.__name__} took {args} {kw}")


# ------------------------------------------------------------- fixtures

@lru_cache(maxsize=64)
def _tone(hz: float, sr: int = SR, secs: float = 1.0, amp: float = 0.2):
    """A sine with 50 ms raised-cosine ends."""
    n = int(sr * secs)
    x = amp * np.sin(2 * np.pi * hz * np.arange(n) / sr)
    k = int(0.05 * sr)
    r = 0.5 - 0.5 * np.cos(np.pi * np.arange(k) / k)
    x[:k] *= r
    x[-k:] *= r[::-1]
    x.setflags(write=False)
    return x


def _shaped(gain, n: int, seed: int, sr: int = SR) -> np.ndarray:
    """n samples of Gaussian noise at 0.1 RMS whose spectrum is
    gain(f) in amplitude."""
    spec = np.fft.rfft(np.random.default_rng(seed).standard_normal(n))
    with np.errstate(divide="ignore", invalid="ignore"):
        g = np.nan_to_num(gain(np.fft.rfftfreq(n, 1.0 / sr)), posinf=0.0)
    x = np.fft.irfft(spec * g, n)
    x *= 0.1 / np.sqrt(np.mean(x * x))
    x.setflags(write=False)
    return x


@lru_cache(maxsize=16)
def _band_noise(seed: int = 0, pink: bool = False):
    """Noise from 1 to 4 kHz and nothing outside: white, or pink."""
    return _shaped(lambda f: ((f >= 1000.0) & (f <= 4000.0))
            * (f ** -0.5 if pink else 1.0), 4 * SR, seed)


@lru_cache(maxsize=8)
def _speech_noise(seed: int = 0, sr: int = SR):
    """Speech-shaped noise: a power spectrum flat from 100 to 500 Hz,
    9 dB per octave down above 500 Hz and 12 dB per octave down below
    100 Hz."""
    return _shaped(lambda f: np.where(f > 500.0, (f / 500.0) ** -1.5,
            np.where(f < 100.0, (f / 100.0) ** 2.0, 1.0)), 4 * sr, seed, sr)


@lru_cache(maxsize=16)
def _body(hz: float, tau: float = 0.06, amp: float = 0.5):
    """The body of an impact: 0.1 s of silence, then a sine that
    starts at a zero crossing and decays with time constant tau."""
    t = np.arange(int(0.6 * SR)) / SR
    x = np.concatenate([np.zeros(int(0.1 * SR)),
            amp * np.sin(2 * np.pi * hz * t) * np.exp(-t / tau)])
    x.setflags(write=False)
    return x


def _line_db(x: np.ndarray, hz: float) -> float:
    """Amplitude in dB of the line at hz in one second of x, hz a
    whole number."""
    assert len(x) == SR and hz == int(hz)
    return 20 * np.log10(np.abs(np.fft.rfft(x)[int(hz)]) / (SR / 2) + 1e-300)


def _rise(x: np.ndarray, y: np.ndarray, curve="typical") -> tuple:
    """(rise in K-weighted level from x to y through the speaker,
    the same full range), read with loud's own filter."""
    def level(v):
        p, rate = loud._k_power(v, SR, "single", 0.1)
        return 10 * np.log10(p.sum() / rate)
    return (level(phone.speaker(y, SR, curve))
            - level(phone.speaker(x, SR, curve)), level(y) - level(x))


def _room(n: int, db: float, seed: int) -> np.ndarray:
    """Room noise: 9 dB per octave up toward the bass, nothing under
    50 Hz, at db dBFS RMS."""
    return 10 ** (db / 20) / 0.1 * _shaped(lambda f: np.where(
            f < 50.0, 0.0, f ** -1.5), n, seed)


@lru_cache(maxsize=8)
def _recording(ppm: float = 0.0, delay_s: float = 0.0, room_db=None,
        reflect=None, curve="typical"):
    """A simulated recording of the test signal: through a known
    curve (None: no speaker at all), an optional reflection (delay in
    s, gain), a clock ppm parts per million slow, a delay, and room
    noise (seed 2)."""
    y, _ = measure.signal()
    if curve is not None:
        y = phone.speaker(y, SR, curve)
    if reflect:
        k = int(round(reflect[0] * SR))
        y = np.concatenate([y, np.zeros(k)])
        y[k:] += reflect[1] * y[:-k].copy()
    if ppm:
        y = files.warp(y, SR, 1.0 / (1.0 + ppm * 1e-6))
    y = np.concatenate([np.zeros(int(round(delay_s * SR))), y,
            np.zeros(SR // 4)])
    if room_db is not None:
        y = y + _room(len(y), room_db, 2)
    y.setflags(write=False)
    return y


@lru_cache(maxsize=16)
def _read(drift: bool = True, keep_db=None, **kw) -> dict:
    """analyse() of a simulated recording; kw is _recording's.
    keep_db None is the tool's own threshold, not passed at all."""
    opt = {} if keep_db is None else dict(room_db=keep_db)
    return measure.analyse(_recording(**kw), SR, drift=drift, **opt)


def _noise(n: int, db: float, seed: int, lo: float = 0.0, hi: float = 1e9,
        slope: float = 0.0) -> np.ndarray:
    """Noise at db dBFS RMS between lo and hi Hz, its amplitude
    falling as f ** slope: white as it stands."""
    with np.errstate(divide="ignore"):
        return 10 ** (db / 20) / 0.1 * _shaped(lambda f: np.where(
                (f >= max(lo, 1.0)) & (f <= hi), f ** slope, 0.0), n, seed)


def _band_levels(curve: str = "typical") -> np.ndarray:
    """What a third-octave analyser reads of a curve: the mean power
    of each band on a log-frequency axis, re the mean of the seven
    bands from 1 to 4 kHz. A second implementation of the tool's
    band reading, from the curve and not from a recording."""
    f = np.geomspace(50.0, 23000.0, 40000)
    p = 10 ** (phone.curve_db(f, curve) / 10)
    out = np.array([10 * np.log10(p[(f >= hz * 2 ** (-1 / 6))
            & (f < hz * 2 ** (1 / 6))].mean()) for hz in HZ])
    return out - out[MID].mean()


# ---------------------------------------------------------------- curves

def test_curves_are_the_tables():
    """The four tables hold the typed copy, loud.PHONE_CURVES is the
    same object, and loud.PROFILES is what it was."""
    assert phone.CURVES is loud.PHONE_CURVES
    assert phone.BANDS_HZ is loud.PHONE_BANDS_HZ
    assert tuple(phone.BANDS_HZ) == tuple(HZ) and len(HZ) == 23
    assert tuple(phone.CURVES) == NAMES
    for name in NAMES:
        c = phone.CURVES[name]
        assert set(c) == {"db", "below", "above"}, name
        assert c["db"] == tuple(WANT[name]), name
        assert (c["below"], c["above"]) == (12.0, 24.0), name
    assert loud.PROFILES == PROFILES and list(loud.PROFILES) == list(PROFILES)
    # the shape: a tilt of some 8 dB per octave from 250 Hz to
    # 1.25 kHz, steeper below, a plateau from 2 to 8 kHz, a fall above
    typ = WANT["typical"]
    tilt = (typ[11] - typ[4]) / np.log2(1250.0 / 250.0)
    under = (typ[4] - typ[0]) / np.log2(250.0 / 100.0)
    _note("typical: dB per octave from 250 Hz to 1.25 kHz; from 100 to 250 Hz",
            f"{tilt:.1f}; {under:.1f}", "8.1; 13.2")
    assert 7.5 < tilt < 8.7 and 12.5 < under < 14.0
    assert np.abs(typ[13:20]).max() <= 2.0 and typ[22] < typ[20] - 10.0
    # relative to the 1 to 4 kHz mean: the median and the mean of two
    # sit at 0, the quartiles to either side
    mids = {n: round(float(WANT[n][MID].mean()), 2) for n in NAMES}
    _note("mean of the seven bands from 1 to 4 kHz", mids,
            "-0.03, -1.0, 1.21, 0.0")
    assert mids == dict(typical=-0.03, thin=-1.0, full=1.21, moderate=0.0)
    # known answers: the centres, a point between two, the slopes
    for name in NAMES:
        got = phone.curve_db(HZ, name)
        assert np.array_equal(got, WANT[name]), name
    mid = phone.curve_db(np.sqrt(12500.0 * 16000.0))
    assert abs(mid - (-8.7 - 17.2) / 2) < 1e-9, mid
    assert isinstance(mid, float)
    assert abs(phone.curve_db(np.sqrt(500.0 * 630.0)) + 9.65) < 1e-9
    assert abs(phone.curve_db(50.0) - (-38.0 - 12.0)) < 1e-9
    assert abs(phone.curve_db(25.0, "full") - (-33.3 - 24.0)) < 1e-9
    assert abs(phone.curve_db(32000.0) - (-17.2 - 24.0)) < 1e-9
    assert phone.curve_db(0.0) == float("-inf")
    # negative control: the same two points joined on a linear axis
    lin = np.interp(np.sqrt(12500.0 * 16000.0), [12500.0, 16000.0],
            [-8.7, -17.2])
    _note("typical at 14.1 kHz, log axis and linear", f"{mid:.3f}, {lin:.3f}",
            "-12.95, and more than 0.2 dB apart")
    assert abs(lin - mid) > 0.2
    # identity: the flat curve is flat everywhere, 0 Hz included
    f = np.array([0.0, 1.0, 100.0, 1000.0, 16000.0, 96000.0])
    assert np.array_equal(phone.curve_db(f, FLAT), np.zeros(6))
    # a band not measured: the line runs between its neighbours, and
    # the slopes start from the outermost bands that were
    part = dict(db=(None, None) + phone.CURVES["typical"]["db"][2:9]
            + (float("nan"),) + phone.CURVES["typical"]["db"][10:],
            below=12.0, above=24.0)
    line = np.interp(np.log2(800.0), np.log2([630.0, 1000.0]), [-8.1, -3.1])
    assert abs(phone.curve_db(800.0, part) - line) < 1e-9
    assert abs(phone.curve_db(80.0, part) - (-25.9 - 12.0)) < 1e-9
    assert phone.curve_db(2000.0, part) == 0.8
    # refusals
    assert "unknown curve" in _raises(ValueError, phone.curve_db, 1e3, "fat")
    for bad in (dict(db=(0.0,) * 22, below=0.0, above=0.0), dict(db=FLAT["db"]),
            dict(db=(None,) * 23, below=0.0, above=0.0), [0.0] * 23,
            dict(db=FLAT["db"], below=float("nan"), above=0.0)):
        _raises(ValueError, phone.curve_db, 1000.0, bad)
    _raises(ValueError, phone.curve_db, -1.0)
    # a curve that rises without end toward 0 Hz is refused by name,
    # by every door, before it can make a filter of NaN
    up = dict(db=FLAT["db"], below=-6.0, above=0.0)
    for fn, args in ((phone.curve_db, (0.0, up)), (phone.fir, (SR, up)),
            (phone.speaker, (np.ones(8), SR, up)),
            (phone.loss, (_tone(500.0), SR, up))):
        assert "slope below" in _raises(ValueError, fn, *args), fn.__name__
    # ... and the same slope the other way round is a curve like any
    assert np.isfinite(phone.speaker(np.ones(8), SR,
            dict(db=FLAT["db"], below=6.0, above=-6.0))).all()


def _fir_error(sr: int, name: str, taps: int = 4096) -> float:
    """Worst departure of fir() from the table at the band centres
    under Nyquist, dB."""
    f = HZ[HZ < 0.5 * sr]
    _, h = freqz(phone.fir(sr, name, taps), worN=f, fs=sr)
    return float(np.abs(20 * np.log10(np.abs(h)) - WANT[name][HZ < 0.5 * sr]
            ).max())


def test_fir_reproduces_the_table():
    """The filter's magnitude is the table, at 44.1 and 48 kHz and
    below; the error is set by sr / taps."""
    worst = {sr: max(_fir_error(sr, n) for n in NAMES)
            for sr in (8000, 16000, 24000, 32000, 44100, 48000)}
    _note("worst band of the four curves by rate, dB",
            {k: round(v, 3) for k, v in worst.items()},
            "under 0.2: 0.03, 0.05, 0.08, 0.11, 0.17, 0.18")
    assert all(v < 0.2 for v in worst.values()), worst
    assert 0.15 < worst[48000] and worst[8000] < 0.05, worst
    typ = _fir_error(48000, "typical")
    _note("typical at 48 kHz", round(typ, 3), "0.06 +/- 0.02")
    assert 0.04 < typ < 0.08, typ
    # between the centres and out along both slopes
    for sr in (44100, 48000):
        f = np.geomspace(40.0, 0.49 * sr, 600)
        for name in NAMES:
            _, h = freqz(phone.fir(sr, name), worN=f, fs=sr)
            e = np.abs(20 * np.log10(np.abs(h)) - phone.curve_db(f, name))
            assert e.max() < 0.2, f"{sr} {name}: {e.max()} at {f[e.argmax()]}"
    # negative control: a filter a quarter as long misses that bound,
    # and so does the default length at four times the rate
    short = max(_fir_error(48000, n, 1024) for n in NAMES)
    fast = {sr: max(_fir_error(sr, n) for n in NAMES) for sr in (96000, 192000)}
    _note("1024 taps at 48 kHz; 4096 at 96 and 192 kHz",
            f"{short:.3f}; {fast[96000]:.3f}, {fast[192000]:.3f}",
            "0.6 to 0.9; 0.32, 0.69: all past 0.2")
    assert 0.6 < short < 0.9, short
    assert 0.25 < fast[96000] < 0.4 and 0.55 < fast[192000] < 0.85, fast
    assert 0.25 < _fir_error(48000, "typical", 1024) < 0.35
    # ... which the length speaker() picks at those rates puts right
    kept = {sr: max(_fir_error(sr, n, phone._taps(sr)) for n in NAMES)
            for sr in (96000, 192000)}
    assert (phone._taps(48000), phone._taps(96000), phone._taps(192000),
            phone._taps(8000)) == (4096, 8192, 16384, 4096)
    assert all(v < 0.2 for v in kept.values()), kept
    # minimum phase: the energy comes first. Half of it in the first
    # sample or two; a linear-phase filter of this length would have
    # its middle at 43 ms
    h = phone.fir(48000, "typical")
    early = np.cumsum(h * h) / np.sum(h * h)
    first = int(np.searchsorted(early, 0.5))
    _note("typical at 48 kHz: sample by which half, and 99.9 %, of the "
            "energy is in", f"{first}, {int(np.searchsorted(early, 0.999))}",
            "0 or 1, and under 48 (1 ms)")
    assert first <= 1 and np.searchsorted(early, 0.999) < 48
    # identity: the flat curve is one sample of 1.0 and nothing else
    flat = phone.fir(48000, FLAT)
    assert flat[0] == 1.0 and not flat[1:].any(), flat[:3]
    # cached, read-only, and the same numbers each time
    assert phone.fir(48000, "typical") is h and not h.flags.writeable
    assert phone.fir(48000, dict(phone.CURVES["typical"])) is h
    # ... also for a curve with bands not measured, however they are
    # written: None as JSON gives it, NaN, or one of each
    part = phone.CURVES["typical"]["db"][2:]
    forms = [dict(db=a + part, below=12.0, above=24.0) for a in (
            (None, None), (float("nan"), np.nan), (None, np.float64("nan")))]
    forms.append(json.loads(json.dumps(forms[0])))
    one = phone.fir(48000, forms[0])
    assert all(phone.fir(48000, c) is one for c in forms) and one is not h
    before = phone._fir.cache_info().misses
    for c in forms:
        phone.speaker(np.ones(16), 48000, c)
        phone.loss(_tone(500.0), 48000, c)
    assert phone._fir.cache_info().misses == before
    assert len({phone._curve(c) for c in forms}) == 1
    assert len(phone.fir(44100, "thin", 512)) == 512
    # the floor the curve is held above: far enough down that the
    # filter follows the slope under the table, and holds 0 Hz
    f = np.array([0.0, 5.0, 10.0, 20.0])
    _, low = freqz(h, worN=f, fs=48000)
    low = 20 * np.log10(np.abs(low))
    want = phone.curve_db(f[1:])
    _note("typical at 48 kHz, filter at 0, 5, 10, 20 Hz; the curve at 5, "
            "10, 20 Hz", f"{np.round(low, 1).tolist()}; "
            f"{np.round(want, 1).tolist()}",
            "-115.0, -89.5, -78.0, -65.9; -89.9, -77.9, -65.9")
    assert np.abs(low[1:] - want).max() < 0.5 and -125.0 < low[0] < -105.0
    assert phone.FIR_FLOOR_DB == -150.0
    assert min(phone.curve_db(0.21, n) for n in NAMES) > -150.0
    assert min(phone.curve_db(0.20, n) for n in NAMES) < -150.0
    for bad in (1, 4096.5, -4):
        _raises(ValueError, phone.fir, 48000, "typical", bad)
    _raises(ValueError, phone.fir, 44100.5)


def test_speaker_is_identity_on_a_flat_curve():
    """speaker() is x through fir(): length, alignment, the flat
    curve, and what it refuses."""
    x = np.array(_speech_noise()[:SR])
    y = phone.speaker(x, SR, FLAT)
    assert len(y) == len(x) + 4095
    off = max(np.abs(y[:len(x)] - x).max(), np.abs(y[len(x):]).max())
    _note("flat curve: largest departure from the input", f"{off:.1e}",
            "rounding, under 1e-12")
    assert off < 1e-12, off
    assert len(phone.speaker(x, 96000, FLAT)) == len(x) + 8191
    # negative control: 23 zeros with the tables' own slopes is not
    # the input. The slopes are part of a curve
    sloped = phone.speaker(x, SR, dict(FLAT, below=12.0, above=24.0))
    left = 10 * np.log10(np.sum((sloped[:len(x)] - x) ** 2) / np.sum(x * x))
    _note("flat table with the slopes 12 and 24: residual re the input",
            f"{left:.1f} dB", "above -20")
    assert left > -20.0, left
    # known answer: the convolution, written out
    y = phone.speaker(x[:3000], SR)
    ref = np.convolve(x[:3000], phone.fir(SR, "typical"))
    assert len(y) == len(ref) and np.abs(y - ref).max() < 1e-12
    # a click stays where it was: nothing arrives before it, and its
    # peak is the filter's largest tap: the second at 48 kHz, one
    # sample on, and further on in samples (not in time) at the rates
    # where the filter is longer
    click = np.zeros(2000)
    click[700] = 1.0
    late = {}
    for sr in (8000, 16000, 44100, 48000, 96000, 192000):
        y = phone.speaker(click, sr)
        late[sr] = int(np.argmax(np.abs(y))) - 700
        assert np.abs(y[:700]).max() < 1e-12, sr
        taps = {int(np.argmax(np.abs(phone.fir(sr, n, phone._taps(sr)))))
                for n in NAMES}
        assert late[sr] in taps and max(taps) - min(taps) <= 1, (sr, taps)
    _note("a click's peak, samples after the click, at 8, 16, 44.1, 48, 96, "
            "192 kHz", list(late.values()), "1, 0, 1, 1, 3, 7")
    assert list(late.values()) == [1, 0, 1, 1, 3, 7], late
    us = [1e6 * late[sr] / sr for sr in (44100, 48000, 96000, 192000)]
    assert 20.0 < min(us) and max(us) < 42.0, us
    assert int(np.argmax(np.abs(phone.fir(192000, "moderate", 16384)))) == 8
    # no gain behind the caller: a tone at 2 kHz, where typical reads
    # +0.8 dB, comes out 0.8 dB up
    t = _tone(2000.0)
    y = phone.speaker(t, SR)
    up = 10 * np.log10(np.sum(y * y) / np.sum(t * t))
    assert abs(up - 0.8) < 0.02, up
    # mono only, floats only, and no samples in is no samples out
    assert "to_mono" in _raises(ValueError, phone.speaker,
            np.zeros((100, 2)), SR)
    assert "integer" in _raises(ValueError, phone.speaker,
            np.zeros(100, dtype=np.int16), SR)
    _raises(ValueError, phone.speaker, np.array([0.0, np.nan]), SR)
    assert len(phone.speaker(np.zeros(0), SR)) == 0


# ------------------------------------------------------------------ loss

def test_loss_reads_zero_on_the_reference_band():
    """White noise from 1 to 4 kHz reads 0 on every curve; the
    offsets are the stated ones."""
    stated = dict(typical=-1.05, thin=-0.15, full=-2.11, moderate=-1.24)
    got = {n: phone.offset_db(n) for n in NAMES}
    _note("offsets", {n: round(v, 3) for n, v in got.items()}, stated)
    assert all(abs(got[n] - stated[n]) < 0.006 for n in NAMES), got
    assert phone.offset_db(FLAT) == 0.0
    seen = [phone.loss(_band_noise(seed), SR, n)
            for seed in range(3) for n in NAMES]
    _note("white noise, 1 to 4 kHz, three seeds and four curves: loss",
            f"{min(seen):+.4f} to {max(seen):+.4f}", "0 +/- 0.03")
    assert max(abs(v) for v in seen) < 0.03, seen
    # negative control: pink noise over the same band does not read 0
    pink = phone.loss(_band_noise(0, True), SR)
    _note("pink noise, 1 to 4 kHz", f"{pink:+.3f}", "+0.40 +/- 0.05")
    assert 0.35 < pink < 0.45, pink
    # identity: a gain, and silence round the sound, change nothing
    x = np.array(_band_noise(0)[:SR])
    one = phone.loss(x, SR)
    assert abs(phone.loss(0.01 * x, SR) - one) < 1e-9
    wide = np.concatenate([np.zeros(SR // 2), x, np.zeros(SR)])
    assert abs(phone.loss(wide, SR) - one) < 1e-6, phone.loss(wide, SR) - one
    assert abs(phone.loss(x, SR, FLAT)) < 1e-9
    # silence and no samples have no loss; stereo is refused
    assert np.isnan(phone.loss(np.zeros(1000), SR))
    assert np.isnan(phone.loss(np.zeros(0), SR))
    assert "to_mono" in _raises(ValueError, phone.loss, np.zeros((9, 2)), SR)
    _raises(ValueError, phone.loss, x, SR, "fat")


def test_loss_of_tones_is_the_table():
    """A tone at a band centre loses the table's value there, less
    the offset."""
    off = phone.offset_db()
    err = [phone.loss(_tone(hz), SR) - (-db - off)
            for hz, db in zip(HZ, WANT["typical"], strict=True)]
    _note("23 tones on typical: worst departure from the table",
            f"{max(np.abs(err)):.3f} dB at {HZ[np.argmax(np.abs(err))]:g} Hz",
            "under 0.1")
    assert max(np.abs(err)) < 0.1, err
    got = [phone.loss(_tone(hz, secs=2.0), SR)
            for hz in (1000.0, 500.0, 300.0, 200.0, 100.0)]
    _note("1 kHz, 500, 300, 200, 100 Hz", [round(v, 2) for v in got],
            "4.15, 12.25, 19.89, 24.53, 38.99")
    for v, want in zip(got, (4.15, 12.25, 19.89, 24.53, 38.99), strict=True):
        assert abs(v - want) < 0.03, got
    for name in NAMES[1:]:
        v = phone.loss(_tone(500.0), SR, name)
        assert abs(v + WANT[name][7] + phone.offset_db(name)) < 0.1, name
    # identity: the rate the tone arrives at does not move the reading
    rates = {sr: phone.loss(_tone(500.0, sr), sr)
            for sr in (16000, 44100, 48000, 96000)}
    _note("500 Hz at 16, 44.1, 48, 96 kHz",
            [round(v, 3) for v in rates.values()], "within 0.05 of each other")
    assert np.ptp(list(rates.values())) < 0.05, rates


def test_wall_profiles_miss_the_tilt():
    """Negative control for the ruler: the three models with a corner
    take 3 dB or less from a 500 Hz tone, where the measured phones
    take 11.2 dB."""
    t = _tone(500.0, secs=2.0)
    check = -WANT["typical"][7] - phone.offset_db()     # 12.25

    def passes(lost: float) -> bool:
        return abs(lost - check) < 0.3

    mine = phone.loss(t, SR)
    walls = {p: -loud.small_speaker_loss_db(t, SR, p) for p in loud.PROFILES}
    _note("500 Hz: phone.loss, then the three profiles",
            f"{mine:.2f}; " + ", ".join(f"{v:.2f}" for v in walls.values()),
            "12.25; 0.68, 3.01, 0.01")
    assert passes(mine)
    assert not any(passes(v) for v in walls.values()), walls
    assert all(v < 3.1 for v in walls.values()), walls


def test_loss_of_speech_shaped_noise():
    """Plain speech-shaped noise loses 8 LU on the typical curve, and
    more the duller it is; relative_loss is the difference."""
    seen = [phone.loss(_speech_noise(seed), SR) for seed in range(3)]
    _note("speech-shaped noise, three seeds", [round(v, 2) for v in seen],
            "7.97 to 8.13")
    assert all(7.85 < v < 8.25 for v in seen), seen
    x = _speech_noise(0)
    row = [phone.loss(x, SR, n) for n in NAMES]
    _note("typical, thin, full, moderate", [round(v, 2) for v in row],
            "8.11, 8.74, 7.60, 5.32")
    for v, want in zip(row, (8.11, 8.74, 7.60, 5.32), strict=True):
        assert abs(v - want) < 0.05, row
    dull = [phone.loss(sosfilt(butter(4, hz, "low", fs=SR, output="sos"), x),
            SR) for hz in (1500.0, 1000.0, 500.0)]
    _note("low-passed at 1.5 kHz, 1 kHz, 500 Hz (24 dB per octave)",
            [round(v, 2) for v in dull], "10.53, 12.24, 17.00")
    for v, want in zip(dull, (10.53, 12.24, 17.00), strict=True):
        assert abs(v - want) < 0.05, dull
    # relative_loss: against a reference at another rate
    low = sosfilt(butter(4, 500.0, "low", fs=SR, output="sos"), x)
    ref = _speech_noise(0, 44100)
    rel = phone.relative_loss(low, SR, ref, 44100)
    _note("the 500 Hz low-pass against plain noise at 44.1 kHz",
            round(rel, 2), "8.9 +/- 0.3")
    assert abs(rel - (dull[2] - phone.loss(ref, 44100))) < 1e-9
    assert 8.6 < rel < 9.2, rel
    # identity: a sound against itself, and the offset cancels
    assert phone.relative_loss(x, SR, x, SR) == 0.0
    a = phone.relative_loss(low, SR, x, SR, "thin")
    b = phone.loss(low, SR, "thin") - phone.loss(x, SR, "thin")
    assert abs(a - b) < 1e-9
    # negative control: read as an absolute loss the reference line
    # itself is past any small threshold; the relative figure is 0
    assert phone.loss(x, SR) > 7.0


def test_loss_of_impact_bodies():
    """A decaying low sine loses nearly what a steady tone there
    does, less the part of its onset that lies higher up."""
    got = [phone.loss(_body(hz), SR) for hz in (80.0, 200.0, 500.0)]
    _note("bodies at 80, 200, 500 Hz, 60 ms time constant",
            [round(v, 2) for v in got], "39.98, 24.36, 12.26")
    for v, want in zip(got, (39.98, 24.36, 12.26), strict=True):
        assert abs(v - want) < 0.05, got
    steady = -phone.curve_db(80.0) - phone.offset_db()
    by_tau = [phone.loss(_body(80.0, tau), SR) for tau in (0.03, 0.12)]
    _note("80 Hz: 30 ms, 120 ms, and a steady tone",
            f"{by_tau[0]:.2f}, {by_tau[1]:.2f}, {steady:.2f}",
            "38.16, 41.22, 42.91")
    assert by_tau[0] < got[0] < by_tau[1] < steady
    assert abs(by_tau[0] - 38.16) < 0.05 and abs(by_tau[1] - 41.22) < 0.05


# --------------------------------------------------------------- biquads

def _shortcut_db(sr: int, c: dict = phone.BIQUADS) -> np.ndarray:
    """The two filters and the gain at the 23 bands, as the bilinear
    transform of the analogue second-order sections with the corner
    pre-warped: a second way to the cookbook's coefficients."""
    out = np.full(len(HZ), c["gain_db"])
    for kind in ("hp", "lp"):
        w = 2 * sr * np.tan(np.pi * c[kind + "_hz"] / sr)
        num = [1.0, 0.0, 0.0] if kind == "hp" else [0.0, 0.0, w * w]
        b, a = bilinear(num, [1.0, w / c[kind + "_q"], w * w], sr)
        out = out + 20 * np.log10(np.abs(freqz(b, a, worN=HZ, fs=sr)[1]))
    return out


def test_biquads_follow_the_typical_curve():
    """BIQUADS is the least-squares fit of two biquads to the typical
    table at 44.1 and 48 kHz; constants fitted to analogue prototypes
    are not."""
    seen = {}
    for sr in (48000, 44100):
        _, h = sosfreqz(phone.biquads(sr), worN=HZ, fs=sr)
        mine = 20 * np.log10(np.abs(h))
        assert np.abs(mine - _shortcut_db(sr)).max() < 1e-9
        e = mine - WANT["typical"]
        seen[sr] = (float(np.sqrt(np.mean(e * e))), float(np.abs(e).max()),
                float(HZ[np.abs(e).argmax()]))
    _note("RMS, worst band (dB, at Hz) at 48 and 44.1 kHz",
            [tuple(round(v, 3) for v in s) for s in seen.values()],
            "(0.88, 2.28, 160), (0.85, 2.29, 160)")
    assert abs(seen[48000][0] - 0.88) < 0.01 and abs(seen[44100][0] - 0.85) < 0.01
    assert all(abs(s[1] - 2.285) < 0.02 and s[2] == 160.0 for s in seen.values())
    # negative control: the fit to analogue prototypes. As prototypes
    # its five numbers do what was claimed for them; as biquads they
    # miss the worst-band bound by a wide margin
    old = dict(hp_hz=887.0, hp_q=0.46, lp_hz=6145.0, lp_q=0.89, gain_db=1.9)
    s = 2j * np.pi * HZ
    proto = np.full(len(HZ), old["gain_db"])
    for kind, num in (("hp", [1.0, 0.0, 0.0]), ("lp", [0.0, 0.0, 1.0])):
        w = 2 * np.pi * old[kind + "_hz"]
        _, h = freqs(np.array(num) * (1.0 if kind == "hp" else w * w),
                [1.0, w / old[kind + "_q"], w * w], worN=np.abs(s))
        proto = proto + 20 * np.log10(np.abs(h))
    e = proto - WANT["typical"]
    as_proto = (np.sqrt(np.mean(e * e)), np.abs(e).max())
    wrong = {sr: float(np.abs(_shortcut_db(sr, old) - WANT["typical"]).max())
            for sr in (48000, 44100)}
    _note("887 Hz Q 0.46, 6145 Hz Q 0.89, +1.9 dB: RMS and worst as "
            "prototypes; worst as biquads at 48 and 44.1 kHz",
            f"{as_proto[0]:.3f}, {as_proto[1]:.2f}; {wrong[48000]:.2f}, "
            f"{wrong[44100]:.2f}", "1.145, 2.84; 5.12, 7.45")
    assert abs(as_proto[0] - 1.145) < 0.01 and abs(as_proto[1] - 2.84) < 0.02
    assert wrong[48000] > 4.5 and wrong[44100] > 6.5, wrong
    # the constants are the fit: a search from them stays beside them
    keys = ("hp_hz", "hp_q", "lp_hz", "lp_q", "gain_db")

    def miss(p):
        c = dict(zip(keys, p, strict=True))
        return np.concatenate([_shortcut_db(sr, c) - WANT["typical"]
                for sr in (48000, 44100)])

    fit = least_squares(miss, [phone.BIQUADS[k] for k in keys],
            x_scale=[100.0, 0.1, 1000.0, 0.1, 1.0]).x
    _note("least-squares optimum", [round(float(v), 3) for v in fit],
            "999, 0.408, 7994, 0.519, 4.08")
    for v, k, tol in zip(fit, keys, (5.0, 0.006, 30.0, 0.006, 0.06), strict=True):
        assert abs(v - phone.BIQUADS[k]) < tol, (k, v)
    # register: other rates, and a rate that cannot hold the low-pass
    far = {sr: float(np.abs((_shortcut_db(sr) - WANT["typical"])[HZ < 0.45 * sr]
            ).max()) for sr in (24000, 32000, 96000)}
    _note("worst band at 24, 32, 96 kHz", [round(v, 2) for v in far.values()],
            "6.46, 5.99, 6.41")
    assert all(5.5 < v < 7.0 for v in far.values()), far
    assert "low-pass" in _raises(ValueError, phone.biquads, 16000)
    assert phone.biquads(48000).shape == (2, 6)


# ---------------------------------------------------------- virtual bass

def test_virtual_bass_recovers_a_thud():
    """An 80 Hz body gains 23.5 LU on the phone for 2 LU full range;
    a plain gain gains what it adds."""
    x = _body(80.0)
    y, r = phone.virtual_bass(x, SR)
    _note("80 Hz body, defaults: recovered, added, loss before and after",
            f"{r['recovered']:.2f}, {r['added']:.2f}, {r['loss_before']:.2f}, "
            f"{r['loss_after']:.2f}", "23.51, 1.99, 39.98, 18.45")
    assert abs(r["recovered"] - 23.51) < 0.05 and abs(r["added"] - 1.99) < 0.03
    assert abs(r["loss_after"] - 18.45) < 0.05
    assert abs(r["loss_before"] - 39.98) < 0.05
    assert set(r) == {"recovered", "added", "loss_before", "loss_after",
            "low_db"}
    # the report is what the rulers read
    assert abs(r["loss_before"] - phone.loss(x, SR)) < 1e-9
    assert abs(r["loss_after"] - phone.loss(y, SR)) < 1e-9
    rise = _rise(x, y)
    assert abs(rise[0] - r["recovered"]) < 1e-9
    assert abs(rise[1] - r["added"]) < 1e-9
    assert abs(r["low_db"] + 6.33) < 0.05, r["low_db"]
    assert len(y) == len(x) + 1339

    def worth_it(recovered: float, added: float) -> bool:
        return recovered - added > 10.0

    assert worth_it(r["recovered"], r["added"])
    # negative control: the same level added by a plain gain
    up = _rise(x, files.gain_db(x, r["added"]))
    _note("a plain gain of the same size: rise on the phone, full range",
            f"{up[0]:.4f}, {up[1]:.4f}", "2.05, 2.05: equal")
    assert abs(up[0] - up[1]) < 1e-9 and abs(up[1] - r["added"]) < 1e-9
    assert not worth_it(*up)
    # ... and by more of the low band itself, fundamental and all,
    # which is louder everywhere and no easier to hear
    low = sosfilt(butter(2, 250.0, "low", fs=SR, output="sos"), x)
    more = _rise(x, x + 2.0 * low)
    _note("the low band mixed back at +6 dB: rise on the phone, full range",
            f"{more[0]:.2f}, {more[1]:.2f}", "7.54, 9.29")
    assert abs(more[0] - 7.54) < 0.1 and abs(more[1] - 9.29) < 0.1
    assert not worth_it(*more)
    # drive is the handle: more of it recovers more and adds more
    sweep = [phone.virtual_bass(x, SR, drive=d)[1] for d in (1, 2, 4, 8, 12)]
    rec = [round(s["recovered"], 1) for s in sweep]
    add = [round(s["added"], 2) for s in sweep]
    _note("drive 1, 2, 4, 8, 12: recovered; added", f"{rec}; {add}",
            "5.1, 10.9, 18.9, 26.3, 29.5; 0.03, 0.18, 0.96, 2.90, 4.23")
    assert rec == sorted(rec) and add == sorted(add)
    assert rec == [5.1, 10.9, 18.9, 26.3, 29.5], rec
    assert np.abs(np.array(add) - (0.03, 0.18, 0.96, 2.90, 4.23)).max() < 0.02
    # keep_low=False: the same harmonics and less level full range
    _, bare = phone.virtual_bass(x, SR, keep_low=False)
    _note("keep_low=False: recovered, added",
            f"{bare['recovered']:.2f}, {bare['added']:.2f}", "23.50, -2.36")
    assert abs(bare["recovered"] - r["recovered"]) < 0.1
    assert -2.5 < bare["added"] < -2.2
    # on another phone
    _, thin = phone.virtual_bass(x, SR, curve="thin")
    assert abs(thin["loss_before"] - phone.loss(x, SR, "thin")) < 1e-9
    assert thin["added"] == r["added"] and thin["recovered"] != r["recovered"]
    # what it costs before the onset: the last millisecond, and 9 ms
    on = int(0.1 * SR)
    pk = np.abs(y).max()
    last = 20 * np.log10(np.abs(y[on - 48:on]).max() / pk)
    early = 20 * np.log10(np.abs(y[:on - 432]).max() / pk + 1e-300)
    # ... and nothing at all before the split's half-length, 14.6 ms
    assert np.abs(y[:on - 699]).max() < 1e-12
    _note("output before the onset, dB re peak: last 1 ms; earlier than 9 ms",
            f"{last:.1f}; {early:.1f}", "-23.4; -66.4, under -60")
    assert -24.5 < last < -22.5 and early < -60.0


def test_virtual_bass_harmonics():
    """The harmonics of a steady 80 Hz tone are the Fourier series of
    the nonlinearity through the band-pass: even and odd at blend
    0.5, odd only at blend 1."""
    x = _tone(80.0, secs=3.0, amp=0.25)
    th = np.linspace(0.0, 2 * np.pi, 1 << 14, endpoint=False)
    _, h = sosfreqz(butter(4, (300.0, 1000.0), "band", fs=SR, output="sos"),
            worN=80.0 * np.arange(16), fs=SR)
    worst = 0.0
    lines = {}
    for blend in (0.5, 1.0, 0.0):
        y, r = phone.virtual_bass(x, SR, blend=blend)
        t = np.tanh(6.0 * np.sin(th))
        series = np.abs(np.fft.rfft(blend * t + (1 - blend) * np.minimum(t, 0)
                )) / (len(th) / 2)
        scale = 10 ** (r["low_db"] / 20) * 10 ** (10.0 / 20)
        lines[blend] = [_line_db(y[SR:2 * SR], 80.0 * k) for k in range(4, 13)]
        for k, got in zip(range(4, 13), lines[blend], strict=True):
            want = 20 * np.log10(scale * series[k] * abs(h[k]) + 1e-300)
            if want > -200.0:
                worst = max(worst, abs(got - want))
    _note("harmonics 4 to 12 at three blends: worst departure from the "
            "series", f"{worst:.4f} dB", "under 0.02")
    assert worst < 0.02, worst
    _note("blend 0.5, harmonics 4 to 8 (320 to 640 Hz), dB",
            np.round(lines[0.5][:5], 2).tolist(),
            "-33.27, -18.83, -33.32, -23.80, -35.04")
    assert abs(lines[0.5][1] + 18.83) < 0.05 and abs(lines[0.5][2] + 33.32) < 0.05
    # negative control: a symmetric nonlinearity makes no even harmonic
    even, odd = lines[1.0][0::2], lines[1.0][1::2]
    _note("blend 1: loudest even harmonic, quietest odd",
            f"{max(even):.0f}, {min(odd):.1f}", "-240, under -200; above -35")
    assert max(even) < -200.0 and min(odd) > -35.0
    assert min(lines[0.5][0::2]) > -45.0     # where blend 0.5 has them


def test_virtual_bass_identities():
    """Muted it returns the input; the split sums to the input; a
    gain goes straight through; a sound with no bass is left alone."""
    x = np.array(_speech_noise(1)[:SR])
    y, r = phone.virtual_bass(x, SR, gain_db=float("-inf"))
    assert np.array_equal(y[:len(x)], x) and not y[len(x):].any()
    _note("muted: recovered, added", f"{r['recovered']:.1e}, {r['added']:.1e}",
            "0 within 1e-6")
    assert abs(r["recovered"]) < 1e-6 and abs(r["added"]) < 1e-6
    assert abs(r["loss_after"] - r["loss_before"]) < 1e-6
    # the split: what keep_low adds is the band under fc and nothing
    # else, an 80 Hz tone whole and a 1 kHz tone not at all
    part = {}
    for hz in (80.0, 1000.0):
        t = _tone(hz, secs=2.0)
        both, _ = phone.virtual_bass(t, SR, gain_db=float("-inf"))
        high, _ = phone.virtual_bass(t, SR, gain_db=float("-inf"),
                keep_low=False)
        part[hz] = 10 * np.log10(np.sum((both - high) ** 2) / np.sum(t * t))
    _note("low band of the split re the tone: 80 Hz, 1 kHz",
            f"{part[80.0]:+.4f} dB, {part[1000.0]:.0f} dB", "0.00; under -90")
    assert abs(part[80.0]) < 0.01 and part[1000.0] < -90.0
    # the split filter itself: -6 dB at fc, flat under it, 80 dB down
    # from 1.4 fc
    f = np.linspace(0.0, 2000.0, 4001)
    _, hs = freqz(phone._split_fir(SR, 275.0), worN=f, fs=SR)
    db = 20 * np.log10(np.abs(hs) + 1e-300)
    _note("split at 275 Hz: at fc; ripple to 150 Hz; highest from 385 Hz",
            f"{np.interp(275.0, f, db):.2f}; {np.abs(db[f <= 150.0]).max():.4f}; "
            f"{db[f >= 385.0].max():.1f} dB", "-6.02; 0.0005; -81")
    assert abs(np.interp(275.0, f, db) + 6.02) < 0.01
    assert np.abs(db[f <= 150.0]).max() < 0.002 and db[f >= 385.0].max() < -80.0
    # a sound with nothing under fc is not touched
    t = _tone(1000.0, secs=2.0)
    y, r = phone.virtual_bass(t, SR)
    left = 10 * np.log10(np.sum((y[:len(t)] - t) ** 2) / np.sum(t * t))
    _note("1 kHz tone: what the stage adds, re the tone; recovered",
            f"{left:.1f} dB; {r['recovered']:.1e} LU", "-132.7; 0 within 1e-6")
    assert left < -130.0 and abs(r["recovered"]) < 1e-6 and r["low_db"] < -100.0
    # a gain goes straight through: the output scales, the report stays
    b = _body(80.0)
    y1, r1 = phone.virtual_bass(b, SR)
    y2, r2 = phone.virtual_bass(0.1 * b, SR)
    assert np.abs(y2 - 0.1 * y1).max() < 1e-12
    for k in ("recovered", "added", "loss_before", "loss_after"):
        assert abs(r1[k] - r2[k]) < 1e-9, k
    assert abs(r1["low_db"] - r2["low_db"] - 20.0) < 1e-9
    # the same call, the same samples
    assert np.array_equal(phone.virtual_bass(b, SR)[0], y1)
    # the tail holds the ring: noise cut dead leaves nothing at its end
    n = np.array(_speech_noise(2)[:SR // 2])
    y, _ = phone.virtual_bass(n, SR)
    end = 20 * np.log10(np.abs(y[-16:]).max() / np.abs(y).max() + 1e-300)
    _note("noise cut dead: last 16 samples of the tail re peak", f"{end:.0f} dB",
            "-123, under -80")
    assert len(y) == len(n) + 1339 and end < -80.0, end
    # silence after a sound all but leaves it alone. The envelope of
    # step 4 is a transform of the whole clip, read with as much
    # silence again behind it; a tone cut dead at both ends is the
    # worst case, a sound that decays the best
    moved = []
    for v in (0.5 * np.sin(2 * np.pi * 100.0 * np.arange(SR // 2) / SR + 1.0),
            np.array(b)):
        y, _ = phone.virtual_bass(v, SR)
        far, _ = phone.virtual_bass(np.concatenate([v, np.zeros(SR)]), SR)
        moved.append(20 * np.log10(np.abs(far[:len(y)] - y).max()
                / np.abs(y).max()))
    _note("a second of silence after a 100 Hz tone cut dead; after the "
            "80 Hz body: the output moves, re its peak",
            f"{moved[0]:.1f}, {moved[1]:.1f} dB", "-68.5, -108.0")
    assert moved[0] < -60.0 and moved[1] < -100.0, moved
    # at another rate the tail is the same time
    assert len(phone.virtual_bass(n[:4000], 16000)[0]) == 4000 + 447
    # silence and no samples
    y, r = phone.virtual_bass(np.zeros(500), SR)
    assert not y.any() and np.isnan(r["recovered"]) and r["low_db"] == -np.inf
    y, r = phone.virtual_bass(np.zeros(0), SR)
    assert len(y) == 0 and np.isnan(r["loss_before"])
    # refusals
    assert "to_mono" in _raises(ValueError, phone.virtual_bass,
            np.zeros((64, 2)), SR)
    for kw in (dict(fc=0.0), dict(fc=30000.0), dict(band=(1000.0, 300.0)),
            dict(band=(300.0, 24000.0)), dict(drive=0.0), dict(blend=1.5),
            dict(gain_db=float("inf")), dict(gain_db=float("nan")),
            dict(curve="fat")):
        _raises(ValueError, phone.virtual_bass, b, SR, **kw)


def _unstripped(x: np.ndarray) -> np.ndarray:
    """virtual_bass at its defaults with step 4 left out: the
    nonlinearity's output band-passed as it is, the low band's own
    frequencies still in it. Written out here from the low band the
    split returns."""
    both, _ = phone.virtual_bass(x, SR, gain_db=float("-inf"))
    high, _ = phone.virtual_bass(x, SR, gain_db=float("-inf"), keep_low=False)
    low = both - high
    peak = np.abs(low).max()
    t = np.tanh(6.0 / peak * low)
    sos = butter(4, (300.0, 1000.0), "band", fs=SR, output="sos")
    return both + peak * 10 ** (10.0 / 20) * sosfilt(sos,
            0.5 * t + 0.5 * np.minimum(t, 0.0))


def test_virtual_bass_keeps_the_fundamental():
    """What the stage adds is harmonics: a sound's own frequencies
    keep their level, also between fc and the band's lower edge,
    where the low band and the band-pass overlap. With the low band
    left in the harmonics, they do not."""
    def own(y, x, hz):
        return _line_db(y[SR // 2:SR // 2 + SR], hz) - _line_db(
                x[SR // 2:SR // 2 + SR], hz)

    def harmless(moved: float, r: tuple) -> bool:
        """The sound's own frequency where it was, and the sound no
        quieter for the stage, on the phone or off it."""
        return abs(moved) < 0.01 and min(r) > -0.001

    # known answer: steady tones through the overlap
    rows = {}
    for hz in (200.0, 250.0, 275.0, 290.0, 300.0, 310.0, 320.0, 330.0,
            385.0, 1000.0):
        t = _tone(hz, secs=2.0)
        y, r = phone.virtual_bass(t, SR)
        left = 10 * np.log10(np.sum((y[:len(t)] - t) ** 2) / np.sum(t * t))
        old = _unstripped(t)
        rows[hz] = (own(y, t, hz), r["recovered"], r["added"], left,
                own(old, t, hz)) + _rise(t, old)
        assert harmless(rows[hz][0], rows[hz][1:3]), (hz, rows[hz])
    _note("tones at 200, 300, 310, 330 Hz: own line moved, dB; recovered; "
            "added", [tuple(round(float(v), 3) for v in rows[hz][:3])
                    for hz in (200.0, 300.0, 310.0, 330.0)],
            "0.000 each; 16.35, 3.07, 1.34, 0.08; 3.13, 0.16, 0.06, 0.00")
    assert max(abs(v[0]) for v in rows.values()) < 0.001
    for hz, want in ((200.0, 16.35), (300.0, 3.07), (330.0, 0.08)):
        assert abs(rows[hz][1] - want) < 0.05, (hz, rows[hz])
    # ... and from 1.4 fc up the stage adds nothing at all
    _note("385 Hz and 1 kHz: what the stage adds, re the tone",
            f"{rows[385.0][3]:.1f}, {rows[1000.0][3]:.1f} dB",
            "-78.5, -132.7")
    assert rows[385.0][3] < -78.0 and rows[1000.0][3] < -130.0
    # negative control: the same harmonics with the low band left in
    # them. Its own frequency comes back through the band-pass turned
    # against the tone
    _note("the low band left in, 290, 300, 310 Hz: own line moved; rise on "
            "the phone, full range", [tuple(round(float(v), 2)
                    for v in rows[hz][4:]) for hz in (290.0, 300.0, 310.0)],
            "(-6.94, 4.10, -5.36), (-5.22, 1.23, -4.71), (-3.09, -0.70, -2.98)")
    for hz in (275.0, 290.0, 300.0, 310.0, 320.0):
        assert not harmless(rows[hz][4], rows[hz][5:]), (hz, rows[hz])
    assert abs(rows[300.0][4] + 5.22) < 0.1 and abs(rows[300.0][6] + 4.71) < 0.1
    assert abs(rows[310.0][5] + 0.70) < 0.1
    # a note: a fundamental in the overlap and two harmonics above
    # it, 6 and 12 dB down. The fundamental stays; the harmonics made
    # for it land on its own, and add to them or take from them by
    # their phase, so the note may come out quieter: the register
    seen = {}
    for hz, third in ((300.0, 1.0), (300.0, -1.0), (310.0, 1.0)):
        note = np.array(_tone(hz, secs=2.0)) + 0.5 * _tone(2 * hz, secs=2.0) \
                + third * 0.25 * _tone(3 * hz, secs=2.0)
        y, r = phone.virtual_bass(note, SR)
        seen[hz, third] = (r["recovered"], own(y, note, 3 * hz))
        assert abs(own(y, note, hz)) < 0.001, (hz, third)
        assert own(_unstripped(note), note, hz) < -3.0, hz
    _note("300 Hz note, third harmonic in sine phase and reversed: "
            "recovered, LU; its third harmonic moved, dB",
            [tuple(round(float(v), 2) for v in seen[300.0, k])
                    for k in (1.0, -1.0)], "(-0.81, -3.46), (1.95, 4.09)")
    assert abs(seen[300.0, 1.0][0] + 0.81) < 0.1
    assert abs(seen[300.0, -1.0][0] - 1.95) < 0.1
    assert abs(seen[300.0, 1.0][1] + 3.46) < 0.1
    # a quiet tone in the low band beside a loud one: a 250 Hz tone
    # 40 dB under the 80 Hz body, read where the body has died away
    quiet = 0.005 * np.sin(2 * np.pi * 250.0 * np.arange(len(_body(80.0))) / SR)
    mix = _body(80.0) + quiet
    y, _ = phone.virtual_bass(mix, SR)
    w = np.hanning(int(0.2 * SR)) * np.exp(-2j * np.pi * 250.0 * np.arange(
            int(0.2 * SR)) / SR)
    tail = slice(int(0.45 * SR), int(0.65 * SR))

    def rung(v):
        return 20 * np.log10(abs(np.sum(v[tail] * w)) / abs(np.sum(
                mix[tail] * w)))

    _note("a 250 Hz tone 40 dB under the 80 Hz body, after the body: its "
            "level moved; with the low band left in", f"{rung(y):+.3f}; "
            f"{rung(_unstripped(mix)):+.2f} dB", "0.00; +8.85")
    assert abs(rung(y)) < 0.01 and rung(_unstripped(mix)) > 8.0
    # identity: the factor taken out is 1 where tanh is a straight
    # line and 4 / (pi z) where it is a square wave
    z = np.array([0.0, 1e-4, 1.0, 6.0, 200.0])
    g = phone._sine_gain(z)
    _note("what tanh keeps of a sine of amplitude 1, 6, 200",
            np.round(g[2:], 4).tolist(), "0.8117, 0.2097, 4 / (200 pi)")
    assert g[0] == 1.0 and abs(g[1] - 1.0) < 1e-8 and np.all(np.diff(g) < 0.0)
    assert abs(g[4] * 200.0 * np.pi / 4.0 - 1.0) < 1e-3
    th = (np.arange(4096) + 0.5) * 2 * np.pi / 4096
    series = 2 * np.mean(np.tanh(6.0 * np.sin(th)) * np.sin(th)) / 6.0
    assert abs(g[3] - series) < 1e-9, (g[3], series)


# -------------------------------------------------- the measuring tool

def test_measure_signal_layout():
    """The test signal is what its description says, and make()
    writes it through files.write."""
    x, sr = measure.signal()
    assert sr == 48000 and len(x) == 24 * 48000 and measure.TOTAL_S == 24.0
    for t in (0.5, 6.5):                # the clicks: 1 ms at 0.5
        a = int(t * sr)
        assert np.all(x[a:a + 48] == 0.5) and x[a - 1] == 0.0 and x[a + 48] == 0.0
    assert not x[:24000].any() and not x[24048:48000].any()
    assert not x[int(7.0 * sr):int(13.5 * sr)].any()    # the room's silence
    # the sweep: -12 dBFS, and at time t its frequency is
    # 100 * 200 ** (t / 5)
    s = x[sr:6 * sr]
    assert abs(np.abs(s).max() - 10 ** (-12 / 20)) < 1e-4
    seen = {}
    for t in (1.0, 2.5, 4.0):
        seg = s[int(t * sr) - 480:int(t * sr) + 480] * np.hanning(960)
        spec = np.abs(np.fft.rfft(seg, 1 << 16))
        seen[t] = float(np.argmax(spec) * sr / (1 << 16))
        assert abs(seen[t] / (100.0 * 200.0 ** (t / 5.0)) - 1.0) < 0.02, seen
    _note("sweep frequency 1, 2.5 and 4 s in", [round(v) for v in seen.values()],
            "289, 1414, 6931 Hz within 2 %")
    # the noise: three levels, and pink (equal power in every band;
    # white noise would rise 1 dB a band, 20 dB from 160 Hz to 16 kHz)
    f = np.fft.rfftfreq(int(2.5 * sr), 1.0 / sr)
    crest = []
    for t, db in zip((13.5, 17.0, 20.5), (-30.0, -20.0, -12.0), strict=True):
        run = x[int(t * sr):int((t + 3.0) * sr)]
        assert abs(10 * np.log10(np.mean(run * run)) - db) < 1e-9
        crest.append(np.abs(run).max() / 10 ** (db / 20))
        p = np.abs(np.fft.rfft(run[sr // 4:-sr // 4])) ** 2
        lv = [10 * np.log10(p[(f >= hz / 2 ** (1 / 6)) & (f < hz * 2 ** (1 / 6))
                ].sum()) for hz in HZ[2:]]
        tilt = np.polyfit(np.arange(len(lv)), lv, 1)[0]
        assert abs(tilt) < 0.15, tilt
    _note("pink runs: slope of the band levels", f"{tilt:+.3f} dB a band",
            "0 +/- 0.15; white noise +1.0")
    # their peaks are held at 3 times the RMS, so the loudest run
    # peaks at 0.75 and the file stays under full scale; the same
    # noise with its phases as drawn peaks past 4 times, and at
    # -12 dBFS that is over 1
    raw = [np.abs(measure._pink(3 * sr, np.random.default_rng(seed), 0)).max()
            for seed in range(3)]
    _note("peak over RMS: the three runs; the same noise unshaped, 3 seeds",
            f"{[round(float(c), 3) for c in crest]}; "
            f"{[round(float(c), 2) for c in raw]}", "3.00; 4.6, past 4")
    assert all(abs(c - 3.0) < 0.01 for c in crest), crest
    assert all(c > 4.0 for c in raw), raw
    assert abs(np.abs(x).max() - 0.7536) < 0.003 and raw[0] * 0.2512 > 1.0
    # the seed sets the noise and nothing else
    assert np.array_equal(measure.signal()[0], x)
    other = measure.signal(1)[0]
    assert np.array_equal(other[:int(13.5 * sr)], x[:int(13.5 * sr)])
    assert not np.array_equal(other, x)
    # make(): 24 bits, the same bytes each time, the guard obeyed
    with tempfile.TemporaryDirectory() as d:
        a, b = Path(d) / "a.wav", Path(d) / "b.wav"
        rep = measure.make(a)
        measure.make(b)
        back, back_sr = files.read(a)
        assert back_sr == 48000 and np.abs(back - x).max() <= 0.5 / 2 ** 23
        assert a.read_bytes() == b.read_bytes()
        assert rep["bits"] == 24 and rep["sha12"] == files.sha12(back)
        assert not any(isinstance(v, str) and d in v for v in rep.values())
    inside = ROOT / "tools" / "phone_test_signal.wav"
    assert "inside the work tree" in _raises(PermissionError, measure.make,
            inside)
    assert not inside.exists()


def test_measure_of_its_own_signal_is_flat():
    """Identity: the test signal as its own recording reads a flat
    curve, no clock offset, and three runs with no gain."""
    r = _read(curve=None)
    db = np.array(r["curve"]["db"])
    _note("own signal: clock offset; largest band; bands not measured",
            f"{r['drift_ppm']:.3f} ppm; {np.nanmax(np.abs(db)):.3f} dB; "
            f"{HZ[np.isnan(db)].tolist()}", "0; 0.31, under 0.35; 100 and 125 Hz")
    assert r["drift_ppm"] == 0.0
    assert list(HZ[np.isnan(db)]) == [100.0, 125.0]
    assert np.nanmax(np.abs(db)) < 0.35 and abs(db[MID].mean()) < 1e-12
    assert np.all(np.isinf(r["over_room_db"][2:]))      # there is no room
    assert r["hz"] == phone.BANDS_HZ and r["sr"] == SR
    assert r["source"] == files.sha12(_recording(curve=None))
    assert (r["curve"]["below"], r["curve"]["above"]) == (12.0, 24.0)
    assert [run["level_db"] for run in r["runs"]] == [-30.0, -20.0, -12.0]
    for run in r["runs"]:
        assert abs(run["gain_db"]) < 1e-9 and np.abs(run["db"]).max() < 1e-9
    # mono only, and a rate that cannot hold the sweep is refused
    x = measure.signal()[0]
    assert "to_mono" in _raises(ValueError, measure.analyse,
            np.stack([x, x], 1), SR)
    assert "44.1 kHz" in _raises(ValueError, measure.analyse, x[::2], 24000)


def test_measure_recovers_a_known_curve():
    """A simulated recording of the typical curve, clock 300 ppm slow,
    delayed, in a noisy room: the curve comes back band by band, and
    the bands under the room are dropped."""
    kw = dict(ppm=300.0, delay_s=0.3731, room_db=-20.0)
    r = _read(**kw)
    db, over = np.array(r["curve"]["db"]), np.array(r["over_room_db"])
    kept = np.isfinite(db)
    _note("clock offset", f"{r['drift_ppm']:.2f} ppm", "300 +/- 1")
    assert abs(r["drift_ppm"] - 300.0) < 1.0
    # dropped: the two the method never reads, and those under the room
    _note("dropped; their margin over the room",
            f"{HZ[~kept].tolist()}; {np.round(over[~kept][2:], 1).tolist()}",
            "100 to 315 Hz; 3.6, 4.5, 6.0, 8.9 dB, all under 10")
    assert list(HZ[~kept]) == [100.0, 125.0, 160.0, 200.0, 250.0, 315.0]
    assert np.all(over[~kept][2:] < 10.0) and np.all(over[kept] >= 10.0)
    # ... by the tool's own threshold, which this reading did not
    # pass: 10 dB, between the 8.9 dB of 315 Hz and the 13.4 of 400 Hz
    assert measure.ROOM_DB == 10.0 and 8.5 < over[5] < 9.3 < 13.0 < over[6]
    assert np.array_equal(_read(keep_db=10.0, **kw)["curve"]["db"], db,
            equal_nan=True)
    # kept: against the curve's own band levels, each band within
    # 0.1 dB plus what noise at its margin can add in phase; against
    # the table, 0.7 dB more loosely (a band level is not the value
    # at the band's centre where the curve bends)
    err = (db - _band_levels())[kept]
    bound = 0.1 + 20 * np.log10(1 + 10 ** (-over[kept] / 20))
    _note("kept bands: error against the band levels",
            dict(zip(HZ[kept].astype(int).tolist(),
                    np.round(err, 2).tolist(), strict=True)),
            "400 Hz +0.37 (13 dB over the room), the rest within 0.1")
    assert np.all(np.abs(err) < bound), (err, bound)
    assert np.abs(err[over[kept] > 30.0]).max() < 0.03
    table = (db - (WANT["typical"] - WANT["typical"][MID].mean()))[kept]
    _note("kept bands: worst error against the table",
            f"{np.abs(table).max():.2f} dB at "
            f"{HZ[kept][np.abs(table).argmax()]:g} Hz", "0.82 at 400 Hz")
    assert np.all(np.abs(table) < 0.8 + bound - 0.1), table
    # negative control: read anyway, the bands under the room are out
    raw = np.array(_read(keep_db=-np.inf, **kw)["curve"]["db"])
    out = (raw - _band_levels())[2:4]
    _note("160 and 200 Hz read anyway: error", np.round(out, 2).tolist(),
            "+9.4, +5.5: past any bound")
    assert np.all(np.abs(out) > 3.0), out
    assert np.array_equal(raw[kept], db[kept])
    # the entry is a curve: phone reads a sound through it
    mine = phone.loss(_speech_noise(0), SR, r["curve"])
    ref = phone.loss(_speech_noise(0), SR, "typical")
    _note("speech-shaped noise through the measured curve and the table's",
            f"{mine:.2f}, {ref:.2f}", "within 0.3 LU")
    assert abs(mine - ref) < 0.3
    # the noise runs: the quiet one is under the room everywhere, and
    # the louder a run the more of it stands clear
    runs = {run["level_db"]: np.array(run["db"]) for run in r["runs"]}
    n_kept = [int(np.isfinite(v).sum()) for v in runs.values()]
    gains = [run["gain_db"] for run in r["runs"]]
    _note("runs at -30, -20, -12 dBFS: bands kept; gain",
            f"{n_kept}; {[round(g, 3) for g in gains]}",
            "0, 13, 14; none, +0.01, -0.08")
    assert n_kept[0] == 0 and 12 <= n_kept[1] <= n_kept[2] <= 16, n_kept
    assert np.isnan(gains[0]) and abs(gains[1]) < 0.2 and abs(gains[2]) < 0.2
    assert abs(gains[1] - gains[2]) < 0.3       # a phone that plays alike
    for level in (-20.0, -12.0):
        e = runs[level] - (WANT["typical"] - WANT["typical"][MID].mean())
        assert np.nanmax(np.abs(e)) < 1.0, (level, e)
    # a recording that is not one: a room with no signal in it, and
    # one that stops in the room's silence
    n = len(_recording(**kw))
    _raises(ValueError, measure.analyse, _room(n, -20.0, 5), SR)
    assert "whole test signal" in _raises(ValueError, measure.analyse,
            np.array(_recording(**kw)[:SR * 9]), SR)
    # ... and one of which more is asked than it holds: the highest
    # band stands 67 dB over this room and 1 kHz only 33
    assert 60.0 < np.nanmax(over) < 70.0 and 30.0 < over[10] < 36.0
    assert "no sweep stands 60 dB" in _raises(ValueError, measure.analyse,
            _recording(**kw), SR, room_db=60.0)


def test_measure_needs_the_clock_corrected():
    """Negative control for the clock: 800 ppm fast and uncorrected,
    the bands from 8 kHz up fall short; corrected they are exact. At
    300 ppm the correction moves no band by half a decibel."""
    r = _read(ppm=-800.0)
    raw = _read(ppm=-800.0, drift=False)
    truth = _band_levels()
    fixed = np.array(r["curve"]["db"]) - truth
    wrong = np.array(raw["curve"]["db"]) - truth
    _note("800 ppm fast: offset read; worst band corrected; 8 to 16 kHz "
            "uncorrected", f"{r['drift_ppm']:.2f}; {np.nanmax(np.abs(fixed)):.3f}; "
            f"{np.round(wrong[-4:], 1).tolist()}",
            "-800 +/- 1; 0.012; -3.4, -8.2, -10.1, -6.9")
    assert abs(r["drift_ppm"] + 800.0) < 1.0 and raw["drift_ppm"] == r["drift_ppm"]
    assert np.nanmax(np.abs(fixed)) < 0.05
    assert np.all(wrong[-4:] < -3.0), wrong
    assert np.nanmax(np.abs(wrong[2:-4])) < 1.0     # the rest hold
    # register: at 300 ppm the uncorrected reading is within 0.5 dB
    a = np.array(_read(ppm=300.0)["curve"]["db"])
    b = np.array(_read(ppm=300.0, drift=False)["curve"]["db"])
    _note("300 ppm slow: most the correction moves a band",
            f"{np.nanmax(np.abs(a - b)):.2f} dB", "0.46, under 0.5")
    assert np.nanmax(np.abs(a - truth)) < 0.05
    assert 0.3 < np.nanmax(np.abs(a - b)) < 0.5


def test_measure_gate_shuts_out_a_reflection():
    """A reflection 5 ms behind the direct sound is outside the gate:
    the bands from 630 Hz up do not move. The long window holds it,
    and the bands under 600 Hz do."""
    r = _read(reflect=(0.005, 10 ** (-10 / 20)))
    e = np.array(r["curve"]["db"]) - _band_levels()
    low, high = e[(HZ > 130.0) & (HZ < 600.0)], e[HZ > 600.0]
    _note("reflection at 5 ms, -10 dB: worst band under 600 Hz; from 630 Hz",
            f"{np.abs(low).max():.2f}; {np.abs(high).max():.2f} dB",
            "2.05; 0.14")
    assert np.abs(high).max() < 0.2
    assert 1.5 < np.abs(low).max() < 2.6        # the long window's limit
    # without it both are exact
    got = np.array(_read()["curve"]["db"])
    clean = got - _band_levels()
    table = got - (WANT["typical"] - WANT["typical"][MID].mean())
    _note("no reflection: worst band against the curve's band levels; "
            "against the table", f"{np.nanmax(np.abs(clean)):.3f}; "
            f"{np.nanmax(np.abs(table)):.2f} dB at "
            f"{HZ[np.nanargmax(np.abs(table))]:g} Hz", "0.02; 0.64 at 16 kHz")
    assert np.nanmax(np.abs(clean)) < 0.03, clean
    assert 0.55 < np.nanmax(np.abs(table)) < 0.7 and np.nanargmax(
            np.abs(table)) == 22


def test_measure_drops_a_band_by_its_weaker_reading():
    """From 630 Hz to 1 kHz the curve is the mean of two readings,
    and a band is kept only if both stand over the room. A room with
    noise from 560 to 710 Hz at -26 dBFS: 630 Hz clears it through
    the gate, and by 7.7 dB only through the long window."""
    base = _recording(ppm=300.0, delay_s=0.3731)
    rec = base + _noise(len(base), -26.0, 3, 560.0, 710.0)
    r = measure.analyse(rec, SR)
    db, over = np.array(r["curve"]["db"]), np.array(r["over_room_db"])
    err = db - _band_levels()
    _note("dropped; 630 Hz over the room; worst band kept",
            f"{HZ[np.isnan(db)].tolist()}; {over[8]:.1f} dB; "
            f"{np.nanmax(np.abs(err)):.2f} dB", "100, 125, 630 Hz; 7.7; 0.10")
    assert list(HZ[np.isnan(db)]) == [100.0, 125.0, 630.0]
    assert 6.5 < over[8] < 9.0 and np.all(over[np.isfinite(db)] >= 10.0)
    assert abs(r["drift_ppm"] - 300.0) < 1.0
    # the bands kept are right, those under 600 Hz too: the long
    # window is set to the gate's level by 800 Hz and 1 kHz alone
    assert np.nanmax(np.abs(err)) < 0.15, err
    # negative control: read anyway, 630 Hz is out, and it takes the
    # level of every band under it along
    raw = np.array(measure.analyse(rec, SR, room_db=-np.inf)["curve"]["db"]
            ) - _band_levels()
    _note("read anyway: 630 Hz; the bands from 160 to 500 Hz",
            f"{raw[8]:+.2f}; {np.round(raw[2:8], 2).tolist()}",
            "+1.30; -0.46 each, 500 Hz -0.60")
    assert raw[8] > 1.0 and np.all(raw[2:8] < -0.3), raw
    # identity: without that noise the same recording keeps the band
    assert np.isfinite(_read(ppm=300.0, delay_s=0.3731)["curve"]["db"][8])


def test_measure_at_another_rate_seed_and_lead():
    """A recording made at 44.1 kHz, a test signal made with another
    seed, and a long lead-in before a signal played by a fast clock."""
    truth = _band_levels()
    # 44.1 kHz: the same curve and the same three gains as at 48 kHz
    at48 = _read(ppm=300.0, delay_s=0.3731)
    y = files.resample(_recording(ppm=300.0, delay_s=0.3731), SR, 44100)
    r = measure.analyse(y, 44100)
    worst = np.nanmax(np.abs(np.array(r["curve"]["db"]) - truth))
    gains = [a["gain_db"] - b["gain_db"]
            for a, b in zip(r["runs"], at48["runs"], strict=True)]
    _note("recorded at 44.1 kHz: offset; worst band; run gains re those at "
            "48 kHz", f"{r['drift_ppm']:.2f} ppm; {worst:.3f} dB; "
            f"{np.round(gains, 4).tolist()}",
            "300 +/- 1; 0.008; within 0.002 (a density not referred to the "
            "rate reads -0.37)")
    assert r["sr"] == 44100 and abs(r["drift_ppm"] - 300.0) < 1.0
    assert worst < 0.03 and np.abs(gains).max() < 0.01, (worst, gains)
    for a, b in zip(r["runs"], at48["runs"], strict=True):
        assert np.nanmax(np.abs(np.array(a["db"]) - np.array(b["db"]))) < 0.1
    # the seed: the signal of seed 1 read with seed 1 is its own
    # recording, three runs with no gain; read with seed 0 it is not
    x = measure.signal(1)[0]
    mine = measure.analyse(x, SR, seed=1)["runs"]
    other = measure.analyse(x, SR)["runs"]
    off = [float(np.abs(run["db"]).max()) for run in other]
    _note("seed 1 read with seed 1; with seed 0: largest band of each run",
            f"{max(float(np.abs(run['db']).max()) for run in mine):.1e}; "
            f"{np.round(off, 2).tolist()} dB", "0; 1.2, 0.91, 0.71")
    for run in mine:
        assert abs(run["gain_db"]) < 1e-9 and np.abs(run["db"]).max() < 1e-9
    assert min(off) > 0.5, off
    # a clock 1500 ppm slow and 9 s of lead-in: the resampling moves
    # the first click by 13.5 ms, past the 10 ms the response is
    # sought in, and the reading follows it
    y = files.warp(phone.speaker(measure.signal()[0], SR), SR,
            1.0 / (1.0 + 1500e-6))
    r = measure.analyse(np.concatenate([np.zeros(9 * SR), y,
            np.zeros(SR // 4)]), SR)
    worst = np.nanmax(np.abs(np.array(r["curve"]["db"]) - truth))
    _note("1500 ppm slow after 9 s: offset; worst band",
            f"{r['drift_ppm']:.2f} ppm; {worst:.3f} dB", "1500 +/- 1; 0.012")
    assert abs(r["drift_ppm"] - 1500.0) < 1.0 and worst < 0.05
    assert 9.0 * 1500e-6 > measure.REACH_S


def test_measure_refuses_what_it_cannot_read():
    """The clock offset is read from two clicks of 1 ms, which a room
    buries long before it buries the sweep. A recording whose clicks
    are gone, or under the noise, or too far apart, or which is
    clipped, is refused, not read wrong."""
    reach = int(measure.REACH_S * SR)
    clean = _recording()
    at = [int(t * SR) for t in (measure.T_CLICK_A, measure.T_CLICK_B)]

    def pair(y, lag=87):
        """The two stretches round the clicks, the second click made
        to lie `lag` samples late."""
        return (y[at[0] - 2 * reach:at[0] + 2 * reach],
                y[at[1] - 2 * reach - lag:at[1] + 2 * reach - lag])

    # known answer: the lag between the samples, and a correlation of
    # nearly 1; a reflection is in both clicks and lowers nothing
    a, b = pair(clean)
    lag, rho, where = measure._lag(a, b, SR)
    echo = np.array(clean)
    echo[240:] += 10 ** (-3 / 20) * clean[:-240]
    lag_e, rho_e, _ = measure._lag(*pair(echo), SR)
    _note("clicks 87 samples off their spacing: lag; correlation; with a "
            "reflection 3 dB under at 5 ms", f"{lag:.3f}; {rho:.3f}; "
            f"{lag_e:.3f}, {rho_e:.3f}", "87.000; 1.000; 87.000, 1.000")
    assert abs(lag - 87.0) < 0.01 and abs(lag_e - 87.0) < 0.01
    assert rho > 0.99 and rho_e > 0.99
    # ... and the click is where it was put: its high-passed response
    # peaks as the 1 ms pulse ends
    assert 2 * reach + 48 <= where <= 2 * reach + 52, where
    same = measure._lag(a, a, SR)
    assert abs(same[0]) < 1e-9 and abs(same[1] - 1.0) < 1e-9
    # thirty rooms of each kind: white noise at four levels, pink at
    # -20 dBFS, and the 9 dB per octave of _room at full scale.
    # Believed anyway, most lags read in the loud ones are wrong
    n = len(a)
    seen = {}
    for name, db, slope in (("white -40", -40.0, 0.0), ("white -30", -30.0,
            0.0), ("white -20", -20.0, 0.0), ("white -12", -12.0, 0.0),
            ("pink -20", -20.0, -0.5), ("tilted 0", 0.0, -1.5)):
        room = _noise(60 * n, db, len(seen), 50.0, slope=slope)
        seen[name] = [measure._lag(a + room[2 * i * n:(2 * i + 1) * n],
                b + room[(2 * i + 1) * n:(2 * i + 2) * n], SR)[:2]
                for i in range(30)]
    right = {k: [rho for lag, rho in v if abs(lag - 87.0) < 1.5]
            for k, v in seen.items()}
    wrong = {k: [rho for lag, rho in v if abs(lag - 87.0) >= 1.5]
            for k, v in seen.items()}
    _note("lags right of 30, and the lowest correlation of a right one",
            {k: (len(v), round(min(v), 2)) for k, v in right.items() if v},
            "white -40: 30, 0.87; white -30: 30, 0.39")
    _note("wrong lags, and the highest correlation one came with",
            {k: (len(v), round(max(v), 2)) for k, v in wrong.items() if v},
            "none in the first two; 13 to 30 in the rest, 0.27 at most")
    assert len(right["white -40"]) == 30 and min(right["white -40"]) > 0.75
    assert len(right["white -30"]) == 30 and min(right["white -30"]) < 0.5
    assert all(len(wrong[k]) > 10 for k in list(seen)[2:]), wrong
    worst = max(rho for v in wrong.values() for rho in v)
    assert worst < 0.35, worst
    # ... and with no click at all, in one stretch or in both
    room = _noise(120 * n, -30.0, 7)
    none = max(measure._lag(room[2 * i * n:(2 * i + 1) * n],
            room[(2 * i + 1) * n:(2 * i + 2) * n], SR)[1] for i in range(60))
    one = max(measure._lag(a, room[i * n:(i + 1) * n], SR)[1]
            for i in range(60))
    _note("noise against noise; a click against noise: highest correlation "
            "of 60", f"{none:.2f}; {one:.2f}", "0.10; 0.11")
    assert max(none, one) < 0.25
    # the gate lies between every wrong lag and the clear room
    assert max(worst, none, one) < 0.7 * measure.CLICK_RHO
    assert measure.CLICK_RHO < 0.7 * min(right["white -40"])
    assert measure._lag(np.zeros(n), b, SR)[1] == 0.0
    # the whole reading. Clicks gone, or buried: refused by name
    def refused(rec) -> str:
        return _raises(ValueError, measure.analyse, rec, SR)

    x = measure.signal()[0]
    late = np.array(x)
    late[:int(0.7 * SR)] = 0.0              # a player that fades in
    bare = np.array(x)
    for t in at:
        bare[t:t + 48] = 0.0                # a speaker that passes no pulse
    pad = np.zeros(SR // 4)
    hiss = np.concatenate([phone.speaker(bare, SR), pad])
    hiss = hiss + _noise(len(hiss), -70.0, 5)
    base = _recording(ppm=300.0, delay_s=0.3731)
    for rec in (np.concatenate([phone.speaker(late, SR), pad]), hiss,
            base + _noise(len(base), -16.0, 13),
            base + _noise(len(base), -20.0, 2, slope=-0.5)):
        assert "clicks" in refused(rec) and "clock" in refused(rec)
    # ... while a room the clicks stand clear of is read
    quiet = measure.analyse(base + _noise(len(base), -40.0, 2), SR)
    worst = np.nanmax(np.abs(np.array(quiet["curve"]["db"]) - _band_levels()))
    _note("white room at -40 dBFS: offset; worst band",
            f"{quiet['drift_ppm']:.1f} ppm; {worst:.2f} dB", "300.0; 0.09")
    assert abs(quiet["drift_ppm"] - 300.0) < 1.0 and worst < 0.2
    # clocks further apart than the search holds: named, with the range
    for ppm in (1800.0, -3000.0):
        why = refused(_recording(ppm=ppm))
        assert f"{ppm:+.0f} ppm" in why and "1667 ppm" in why, why
    # a clipped recording: the input 14 dB too hot reads 11554 flat
    # tops and 6 dB too hot reads 5; the recording as it was, none
    hot = base + _noise(len(base), -50.0, 2)
    tops = {g: len(rulers.clipped_runs(np.clip(g * hot, -1.0, 1.0), SR))
            for g in (1.0, 2.0, 5.0)}
    _note("flat tops at 1, 2, 5 times the input gain", list(tops.values()),
            "0, 5, 11554")
    assert tops[1.0] == 0 and 1 <= tops[2.0] < 50 and tops[5.0] > 5000
    for g in (2.0, 5.0):
        why = refused(np.clip(g * hot, -1.0, 1.0))
        assert "clipped" in why and str(tops[g]) in why, why
    assert np.isfinite(measure.analyse(hot, SR)["curve"]["db"][2:]).all()
    # the test file itself has none as it is written, at 24 bits; a
    # 16-bit copy has some, where the crests of its noise were held
    as24, as16 = (np.round(x * 2 ** (b - 1)) / 2 ** (b - 1) for b in (24, 16))
    assert len(rulers.clipped_runs(x, SR)) == 0
    assert len(rulers.clipped_runs(as24, SR)) == 0
    assert 8 <= len(rulers.clipped_runs(as16, SR)) <= 20
    assert "clipped" in refused(as16)


def _cli(*argv) -> tuple:
    out, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        code = measure.main([str(a) for a in argv])
    return code, out.getvalue(), err.getvalue()


def test_measure_command_line():
    """make and analyse from a shell: strict JSON, nothing that names
    a file or a directory on stdout, errors by the last part of the
    path."""
    def strict(text: str) -> dict:
        def refuse(token):
            raise AssertionError(f"{token} in JSON")
        return json.loads(text, parse_constant=refuse)

    with tempfile.TemporaryDirectory() as d:
        sig = Path(d) / "probe-tone.wav"
        code, out, err = _cli("make", sig)
        assert code == 0 and err == "", err
        rep = strict(out)
        assert rep["frames"] == 24 * 48000 and rep["bits"] == 24
        assert d not in out and "probe-tone" not in out
        # an existing file is not replaced unless asked
        code, out, err = _cli("make", sig)
        assert code == 1 and out == "" and "--force" in err
        assert "probe-tone.wav" in err and d not in err
        assert _cli("make", sig, "--force")[0] == 0
        # inside the work tree: refused, and no directory in the message
        code, out, err = _cli("make", ROOT / "tools" / "probe-tone.wav")
        assert code == 1 and "inside the work tree" in err
        assert str(ROOT) not in err and not (ROOT / "tools"
                / "probe-tone.wav").exists()
        # a recording: the typical curve, two channels
        rec = np.array(_recording())
        take = Path(d) / "kitchen-take.wav"
        files.write(take, np.stack([rec, 0.5 * rec], 1), SR, bits=24)
        code, out, err = _cli("analyse", take)
        assert code == 1 and "--mono" in err and d not in err
        code, out, err = _cli("analyse", take, "--mono", "left")
        assert code == 0 and err == "", err
        r = strict(out)
        assert d not in out and "kitchen" not in out
        assert set(r) == {"source", "sr", "drift_ppm", "hz", "curve",
                "over_room_db", "runs"}
        assert r["source"] == files.sha12(files.read(take)[0][:, 0])
        db = r["curve"]["db"]
        assert db[:2] == [None, None] and len(db) == 23
        want = np.round(_band_levels(), 1)
        assert np.abs(np.array(db[2:]) - want[2:]).max() < 0.11, db
        assert all(round(v, 1) == v for v in db[2:])
        assert abs(phone.loss(_tone(500.0), SR, r["curve"]) - 12.25) < 0.5
        # --seed reaches both ends: a file made with seed 1 is its own
        # recording when read with seed 1, and not when read with 0
        other = Path(d) / "probe-one.wav"
        assert _cli("make", other, "--seed", "1")[0] == 0
        assert other.read_bytes() != sig.read_bytes()
        code, out, err = _cli("analyse", other, "--seed", "1")
        assert code == 0 and err == "", err
        for run in strict(out)["runs"]:
            assert run["gain_db"] == 0.0 and not np.any(run["db"]), run
        code, out, err = _cli("analyse", other)
        assert code == 0 and err == "", err
        assert all(np.abs(run["db"]).max() >= 0.5 for run in strict(out)["runs"])
        # a take cut after the second click and filled up with digital
        # silence: there is no room to stand over and no run to read,
        # which is said in the JSON and not on stderr. A warning there
        # would carry this tool's own path
        cut = np.array(_recording())
        cut[int(6.9 * SR):] = 0.0
        files.write(Path(d) / "cut.wav", cut, SR, bits=24)
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            code, out, err = _cli("analyse", Path(d) / "cut.wav")
        assert code == 0 and err == "", err
        r = strict(out)
        assert all(run["gain_db"] is None and not any(run["db"])
                for run in r["runs"])
        assert sum(v is not None for v in r["curve"]["db"]) == 21
        # a clipped take is refused in one line
        files.write(Path(d) / "hot.wav", np.clip(5.0 * rec, -1.0, 1.0), SR,
                bits=24, over="allow")
        code, out, err = _cli("analyse", Path(d) / "hot.wav")
        assert code == 1 and out == "" and "clipped" in err and d not in err
        assert err.count("\n") == 1 and err.startswith("mic_phone_measure: hot.wav: ")
        # a file that is not there
        code, out, err = _cli("analyse", Path(d) / "gone.wav")
        assert code == 1 and out == "" and "gone.wav" in err and d not in err


def test_phone_imports_only_tier_0():
    """phone.py: numpy, scipy and the standard library. The tool: the
    same, and loam."""
    for path, allowed in ((phone.__file__, ALLOWED),
            (measure.__file__, ALLOWED_TOOL)):
        seen = set()
        for node in ast.walk(ast.parse(Path(path).read_text())):
            if isinstance(node, ast.Import):
                seen |= {a.name.split(".")[0] for a in node.names}
            elif isinstance(node, ast.ImportFrom) and node.level == 0:
                seen.add(node.module.split(".")[0])
        assert seen <= allowed, f"{path}: {seen - allowed}"


# ---------------------------------------------------------------- runner

def _main() -> int:
    fails = skips = 0
    tests = [(k, v) for k, v in globals().items()
            if k.startswith("test_") and callable(v)]
    for name, fn in tests:
        NOTES.clear()
        try:
            fn()
        except unittest.SkipTest as e:
            skips += 1
            print(f"SKIP {name}: {e}")
        except Exception:
            fails += 1
            traceback.print_exc()
            print(f"FAIL {name}")
        else:
            print(f"PASS {name}")
        for line in NOTES:
            print(f"     {line}")
    print(f"{len(tests) - fails - skips} ok, {skips} skipped, {fails} failed")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(_main())
