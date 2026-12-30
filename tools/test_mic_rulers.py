"""loam.mic.rulers and the command line keep their promises.
python3 tools/test_mic_rulers.py

Every ruler has a known answer, a negative control it must fail (or
a wrong ruler shown failing beside it: a count of equal samples, a
plain mean, a 6 dB drop, a mono sum) and, where the reading should
not move, an identity control. Every gate is shown lying between the
true and the false cases it was set from. Signals are synthetic and
at most two seconds long; the command line is run in a subprocess on
WAVs in a temporary directory; nothing is written anywhere else.
"""
import contextlib
import io
import json
import os
import shutil
import struct
import subprocess
import sys
import tempfile
import traceback
import unittest
from functools import lru_cache
from pathlib import Path

import numpy as np
from scipy.signal import butter, sosfiltfilt

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from loam.mic import MissingBackend, files, loud, rulers

ROOT = Path(__file__).resolve().parents[1]
MARK = "QZXJ_marker_take_7731"      # stands in for a private file name
MAX_S = 2.0                         # workload cap: seconds per signal


# ------------------------------------------------------------- fixtures

def _frozen(x):
    x.setflags(write=False)
    return x


@lru_cache(maxsize=32)
def _tone(hz: float, sr: int = 48000, secs: float = 1.0, amp: float = 1.0,
        phase: float = 0.0):
    assert secs <= MAX_S
    t = np.arange(int(sr * secs)) / sr
    return _frozen(amp * np.sin(2 * np.pi * hz * t + phase))


@lru_cache(maxsize=32)
def _white(sr: int = 48000, secs: float = 2.0, seed: int = 0,
        db: float = -20.0):
    assert secs <= MAX_S
    z = np.random.default_rng(seed).standard_normal(int(sr * secs))
    return _frozen(10.0 ** (db / 20.0) * z)


@lru_cache(maxsize=32)
def _band(sr: int, lo: float, hi: float, secs: float = 2.0, seed: int = 0,
        tilt: float = 0.0, fade_s: float = 0.02):
    """Noise at -20 dBFS that occupies exactly lo..hi Hz (every other
    bin of its spectrum is zero), with power per hertz falling by
    `tilt` dB per octave above 500 Hz, faded at both ends so the cut
    is not a click."""
    assert secs <= MAX_S
    n = int(sr * secs)
    z = np.fft.rfft(np.random.default_rng(seed).standard_normal(n))
    f = np.fft.rfftfreq(n, 1.0 / sr)
    z[(f < lo) | (f > hi)] = 0.0
    z[f > 500.0] *= (f[f > 500.0] / 500.0) ** (tilt / 6.0206)
    x = np.fft.irfft(z, n)
    x *= 0.1 / np.sqrt(np.mean(x * x))
    if fade_s > 0.0:
        x = files.condition(x, sr, dc=False, fade_in_s=fade_s,
                fade_out_s=fade_s)
    return _frozen(x)


@lru_cache(maxsize=8)
def _take(sr: int = 48000, floor_db: float = -75.0, seed: int = 0):
    """A clean take: four quarter-second bursts of full-band noise at
    -20 dBFS with pauses between, over a white floor."""
    n = int(sr * 2.0)
    x = np.zeros(n)
    burst = _band(sr, 60.0, sr, secs=0.25, seed=seed + 1)
    for k in range(4):
        a = int((0.125 + 0.5 * k) * sr)
        x[a:a + len(burst)] = burst
    return _frozen(x + _white(sr, 2.0, seed, floor_db))


def _pcm(x, bits: int = 16, dither: bool = False, seed: int = 0):
    """What a WAV of that depth would hold."""
    full = float(1 << (bits - 1))
    v = np.asarray(x) * full
    if dither:
        rng = np.random.default_rng(seed)
        v = v + rng.random(len(v)) - rng.random(len(v))
    return np.clip(np.rint(v), -full, full - 1.0) / full


def _clip(x, shave_db: float):
    """Clip shave_db off the crest of a signal that peaks at 1."""
    c = 10.0 ** (-shave_db / 20.0)
    return np.clip(x, -c, c)


def _ffmpeg(*encoders) -> str:
    """The ffmpeg binary, with the encoders a test uses, or a skip."""
    try:
        for name in encoders:
            files.need("ffmpeg", name)
        return files.need("ffmpeg")
    except MissingBackend as e:
        raise unittest.SkipTest(str(e)) from e


def _db(a) -> float:
    return float(20.0 * np.log10(abs(a) + 1e-300))


def _third_db(x, sr: int, hz: float) -> float:
    """Power of the third-octave above hz against the loudest
    third-octave, dB: the quantity bandwidth_hz thresholds, read off
    the same spectrum by the same definition."""
    f, p = rulers._spectrum(rulers._planes(x), sr)
    e = np.concatenate(([0.0], 0.5 * (f[:-1] + f[1:]), [f[-1]]))
    c = np.concatenate(([0.0], np.cumsum(p * np.diff(e))))
    above = np.interp(np.minimum(e * 2.0 ** (1 / 3), e[-1]), e, c) - c
    return float(10.0 * np.log10(np.interp(hz, e, above) / above.max()))


def _falls(v, which: int, min_len: float = 3.0) -> np.ndarray:
    """Shoulder falls of the candidate runs at both extremes in the
    search within two steps (which=0) or the exact one (which=1); one
    zero when there is no candidate at all."""
    out = [np.zeros(1)]
    for w in (np.asarray(v), -np.asarray(v)):
        tol, depth = rulers._passes(rulers._step(w), None)[which]
        _, length, fall = rulers._plateaus(w, 3, tol, depth)
        out.append(fall[length >= min_len])
    return np.concatenate(out)


def _same(a, b) -> bool:
    """Equal, to nine digits where both are floats: a sum taken by
    another process, with another number of threads, may differ in
    the last bits."""
    if isinstance(a, float) and isinstance(b, float):
        if np.isnan(a) or np.isnan(b):
            return bool(np.isnan(a) and np.isnan(b))
        return a == b or abs(a - b) <= 1e-9 * max(abs(a), abs(b))
    return a == b


def _equal_runs(x, min_run: int = 3) -> int:
    """The naive detector: runs of min_run or more samples equal to
    the largest."""
    a, b = rulers._runs(np.asarray(x) == np.max(x))
    return int(np.sum(b - a >= min_run))


# --------------------------------------------------------- clipped_runs

def test_clipped_runs_counts_a_clipped_sine():
    sr = 48000
    # 220 whole cycles, clipped at half height, then turned down
    y = 0.3 * np.clip(_tone(220.0, sr), -0.5, 0.5)
    for name, v in (("float", y), ("16 bit", _pcm(y)),
            ("16 bit dithered", _pcm(y, 16, True)),
            ("24 bit dithered", _pcm(y, 24, True))):
        runs = rulers.clipped_runs(v, sr)
        assert runs.shape == (440, 2), f"{name}: {runs.shape}"
        assert np.all(np.diff(runs[:, 0]) > 0), name
        # a plateau from 30 to 150 degrees is a third of 218.2 samples
        assert set(runs[:, 1]) <= {72, 73, 74}, f"{name}: {set(runs[:, 1])}"
    assert runs[0, 0] in (18, 19), f"{runs[0]}"     # asin(0.5) = 30 degrees
    # the card counts the samples the runs cover, not the runs
    c = rulers.card(y, sr)
    assert c["clipped_runs"] == 440, f"{c['clipped_runs']}"
    covered = int(rulers.clipped_runs(y, sr)[:, 1].sum())
    assert c["clipped_samples"] == covered, f"{c['clipped_samples']}"
    assert 440 * 72 <= covered <= 440 * 74, f"{covered}"


def test_clipped_runs_pass_unclipped_signals():
    sr = 48000
    # the trap: a low sine's crest spans three equal 16-bit samples
    low = _pcm(0.999 * _tone(25.0, sr, 1.0, phase=0.3))
    assert _equal_runs(low) >= 20, f"no trap set: {_equal_runs(low)}"
    assert len(rulers.clipped_runs(low, sr)) == 0, "quantised crest"
    for hz in (20.0, 110.0, 997.0, 3000.0):
        for rate in (44100, 96000):
            x = 0.999 * _tone(hz, rate, 0.5, phase=0.3)
            for v in (x, _pcm(x), _pcm(x, 16, True), _pcm(x, 8),
                    _pcm(0.01 * x, 24, True)):
                got = len(rulers.clipped_runs(v, rate))
                assert got == 0, f"{hz} Hz at {rate}: {got} runs"
    assert len(rulers.clipped_runs(_pcm(_white(db=-12.0)), sr)) == 0
    # silence, a constant, dither alone, one sample: nothing to find
    assert len(rulers.clipped_runs(np.zeros(4800), sr)) == 0
    assert len(rulers.clipped_runs(np.full(4800, 0.25), sr)) == 0
    assert len(rulers.clipped_runs(_pcm(np.zeros(48000), 16, True), sr)) == 0
    assert len(rulers.clipped_runs(_pcm(np.zeros(48000), 8, True), sr)) == 0
    assert rulers.clipped_runs(np.zeros(0), sr).shape == (0, 2)


def _rumble(seed: int, db: float, sr: int = 96000):
    """Two seconds of noise low-passed at 30 Hz, peaking at db dBFS:
    the slowest crests of the calibration sweep."""
    z = np.random.default_rng(seed).standard_normal(2 * sr)
    z = sosfiltfilt(butter(4, 30.0, fs=sr, output="sos"), z)
    return 0.999 * 10.0 ** (db / 20.0) * z / np.abs(z).max()


def test_clipped_runs_gate_sits_between_crests_and_clips():
    # false cases: the flattest unclipped crests found in the sweep
    # behind CLIP_FALL (rulers.clipped_runs has the full ranges)
    rumble = _pcm(_rumble(5, -30.0))
    wide, exact = [_falls(rumble, 0).max()], [_falls(rumble, 1).max()]
    for hz, rate, bits, dither in ((997.0, 44100, 8, True),
            (1500.0, 44100, 8, True), (25.0, 48000, 16, False),
            (20.0, 96000, 16, True), (110.0, 44100, 24, True)):
        v = _pcm(0.999 * _tone(hz, rate, 0.5, phase=0.3), bits, dither)
        wide.append(_falls(v, 0).max())
        exact.append(_falls(v, 1).max())
    # true cases: 0.5 dB clipped off, turned down by up to 20 dB
    clip = []
    for hz, rate in ((50.0, 48000), (997.0, 44100)):
        x = _clip(_tone(hz, rate, 0.5, phase=0.3), 0.5)
        want = 2 * np.arccos(10 ** (-0.5 / 20)) / (2 * np.pi * hz / rate)
        for att in (0.0, -20.0):
            for bits, dither in ((16, False), (16, True), (24, True)):
                v = _pcm(0.98 * 10 ** (att / 20) * x, bits, dither)
                clip.append(_falls(v, 0, 0.5 * want)[1:].min())
    worst, least = max(wide), min(clip)
    assert 24.0 < worst < 29.0, f"flattest crest falls {worst}"    # 26.6
    assert 10.0 < max(exact) < 12.0, f"... exactly {max(exact)}"   # 11.0
    assert 140.0 < least < 160.0, f"gentlest clip falls {least}"   # 150.4
    mid = float(np.sqrt(worst * least))
    assert abs(rulers.CLIP_FALL / mid - 1.0) < 0.05, f"{mid}"      # 63.3
    # what that buys in a 16-bit file 20 dB down: 0.5 dB of clipping
    # is found, 0.1 dB is lost in dither (3 runs of 220 show) and
    # found without it
    x = _tone(220.0, 48000, 0.5)
    deep = 0.98 * 10 ** (-20 / 20)
    half = len(rulers.clipped_runs(_pcm(deep * _clip(x, 0.5), 16, True),
            48000))
    lost = len(rulers.clipped_runs(_pcm(deep * _clip(x, 0.1), 16, True),
            48000))
    kept = len(rulers.clipped_runs(_pcm(deep * _clip(x, 0.1)), 48000))
    assert half == 220 and kept == 220, f"{half} {kept}"
    assert lost < 11, f"{lost}"


def test_clipped_runs_reads_the_step_from_the_samples():
    x = 0.9 * _tone(441.0, 48000, 0.5, phase=0.2)
    lsb = 1.0 / 32768.0
    assert rulers._step(_pcm(x)) == lsb
    assert rulers._step(_pcm(x, 8)) == 1.0 / 128.0
    assert rulers._step(_pcm(x, 24, True)) == 1.0 / 8388608.0
    # float samples have none
    assert rulers._step(np.asarray(_white(48000, 1.0))) == 0.0
    assert rulers._step(np.asarray(x)) == 0.0, f"{rulers._step(x)}"
    # a gain leaves a lattice, of 0.3 steps, in float64 and float32
    for v in (0.3 * _pcm(x), (0.3 * _pcm(x)).astype(np.float32)):
        q = rulers._step(v.astype(np.float64))
        assert abs(q / (0.3 * lsb) - 1.0) < 0.01, f"{q / lsb}"
    # a tone 48 samples long takes 48 values, none adjacent: the
    # smallest gap is many steps, the step is still one
    sparse = _pcm(0.9 * _tone(1000.0, 48000, 0.5, phase=0.2))
    top = np.unique(sparse)
    assert np.diff(top).min() > 10 * lsb, f"{np.diff(top).min() / lsb}"
    assert rulers._step(sparse) == lsb, f"{rulers._step(sparse) / lsb}"
    # two values are a waveform, not a quantiser
    assert rulers._step(np.where(x > 0, 0.25, -0.25)) == 0.0


def test_clipped_runs_sees_the_lattice_under_float32():
    # the trap: a 24-bit take turned down by 0.37 and kept as float32
    # sits on float32's grid (1/128 of a 24-bit step down here) and
    # near its own lattice, 47 times coarser; its lowest crest holds
    # three equal samples
    sr = 96000
    v = (0.37 * _pcm(_rumble(3, -12.0), 24, True)).astype(np.float32)
    v = v.astype(np.float64)
    low = -v
    step = 0.37 / 8388608.0
    grid = float(np.spacing(np.float32(low.max())))
    assert 40.0 < step / grid < 50.0, f"{step / grid}"
    assert _equal_runs(low) == 1, f"no trap set: {_equal_runs(low)}"
    # negative control: counted on float32's grid, the fall beside
    # that crest would pass for a clip's
    _, _, fall = rulers._plateaus(low, 3, 0.0, rulers.CLIP_EXACT * grid)
    assert fall.max() > 2 * rulers.CLIP_FALL, f"{fall.max()}"
    # the ruler reads the coarse lattice, and no run
    assert abs(rulers._step(low) / step - 1.0) < 0.05, \
        f"{rulers._step(low) / step}"
    assert len(rulers.clipped_runs(v, sr)) == 0
    # and a clip through the same gain and float32 is still found
    y = 0.3 * np.clip(_tone(220.0, 48000), -0.5, 0.5)
    for bits, dither in ((16, True), (24, True), (24, False)):
        w = (0.37 * _pcm(y, bits, dither)).astype(np.float32)
        runs = rulers.clipped_runs(w.astype(np.float64), 48000)
        assert len(runs) == 440, f"{bits} {dither}: {len(runs)}"


def test_clipped_runs_on_square_waves():
    sr = 44100
    t = np.arange(sr // 2) / sr
    # a naive square is a sine clipped all the way: one run per half
    # cycle
    sq = np.where(np.sin(2 * np.pi * 100.0 * (t + 0.001)) >= 0, 0.5, -0.5)
    tops, bottoms = rulers._runs(sq > 0), rulers._runs(sq < 0)
    want = int(np.sum(tops[1] - tops[0] >= 3)
            + np.sum(bottoms[1] - bottoms[0] >= 3))
    assert want in (100, 101), f"{want}"
    for v in (sq, 0.05 * sq, _pcm(sq, 16, True)):
        runs = rulers.clipped_runs(v, sr)
        assert len(runs) == want, f"{len(runs)}"
        assert np.all(runs[1:, 0] == runs[:-1, 0] + runs[:-1, 1]), "gaps"
    # register: under -48 dBFS its two values are less than an 8-bit
    # step apart and pass for a coarse file
    assert len(rulers.clipped_runs(0.006 * sq, sr)) == 0
    # loam's own polyBLEP pulse is flat between its corrected samples
    from loam.analog import pulse
    got = len(rulers.clipped_runs(0.5 * pulse(110.0, 0.5), 44100))
    assert got in (109, 110, 111), f"{got}"
    # a square built from its harmonics has ripple where the tops
    # would be, and no runs
    add = sum(np.sin(2 * np.pi * 100.0 * k * t) / k
            for k in range(1, 220, 2))
    add = 0.5 * add / np.abs(add).max()
    assert len(rulers.clipped_runs(add, sr)) == 0
    assert len(rulers.clipped_runs(_pcm(add), sr)) == 0


def test_clipped_runs_leave_a_slope_out():
    """A ramp is not a plateau. Where the highest values of a channel
    are the successive samples of a slope, their even spacing reads
    as a quantisation step, three of them lie within two "steps" of
    the top, and the jump beside them is a fall. No two samples are
    equal: nothing sits at one level."""
    def onto(v, bits):
        return np.rint(v * 2.0 ** (bits - 1)) / 2.0 ** (bits - 1)

    sr = 44100
    n = np.arange(sr)
    # a sawtooth whose period is a whole number of samples (441, 882)
    saws = {hz: 2.0 * ((n * hz) % sr) / sr - 1.0 for hz in (50, 100)}
    t = np.arange(47000) / 48000
    decay = np.zeros(48000)
    decay[1000:] = 0.7 * np.exp(-t / 0.05)      # a hard onset, then down
    ramp = np.concatenate([np.linspace(0.0, 0.6, 4000), np.zeros(4000)])
    cases = [("saw 50 Hz", saws[50]), ("saw 100 Hz", saws[100]),
            ("saw 100 Hz at -20 dBFS", 0.1 * saws[100]),
            ("saw 100 Hz in float32", (0.1 * saws[100]).astype(
                np.float32).astype(np.float64)),
            ("decay", decay), ("decay in 24 bits", onto(decay, 24)),
            ("decay in float32", decay.astype(np.float32).astype(np.float64)),
            ("ramp cut dead", ramp), ("ramp in 24 bits", onto(ramp, 24))]
    from loam.analog import saw
    cases += [(f"loam.analog.saw({hz})", saw(float(hz), 1.0))
            for hz in (50, 60, 75, 100)]
    for name, v in cases:
        assert not np.any(np.diff(v[v > 0.9 * v.max()]) == 0.0), name
        # a step is a number at both extremes (the decay's lower one
        # is digital silence, where float32's grid is finest)
        assert np.isfinite(rulers._step(v)) and np.isfinite(
                rulers._step(-v)), name
        got = rulers.clipped_runs(v, sr)
        assert len(got) == 0, f"{name}: {got[:3].tolist()}"
        assert not any(w.startswith("flat") for w in rulers.flags(
                rulers.card(v, sr))), name
    # negative control: the step IS read from the slope (2 / 441 for
    # the saw), and the search within two steps does find the three
    # samples under the top, with the jump beside them for a fall. It
    # is the direction of the run that tells it from a plateau
    v = saws[100]
    q = rulers._step(v)
    assert abs(q - 2.0 / 441.0) < 1e-12, f"{q}"
    tol, depth = rulers._passes(q, None)[0]
    a, length, fall = rulers._plateaus(v, 3, tol, depth)
    assert len(a) == 100 and set(length) == {3}, f"{len(a)} {set(length)}"
    # (the hundredth ramp ends with the clip and has no jump after it)
    assert fall[:-1].min() > rulers.CLIP_FALL, f"{fall.min()}"
    assert rulers._slopes(v, a, length, q).all()
    # ... and with a tolerance of the caller's every run counts, as
    # documented: the same three samples are a run, top and bottom
    assert len(rulers.clipped_runs(v, sr, tol=2.5 * q)) == 2 * 99
    # identity: a plateau is not a slope. A dithered clip's runs are
    # scattered about one level, up and down, and none is left out;
    # the same saw with its top CUT flat reads one run a cycle (the
    # last has no fall beside it: the clip ends there)
    y = _pcm(0.3 * np.clip(_tone(220.0, 48000), -0.5, 0.5), 16, True)
    q = rulers._step(y)
    a, length, _ = rulers._plateaus(y, 3, *rulers._passes(q, None)[0])
    assert len(a) == 220 and not rulers._slopes(y, a, length, q).any()
    cut = np.minimum(saws[100], 0.9)
    got = rulers.clipped_runs(cut, sr)
    assert len(got) == 99 and set(got[:, 1]) == {24}, f"{got[:3].tolist()}"
    # the price, stated: a dithered plateau of exactly three samples
    # comes out in strict order when its outer values fall in order,
    # 2 * (1/8) * (3/4) * (1/8) of the time, and is then left out
    assert rulers.CLIP_SLOPE == 0.5
    rng = np.random.default_rng(1)
    d = np.rint(rng.random((200000, 3)) - rng.random((200000, 3)))
    step = np.diff(d, axis=1)
    rate = float(np.mean(np.all(step > 0, axis=1) | np.all(step < 0, axis=1)))
    assert abs(rate - 3 / 128) < 0.003, f"{rate}"


def test_clipped_runs_identity_channels_and_register():
    sr = 48000
    x = np.clip(_tone(220.0, sr), -0.5, 0.5)
    ref = rulers.clipped_runs(x, sr)
    # gain and an offset move no run; nor do two channels alike
    for name, v in (("gain", 0.3 * x), ("offset", x - 0.013),
            ("twice", np.stack([x, x], axis=1))):
        got = rulers.clipped_runs(v, sr)
        assert np.array_equal(got, ref), f"{name}: {len(got)}"
    # float32 rounds a sample or two up onto the plateau, no more
    got = rulers.clipped_runs(x.astype(np.float32).astype(np.float64), sr)
    assert got.shape == ref.shape and np.abs(got - ref).max() <= 2, "f32"
    # one clipped channel beside a clean one: its runs, frame for frame
    clean = 0.4 * _tone(330.0, sr)
    got = rulers.clipped_runs(np.stack([clean, x], axis=1), sr)
    assert np.array_equal(got, ref), f"{len(got)}"
    assert len(rulers.clipped_runs(np.stack([clean, clean], 1), sr)) == 0
    # ... which a mono sum would have hidden
    assert len(rulers.clipped_runs(0.5 * (clean + x), sr)) == 0
    # min_run and tol are honoured
    assert len(rulers.clipped_runs(x, sr, min_run=80)) == 0
    noisy = x + 1e-4 * np.random.default_rng(0).standard_normal(len(x))
    assert len(rulers.clipped_runs(noisy, sr)) == 0
    assert len(rulers.clipped_runs(noisy, sr, tol=1e-3)) == 440
    # the register, stated so it cannot rot: plateaus at the extremes
    # only, and only while they are still flat
    faded = files.condition(x, sr)
    assert len(rulers.clipped_runs(faded, sr)) == 435
    assert len(rulers.clipped_runs(files.resample(x, sr, 44100), 44100)) == 0


# ------------------------------------------------------------ dc_offset

def test_dc_offset_reads_an_offset_not_a_cut_cycle():
    sr = 48000
    x = 0.5 * _tone(50.0, sr, 0.25)         # 12.5 cycles: cut mid-cycle
    # negative control: the plain mean calls this clean tone a fault
    assert _db(np.mean(x)) > -40.0, f"{_db(np.mean(x))}"            # -37.9
    assert _db(rulers.dc_offset(x)) < -75.0, f"{rulers.dc_offset(x)}"   # -81.7
    # known answer, signed, through the same tone
    for c in (0.01, -0.02):
        got = rulers.dc_offset(x + c)
        assert abs(got / c - 1.0) < 0.01, f"{got}"                  # 0.8 %
    st = np.stack([x + 0.002, x - 0.01], axis=1)
    assert abs(rulers.dc_offset(st) / -0.01 - 1.0) < 0.01, "worst channel"
    assert abs(rulers.dc_offset(np.full(1000, 0.25)) - 0.25) < 1e-12
    assert rulers.dc_offset(np.zeros(0)) == 0.0
    # a low tone a tenth of a second long, cut anywhere, reads nothing
    low = _db(rulers.dc_offset(0.5 * _tone(41.3, sr, 0.1, phase=1.57)))
    assert -63.0 < low < -59.0, f"{low}"                            # -61.1
    assert low + 5.0 < rulers.WARN_DC_DB <= -40.0 - 5.0
    # identity: what files.condition leaves reads as nothing
    y = files.condition(_white(sr, 1.0) + 0.01, sr)
    assert _db(rulers.dc_offset(y)) < -65.0, f"{_db(rulers.dc_offset(y))}"


def _noise_dc(secs: float, seeds: int = 300, sr: int = 48000,
        db: float = -20.0) -> np.ndarray:
    """dc_offset of `seeds` offset-free white-noise clips, in dBFS."""
    n = int(sr * secs)
    z = np.random.default_rng(100).standard_normal((seeds, n))
    z *= 10.0 ** (db / 20.0)
    return np.array([_db(rulers.dc_offset(v)) for v in z])


def test_dc_of_offset_free_noise_follows_its_length():
    """What offset-free noise reads is set by its level and its
    length: RMS = level - 10 log10(n / 1.5). The offset limit is set
    from that law, so a short loud clip is not called offset."""
    sr = 48000
    for secs in (1.0, 0.25, 0.1):
        got = _noise_dc(secs)
        law = -20.0 - 10.0 * np.log10(sr * secs / 1.5)
        rms = 10.0 * np.log10(np.mean(10.0 ** (got / 10.0)))
        print(f"  {secs} s: rms {rms:.1f} dBFS (law {law:.1f}), largest "
                f"{got.max():.1f}, over -50: {np.mean(got > -50.0):.1%}")
        assert abs(rms - law) < 1.0, f"{secs} s: {rms} against {law}"
        assert law + 6.0 < got.max() < law + rulers.DC_SIGMAS_DB, \
            f"{secs} s: {got.max()}"
        # the limit a card of such a clip gets clears every seed
        card = dict(sr=sr, secs=secs, peak_db=-8.0, crest_db=12.0, dc=0.0)
        limit = rulers.dc_limit_db(card)
        assert got.max() < limit, f"{secs} s: {got.max()} over {limit}"
        assert abs(limit - max(-50.0, law + 12.0)) < 1e-9, f"{limit}"
    # negative control: a fixed -50 calls offset-free noise a tenth of
    # a second long offset in 8 % of clips, and a quarter second in
    # some
    short = _noise_dc(0.1)
    assert 0.03 < np.mean(short > rulers.WARN_DC_DB) < 0.15, \
        f"{np.mean(short > rulers.WARN_DC_DB)}"
    # ... through the card itself, on the worst of them
    z = np.random.default_rng(100).standard_normal((300, 4800)) * 0.1
    worst = z[int(np.argmax(short))]
    c = rulers.card(worst, sr)
    assert _db(c["dc"]) > rulers.WARN_DC_DB, f"{_db(c['dc'])}"
    assert not any(w.startswith("offset") for w in rulers.flags(c)), \
        f"{rulers.flags(c)}"
    # a second of the same noise keeps the plain limit, and a real
    # offset of 1 % is still found in the short clip
    assert rulers.dc_limit_db(dict(sr=sr, secs=1.0, peak_db=-8.0,
            crest_db=12.0)) == rulers.WARN_DC_DB
    got = rulers.flags(rulers.card(worst - c["dc"] + 0.01, sr))
    assert any(w.startswith("offset: dc at -40.") for w in got), f"{got}"
    assert rulers.dc_limit_db(rulers.card(np.zeros(4800), sr)) == -50.0


# ------------------------------------------------------- noise_floor_db

def _gated(sr: int, secs: float = 2.0):
    """A tone on for a quarter second, off for a quarter."""
    t = np.arange(int(sr * secs)) / sr
    return 0.3 * np.sin(2 * np.pi * 220.0 * t) * (np.floor(t / 0.25) % 2 == 0)


def test_noise_floor_reads_the_pauses():
    for sr in (44100, 48000):
        x = _gated(sr) + _white(sr, 2.0, 0, -70.0)
        got = rulers.noise_floor_db(x, sr)
        assert abs(got + 70.0) < 0.5, f"{sr}: {got}"                # -70.2
        # an offset is not noise, and padding is not a floor
        assert abs(rulers.noise_floor_db(x + 0.01, sr) - got) < 0.05
        pad = np.concatenate([np.zeros(sr), x, np.zeros(sr // 2)])
        assert abs(rulers.noise_floor_db(pad, sr) - got) < 0.1
        st = np.stack([x, _gated(sr) + _white(sr, 2.0, 1, -55.0)], axis=1)
        assert abs(rulers.noise_floor_db(st, sr) + 55.0) < 0.5, "worst"
    # noise that rumbles scatters more from block to block
    sr = 48000
    n = 2 * sr
    z = np.fft.rfft(np.random.default_rng(3).standard_normal(n))
    f = np.fft.rfftfreq(n, 1.0 / sr)
    z[1:] /= np.sqrt(f[1:])
    z[f < 20.0] = 0.0
    pink = np.fft.irfft(z, n)
    pink *= 10 ** (-60 / 20) / np.sqrt(np.mean(pink * pink))
    got = rulers.noise_floor_db(_gated(sr) + pink, sr)
    assert -61.5 < got < -60.0, f"pink: {got}"                      # -60.7
    # the limit parts a quiet room from a noisy one
    quiet = rulers.noise_floor_db(_gated(sr) + _white(sr, 2.0, 0, -70.0), sr)
    noisy = rulers.noise_floor_db(_gated(sr) + _white(sr, 2.0, 0, -50.0), sr)
    assert quiet < rulers.WARN_FLOOR_DB < noisy, f"{quiet} {noisy}"


def _floor_about_the_clip_mean(x, sr: int) -> float:
    """The wrong ruler: the same percentile of block power, with ONE
    offset, the Hann mean of the whole clip, taken off every block."""
    m = int(round(rulers.FLOOR_BLOCK_S * sr))
    body = np.asarray(x)[:len(x) // m * m].reshape(-1, m)
    pw = np.mean((body - rulers.dc_offset(x)) ** 2, axis=1)
    return float(10.0 * np.log10(np.percentile(pw, rulers.FLOOR_PCT)))


def test_noise_floor_is_taken_about_the_pauses_own_offset():
    """The mean of a clip is not the offset of its pauses. A burst cut
    part-way through a cycle, or a one-shot that swings one way, has a
    mean of its own, and taking that off a quiet block puts it there."""
    sr = 48000
    t = np.arange(2 * sr) / sr
    # each burst of 220 Hz lasts 55.5 cycles: half a cycle of surplus
    cut = 0.3 * np.sin(2 * np.pi * 220.0 * t) * (
            (t % 0.5) < 55.5 / 220.0)
    thump = np.zeros(sr)
    thump[sr // 2:] = 0.5 * np.exp(-np.arange(sr // 2) / (0.005 * sr))
    for name, sig, floor in (("cut bursts", cut, -70.0),
            ("cut bursts", cut, -90.0), ("thump", thump, -90.0)):
        x = sig + _white(sr, len(sig) / sr, 2, floor)
        got = rulers.noise_floor_db(x, sr)
        wrong = _floor_about_the_clip_mean(x, sr)
        print(f"  {name} over {floor:g}: {got:.2f} (about the clip's mean: "
                f"{wrong:.2f}; dc {_db(rulers.dc_offset(x)):.1f})")
        assert abs(got - floor) < 0.5, f"{name} {floor}: {got}"
        # negative control: the reading cannot go under the clip's mean
        assert wrong > floor + 3.0, f"{name} {floor}: {wrong}"
        # a recorder's offset under all of it still comes off whole
        off = rulers.noise_floor_db(x + 0.02, sr)
        assert abs(off - got) < 0.05, f"{name} {floor}: {off} {got}"
    # and the intake check no longer calls the one-shot's floor noisy
    got = rulers.flags(rulers.card(thump + _white(sr, 1.0, 2, -90.0), sr))
    assert not any(w.startswith("floor") for w in got), f"{got}"
    # a rumble in the floor is noise, not offset: it stays in the
    # reading (block means differ; only their median comes off)
    rumble = 10 ** (-60 / 20) * np.sqrt(2) * np.sin(2 * np.pi * 17.3 * t)
    x = _gated(sr) + rumble + _white(sr, 2.0, 0, -90.0)
    got = rulers.noise_floor_db(x, sr)
    assert -63.5 < got < -60.0, f"rumble at -60: {got}"             # -62.2
    # negative control: each block about its own mean loses the rumble
    m = int(rulers.FLOOR_BLOCK_S * sr)
    own = 10 * np.log10(np.percentile(np.var(x.reshape(-1, m), axis=1), 10))
    assert own < -68.0, f"{own}"                                    # -69.4


def test_noise_floor_register_one_sided_sound():
    """The register, pinned. The pauses are found by ranking the
    blocks about the median of their means. A sound that swings ONE
    way, by more than it varies, and fills most of the blocks makes
    that median its own mean: the pauses then rank as loud, and the
    reading is the sound's level. It takes all three: with the same
    sound in under half the blocks, or with its mean removed (which
    is how a microphone delivers it), the floor is read."""
    sr = 48000
    t = np.arange(2 * sr) / sr
    floor = np.asarray(_white(sr, 2.0, 0, -70.0))
    pulses = 0.3 * np.abs(np.sin(2 * np.pi * 150 * t)) ** 4
    # one-sided, and its mean (0.1125) over its own deviation (0.109)
    assert pulses.mean() > pulses.std() > 0.1, \
        f"{pulses.mean()} {pulses.std()}"
    seen = {}
    for name, sound, busy in (
            ("one-sided, 70 % busy", pulses, 0.7),
            ("one-sided, 45 % busy", pulses, 0.45),
            ("mean removed, 70 % busy", pulses - pulses.mean(), 0.7),
            ("half-wave 200 Hz, 70 % busy",
                0.3 * np.maximum(np.sin(2 * np.pi * 200 * t), 0.0), 0.7)):
        on = (t % 1.0) < busy
        seen[name] = rulers.noise_floor_db(sound * on + floor, sr)
    print("  " + ", ".join(f"{k}: {v:.2f}" for k, v in seen.items()))
    for name in list(seen)[1:]:
        assert abs(seen[name] + 70.0) < 0.5, f"{name}: {seen[name]}"
    # the limit: 30 % of this clip is clean pause at -70 dBFS
    assert seen["one-sided, 70 % busy"] > -25.0, f"{seen}"         # -19.2
    # flags() does not turn that into a warning: a floor within 20 dB
    # of the level is "no pause found"
    x = pulses * ((t % 1.0) < 0.7) + floor
    got = rulers.flags(rulers.card(x, sr))
    assert not any(w.startswith("floor") for w in got), f"{got}"


def test_noise_floor_block_fits_between_two_words():
    """20 ms blocks find a 30 ms gap; 50 ms blocks do not."""
    sr = 48000
    t = np.arange(2 * sr) / sr
    x = 0.3 * np.sin(2 * np.pi * 220.0 * t) * ((t % 0.1) < 0.07)
    x = x + _white(sr, 2.0, 0, -70.0)
    got = rulers.noise_floor_db(x, sr)
    coarse = rulers.noise_floor_db(x, sr, block_s=0.05)
    print(f"  30 ms gaps: {got:.2f} with 20 ms blocks, {coarse:.2f} with 50")
    assert rulers.FLOOR_BLOCK_S == 0.02
    assert abs(got + 70.0) < 0.7, f"{got}"
    assert coarse > -40.0, f"{coarse}"


def test_noise_floor_without_pauses_is_only_a_bound():
    sr = 48000
    # negative control: no pause, so the "floor" is the sound itself
    steady = rulers.noise_floor_db(_white(sr, 2.0, 0, -20.0), sr)
    assert abs(steady + 20.0) < 0.5, f"{steady}"                    # -20.2
    tone = rulers.noise_floor_db(0.5 * _tone(440.0, sr), sr)
    assert abs(tone + 9.03) < 0.1, f"{tone}"
    assert rulers.noise_floor_db(np.zeros(4800), sr) == float("-inf")
    assert np.isnan(rulers.noise_floor_db(np.zeros(100), sr))
    # identity: a gain moves it by that gain
    x = _gated(sr) + _white(sr, 2.0, 0, -70.0)
    a, b = rulers.noise_floor_db(x, sr), rulers.noise_floor_db(0.5 * x, sr)
    assert abs((a - b) - 6.0206) < 1e-6, f"{a - b}"


# -------------------------------------------------------- occupied band

def test_band_reads_a_dead_stop():
    for sr in (16000, 44100, 48000, 96000):
        x = _band(sr, 120.0, 7200.0)
        hi = rulers.bandwidth_hz(x, sr)
        lo = rulers.highpass_corner_hz(x, sr)
        # at 44.1 kHz the edges read 7200.7 and 118.6 Hz; at 48 kHz,
        # 7200.3 and 119.6
        assert abs(hi / 7200.0 - 1.0) < 0.002, f"{sr}: {hi}"
        assert abs(lo / 120.0 - 1.0) < 0.03, f"{sr}: {lo}"
    # full-band noise has no edge but the file's own
    for sr in (44100, 48000):
        x = _band(sr, 0.0, sr)
        assert rulers.bandwidth_hz(x, sr) > 0.995 * sr / 2
        assert rulers.highpass_corner_hz(x, sr) < 10.0
    # one tone is its own band
    x = files.condition(0.5 * _tone(1000.0, 48000), 48000, fade_in_s=0.05,
            fade_out_s=0.05)
    lo, hi = rulers.highpass_corner_hz(x, 48000), rulers.bandwidth_hz(x, 48000)
    assert 975.0 < lo < 1000.0 < hi < 1025.0, f"{lo} {hi}"      # 985, 1015
    assert np.isnan(rulers.bandwidth_hz(np.zeros(4800), 48000))
    assert np.isnan(rulers.highpass_corner_hz(np.zeros(8), 48000))


def test_band_drop_sits_between_content_and_floor():
    sr = 48000
    # content: the top of full-band noise falling 9 dB per octave
    dull = _band(sr, 60.0, sr, tilt=-9.0)
    content = -_third_db(dull, sr, 16000.0)
    # not content: a white floor at the floor limit, under a line at
    # -20 dBFS that stops at 7.2 kHz
    line = _band(sr, 60.0, 7200.0, tilt=-6.0)
    noisy = line + files.condition(_white(sr, 2.0, 5, rulers.WARN_FLOOR_DB),
            sr, dc=False, fade_in_s=0.02, fade_out_s=0.02)
    floor = -_third_db(noisy, sr, 16000.0)
    assert 30.0 < content < 32.0, f"{content}"                  # 31.0
    assert 38.0 < floor < 39.5, f"{floor}"                      # 38.8
    mid = 0.5 * (content + floor)
    assert abs(rulers.BAND_DROP_DB - mid) < 0.5, f"{mid}"       # 34.9
    # so: the dull signal is full band, the floor is not content
    assert rulers.bandwidth_hz(dull, sr) > 16000.0              # 20.8 kHz
    got = rulers.bandwidth_hz(noisy, sr)
    assert abs(got / 7200.0 - 1.0) < 0.01, f"{got}"
    # a floor 10 dB over the limit does occupy the band, and says so
    # through the floor reading instead
    loud_floor = line + _white(sr, 2.0, 5, rulers.WARN_FLOOR_DB + 10.0)
    assert rulers.bandwidth_hz(loud_floor, sr) > 16000.0


def test_band_a_small_drop_is_the_wrong_ruler():
    sr = 48000
    # negative control. files.phone_channel's low-pass has its -6 dB
    # point at 7200 Hz, and on flat noise a 6 dB drop finds it ...
    flat = _band(sr, 0.0, sr)
    phone = files.phone_channel(flat, sr, aac_kbps=None)
    six = rulers.bandwidth_hz(phone, sr, drop_db=6.0)
    assert abs(six / 7200.0 - 1.0) < 0.07, f"{six}"             # 6783
    # ... but the same 6 dB reads full-band sound with a tilt as if
    # it stopped under 2 kHz: it measures the tilt
    tilted = _band(sr, 60.0, sr, tilt=-6.0)
    assert rulers.bandwidth_hz(tilted, sr, drop_db=6.0) < 2000.0    # 1.7 kHz
    assert rulers.bandwidth_hz(tilted, sr) > 0.99 * sr / 2
    # the default reads where content ends, so the skirt of a gentle
    # filter counts for as long as it lasts (the register)
    hi = rulers.bandwidth_hz(phone, sr)
    lo = rulers.highpass_corner_hz(phone, sr)
    assert 10000.0 < hi < 10600.0, f"{hi}"                      # 10.28 kHz
    assert 75.0 < lo < 90.0, f"{lo}"                            # 83 Hz
    # and a click at a hard cut is content too
    cut = _band(sr, 120.0, 7200.0, secs=0.1, fade_s=0.0)
    soft = _band(sr, 120.0, 7200.0, secs=0.1)
    assert rulers.bandwidth_hz(cut, sr) > 7800.0                # 8.2 kHz
    assert abs(rulers.bandwidth_hz(soft, sr) / 7200.0 - 1.0) < 0.01


def test_band_limit_parts_a_24k_chain_from_a_32k_one():
    sr = 48000
    x = _band(sr, 0.0, sr)
    read = {}
    for rate in (16000, 24000, 32000):
        y = files.resample(files.resample(x, sr, rate), rate, sr)
        read[rate] = rulers.bandwidth_hz(y, sr)
        want = 0.943 * rate / 2
        assert abs(read[rate] / want - 1.0) < 0.005, f"{rate}: {read[rate]}"
    assert read[24000] < rulers.WARN_BAND_HZ < read[32000], f"{read}"


def test_band_identity_and_channels():
    sr = 44100
    x = _band(sr, 120.0, 7200.0)
    ref = rulers._edges(x, sr, rulers.BAND_DROP_DB)
    assert np.isnan(ref[2]), f"a spur in plain noise: {ref}"
    for name, v in (("gain", 0.01 * x), ("offset", x + 0.05),
            ("same twice", np.stack([x, x], axis=1)),
            ("opposite phase", np.stack([x, -x], axis=1))):
        got = rulers._edges(v, sr, rulers.BAND_DROP_DB)
        assert np.allclose(got, ref, rtol=1e-6, equal_nan=True), \
            f"{name}: {got} {ref}"
    # the mono sum of the last one is silence: channels are not summed
    gone = files.to_mono(np.stack([x, -x], axis=1))
    assert np.isnan(rulers.bandwidth_hz(gone, sr))
    # a wider channel beside a narrow one widens the band
    wide = np.stack([x, _band(sr, 120.0, 15000.0, seed=1)], axis=1)
    assert abs(rulers.bandwidth_hz(wide, sr) / 15000.0 - 1.0) < 0.002


def test_band_leaves_a_lone_tone_out():
    """One narrow component with an octave of nothing around it is a
    spur: it does not move the edges, and spur_hz names it."""
    sr = 48000
    voice = np.asarray(_band(sr, 100.0, 4000.0))
    t = np.arange(len(voice)) / sr

    def tone(hz, db):
        return files.condition(10 ** (db / 20) * np.sin(2 * np.pi * hz * t),
                sr, dc=False, fade_in_s=0.02, fade_out_s=0.02)

    assert np.isnan(rulers.spur_hz(voice, sr)), "a spur in plain noise"
    # a line whistle 38 dB under the voice's RMS
    x = voice + tone(15734.0, -55.0)
    hi, spur = rulers.bandwidth_hz(x, sr), rulers.spur_hz(x, sr)
    assert abs(hi / 4000.0 - 1.0) < 0.01, f"{hi}"
    assert abs(spur - 15734.0) < 2.0, f"{spur}"
    # negative control: the third-octave above 15 kHz IS within the
    # drop, so the highest position with content, the ruler without
    # the rule, reads the whistle and calls the take full band
    assert -_third_db(x, sr, 15000.0) < rulers.BAND_DROP_DB
    got = rulers.flags(rulers.card(x, sr))
    assert [w.split(":")[0] for w in got] == ["band", "spur"], f"{got}"
    # mains hum under a take high-passed at 300 Hz
    low = np.asarray(_band(sr, 300.0, 8000.0))
    y = low + tone(50.0, -55.0)
    lo, spur = rulers.highpass_corner_hz(y, sr), rulers.spur_hz(y, sr)
    assert abs(lo / 300.0 - 1.0) < 0.03 and abs(spur - 50.0) < 2.0, \
        f"{lo} {spur}"
    assert abs(rulers.bandwidth_hz(y, sr) / 8000.0 - 1.0) < 0.01
    # register: a tone under the threshold is not seen at all ...
    assert np.isnan(rulers.spur_hz(voice + tone(15734.0, -62.0), sr))
    # ... and one closer than an octave and a half to the band is its
    # edge (1.0 octave less the third the tone's own run fills)
    near = voice + tone(10080.0, -40.0)
    assert abs(rulers.bandwidth_hz(near, sr) / 10080.0 - 1.0) < 0.01
    assert np.isnan(rulers.spur_hz(near, sr))
    # the partials of a harmonic sound are never spurs, whether the
    # series is whole or odd only with a weak fundamental (1.25
    # octaves clear of the third harmonic)
    for name, hs in (("whole", range(1, 9)), ("odd", (1, 3, 5, 7, 9))):
        buzz = sum(tone(110.0 * h, -30.0 + 2.0 * h) for h in hs)
        lo, spur = (rulers.highpass_corner_hz(buzz, sr),
                rulers.spur_hz(buzz, sr))
        assert np.isnan(spur) and 70.0 < lo < 112.0, f"{name}: {lo} {spur}"
    # the loudest thing in a sound is the sound, however far it stands
    # from the rest: a loud low tone under quiet high noise
    drone = tone(60.0, -6.0) + 0.02 * np.asarray(_band(sr, 2000.0, 8000.0))
    lo, spur = rulers.highpass_corner_hz(drone, sr), rulers.spur_hz(drone, sr)
    assert np.isnan(spur) and 40.0 < lo < 62.0, f"{lo} {spur}"
    # a sound that is one tone is its own band, not a spur of nothing
    one = tone(1000.0, -6.0)
    assert np.isnan(rulers.spur_hz(one, sr))
    assert 950.0 < rulers.bandwidth_hz(one, sr) < 1050.0


def test_band_one_loud_tone_moves_the_reference():
    """The register, stated so it cannot rot: every reading is
    referred to the single loudest third-octave, so a tone as loud as
    the sound's own RMS beside a full-band sound pulls the threshold
    up and the reading down."""
    sr = 48000
    speech = np.asarray(_band(sr, 80.0, sr, tilt=-9.0))
    t = np.arange(len(speech)) / sr
    rms = float(np.sqrt(np.mean(speech ** 2)))
    read = {}
    for rel in (None, -10.0, 0.0, 6.0):
        x = speech
        if rel is not None:
            hum = rms * 10 ** (rel / 20) * np.sqrt(2) * np.sin(
                    2 * np.pi * 50.0 * t)
            x = speech + files.condition(hum, sr, dc=False, fade_in_s=0.02,
                    fade_out_s=0.02)
        read[rel] = rulers.bandwidth_hz(x, sr)
    print("  speech-like noise + 50 Hz: " + ", ".join(
            f"{k}: {v:.0f} Hz" for k, v in read.items()))
    assert read[None] > 20000.0 and read[-10.0] > 20000.0, f"{read}"
    assert 9500.0 < read[0.0] < 11500.0, f"{read}"          # 10.6 kHz
    assert 4800.0 < read[6.0] < 5900.0, f"{read}"           # 5.4 kHz


# ------------------------------------------------------------------ card

KEYS = {"sr", "channels", "secs", "peak_db", "true_peak_db", "lufs",
        "short_lufs", "crest_db", "centroid_hz", "bandwidth_hz",
        "highpass_hz", "spur_hz", "floor_db", "dc", "clipped_runs",
        "clipped_samples"}


def test_card_known_answers():
    sr = 48000
    x = files.condition(0.5 * _tone(997.0, sr, 2.0), sr, fade_in_s=0.02,
            fade_out_s=0.02)
    c = rulers.card(x, sr)
    assert set(c) == KEYS, f"{set(c) ^ KEYS}"
    assert all(type(v) in (int, float) for v in c.values()), \
        f"{ {k: type(v) for k, v in c.items()} }"
    assert (c["sr"], c["channels"], c["secs"]) == (sr, 1, 2.0)
    assert abs(c["peak_db"] + 6.02) < 0.01, f"{c['peak_db']}"
    assert 0.0 <= c["true_peak_db"] - c["peak_db"] < 0.05
    # a mono asset plays from both speakers: 3.01 LU over "single"
    assert abs(c["lufs"] + 6.02) < 0.1, f"{c['lufs']}"
    single = rulers.card(x, sr, mono_as="single")
    assert abs(single["lufs"] + 9.03) < 0.1, f"{single['lufs']}"
    assert abs(c["short_lufs"] - c["lufs"]) < 0.2
    assert abs(c["crest_db"] - 3.01) < 0.1, f"{c['crest_db']}"
    assert abs(c["centroid_hz"] / 997.0 - 1.0) < 0.01, f"{c['centroid_hz']}"
    assert 950.0 < c["highpass_hz"] < 997.0 < c["bandwidth_hz"] < 1050.0
    assert np.isnan(c["spur_hz"]), f"{c['spur_hz']}"
    assert abs(c["dc"]) < 1e-4 and c["clipped_runs"] == 0
    assert c["floor_db"] > -10.0, "a held tone has no pause"
    # under 400 ms there is no integrated reading, and it says so
    brief = rulers.card(x[:9600], sr)
    assert np.isnan(brief["lufs"]) and np.isfinite(brief["short_lufs"])
    try:
        rulers.card(np.zeros(0), sr)
    except ValueError:
        pass
    else:
        raise AssertionError("an empty clip got a card")
    # an int16 buffer is not a card 90 dB over full scale
    pcm = np.rint(x[:4800] * 32768).astype(np.int16)
    for call in (lambda: rulers.card(pcm, sr), lambda: rulers.dc_offset(pcm),
            lambda: rulers.noise_floor_db(pcm, sr),
            lambda: loud.true_peak_db(pcm, sr),
            lambda: loud.integrated(np.tile(pcm, 5), sr)):
        try:
            call()
        except ValueError as e:
            assert "integer samples" in str(e), f"{e}"
        else:
            raise AssertionError("int16 samples were measured as floats")


def test_card_centroid_at_any_rate():
    from loam import ruler
    for sr in (22050, 44100, 48000, 96000):
        x = files.condition(0.5 * _tone(1000.0, sr, 1.0), sr)
        got = rulers.card(x, sr)["centroid_hz"]
        assert abs(got / 1000.0 - 1.0) < 0.01, f"{sr}: {got}"
    # negative control: loam.ruler's centroid assumes 44.1 kHz unless
    # told, and reads a 48 kHz clip 8 % flat when handed it bare
    x = files.condition(0.5 * _tone(1000.0, 48000, 1.0), 48000)
    wrong = ruler.centroid_hz(x)
    assert abs(wrong / 918.75 - 1.0) < 0.01, f"{wrong}"
    assert abs(ruler.centroid_hz(x, sr=48000) / 1000.0 - 1.0) < 0.01
    assert ruler.centroid_hz(x) == ruler.centroid_hz(x, sr=44100), "default"
    # the whole of the file's own band is read: white noise centres on
    # a quarter of the rate at any rate
    for sr in (48000, 96000):
        got = rulers.card(_white(sr, 1.0), sr)["centroid_hz"]
        assert abs(got / (sr / 4) - 1.0) < 0.02, f"{sr}: {got}"
    # negative control: a 44.1 kHz copy reads 10.3 kHz whatever the rate
    copy = files.resample(_white(96000, 1.0), 96000, 44100)
    wrong = ruler.centroid_hz(copy)
    assert 9500.0 < wrong < 11000.0, f"{wrong}"
    # two channels pool by POWER: a tone at 1 kHz beside one at 4 kHz
    # a tenth as large centres on (1000 + 0.01 * 4000) / 1.01
    sr = 48000
    two = np.stack([files.condition(0.5 * _tone(1000.0, sr), sr),
            files.condition(0.05 * _tone(4000.0, sr), sr)], axis=1)
    got = rulers.card(two, sr)["centroid_hz"]
    assert abs(got - 1029.7) < 3.0, f"{got}"        # a plain mean: 2500
    assert rulers.card(two[:, ::-1], sr)["centroid_hz"] == got


def test_card_channel_policy():
    sr = 48000
    x = np.asarray(_take(sr))
    mono = rulers.card(x, sr)
    same = rulers.card(np.stack([x, x], axis=1), sr)
    anti = rulers.card(np.stack([x, -x], axis=1), sr)
    # identical stereo is the mono asset played "dual"; opposite phase
    # holds the same power and reads the same, where a sum reads nothing
    for name, c in (("same", same), ("anti", anti)):
        assert c["channels"] == 2
        for k in ("peak_db", "true_peak_db", "lufs", "short_lufs",
                "crest_db", "floor_db", "centroid_hz", "bandwidth_hz"):
            assert abs(c[k] - mono[k]) < 0.01 * max(1.0, abs(mono[k])), \
                f"{name} {k}: {c[k]} {mono[k]}"
    assert np.max(np.abs(files.to_mono(np.stack([x, -x], axis=1)))) == 0.0
    # faults are the worst channel's
    bad = np.stack([x, np.clip(4.0 * x, -0.25, 0.25) + 0.02], axis=1)
    c = rulers.card(bad, sr)
    assert c["clipped_runs"] > 50, f"{c['clipped_runs']}"
    assert abs(c["dc"] - 0.02) < 0.002, f"{c['dc']}"
    assert c["peak_db"] == mono["peak_db"], f"{c['peak_db']}"
    swap = rulers.card(bad[:, ::-1], sr)
    assert all(_same(swap[k], c[k]) for k in KEYS), "channel order matters"
    # the true peak is the worst channel's too: a quiet tone on the
    # left, on the right a tone at sr / 4 whose samples sit 3 dB under
    # its crests
    n = np.arange(sr)
    right = 0.99 * np.sin(2 * np.pi * 0.25 * n + np.pi / 4)
    right = files.condition(right, sr, dc=False, fade_in_s=0.02,
            fade_out_s=0.02)
    st = np.stack([0.05 * _tone(440.0, sr), right], axis=1)
    for v in (st, st[:, ::-1]):
        c = rulers.card(v, sr)
        assert abs(c["true_peak_db"] - 20 * np.log10(0.99)) < 0.05, \
            f"{c['true_peak_db']}"
        assert abs(c["peak_db"] - (20 * np.log10(0.99) - 3.0103)) < 0.01
        assert any(w.startswith("peak:") for w in rulers.flags(c)), \
            f"{rulers.flags(c)}"
    # negative control: the left channel alone is 26 dB under
    assert rulers.card(st[:, 0], sr)["true_peak_db"] < -25.0
    # three channels: no layout, no loudness; everything else reads
    three = rulers.card(np.stack([x, x, 0.5 * x], axis=1), sr)
    assert np.isnan(three["lufs"]) and np.isnan(three["short_lufs"])
    assert abs(three["peak_db"] - mono["peak_db"]) < 1e-9
    assert abs(three["bandwidth_hz"] - mono["bandwidth_hz"]) < 50.0


def test_card_identity_through_gain_and_a_file():
    sr = 44100
    x = np.asarray(_take(sr))
    ref = rulers.card(x, sr)
    half = rulers.card(0.5 * x, sr)
    for k in ("peak_db", "true_peak_db", "lufs", "short_lufs", "floor_db"):
        assert abs(ref[k] - half[k] - 6.0206) < 1e-3, f"{k}: {ref[k] - half[k]}"
    for k in ("secs", "crest_db", "centroid_hz", "bandwidth_hz",
            "highpass_hz", "clipped_runs"):
        assert abs(ref[k] - half[k]) < 1e-6 * max(1.0, abs(ref[k])), k
    assert np.isnan(ref["spur_hz"]) and np.isnan(half["spur_hz"])
    with tempfile.TemporaryDirectory() as d:
        files.write(Path(d) / "a.wav", x, sr, bits=24)
        back, rate = files.read(Path(d) / "a.wav")
    again = rulers.card(back, rate)
    for k in KEYS - {"dc", "spur_hz"}:
        assert abs(ref[k] - again[k]) < 1e-3 * max(1.0, abs(ref[k])), \
            f"{k}: {ref[k]} {again[k]}"
    assert np.isnan(again["spur_hz"])


# ----------------------------------------------------------------- flags

def test_flags_fire_one_at_a_time():
    sr = 48000
    x = np.asarray(_take(sr))
    clean = rulers.card(x, sr)
    assert rulers.flags(clean) == [], f"{rulers.flags(clean)}"
    assert rulers.flags(clean, lossy=True)[0].startswith("lossy")
    narrow = files.resample(files.resample(x, sr, 24000), 24000, sr)
    # noise is added AFTER the gain, so the floor stays where it was
    hot = 10 ** ((-0.5 - clean["true_peak_db"]) / 20) * (
            x - _white(sr, 2.0, 0, -75.0)) + _white(sr, 2.0, 0, -75.0)
    cases = {
        "flat tops": np.clip(x, -0.05, 0.05),
        "peak": hot,
        "band": narrow,
        "floor": x + _white(sr, 2.0, 7, -50.0),
        "offset": x + 0.01,
    }
    for word, v in cases.items():
        got = rulers.flags(rulers.card(v, sr))
        assert len(got) == 1 and got[0].startswith(word + ":"), \
            f"{word}: {got}"
    # each limit, just inside: quiet
    ok = dict(clean, true_peak_db=-1.0, bandwidth_hz=12000.0,
            floor_db=-60.0, dc=0.003)
    assert rulers.flags(ok) == [], f"{rulers.flags(ok)}"
    silent = rulers.card(np.zeros(4800), sr)
    assert rulers.flags(silent) == [], f"{rulers.flags(silent)}"


def test_flags_limits_sit_where_they_are_stated():
    """Each limit from both sides, on a card that is otherwise clean:
    the value just past it raises its one warning, the value just
    short of it raises none."""
    sr = 48000
    clean = rulers.card(np.asarray(_take(sr)), sr)
    assert rulers.flags(clean) == []
    assert (rulers.WARN_PEAK_DB, rulers.WARN_BAND_HZ, rulers.WARN_FLOOR_DB,
            rulers.WARN_DC_DB) == (-1.0, 12000.0, -60.0, -50.0)
    assert clean["short_lufs"] - rulers.FLOOR_NEAR_DB > -55.0, "the fixture"
    table = (
        ("peak", dict(true_peak_db=-0.9), dict(true_peak_db=-1.1)),
        ("band", dict(bandwidth_hz=11900.0), dict(bandwidth_hz=12100.0)),
        ("floor", dict(floor_db=-59.0), dict(floor_db=-61.0)),
        ("offset", dict(dc=0.004), dict(dc=0.002)),         # -48, -54 dBFS
        ("offset", dict(dc=-0.004), dict(dc=-0.002)),       # either sign
        ("flat tops", dict(clipped_runs=1, clipped_samples=3),
            dict(clipped_runs=0)),
        ("spur", dict(spur_hz=50.0), dict(spur_hz=float("nan"))),
    )
    for word, past, short in table:
        got = rulers.flags(dict(clean, **past))
        assert len(got) == 1 and got[0].startswith(word + ":"), \
            f"{word} {past}: {got}"
        got = rulers.flags(dict(clean, **short))
        assert got == [], f"{word} {short}: {got}"
    # the warning says what was read
    got = rulers.flags(dict(clean, dc=-0.004))[0]
    assert got == "offset: dc at -48.0 dBFS (above -50)", got


def test_peak_flag_allows_for_a_levelled_file():
    """loud.normalize and loud.limit stop at -1 dBTP by default, the
    limit of the peak warning. What they return, and a PCM file of
    it, must not be reported as having no headroom: the gain stops
    just under the ceiling, and the warning allows for what rounding
    to a file's own step adds."""
    sr = 48000
    t = np.arange(sr) / sr
    assert rulers.WARN_PEAK_DB == -1.0 and rulers.WARN_PEAK_SLACK_DB == 0.01
    most = -np.inf
    with tempfile.TemporaryDirectory() as d:
        for seed in range(6):
            rng = np.random.default_rng(seed)
            x = (0.1 * rng.standard_normal(sr)
                    * np.abs(np.sin(2 * np.pi * 1.3 * t))
                    + 0.05 * np.sin(2 * np.pi * 220 * t))
            for limit, target in ((False, -3.0), (True, -6.0)):
                y, rep = loud.normalize(x, sr, target, mode="short",
                        limit=limit)
                assert rep["limited_by_peak"], f"{seed} {limit}: {rep}"
                c = rulers.card(y, sr)
                assert c["true_peak_db"] <= -1.0, f"{c['true_peak_db']!r}"
                assert rulers.flags(c) == [], f"{seed}: {rulers.flags(c)}"
                for bits, dither in ((16, False), (16, True), (24, False)):
                    p = Path(d) / "level.wav"
                    files.write(p, y, sr, bits=bits, dither=dither, seed=seed)
                    got = rulers.info(p)
                    most = max(most, got["true_peak_db"] + 1.0)
                    assert got["warnings"] == [], \
                        f"{seed} {limit} {bits} {dither}: {got['warnings']}"
    print(f"  levelled to -1 dBTP and written as PCM: at most {most:+.6f} "
            "dB over")
    # the rounding of a 16-bit file moves a true peak by a few
    # ten-thousandths of a decibel, a thirtieth of the slack ...
    assert 0.0 < most < 0.001, f"{most}"
    # ... and the slack is far under the limit's own resolution: a
    # take 0.02 dB over still raises the warning
    clean = rulers.card(np.asarray(_take(sr)), sr)
    got = rulers.flags(dict(clean, true_peak_db=-0.98))
    assert got == ["peak: true peak -0.98 dBTP is above -1"], f"{got}"
    assert rulers.flags(dict(clean, true_peak_db=-0.9999)) == []


def test_floor_flag_needs_a_pause():
    """noise_floor_db is only an upper bound where there is no pause,
    so a floor within 20 dB of the loudest 125 ms raises nothing: that
    floor is the sound. A noisy room under a take with pauses does."""
    sr = 48000
    # a held sound: steady noise, a tone with tremolo, a tight one-shot
    t = np.arange(2 * sr) / sr
    held = {
        "steady noise": np.asarray(_white(sr, 2.0, 0, -20.0)),
        "tremolo": files.condition(0.2 * np.sin(2 * np.pi * 330.0 * t) * (
                1.0 + 0.6 * np.sin(2 * np.pi * 5.0 * t)), sr),
        "one-shot": files.condition(0.5 * np.sin(2 * np.pi * 180.0 * t[:9600])
                * np.exp(-t[:9600] / 0.08), sr),
    }
    for name, x in held.items():
        c = rulers.card(x, sr)
        assert c["floor_db"] > rulers.WARN_FLOOR_DB, f"{name}: {c['floor_db']}"
        assert c["floor_db"] > c["short_lufs"] - rulers.FLOOR_NEAR_DB, name
        got = rulers.flags(c)
        assert not any(w.startswith("floor") for w in got), f"{name}: {got}"
    # negative control: the same limit with a pause to read it in
    x = _gated(sr) + _white(sr, 2.0, 0, -50.0)
    c = rulers.card(x, sr)
    assert abs(c["floor_db"] + 50.0) < 0.5 < c["short_lufs"] - c["floor_db"]
    got = rulers.flags(c)
    assert any(w.startswith("floor: quietest stretches at -50.") for w in got)
    # the rule from both sides, on the card
    for gap, fires in ((19.0, False), (21.0, True)):
        card = dict(c, floor_db=c["short_lufs"] - gap)
        assert card["floor_db"] > rulers.WARN_FLOOR_DB
        got = any(w.startswith("floor") for w in rulers.flags(card))
        assert got == fires, f"{gap} dB under the level: {got}"
    # with no loudness reading (more than two channels) the RMS stands in
    three = dict(c, short_lufs=float("nan"), peak_db=-10.0, crest_db=8.0)
    assert any(w.startswith("floor") for w in rulers.flags(three))
    near = dict(three, floor_db=-30.0)
    assert not any(w.startswith("floor") for w in rulers.flags(near))


# ------------------------------------------------------------------ info

def test_info_reads_a_file_and_keeps_its_name_out():
    sr = 44100
    x = np.asarray(_take(sr))
    with tempfile.TemporaryDirectory() as d:
        p = Path(d) / f"{MARK}.wav"
        meta = files.write(p, np.stack([x, 0.5 * x], axis=1), sr, bits=16)
        got = rulers.info(p)
        back, _ = files.read(p)
        text = json.dumps(got, default=str)
        assert MARK not in text and d not in text, text
        assert Path(d).name not in text, text
    assert got["codec"] == "pcm_s16le" and got["bits"] == 16
    assert got["lossy"] is False and got["frames"] == len(x)
    assert (got["sr"], got["channels"]) == (sr, 2)
    assert got["sha12"] == meta["sha12"] == files.sha12(back)
    assert got["warnings"] == [], f"{got['warnings']}"
    card = rulers.card(back, sr)
    for k in KEYS:
        assert _same(got[k], card[k]), f"{k}: {got[k]} {card[k]}"
    assert set(got) == KEYS | {"codec", "bits", "lossy", "frames", "sha12",
            "warnings"}


def test_info_takes_the_containers_word_for_lossy():
    _ffmpeg("libmp3lame")
    sr = 48000
    x = np.asarray(_band(sr, 60.0, sr, tilt=-6.0))
    with tempfile.TemporaryDirectory() as d:
        files.encode(Path(d) / "a.mp3", 0.5 * x, sr, kbit=64)
        got = rulers.info(Path(d) / "a.mp3")
        # the same samples in a WAV pass: nothing in them says "mp3"
        y, rate = files.read(Path(d) / "a.mp3")
        files.write(Path(d) / "b.wav", y, rate, bits=24, over="limit")
        wav = rulers.info(Path(d) / "b.wav")
    assert got["codec"] == "mp3" and got["lossy"] and got["bits"] is None
    assert any(w.startswith("lossy:") for w in got["warnings"])
    assert 15500.0 < got["bandwidth_hz"] < 17000.0, f"{got['bandwidth_hz']}"
    assert not wav["lossy"]
    assert not any(w.startswith("lossy:") for w in wav["warnings"])


# ---------------------------------------------------------- command line

def _run(*args, cwd=None, root=ROOT):
    """python3 -m loam.mic ... -> (exit status, stdout, stderr); root
    is the tree the package is taken from."""
    env = dict(os.environ, PYTHONPATH=str(root), OMP_NUM_THREADS="1",
            OPENBLAS_NUM_THREADS="1")
    r = subprocess.run([sys.executable, "-m", "loam.mic", *map(str, args)],
            capture_output=True, text=True, check=False, env=env,
            cwd=cwd or root)
    return r.returncode, r.stdout, r.stderr


def _no_path(text: str, d: str) -> bool:
    return d not in text and Path(d).name not in text


def test_cli_info_prints_an_aligned_table_and_no_name():
    sr = 48000
    x = np.asarray(_take(sr))
    with tempfile.TemporaryDirectory() as d:
        a, b = Path(d) / f"{MARK} a.wav", Path(d) / "b.wav"
        files.write(a, x, sr)
        files.write(b, np.stack([np.clip(x, -0.05, 0.05), x], 1), sr,
                bits=24)
        code, out, err = _run("info", a, b, Path(d) / "missing.wav")
        named = _run("info", "--names", a, b)
        assert code == 1, f"{code} {err}"
        assert _no_path(out + err, d), out + err
        want, other = rulers.info(a), rulers.info(b)
    # what is printed to keep names a take by its samples, nothing else
    assert MARK not in out and "b.wav" not in out, out
    rows = out.splitlines()
    assert rows[0].split()[:4] == ["take", "rate", "ch", "codec"], rows[0]
    assert rows[1].startswith(f"{want['sha12']}  48000   1  pcm_s16le"), \
        rows[1]
    assert rows[2].startswith(other["sha12"]), rows[2]
    # aligned: every column ends where its heading ends
    ends = [rows[0].index(h) + len(h) for h in ("rate", "LUFS", "clip")]
    for row in rows[1:3]:
        assert len(row) == len(rows[0]), f"{row!r}"
        assert all(row[e - 1] != " " and row[e:e + 1] in ("", " ")
                for e in ends), f"{row!r}"
    cells = rows[1].split()[1:]
    assert abs(float(cells[6]) - want["lufs"]) < 0.051, f"{cells}"
    assert abs(float(cells[11]) - want["bandwidth_hz"]) < 0.51, f"{cells}"
    assert f"{other['sha12']}: flat tops:" in out, out
    assert f"{want['sha12']}:" not in out, "a clean take was warned about"
    # errors name the file (it has no sha12), never its directory
    assert err.strip() == "loam.mic: missing.wav: No such file or directory"
    # the control: --names is the one way a name reaches stdout
    code, out, err = named
    assert code == 0 and err == "", f"{code} {err}"
    rows = out.splitlines()
    assert rows[0].split()[0] == "file", rows[0]
    assert rows[1].startswith(f"{MARK} a.wav  48000   1  pcm_s16le"), rows[1]
    assert "b.wav: flat tops:" in out and want["sha12"] not in out, out
    assert _no_path(out, d), out


def test_cli_info_json_is_strict_and_complete():
    sr = 48000
    x = np.asarray(_take(sr))
    with tempfile.TemporaryDirectory() as d:
        a, b = Path(d) / f"{MARK}.wav", Path(d) / "sub" / "b.wav"
        files.write(a, x, sr)
        files.write(b, np.zeros(4800), sr)      # silent, and under 400 ms
        code, out, err = _run("info", "--json", "--mono-as", "single", a,
                "sub/b.wav", cwd=d)
        named = _run("info", "--json", "--names", a, "sub/b.wav", cwd=d)
        want = rulers.info(a, mono_as="single")
        assert code == 0 and err == "", f"{code} {err}"
        assert _no_path(out, d) and "sub" not in out, out
    assert "NaN" not in out and "Infinity" not in out, out
    assert MARK not in out and "b.wav" not in out, out
    got = json.loads(out)
    assert set(got[0]) == set(want), f"{set(got[0]) ^ set(want)}"
    assert got[0]["sha12"] == want["sha12"] != got[1]["sha12"]
    for k in (KEYS - {"spur_hz"}) | {"sha12", "codec", "bits", "lossy",
            "frames"}:
        assert _same(got[0][k], want[k]), f"{k}: {got[0][k]} {want[k]}"
    assert got[0]["spur_hz"] is None, f"{got[0]['spur_hz']}"
    assert got[1]["lufs"] is None and got[1]["peak_db"] is None
    assert got[1]["clipped_runs"] == 0 and got[1]["warnings"] == []
    code, out, err = named
    got = json.loads(out)
    assert [g["file"] for g in got] == [f"{MARK}.wav", "b.wav"]
    assert set(got[0]) == set(want) | {"file"}


def test_cli_level_reaches_the_target_or_says_it_did_not():
    sr = 48000
    x = np.asarray(_take(sr))
    with tempfile.TemporaryDirectory() as d:
        src = Path(d) / f"{MARK}.wav"
        files.write(src, x, sr, bits=24)
        back = files.read(src)[0]
        before = loud.integrated(back, sr)
        peak = loud.true_peak_db(x, sr)
        # within the ceiling: one gain, the source's depth kept
        code, out, err = _run("level", src, "--to", before + 3.0, "--out",
                Path(d) / "a" / "out.wav", "--json")
        assert code == 0 and err == "", f"{code} {err}"
        rep = json.loads(out)
        y, rate = files.read(Path(d) / "a" / "out.wav")
        assert files.probe(Path(d) / "a" / "out.wav")["bits"] == 24
        assert rate == sr and len(y) == len(x)
        assert abs(loud.integrated(y, sr) - (before + 3.0)) < 0.05
        # the two takes by their samples; no name unless asked
        assert "file" not in rep and "out" not in rep, f"{set(rep)}"
        assert rep["source"] == files.sha12(back), f"{rep['source']}"
        assert rep["sha12"] == files.sha12(y), f"{rep['sha12']}"
        assert abs(rep["gain_db"] - 3.0) < 1e-6 and rep["bits"] == 24
        assert rep["reduction_db"] == 0.0, f"{rep['reduction_db']}"
        assert _no_path(out, d) and MARK not in out, out
        # past the ceiling: the gain stops at it, the file is written,
        # and the exit status says the target was missed
        far = before + (-1.0 - peak) + 6.0
        code, out, err = _run("level", src, "--to", far, "--peak", "-1",
                "--out", Path(d) / "short.wav", "--bits", "16")
        assert code == 3, f"{code} {out} {err}"
        assert "short of the target" in err and _no_path(out + err, d), err
        assert "the peak ceiling held the gain back" in err, err
        assert "--limit may bring it closer" in err, err
        y, _ = files.read(Path(d) / "short.wav")
        assert abs(loud.true_peak_db(y, sr) + 1.0) < 0.05
        assert abs(loud.integrated(y, sr) - (far - 6.0)) < 0.1
        assert files.probe(Path(d) / "short.wav")["bits"] == 16
        assert f"{files.sha12(back)} -> {files.sha12(y)}" in out, out
        assert "gain" in out and MARK not in out, out
        assert "limiter" not in out, out
        # with --limit the limiter makes up the difference
        far = before + (-1.0 - peak) + 2.0
        code, out, err = _run("level", src, "--to", far, "--limit",
                "--mode", "integrated", "--out", Path(d) / "lim.wav",
                "--names")
        assert code == 0, f"{code} {err}"
        y, _ = files.read(Path(d) / "lim.wav")
        assert loud.true_peak_db(y, sr) <= -1.0 + 0.05
        assert abs(loud.integrated(y, sr) - far) < 0.2
        assert f"{MARK}.wav -> lim.wav" in out and "limiter" in out, out
        assert _no_path(out, d), out
        # a target the limiter cannot reach either: the message must
        # not send the reader to the flag that is already there
        code, out, err = _run("level", src, "--to", before + 40.0, "--limit",
                "--out", Path(d) / "far.wav", "--json")
        rep = json.loads(out)
        assert code == 3 and rep["shortfall"] > 20.0, f"{code} {rep}"
        assert "the limiter could not make up the difference" in err, err
        assert "--limit" not in err and "peak ceiling" not in err, err
        y, _ = files.read(Path(d) / "far.wav")
        assert loud.true_peak_db(y, sr) <= -1.0 + 0.05


def _hushed(sr: int = 48000) -> np.ndarray:
    """A quiet take whose pauses lie just under the absolute gate: a
    burst, a longer one 13 dB down, then a second of room at -78 dBFS
    (about -71 LUFS as a mono file is played). Any gain over a
    decibel carries the room across -70 LUFS."""
    x = np.zeros(2 * sr)
    one = np.asarray(_band(sr, 60.0, sr, secs=0.25, seed=1))
    two = np.asarray(_band(sr, 60.0, sr, secs=0.5, seed=2))
    x[4800:4800 + len(one)] = one
    x[24000:24000 + len(two)] = 10 ** (-13 / 20) * two
    return 0.03 * x + np.asarray(_white(sr, 2.0, 0, -78.0))


def test_cli_level_says_what_held_it_when_it_was_not_the_peak():
    """A take levelled up across the -70 LUFS gate is met by a gain
    larger than target - measured, with the ceiling nowhere near; and
    when a target is missed without the ceiling in the way, the
    message does not blame the ceiling or offer --limit."""
    sr = 48000
    x = _hushed(sr)
    with tempfile.TemporaryDirectory() as d:
        src = Path(d) / "hush.wav"
        files.write(src, x, sr, bits=24)
        back = files.read(src)[0]
        before = loud.integrated(back, sr)
        # negative control: the one gain target - measured reads 0.4
        # under, four times what the command line calls a miss
        plain = loud.integrated(files.gain_db(back, -26.0 - before), sr)
        assert -26.0 - plain > 0.3, f"{plain}"                     # 0.43
        for extra in ((), ("--limit",)):
            code, out, err = _run("level", src, "--to", "-26", "--out",
                    Path(d) / "up.wav", "--force", "--json", *extra)
            assert code == 0 and err == "", f"{extra}: {code} {err}"
            rep = json.loads(out)
            assert abs(rep["shortfall"]) < 0.05, f"{rep}"
            assert not rep["limited_by_peak"] and rep["peak_db"] < -6.0
            assert rep["gain_db"] > -26.0 - before + 0.3, f"{rep}"
            y, _ = files.read(Path(d) / "up.wav")
            assert abs(loud.integrated(y, sr) + 26.0) < 0.05
        # a target under the gate has no reading to reach. The ceiling
        # is 50 dB away: neither message about it may be printed
        for extra in ((), ("--limit",)):
            code, out, err = _run("level", src, "--to", "-80", "--out",
                    Path(d) / "down.wav", "--force", *extra)
            assert code == 3, f"{extra}: {code} {out} {err}"
            assert "the reading did not follow the gain" in err, err
            assert "-70 LUFS gate" in err, err
            assert "peak ceiling" not in err and "limiter" not in err, err
            assert "--limit" not in err and _no_path(out + err, d), err
        # the control: the same command on a ruler with no gate lands
        code, out, err = _run("level", src, "--to", "-80", "--mode",
                "short", "--out", Path(d) / "down.wav", "--force")
        assert code == 0 and err == "", f"{code} {err}"


def test_cli_level_keeps_the_sources_depth():
    """16-bit in, 16-bit out; float in, float out; anything the writer
    has no depth for, 24."""
    sr = 48000
    x = np.asarray(_take(sr))[:sr // 2]
    q = np.clip(np.rint(x * 32768.0), -32768, 32767).astype(">i2")
    head = struct.pack(">HHIIHH", 1, 1, sr, sr * 2, 2, 16)
    rifx = (b"RIFX" + struct.pack(">I", 36 + q.nbytes) + b"WAVEfmt "
            + struct.pack(">I", 16) + head + b"data"
            + struct.pack(">I", q.nbytes) + q.tobytes())
    with tempfile.TemporaryDirectory() as d:
        for name, bits, codec in (("a16", 16, "pcm_s16le"),
                ("a24", 24, "pcm_s24le"), ("a32", 32, "pcm_f32le")):
            src = Path(d) / f"{name}.wav"
            files.write(src, x, sr, bits=bits)
            assert files.probe(src)["codec"] == codec
            code, out, err = _run("level", src, "--to", "-30", "--out",
                    Path(d) / f"{name} out.wav", "--json")
            assert code == 0, f"{name}: {code} {err}"
            got = files.probe(Path(d) / f"{name} out.wav")
            assert (got["bits"], got["codec"]) == (bits, codec), \
                f"{name}: {got}"
            assert json.loads(out)["bits"] == bits
        # a big-endian 16-bit file is 16-bit all the same
        src = Path(d) / "be.wav"
        src.write_bytes(rifx)
        assert files.probe(src)["codec"] == "pcm_s16be"
        code, out, err = _run("level", src, "--to", "-30", "--out",
                Path(d) / "be out.wav")
        assert code == 0, f"{code} {err}"
        assert files.probe(Path(d) / "be out.wav")["bits"] == 16
        # 8-bit has no writer: 24 holds it
        raw = np.clip(np.rint(x * 128.0) + 128, 0, 255).astype(np.uint8)
        src = Path(d) / "u8.wav"
        src.write_bytes(b"RIFF" + struct.pack("<I", 36 + raw.nbytes)
                + b"WAVEfmt " + struct.pack("<IHHIIHH", 16, 1, 1, sr, sr, 1,
                8) + b"data" + struct.pack("<I", raw.nbytes) + raw.tobytes())
        code, out, err = _run("level", src, "--to", "-30", "--out",
                Path(d) / "u8 out.wav")
        assert code == 0, f"{code} {err}"
        assert files.probe(Path(d) / "u8 out.wav")["bits"] == 24


def test_cli_level_never_writes_over_a_take():
    sr = 48000
    x = np.asarray(_take(sr))[:sr]
    with tempfile.TemporaryDirectory() as d:
        src, other = Path(d) / "in.wav", Path(d) / "other.wav"
        files.write(src, x, sr)
        files.write(other, 0.5 * x, sr)
        was, kept = src.read_bytes(), other.read_bytes()
        os.symlink(src, Path(d) / "alias.wav")
        # its own source, by the same path, another spelling of it, a
        # link to it; --force does not change that
        for out_arg, more in ((src, ()), (Path(d) / "sub" / ".." / "in.wav",
                ()), (Path(d) / "alias.wav", ()), (src, ("--force",))):
            (Path(d) / "sub").mkdir(exist_ok=True)
            code, out, err = _run("level", src, "--to", "-30", "--out",
                    out_arg, *more)
            assert code == 1 and out == "", f"{out_arg}: {code} {out}"
            assert "is the source itself" in err, err
            assert _no_path(err, d), err
            assert src.read_bytes() == was, f"{out_arg}: the take is gone"
        # another file that exists: only with --force
        code, out, err = _run("level", src, "--to", "-30", "--out", other)
        assert code == 1 and "exists: pass --force" in err, f"{code} {err}"
        assert err.startswith("loam.mic: other.wav: "), err
        assert other.read_bytes() == kept, "written over without --force"
        code, out, err = _run("level", src, "--to", "-30", "--out", other,
                "--force")
        assert code == 0 and err == "", f"{code} {err}"
        assert other.read_bytes() != kept and src.read_bytes() == was
        y, _ = files.read(other)
        assert abs(loud.integrated(y, sr) + 30.0) < 0.05


def test_cli_level_modes_and_refusals():
    sr = 48000
    x = np.asarray(_take(sr))
    with tempfile.TemporaryDirectory() as d:
        src = Path(d) / "in.wav"
        files.write(src, x, sr)
        want = loud.small_speaker_loud(files.read(src)[0], sr, "phone_line")
        code, out, err = _run("level", src, "--to", want - 2.0, "--mode",
                "speaker", "--profile", "phone_line", "--out",
                Path(d) / "sp.wav", "--json")
        assert code == 0, f"{code} {err}"
        y, _ = files.read(Path(d) / "sp.wav")
        got = loud.small_speaker_loud(y, sr, "phone_line")
        assert abs(got - (want - 2.0)) < 0.05, f"{got} {want}"
        assert json.loads(out)["mode"] == "speaker"
        # the active ruler: the level of the sound, its silence left out
        code, out, err = _run("level", src, "--to", "-24", "--mode",
                "active", "--out", Path(d) / "ac.wav", "--json")
        assert code == 0, f"{code} {err}"
        y, _ = files.read(Path(d) / "ac.wav")
        assert abs(loud.active_loud(y, sr) + 24.0) < 0.05, f"{out}"
        assert json.loads(out)["mode"] == "active"
        # a mono take is one speaker or two: the same target is reached
        # with gains 3.01 dB apart, and each file reads right its way
        gains = {}
        for how in ("dual", "single"):
            code, out, err = _run("level", src, "--to", "-30", "--mono-as",
                    how, "--out", Path(d) / f"{how}.wav", "--json")
            assert code == 0, f"{how}: {code} {err}"
            gains[how] = json.loads(out)["gain_db"]
            y, _ = files.read(Path(d) / f"{how}.wav")
            got = loud.integrated(y, sr, mono_as=how)
            assert abs(got + 30.0) < 0.05, f"{how}: {got}"
        assert abs(gains["single"] - gains["dual"] - 3.0103) < 1e-3, \
            f"{gains}"
        # the command line itself: usage errors are status 2
        for bad in (("level", src, "--out", Path(d) / "x.wav"), ("info",)):
            code, out, err = _run(*bad)
            assert code == 2 and "usage:" in err, f"{bad}: {code}"
        assert not (Path(d) / "x.wav").exists()
        # a file that is not audio: status 1, named by its last part
        junk = Path(d) / "junk.wav"
        junk.write_bytes(b"RIFF\x04\x00\x00\x00WAVE")
        code, out, err = _run("info", junk)
        assert code == 1 and err.startswith("loam.mic: junk.wav: "), err
        assert _no_path(err, d), err


def test_cli_level_refuses_a_path_inside_the_tree():
    """Run against a stand-in tree (a copy of the package in a
    temporary directory), so that a broken guard would write there and
    not into this repository."""
    sr = 48000
    with tempfile.TemporaryDirectory() as d:
        tree = Path(d) / "tree"
        shutil.copytree(ROOT / "loam", tree / "loam",
                ignore=shutil.ignore_patterns("__pycache__"))
        src = Path(d) / "in.wav"
        files.write(src, np.asarray(_take(sr))[:sr], sr)
        inside = tree / "tools" / f"{MARK}.wav"
        code, out, err = _run("level", src, "--to", "-20", "--out", inside,
                root=tree)
        assert code == 1 and out == "", f"{code} {out}"
        assert err.startswith(f"loam.mic: {MARK}.wav: inside the work tree")
        assert _no_path(err, d) and not inside.exists(), err
        assert not inside.parent.exists(), "a directory was made first"
        # the control: the tree's render/ is open, from the same command
        code, out, err = _run("level", src, "--to", "-20", "--out",
                tree / "render" / "ok.wav", root=tree)
        assert code == 0 and (tree / "render" / "ok.wav").exists(), err


def test_cli_goes_on_after_a_file_it_cannot_take():
    """One bad file costs its own row and the exit status, never the
    others: a header that states an absurd rate, a read that runs out
    of memory."""
    from loam.mic import __main__ as cli
    sr = 48000
    x = np.asarray(_take(sr))[:sr]
    with tempfile.TemporaryDirectory() as d:
        good, bad = Path(d) / "good.wav", Path(d) / "bad.wav"
        files.write(good, x, sr)
        blob = bytearray(good.read_bytes())
        blob[24:28] = struct.pack("<I", 4_000_000_000)      # the rate
        bad.write_bytes(bytes(blob))
        code, out, err = _run("info", bad, good, "--json")
        assert code == 1, f"{code} {err}"
        assert "Traceback" not in err, err
        assert err.startswith("loam.mic: bad.wav: the file states a sample "
                "rate of 4000000000"), err
        got = json.loads(out)
        assert len(got) == 1 and got[0]["sha12"] == files.sha12(
                files.read(good)[0]), out
        code, out, err = _run("level", bad, "--to", "-20", "--out",
                Path(d) / "o.wav")
        assert code == 1 and "Traceback" not in err, f"{code} {err}"
        assert not (Path(d) / "o.wav").exists()
        # out of memory in the middle of a batch, in this process
        real = rulers.info

        def info(path, mono_as="dual"):
            if Path(path).name == "bad.wav":
                raise MemoryError
            return real(path, mono_as)

        so, se = io.StringIO(), io.StringIO()
        rulers.info = info
        try:
            with contextlib.redirect_stdout(so), contextlib.redirect_stderr(se):
                code = cli.main(["info", str(bad), str(good)])
        finally:
            rulers.info = real
        assert code == 1, f"{code}"
        assert se.getvalue().strip() == ("loam.mic: bad.wav: not enough "
                "memory to read or measure this file"), se.getvalue()
        assert len(so.getvalue().splitlines()) == 3, so.getvalue()


def test_cli_reports_an_error_whatever_the_file_is_called():
    """The code that words an error must not raise one. A name that
    begins with a tilde is not a user's home, a chain of symlinks
    that never ends has no resolved form, and a name that is not
    UTF-8 cannot be printed as it stands: each costs its own row, as
    any bad file does, and the rest are still read."""
    from loam.mic import __main__ as cli
    sr = 48000
    x = np.asarray(_take(sr))[:sr]
    with tempfile.TemporaryDirectory() as d:
        files.write(Path(d) / "good.wav", x, sr)
        files.write(Path(d) / "~good.wav", x, sr)
        want = files.sha12(files.read(Path(d) / "good.wav")[0])
        (Path(d) / "~bad.wav").write_bytes(b"RIFF\x04\x00\x00\x00WAVE")
        os.symlink("loopB", Path(d) / "loopA")
        os.symlink("loopA", Path(d) / "loopB")
        for bad, said in (("~bad.wav", "WAVE file without"),
                ("./~bad.wav", "WAVE file without"),
                ("loopA", "Too many levels of symbolic links")):
            for order in ((bad, "good.wav"), ("good.wav", bad)):
                code, out, err = _run("info", *order, cwd=d)
                assert "Traceback" not in err, f"{order}: {err}"
                assert code == 1, f"{order}: {code} {err}"
                assert err.startswith(f"loam.mic: {Path(bad).name}: {said}"), \
                    err
                assert want in out and _no_path(out + err, d), f"{out} {err}"
        # a readable file of such a name is just a file
        code, out, err = _run("info", "~good.wav", "--names", cwd=d)
        assert code == 0 and "~good.wav" in out, f"{code} {out} {err}"
        # ... and so is an output of such a name: it is written here,
        # not looked up as somebody's home directory
        code, out, err = _run("level", "good.wav", "--to", "-30", "--out",
                "~out.wav", cwd=d)
        assert code == 0 and (Path(d) / "~out.wav").is_file(), f"{code} {err}"
        (Path(d) / "out").mkdir()
        os.symlink("b", Path(d) / "out" / "a")
        os.symlink("a", Path(d) / "out" / "b")
        code, out, err = _run("level", "good.wav", "--to", "-30", "--out",
                "out/a/x.wav", cwd=d)
        assert code == 1 and "Traceback" not in err, f"{code} {err}"
        assert err.strip() == ("loam.mic: x.wav: Too many levels of "
                "symbolic links"), err
        # the spellings a message is searched for never raise
        for arg in ("~bad.wav", "loopA", "out/a/x.wav", "~"):
            old = os.getcwd()
            os.chdir(d)
            try:
                got = cli._why(ValueError(f"cannot read {arg}"), arg)
            finally:
                os.chdir(old)
            assert got == f"cannot read {Path(arg).name}", got
        # a name that is not UTF-8 (where the file system allows one)
        odd = os.fsencode(d) + b"/g\xe9.wav"
        try:
            shutil.copyfile(Path(d) / "good.wav", odd)
        except OSError:
            return
        for extra in ((), ("--json",)):
            code, out, err = _run("info", os.fsdecode(odd), "--names", *extra)
            assert code == 0 and "Traceback" not in err, f"{code} {err}"
            name = (json.loads(out)[0]["file"] if extra
                    else out.splitlines()[1].split()[0])
            assert name == "g\ufffd.wav", out
        assert cli._label(os.fsdecode(odd)) == "g\ufffd.wav"


def test_cli_errors_carry_no_directory():
    """Two lines of defence. files._run scrubs what ffmpeg says about a
    file it cannot read; the command line scrubs whatever message
    reaches it."""
    from loam.mic import __main__ as cli
    with tempfile.TemporaryDirectory() as d:
        sub = Path(d) / f"{MARK} dir"
        sub.mkdir()
        junk = sub / "take.m4a"
        junk.write_bytes(bytes(range(256)) * 64)
        # the second line, on its own: a message that spells the path
        # in each of the ways a path gets spelled
        for text in (f"cannot read {junk}", f"file:{junk}: bad data",
                f"{junk.resolve()}: no such stream"):
            got = cli._why(ValueError(text), str(junk))
            assert MARK not in got and d not in got, got
            assert "take.m4a" in got, got
        exe = _ffmpeg()
        # negative control: ffmpeg's own words do name the directory
        raw = subprocess.run([exe, "-hide_banner", "-nostdin", "-i",
                str(junk)], capture_output=True, text=True, check=False)
        assert MARK in raw.stderr, raw.stderr
        code, out, err = _run("info", junk)
        assert code == 1 and out == "", f"{code} {out}"
        assert err.startswith("loam.mic: take.m4a: "), err
        assert MARK not in err and _no_path(err, d), err
        # a directory whose name is not UTF-8 (where the file system
        # allows one): ffmpeg prints its bytes as they are, and a
        # message decoded before it is searched no longer holds them
        odd = os.fsencode(sub) + b"/caf\xe9_dir"
        try:
            os.mkdir(odd)
        except OSError:
            return
        (Path(os.fsdecode(odd)) / "plain.mp3").write_bytes(
                bytes(range(256)) * 20)
        code, out, err = _run("info", os.fsdecode(odd) + "/plain.mp3")
        assert code == 1 and out == "", f"{code} {out}"
        assert err.startswith("loam.mic: plain.mp3: "), err
        assert MARK not in err and "_dir" not in err, err
        assert _no_path(err, d), err


# ---------------------------------------------------------------- runner

def _main() -> int:
    fails = skips = 0
    tests = [(k, v) for k, v in globals().items()
            if k.startswith("test_") and callable(v)]
    for name, fn in tests:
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
    print(f"{len(tests) - fails - skips} ok, {skips} skipped, {fails} failed")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(_main())
