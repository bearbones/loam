"""loam.mic.loud keeps its promises. python3 tools/test_mic_loud.py

Every ruler has a known answer (the standard's own table and test
signals, a closed form, or a second implementation written out in
plain loops), a negative control it must fail (an ungated mean, a
sample peak, a meter on a 100 ms grid, a hard clip), and where it is
a transform an identity control. Signals are synthetic. The EBU
Tech 3341 gating cases are the standard's own lengths and the
absolute-gate case is 26 s (four and a half minutes of signal in
all, through two biquads); everything else is at most six seconds.
Tests that need the ffmpeg binary skip with the reason
when it is absent; nothing is written outside a temporary directory.
Run as a script, each PASS is followed by what was measured beside
its target.
"""
import ast
import re
import subprocess
import sys
import tempfile
import traceback
import unittest
from functools import lru_cache
from pathlib import Path

import numpy as np
from scipy.signal import butter, lfilter, sosfilt, sosfreqz
from scipy.signal import resample as fft_resample

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from loam.mic import MissingBackend, files, loud

# BS.1770-4 table 1 and 2, typed here so the control does not read
# the constants it is checking
TABLE_48K = ((1.53512485958697, -2.69169618940638, 1.19839281085285,
        1.0, -1.69065929318241, 0.73248077421585),
        (1.0, -2.0, 1.0, 1.0, -1.99004745483398, 0.99007225036621))
ALLOWED = {"numpy", "scipy", "functools"}       # what loud.py may import
NOTES = []


def _note(what: str, measured, target) -> None:
    """Remember a measured value beside its target for the runner."""
    NOTES.append(f"{what}: {measured} (target {target})")


# ------------------------------------------------------------- fixtures

def _edges(x: np.ndarray, sr: int, s: float = 0.02) -> np.ndarray:
    """Raised-cosine ends, so a tone has no edge of its own to ring."""
    k = int(s * sr)
    r = 0.5 - 0.5 * np.cos(np.pi * np.arange(k) / k)
    y = x.copy()
    y[:k] *= r
    y[-k:] *= r[::-1]
    return y


@lru_cache(maxsize=64)
def _tone(hz: float, sr: int = 48000, secs: float = 2.0,
        peak_db: float = -23.0):
    x = 10.0 ** (peak_db / 20.0) * np.sin(
            2 * np.pi * hz * np.arange(int(sr * secs)) / sr)
    x.setflags(write=False)
    return x


@lru_cache(maxsize=16)
def _pink(sr: int = 48000, secs: float = 6.0, seed: int = 0):
    """Pink noise at 0.05 RMS: white noise shaped 1/sqrt(f)."""
    n = int(sr * secs)
    spec = np.fft.rfft(np.random.default_rng(seed).standard_normal(n))
    f = np.fft.rfftfreq(n, 1.0 / sr)
    spec[1:] /= np.sqrt(f[1:])
    spec[0] = 0.0
    x = np.fft.irfft(spec, n)
    x *= 0.05 / np.sqrt(np.mean(x * x))
    x.setflags(write=False)
    return x


@lru_cache(maxsize=16)
def _talk(sr: int = 48000, secs: float = 6.0, seed: int = 3):
    """Something shaped like speech: a gliding harmonic source through
    three resonances, cut into syllables of 90 to 260 ms with short
    gaps and a longer pause now and then, plus hiss in some gaps. It
    has the pauses and the level steps that make the gates work."""
    rng = np.random.default_rng(seed)
    n = int(sr * secs)
    t = np.arange(n) / sr
    env, hiss, pos = np.zeros(n), np.zeros(n), 0.15
    while pos < secs - 0.4:
        d = rng.uniform(0.09, 0.26)
        a, b = int(pos * sr), int((pos + d) * sr)
        env[a:b] = np.sqrt(np.hanning(b - a)) * rng.uniform(0.3, 1.0)
        gap = rng.uniform(0.35, 0.7) if rng.random() < 0.2 else rng.uniform(
                0.03, 0.12)
        if rng.random() < 0.4:
            c = min(n, b + int(0.05 * sr))
            hiss[b:c] = np.hanning(c - b) * 0.25
        pos += d + gap
    f0 = 120.0 * 2.0 ** (0.25 * np.sin(2 * np.pi * 0.4 * t)
            + 0.03 * np.sin(2 * np.pi * 5.0 * t))
    ph = 2 * np.pi * np.cumsum(f0) / sr
    src = np.zeros(n)
    for h in range(1, 41):          # 40 harmonics: to 6.7 kHz at most
        if h * 168.0 < 0.45 * sr:
            src += np.sin(h * ph) / h
    voice = np.zeros(n)
    for hz, g in ((600.0, 1.0), (1400.0, 0.5), (2600.0, 0.25)):
        sos = butter(1, [hz / 1.15, hz * 1.15], "band", fs=sr, output="sos")
        voice += g * sosfilt(sos, src)
    # hiss from 3.5 to 8 kHz: like a recording, nothing up at Nyquist
    sos = butter(4, [3500.0, min(8000.0, 0.36 * sr)], "band", fs=sr,
            output="sos")
    x = env * voice + hiss * sosfilt(sos, rng.standard_normal(n))
    x *= 0.08 / np.sqrt(np.mean(x * x))
    x.setflags(write=False)
    return x


def _burst(dur_s: float, sr: int = 48000, hz: float = 1000.0,
        amp: float = 0.25, lead_s: float = 0.0, tail_s: float = 0.0):
    """A tone burst with 1 ms raised-cosine edges, in silence."""
    n = int(round(dur_s * sr))
    x = amp * np.sin(2 * np.pi * hz * np.arange(n) / sr)
    x = _edges(x, sr, 0.001)
    return np.concatenate([np.zeros(int(round(lead_s * sr))), x,
            np.zeros(int(round(tail_s * sr)))])


def _steps(levels_secs, sr: int = 48000) -> np.ndarray:
    """A 1 kHz tone stepping through (peak dBFS, seconds) in turn."""
    n = [int(round(s * sr)) for _, s in levels_secs]
    amp = np.concatenate([np.full(k, 10.0 ** (db / 20.0))
            for (db, _), k in zip(levels_secs, n, strict=True)])
    return amp * np.sin(2 * np.pi * 1000.0 * np.arange(len(amp)) / sr)


def _k_power_ref(x: np.ndarray, weight: float) -> np.ndarray:
    """K-weighted power at 48 kHz from the printed table, one stage
    at a time: the second implementation the gating control uses."""
    y = x
    for b0, b1, b2, a0, a1, a2 in TABLE_48K:
        y = lfilter([b0, b1, b2], [a0, a1, a2], y)
    return weight * y * y


def _integrated_ref(p: np.ndarray, sr: int = 48000, gated: bool = True):
    """BS.1770-4 integrated loudness written as the standard words
    it, one block at a time. gated=False is the plain mean of all
    blocks: the negative control."""
    block, hop = int(0.4 * sr), int(0.1 * sr)
    z = np.array([p[i:i + block].mean()
            for i in range(0, len(p) - block + 1, hop)])
    if not gated:
        return -0.691 + 10 * np.log10(z.mean())
    lj = -0.691 + 10 * np.log10(np.maximum(z, 1e-300))
    z1 = z[lj > -70.0]
    gate = -0.691 + 10 * np.log10(z1.mean()) - 10.0
    return -0.691 + 10 * np.log10(z[(lj > -70.0) & (lj > gate)].mean())


def _ffmpeg() -> str:
    try:
        return files.need("ffmpeg")
    except MissingBackend as e:
        raise unittest.SkipTest(str(e)) from e


def _ebur128(exe: str, x: np.ndarray, sr: int, d: str) -> tuple:
    """(integrated LUFS to 0.001, true peak dBFS to 0.1) as ffmpeg's
    ebur128 filter reads a float WAV of x."""
    path = Path(d) / f"in{sr}.wav"
    files.write(path, x, sr, bits=32)
    r = subprocess.run([exe, "-nostdin", "-hide_banner", "-i", str(path),
            "-af", "ebur128=peak=true:metadata=1,"
            "ametadata=mode=print:file=-", "-f", "null", "-"],
            capture_output=True, check=True)
    lufs = re.findall(r"lavfi\.r128\.I=(-?[\d.]+)", r.stdout.decode())
    peak = re.findall(r"Peak:\s+(-?[\d.]+) dBFS", r.stderr.decode())
    return float(lufs[-1]), float(peak[-1])


def _k_gain_db(sos: np.ndarray, sr: int, f: np.ndarray) -> np.ndarray:
    _, h = sosfreqz(sos, worN=2 * np.pi * f / sr)
    return 20 * np.log10(np.abs(h))


# ---------------------------------------------------------- K-weighting

def test_k_table_comes_back_at_48k():
    """Known answer: the standard prints the 48 kHz coefficients."""
    dev = float(np.abs(loud.k_sos(48000) - np.array(TABLE_48K)).max())
    _note("48 kHz coefficients vs BS.1770 table", f"{dev:.1e}", "< 1e-6")
    assert dev < 1e-6, f"{dev}"
    assert np.array_equal(np.array(loud.K_TABLE_48K), np.array(TABLE_48K))
    # negative: the ruler tells a 44.1 kHz design from the table
    off = float(np.abs(loud.k_sos(44100) - np.array(TABLE_48K)).max())
    assert off > 1e-3, f"{off}"
    # the returned array is the caller's to change
    a = loud.k_sos(48000)
    a[0, 0] = 0.0
    assert abs(loud.k_sos(48000)[0, 0] - TABLE_48K[0][0]) < 1e-12


def test_k_curve_holds_across_rates():
    """The design at another rate against the 48 kHz response, 20 Hz
    to the lower of 20 kHz and 0.45 sr. Gates sit between the largest
    departure measured at a rate that is designed natively (0.031 dB
    at 22.05 kHz) and the smallest that is refused (0.066 dB at
    16 kHz, which is why k_weight resamples there)."""
    ref = np.array(TABLE_48K)
    seen = {}
    for sr in (96000, 44100, 32000, 24000, 22050, 16000):
        f = np.geomspace(20.0, min(20000.0, 0.45 * sr), 2000)
        d = _k_gain_db(loud.k_sos(sr), sr, f) - _k_gain_db(ref, 48000, f)
        seen[sr] = float(np.abs(d).max())
    _note("K response departure from 48 kHz, dB",
            {k: round(v, 4) for k, v in seen.items()}, "< 0.045 from 22.05k up")
    for sr in (96000, 44100, 32000, 24000, 22050):
        assert seen[sr] < 0.045, f"{sr}: {seen[sr]}"
    assert seen[44100] < 0.003, f"{seen[44100]}"
    assert seen[16000] > 0.045, f"{seen[16000]}"
    # negative: the literal (1, -2, 1) high-pass numerator at 24 kHz
    plain = loud.k_sos(24000)
    plain[1, :3] = (1.0, -2.0, 1.0)
    f = np.geomspace(20.0, 10800.0, 2000)
    d = _k_gain_db(plain, 24000, f) - _k_gain_db(ref, 48000, f)
    _note("literal-numerator design at 24 kHz, dB",
            round(float(np.abs(d).max()), 4), "> 0.045 (fails)")
    assert np.abs(d).max() > 0.045, f"{np.abs(d).max()}"


def test_k_weight_resamples_below_22k():
    x = _tone(997.0, 16000, 1.0)
    y, rate = loud.k_weight(x, 16000)
    assert rate == 48000 and len(y) == 48000, f"{rate} {len(y)}"
    y, rate = loud.k_weight(_tone(997.0, 22050, 1.0), 22050)
    assert rate == 22050 and len(y) == 22050, f"{rate} {len(y)}"
    two = np.stack([x, 0.5 * x], 1)
    y, rate = loud.k_weight(two, 16000)
    assert y.shape == (48000, 2), f"{y.shape}"
    # 997 Hz reads the same at every rate, resampled or designed
    seen = {sr: loud.integrated(_tone(997.0, sr), sr, "single")
            for sr in (8000, 11025, 16000, 22050, 32000, 44100, 48000, 96000)}
    _note("997 Hz at -23 dBFS, mono single, by rate",
            {k: round(v, 3) for k, v in seen.items()}, "-26.01 +/- 0.03")
    for sr, v in seen.items():
        assert abs(v + 26.01) < 0.03, f"{sr}: {v}"


def test_low_rates_count_their_whole_band():
    """A tone at 997 Hz cannot tell one way up from another; noise
    that fills the band can. White noise at 8, 11.025 and 16 kHz must
    read what its exact band-limited copy at six, five and three
    times the rate reads (FFT interpolation: nothing lost, nothing
    added). Negative control: going up through files.resample, whose
    transition band lies under Nyquist, reads 0.3 LU low."""
    seen = {}
    for sr, up in ((8000, 6), (11025, 5), (16000, 3)):
        x = 0.1 * np.random.default_rng(sr).standard_normal(4 * sr)
        x = _edges(x, sr, 0.05)
        ref = loud.integrated(fft_resample(x, up * len(x)), up * sr)
        got = loud.integrated(x, sr)
        y, rate = loud.k_weight(x, sr)
        assert rate == up * sr and len(y) == up * len(x), f"{sr}: {rate}"
        low = loud.integrated(files.resample(x, sr, 48000), 48000)
        seen[sr] = f"{got - ref:+.3f} ({low - ref:+.3f})"
        assert abs(got - ref) < 0.1, f"{sr}: {got} against {ref}"
        assert got - ref < -0.02, f"{sr}: the register moved: {got - ref}"
        assert low - ref < -0.25, f"{sr}: {low} against {ref}"
    _note("white noise re its band-limited copy, by rate (and through "
            "files.resample)", seen, "within 0.1 LU (0.3 LU low)")


# ------------------------------------------------------------ integrated

def test_sine_997_reads_its_level():
    """Known answer: 997 Hz peaking at -23 dBFS is -26.0 LUFS in one
    channel and -23.0 in two."""
    x = _tone(997.0, 48000, 3.0)
    single = loud.integrated(x, 48000, "single")
    dual = loud.integrated(x, 48000)
    stereo = loud.integrated(np.stack([x, x], 1), 48000)
    _note("997 Hz -23 dBFS: single, dual, stereo",
            f"{single:.4f}, {dual:.4f}, {stereo:.4f}",
            "-26.0, -23.0, -23.0 +/- 0.1")
    assert abs(single + 26.0) < 0.1, f"{single}"
    assert abs(stereo + 23.0) < 0.1, f"{stereo}"
    assert dual == stereo, f"{dual} {stereo}"
    assert abs(dual - single - 3.0103) < 1e-6, f"{dual - single}"
    # one live channel of a stereo pair is the mono "single" reading
    left = loud.integrated(np.stack([x, 0 * x], 1), 48000)
    assert abs(left - single) < 1e-9, f"{left}"
    # negative: a stereo file folded to mono and read as one channel
    # is 3 LU under the stereo answer
    fold = loud.integrated(files.to_mono(np.stack([x, x], 1)), 48000,
            "single")
    assert abs(fold + 23.0) > 2.9, f"{fold}"


def test_tones_follow_the_k_curve():
    """100 Hz and 10 kHz read -1.13 and +4.04 dB against their own
    mean-square level, which is the K curve (997 Hz sits at +0.691
    and the offset takes it off); against the 997 Hz reading that is
    -1.82 and +3.35."""
    for sr in (48000, 44100):
        base = loud.integrated(_tone(997.0, sr), sr, "single")
        level = -23.0 - 3.0103      # mean square of the sine, dB
        out = {}
        for hz in (100.0, 10000.0):
            r = loud.integrated(_tone(hz, sr), sr, "single")
            out[hz] = (r + 0.691 - level, r - base)
        _note(f"K curve at {sr}: 100 Hz, 10 kHz (re level; re 997)",
                f"{out[100.0][0]:.3f}, {out[10000.0][0]:.3f}; "
                f"{out[100.0][1]:.3f}, {out[10000.0][1]:.3f}",
                "-1.13, +4.04; -1.82, +3.35 +/- 0.05")
        assert abs(out[100.0][0] + 1.13) < 0.05, f"{out}"
        assert abs(out[10000.0][0] - 4.04) < 0.05, f"{out}"
        assert abs(out[100.0][1] + 1.82) < 0.05, f"{out}"
        assert abs(out[10000.0][1] - 3.35) < 0.05, f"{out}"


def test_ebu_3341_gating_cases():
    """EBU Tech 3341 cases 1 to 5: 1 kHz stereo tones in steps, each
    with -23.0 (or -33.0) +/- 0.1 LUFS as the answer. Case 3 to 5
    only come out right with the gates: the plain mean of all blocks
    is the negative control."""
    cases = {
        1: ([(-23.0, 20.0)], -23.0),
        2: ([(-33.0, 20.0)], -33.0),
        3: ([(-36.0, 10.0), (-23.0, 60.0), (-36.0, 10.0)], -23.0),
        4: ([(-72.0, 10.0), (-36.0, 10.0), (-23.0, 60.0), (-36.0, 10.0),
            (-72.0, 10.0)], -23.0),
        5: ([(-26.0, 20.0), (-20.0, 20.1), (-26.0, 20.0)], -23.0),
    }
    seen = {}
    for k, (steps, want) in cases.items():
        x = _steps(steps)
        got = loud.integrated(x, 48000)     # mono as dual == stereo
        ref = _integrated_ref(_k_power_ref(x, 2.0))
        seen[k] = round(got, 3)
        assert abs(got - want) < 0.1, f"case {k}: {got}"
        assert abs(got - ref) < 1e-6, f"case {k}: {got} vs loop {ref}"
    _note("EBU 3341 cases 1-5", seen, "-23, -33, -23, -23, -23 +/- 0.1")
    stereo = np.stack([_steps(cases[1][0])] * 2, 1)
    assert abs(loud.integrated(stereo, 48000) + 23.0) < 0.1
    for k in (3, 4):
        x = _steps(cases[k][0])
        plain = _integrated_ref(_k_power_ref(x, 2.0), gated=False)
        _note(f"case {k} without gates", round(plain, 2), "off by > 0.5")
        assert abs(plain + 23.0) > 0.5, f"case {k} ungated: {plain}"
    rep = loud.integrated_report(_steps(cases[4][0]), 48000)
    # the relative gate: 10 LU under the mean of the 80 s past -70
    gate = 10 * np.log10((60 * 10 ** -2.3 + 20 * 10 ** -3.6) / 80) - 10.0
    _note("case 4 relative gate", round(rep["gate_lufs"], 3),
            f"{gate:.3f} +/- 0.05")
    assert abs(rep["gate_lufs"] - gate) < 0.05, f"{rep}"
    assert rep["blocks"] == 997 and 590 < rep["kept"] < 610, f"{rep}"
    assert rep["short"] is False and abs(rep["secs"] - 100.0) < 1e-9


def test_absolute_gate_sets_the_relative_one():
    """The -70 LUFS gate matters through the relative gate it feeds:
    20 s at -75, 4 s at -36, 2 s at -20. With the -75 stretch dropped
    first the relative gate sits near -34.6 (-34.9 with the blocks
    that straddle a step) and only the loud 2 s count; let it into
    the mean and the gate falls to -41, the -36 stretch counts, and
    the reading is 4 LU lower. The loop written from the standard is
    the answer; the round figures only say which side it fell."""
    x = _steps([(-75.0, 20.0), (-36.0, 4.0), (-20.0, 2.0)])
    rep = loud.integrated_report(x, 48000)
    ref = _integrated_ref(_k_power_ref(x, 2.0))
    _note("three-level gate case: reading, relative gate",
            f"{rep['lufs']:.3f}, {rep['gate_lufs']:.2f}",
            "-20.2 +/- 0.5 (not -24.6), -34.6 +/- 0.5 (not -41)")
    assert abs(rep["lufs"] - ref) < 1e-6, f"{rep} vs loop {ref}"
    assert abs(rep["lufs"] + 20.2) < 0.5, f"{rep}"
    assert abs(rep["gate_lufs"] + 34.6) < 0.5, f"{rep}"
    assert rep["kept"] < 30, f"{rep}"


def test_absolute_gate_is_at_minus_70():
    """Either side of the gate. A 997 Hz tone at -69 LUFS reads -69.0
    and at -71 it is silence; and a stretch at -65, which a gate at
    -60 would drop and the standard's keeps, pulls the relative gate
    under a stretch at -45 that would otherwise fall to it."""
    for lufs, want in ((-69.0, -69.0), (-71.0, float("-inf"))):
        # _tone peaks at -23 dBFS and reads -26.01 as one channel
        x = 10 ** ((lufs + 26.0103) / 20) * _tone(997.0, 48000, 3.0)
        got = loud.integrated(x, 48000, "single")
        _note(f"997 Hz at {lufs} LUFS", got, want)
        assert got == want or abs(got - want) < 0.05, f"{lufs}: {got}"
    # peak dBFS of a 1 kHz tone, dual mono: LUFS = peak (K is 0 dB there)
    x = _steps([(-65.0, 20.0), (-45.0, 4.0), (-30.0, 2.0)])
    rep = loud.integrated_report(x, 48000)
    ref = _integrated_ref(_k_power_ref(x, 2.0))
    # all three pass -70: the mean of the 26 s is -40.9, the relative
    # gate -50.9, so the -45 stretch counts: (4 s at -45, 2 s at -30)
    # / 6 s = -34.5. With the -65 stretch dropped first the gate would
    # sit at -44.5 and the reading at -30
    _note("gate straddle: reading, relative gate",
            f"{rep['lufs']:.3f}, {rep['gate_lufs']:.2f}",
            "-34.5 +/- 0.5 (not -30), -50.9 +/- 0.5")
    assert abs(rep["lufs"] - ref) < 1e-6, f"{rep} vs loop {ref}"
    assert abs(rep["lufs"] + 34.5) < 0.5, f"{rep}"
    assert abs(rep["gate_lufs"] + 50.9) < 0.5, f"{rep}"


def test_gates_on_a_sparse_signal():
    """A signal that is mostly pauses: the reading is that of the
    loop written from the standard, and far from the ungated mean."""
    x = np.concatenate([_pink(48000, 6.0)[:48000], np.zeros(2 * 48000),
            1e-4 * _pink(48000, 6.0)[48000:3 * 48000],
            2.0 * _pink(48000, 6.0)[3 * 48000:4 * 48000]])
    got = loud.integrated(x, 48000, "single")
    ref = _integrated_ref(_k_power_ref(x, 1.0))
    plain = _integrated_ref(_k_power_ref(x, 1.0), gated=False)
    _note("sparse signal: vectorised, loop, ungated",
            f"{got:.4f}, {ref:.4f}, {plain:.2f}", "equal; ungated > 2 LU off")
    assert abs(got - ref) < 1e-6, f"{got} {ref}"
    assert got - plain > 2.0, f"{got} {plain}"


def test_short_clips_and_silence():
    x = _tone(997.0, 48000, 6.0)
    assert np.isnan(loud.integrated(x[:19199], 48000))
    one = loud.integrated_report(x[:19200], 48000)
    assert one["blocks"] == 1 and abs(one["lufs"] + 23.0) < 0.1, f"{one}"
    assert loud.integrated_report(x[:int(2.9 * 48000)], 48000)["short"]
    assert not loud.integrated_report(x[:int(3.1 * 48000)], 48000)["short"]
    assert loud.integrated(np.zeros(48000), 48000) == float("-inf")
    # under the absolute gate is silence to the standard
    assert loud.integrated(1e-5 * x, 48000) == float("-inf")
    with np.errstate(all="raise"):
        for z in (np.zeros(48000), np.zeros(0), np.ones(48000),
                np.eye(1, 48000)[0], np.sign(_tone(100.0, 48000, 1.0))):
            loud.integrated(z, 48000)
            loud.momentary_max(z, 48000)
            loud.short_loud(z, 48000)
            loud.event_energy(z, 48000)
            loud.true_peak_db(z, 48000)
            loud.limit(z, 48000)
    assert loud.true_peak_db(np.zeros(100), 48000) == float("-inf")
    assert loud.event_energy(np.zeros(100), 48000) == float("-inf")


def test_channels():
    x = _pink(48000, 2.0)
    y = _pink(48000, 2.0, seed=1)
    two = np.stack([x, y], 1)
    # stereo is a power sum of the channels
    want = 10 * np.log10(10 ** (loud.integrated(x, 48000, "single") / 10)
            + 10 ** (loud.integrated(y, 48000, "single") / 10))
    got = loud.integrated(two, 48000)
    assert abs(got - want) < 1e-9, f"{got} {want}"
    # mono_as does not touch stereo; (n, 1) is mono
    assert loud.integrated(two, 48000, "single") == got
    assert loud.integrated(x[:, None], 48000) == loud.integrated(x, 48000)
    # negative: an anti-phase pair is as loud as an in-phase one,
    # though its mono fold is silence
    anti = np.stack([x, -x], 1)
    assert abs(loud.integrated(anti, 48000) - loud.integrated(x, 48000)) < 1e-9
    assert np.abs(files.to_mono(anti)).max() == 0.0
    for bad in (np.zeros((100, 3)), np.zeros((100, 6)), np.zeros((4, 4, 4))):
        try:
            loud.integrated(bad, 48000)
        except ValueError:
            pass
        else:
            raise AssertionError(f"{bad.shape} was measured")
    for kw in (dict(mono_as="both"), dict(sr=0), dict(sr=44100.5)):
        args = dict(x=x, sr=48000, mono_as="dual") | kw
        try:
            loud.integrated(**args)
        except ValueError:
            pass
        else:
            raise AssertionError(f"{kw} was accepted")
    try:
        loud.integrated(np.array([0.0, np.nan]), 48000)
    except ValueError:
        pass
    else:
        raise AssertionError("NaN was measured")
    # integer PCM is not float at full scale 1.0: read as it stands it
    # would be 90 dB over, so every entry refuses it and says why
    pcm = np.rint(x * 32767).astype(np.int16)
    for name, call in (("integrated", lambda v: loud.integrated(v, 48000)),
            ("momentary_max", lambda v: loud.momentary_max(v, 48000)),
            ("short_loud", lambda v: loud.short_loud(v, 48000)),
            ("event_energy", lambda v: loud.event_energy(v, 48000)),
            ("true_peak_db", lambda v: loud.true_peak_db(v, 48000)),
            ("limit", lambda v: loud.limit(v, 48000)),
            ("normalize", lambda v: loud.normalize(v, 48000, -23.0)),
            ("small_speaker_loud",
                lambda v: loud.small_speaker_loud(v, 48000)),
            ("small_speaker_loss_db",
                lambda v: loud.small_speaker_loss_db(v, 48000))):
        try:
            call(pcm)
        except ValueError as e:
            assert "integer samples" in str(e), f"{name}: {e}"
        else:
            raise AssertionError(f"{name} measured int16 as float")
        call(pcm / 32768.0)                 # the control: floats pass


# ------------------------------------------------------- short sounds

def test_momentary_max_belongs_to_the_sound():
    """Known answer: a steady tone reads its integrated loudness, and
    a burst shorter than the block reads that less its share of the
    block. Negative: on a meter's 100 ms grid the same 400 ms burst
    moves with its place in the file."""
    x = _tone(1000.0, 48000, 3.0)
    steady = loud.momentary_max(x, 48000)
    assert abs(steady + 23.0) < 0.05, f"{steady}"
    half = loud.momentary_max(_burst(0.2, amp=10 ** (-23 / 20)), 48000)
    _note("200 ms burst, momentary max re steady", round(half - steady, 3),
            "-3.01 +/- 0.05")
    assert abs(half - steady + 3.0103) < 0.05, f"{half - steady}"
    fine, grid = [], []
    for lead in (0.0, 0.037, 0.05, 0.081):
        b = _burst(0.4, lead_s=lead, tail_s=0.5)
        fine.append(loud.momentary_max(b, 48000))
        grid.append(loud.momentary_max(b, 48000, hop_s=0.1))
    _note("400 ms burst at four offsets: spread at 10 ms, at 100 ms hop",
            f"{np.ptp(fine):.3f}, {np.ptp(grid):.3f}", "< 0.11, > 0.4 dB")
    assert np.ptp(fine) < 0.11, f"{fine}"
    assert np.ptp(grid) > 0.4, f"{grid}"
    # the meter's grid is still there for the asking
    assert abs(loud.momentary_max(x, 48000, hop_s=0.1) + 23.0) < 0.05
    # the window is 400 ms whatever the step, also for a step that
    # does not divide it: a 200 ms burst at the start of the clip sits
    # whole in the first window and fills half of it
    first = _burst(0.2, amp=10 ** (-23 / 20), tail_s=1.0)
    by_hop = {h: loud.momentary_max(first, 48000, hop_s=h) - steady
            for h in (0.01, 0.03, 0.1, 0.15, 0.3)}
    _note("200 ms burst re steady, by hop_s",
            {k: round(v, 3) for k, v in by_hop.items()}, "-3.01 +/- 0.05")
    for h, v in by_hop.items():
        assert abs(v + 3.0103) < 0.05, f"hop_s {h}: {v}"
    # negative control: a window rounded to a whole number of steps
    # (300 ms at hop_s 0.3) would read the burst as two thirds of it
    p, rate = loud._k_power(first, 48000, "dual")
    wrong = loud.OFFSET + 10 * np.log10(p[:int(0.3 * rate)].mean()) - steady
    assert abs(wrong + 1.76) < 0.05, f"{wrong}"
    try:
        loud.momentary_max(x, 48000, hop_s=0.0)
    except ValueError:
        pass
    else:
        raise AssertionError("hop_s=0 accepted")


def test_short_loud_reads_level_from_200_ms():
    """Bursts of 200, 400 and 800 ms at one level read within 1 dB;
    the 400 ms block (negative control) spreads them by 3 dB."""
    amp = 10 ** (-23 / 20)
    short = [loud.short_loud(_burst(d, amp=amp), 48000)
            for d in (0.2, 0.4, 0.8)]
    block = [loud.momentary_max(_burst(d, amp=amp), 48000)
            for d in (0.2, 0.4, 0.8)]
    _note("short_loud at 200/400/800 ms",
            [round(v, 3) for v in short], "within 1 dB, top at -23.0")
    _note("momentary_max on the same", [round(v, 3) for v in block],
            "spread > 2.5 dB (fails)")
    assert np.ptp(short) < 1.0, f"{short}"
    assert np.ptp(block) > 2.5, f"{block}"
    # known answer: a steady tone reads its integrated loudness
    x = _tone(1000.0, 48000, 3.0)
    steady = loud.short_loud(x, 48000)
    assert abs(steady - loud.integrated(x, 48000)) < 0.05, f"{steady}"
    assert abs(short[2] - steady) < 0.05, f"{short[2]} {steady}"
    # closed form of the exponential window: 1 - exp(-T / 0.125)
    for d, got in zip((0.2, 0.4, 0.8), short, strict=True):
        want = steady + 10 * np.log10(1 - np.exp(-d / 0.125))
        assert abs(got - want) < 0.06, f"{d}: {got} vs {want}"
    # place in the file does not matter, nor does silence around it
    moved = loud.short_loud(_burst(0.2, amp=amp, lead_s=0.337, tail_s=1.0),
            48000)
    assert abs(moved - short[0]) < 1e-6, f"{moved} {short[0]}"
    # window_s is the time constant
    slow = loud.short_loud(_burst(0.2, amp=amp), 48000, window_s=0.4)
    assert slow < short[0] - 2.0, f"{slow}"
    try:
        loud.short_loud(x, 48000, window_s=0.0)
    except ValueError:
        pass
    else:
        raise AssertionError("window_s=0 accepted")


def test_event_energy_ranks_short_events_by_energy():
    """Bursts of 10, 30 and 100 ms holding the same energy read the
    same within 0.2 dB. Negative controls: their levels are 10 dB
    apart, and short_loud, an energy meter only while the event is
    much shorter than its 125 ms window, has drifted 1.4 dB by
    100 ms."""
    xs = []
    for d in (0.01, 0.03, 0.1):
        b = _burst(d, amp=0.5)
        xs.append(b * np.sqrt(1e-3 * 48000 / np.sum(b * b)))
    ev = [loud.event_energy(b, 48000) for b in xs]
    sh = [loud.short_loud(b, 48000) for b in xs]
    rms = [float(10 * np.log10(np.mean(b * b))) for b in xs]
    _note("event_energy at 10/30/100 ms, equal energy",
            [round(v, 3) for v in ev], "within 0.2 dB")
    _note("short_loud, and RMS level, on the same",
            f"{[round(v, 2) for v in sh]}, {[round(v, 2) for v in rms]}",
            "spread > 1 dB, > 9 dB (fail)")
    assert np.ptp(ev) < 0.2, f"{ev}"
    assert np.ptp(sh) > 1.0, f"{sh}"
    assert np.ptp(rms) > 9.0, f"{rms}"
    # for an event far shorter than the window short_loud is the
    # energy over the window: + 10 log10(1 / 0.125) = 9.03 dB
    assert abs(sh[0] - ev[0] - 9.03) < 0.2, f"{sh[0] - ev[0]}"
    # known answer: energy 1e-3 full-scale-squared seconds at 1 kHz,
    # in both speakers: 10 log10(2e-3) - 0.691 + 0.691 (K at 1 kHz)
    assert abs(ev[2] - 10 * np.log10(2e-3)) < 0.1, f"{ev[2]}"
    # one second of steady tone holds its loudness in energy
    x = _tone(1000.0, 48000, 1.0)
    assert abs(loud.event_energy(x, 48000) + 23.0) < 0.05
    # energy, not level: twice the amplitude is +6.02, twice as long +3.01
    assert abs(loud.event_energy(2 * xs[0], 48000) - ev[0] - 6.0206) < 1e-6
    two = np.concatenate([xs[2], np.zeros(4800), xs[2]])
    assert abs(loud.event_energy(two, 48000) - ev[2] - 3.0103) < 0.01
    # silence around the event changes nothing
    padded = np.concatenate([np.zeros(12345), xs[1], np.zeros(40000)])
    assert abs(loud.event_energy(padded, 48000) - ev[1]) < 1e-6
    # and for an event inside one block it is momentary max - 3.98
    mom = loud.momentary_max(xs[1], 48000)
    assert abs(mom - ev[1] - 3.9794) < 0.01, f"{mom - ev[1]}"


def test_integrated_misleads_on_a_short_sound():
    """Why the rulers above exist: the same 30 ms click has no
    integrated reading on its own, and inside silence its reading
    moves with where it sits. Its event energy does not."""
    click = _burst(0.03, hz=2000.0, amp=0.5)
    assert np.isnan(loud.integrated(click, 48000))
    readings, energy = [], []
    for lead in (0.4, 0.437, 0.475, 0.49):
        x = np.concatenate([np.zeros(int(lead * 48000)), click,
                np.zeros(48000)])
        readings.append(loud.integrated(x, 48000))
        energy.append(loud.event_energy(x, 48000))
    _note("30 ms click at four places: integrated spread, energy spread",
            f"{np.ptp(readings):.3f}, {np.ptp(energy):.1e}",
            "> 0.3 dB, < 1e-6 dB")
    assert np.ptp(readings) > 0.3, f"{readings}"
    assert np.ptp(energy) < 1e-6, f"{energy}"


# ------------------------------------------- the sound, and a set of them

PADS = ((0.2, 0.4), (0.2137, 0.6), (0.5333, 0.45), (0.95, 1.5))


@lru_cache(maxsize=2)
def _lines(sr: int = 48000) -> tuple:
    """Ten speech-like lines of 0.9 to 2.43 s, the short lines of one
    voice: their levels are up to 7 dB apart and every peak is under
    full scale."""
    return tuple(0.25 * _talk(sr, 0.9 + 0.17 * k, 20 + k)
            for k in range(10))


@lru_cache(maxsize=2)
def _lines_alike(sr: int = 48000) -> tuple:
    """The same lines, each brought to -30.0 on active_loud."""
    return tuple(files.gain_db(x, -30.0 - loud.active_loud(x, sr))
            for x in _lines(sr))


def _in_silence(x, lead_s: float, tail_s: float, sr: int = 48000):
    return np.concatenate([np.zeros(int(lead_s * sr)), x,
            np.zeros(int(tail_s * sr))])


def _k_mean(x: np.ndarray) -> float:
    """The plain K-weighted level of a whole 48 kHz clip in both
    speakers, from the printed table: no gate, no threshold."""
    return -0.691 + 10 * np.log10(_k_power_ref(x, 2.0).mean())


def _grid_active(x: np.ndarray, rel_db: float = 30.0) -> float:
    """The negative control: the same threshold on a grid of whole
    10 ms frames."""
    p = _k_power_ref(x, 2.0)
    z = p[:len(p) // 480 * 480].reshape(-1, 480).mean(axis=1)
    return -0.691 + 10 * np.log10(
            z[z >= z.max() * 10 ** (-rel_db / 10)].mean())


def _active_bare(x, sr: int, tail_s: float, lead: int = 0) -> float:
    """active_loud() of a mono clip with the silence that is put
    round it chosen by the caller: the negative controls leave some
    of it out."""
    y, rate = loud.k_weight(np.concatenate([np.zeros(lead), x,
            np.zeros(int(round(tail_s * sr)))]), sr)
    return -0.691 + 10 * np.log10(
            loud._active(2.0 * y * y, rate, 30.0, 0.010).mean())


def _quiet_tail(x: np.ndarray, sr: int = 48000) -> np.ndarray:
    """x with its last 60 % turned down 15 dB through a 20 ms ramp."""
    k, r = int(0.4 * len(x)), int(0.02 * sr)
    g = np.ones(len(x))
    g[k:] = 10.0 ** (-15.0 / 20.0)
    g[k - r:k] = np.linspace(1.0, g[-1], r)
    return x * g


def _decay(t60: float, noise: bool, sr: int = 48000) -> np.ndarray:
    """3 s of a 440 Hz tone or of noise falling 60 dB every t60."""
    t = np.arange(3 * sr) / sr
    src = (0.1 * np.random.default_rng(0).standard_normal(len(t)) if noise
            else 0.5 * np.sin(2 * np.pi * 440.0 * t))
    y = src * 10.0 ** (-3.0 * t / t60)
    y[:48] *= 0.5 - 0.5 * np.cos(np.pi * np.arange(48) / 48)
    return y


def _raise_a_syllable(x: np.ndarray, sr: int = 48000) -> np.ndarray:
    """x with the 200 ms about its loudest 150 ms turned up 6.02 dB,
    through 10 ms ramps."""
    c = int(np.argmax(np.convolve(x * x, np.ones(int(0.15 * sr)), "same")))
    a, b, r = c - int(0.1 * sr), c + int(0.1 * sr), int(0.01 * sr)
    ramp = 0.5 - 0.5 * np.cos(np.pi * np.arange(r) / r)
    g = np.ones(len(x))
    g[a:b] = 2.0
    g[a - r:a] = 1.0 + ramp
    g[b:b + r] = 2.0 - ramp
    return x * g


def test_active_loud_reads_the_sound_not_the_padding():
    """Known answer: steady noise and a steady tone read their plain
    K-weighted level. Identity: silence round a 100 ms burst, where
    the burst starts, and a gain change nothing but the gain, and a
    clip cut tight at either end reads as it does in silence, at the
    rates that are oversampled too. Negative controls: integrated()
    and a plain mean move with the padding, a grid of whole frames
    with where the burst starts, and a reading that leaves out the
    silence after a low tone, or before a clip at 8 to 16 kHz, with
    the cut."""
    sr = 48000
    low = [loud.active_loud(x, sr) - _k_mean(x)
            for x in (_pink(), _tone(997.0))]
    _note("steady pink 6 s, tone 2 s: active - plain K level",
            [round(v, 4) for v in low], "-0.03 to 0 dB")
    assert all(-0.03 < v <= 0.0 for v in low), f"{low}"
    b = _burst(0.1)
    tight = loud.active_loud(b, sr)
    padded = [_in_silence(b, *pad) for pad in PADS]
    act = [loud.active_loud(x, sr) for x in padded]
    integ = [loud.integrated(x, sr) for x in padded]
    plain = [_k_mean(x) for x in padded]
    _note("100 ms burst, four paddings: spread of active, integrated, "
            "plain mean", f"{np.ptp(act + [tight]):.1e}, "
            f"{np.ptp(integ):.3f}, {np.ptp(plain):.2f}",
            "< 1e-9, > 0.9 LU (fail), > 4 dB (fail)")
    assert np.ptp(act + [tight]) < 1e-9, f"{act} {tight}"
    assert np.ptp(integ) > 0.9, f"{integ}"
    assert np.ptp(plain) > 4.0, f"{plain}"
    # a frame for every sample, not a grid: a 20 ms burst moved in
    # 1 ms steps
    moved = [_in_silence(_burst(0.02), 0.05 + 0.001 * k, 0.1)
            for k in range(10)]
    grid = [_grid_active(x) for x in moved]
    act = [loud.active_loud(x, sr) for x in moved]
    _note("20 ms burst at ten starts: spread on a frame grid, and here",
            f"{np.ptp(grid):.3f}, {np.ptp(act):.1e}",
            "> 1.5 dB (fail), < 1e-9")
    assert np.ptp(grid) > 1.5 and np.ptp(act) < 1e-9, f"{grid} {act}"
    # the ring past the last sample: 200 ms of 40 Hz cut square reads
    # the same cut tight; with one frame of silence after it, not
    hum = 0.25 * np.cos(2 * np.pi * 40.0 * np.arange(9600) / sr)
    held = loud.active_loud(_in_silence(hum, 0.2, 0.4), sr)
    short = _active_bare(hum, sr, 0.010) - held
    _note("40 Hz cut square, tight against in silence: here, and with "
            "a frame of tail only", f"{loud.active_loud(hum, sr) - held:.1e}"
            f", {short:.3f}", "< 1e-9, 0.157 dB (fail)")
    assert abs(loud.active_loud(hum, sr) - held) < 1e-9
    assert abs(_active_bare(hum, sr, 0.110) - held) < 1e-9
    assert abs(short - 0.157) < 0.02, f"{short}"
    # ... and the ring before the first: under 22.05 kHz the clip is
    # oversampled, and a clip that starts mid-sound keeps what the
    # interpolator rings ahead of it
    here, bare = [], []
    for r in (8000, 11025, 16000):
        b = 0.25 * np.sin(2 * np.pi * 1000.0 * np.arange(r // 10) / r)
        pads = [b] + [_in_silence(b, *pad, sr=r) for pad in PADS]
        here.append(max(np.ptp([ruler(x, r) for x in pads]) for ruler in (
                loud.active_loud, loud.short_loud, loud.event_energy)))
        bare.append(np.ptp([_active_bare(x, r, 0.110) for x in pads]))
        assert abs(_active_bare(b, r, 0.110, 64) - loud.active_loud(b, r)
                ) < 1e-9
    _note("100 ms cut square at 8, 11.025, 16 kHz, tight and four "
            "paddings: spread here, and with no silence in front",
            f"{max(here):.1e}, {[f'{v:.1e}' for v in bare]}",
            "< 1e-9, 2e-5 to 1e-3 dB (fail)")
    assert max(here) < 1e-9, f"{here}"
    assert all(2e-5 < v < 1e-3 for v in bare), f"{bare}"
    # identity: a gain moves the reading by the gain; channels
    line = _lines()[5]
    a0 = loud.active_loud(line, sr)
    for g in (-40.0, 6.0, 17.3):
        got = loud.active_loud(files.gain_db(line, g), sr)
        assert abs(got - a0 - g) < 1e-9, f"{g}: {got - a0}"
    assert abs(loud.active_loud(np.stack([line, -line], 1), sr) - a0) < 1e-9
    one = loud.active_loud(line, sr, mono_as="single")
    assert abs(a0 - one - 3.0103) < 1e-4, f"{a0 - one}"
    for quiet in (np.zeros(0), np.zeros(4800)):
        assert loud.active_loud(quiet, sr) == float("-inf")
    for kw in (dict(rel_db=0.0), dict(frame_s=0.0), dict(mono_as="left")):
        try:
            loud.active_loud(line, sr, **kw)
        except ValueError:
            continue
        raise AssertionError(f"active_loud accepted {kw}")


def test_active_loud_register():
    """How the reading moves with its threshold, with the length of
    the sound and with the frame: the figures its docstring states."""
    sr = 48000

    def law(rel):
        return 10 * np.log10((1 - 10 ** (-rel / 10)) / rel)

    assert abs(law(50.0) - law(30.0) + 2.214) < 1e-3
    down, up = [], []
    for noise in (False, True):
        for t60 in (0.1, 0.3, 1.0, 2.0):
            x = _decay(t60, noise)
            at = [loud.active_loud(x, sr, rel_db=r) for r in (20, 30, 50)]
            up.append(at[0] - at[1])
            down.append(at[2] - at[1])
    _note("decays of 0.1 to 2 s: reading at 50 dB, and at 20 dB, against "
            "30 dB", f"{min(down):.2f} to {max(down):.2f}, "
            f"{min(up):.2f} to {max(up):.2f}",
            "-2.3 to -1.8, 1.2 to 1.9 dB")
    assert -2.3 < min(down) and max(down) < -1.8, f"{down}"
    assert 1.2 < min(up) and max(up) < 1.9, f"{up}"
    line = _lines()[5]
    a0 = loud.active_loud(line, sr)
    d50 = loud.active_loud(line, sr, rel_db=50.0) - a0
    d20 = loud.active_loud(line, sr, rel_db=20.0) - a0
    _note("a speech-like line at 50 and at 20 dB against 30 dB",
            f"{d50:.3f}, {d20:.3f}", "-0.3 to -0.1, 0.3 to 0.7 dB")
    assert -0.3 < d50 < -0.1 and 0.3 < d20 < 0.7, f"{d50} {d20}"
    # the length of a burst: its two edge frames count as sound
    steady = loud.active_loud(_burst(4.0), sr)
    want = {0.8: 0.05, 0.2: 0.21, 0.1: 0.43, 0.05: 0.84, 0.02: 1.93,
            0.01: 3.42}
    low = {d: steady - loud.active_loud(_burst(d), sr) for d in want}
    _note("bursts of 800 to 10 ms under the steady level",
            [round(v, 3) for v in low.values()], list(want.values()))
    for d, v in low.items():
        assert abs(v - want[d]) < 0.02, f"{d}: {v}"
        assert abs(v + 10 * np.log10(d / (d + 0.01))) < 0.45, f"{d}: {v}"
    # negative: short_loud on the same bursts
    sl = [loud.short_loud(_burst(4.0), sr) - loud.short_loud(_burst(d), sr)
            for d in (0.1, 0.02)]
    _note("short_loud, 100 and 20 ms under the steady level",
            [round(v, 2) for v in sl], "2.63, 8.57 (fail)")
    assert abs(sl[0] - 2.63) < 0.05 and abs(sl[1] - 8.57) < 0.05, f"{sl}"
    fr = [loud.active_loud(line, sr, frame_s=f) - a0 for f in (0.005, 0.02)]
    _note("the line with 5 and 20 ms frames against 10 ms",
            [round(v, 3) for v in fr], "0.15, -0.17 +/- 0.05")
    assert abs(fr[0] - 0.15) < 0.05 and abs(fr[1] + 0.17) < 0.05, f"{fr}"


def test_session_loud_reads_the_set():
    """Known answer: ten lines at one active level read that level
    as a set; at their own levels they read 0.198 LU lower at 50 dB
    than at 30. Negative: read one at a time on integrated() they
    are decibels apart. Identity: silence round the clips, a gain,
    the rate and the channel layout. The -70 LUFS gate is the
    set's: lines at -75.0 each read -inf together."""
    sr = 48000
    lines = list(_lines_alike())
    got = loud.session_loud(lines, sr)
    integ = [loud.integrated(x, sr) for x in lines]
    _note("ten lines at -30.0 active: the set, and the spread of "
            "integrated() per line", f"{got:.3f}, {np.ptp(integ):.2f}",
            "-30 +/- 0.05, > 3 LU (fail)")
    assert abs(got + 30.0) < 0.05, f"{got}"
    assert np.ptp(integ) > 3.0, f"{integ}"
    rng = np.random.default_rng(1)
    padded = [_in_silence(x, rng.uniform(0, 1.0), rng.uniform(0, 1.5))
            for x in lines]
    assert abs(loud.session_loud(padded, sr) - got) < 1e-9
    up = loud.session_loud([files.gain_db(x, 5.5) for x in lines], sr)
    assert abs(up - got - 5.5) < 1e-9, f"{up - got}"
    pair = loud.session_loud([np.stack([x, x], 1) for x in lines], sr)
    one = loud.session_loud(lines, sr, mono_as="single")
    assert abs(pair - got) < 1e-9 and abs(got - one - 3.0103) < 1e-4
    mixed = [np.stack([x, x], 1) if k % 2 else x
            for k, x in enumerate(lines)]
    assert abs(loud.session_loud(mixed, sr) - got) < 1e-9
    assert abs(loud.session_loud(tuple(lines), sr, rel_db=30.0) - got) == 0.0
    # the threshold is the clips': at 50 dB more of each line counts
    own = list(_lines())
    d50 = loud.session_loud(own, sr, rel_db=50.0) - loud.session_loud(own, sr)
    _note("ten lines read at 50 dB against 30 dB", f"{d50:.3f}",
            "-0.198 +/- 0.03 LU")
    assert abs(d50 + 0.198) < 0.03, f"{d50}"
    # one rate for the set: the caller resamples
    at = {r: [files.resample(x, sr, r) for x in lines]
            for r in (16000, 24000, 44100)}
    off = [loud.session_loud(at[r], r) - got for r in at]
    _note("the set at 16, 24 and 44.1 kHz against 48 kHz",
            [round(v, 4) for v in off], "within 0.03, 0.005, 0.005 LU")
    assert abs(off[0]) < 0.03 and max(abs(v) for v in off[1:]) < 0.005, (
            f"{off}")
    # silence round clips that start mid-sound, at a rate that is
    # oversampled
    cut = [x[4000:] for x in at[16000]]
    wide = [_in_silence(x, 0.5, 0.5, sr=16000) for x in cut]
    assert abs(loud.session_loud(wide, 16000)
            - loud.session_loud(cut, 16000)) < 1e-9
    # the -70 LUFS gate is the set's, not the clips': lines that each
    # have a reading can have none together
    quiet = {lv: [files.gain_db(x, lv + 30.0) for x in lines]
            for lv in (-65.0, -75.0)}
    assert abs(loud.active_loud(quiet[-75.0][3], sr) + 75.0) < 1e-9
    assert abs(loud.session_loud(quiet[-65.0], sr) - got + 35.0) < 1e-9
    assert loud.session_loud(quiet[-75.0], sr) == float("-inf")
    # negative: a clip at another rate passed as it is reads as a
    # different sound, and nothing can tell
    wrong = list(lines)
    wrong[0] = files.resample(lines[0], sr, 24000)
    assert abs(loud.session_loud(wrong, sr) - got) > 0.01
    # the order of the clips: the ends of the join are in fewer blocks
    def spread(clips):
        return np.ptp([loud.session_loud([clips[i] for i in
                np.random.default_rng(100 + k).permutation(len(clips))], sr)
                for k in range(24)])
    alike, apart = spread(lines), spread(list(_lines()))
    _note("24 orders: lines at one level, lines up to 7 dB apart",
            f"{alike:.3f}, {apart:.3f}", "< 0.15, 0.2 to 0.6 LU")
    assert alike < 0.15 and 0.2 < apart < 0.6, f"{alike} {apart}"
    # under 400 ms of sound in all there is no reading
    assert np.isnan(loud.session_loud([_burst(0.1), np.zeros(48000)], sr))
    for bad, rate in ((lines[0], sr), ([], sr), (lines, [sr] * 10)):
        try:
            loud.session_loud(bad, rate)
        except (ValueError, TypeError):
            continue
        raise AssertionError("session_loud accepted a bad set")


def test_session_gain_is_one_gain():
    """Known answer: the gain given, applied to every clip, brings
    the set to the target. Identity: a set at its target gets 0.0,
    nothing is applied, and copies of one clip stand 0.0 from their
    set. Negative: a ruler read per line follows one raised
    syllable, which the set's reading hardly sees, and an offset
    taken against the gated reading puts a clip with a quiet tail
    1.8 dB from its own copies."""
    sr = 48000
    lines = list(_lines())
    before = [files.sha12(x) for x in lines]
    gain, rep = loud.session_gain(lines, sr)
    assert set(rep) == {"target", "measured", "active", "gain_db",
            "achieved", "peak_db", "limited_by_peak", "shortfall", "rel_db",
            "secs", "short", "clips"}, f"{sorted(rep)}"
    assert [files.sha12(x) for x in lines] == before, "a clip was changed"
    base = loud.session_loud(lines, sr)
    assert rep["measured"] == base and rep["gain_db"] == gain
    assert gain == -20.0 - base and not rep["limited_by_peak"], f"{rep}"
    done = [files.gain_db(x, gain) for x in lines]
    after = loud.session_loud(done, sr)
    _note("ten lines: gain given, the set's reading after it",
            f"{gain:+.3f}, {after:.6f}", "-20 +/- 1e-9")
    assert abs(after + 20.0) < 1e-9 and abs(rep["achieved"] - after) < 1e-9
    assert rep["rel_db"] == 30.0 and rep["short"] is False
    assert 6.8 < rep["secs"] < 7.0, f"{rep['secs']}"
    for x, row in zip(lines, rep["clips"], strict=True):
        assert set(row) == {"sha12", "secs", "active", "offset", "peak_db"}
        assert row["sha12"] == files.sha12(x) and row["secs"] == len(x) / sr
        assert abs(row["active"] - loud.active_loud(x, sr)) < 1e-9
        assert row["offset"] == row["active"] - rep["active"]
        assert abs(row["peak_db"] - loud.true_peak_db(x, sr) - gain) < 1e-9
    assert abs(rep["peak_db"] - max(r["peak_db"] for r in rep["clips"])) == 0
    # identity: a set already at its target
    g0, r0 = loud.session_gain(lines, sr, target=base)
    assert g0 == 0.0 and r0["shortfall"] == 0.0, f"{g0} {r0}"
    # the set's active level: lines at -30.0 each stand at -30.0, and
    # 0.5 s of tone beside 1 s of it 6 dB down at their mean by length
    # (each burst counts the half frame beyond its two ends)
    ra = loud.session_gain(list(_lines_alike()), sr)[1]
    assert abs(ra["active"] + 30.0) < 1e-9, f"{ra['active']}"
    assert max(abs(r["offset"]) for r in ra["clips"]) < 1e-9
    two = loud.session_gain([_burst(0.5, amp=0.2), _burst(1.0, amp=0.1)],
            sr)[1]
    a, b = (10 ** (r["active"] / 10) for r in two["clips"])
    want = 10 * np.log10((0.51 * a + 1.01 * b) / 1.52)
    assert abs(two["active"] - want) < 0.01, f"{two['active']} {want}"
    # offset: copies of one clip stand at their set's level, whatever
    # the clip. Against the gated reading (negative) they do not
    same = {"a line": lines[9], "a line with a quiet tail":
            _quiet_tail(lines[9]), "a noise decay": _decay(2.0, True),
            "a tone decay": _decay(2.0, False)}
    own, gated = [], []
    for x in same.values():
        r = loud.session_gain([x] * 6, sr)[1]
        own.append(r["clips"][0]["offset"])
        gated.append(r["clips"][0]["active"] - r["measured"])
    _note("six copies of one clip: its offset, and the same against the "
            "gated reading", f"{max(abs(v) for v in own):.1e}, "
            f"{[round(v, 3) for v in gated]}",
            "< 1e-9; -0.03, -1.84, -0.73, -0.73 (fail)")
    assert max(abs(v) for v in own) < 1e-9, f"{own}"
    assert abs(gated[0]) < 0.05 and abs(gated[1] + 1.84) < 0.1, f"{gated}"
    assert all(abs(v + 0.73) < 0.1 for v in gated[2:]), f"{gated}"
    # ... and a line 8 dB hot stands out by 8 dB against the others
    offs = np.array([r["offset"] for r in rep["clips"]])
    hot = list(lines)
    hot[3] = files.gain_db(lines[3], 8.0)
    _, rh = loud.session_gain(hot, sr)
    moved = np.array([r["offset"] for r in rh["clips"]]) - offs
    _note("one line of ten up 8 dB: the set's reading, its active level "
            "and the line's offset move", f"{rh['measured'] - base:.3f}, "
            f"{rh['active'] - rep['active']:.3f}, {moved[3]:.3f}",
            "1.64, 1.56, 6.44")
    assert abs(rh["measured"] - base - 1.64) < 0.05, f"{rh['measured']}"
    assert abs(rh["active"] - rep["active"] - 1.56) < 0.05, f"{rh['active']}"
    assert abs(moved[3] - 6.44) < 0.05, f"{moved}"
    assert np.ptp(np.delete(moved, 3)) < 1e-9 and abs(
            moved[3] - moved[0] - 8.0) < 1e-9, f"{moved}"
    # negative: per-line rulers follow one raised syllable
    loud_one = _raise_a_syllable(lines[9])
    d_short = loud.short_loud(loud_one, sr) - loud.short_loud(lines[9], sr)
    d_act = loud.active_loud(loud_one, sr) - loud.active_loud(lines[9], sr)
    _, rr = loud.session_gain(lines[:9] + [loud_one], sr)
    d_set = rr["measured"] - base
    d_off = rr["clips"][9]["offset"] - rep["clips"][9]["offset"]
    _note("a syllable up 6 dB: short_loud, active_loud, the set, offset",
            f"{d_short:.2f}, {d_act:.2f}, {d_set:.2f}, {d_off:.2f}",
            "5.51, 2.05, 0.42, 1.68")
    assert abs(d_short - 5.51) < 0.1 and abs(d_act - 2.05) < 0.1, (
            f"{d_short} {d_act}")
    assert abs(d_set - 0.42) < 0.05 and abs(d_off - 1.68) < 0.05, (
            f"{d_set} {d_off}")
    # the ceiling: the gain stops under it and the report says so
    gp, rp = loud.session_gain(lines, sr, target=-6.0)
    top = max(loud.true_peak_db(files.gain_db(x, gp), sr) for x in lines)
    _note("asked for -6: gain, highest true peak, shortfall",
            f"{gp:+.3f}, {top:.6f}, {rp['shortfall']:.3f}",
            "< asked, <= -1, > 0")
    assert rp["limited_by_peak"] and gp < -6.0 - base, f"{rp}"
    assert -1.0 - 1e-6 < top <= -1.0 and abs(rp["peak_db"] - top) < 1e-9
    assert rp["shortfall"] > 5.0, f"{rp}"
    assert rp["shortfall"] == -6.0 - rp["achieved"]
    # ... wherever the ceiling is put
    g3, r3 = loud.session_gain(lines, sr, target=-6.0, peak_db=-3.0)
    top = max(loud.true_peak_db(files.gain_db(x, g3), sr) for x in lines)
    assert abs(gp - g3 - 2.0) < 1e-9 and r3["limited_by_peak"], f"{g3}"
    assert -3.0 - 1e-6 < top <= -3.0 and abs(r3["peak_db"] - top) < 1e-9
    # the threshold and the channel reading are the caller's, and the
    # report states the threshold it used
    _, r50 = loud.session_gain(lines, sr, rel_db=50.0)
    assert r50["rel_db"] == 50.0 and r50["secs"] > rep["secs"] + 0.2
    assert r50["measured"] == loud.session_loud(lines, sr, rel_db=50.0)
    assert abs(r50["measured"] - base + 0.198) < 0.03, f"{r50['measured']}"
    assert abs(r50["clips"][2]["active"]
            - loud.active_loud(lines[2], sr, rel_db=50.0)) < 1e-9
    gd, _ = loud.session_gain(lines, sr, target=-30.0)
    gs, rs = loud.session_gain(lines, sr, target=-30.0, mono_as="single")
    assert abs(gs - gd - 3.0103) < 1e-4 and not rs["limited_by_peak"]
    assert rs["measured"] == loud.session_loud(lines, sr, mono_as="single")
    assert abs(rs["clips"][2]["active"]
            - loud.active_loud(lines[2], sr, mono_as="single")) < 1e-9
    # under 3 s of sound the report says so: six lines hold 2.83 s
    # and seven 3.23
    _, r6 = loud.session_gain(lines[:6], sr)
    _, r7 = loud.session_gain(lines[:7], sr)
    assert r6["short"] is True and abs(r6["secs"] - 2.83) < 0.05, f"{r6}"
    assert r7["short"] is False and abs(r7["secs"] - 3.23) < 0.05, f"{r7}"
    # no reading, and which of the two reasons: nothing to read, or
    # sound that the set's -70 LUFS gate drops (each line of it has a
    # reading on active_loud, which has no such gate)
    quiet = [files.gain_db(x, -75.0 - loud.active_loud(x, sr))
            for x in lines]
    for bad, said, unsaid in (([np.zeros(48000)], "silent", "gate"),
            ([_burst(0.1)], "400 ms", "gate"),
            (quiet, "at -75.0 LUFS and no 400 ms of it passes the -70 LUFS "
                "gate", "silent")):
        try:
            loud.session_gain(bad, sr)
        except ValueError as e:
            assert said in str(e) and unsaid not in str(e), f"{e}"
            continue
        raise AssertionError("session_gain read a set with no reading")
    assert abs(loud.session_gain([files.gain_db(x, 10.0) for x in quiet],
            sr)[1]["active"] + 65.0) < 1e-9
    for bad, kw in ((lines, dict(target=float("nan"))), (lines[0], {})):
        try:
            loud.session_gain(bad, sr, **kw)
        except ValueError:
            continue
        raise AssertionError(f"session_gain accepted {kw}")


def test_normalize_active_mode():
    """normalize(mode="active") levels one short clip by the sound in
    it, on the channel reading asked for. Negative: integrated has
    no reading for it."""
    sr = 48000
    clip = _in_silence(_burst(0.1, amp=0.05), 0.07, 0.11)
    y, rep = loud.normalize(clip, sr, -20.0, mode="active")
    assert rep["mode"] == "active" and rep["short"] is True
    assert abs(loud.active_loud(y, sr) + 20.0) < 1e-9, f"{rep}"
    assert abs(rep["gain_db"] - (-20.0 - loud.active_loud(clip, sr))) < 1e-9
    same, r0 = loud.normalize(clip, sr, rep["measured"], mode="active")
    assert r0["gain_db"] == 0.0 and np.array_equal(same, clip)
    # the channel reading is the caller's here too
    y, one = loud.normalize(clip, sr, -20.0, mode="active", mono_as="single")
    assert abs(one["gain_db"] - rep["gain_db"] - 3.0103) < 1e-4, f"{one}"
    assert abs(loud.active_loud(y, sr, mono_as="single") + 20.0) < 1e-9
    try:
        loud.normalize(clip, sr, -20.0)
    except ValueError:
        pass
    else:
        raise AssertionError("integrated read a 280 ms clip")


def _click(kind: str, dur: float, hz: float = 1000.0, seed: int = 0):
    """A click of `dur` seconds: a tone burst, a noise burst or a
    tone falling 60 dB over its length."""
    n = int(round(dur * 48000))
    if kind == "tone":
        return _burst(dur, hz=hz)
    if kind == "noise":
        return _edges(0.25 * np.random.default_rng(seed).standard_normal(n),
                48000, min(0.001, dur / 4))
    t = np.arange(n) / 48000
    return 0.25 * np.sin(2 * np.pi * hz * t) * 10.0 ** (-3.0 * t / dur)


def _stops_at_the_end(x: np.ndarray) -> float:
    """The negative control of the click test: short_loud() written
    from the printed table with nothing appended, so the reading
    ends at the clip's last sample."""
    a = 1.0 - np.exp(-1.0 / (0.125 * 48000))
    return -0.691 + 10 * np.log10(
            lfilter([a], [1.0, a - 1.0], _k_power_ref(x, 2.0)).max())


def test_short_loud_and_event_energy_rank_clicks_alike():
    """Up to 50 ms short_loud reads event_energy plus an offset that
    falls with the length of the click, from 9.01 dB at 1 ms to 8.19
    at 50 (closed form), so the two put clicks more than that
    0.82 dB apart in energy in one order. Identity: a gain and the
    silence round a click move no offset, on every click here.
    Negatives: a ruler that stops at the last sample reads a low
    click cut tight up to 2.35 dB under the same click in silence;
    clicks of 50 and 1 ms set 0.5 dB apart in energy rank opposite
    ways; past 50 ms the offset is no constant, and an 800 ms sound
    with the energy of the loudest click is first of nine on one
    ruler and sixth on the other."""
    sr = 48000
    durs = (0.001, 0.002, 0.005, 0.01, 0.02, 0.03, 0.05)
    clicks = [_click(kind, d, hz) for d in durs for kind, hz in (
            ("tone", 200.0), ("tone", 1000.0), ("tone", 4000.0),
            ("noise", 0.0), ("decay", 200.0), ("decay", 1000.0),
            ("decay", 4000.0))]
    # low clicks, whose high-pass ring outlasts them
    low = [_burst(d, hz=hz) for d, hz in ((0.005, 60.0), (0.01, 40.0),
            (0.005, 100.0), (0.008, 60.0), (0.05, 40.0))]

    def gap(x):
        return loud.short_loud(x, sr) - loud.event_energy(x, sr)

    off = [gap(x) for x in clicks + low]
    longer = [gap(x) for x in (_burst(0.1), _burst(0.2), _burst(0.8))]
    lo, hi = (10 * np.log10((1 - np.exp(-d / 0.125)) / d)
            for d in (0.05, 0.001))
    _note("short_loud - event_energy on 54 clicks of 1 to 50 ms, low ones",
            f"{min(off):.2f} to {max(off):.2f}, {min(off[49:]):.2f} to "
            f"{max(off[49:]):.2f}", f"{lo:.2f} to {hi:.2f} +/- 0.01 dB")
    _note("the same at 100, 200 and 800 ms",
            [round(v, 2) for v in longer], "under 7.9 (fail)")
    assert lo - 0.01 < min(off) and max(off) < hi + 0.01, (
            f"{min(off)} {max(off)}")
    assert abs(lo - 8.19) < 0.005 and abs(hi - 9.01) < 0.005, f"{lo} {hi}"
    assert max(longer) < 7.9 and longer[2] < 1.5, f"{longer}"
    # closed form for a burst of T: 10 log10((1 - exp(-T / 0.125)) / T)
    for d in (0.005, 0.05):
        x = _click("noise", d)
        want = 10 * np.log10((1 - np.exp(-d / 0.125)) / d)
        assert abs(gap(x) - want) < 0.05, f"{d}: {gap(x)} {want}"
    # identity: a gain and the silence round a click move no offset
    moved = [max(abs(gap(files.gain_db(x, -12.0)) - d),
            abs(gap(_in_silence(x, 0.3, 0.2)) - d),
            abs(loud.short_loud(_in_silence(x, 0.3, 0.2), sr)
                - loud.short_loud(x, sr)))
            for x, d in zip(clicks + low, off, strict=True)]
    # negative: the ruler that stops at the last sample is this one
    # for a click inside silence, and reads a click cut tight lower
    ends = [(_stops_at_the_end(_in_silence(x, 0.3, 0.2)),
            _stops_at_the_end(x)) for x in clicks + low]
    same = max(abs(a - loud.short_loud(x, sr))
            for (a, _), x in zip(ends, clicks + low, strict=True))
    under = [a - b for a, b in ends]
    _note("silence round a click moves the offset; a ruler that stops at "
            "the last sample: most over the 49, over the low ones",
            f"{max(moved):.1e}; {max(under[:49]):.2f}, {max(under[49:]):.2f}",
            "< 1e-9; 0.84, 2.35 dB (fail)")
    assert max(moved) < 1e-9 and same < 1e-9, f"{max(moved)} {same}"
    assert abs(max(under[:49]) - 0.84) < 0.05 and int(
            np.argmax(under[:49])) == 7, f"{under[:49]}"    # 2 ms of 200 Hz
    assert abs(max(under[49:]) - 2.35) < 0.05 and int(
            np.argmax(under)) == 50, f"{under[49:]}"        # 10 ms of 40 Hz
    assert sum(v > 0.1 for v in under[:49]) == 4 and min(under) > -1e-9
    # so clicks 1.5 dB apart in energy keep their order on both
    pick = [clicks[k] for k in (3, 44, 12, 30, 22, 8, 47, 17)]
    ranked = [files.gain_db(x, 1.5 * k - loud.event_energy(x, sr))
            for k, x in enumerate(pick)]
    by_e = np.argsort([loud.event_energy(x, sr) for x in ranked])
    by_s = np.argsort([loud.short_loud(x, sr) for x in ranked])
    assert list(by_e) == list(by_s) == list(range(8)), f"{by_e} {by_s}"
    # ... and closer than the 0.82 dB the offset spans, length can
    # decide: a 50 ms click with 0.5 dB more energy than a 1 ms one
    # reads lower on short_loud, and with 0.9 dB more, higher
    apart = []
    for more in (0.5, 0.9):
        a, b = (files.gain_db(x, e - loud.event_energy(x, sr))
                for x, e in ((_click("tone", 0.05), -30.0),
                    (_click("tone", 0.001), -30.0 - more)))
        apart.append(loud.short_loud(a, sr) - loud.short_loud(b, sr))
    _note("50 ms click 0.5 and 0.9 dB over a 1 ms one in energy: on "
            "short_loud", [round(v, 2) for v in apart], "-0.30, +0.10")
    assert abs(hi - lo - 0.82) < 0.005, f"{hi - lo}"
    assert abs(apart[0] + 0.30) < 0.02 and abs(apart[1] - 0.10) < 0.02, (
            f"{apart}")
    # negative: an 800 ms tone with the energy of the loudest click
    bed = _burst(0.8)
    bed = files.gain_db(bed, 0.5 + loud.event_energy(ranked[-1], sr)
            - loud.event_energy(bed, sr))
    both = ranked + [bed]
    assert int(np.argmax([loud.event_energy(x, sr) for x in both])) == 8
    place = list(np.argsort([loud.short_loud(x, sr) for x in both])).index(8)
    assert place == 3, f"{place}"       # five clicks read louder


# ------------------------------------------------------------- true peak

def test_true_peak_of_fs4_at_45_degrees():
    """Known answer: a sine at sr/4 sampled at 45 degrees shows
    samples of 0.707 of its amplitude: +3.01 dB true peak over the
    sample peak. Negative: joining the samples with straight lines
    reads +0.00."""
    seen = {}
    for sr in (48000, 44100, 96000, 24000, 192000):
        n = np.arange(sr // 4)
        x = _edges(0.5 * np.sin(2 * np.pi * 0.25 * n + np.pi / 4), sr)
        sample = 20 * np.log10(np.abs(x).max())
        seen[sr] = loud.true_peak_db(x, sr) - sample
        assert abs(seen[sr] - 3.0103) < 0.05, f"{sr}: {seen[sr]}"
        assert abs(sample - 20 * np.log10(0.5) + 3.0103) < 1e-3
    _note("sr/4 at 45 degrees, true over sample peak by rate",
            {k: round(float(v), 4) for k, v in seen.items()},
            "+3.01 +/- 0.05")
    x = _edges(0.5 * np.sin(2 * np.pi * 0.25 * np.arange(12000)
            + np.pi / 4), 48000)
    lin = np.interp(np.arange(4 * len(x)) / 4.0, np.arange(len(x)), x)
    over = 20 * np.log10(np.abs(lin).max() / np.abs(x).max())
    assert abs(over) < 1e-9, f"{over}"
    # of two channels the worst one is the reading, whichever it is:
    # a quiet tone beside the same sr/4 tone
    quiet = _edges(0.02 * np.sin(2 * np.pi * 0.01 * np.arange(12000)), 48000)
    want = loud.true_peak_db(x, 48000)
    for pair in (np.stack([quiet, x], 1), np.stack([x, quiet], 1)):
        got = loud.true_peak_db(pair, 48000)
        assert abs(got - want) < 1e-9, f"{got} {want}"
        # ... and the limiter holds the ceiling on that channel
        hot = loud.limit(2.5 * pair, 48000)
        assert loud.true_peak_db(hot, 48000) <= -1.0
        assert max(loud.true_peak_db(hot[:, c], 48000) for c in (0, 1)) \
            > -1.01
    assert loud.true_peak_db(quiet, 48000) < want - 25.0     # the control
    # an odd factor leaves the midpoint off the grid (why _factor is even)
    odd = loud.true_peak_db(x, 48000, factor=5) - 20 * np.log10(
            np.abs(x).max())
    _note("the same at factor 5", round(odd, 4), "+2.90 (0.11 dB low)")
    assert 2.85 < odd < 2.95, f"{odd}"


def test_true_peak_of_a_sine_at_any_phase():
    """A sine at 0.23 sr has amplitude 0.5 whatever its phase; the
    samples alone miss it by up to 0.3 dB on a short burst."""
    worst, miss = 0.0, 0.0
    for sr in (48000, 44100):
        n = np.arange(sr // 4)
        for ph in (0.0, 0.3, 0.7, 1.1, 1.5, 2.3):
            x = _edges(0.5 * np.sin(2 * np.pi * 0.23 * n + ph), sr)
            err = loud.true_peak_db(x, sr) - 20 * np.log10(0.5)
            worst = max(worst, abs(err))
            b = x[1000:1016]            # 16 samples of it: what they show
            miss = min(miss, 20 * np.log10(np.abs(b).max() / 0.5))
    _note("0.23 sr sine, six phases, two rates: worst error",
            f"{worst:.5f} dB", "< 0.02 dB")
    assert worst < 0.02, f"{worst}"
    assert miss < -0.02, f"{miss}"
    # identity: far below Nyquist the samples already trace the wave
    low = _edges(0.5 * np.sin(2 * np.pi * 100 * np.arange(24000) / 48000),
            48000)
    d = loud.true_peak_db(low, 48000) - 20 * np.log10(np.abs(low).max())
    assert 0.0 <= d < 1e-3, f"{d}"
    # never under the sample peak, even in the resampler's transition band
    top = 0.5 * np.sin(2 * np.pi * 0.495 * np.arange(4800) + 0.3)
    assert loud.true_peak_db(top, 48000) >= 20 * np.log10(np.abs(top).max())
    # stereo: the larger channel
    two = np.stack([low, 0.1 * low], 1)
    assert loud.true_peak_db(two, 48000) == loud.true_peak_db(low, 48000)
    for bad in (0, 2.5, -1):
        try:
            loud.true_peak_db(low, 48000, factor=bad)
        except ValueError:
            pass
        else:
            raise AssertionError(f"factor {bad} accepted")


def test_true_peak_against_a_brick_wall():
    """A second implementation: band-limited noise interpolated 16 x
    through the FFT (an ideal brick wall). The noise stops at 0.4 sr,
    because for energy up at Nyquist the peak depends on the filter
    and there is no one answer. The gate, 0.03 dB, sits between the
    largest error measured here (0.005 dB) and the negative control,
    the sample peak, which reads 0.08 dB low at every rate."""
    from scipy.signal import resample
    seen = {}
    for sr in (48000, 44100, 24000):
        sos = butter(8, 0.4 * sr, "low", fs=sr, output="sos")
        x = sosfilt(sos, _pink(sr, 2.0, seed=4))[:sr]
        x = np.concatenate([np.zeros(1000), _edges(x, sr), np.zeros(1000)])
        truth = 20 * np.log10(np.abs(resample(x, 16 * len(x))).max())
        got = loud.true_peak_db(x, sr)
        sample = 20 * np.log10(np.abs(x).max())
        seen[sr] = (round(float(got - truth), 4),
                round(float(sample - truth), 3))
        assert abs(got - truth) < 0.03, f"{sr}: {got} vs {truth}"
        assert sample - truth < -0.03, f"{sr}: {sample} vs {truth}"
    _note("true peak re 16x FFT interpolation (ours, sample peak)", seen,
            "within 0.03 dB; samples more than 0.03 low")


def test_true_peak_chunks_join():
    """The clip is oversampled a chunk at a time; a peak on a chunk
    boundary must read the same as in one piece."""
    n = np.arange(9000)
    x = _edges(0.4 * np.sin(2 * np.pi * 0.25 * n + np.pi / 4), 48000)
    # the loudest stretch, all inter-sample, straddles sample 4096
    x[4086:4106] *= 1.0 + 0.5 * np.hanning(20)
    whole = loud.true_peak_db(x, 48000)
    old = loud.TP_CHUNK
    loud.TP_CHUNK = 1024
    try:
        parts = loud.true_peak_db(x, 48000)
        env = loud._peak_env(x[:, None], 48000, 4)
    finally:
        loud.TP_CHUNK = old
    assert abs(parts - whole) < 1e-9, f"{parts} {whole}"
    full = loud._peak_env(x[:, None], 48000, 4)
    assert np.allclose(env, full, atol=1e-12), f"{np.abs(env - full).max()}"
    assert 4090 <= int(np.argmax(full)) <= 4100, f"{np.argmax(full)}"
    assert whole > 20 * np.log10(np.abs(x).max()) + 2.0, f"{whole}"


# --------------------------------------------------------------- limiter

@lru_cache(maxsize=8)
def _hot(sr: int = 48000) -> dict:
    """Signals that go over: inter-sample overs, dense noise, clicks,
    bass, a tone near Nyquist, speech pushed 14 dB, a stereo pair."""
    rng = np.random.default_rng(7)
    n = int(1.5 * sr)
    t = np.arange(n) / sr
    clicks = 0.2 * np.sin(2 * np.pi * 220 * t)
    clicks[n // 3] = 1.8
    clicks[n // 2:n // 2 + 10] = -1.5
    clicks[0], clicks[-1] = 1.4, -1.3
    out = {
        "fs4": 0.99 * np.sin(2 * np.pi * 0.25 * np.arange(n) + np.pi / 4),
        "noise": 0.4 * rng.standard_normal(n),
        "clicks": clicks,
        "bass": 2.0 * np.sin(2 * np.pi * 60 * t),
        "high": 1.5 * np.sin(2 * np.pi * 0.43 * np.arange(n)) * (
                1 + 0.5 * np.sin(2 * np.pi * 3 * t)),
        "talk": 5.0 * _talk(sr, 1.5),
    }
    out["stereo"] = np.stack([out["noise"], 0.1 * out["bass"]], 1)
    for v in out.values():
        v.setflags(write=False)
    return out


def test_limiter_never_passes_the_ceiling():
    """True peak of the output is at or under the ceiling on every
    signal; the negative control, a hard clip at the ceiling, is over
    it on the very first one."""
    seen = {}
    for sr in (48000, 44100):
        for name, x in _hot(sr).items():
            before = loud.true_peak_db(x, sr)
            y = loud.limit(x, sr)
            after = loud.true_peak_db(y, sr)
            seen[f"{name}@{sr // 1000}k"] = f"{before:+.2f}->{after:.4f}"
            assert before > -1.0, f"{name} was never over: {before}"
            assert after <= -1.0, f"{name} at {sr}: {after}"
            assert after > -1.01, f"{name} at {sr} overdone: {after}"
            assert y.shape == x.shape
            assert np.abs(y).max() <= 10 ** (-1 / 20)
    _note("limiter, true peak in -> out (dBTP)", seen, "<= -1.0, > -1.01")
    x = _hot()["fs4"]
    clip = np.clip(x, -10 ** (-1 / 20), 10 ** (-1 / 20))
    over = loud.true_peak_db(clip, 48000)
    _note("hard clip at -1 dBFS, true peak", round(over, 3), "> -1 (fails)")
    assert over > -0.9, f"{over}"
    for ceiling in (-0.1, -3.0, -6.0):
        y = loud.limit(_hot()["noise"], 48000, ceiling_dbtp=ceiling)
        got = loud.true_peak_db(y, 48000)
        assert ceiling - 0.01 < got <= ceiling, f"{ceiling}: {got}"


def test_limiter_is_identity_under_the_ceiling():
    for x in (_pink(48000, 1.0), np.stack([_pink(48000, 1.0)] * 2, 1),
            0.89 * _hot()["fs4"][:9600] / 0.99 / np.sqrt(2)):
        assert loud.true_peak_db(x, 48000) < -1.0
        assert np.array_equal(loud.limit(x, 48000), x)
    # and where there is an over, only its neighbourhood moves
    x = _hot()["clicks"]
    y = loud.limit(x, 48000)
    moved = np.flatnonzero(y != x)
    reach = int(round(0.015 * 48000)) + 2
    spots = np.array([0, len(x) // 3, len(x) // 2, len(x) // 2 + 9,
            len(x) - 1])
    far = np.abs(moved[:, None] - spots[None, :]).min(axis=1)
    _note("limiter: samples moved, farthest from an over",
            f"{len(moved)} of {len(x)}, {far.max()} samples",
            f"<= {reach} samples (15 ms)")
    assert 0 < len(moved) < 0.1 * len(x), f"{len(moved)}"
    assert far.max() <= reach, f"{far.max()}"
    # the input is not written to
    assert not _hot()["clicks"].flags.writeable


def _quiet_then_loud(sr: int = 48000) -> np.ndarray:
    """Half a second of noise 35 dB down, then a second that is over."""
    rng = np.random.default_rng(5)
    return np.concatenate([0.01 * rng.standard_normal(sr // 2),
            0.6 * rng.standard_normal(sr)])


def _rounds(fn) -> tuple:
    """(what fn returns, how often it looked for an over)."""
    real, seen = loud._peak_env, [0]

    def env(*a):
        seen[0] += 1
        return real(*a)

    loud._peak_env = env
    try:
        return fn(), seen[0]
    finally:
        loud._peak_env = real


def test_limiter_lookahead_is_the_reach_before_a_peak():
    """lookahead_s is how long before a peak the gain starts to fall:
    one over at sample n moves the samples from n - lookahead on, and
    with no hold as many after it."""
    sr = 48000
    x = 0.1 * np.sin(2 * np.pi * 220 * np.arange(sr) / sr)
    x[24000] = 1.8
    reach = {}
    for la in (0.001, 0.005, 0.02):
        y = loud.limit(x, sr, lookahead_s=la, hold_s=0.0)
        moved = np.flatnonzero(y != x)
        reach[la] = (int(24000 - moved[0]), int(moved[-1] - 24000))
        want = int(round(la * sr))
        assert want <= reach[la][0] <= want + 1, f"{la}: {reach[la]}"
        assert want - 1 <= reach[la][1] <= want + 1, f"{la}: {reach[la]}"
        assert loud.true_peak_db(y, sr) <= -1.0
    _note("one over: samples moved before and after it, by lookahead_s",
            reach, "48, 240, 960 (+1)")
    # hold_s adds its length after the peak and nothing before it
    y = loud.limit(x, sr, lookahead_s=0.005, hold_s=0.01)
    moved = np.flatnonzero(y != x)
    assert 240 <= 24000 - moved[0] <= 241, f"{moved[0]}"
    assert 719 <= moved[-1] - 24000 <= 721, f"{moved[-1]}"


def test_limiter_settles_without_touching_the_quiet_part():
    """The rounds must settle on their own: the last resort, a trim of
    the whole clip, moves samples that were never near an over. A
    look-ahead under a millisecond is taken as one, because with none
    the rounds do not settle."""
    sr = 48000
    x = _quiet_then_loud(sr)
    quiet = slice(0, 20000)             # ends 83 ms before the loud part
    for kw in (dict(), dict(hold_s=0.0), dict(lookahead_s=0.001, hold_s=0.0),
            dict(lookahead_s=0.0, hold_s=0.0)):
        y, looks = _rounds(lambda kw=kw: loud.limit(x, sr, **kw))
        assert loud.true_peak_db(y, sr) <= -1.0, f"{kw}"
        assert np.array_equal(y[quiet], x[quiet]), f"{kw}: the quiet moved"
        assert 2 <= looks <= 4 < loud.LIMIT_PASSES, f"{kw}: {looks} looks"
    # every hot signal settles inside the bound at the defaults
    most = max(_rounds(lambda v=v: loud.limit(v, sr))[1]
            for v in _hot(sr).values())
    _note("limiter rounds: quiet-then-loud at 1 ms, most over the hot set",
            f"{looks}, {most}", f"<= 4 of {loud.LIMIT_PASSES}")
    assert looks == 4 and most == 3, f"{looks} {most}"
    # zero look-ahead IS one millisecond
    assert loud.LIMIT_MIN_S == 0.001
    a = loud.limit(x, sr, lookahead_s=0.0, hold_s=0.0)
    b = loud.limit(x, sr, lookahead_s=0.001, hold_s=0.0)
    assert np.array_equal(a, b)
    # negative control: with the floor taken away the rounds run out
    # and the last resort moves the quiet part
    keep = loud.LIMIT_MIN_S
    loud.LIMIT_MIN_S = 0.0
    try:
        y, looks = _rounds(lambda: loud.limit(x, sr, lookahead_s=0.0,
                hold_s=0.0))
    finally:
        loud.LIMIT_MIN_S = keep
    assert looks == loud.LIMIT_PASSES + 1, f"{looks}"
    assert not np.array_equal(y[quiet], x[quiet])
    assert loud.true_peak_db(y, sr) <= -1.0 + 1e-9, "the last resort failed"


def test_limiter_last_resort_holds_the_ceiling():
    """Cut to one round, the limiter still may not pass the ceiling:
    what the round left over comes off the whole clip. That costs the
    identity away from the overs, which is why it is the last resort
    and LIMIT_PASSES is not 1."""
    sr = 48000
    x = _quiet_then_loud(sr)
    keep = loud.LIMIT_PASSES
    loud.LIMIT_PASSES = 1
    try:
        y = loud.limit(x, sr, lookahead_s=0.001, hold_s=0.0)
    finally:
        loud.LIMIT_PASSES = keep
    got = loud.true_peak_db(y, sr)
    ratio = y[:20000] / x[:20000]
    _note("one round only: true peak, trim on the quiet part",
            f"{got:.6f}, {20 * np.log10(ratio.mean()):.4f} dB",
            "<= -1.0, one gain under 0 dB")
    # under the ceiling, not on it: the trim aims as the rounds do
    assert -1.0 - 2e-4 < got <= -1.0, f"{got!r}"
    assert ratio.max() < 1.0 and np.ptp(ratio) < 1e-12, "not one gain"
    # the control: one round alone leaves it over
    q = loud._peak_env(x[:, None], sr, loud._factor(sr))
    aim = 10 ** (-1 / 20) * (1.0 - loud.LIMIT_UNDER)
    once = x * loud._gain(aim / np.maximum(q, aim), 48, 0)
    assert loud.true_peak_db(once, sr) > -1.0 + 1e-4
    # a signal that spends all six rounds: a Nyquist-rate tone at
    # 8 kHz whose sign flips every 18 samples. A trim that lands ON
    # the ceiling reads a rounding error over it
    # (-0.9999999999999987): the promise is "at most"
    n = 4000
    z = np.ones(n)
    z[1::2] = -1.0
    z *= np.sign(np.sin(2 * np.pi * (np.arange(n) + 0.5) / 37)) * 10 ** 0.3
    spent = [0]
    real = loud._peak_env

    def env(*a):
        spent[0] += 1
        return real(*a)

    loud._peak_env = env
    try:
        hard = loud.limit(z, 8000, -1.0, lookahead_s=0.0)
    finally:
        loud._peak_env = real
    got = loud.true_peak_db(hard, 8000)
    _note("six rounds spent, then the trim: true peak", f"{got:.6f}",
            "<= -1.0")
    assert spent[0] == loud.LIMIT_PASSES + 1, f"{spent[0]} measurements"
    assert -1.0 - 2e-4 < got <= -1.0, f"{got!r}"


def test_limiter_ceiling_is_on_its_own_meter():
    """The register, pinned. The ceiling holds on this module's meter
    (4 x at 48 kHz). A finer meter finds what lies between its points:
    on white noise a 16 x reading of the same output is 0.3 dB over,
    and an FFT interpolation half a decibel. On a signal with nothing
    near Nyquist the meters agree."""
    sr = 48000
    seen = {}
    for name, lo, hi in (("noise", 0.2, 0.7), ("talk", -0.01, 0.05)):
        y = loud.limit(_hot(sr)[name], sr)
        own = loud.true_peak_db(y, sr)
        fine = loud.true_peak_db(y, sr, factor=16)
        ideal = 20 * np.log10(np.abs(fft_resample(y, 16 * len(y))).max())
        seen[name] = f"{own:.3f}, {fine:.3f}, {ideal:.3f}"
        assert own <= -1.0, f"{name}: {own}"
        assert lo < fine + 1.0 < hi and lo < ideal + 1.0 < hi, \
            f"{name}: {seen[name]}"
    _note("limited to -1: own 4 x meter, 16 x, 16 x by FFT", seen,
            "noise 0.2 to 0.7 dB over on the finer two; talk level")


def test_limiter_gain_cannot_overshoot():
    """_gain against the same thing written as loops, and the shape
    it promises around one peak. Negative: the Hann average alone,
    without the sliding minimum, lets the peak through."""
    rng = np.random.default_rng(1)
    n = 3000
    need = np.ones(n)
    need[rng.integers(0, n, 12)] = rng.uniform(0.2, 0.95, 12)
    need[0], need[-1] = 0.5, 0.6
    for attack, hold in ((40, 0), (40, 90), (1, 0), (7, 3)):
        g = loud._gain(need, attack, hold)
        size = attack + hold + 1
        pad = np.concatenate([np.ones(size), need, np.ones(attack + 1)])
        low = np.array([pad[k + 1:k + size + 1].min()
                for k in range(n + attack)])
        w = np.hanning(attack + 3)[1:-1]
        w /= w.sum()
        ref = np.array([np.dot(w, low[i:i + attack + 1]) for i in range(n)])
        assert np.abs(g - ref).max() < 1e-12, f"{np.abs(g - ref).max()}"
        assert np.all(g <= need), f"overshoot at {attack}, {hold}"
        assert np.array_equal(g == 1.0, ref > 1 - 1e-15)
    need = np.ones(2000)
    need[1000] = 0.5
    g = loud._gain(need, 100, 200)
    down = np.flatnonzero(g < 1.0)
    held = np.flatnonzero(g == 0.5)
    _note("one peak at 1000, attack 100, hold 200: falls from, holds, back",
            f"{down[0]}, {held[0]}..{held[-1]}, {down[-1] + 1}",
            "900, 1000..1200, 1301")
    assert (down[0], held[0], held[-1], down[-1]) == (900, 1000, 1200, 1300)
    assert np.abs(np.diff(g)).max() < 0.5 * 2.1 / 100, "a step in the gain"
    w = np.hanning(103)[1:-1]
    soft = 1.0 - np.convolve(1.0 - need, w / w.sum(), mode="same")
    assert soft[1000] > 0.98, f"{soft[1000]}"     # needs 0.5: overshoot


def test_limiter_hold_keeps_bass_straight():
    """Why hold_s is 10 ms: a 60 Hz tone 7 dB over comes out as the
    same tone turned down. With no hold the gain rides each half
    wave."""
    x = _hot()["bass"]
    mid = slice(len(x) // 4, 3 * len(x) // 4)
    big = np.abs(x[mid]) > 0.5
    ripple = {}
    for hold in (0.01, 0.0):
        g = (loud.limit(x, 48000, hold_s=hold)[mid] / x[mid])[big]
        ripple[hold] = 20 * np.log10(g.max() / g.min())
    _note("60 Hz tone: gain ripple with 10 ms hold, with none",
            f"{ripple[0.01]:.4f}, {ripple[0.0]:.3f} dB", "< 0.001, > 0.3")
    assert ripple[0.01] < 1e-3, f"{ripple}"
    assert ripple[0.0] > 0.3, f"{ripple}"
    for kw in (dict(lookahead_s=-0.001), dict(hold_s=-1.0)):
        try:
            loud.limit(x, 48000, **kw)
        except ValueError:
            pass
        else:
            raise AssertionError(f"{kw} accepted")


# ------------------------------------------------------------- normalize

def test_normalize_reaches_the_target_or_says_why():
    x = _pink(48000, 4.0)
    start = loud.integrated(x, 48000)
    y, rep = loud.normalize(x, 48000, -23.0)
    _note("normalize pink to -23: gain, achieved, peak",
            f"{rep['gain_db']:.3f}, {rep['achieved']:.4f}, "
            f"{rep['peak_db']:.2f}", "achieved -23.0 +/- 0.01")
    assert abs(loud.integrated(y, 48000) + 23.0) < 0.01
    assert abs(rep["achieved"] + 23.0) < 0.01, f"{rep}"
    assert abs(rep["gain_db"] - (-23.0 - start)) < 1e-9, f"{rep}"
    assert rep["measured"] == start and rep["mode"] == "integrated"
    assert not rep["limited_by_peak"] and abs(rep["shortfall"]) < 0.01
    assert rep["short"] is False and rep["target"] == -23.0
    assert set(rep) == {"mode", "target", "measured", "gain_db", "achieved",
            "peak_db", "limited_by_peak", "reduction_db", "shortfall",
            "short"}
    assert rep["reduction_db"] == 0.0
    # identity: asking for what it already reads changes nothing
    same, rep0 = loud.normalize(x, 48000, start)
    assert np.array_equal(same, x) and rep0["gain_db"] == 0.0
    # a target the peak forbids: the gain stops at the ceiling
    y, rep = loud.normalize(x, 48000, -8.0)
    _note("normalize pink to -8, no limiter: achieved, shortfall, peak",
            f"{rep['achieved']:.3f}, {rep['shortfall']:.3f}, "
            f"{rep['peak_db']:.4f}", "short of -8, peak -1.0")
    assert rep["limited_by_peak"] and rep["shortfall"] > 1.0, f"{rep}"
    assert abs(rep["peak_db"] + 1.0) < 1e-6, f"{rep}"
    assert rep["peak_db"] <= -1.0, f"{rep['peak_db']!r}"
    assert abs(rep["achieved"] + rep["shortfall"] + 8.0) < 1e-9
    assert abs(loud.integrated(y, 48000) - rep["achieved"]) < 1e-9
    assert rep["reduction_db"] == 0.0, f"{rep}"
    # the ceiling is the caller's: at -3 the gain stops 2 dB sooner
    y3, rep3 = loud.normalize(x, 48000, -8.0, peak_db=-3.0)
    assert abs(rep3["peak_db"] + 3.0) < 1e-6, f"{rep3}"
    assert abs(loud.true_peak_db(y3, 48000) + 3.0) < 1e-6
    assert abs(rep["gain_db"] - rep3["gain_db"] - 2.0) < 1e-6
    z3, lim3 = loud.normalize(x, 48000, -12.0, peak_db=-3.0, limit=True)
    assert -3.01 < loud.true_peak_db(z3, 48000) <= -3.0, f"{lim3}"
    assert abs(lim3["shortfall"]) < 0.05 and lim3["reduction_db"] > 1.0
    # with the limiter a target 2.4 dB past the peak is met, and the
    # true peak still sits under the ceiling
    z, lim = loud.normalize(x, 48000, -10.0, limit=True)
    _note("pink to -10 with limit=True: gain, achieved, peak",
            f"{lim['gain_db']:.3f}, {lim['achieved']:.3f}, "
            f"{lim['peak_db']:.4f}", "-10.0 +/- 0.05, peak <= -1.0")
    assert lim["limited_by_peak"] and abs(lim["shortfall"]) < 0.05, f"{lim}"
    assert loud.true_peak_db(z, 48000) <= -1.0
    assert abs(loud.integrated(z, 48000) - lim["achieved"]) < 1e-9
    # reduction_db is the deepest the limiter went: the gain less the
    # room there was, to within what the make-up added
    room = -1.0 - loud.true_peak_db(x, 48000)
    assert abs(lim["reduction_db"] - (lim["gain_db"] - room)) < 0.01, f"{lim}"
    # a target no limiter can reach honestly: closer than plain gain,
    # and the report says how far short
    z, far = loud.normalize(x, 48000, -8.0, limit=True)
    _note("pink to -8 with limit=True: gain, achieved, shortfall",
            f"{far['gain_db']:.2f}, {far['achieved']:.3f}, "
            f"{far['shortfall']:.3f}", "0.05 < shortfall < 3.36")
    assert 0.05 < far["shortfall"] < rep["shortfall"], f"{far}"
    assert far["peak_db"] <= -1.0 and far["gain_db"] > rep["gain_db"]
    # negative control: gain by sample peak alone leaves the true
    # peak over the ceiling
    hot = _hot()["fs4"] * 0.01
    naive = hot * 10 ** (-1 / 20) / np.abs(hot).max()
    assert loud.true_peak_db(naive, 48000) > 1.5
    y, rep = loud.normalize(hot, 48000, 0.0)
    assert rep["peak_db"] <= -1.0, f"{rep}"
    # a gain held by the peak stops UNDER the ceiling. One that lands
    # on it exactly reads a rounding error over on about half of all
    # clips (seed 0 here: -0.9999999999999997)
    t = np.arange(48000) / 48000
    for seed in range(8):
        rng = np.random.default_rng(seed)
        v = (0.1 * rng.standard_normal(48000)
                * np.abs(np.sin(2 * np.pi * 1.3 * t))
                + 0.05 * np.sin(2 * np.pi * 220 * t))
        y, rep = loud.normalize(v, 48000, -3.0, mode="short")
        assert rep["limited_by_peak"], f"{seed}: {rep}"
        assert -1.0 - 1e-6 < rep["peak_db"] <= -1.0, \
            f"{seed}: {rep['peak_db']!r}"
        assert rep["peak_db"] == loud.true_peak_db(y, 48000)
    assert loud.NORM_UNDER_DB == 1e-8


@lru_cache(maxsize=2)
def _quiet_take(sr: int = 48000):
    """A quiet, clean take with long pauses: phrases of band-limited
    noise (one at full level every 6 s, shorter ones 14 dB down
    between) at 0.01, over room tone at -78 dBFS. K-weighted, the
    room reads about -73 LUFS: under the absolute gate as recorded,
    over it after 5 dB of gain."""
    rng = np.random.default_rng(0)
    n = 12 * sr
    v = sosfilt(butter(2, [150, 3000], "band", fs=sr, output="sos"),
            rng.standard_normal(n))
    v /= np.sqrt(np.mean(v ** 2))
    env = np.zeros(n)
    for k in range(12):
        a = int((k + 0.1) * sr)
        if k % 6 == 0:
            env[a:a + sr // 2] = 1.0
        elif k % 2:
            env[a:a + int(0.6 * sr)] = 10 ** (-14 / 20)
    room = sosfilt(butter(1, 2000, fs=sr, output="sos"),
            rng.standard_normal(n))
    x = 0.01 * v * env + 10 ** (-78 / 20) * room / np.sqrt(np.mean(room ** 2))
    x.setflags(write=False)
    return x


def test_normalize_follows_the_reading_across_the_gate():
    """An integrated reading does not follow a gain near the absolute
    gate: the gate stays at -70 LUFS while the take's pauses rise
    through it, so the gain target - measured lands short. normalize
    measures what it made and corrects."""
    sr = 48000
    x = _quiet_take(sr)
    before = loud.integrated_report(x, sr)
    plain = -23.0 - before["lufs"]
    # negative control: the plain gain misses, with the peak ceiling
    # nowhere near, because more blocks pass the gates after it
    after = loud.integrated_report(files.gain_db(x, plain), sr)
    miss = -23.0 - after["lufs"]
    assert after["kept"] > before["kept"], f"{before} {after}"
    assert 0.5 < miss < 1.0, f"{miss}"                             # 0.73
    assert loud.true_peak_db(x, sr) + plain < -5.0
    for kw in ({}, dict(limit=True)):
        (y, rep), runs = _limiter_runs(lambda kw=kw: loud.normalize(
                x, sr, -23.0, **kw))
        assert abs(rep["shortfall"]) < loud.NORM_TOL, f"{kw}: {rep}"
        assert abs(loud.integrated(y, sr) + 23.0) < loud.NORM_TOL
        assert not rep["limited_by_peak"] and runs == 0, f"{kw}: {rep}"
        assert abs(rep["gain_db"] - (plain + miss)) < 0.01, f"{rep}"
        assert rep["reduction_db"] == 0.0 and rep["peak_db"] < -5.0
        # one gain still: y is x scaled, nothing else
        assert np.allclose(y, x * 10 ** (rep["gain_db"] / 20), rtol=1e-12,
                atol=0.0)
    _note("quiet take to -23: plain gain misses by, gain given, achieved",
            f"{miss:+.3f}, {rep['gain_db'] - plain:+.3f} more, "
            f"{rep['achieved']:.3f}", "0.73, the miss, -23 +/- 0.05")
    # the same going down: the plain gain back to where it was
    # overshoots by as much, and normalize does not
    down = loud.integrated(files.gain_db(y, before["lufs"] + 23.0), sr)
    assert abs(down - before["lufs"]) > 0.5, f"{down}"
    z, back = loud.normalize(y, sr, before["lufs"])
    assert abs(back["shortfall"]) < loud.NORM_TOL, f"{back}"
    assert np.allclose(z, x, rtol=1e-9, atol=0.0)
    # identity: where the reading does follow the gain the first gain
    # is the only one, to the last bit
    pink = _pink(sr, 4.0)
    y, rep = loud.normalize(pink, sr, -30.0)
    assert rep["gain_db"] == -30.0 - loud.integrated(pink, sr)
    # a target under the gate has no reading to reach: the report
    # says so, and nothing is chased
    y, rep = loud.normalize(pink, sr, -80.0)
    assert rep["achieved"] == float("-inf") and not rep["limited_by_peak"]
    assert rep["shortfall"] == float("inf"), f"{rep}"
    assert rep["gain_db"] == -80.0 - loud.integrated(pink, sr)


def _limiter_runs(fn) -> tuple:
    """(what fn returns, how many times it ran the limiter)."""
    real, seen = loud._limiter, [0]

    def lim(*a):
        seen[0] += 1
        return real(*a)

    loud._limiter = lim
    try:
        return fn(), seen[0]
    finally:
        loud._limiter = real


def test_normalize_makes_up_what_the_limiter_took():
    """On a signal with crest to spare (speech-like, its peak 17 dB
    over its loudness) a target past the peak is reached to 0.05 dB,
    by a gain larger than the plain one by what the limiter took
    back. Each new gain is the miss divided by the share of the last
    push that came through: stepping by the bare miss takes five
    rounds where this takes three, and stops short."""
    sr = 48000
    x = _talk(sr, 4.0)
    start = loud.integrated(x, sr)
    room = -1.0 - loud.true_peak_db(x, sr)
    seen = {}
    for over in (1.0, 2.0, 4.0):
        (y, rep), runs = _limiter_runs(lambda t=start + room + over:
                loud.normalize(x, sr, t, limit=True))
        seen[over] = (f"{rep['gain_db'] - (room + over):+.2f} dB in "
                f"{runs} rounds, miss {rep['shortfall']:+.3f}")
        assert abs(rep["shortfall"]) < 0.05, f"{over}: {rep}"
        assert abs(loud.integrated(y, sr) - (start + room + over)) < 0.05
        assert loud.true_peak_db(y, sr) <= -1.0, f"{over}: {rep}"
        made_up = rep["gain_db"] - (room + over)
        assert 0.0 < made_up <= loud.NORM_PUSH_DB, f"{over}: {made_up}"
        assert abs(rep["reduction_db"] - (rep["gain_db"] - room)) < 0.05
        assert runs <= 3, f"{over}: {runs} rounds"
    _note("talk past its peak by 1, 2, 4 dB: make-up gain", seen,
            "missed by < 0.05 in <= 3 rounds")
    # the same on pink noise: -9 is reached in three rounds
    pink = _pink(sr, 4.0)
    (y, rep), runs = _limiter_runs(lambda: loud.normalize(pink, sr, -9.0,
            limit=True))
    assert abs(rep["shortfall"]) < 0.05 and runs <= 3, f"{runs} {rep}"


def test_normalize_bounds_the_gain_it_gives():
    """A target the limiter cannot reach is answered with a bounded
    gain and a shortfall. The gain is one static gain: the floor rises
    by exactly it, so the bound on the gain is the bound on the floor.
    Negative control: the unbounded way (give the whole gain, then
    limit) reads 6 LU louder and puts the room 18 dB higher."""
    sr = 48000
    rng = np.random.default_rng(9)
    x = 0.1 * _talk(sr, 4.0) + _edges(
            10 ** (-70 / 20) * rng.standard_normal(4 * sr), sr)
    start = loud.integrated(x, sr)
    room = -1.0 - loud.true_peak_db(x, sr)

    def floor(v):
        # the quietest 20 ms blocks, as rulers.noise_floor_db has it
        pw = np.mean(v[:len(v) // 960 * 960].reshape(-1, 960) ** 2, axis=1)
        return 10 * np.log10(np.percentile(pw, 10))

    assert abs(floor(x) + 70.0) < 0.5, f"{floor(x)}"
    for ask in (room + 30.0, room + 60.0):
        (y, rep), runs = _limiter_runs(lambda t=start + ask:
                loud.normalize(x, sr, t, limit=True))
        cap = room + loud.NORM_DEEP_DB
        assert abs(rep["gain_db"] - cap) < 1e-9, f"{rep['gain_db']} {cap}"
        assert abs(rep["reduction_db"] - loud.NORM_DEEP_DB) < 0.01, f"{rep}"
        assert abs(floor(y) - floor(x) - rep["gain_db"]) < 0.3, f"{floor(y)}"
        assert rep["shortfall"] > 20.0 and rep["limited_by_peak"], f"{rep}"
        assert abs(rep["shortfall"] - (start + ask - rep["achieved"])) < 1e-9
        assert loud.true_peak_db(y, sr) <= -1.0 and runs <= 2, f"{runs}"
    _note("unreachable target: gain, floor rise, shortfall",
            f"{rep['gain_db']:.2f}, {floor(y) - floor(x):.2f}, "
            f"{rep['shortfall']:.1f}", f"gain = room + 12 = {cap:.2f}")
    wild = loud.limit(files.gain_db(x, room + 30.0), sr)
    assert floor(wild) - floor(y) > 15.0, f"{floor(wild)} {floor(y)}"
    # a nearer target is bounded by the make-up instead: 6 dB past the
    # peak, the gain stops at 3 dB over the plain one, half a decibel
    # short and 3 dB from the depth bound
    y, rep = loud.normalize(x, sr, start + room + 6.0, limit=True)
    assert abs(rep["gain_db"] - (room + 6.0 + 3.0)) < 1e-9, f"{rep}"
    assert rep["gain_db"] < cap - 2.9 and 0.3 < rep["shortfall"] < 0.8, \
        f"{rep}"
    assert (loud.NORM_PUSH_DB, loud.NORM_DEEP_DB) == (3.0, 12.0)
    # a target that is not a number is refused, not chased
    for bad in (float("inf"), float("-inf"), float("nan")):
        for kw in ({}, dict(limit=True)):
            try:
                loud.normalize(x, sr, bad, **kw)
            except ValueError as e:
                assert "finite" in str(e), f"{e}"
            else:
                raise AssertionError(f"normalize took a target of {bad}")


def test_normalize_modes_and_refusals():
    knock = _burst(0.12, hz=700.0, amp=0.1) * np.exp(
            -np.arange(int(0.12 * 48000)) / (0.02 * 48000))
    y, rep = loud.normalize(knock, 48000, -20.0, mode="short")
    assert abs(loud.short_loud(y, 48000) + 20.0) < 0.01, f"{rep}"
    assert rep["short"] is True and rep["mode"] == "short"
    line = _talk(48000, 3.5)
    y, rep = loud.normalize(line, 48000, -18.0, peak_db=-1.5,
            mode="speaker", limit=True)
    got = loud.small_speaker_loud(y, 48000, "phone_line")
    _note("normalize a line to -18 on phone_line, peak -1.5",
            f"{got:.3f}, peak {rep['peak_db']:.3f}", "-18 +/- 0.05, <= -1.5")
    assert abs(got + 18.0) < 0.05, f"{rep}"
    assert rep["peak_db"] <= -1.5, f"{rep}"
    y, rep = loud.normalize(np.stack([line, line], 1), 48000, -30.0,
            mode="speaker", profile="laptop_220")
    assert abs(rep["achieved"] + 30.0) < 0.01, f"{rep}"
    for x, kw in ((knock, {}), (np.zeros(48000), {}),
            (np.zeros(48000), dict(mode="short")),
            (line, dict(mode="rms"))):
        try:
            loud.normalize(x, 48000, -20.0, **kw)
        except ValueError:
            pass
        else:
            raise AssertionError(f"normalize accepted {len(x)}, {kw}")


# ------------------------------------------------------- small speakers

def test_phone_line_profile():
    """Known answer from the filters' closed forms at 1 kHz: 4th-order
    high-pass at 400 Hz, first-order low-pass at 9 kHz, and the ear's
    1 + 0.55 * (first-order high-pass at 1.5 kHz)."""
    amp, hz = 0.2, 1000.0
    x = amp * np.sin(2 * np.pi * hz * np.arange(2 * 48000) / 48000)
    hp = 1.0 / np.sqrt(1.0 + (400.0 / hz) ** 8)
    lp = 1.0 / np.sqrt(1.0 + (hz / 9000.0) ** 2)
    r = hz / 1500.0
    ear = abs(1.0 + 0.55 * 1j * r / (1.0 + 1j * r))
    want = 20 * np.log10(amp * hp * lp * ear) - 3.0103
    got = loud.small_speaker_loud(x, 48000, "phone_line")
    _note("phone_line, 1 kHz sine at 0.2", f"{got:.3f}", f"{want:.3f} +/- 0.05")
    assert abs(got - want) < 0.05, f"{got} {want}"
    # the loss is the speaker alone
    loss = loud.small_speaker_loss_db(x, 48000, "phone_line")
    assert abs(loss - 20 * np.log10(hp * lp)) < 0.05, f"{loss}"
    # the gate: pauses do not lower a line (negative: a plain mean does)
    gapped = np.concatenate([x, np.zeros(len(x))])
    g = loud.small_speaker_loud(gapped, 48000, "phone_line")
    plain = 10 * np.log10(np.mean(gapped ** 2))
    whole = 10 * np.log10(np.mean(x ** 2))
    _note("phone_line with half the clip silent: gated, plain mean shift",
            f"{g - got:+.3f}, {plain - whole:+.3f}", "0 +/- 0.1, -3.01")
    assert abs(g - got) < 0.1, f"{g} {got}"
    assert abs(plain - whole + 3.0103) < 0.01
    # the gate is a tenth of the MEAN of all blocks. A second at full
    # level, a second 12 dB down, two of silence: the mean block is
    # 0.266 of the loud one, the gate 0.027, and the quiet second
    # (0.063) counts: (1 + 0.063) / 2 = -2.74 dB. A gate at 0.3 of the
    # mean (0.080), or at a tenth of the loudest block (0.1), would
    # drop it and read 0.0
    one = x[:48000]
    three = np.concatenate([one, 10 ** (-12 / 20) * one, np.zeros(96000)])
    g3 = loud.small_speaker_loud(three, 48000, "phone_line") - got
    _note("phone_line: loud, 12 dB down, silence", f"{g3:+.3f}",
            "-2.74 +/- 0.15")
    assert abs(g3 - 10 * np.log10((1 + 10 ** -1.2) / 2)) < 0.15, f"{g3}"
    assert loud.PROFILES["phone_line"]["gate"] == 0.1
    assert loud.PROFILES["phone_line"]["limit_db"] is None
    # what lives under the corner is gone: 100 Hz loses 48 dB
    low = _edges(amp * np.sin(2 * np.pi * 100.0 * np.arange(96000) / 48000),
            48000, 0.2)
    lost = loud.small_speaker_loss_db(low, 48000, "phone_line")
    _note("phone_line loss at 100 Hz", round(lost, 2), "-48.16 +/- 0.2")
    assert abs(lost - 20 * np.log10(1 / np.sqrt(1 + 4.0 ** 8))) < 0.2, f"{lost}"
    # the reading does not depend on the rate the clip arrives at
    by_rate = {sr: loud.small_speaker_loud(_talk(sr, 3.0), sr, "phone_line")
            - 10 * np.log10(np.mean(_talk(sr, 3.0) ** 2))
            for sr in (48000, 44100, 24000)}
    tone24 = loud.small_speaker_loud(
            amp * np.sin(2 * np.pi * hz * np.arange(48000) / 24000), 24000)
    assert abs(tone24 - got) < 0.01, f"{tone24} {got}"
    # (the three speech-like clips are three syntheses, each with its
    # harmonics cut at its own Nyquist: 2.03, 1.97 and 2.16 dB)
    _note("phone_line re mean square, speech-like at 48/44.1/24 kHz",
            [round(v, 3) for v in by_rate.values()], "within 0.3 dB")
    assert np.ptp(list(by_rate.values())) < 0.3, f"{by_rate}"
    assert all(1.5 < v < 2.6 for v in by_rate.values()), f"{by_rate}"
    # negative control: the 24 kHz tone read as if it were at 48 kHz
    # is a 2 kHz tone to every filter, and reads 1 dB otherwise
    wrong = loud.small_speaker_loud(
            amp * np.sin(2 * np.pi * hz * np.arange(48000) / 24000), 48000)
    assert abs(wrong - got) > 0.5, f"{wrong} {got}"
    # no samples read as silence, as on every other ruler, and
    # normalize refuses them in its own words
    for sr in (48000, 44100):
        assert loud.small_speaker_loud(np.zeros(0), sr) == float("-inf")
    assert np.isnan(loud.small_speaker_loss_db(np.zeros(0), 48000,
            "phone_line"))
    try:
        loud.normalize(np.zeros(0), 48000, -20.0, mode="speaker")
    except ValueError as e:
        assert "no speaker reading" in str(e), f"{e}"
    else:
        raise AssertionError("normalize levelled an empty clip")
    # a short clip is one block; stereo is refused
    assert np.isfinite(loud.small_speaker_loud(x[:480], 48000))
    try:
        loud.small_speaker_loud(np.stack([x, x], 1), 48000, "phone_line")
    except ValueError:
        pass
    else:
        raise AssertionError("phone_line measured stereo")


def test_phone_knock_profile():
    """The speaker is (f/500)^4 / (1 + (f/500)^4) in power: a tone's
    loss is that number."""
    seen = {}
    for hz in (250.0, 500.0, 2000.0):
        x = _edges(0.3 * np.sin(2 * np.pi * hz * np.arange(48000) / 48000),
                48000)
        r = (hz / 500.0) ** 4
        want = 10 * np.log10(r / (1 + r))
        seen[hz] = loud.small_speaker_loss_db(x, 48000, "phone_knock")
        assert abs(seen[hz] - want) < 0.05, f"{hz}: {seen[hz]} vs {want}"
    _note("phone_knock loss at 250/500/2000 Hz",
            [round(v, 3) for v in seen.values()], "-12.30, -3.01, -0.02")
    # known answer for the reading itself: energy referred to 1 s
    x = 0.3 * np.sin(2 * np.pi * 4000.0 * np.arange(4800) / 48000)
    got = loud.small_speaker_loud(x, 48000, "phone_knock")
    assert abs(got - 10 * np.log10(0.045 * 0.1)) < 0.01, f"{got}"
    # a thump at 90 Hz fails the profile's limit, a knock at 900 passes
    t = np.arange(9600) / 48000
    limit = loud.PROFILES["phone_knock"]["limit_db"]
    thump = np.sin(2 * np.pi * 90 * t) * np.exp(-t / 0.03)
    knock = np.sin(2 * np.pi * 900 * t) * np.exp(-t / 0.01)
    lt = loud.small_speaker_loss_db(thump, 48000, "phone_knock")
    lk = loud.small_speaker_loss_db(knock, 48000, "phone_knock")
    _note("phone_knock loss: 90 Hz thump, 900 Hz knock",
            f"{lt:.2f}, {lk:.2f}", f"under and over {limit}")
    assert lt < limit < lk, f"{lt} {lk}"
    # the limit is -7: the loss of a tone at 353 Hz, so one at 330 Hz
    # is gone and one at 380 Hz is not
    assert limit == -7.0
    edge = {hz: loud.small_speaker_loss_db(_edges(0.3 * np.sin(2 * np.pi
            * hz * np.arange(48000) / 48000), 48000), 48000, "phone_knock")
            for hz in (330.0, 380.0)}
    assert edge[330.0] < limit - 0.5 and edge[380.0] > limit + 0.5, f"{edge}"
    # the same number at another rate, and for an odd length
    x44 = np.sin(2 * np.pi * 90 * np.arange(8821) / 44100) * np.exp(
            -np.arange(8821) / 44100 / 0.03)
    l44 = loud.small_speaker_loss_db(x44, 44100, "phone_knock")
    assert abs(l44 - lt) < 0.05, f"{l44} {lt}"
    # nothing wraps round the end of the clip (contract 2): the
    # speaker's ring is counted past the last sample, so silence
    # after a sound cut tight changes nothing. Known answer: the
    # speaker as a filter in time, a second-order Butterworth
    # high-pass at 500 Hz, run on into two seconds of silence
    sos = butter(2, 500.0, "high", fs=48000, output="sos")
    cuts = {"20 ms of 100 Hz": np.cos(2 * np.pi * 100 * np.arange(960)
                / 48000),
            "50 ms of 60 Hz": np.cos(2 * np.pi * 60 * np.arange(2400)
                / 48000),
            "a 2 ms pulse": np.ones(96), "one sample": np.ones(1)}
    seen = {}
    for name, v in cuts.items():
        tight = loud.small_speaker_loud(v, 48000, "phone_knock")
        padded = loud.small_speaker_loud(np.concatenate([v,
                np.zeros(96000)]), 48000, "phone_knock")
        ring = sosfilt(sos, np.concatenate([v, np.zeros(96000)]))
        want = 10 * np.log10(np.sum(ring ** 2) / 48000)
        seen[name] = round(tight, 2)
        assert abs(tight - padded) < 1e-6, f"{name}: {tight} {padded}"
        # the analogue response against its bilinear copy: 0.1 dB
        assert abs(tight - want) < 0.1, f"{name}: {tight} vs {want}"
        # negative control: the response laid on the clip's own
        # length is the filter run round a loop, and reads otherwise
        spec = np.abs(np.fft.rfft(v)) ** 2
        spec[1:len(spec) - (len(v) % 2 == 0)] *= 2.0
        r = (np.fft.rfftfreq(len(v), 1 / 48000) / 500.0) ** 4
        with np.errstate(divide="ignore"):
            loop = 10 * np.log10(np.sum(spec * r / (1 + r)) / len(v) / 48000)
        assert abs(loop - want) > 1.0, f"{name}: {loop} vs {want}"
    _note("phone_knock, clips cut tight", seen, "the filter's ring counted")
    assert loud.small_speaker_loud(np.zeros(0), 48000, "phone_knock") \
        == float("-inf")


def test_laptop_220_profile():
    """A 4th-order Butterworth high-pass at 220 Hz, read as the
    loudest K-weighted 400 ms: a tone at the corner loses 3.01 dB,
    an octave under it 24.1 dB, and the limit is -9."""
    seen = {}
    for hz in (110.0, 220.0, 1000.0):
        # slow edges: a tone switched on has a click the speaker keeps
        x = _edges(0.2 * np.sin(2 * np.pi * hz * np.arange(72000) / 48000),
                48000, 0.2)
        want = -10 * np.log10(1 + (220.0 / hz) ** 8)
        seen[hz] = loud.small_speaker_loss_db(x, 48000)
        assert abs(seen[hz] - want) < 0.05, f"{hz}: {seen[hz]} vs {want}"
    _note("laptop_220 loss at 110/220/1000 Hz",
            [round(v, 3) for v in seen.values()], "-24.10, -3.01, -0.00")
    limit = loud.PROFILES["laptop_220"]["limit_db"]
    assert limit == -9.0 and seen[110.0] < limit < seen[220.0]
    # identity: with nothing under the corner the speaker costs nothing
    x = sosfilt(butter(8, 2000.0, "high", fs=48000, output="sos"),
            _pink(48000, 1.0))
    assert abs(loud.small_speaker_loss_db(x, 48000)) < 0.01
    # the reading is LUFS and follows mono_as
    y = 0.2 * np.sin(2 * np.pi * 1000.0 * np.arange(48000) / 48000)
    a = loud.small_speaker_loud(y, 48000, "laptop_220")
    b = loud.small_speaker_loud(y, 48000, "laptop_220", mono_as="single")
    assert abs(a - loud.momentary_max(y, 48000)) < 0.01, f"{a}"
    assert abs(a - b - 3.0103) < 1e-6
    # ... on the 10 ms grid, so it belongs to the sound and not to its
    # place in the file (a meter's 100 ms grid spreads these by 0.4 dB)
    spread = [loud.small_speaker_loud(_burst(0.4, lead_s=lead, tail_s=0.5),
            48000, "laptop_220") for lead in (0.0, 0.037, 0.05, 0.081)]
    _note("laptop_220, 400 ms burst at four offsets: spread",
            f"{np.ptp(spread):.3f}", "< 0.11 dB")
    assert np.ptp(spread) < 0.11, f"{spread}"
    assert np.isnan(loud.small_speaker_loss_db(np.zeros(4800), 48000))
    # a dict in the profiles' form is a profile; a wrong name is refused
    mine = dict(loud.PROFILES["laptop_220"], hp=(4, 110.0))
    x = _edges(0.2 * np.sin(2 * np.pi * 110.0 * np.arange(72000) / 48000),
            48000, 0.2)
    assert abs(loud.small_speaker_loss_db(x, 48000, mine) + 3.0103) < 0.05
    for bad in ("phone", dict(measure="median")):
        try:
            loud.small_speaker_loud(x, 48000, bad)
        except ValueError:
            pass
        else:
            raise AssertionError(f"profile {bad!r} accepted")


def test_lufs_equal_is_not_phone_equal():
    """Why the profiles exist: two sounds levelled to the same LUFS,
    one of them living under 400 Hz, sit far apart on a phone."""
    sos = butter(4, 300.0, "low", fs=48000, output="sos")
    wall = sosfilt(sos, _talk(48000, 4.0))
    a, _ = loud.normalize(_talk(48000, 4.0), 48000, -23.0)
    b, _ = loud.normalize(wall, 48000, -23.0)
    gap = (loud.small_speaker_loud(a, 48000, "phone_line")
            - loud.small_speaker_loud(b, 48000, "phone_line"))
    _note("equal LUFS, one low-passed at 300 Hz: gap on phone_line",
            f"{gap:.2f} dB", "> 6 dB")
    assert abs(loud.integrated(a, 48000) - loud.integrated(b, 48000)) < 0.01
    assert gap > 6.0, f"{gap}"


# ----------------------------------------------------------- the oracle

def test_agrees_with_ffmpeg_ebur128():
    """An independent meter: ffmpeg's ebur128 filter on pink noise and
    on the speech-like signal at 48, 44.1 and 24 kHz, within 0.1 LU;
    true peak within 0.1 dB (ffmpeg prints one decimal)."""
    exe = _ffmpeg()
    seen = {}
    with tempfile.TemporaryDirectory() as d:
        for sr in (48000, 44100, 24000):
            for name, x in (("pink", _pink(sr)), ("talk", _talk(sr)),
                    ("stereo", np.stack([_pink(sr), _talk(sr)], 1))):
                ref_i, ref_p = _ebur128(exe, x, sr, d)
                # a meter reads a mono file as one channel
                got_i = loud.integrated(x, sr, "single")
                got_p = loud.true_peak_db(x, sr)
                seen[f"{name}@{sr}"] = (f"I {got_i:.3f} vs {ref_i:.3f}, "
                        f"TP {got_p:.2f} vs {ref_p:.1f}")
                assert abs(got_i - ref_i) < 0.1, f"{name} {sr}: {seen}"
                assert abs(got_p - ref_p) < 0.1, f"{name} {sr}: {seen}"
        # negative: the oracle can tell 0.5 LU
        ref_i, _ = _ebur128(exe, _pink(48000), 48000, d)
        off = loud.integrated(1.06 * _pink(48000), 48000, "single")
        assert abs(off - ref_i) > 0.4, f"{off} {ref_i}"
    for k, v in seen.items():
        _note(k, v, "0.1 LU, 0.1 dB")


def test_loud_imports_only_tier_0():
    """numpy, scipy and the standard library: nothing else."""
    tree = ast.parse(Path(loud.__file__).read_text())
    seen = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            seen |= {a.name.split(".")[0] for a in node.names}
        elif isinstance(node, ast.ImportFrom) and node.level == 0:
            seen.add(node.module.split(".")[0])
    assert seen <= ALLOWED, f"{seen - ALLOWED}"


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
