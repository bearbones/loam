#!/usr/bin/env python3
"""e100 — the loudness oracle: loam.mic.loud against ffmpeg's ebur128.

First experiment of the recorded-sound wing. Before any recording is
levelled by loud.py, loud.py is held against a meter it shares no
code with, on material where the answer is not obvious, at every
rate a recording or a game asset is likely to arrive at.

  1. THE CURVE AT EVERY RATE. BS.1770 prints its K-weighting for
     48 kHz only. k_sos() rebuilds the two filters from their
     analogue prototypes; the table shows how far each rate's
     response strays from the 48 kHz one, for this design and for
     the literal-numerator design libebur128 and ffmpeg share (they
     keep the table's 1, -2, 1 at every rate; pyloudnorm, like this
     design, rebuilds the numerator too). Below 22.05 kHz loud.py
     oversamples by a whole factor to 48 kHz or past it instead.
  2. THE ORACLE. Integrated loudness and true peak, loam beside
     ffmpeg, for seven rates and seven materials: a sine sweep at
     three levels, pink noise, noise bursts, a synthetic singing
     voice (loam.voice.sing), and a sparse signal that leans on
     both gates. A third column is a referee for when the two
     differ: the same clip resampled to 48 kHz and read with the
     standard's own table. The referee is loam's own resampler
     (files.resample), so it is a check that loam agrees with
     itself across rates and not a second opinion: ffmpeg is the
     independent meter. It only binds where the clip fits under
     0.45 of both rates (the sweeps up to 48 kHz, the voice
     anywhere), and it says nothing at 48 kHz, where it is the same
     reading twice: those rows are left out of its check.
     files.resample gives up the band from 0.45 to 0.5 of the lower
     rate, which on noise that fills the band is 0.1 LU, and going
     down from 96 kHz it removes everything above 21.6 kHz.
  2b. NOISE AT LOW RATES. The clips above cannot tell how loud.py
     gets from 8 or 16 kHz up to a rate the K curve is good at: a
     sweep to 0.4 sr never reaches the band an interpolator shapes.
     White noise does. Each clip is read by loam, by ffmpeg, and
     as its exact band-limited copy at a whole multiple of the rate
     (FFT interpolation: nothing lost, nothing added); a fourth
     column shows what going up through files.resample would read.
  3. DURATION. Pink noise from 0.5 s to 30 s: both meters, and the
     `short` flag.
  4. WHY INTEGRATED LOUDNESS MISLEADS ON SHORT SOUNDS. The measure
     averages 400 ms blocks. A 1 kHz burst at one fixed level, from
     10 ms to 2 s: no reading at all on its own under 400 ms, and
     inside silence a reading that climbs 16 dB with the burst's
     length while its level never changes. Then one 30 ms click
     moved through the file in 12.5 ms steps: the integrated
     reading moves with it. short_loud() and event_energy() beside
     each: the first reads the level once the sound is 200 ms long,
     the second reads equal for equal energy at any length, and
     neither cares where the sound sits. Last, a 400 ms burst on a
     meter's 100 ms grid against momentary_max()'s 10 ms steps.

The readings are written to <outdir>/e100/readings.json. Without the
ffmpeg binary parts 2 and 3 print loam's columns only and say so.

A third meter joins part 2 when the pyebur128 package can be
imported: libebur128 itself through its Python binding, integrated
loudness and true peak (four times oversampled under 96 kHz). It is
no part of loam and is never imported under loam/; without it the
column is left out and nothing else changes.

    python3 experiments/e100_loudness_oracle.py [outdir]
    uv run --no-project --with numpy --with scipy --with pyebur128 \
        python experiments/e100_loudness_oracle.py [outdir]
"""

import json
import os
import re
import subprocess
import sys
import tempfile

# loam.voice.sing smooths its tracks with very long direct
# convolutions, each output sample a BLAS call: on a machine busy
# with other work a many-threaded BLAS pool turns one second of that
# into minutes. One thread is faster here whatever the load.
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import numpy as np
from scipy.signal import resample as fft_resample
from scipy.signal import sosfreqz

sys.path.insert(0, os.path.dirname(os.path.dirname(
        os.path.abspath(__file__))))
from loam import SR, voice
from loam.mic import MissingBackend, files, loud

outdir = sys.argv[1] if len(sys.argv) > 1 else "render"
ex = os.path.join(outdir, "e100")
files.guard_out(ex)     # the wing writes under render/ or outside the tree
os.makedirs(ex, exist_ok=True)
fails = []
readings = {}

RATES = (16000, 22050, 24000, 32000, 44100, 48000, 96000)
LOW_RATES = (8000, 11025, 16000)    # read through an oversampled copy


def check(name, cond, detail):
    print(f"  {'PASS' if cond else 'FAIL'} {name}: {detail}")
    if not cond:
        fails.append(name)


try:
    FFMPEG = files.need("ffmpeg")
except MissingBackend as e:
    FFMPEG = None
    print(f"NOTE: {e}\n      ffmpeg columns are left empty.")


try:
    import pyebur128
except ImportError:
    pyebur128 = None
    print("NOTE: pyebur128 is not installed; its column is left out.")


def lib128(x, sr):
    """(integrated LUFS, true peak dBTP) by libebur128, one channel,
    or (nan, nan) without the pyebur128 package."""
    if pyebur128 is None:
        return float("nan"), float("nan")
    mode = pyebur128.MeasurementMode
    st = pyebur128.R128State(1, sr, mode.MODE_I | mode.MODE_TRUE_PEAK)
    st.add_frames(np.ascontiguousarray(x, dtype=np.float64), len(x))
    with np.errstate(divide="ignore"):
        peak = 20.0 * np.log10(pyebur128.get_true_peak(st, 0))
    return float(pyebur128.get_loudness_global(st)), float(peak)


def ebur128(x, sr, tmp):
    """(integrated LUFS to 0.001, true peak dBFS to 0.1) by ffmpeg, or
    (nan, nan) without it. A mono file is read as one channel."""
    if FFMPEG is None:
        return float("nan"), float("nan")
    path = os.path.join(tmp, "clip.wav")
    files.write(path, x, sr, bits=32)
    r = subprocess.run([FFMPEG, "-nostdin", "-hide_banner", "-i", path,
            "-af", "ebur128=peak=true:metadata=1,"
            "ametadata=mode=print:file=-", "-f", "null", "-"],
            capture_output=True, check=True)
    lufs = re.findall(r"lavfi\.r128\.I=(-?[\d.]+)", r.stdout.decode())
    peak = re.findall(r"Peak:\s+(-?[\d.]+) dBFS", r.stderr.decode())
    return (float(lufs[-1]) if lufs else float("nan"),
            float(peak[-1]) if peak else float("nan"))


# ------------------------------------------------------------ materials

def edges(x, sr, s=0.01):
    k = int(s * sr)
    r = 0.5 - 0.5 * np.cos(np.pi * np.arange(k) / k)
    y = np.array(x, dtype=np.float64)
    y[:k] *= r
    y[-k:] *= r[::-1]
    return y


def pink(sr, secs, seed=0, rms=0.05):
    n = int(sr * secs)
    spec = np.fft.rfft(np.random.default_rng(seed).standard_normal(n))
    f = np.fft.rfftfreq(n, 1.0 / sr)
    spec[1:] /= np.sqrt(f[1:])
    spec[0] = 0.0
    x = np.fft.irfft(spec, n)
    return x * rms / np.sqrt(np.mean(x * x))


def sweep(sr, peak_db, secs=5.0):
    """Log sweep from 50 Hz to 0.4 sr: every part of the K curve a
    file at this rate can hold, none of it at Nyquist."""
    t = np.arange(int(sr * secs)) / sr
    f0, f1 = 50.0, 0.4 * sr
    k = np.log(f1 / f0)
    ph = 2 * np.pi * f0 * secs / k * (np.exp(t / secs * k) - 1.0)
    return edges(10.0 ** (peak_db / 20.0) * np.sin(ph), sr)


def bursts(sr, secs=5.0):
    """100 ms of pink noise every half second, alternating two levels
    12 dB apart."""
    x = pink(sr, secs, seed=2, rms=0.1)
    env = np.zeros(len(x))
    for i, t0 in enumerate(np.arange(0.1, secs - 0.2, 0.5)):
        a = int(t0 * sr)
        b = a + int(0.1 * sr)
        env[a:b] = np.hanning(b - a) ** 0.25 * (1.0 if i % 2 else 0.25)
    return x * env


def sparse(sr):
    """One second of programme, four of near silence around -75 LUFS,
    one second 14 dB down: the absolute gate must drop the middle
    BEFORE the relative gate is set, and the relative gate must then
    drop the last second."""
    p = pink(sr, 6.0, seed=3, rms=0.1)
    g = np.concatenate([np.ones(sr), np.full(4 * sr, 10 ** (-52 / 20)),
            np.full(sr, 10 ** (-14 / 20))])
    return p * g


_sung = {}


def sung(sr):
    """loam's own singing voice, made at loam's rate and taken to sr
    with files.resample."""
    if "x" not in _sung:
        x = voice.sing([(57, 1.0, "ah"), (60, 1.0, ("ah", "ee")),
                (55, 1.5, "oh")], bpm=120, seed=4)
        _sung["x"] = 0.25 * x / np.abs(x).max()
    return files.resample(_sung["x"], SR, sr)


MATERIALS = (
    ("sweep -12", lambda sr: sweep(sr, -12.0)),
    ("sweep -30", lambda sr: sweep(sr, -30.0)),
    ("sweep -50", lambda sr: sweep(sr, -50.0)),
    ("pink", lambda sr: pink(sr, 6.0)),
    ("bursts", bursts),
    ("sung voice", sung),
    ("sparse", sparse),
)


def gain_db(sos, sr, f):
    _, h = sosfreqz(sos, worN=2 * np.pi * f / sr)
    return 20 * np.log10(np.abs(h))


# ------------------------------------------- 1. the curve at every rate

print("== 1. K-weighting at every rate, against the 48 kHz response ==")
print("   (largest departure, dB, from 20 Hz to min(20 kHz, 0.45 sr))")
print(f"   {'rate':>7} {'this design':>12} {'literal numerator':>18}  "
        "measured as")
ref = np.array(loud.K_TABLE_48K)
table_dev = float(np.abs(loud.k_sos(48000) - ref).max())
curve = {}
for sr in RATES:
    f = np.geomspace(20.0, min(20000.0, 0.45 * sr), 2000)
    base = gain_db(ref, 48000, f)
    ours = loud.k_sos(sr)
    plain = ours.copy()
    plain[1, :3] = (1.0, -2.0, 1.0)
    d_ours = float(np.abs(gain_db(ours, sr, f) - base).max())
    d_plain = float(np.abs(gain_db(plain, sr, f) - base).max())
    curve[sr] = (d_ours, d_plain)
    how = "designed" if sr >= loud.K_MIN_SR else "oversampled to 48 kHz"
    print(f"   {sr:>7} {d_ours:>12.4f} {d_plain:>18.4f}  {how}")
readings["k_curve_db"] = {str(k): v for k, v in curve.items()}
check("48 kHz coefficients are the standard's table",
        table_dev < 1e-6, f"largest difference {table_dev:.1e}")
native = [sr for sr in RATES if sr >= loud.K_MIN_SR]
check("designed rates stay within 0.045 dB of the 48 kHz curve",
        all(curve[sr][0] < 0.045 for sr in native),
        ", ".join(f"{sr}: {curve[sr][0]:.4f}" for sr in native))
check("scaling the high-pass numerator beats the literal one at every rate",
        all(curve[sr][0] <= curve[sr][1] for sr in RATES),
        f"worst literal {max(v[1] for v in curve.values()):.3f} dB, "
        f"worst scaled {max(v[0] for v in curve.values()):.3f} dB")
check("a native design at 16 kHz would be outside 0.045 dB (so: go up)",
        curve[16000][0] > 0.045, f"{curve[16000][0]:.4f} dB")

# ------------------------------------------------------ 2. the oracle

print("\n== 2. integrated loudness (LUFS) and true peak (dBTP) ==")
print("   loam read as one channel, as a meter reads a mono file;")
print("   'via 48k' = the clip resampled to 48 kHz by files.resample,")
print("   standard's table: loam against itself, not a second opinion.")
print("   It binds for the sweeps (under 48 kHz) and the voice, which fit")
print("   under 0.45 of both rates; noise loses its top band on the way")
head = (f"   {'material':<11}{'rate':>6} | {'loam':>8} {'ffmpeg':>8} "
        f"{'diff':>6} | {'via 48k':>8} {'loam-':>6} {'ffmpeg-':>7} | "
        f"{'loam TP':>7} {'ffmpeg':>6} {'diff':>6}")
if pyebur128 is not None:
    head += f" | {'lib128':>8} {'diff':>6} {'TP':>7} {'diff':>6}"
print(head)
rows = []
with tempfile.TemporaryDirectory(dir=ex) as tmp:
    for name, make in MATERIALS:
        for sr in RATES:
            x = make(sr)
            got = loud.integrated(x, sr, "single")
            peak = loud.true_peak_db(x, sr)
            ff_i, ff_p = ebur128(x, sr, tmp)
            via = loud.integrated(files.resample(x, sr, 48000), 48000,
                    "single")
            lb_i, lb_p = lib128(x, sr)
            rows.append(dict(material=name, sr=sr, loam=got, ffmpeg=ff_i,
                    via48k=via, loam_tp=peak, ffmpeg_tp=ff_p, lib128=lb_i,
                    lib128_tp=lb_p))
            line = (f"   {name:<11}{sr:>6} | {got:>8.3f} {ff_i:>8.3f} "
                    f"{got - ff_i:>+6.3f} | {via:>8.3f} {got - via:>+6.3f} "
                    f"{ff_i - via:>+7.3f} | {peak:>7.2f} {ff_p:>6.1f} "
                    f"{peak - ff_p:>+6.2f}")
            if pyebur128 is not None:
                line += (f" | {lb_i:>8.3f} {got - lb_i:>+6.3f} "
                        f"{lb_p:>7.2f} {peak - lb_p:>+6.2f}")
            print(line)

    # ----------------------------------------- 2b. noise at low rates
    print("\n== 2b. white noise at low rates (LUFS, one channel) ==")
    print("   'exact' = the band-limited copy at a whole multiple of the")
    print("   rate, FFT-interpolated; 'resample' = up through files.resample")
    print(f"   {'rate':>6} | {'loam':>8} {'exact':>8} {'diff':>6} | "
            f"{'ffmpeg':>8} {'diff':>6} | {'resample':>8} {'diff':>6}")
    lows = []
    for sr in LOW_RATES:
        x = edges(0.05 * np.random.default_rng(sr).standard_normal(6 * sr),
                sr, 0.05)
        up = -(-48000 // sr)
        got = loud.integrated(x, sr, "single")
        exact = loud.integrated(fft_resample(x, up * len(x)), up * sr,
                "single")
        ff_i, _ = ebur128(x, sr, tmp)
        thin = loud.integrated(files.resample(x, sr, 48000), 48000, "single")
        lows.append(dict(sr=sr, loam=got, exact=exact, ffmpeg=ff_i,
                via_resample=thin))
        print(f"   {sr:>6} | {got:>8.3f} {exact:>8.3f} {got - exact:>+6.3f} | "
                f"{ff_i:>8.3f} {got - ff_i:>+6.3f} | {thin:>8.3f} "
                f"{thin - exact:>+6.3f}")

    # ------------------------------------------------- 3. duration
    print("\n== 3. duration: pink noise at 48 kHz ==")
    print(f"   {'secs':>6} {'loam':>8} {'ffmpeg':>8} {'diff':>6} "
            f"{'blocks':>6} {'short':>6}")
    long = pink(48000, 30.0, seed=5)
    durs = []
    for secs in (0.3, 0.5, 1.0, 3.0, 10.0, 30.0):
        x = long[:int(secs * 48000)]
        rep = loud.integrated_report(x, 48000, "single")
        ff_i, _ = ebur128(x, 48000, tmp)
        durs.append(dict(secs=secs, loam=rep["lufs"], ffmpeg=ff_i,
                blocks=rep["blocks"], short=rep["short"]))
        print(f"   {secs:>6.1f} {rep['lufs']:>8.3f} {ff_i:>8.3f} "
                f"{rep['lufs'] - ff_i:>+6.3f} {rep['blocks']:>6} "
                f"{str(rep['short']):>6}")
readings["oracle"] = rows
readings["low_rate_noise"] = lows
readings["durations"] = durs

def fits(r):
    """The clip holds nothing above 0.45 of its rate or of 48 kHz."""
    return r["material"] == "sung voice" or (
            r["material"].startswith("sweep") and r["sr"] <= 48000)


band = [r for r in rows if fits(r)]
# at 48 kHz the referee is the same reading twice and cannot fail
bound = [r for r in band if r["sr"] != 48000]
by_ref = max(abs(r["loam"] - r["via48k"]) for r in bound)
check("loam at every other rate agrees with its own 48 kHz reading of the "
        "same clip (band-limited clips)", by_ref < 0.01,
        f"largest difference {by_ref:.4f} LU over {len(bound)} clips")
off = [r["loam"] - r["exact"] for r in lows]
check("white noise at 8, 11.025 and 16 kHz reads within 0.1 LU of its "
        "exact band-limited copy", max(abs(v) for v in off) < 0.1,
        ", ".join(f"{r['sr']}: {v:+.3f}" for r, v in zip(lows, off,
        strict=True)))
thin = [r["via_resample"] - r["exact"] for r in lows]
check("going up through files.resample would read it 0.3 LU low or more "
        "(why k_weight does not)", max(thin) < -0.3,
        ", ".join(f"{r['sr']}: {v:+.3f}" for r, v in zip(lows, thin,
        strict=True)))
levels = {sr: [r["loam"] for r in rows if r["sr"] == sr
        and r["material"].startswith("sweep")] for sr in RATES}
step = max(max(abs(v[0] - v[1] - 18.0), abs(v[1] - v[2] - 20.0))
        for v in levels.values())
check("the reading follows level exactly (sweeps 18 and 20 dB apart)",
        step < 1e-6, f"largest departure {step:.1e} dB")
if FFMPEG is not None:
    top = [r for r in rows if r["sr"] >= loud.K_MIN_SR]
    worst = max(top, key=lambda r: abs(r["loam"] - r["ffmpeg"]))
    check("within 0.1 LU of ffmpeg from 22.05 kHz up",
            abs(worst["loam"] - worst["ffmpeg"]) < 0.1,
            f"worst {worst['loam'] - worst['ffmpeg']:+.3f} LU "
            f"({worst['material']} at {worst['sr']})")
    hi = [r for r in rows if r["sr"] in (44100, 48000)]
    worst = max(hi, key=lambda r: abs(r["loam"] - r["ffmpeg"]))
    check("within 0.01 LU of ffmpeg at 44.1 and 48 kHz",
            abs(worst["loam"] - worst["ffmpeg"]) < 0.01,
            f"worst {worst['loam'] - worst['ffmpeg']:+.3f} LU "
            f"({worst['material']} at {worst['sr']})")
    # who is right where they differ: distance from the 48 kHz reading,
    # at the rates loam designs for rather than resamples
    mid = [r for r in band if loud.K_MIN_SR <= r["sr"] < 44100]
    ours = max(abs(r["loam"] - r["via48k"]) for r in mid)
    theirs = max(abs(r["ffmpeg"] - r["via48k"]) for r in mid)
    check("from 22.05 to 32 kHz loam sits closer to the 48 kHz reading "
            "than ffmpeg does", ours < 0.01 < theirs,
            f"loam within {ours:.3f} LU, ffmpeg within {theirs:.3f} LU "
            "(its high-pass numerator is the 48 kHz one at every rate)")
    low = [r for r in rows if r["sr"] < loud.K_MIN_SR]
    tight = max(abs(r["loam"] - r["ffmpeg"]) for r in low if fits(r))
    full = max(abs(r["loam"] - r["ffmpeg"]) for r in low)
    check("at 16 kHz, where loam oversamples and ffmpeg designs natively, "
            "they stay within 0.1 LU on band-limited clips and 0.25 LU "
            "on noise", tight < 0.1 and full < 0.25,
            f"{tight:.3f} LU and {full:.3f} LU")
    near = max(abs(r["loam"] - r["ffmpeg"]) for r in lows)
    check("on white noise at 8 to 16 kHz loam and ffmpeg stay within "
            "0.5 LU", near < 0.5,
            ", ".join(f"{r['sr']}: {r['loam'] - r['ffmpeg']:+.3f}"
            for r in lows))
    worst = max(rows, key=lambda r: abs(r["loam_tp"] - r["ffmpeg_tp"]))
    check("true peak within 0.15 dB of ffmpeg (which prints 0.1 dB steps)",
            abs(worst["loam_tp"] - worst["ffmpeg_tp"]) < 0.15,
            f"worst {worst['loam_tp'] - worst['ffmpeg_tp']:+.2f} dB "
            f"({worst['material']} at {worst['sr']})")
    over = [d for d in durs if d["secs"] >= 0.5]
    worst = max(abs(d["loam"] - d["ffmpeg"]) for d in over)
    check("within 0.1 LU of ffmpeg at every duration from 0.5 s",
            worst < 0.1, f"largest difference {worst:.3f} LU")
if pyebur128 is not None:
    hi = [r for r in rows if r["sr"] in (44100, 48000)]
    worst = max(hi, key=lambda r: abs(r["loam"] - r["lib128"]))
    check("within 0.01 LU of libebur128 at 44.1 and 48 kHz",
            abs(worst["loam"] - worst["lib128"]) < 0.01,
            f"worst {worst['loam'] - worst['lib128']:+.4f} LU "
            f"({worst['material']} at {worst['sr']})")
    top = [r for r in rows if r["sr"] >= loud.K_MIN_SR]
    worst = max(top, key=lambda r: abs(r["loam"] - r["lib128"]))
    check("within 0.1 LU of libebur128 from 22.05 kHz up",
            abs(worst["loam"] - worst["lib128"]) < 0.1,
            f"worst {worst['loam'] - worst['lib128']:+.3f} LU "
            f"({worst['material']} at {worst['sr']})")
    worst = max(rows, key=lambda r: abs(r["loam_tp"] - r["lib128_tp"]))
    print(f"   true peak against libebur128: worst "
            f"{worst['loam_tp'] - worst['lib128_tp']:+.3f} dB "
            f"({worst['material']} at {worst['sr']})")
    if FFMPEG is not None:
        pair = max(abs(r["ffmpeg"] - r["lib128"]) for r in rows)
        print(f"   ffmpeg against libebur128, integrated: within "
                f"{pair:.3f} LU over {len(rows)} clips")
noise = [r for r in rows if not fits(r) and loud.K_MIN_SR <= r["sr"] < 48000]
drop = [r["loam"] - r["via48k"] for r in noise]
check("the resampler's lost band shows on full-band noise: the 48 kHz "
        "copy reads lower, by under 0.11 LU", 0.05 < min(drop)
        and max(drop) < 0.11,
        f"{min(drop):+.3f} to {max(drop):+.3f} LU over {len(noise)} clips "
        "from 22.05 to 44.1 kHz")
check("under 400 ms there is no integrated reading; under 3 s it is "
        "flagged short",
        bool(np.isnan(durs[0]["loam"])) and [d["short"] for d in durs] == [
            True, True, True, False, False, False],
        f"0.3 s reads {durs[0]['loam']}; short flags "
        f"{[d['short'] for d in durs]}")
spread = max(d["loam"] for d in durs[1:]) - min(d["loam"] for d in durs[1:])
print(f"   the same noise reads {spread:.2f} LU apart between 0.5 s and "
        "30 s of it")

# ------------------------------- 4. why integrated misleads when short

print("\n== 4. short sounds: a 1 kHz burst at ONE level, by length ==")
print("   (48 kHz, peak -20 dBFS, both speakers; 'in silence' = with")
print("   0.5 s before and 1.5 s after)")
print(f"   {'ms':>5} | {'integrated':>10} {'in silence':>10} | "
        f"{'momentary':>9} {'short_loud':>10} {'event_energy':>12}")
amp = 10.0 ** (-20.0 / 20.0)
by_len = []
for ms in (10, 30, 100, 200, 400, 800, 2000):
    n = int(ms * 48)
    b = edges(amp * np.sin(2 * np.pi * 1000.0 * np.arange(n) / 48000),
            48000, 0.001)
    held = np.concatenate([np.zeros(24000), b, np.zeros(72000)])
    row = dict(ms=ms, alone=loud.integrated(b, 48000),
            in_silence=loud.integrated(held, 48000),
            momentary=loud.momentary_max(b, 48000),
            short=loud.short_loud(b, 48000),
            energy=loud.event_energy(b, 48000),
            short_in_silence=loud.short_loud(held, 48000),
            energy_in_silence=loud.event_energy(held, 48000))
    by_len.append(row)
    print(f"   {ms:>5} | {row['alone']:>10.2f} {row['in_silence']:>10.2f} | "
            f"{row['momentary']:>9.2f} {row['short']:>10.2f} "
            f"{row['energy']:>12.2f}")
readings["burst_by_length"] = by_len
steady = by_len[-1]["alone"]
check("a burst under 400 ms has no integrated reading of its own",
        all(np.isnan(r["alone"]) for r in by_len if r["ms"] < 400),
        f"{[r['alone'] for r in by_len if r['ms'] < 400]}")
rise = by_len[4]["in_silence"] - by_len[0]["in_silence"]
check("in silence, integrated climbs with length though the level is fixed",
        rise > 14.0, f"10 ms reads {rise:.1f} LU under 400 ms "
        "(pure energy: 16.0)")
late = [r["short"] for r in by_len if r["ms"] >= 200]
check("short_loud reads the level within 1 dB from 200 ms up",
        max(late) - min(late) < 1.0 and abs(max(late) - steady) < 0.1,
        f"{[round(v, 2) for v in late]} against steady {steady:.2f}")
mom = [r["momentary"] for r in by_len if 200 <= r["ms"] <= 800]
check("the 400 ms block does not (200, 400, 800 ms)",
        max(mom) - min(mom) > 2.5, f"{[round(v, 2) for v in mom]}")
under = steady - by_len[-1]["in_silence"]
check("even a 2 s sound in silence reads under its level: the blocks "
        "straddling its ends count", under > 0.5,
        f"{under:.2f} LU under")
same = max(max(abs(r["short"] - r["short_in_silence"]),
        abs(r["energy"] - r["energy_in_silence"])) for r in by_len)
check("silence around the sound changes neither short_loud nor "
        "event_energy", same < 1e-6, f"largest change {same:.1e} dB")

print("\n   equal ENERGY, different lengths (1 kHz, 1e-3 FS^2 s):")
print(f"   {'ms':>5} | {'level dB':>8} {'in silence':>10} "
        f"{'short_loud':>10} {'event_energy':>12}")
eq = []
for ms in (10, 30, 100, 300):
    n = int(ms * 48)
    b = edges(np.sin(2 * np.pi * 1000.0 * np.arange(n) / 48000), 48000,
            0.001)
    b *= np.sqrt(1e-3 * 48000 / np.sum(b * b))
    held = np.concatenate([np.zeros(24000), b, np.zeros(72000)])
    row = dict(ms=ms, level=10 * np.log10(np.mean(b * b)),
            in_silence=loud.integrated(held, 48000),
            short=loud.short_loud(b, 48000),
            energy=loud.event_energy(b, 48000))
    eq.append(row)
    print(f"   {ms:>5} | {row['level']:>8.2f} {row['in_silence']:>10.2f} "
            f"{row['short']:>10.2f} {row['energy']:>12.2f}")
readings["equal_energy"] = eq
ev = [r["energy"] for r in eq[:3]]
check("event_energy is equal for equal energy at 10, 30 and 100 ms",
        max(ev) - min(ev) < 0.2, f"{[round(v, 3) for v in ev]}")
sh = [r["short"] for r in eq]
check("short_loud agrees under 50 ms and leaves energy for level by 300 ms",
        abs(sh[0] - sh[1]) < 0.5 and sh[0] - sh[3] > 3.0,
        f"{[round(v, 2) for v in sh]}")

print("\n   one 30 ms click (2 kHz) moved through 1.5 s of silence:")
click = edges(0.5 * np.sin(2 * np.pi * 2000.0 * np.arange(1440) / 48000),
        48000, 0.001)
moved = []
for lead_ms in np.arange(400.0, 500.0, 12.5):
    x = np.concatenate([np.zeros(int(lead_ms * 48)), click,
            np.zeros(48000)])
    moved.append(dict(lead_ms=float(lead_ms),
            integrated=loud.integrated(x, 48000),
            short=loud.short_loud(x, 48000),
            energy=loud.event_energy(x, 48000)))
readings["click_by_place"] = moved
for key, label in (("integrated", "integrated"),
        ("short", "short_loud"), ("energy", "event_energy")):
    v = [m[key] for m in moved]
    print(f"   {label:<28} {min(v):>8.2f} .. {max(v):>8.2f}  "
            f"spread {max(v) - min(v):.3f} dB")
v = [m["integrated"] for m in moved]
check("the integrated reading of a click depends on where it sits",
        max(v) - min(v) > 0.3, f"spread {max(v) - min(v):.2f} LU over "
        "eight places 12.5 ms apart")
calm = max(max(m[k] for m in moved) - min(m[k] for m in moved)
        for k in ("short", "energy"))
check("short_loud and event_energy do not", calm < 1e-6,
        f"spread {calm:.1e} dB")

print("\n   a 400 ms burst moved the same way, loudest 400 ms:")
tone = edges(amp * np.sin(2 * np.pi * 1000.0 * np.arange(19200) / 48000),
        48000, 0.001)
grid, fine = [], []
for lead_ms in np.arange(400.0, 500.0, 12.5):
    x = np.concatenate([np.zeros(int(lead_ms * 48)), tone, np.zeros(48000)])
    grid.append(loud.momentary_max(x, 48000, hop_s=0.1))
    fine.append(loud.momentary_max(x, 48000))
readings["block_by_place"] = dict(grid=grid, fine=fine)
print(f"   {'on a 100 ms grid':<28} {min(grid):>8.2f} .. {max(grid):>8.2f}  "
        f"spread {max(grid) - min(grid):.3f} dB")
print(f"   {'in 10 ms steps':<28} {min(fine):>8.2f} .. {max(fine):>8.2f}  "
        f"spread {max(fine) - min(fine):.3f} dB")
check("momentary_max in 10 ms steps belongs to the sound, a 100 ms grid "
        "to its place", max(fine) - min(fine) < 0.11 < 0.4
        < max(grid) - min(grid),
        f"{max(fine) - min(fine):.3f} dB against "
        f"{max(grid) - min(grid):.3f} dB")


def plain(v):
    """JSON has no NaN: a reading that does not exist is null."""
    if isinstance(v, dict):
        return {k: plain(u) for k, u in v.items()}
    if isinstance(v, (list, tuple)):
        return [plain(u) for u in v]
    if isinstance(v, (float, np.floating)):
        return float(v) if np.isfinite(v) else None
    return bool(v) if isinstance(v, np.bool_) else v


with open(os.path.join(ex, "readings.json"), "w") as fh:
    json.dump(plain(readings), fh, indent=1, allow_nan=False)

if fails:
    print("FAILED RULERS:", fails)
    sys.exit(1)
print("ALL RULERS PASS")
