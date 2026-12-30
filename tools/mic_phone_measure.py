"""Measure a phone's own speaker: a test signal, and what a recording
of it says.

    python3 tools/mic_phone_measure.py make OUT.wav [--seed N] [--force]
    python3 tools/mic_phone_measure.py analyse REC [--mono HOW] [--seed N]

loam.mic.phone reads a sound through tabulated curves of other
people's phones. This tool makes a curve of one's own, in the same
form. make writes a 24-second test file. Play it on the phone, a
measurement microphone some 20 cm from the screen in an ordinary
room, record at 44.1 kHz or more, and analyse prints the phone's
response in the 23 bands of phone.BANDS_HZ as JSON: `curve` is an
entry in the form of phone.CURVES and goes to phone.speaker() or
phone.loss() as it is.

The test file, at 48 kHz:

    0.5 s   a click, 1 ms long
    1.0 s   an exponential sweep, 100 Hz to 20 kHz in 5 s
    6.5 s   a second click
    7.0 s   6.5 s of silence, which is where the room is read
    13.5 s  pink noise, 3 s at -30 dBFS, then at -20 and at -12

What analyse does with a recording of it:

1. Refuses a clipped recording (flat tops, rulers.clipped_runs).
   Finds the sweep by one tenth of a second of it, then the two
   clicks half a second to each side.
2. The phone played by its clock and the recorder kept its own. The
   clicks are 6 s apart in the file; the recording is resampled
   (files.warp) so that they are 6 s apart in it too. The spacing
   is read from the correlation of the two clicks, and a recording
   whose clicks are missing, or buried in the room, or more than
   10 ms off their spacing (1667 parts per million) is refused: a
   clock offset read from noise would be applied all the same.
3. Divides the sweep out of the recording, which leaves the impulse
   response of phone, room and microphone together.
4. Reads that response twice. Through a gate from 0.5 ms before its
   peak to 5 ms after, which shuts out every reflection that
   arrives later, and so is blind below about 600 Hz. And through a
   window of 150 ms, which sees down to 150 Hz and holds the room
   with it. The long window is moved to the gate's level between
   600 Hz and 1.2 kHz; under 600 Hz the curve is the long window's,
   above 1.2 kHz the gate's, between them their mean.
5. Does the same to the silent stretch, and drops every band that
   does not stand 10 dB over the room (None in the JSON, a band not
   measured to phone.curve_db). Between 600 Hz and 1.2 kHz a band
   must stand over the room in both readings, and only such bands
   set the long window's level.
6. Sets the mean of the seven bands from 1 to 4 kHz to 0, as each
   phone's gains were before the tables were made of them (the
   median `typical` is then at -0.03 dB there, the quartiles
   `thin` and `full` at -1.00 and +1.21).

`runs` is a second reading, from the three stretches of pink noise:
the band levels of each against the file's own, as a third-octave
analyser reads a speaker, room included and each run's level from
1 to 4 kHz taken out as `gain_db`. A phone that plays every level
alike gives three equal curves and three equal gains; one that
turns its bass down as the level goes up shows it there, and so
would a recorder that clipped, which is why such a recording is
refused.

How close it comes on simulated recordings of a known curve (a slow
clock, a delay, a noisy room, a reflection) is stated in analyse()'s
docstring and pinned by tools/test_mic_phone.py.

Nothing printed names a file, a path or a time: a recording goes by
the sha12 of its samples. make writes through files.write, so not
into the work tree outside render/.
"""

import argparse
import json
import os
import sys
from functools import lru_cache
from pathlib import Path

import numpy as np
from scipy.fft import irfft, next_fast_len, rfft, rfftfreq
from scipy.signal import butter, sosfilt

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from loam.mic import __main__ as cli  # noqa: E402
from loam.mic import files, phone, rulers  # noqa: E402

SR = 48000          # the rate of the test file
CLICK_S = 0.001     # each click: a pulse this long
CLICK_AMP = 0.5     # ... at this height
GAP_S = 0.5         # before a click, click to sweep, and between runs
SWEEP_S = 5.0
SWEEP_HZ = (100.0, 20000.0)
SWEEP_DB = -12.0    # peak of the sweep, dBFS
SWEEP_FADE_S = 0.01     # raised-cosine ends of the sweep
ROOM_S = 6.5        # the silence the room is read from
RUN_S = 3.0         # each stretch of pink noise
RUN_DB = (-30.0, -20.0, -12.0)      # ... and its RMS level, dBFS
RUN_LOW_HZ = 20.0   # ... which holds nothing under this
RUN_CREST = 3.0     # ... its peaks clipped at this many times the RMS
RUN_PASSES = 16     # ... and its spectrum restored, this many times over

T_CLICK_A = GAP_S
T_SWEEP = T_CLICK_A + GAP_S
T_CLICK_B = T_SWEEP + SWEEP_S + GAP_S
T_ROOM = T_CLICK_B + GAP_S
T_RUNS = tuple(T_ROOM + ROOM_S + i * (RUN_S + GAP_S)
        for i in range(len(RUN_DB)))
TOTAL_S = T_RUNS[-1] + RUN_S + GAP_S

PIECE_S = (2.75, 2.85)  # the stretch of the sweep a recording is searched for
CLICK_HP_HZ = 1000.0    # the clicks are sought above this
CLICK_RHO = 0.5     # ... and must correlate this well: see _clicks
REACH_S = 0.010     # how far from its expected place a click or a peak may lie
SEG_S = (0.1, 0.3)  # the recording kept before and after the sweep
ROOM_SKIP_S = 0.2   # the room is read from this far into the silence
REG = 1e-6          # deconvolution: floor on the sweep's power, re its peak
GATE_S = (0.0005, 0.005, 0.0025)    # before the peak, after it, taper
LONG_S = (0.02, 0.15, 0.05)         # the same for the long window
GATE_FROM_HZ = 600.0    # the gate is read from here up
LONG_HZ = (150.0, 1000.0)       # ... the long window over this
MERGE_HZ = (600.0, 1200.0)      # ... and here the two are matched and joined
ROOM_DB = 10.0      # a band within this of the room is dropped
ROOM_LOOKS = 16     # window positions the room's level is averaged over
RUN_EDGE_S = 0.25   # each run is read this far in from its ends
MID_HZ = (1000.0, 4000.0)       # the bands whose mean is 0
BELOW, ABOVE = 12.0, 24.0       # the slopes a new entry is continued at


# ------------------------------------------------------------ test signal

def _sweep(sr: int) -> np.ndarray:
    """The sweep at any rate: its frequency rises by the same factor
    in every equal time."""
    t = np.arange(int(round(SWEEP_S * sr))) / sr
    f1, f2 = SWEEP_HZ
    rate = SWEEP_S / np.log(f2 / f1)
    x = np.sin(2 * np.pi * f1 * rate * np.expm1(t / rate))
    k = int(round(SWEEP_FADE_S * sr))
    ramp = 0.5 - 0.5 * np.cos(np.pi * np.arange(k) / k)
    x[:k] *= ramp
    x[-k:] *= ramp[::-1]
    return 10.0 ** (SWEEP_DB / 20.0) * x


def _pink(n: int, rng, passes: int = RUN_PASSES) -> np.ndarray:
    """n samples of pink noise at an RMS of 1, at SR: every bin from
    RUN_LOW_HZ up at exactly 1 / sqrt(f), the phases drawn from rng.
    Three seconds so made peak 4.6 times over their RMS, which at
    -12 dBFS is past full scale. So the peaks are clipped at
    RUN_CREST times the RMS and the spectrum put back, `passes`
    times over, which moves the phases and nothing else: the result
    peaks 3.00 times over its RMS (0.75 at -12 dBFS) and its
    spectrum is the one it started with (measured:
    test_measure_signal_layout)."""
    f = rfftfreq(n, 1.0 / SR)
    mag = np.zeros(len(f))
    mag[f >= RUN_LOW_HZ] = 1.0 / np.sqrt(f[f >= RUN_LOW_HZ])
    mag /= np.sqrt(np.mean(irfft(mag, n) ** 2))     # an RMS of 1
    spec = mag * np.exp(2j * np.pi * rng.random(len(f)))
    for _ in range(passes):
        spec = mag * np.exp(1j * np.angle(rfft(np.clip(
                irfft(spec, n), -RUN_CREST, RUN_CREST))))
    return irfft(spec, n)


@lru_cache(maxsize=2)
def _signal(seed: int) -> np.ndarray:
    x = np.zeros(int(round(TOTAL_S * SR)))
    k = int(round(CLICK_S * SR))
    for t in (T_CLICK_A, T_CLICK_B):
        a = int(round(t * SR))
        x[a:a + k] = CLICK_AMP
    s = _sweep(SR)
    a = int(round(T_SWEEP * SR))
    x[a:a + len(s)] = s
    rng = np.random.default_rng(seed)
    for t, db in zip(T_RUNS, RUN_DB, strict=True):
        run = _pink(int(round(RUN_S * SR)), rng)
        a = int(round(t * SR))
        x[a:a + len(run)] = 10.0 ** (db / 20.0) * run
    x.setflags(write=False)
    return x


def signal(seed: int = 0) -> tuple:
    """The test signal -> (x, 48000): mono, 24 s, peak 0.75 (the
    loudest run of noise). The seed sets the pink noise and nothing
    else; analyse needs the same one."""
    return _signal(int(seed)).copy(), SR


def make(path, seed: int = 0) -> dict:
    """Write the test signal as a 24-bit WAV -> files.write's report
    (which holds the file's sha12 and no path)."""
    x, sr = signal(seed)
    return files.write(path, x, sr, bits=24)


# --------------------------------------------------------------- analysis

def _db(p):
    with np.errstate(divide="ignore", invalid="ignore"):
        return 10.0 * np.log10(p)


def _bands(power: np.ndarray, f: np.ndarray) -> np.ndarray:
    """The mean of a power spectrum over each third-octave band of
    phone.BANDS_HZ, weighted 1 / f as pink noise fills a band; NaN
    where the band holds no bin."""
    out = np.full(len(phone.BANDS_HZ), np.nan)
    for i, hz in enumerate(phone.BANDS_HZ):
        m = (f >= hz * 2.0 ** (-1 / 6)) & (f < hz * 2.0 ** (1 / 6))
        if m.any():
            out[i] = np.sum(power[m] / f[m]) / np.sum(1.0 / f[m])
    return out


def _levels(x: np.ndarray, sr: int) -> np.ndarray:
    """Band levels of a stretch of sound as a power density, so that
    two stretches of different length or rate compare."""
    w = np.hanning(len(x))
    n = next_fast_len(len(x), real=True)
    return _bands(np.abs(rfft(x * w, n)) ** 2 / (sr * np.sum(w * w)),
            rfftfreq(n, 1.0 / sr))


def _look(ir: np.ndarray, at: int, sr: int, spec: tuple, fade_in: bool):
    """Band levels of an impulse response through one window: from
    spec[0] seconds before sample `at` to spec[1] after, the last
    spec[2] a raised-cosine fall, and the part before `at` a rise
    when fade_in. The response is a loop (it came from a transform)
    and is read as one."""
    pre, post, taper = (int(round(v * sr)) for v in spec)
    w = np.ones(pre + post)
    w[-taper:] = 0.5 + 0.5 * np.cos(np.pi * np.arange(1, taper + 1) / taper)
    if fade_in:
        w[:pre] = 0.5 - 0.5 * np.cos(np.pi * np.arange(pre) / pre)
    seg = np.take(ir, np.arange(at - pre, at + post), mode="wrap") * w
    n = next_fast_len(max(8 * len(seg), sr), real=True)
    return _bands(np.abs(rfft(seg, n)) ** 2, rfftfreq(n, 1.0 / sr))


def _lag(a: np.ndarray, b: np.ndarray, sr: int) -> tuple:
    """Two stretches of a recording, each 4 * REACH_S long and begun
    2 * REACH_S before a click's expected place -> (how many samples
    later the click lies in b than in a, how well the two correlate
    there, where in a its click is).

    Each stretch is high-passed at CLICK_HP_HZ and its first REACH_S
    left out, for the filter to settle. The lag is where the two
    correlate best within 2 * REACH_S either way, read between the
    samples by a parabola. The correlation is that peak over the
    most it could be, the root of the product of the two energies:
    two stretches that are the same but for a shift read 1, two that
    share nothing read near 0."""
    reach = int(round(REACH_S * sr))
    sos = butter(2, CLICK_HP_HZ, "high", fs=sr, output="sos")
    one, two = sosfilt(sos, a)[reach:], sosfilt(sos, b)[reach:]
    n = next_fast_len(2 * len(one), real=True)
    cc = irfft(rfft(two, n) * np.conj(rfft(one, n)), n)
    cc = np.concatenate([cc[-2 * reach:], cc[:2 * reach + 1]])
    k = int(np.argmax(cc))          # lags -2 reach..2 reach
    lag = float(k - 2 * reach)
    if 0 < k < len(cc) - 1:         # the peak between the samples
        y0, y1, y2 = cc[k - 1:k + 2]
        lag += 0.5 * (y0 - y2) / (y0 - 2.0 * y1 + y2)
    most = float(np.sqrt(np.sum(one * one) * np.sum(two * two)))
    rho = float(cc[k]) / most if most > 0.0 else 0.0
    return lag, rho, reach + int(np.argmax(np.abs(one[:2 * reach])))


def _clicks(rec: np.ndarray, sr: int, sweep: np.ndarray) -> tuple:
    """(sample of the first click, recorded spacing of the two over
    the spacing in the file).

    The spacing is read by _lag and believed only when the two
    clicks correlate to CLICK_RHO or better and lie no more than
    REACH_S off their spacing, 1667 ppm of the 6 s. A sweep has 5 s
    to stand over a room and a click 1 ms, so there are rooms in
    which every band of the curve passes and the clicks are gone;
    the lag read there is noise, and the recording would be
    resampled by it all the same.

    Measured on the clicks as the typical curve plays them, thirty
    rooms of each kind. In white noise at -40 dBFS every lag is
    right and the correlation is 0.87 or more; at -30 dBFS every
    lag is still right, from 0.39. The wrong lags (13 of 30 or more
    in white and in pink noise at -20 dBFS, in white noise at
    -12 dBFS, and in noise tilted 9 dB per octave to the bass at
    full scale) come with 0.27 or less, and noise against noise or
    a click against noise reads 0.11 or less. 0.5 lies between the
    clear room and every wrong lag; a room in which the lags are
    right but not clear is refused with the rest. A reflection is
    in both clicks and lowers nothing.

    The lag is sought twice as far as it is accepted, so that clocks
    too far apart are named as that (measured:
    test_measure_refuses_what_it_cannot_read)."""
    short = ValueError("the recording does not hold the whole test signal")
    a, b = (int(round(v * sr)) for v in PIECE_S)
    if len(rec) < len(sweep):
        raise short
    n = next_fast_len(len(rec) + b - a, real=True)
    found = irfft(rfft(rec, n) * np.conj(rfft(sweep[a:b], n)), n)
    start = int(np.argmax(np.abs(found[:len(rec)]))) - a
    reach, gap = int(round(REACH_S * sr)), int(round(GAP_S * sr))
    at_a, at_b = start - gap, start + len(sweep) + gap
    if at_a - 2 * reach < 0 or at_b + 2 * reach > len(rec):
        raise short
    lag, rho, at = _lag(rec[at_a - 2 * reach:at_a + 2 * reach],
            rec[at_b - 2 * reach:at_b + 2 * reach], sr)
    if not rho >= CLICK_RHO:
        raise ValueError(
                "the two clicks of the test signal do not stand clear of "
                "the room, so the clock offset cannot be read: record "
                "closer, louder or in a quieter room")
    nominal = len(sweep) + 2 * gap
    if abs(lag) > reach:
        raise ValueError(
                f"the two clicks are {1e6 * lag / nominal:+.0f} ppm off "
                "their spacing; a clock offset is read up to "
                f"{1e6 * reach / nominal:.0f} ppm")
    return at_a - 2 * reach + at, (nominal + lag) / nominal


def _sweep_curve(rec, sr: int, sweep, start: int, room_db: float) -> tuple:
    """(gain per band in dB with NaN where not measured, dB over the
    room per band), from the sweep that starts at sample `start`."""
    pre, post = (int(round(v * sr)) for v in SEG_S)
    n = pre + len(sweep) + post
    room = start + int(round((T_ROOM - T_SWEEP + ROOM_SKIP_S) * sr))
    if start - pre < 0 or room + n > len(rec):
        raise ValueError("the recording does not hold the whole test signal")
    # both stretches are transformed at their own length, as loops:
    # the sweep's response lies whole inside the first, and the room
    # fills the second all the way round, so that a window laid
    # anywhere on it reads the room in every band
    s = rfft(sweep, n)
    p = np.abs(s) ** 2
    inv = np.conj(s) / (p + REG * p.max())
    f = rfftfreq(n, 1.0 / sr)
    inv[(f < SWEEP_HZ[0]) | (f > SWEEP_HZ[1])] = 0.0
    ir = irfft(rfft(rec[start - pre:start - pre + n]) * inv, n)
    hush = irfft(rfft(rec[room:room + n]) * inv, n)
    reach = int(round(REACH_S * sr))
    peak = pre - reach + int(np.argmax(np.abs(ir[pre - reach:pre + reach])))
    looks = np.linspace(0, n, ROOM_LOOKS, endpoint=False).astype(int)
    read = {}
    for name, spec, fade_in in (("gate", GATE_S, False), ("long", LONG_S, True)):
        read[name] = _db(_look(ir, peak, sr, spec, fade_in))
        read[name + "_room"] = _db(np.mean(
                [_look(hush, k, sr, spec, fade_in) for k in looks], axis=0))
    hz = np.array(phone.BANDS_HZ)
    join = (hz >= MERGE_HZ[0]) & (hz <= MERGE_HZ[1])
    gate = hz >= GATE_FROM_HZ
    long = (hz >= LONG_HZ[0]) & (hz <= LONG_HZ[1])
    with np.errstate(invalid="ignore"):     # -inf less -inf: no reading
        over_g = read["gate"] - read["gate_room"]
        over_l = read["long"] - read["long_room"]
    # the long window at the gate's level over the bands they share,
    # those of them that stand over the room in both readings (its
    # room is moved with it, so the margin is unchanged)
    fit = join & (np.minimum(over_g, over_l) >= room_db)
    nan = np.full(len(hz), np.nan)
    match = np.mean((read["gate"] - read["long"])[fit]) if fit.any() else nan
    db = np.where(gate, read["gate"], np.where(long, read["long"] + match, nan))
    db = np.where(join, 0.5 * (read["gate"] + read["long"] + match), db)
    over = np.where(gate, over_g, np.where(long, over_l, nan))
    over = np.where(join, np.minimum(over_g, over_l), over)
    return np.where(over >= room_db, db, np.nan), over


def _mid(db: np.ndarray) -> float:
    """Mean of the bands from 1 to 4 kHz; NaN when one is missing."""
    hz = np.array(phone.BANDS_HZ)
    return float(np.mean(db[(hz >= MID_HZ[0]) & (hz <= MID_HZ[1])]))


def _runs(rec, sr: int, click: int, seed: int, room_db: float) -> list:
    """The three stretches of pink noise against the file's own."""
    ref = _signal(seed)
    zero = click - int(round(T_CLICK_A * sr))

    def levels(x, rate, t, zero):
        a = zero + int(round((t + RUN_EDGE_S) * rate))
        b = a + int(round((RUN_S - 2 * RUN_EDGE_S) * rate))
        if a < 0 or b > len(x):
            raise ValueError("the recording does not hold the whole test "
                    "signal")
        return _db(_levels(x[a:b], rate))

    room = levels(rec, sr, T_ROOM + ROOM_SKIP_S - RUN_EDGE_S, zero)
    out = []
    for t, level in zip(T_RUNS, RUN_DB, strict=True):
        got = levels(rec, sr, t, zero)
        with np.errstate(invalid="ignore"):     # silence over silence
            db = np.where(got - room >= room_db,
                    got - levels(ref, SR, t, 0), np.nan)
        gain = _mid(db)
        out.append(dict(level_db=level, gain_db=gain,
                db=tuple(float(v) for v in db - gain)))
    return out


def analyse(rec, sr: int, seed: int = 0, drift: bool = True,
        room_db: float = ROOM_DB) -> dict:
    """What a mono recording of the test signal says about the
    speaker that played it -> dict(source, sr, drift_ppm, hz, curve,
    over_room_db, runs).

    `curve` is dict(db, below, above) in the form of phone.CURVES:
    23 gains in dB, the mean of the seven from 1 to 4 kHz at 0, NaN
    for a band not measured (100 and 125 Hz always: the sweep method
    starts at 150 Hz) or within room_db of the room. `over_room_db`
    is how far each band stands over the room. `drift_ppm` is how
    much longer than the file's 6 s the recording's two clicks are
    apart, in parts per million. `runs` holds the reading of each
    stretch of pink noise, dict(level_db, gain_db, db), `db` in the
    same form, all 23 bands tried. `source` is the recording's
    sha12. The recording is read at its own rate, 44.1 kHz or more;
    `seed` is the one the test signal was made with.

    drift=False skips the resampling (the clicks are found all the
    same), and room_db=-inf keeps every band: the two negative
    controls.

    Refused, with a ValueError that says which: a recording with
    flat tops at its extremes (rulers.clipped_runs), because
    clipping takes most from the plateau from 1 to 4 kHz that the
    curve is referred to, and nothing in the reading would show it;
    one whose two clicks do not correlate to CLICK_RHO, missing or
    under the room's noise, or lie more than 1667 ppm off their
    spacing (_clicks); one that does not hold the whole signal; and
    one in which not every sweep band from 1 to 4 kHz stands room_db
    over the room. Of a simulated recording with the input 6 dB and
    14 dB too hot, 5 and 11554 flat tops are found, and none as it
    was. The test file itself copied to 16 bits holds 14, where the
    crests of its noise runs were held, and is refused: it is not a
    recording (measured: test_measure_refuses_what_it_cannot_read,
    test_measure_recovers_a_known_curve).

    What it measures is a third-octave band level, which at a bend
    of a curve is not the curve's value at the band's centre: of the
    typical curve as phone.speaker() plays it, alone, the 21 bands
    come back within 0.03 dB of the curve's own band levels and
    within 0.64 dB of the table (16 kHz, where the curve turns down
    inside the band).

    Measured on simulated recordings of the typical curve. A clock
    300 ppm slow, 0.37 s of delay and room noise at -20 dBFS rising
    9 dB per octave toward the bass: the offset is read as 300 ppm
    within 1, the bands from 160 to 315 Hz are dropped (3.6 to
    8.9 dB over the room), and each band kept is within 0.1 dB of
    its band level plus what noise at its margin can add (+0.37 dB
    at 400 Hz, 13 dB over the room; under 0.1 dB from 500 Hz up).
    Read anyway, 160 and 200 Hz are 9.4 and 5.5 dB out. Of the
    noise runs the one at -30 dBFS is under that room in every band
    and reads nothing; those at -20 and -12 dBFS keep 13 and 14
    bands, within 1 dB of the table. Without the resampling a
    300 ppm offset moves no band by more than 0.5 dB, because the
    gate follows the response's peak; at 800 ppm fast the bands
    from 8 kHz up fall 3.4 to 10.1 dB short, their part of the
    response having arrived before the gate opens, and resampled
    they are within 0.05 dB, as are those of a clock 1500 ppm slow
    after 9 s of lead-in, where the resampling moves the first click
    by 13.5 ms. Recorded at 44.1 kHz the curve is the same within
    0.03 dB and the three gains within 0.01 dB. With noise from 560
    to 710 Hz at -26 dBFS in the room, 630 Hz stands only 7.7 dB
    over it through the long window and is dropped; kept, it reads
    1.3 dB high and takes the bands under it 0.46 dB down, the long
    window having been set to the gate's level by it. A reflection
    5 ms after the direct sound and 10 dB under it moves the bands
    under 600 Hz by up to 2.1 dB and those from 630 Hz up by no more
    than 0.14 dB. The test signal as its own recording reads no
    offset, three runs with no gain, and a curve flat within
    0.31 dB: a response that is still at full level at 100 Hz, where
    the sweep starts, is cut off there, and a phone's is not
    (measured:
    test_measure_recovers_a_known_curve,
    test_measure_needs_the_clock_corrected,
    test_measure_drops_a_band_by_its_weaker_reading,
    test_measure_at_another_rate_seed_and_lead,
    test_measure_gate_shuts_out_a_reflection,
    test_measure_of_its_own_signal_is_flat)."""
    rec = files._sound(rec)
    sr = files._rate(sr)
    if rec.ndim != 1:
        raise ValueError("one microphone, one channel: call files.to_mono "
                "first")
    if sr < 2.2 * SWEEP_HZ[1]:
        raise ValueError(f"a recording at {sr} Hz cannot hold the sweep; "
                "record at 44.1 kHz or more")
    source = files.sha12(rec)
    tops = len(rulers.clipped_runs(rec, sr))
    if tops:
        raise ValueError(
                f"the recording is clipped ({tops} flat tops at its "
                "extremes): record it again with the input turned down")
    sweep = _sweep(sr)
    click, speed = _clicks(rec, sr, sweep)
    if drift and speed != 1.0:
        rec = files.warp(rec, sr, speed)
        click = int(round(click / speed))
    start = click + int(round((T_SWEEP - T_CLICK_A) * sr))
    db, over = _sweep_curve(rec, sr, sweep, start, room_db)
    if not np.isfinite(_mid(db)):
        raise ValueError(
                f"no sweep stands {room_db:g} dB over the room from 1 to "
                "4 kHz: not a recording of the test signal, or too faint "
                "a one")
    return dict(source=source, sr=sr, drift_ppm=float((speed - 1.0) * 1e6),
            hz=phone.BANDS_HZ,
            curve=dict(db=tuple(float(v) for v in db - _mid(db)),
                    below=BELOW, above=ABOVE),
            over_room_db=tuple(float(v) for v in over),
            runs=_runs(rec, sr, click, int(seed), room_db))


# ----------------------------------------------------------- command line

def _round(v, digits: int = 1):
    """A report as the tables are printed: one decimal, and None for
    a number that does not exist."""
    if isinstance(v, float):
        return round(v, digits) if np.isfinite(v) else None
    if isinstance(v, dict):
        return {k: _round(u, digits) for k, u in v.items()}
    if isinstance(v, (list, tuple)):
        return [_round(u, digits) for u in v]
    return v


def _make(args) -> int:
    if os.path.lexists(args.out) and not args.force:
        raise FileExistsError(17, "exists; --force replaces it")
    print(json.dumps(make(args.out, args.seed), sort_keys=True))
    return 0


def _analyse(args) -> int:
    x, sr = files.read(args.rec)
    if x.ndim == 2 and x.shape[1] == 1:
        x = x[:, 0]
    if x.ndim != 1:
        if args.mono is None:
            raise ValueError(f"{x.shape[1]} channels: say which with "
                    "--mono mean|left|right|mid")
        x = files.to_mono(x, args.mono)
    print(json.dumps(_round(analyse(x, sr, args.seed)), allow_nan=False))
    return 0


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="mic_phone_measure",
            description="Measure a phone's speaker with a test signal.")
    sub = p.add_subparsers(dest="cmd", required=True)
    m = sub.add_parser("make", help="write the test signal as a WAV")
    m.add_argument("out")
    m.add_argument("--seed", type=int, default=0)
    m.add_argument("--force", action="store_true")
    m.set_defaults(run=_make, name="out")
    a = sub.add_parser("analyse", help="read a recording of it")
    a.add_argument("rec")
    a.add_argument("--mono", choices=("mean", "left", "right", "mid"))
    a.add_argument("--seed", type=int, default=0)
    a.set_defaults(run=_analyse, name="rec")
    args = p.parse_args(argv)
    arg = getattr(args, args.name)
    try:
        return args.run(args)
    except cli._BAD as e:
        print(f"mic_phone_measure: {cli._label(arg)}: {cli._why(e, arg)}",
                file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
