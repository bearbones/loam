"""Phone — what a phone's own loudspeaker does to a sound.

A phone speaker is a few square centimetres of diaphragm in a sealed
pocket of air. Published measurements of such speakers agree on the
shape: not a wall with a corner, as loud.PROFILES models a small
speaker, but a tilt, some 8 dB per octave from 250 Hz up to 1.5 kHz
and steeper below, a plateau from 2 to 8 kHz, and a fall above
10 kHz. A sound is not simply there or gone on such a speaker. It
is fainter by an amount that depends on where its energy lies, and
this module measures that amount.

CURVES holds four such responses as tables (the same object as
loud.PHONE_CURVES, where the data and its description live): the
median of fifteen measured phones, the two quartiles, and the mean
of two phones measured at a lower level. Each is 23 third-octave
gains from 100 Hz to 16 kHz relative to the phone's own mean from 1
to 4 kHz, continued at 12 dB per octave below and 24 dB per octave
above.

  curve_db()      the curve at any frequency: straight lines between
                  the band centres on a log-frequency axis
  fir()           the curve as a minimum-phase filter
  speaker()       a sound through that filter
  loss()          how much fainter the sound is through it, in LU,
                  on a scale where noise from 1 to 4 kHz loses 0
  relative_loss() the same against a reference sound, which is how
                  it is meant to be used: noise with the spectrum of
                  plain speech already loses 8 LU on the typical curve
  virtual_bass()  harmonics of the band the speaker cannot play,
                  put where it can, so that the pitch of a low sound
                  is still heard
  BIQUADS,        the typical curve as two second-order filters and
  biquads()       a gain, for a preview where a 4096-tap filter is
                  too much (a Web Audio graph)

A speaker is one channel: every function here takes mono and raises
on 2-D input; files.to_mono is the caller's call. The model is the
magnitude curve and nothing else. Not modelled: the distortion of
the driver, the phone's own processing (its equaliser, its limiter,
the protection that turns the bass down as the level goes up),
directivity, and a hand over the port. The curves were measured at
one level each, so nothing here depends on how loud the sound is;
a real phone does.
"""

from functools import lru_cache

import numpy as np
from scipy.fft import irfft, next_fast_len, rfft, rfftfreq
from scipy.signal import (
    butter,
    firwin,
    hilbert,
    oaconvolve,
    sosfilt,
    sosfreqz,
)

from . import files, loud

CURVES = loud.PHONE_CURVES      # the same object: the tables live there
BANDS_HZ = loud.PHONE_BANDS_HZ

FIR_TAPS = 4096     # fir(): default length
FIR_SR = 48000      # speaker(): the length doubles with the rate past this
FIR_GRID = 16       # the filter is designed on a grid this many times as long
FIR_FLOOR_DB = -150.0   # ... with the curve held above this
REF_BAND = (1000.0, 4000.0)     # white noise over this band loses 0
REF_POINTS = 4096   # ... by an integral over this many points

# The typical curve as two second-order filters and a gain: a
# high-pass, a low-pass (corner in Hz, Q as a linear quality factor)
# and decibels. A least-squares fit, in dB over the 23 bands, of the
# two filters as they run at 44.1 and at 48 kHz (biquads(), the
# Audio EQ Cookbook forms a Web Audio BiquadFilterNode computes),
# both rates at once, with the corners rounded from 999 and 7994 Hz.
# Against the table: RMS error 0.88 dB at 48 kHz and 0.85 at
# 44.1 kHz, worst band 2.3 dB (160 Hz) at both. The same search over
# analogue prototypes gives 887 Hz Q 0.46, 6145 Hz Q 0.89 and
# +1.9 dB with RMS 1.15 dB and worst band 2.8 dB, but those five
# numbers run as biquads at 48 kHz are 5.1 dB out at 16 kHz, where
# the bilinear transform has bent the low-pass (7.5 dB at 44.1 kHz).
# Pinned by test_biquads_follow_the_typical_curve.
BIQUADS = dict(hp_hz=1000.0, hp_q=0.41, lp_hz=8000.0, lp_q=0.52,
        gain_db=4.1)

VB_HALF = 4.0       # virtual_bass: half-length of the split filter, and
#                     the ring kept after it, in periods of their edge
VB_BETA = 8.0       # ... the Kaiser window of the split: 80 dB down from
#                     1.4 fc up (test_virtual_bass_identities)
VB_ORDER = 4        # ... order of the band-pass prototype: 24 dB/octave
VB_SINE = (512, 256)    # ... what tanh keeps of a sine: amplitudes it is
#                         tabulated at, points of the half cycle it is read on

_rate = files._rate     # one rate check for the wing
_NAN = float("nan")     # one object for every band not measured, so that
#                         two such curves are one key to the filter cache


# ----------------------------------------------------------------- curves

def _curve(curve) -> tuple:
    """A curve as (gains with NaN where a band was not measured,
    slope below, slope above): hashable, and the same key each time
    the same curve is given, None and NaN included, so a filter is
    designed once (measured: test_fir_reproduces_the_table)."""
    if isinstance(curve, str):
        if curve not in CURVES:
            raise ValueError(f"unknown curve {curve!r}; one of "
                    f"{sorted(CURVES)} or a dict in their form")
        curve = CURVES[curve]
    try:
        db = tuple(_NAN if v is None or v != v else float(v)
                for v in curve["db"])
        below, above = float(curve["below"]), float(curve["above"])
    except (KeyError, TypeError, ValueError):
        raise ValueError("a curve is a name in CURVES or a dict in "
                "their form: db, below, above") from None
    if len(db) != len(BANDS_HZ) or not np.isfinite(db).any():
        raise ValueError(f"a curve holds {len(BANDS_HZ)} gains, one for "
                "each band of BANDS_HZ, and at least one is a number")
    if not (np.isfinite(below) and np.isfinite(above)):
        raise ValueError("the slopes below and above must be numbers")
    if below < 0.0:
        raise ValueError(f"the slope below, {below:g} dB per octave, is "
                "negative: a curve that rises without end toward 0 Hz is "
                "not a filter")
    return db, below, above


def _curve_db(hz: np.ndarray, db: tuple, below: float, above: float):
    y = np.array(db)
    keep = np.isfinite(y)
    x, y = np.log2(BANDS_HZ)[keep], y[keep]
    with np.errstate(divide="ignore"):
        at = np.log2(hz)
    out = np.interp(at, x, y)
    lo, hi = at < x[0], at > x[-1]
    if below:
        out[lo] = y[0] - below * (x[0] - at[lo])
    if above:
        out[hi] = y[-1] - above * (at[hi] - x[-1])
    return out


def curve_db(hz, curve="typical"):
    """The gain of a curve at hz, in dB: a float for one frequency,
    an array for an array. `curve` is a name in CURVES or a dict in
    their form, dict(db=..., below=..., above=...).

    Between the band centres of BANDS_HZ the gain is a straight line
    on a log-frequency axis; the centres are the nominal ones (125,
    160, 315), as the tables are printed. Below the first band the
    curve falls by `below` dB per octave and above the last by
    `above`, so 0 Hz reads -inf unless `below` is 0; a negative
    `below`, a curve that rises without end toward 0 Hz, is refused.
    A band whose gain is None or NaN was not measured: the line runs
    between its neighbours, and the slopes start from the outermost
    bands that were. A curve of 23 zeros with both slopes 0 is flat
    everywhere (measured: test_curves_are_the_tables)."""
    f = np.asarray(hz, dtype=np.float64)
    if np.any(f < 0.0) or not np.all(np.isfinite(f)):
        raise ValueError("frequencies must be finite and not negative")
    out = _curve_db(np.atleast_1d(f), *_curve(curve))
    return float(out[0]) if f.ndim == 0 else out


@lru_cache(maxsize=16)
def _fir(sr: int, key: tuple, taps: int) -> np.ndarray:
    n = 1 << int(np.ceil(np.log2(FIR_GRID * taps)))
    db = np.maximum(_curve_db(rfftfreq(n, 1.0 / sr), *key), FIR_FLOOR_DB)
    c = irfft(db * (np.log(10.0) / 20.0), n)    # cepstrum of the magnitude
    c[1:n // 2] *= 2.0                          # ... folded onto positive time
    c[n // 2 + 1:] = 0.0
    h = irfft(np.exp(rfft(c)), n)[:taps].copy()
    h.setflags(write=False)
    return h


def fir(sr: int, curve="typical", taps: int = FIR_TAPS) -> np.ndarray:
    """A curve as a minimum-phase FIR filter of `taps` samples at
    rate sr (read-only: the design is cached).

    Minimum phase because a speaker is causal: the filter puts
    nothing before a sound's first sample, and what it adds after
    the last is short. By the cepstral method: the log of the curve
    on a grid of FIR_GRID * taps points is transformed, its negative
    times folded onto the positive ones, and transformed back, which
    is the one causal filter with that magnitude; the result is cut
    at `taps`. The curve is held above FIR_FLOOR_DB (-150 dB), so
    that 0 Hz, where a falling curve reads -inf, has a logarithm; a
    table's curve is under it only below 0.21 Hz. At 48 kHz the
    filter follows the slope under the table down to 5 Hz within
    0.5 dB (-89.5 dB there for `typical`, where the curve reads
    -89.9) and has -115 dB at 0 Hz.

    How closely the table comes back, at the 23 band centres under
    Nyquist, worst of the four curves (the kinks of `moderate` at
    100 and 125 Hz): 0.18 dB at 48 kHz, 0.17 at 44.1 kHz, 0.11 at
    32 kHz and less at every lower rate (0.03 at 8 kHz); `typical`
    alone, 0.06 dB at 48 kHz. Between the centres, from 40 Hz to
    0.49 of the rate, the same. What sets the figure is the spacing
    sr / taps: the table's bends at 100 to 160 Hz are tens of hertz
    apart, and 4096 taps at 48 kHz resolve 11.7 Hz. Halve the
    length and the error doubles (0.30 dB for `typical` at 1024);
    the default length at 96 kHz is 0.32 dB out and at 192 kHz
    0.69 dB. Keep sr / taps at or under 12 Hz, as speaker() does.
    A band at or above Nyquist does not exist at that rate
    (measured: test_fir_reproduces_the_table)."""
    if int(taps) != taps or taps < 2:
        raise ValueError(f"taps must be a whole number >= 2: {taps}")
    return _fir(_rate(sr), _curve(curve), int(taps))


def _taps(sr: int) -> int:
    """speaker()'s filter length: FIR_TAPS up to FIR_SR, doubled for
    each doubling of the rate past it."""
    return FIR_TAPS << max(0, int(np.ceil(np.log2(sr / FIR_SR))))


def _mono(x, what: str) -> np.ndarray:
    x = files._sound(x)
    if x.ndim != 1:
        raise ValueError(f"{what} models one speaker and takes a mono "
                "signal: call files.to_mono first")
    return x


def speaker(x, sr: int, curve="typical") -> np.ndarray:
    """A mono sound as a phone's speaker plays it: x through fir().
    No gain is added or taken back. Each phone's gains are relative
    to that phone's own level from 1 to 4 kHz, so a sound living
    there comes out near its own level (the seven bands there
    average -0.03 dB on `typical` and 0.00 on `moderate`; on the
    quartiles, which are statistics of such gains, -1.00 on `thin`
    and +1.21 on `full`: test_curves_are_the_tables) and one living
    under 500 Hz tens of dB down.

    Length: len(x) + taps - 1, the filter's ring kept (4096 taps up
    to 48 kHz, 8192 to 96 kHz, 16384 to 192 kHz). Sample k of the
    output belongs to sample k of the input: a minimum-phase filter
    has no delay to take out and nothing comes out before a click
    goes in. The click's peak comes out where the filter's largest
    tap is: its first or second up to 48 kHz, so at most one sample
    on, its fourth at 96 kHz and its eighth or ninth at 192 kHz, 21
    to 42 microseconds from 44.1 kHz up. A flat curve (23 zeros,
    both slopes 0) returns the input followed by zeros, within the
    rounding of a transform, 1e-12 (measured:
    test_speaker_is_identity_on_a_flat_curve)."""
    x = _mono(x, "phone.speaker")
    h = fir(sr, curve, _taps(_rate(sr)))
    if len(x) == 0:
        return x.copy()
    return oaconvolve(x, h)


# ------------------------------------------------------------------- loss

@lru_cache(maxsize=16)
def _offset(key: tuple) -> float:
    f = np.linspace(*REF_BAND, REF_POINTS)
    _, k = sosfreqz(loud.k_sos(loud.K_REF_SR), worN=f, fs=loud.K_REF_SR)
    k = np.abs(k) ** 2
    through = k * 10.0 ** (_curve_db(f, *key) / 10.0)
    return float(10.0 * np.log10(k.sum() / through.sum()))


def offset_db(curve="typical") -> float:
    """What loss() subtracts so that white noise from 1 to 4 kHz
    reads 0: the K-weighted level of that noise minus its level
    through the curve, as an integral over the band (closed form,
    with the K curve of the standard's 48 kHz table). -1.05 for
    `typical`, -0.15 for `thin`, -2.11 for `full`, -1.24 for
    `moderate`: negative because each curve lifts the top of that
    band, where the noise has most of its power and the K curve
    weighs it most. The noise itself reads within 0.03 LU of 0 on
    every curve (measured: test_loss_reads_zero_on_the_reference_band)."""
    return _offset(_curve(curve))


def _energy(x: np.ndarray, sr: int) -> float:
    """K-weighted energy of a mono clip and the filters' ring after
    it, in full-scale-squared seconds."""
    p, rate = loud._k_power(x, sr, "single", loud.TAIL_S)
    return float(p.sum()) / rate


def _both(x: np.ndarray, sr: int, curve) -> tuple:
    """(K-weighted energy of x, the same through the speaker)."""
    return _energy(x, sr), _energy(speaker(x, sr, curve), sr)


def _ratio_db(a: float, b: float) -> float:
    with np.errstate(divide="ignore", invalid="ignore"):
        return float(10.0 * np.log10(np.float64(a) / np.float64(b)))


def loss(x, sr: int, curve="typical") -> float:
    """What the phone's speaker takes from a sound, in LU: the
    K-weighted level of x minus the K-weighted level of
    speaker(x), minus offset_db(curve). 0 is the loss of noise from
    1 to 4 kHz, positive is fainter. NaN for silence and for no
    samples. Mono.

    The two levels are energies over the whole clip, ungated, each
    with 0.1 s of silence after it so that a filter's ring counts:
    the reading does not move with the silence round a sound, with
    its length, or with a gain. It is read at the clip's own rate
    and covers 0 Hz to half of it (below 22.05 kHz the K-weighting
    runs on an oversampled copy, as everywhere in loud).

    On `typical` a tone at a band centre reads the table's value
    there less the offset, within 0.07 dB from 100 Hz to 16 kHz:
    4.15 LU at 1 kHz, 12.25 at 500 Hz, 24.53 at 200 Hz, 38.99 at
    100 Hz. Speech-shaped noise (flat to 500 Hz, 9 dB per octave
    down above) reads 7.97 to 8.13 LU over three seeds, and 10.5,
    12.2 and 17.0 LU low-passed at 1.5 kHz, 1 kHz and 500 Hz. The
    body of an impact, a sine decaying with a time constant of
    60 ms, reads 39.98 LU at 80 Hz, 24.36 at 200 Hz and 12.26 at
    500 Hz (measured: test_loss_of_tones_is_the_table,
    test_loss_of_speech_shaped_noise, test_loss_of_impact_bodies).
    The wall models of loud.PROFILES take 3.0, 0.7 and 0.0 dB from
    the 500 Hz tone this ruler reads 12.25 LU down
    (test_wall_profiles_miss_the_tilt)."""
    x = _mono(x, "phone.loss")
    sr = _rate(sr)
    key = _curve(curve)
    if len(x) == 0:
        return float("nan")
    return _ratio_db(*_both(x, sr, curve)) - _offset(key)


def relative_loss(x, sr: int, ref, ref_sr: int, curve="typical") -> float:
    """loss(x) minus loss(ref), in LU: how much more the phone takes
    from a sound than from a reference sound, a line of plain
    dialogue for instance. Each is read at its own rate. Positive:
    x suffers more than the reference does. The offset cancels, so
    the figure depends on the curve's shape alone."""
    return loss(x, sr, curve) - loss(ref, ref_sr, curve)


# ---------------------------------------------------------------- biquads

def biquads(sr: int) -> np.ndarray:
    """BIQUADS at rate sr as second-order sections, shape (2, 6): the
    high-pass with the gain in its numerator, then the low-pass, for
    scipy.signal.sosfilt. The forms are the Audio EQ Cookbook's,
    which a Web Audio BiquadFilterNode computes too; that node takes
    the Q of these two filter types in decibels, 20 log10 of the
    figure here.

    A preview, fitted at 44.1 and 48 kHz and good there to 2.3 dB
    (see BIQUADS). At 24, 32 and 96 kHz the worst band is 6.0 to
    6.5 dB out; a rate at or under twice the low-pass corner
    raises. Measurement goes through speaker() and loss()."""
    sr = _rate(sr)
    if 2.0 * BIQUADS["lp_hz"] >= sr:
        raise ValueError(f"the low-pass corner, {BIQUADS['lp_hz']:g} Hz, "
                f"is not under half of {sr} Hz")
    out = []
    for kind in ("hp", "lp"):
        w = 2.0 * np.pi * BIQUADS[kind + "_hz"] / sr
        c, alpha = np.cos(w), np.sin(w) / (2.0 * BIQUADS[kind + "_q"])
        b1 = -(1.0 + c) if kind == "hp" else 1.0 - c
        out.append(np.array([abs(b1) / 2.0, b1, abs(b1) / 2.0,
                1.0 + alpha, -2.0 * c, 1.0 - alpha]) / (1.0 + alpha))
    out[0][:3] *= 10.0 ** (BIQUADS["gain_db"] / 20.0)
    return np.array(out)


# ----------------------------------------------------------- virtual bass

@lru_cache(maxsize=16)
def _split_fir(sr: int, fc: float) -> np.ndarray:
    """The linear-phase low-pass of the split: -6 dB at fc, VB_HALF
    periods of fc to each side."""
    half = int(np.ceil(VB_HALF * sr / fc))
    h = firwin(2 * half + 1, fc, window=("kaiser", VB_BETA), fs=sr)
    h.setflags(write=False)
    return h


def _sine_gain(z: np.ndarray) -> np.ndarray:
    """What tanh keeps of a sine at the sine's own frequency: the
    fundamental of tanh(z sin) over z, for each amplitude in z. 1 at
    0, where tanh is a straight line, and 4 / (pi z) for a large z,
    where it is a square wave. By the midpoint rule over half a
    cycle."""
    s = np.sin((np.arange(VB_SINE[1]) + 0.5) * (np.pi / VB_SINE[1]))
    z = np.asarray(z, dtype=np.float64)[:, None]
    small = z == 0.0
    return np.where(small, 1.0, 2.0 * np.mean(np.tanh(z * s) * s, axis=1,
            keepdims=True) / np.where(small, 1.0, z))[:, 0]


def virtual_bass(x, sr: int, fc: float = 275.0, drive: float = 6.0,
        blend: float = 0.5, band=(300.0, 1000.0), gain_db: float = 10.0,
        keep_low: bool = True, curve="typical"):
    """Make the low part of a mono sound heard on a speaker that
    cannot play it -> (y, report).

    The ear takes a pitch from the spacing of harmonics, whether or
    not the fundamental is there. So the band under fc is put
    through a nonlinearity, which makes harmonics of whatever it
    holds; those that fall in `band`, where a phone still plays,
    are kept and added to the sound. What arrives is the pitch of
    the thud, not its weight.

    1. Split at fc by a linear-phase low-pass (Kaiser, VB_HALF
       periods of fc a side) and its complement: low + high is the
       input exactly, the filter's delay taken out.
    2. Scale the low band so that its peak is 1, and remember the
       scale. The nonlinearity then acts alike on a loud sound and
       a quiet one.
    3. u -> blend * tanh(drive * u), plus (1 - blend) * tanh(drive
       * u) where u is negative. The first term is symmetric and
       makes odd harmonics; the second treats the two half-waves
       differently and makes even ones. blend 1 is odd only.
    4. Take the band itself back out of that. A sine of amplitude a
       leaves the nonlinearity with its own frequency scaled by a
       factor that depends on a alone (_sine_gain); that factor at
       the band's envelope, the magnitude of its analytic signal,
       times the band, is subtracted. What is left is what the
       nonlinearity made.
    5. Band-pass to `band` (Butterworth, 24 dB per octave, run
       forwards: it rings after an onset and not before).
    6. Undo the scale of step 2, add gain_db, and add the result to
       the high band, and to the low band too when keep_low is true
       (a master for headphones as well); keep_low=False leaves the
       low band out (a master for the phone only).

    gain_db=-inf mutes the harmonics: with keep_low the output is
    then the input, bit for bit.

    Length: len(x) plus a tail of VB_HALF periods of fc and of the
    band's lower edge (1339 samples at 48 kHz by default), the ring
    of the split and of the band-pass. y is not limited and may pass
    full scale.

    report: `recovered`, the rise in K-weighted level as the phone
    plays it (through `curve`), and `added`, the rise full range,
    both in LU; `loss_before` and `loss_after`, loss() of x and of
    y, where loss_after = loss_before - recovered + added;
    `low_db`, the peak of the low band in dBFS (the scale of step
    2). A plain gain recovers exactly what it adds; this stage is
    worth what `recovered` exceeds `added` by. All NaN for silence.

    Measured on an 80 Hz body decaying with a 60 ms time constant
    (loss 39.98 LU): the defaults recover 23.51 LU for 1.99 LU
    added, and the loss falls to 18.45. Drive 1, 2, 4, 8, 12 at the
    default gain: 5.1, 10.9, 18.9, 26.3, 29.5 LU for 0.03, 0.18,
    0.96, 2.90, 4.23 added. The harmonics of a steady 80 Hz tone
    come out at the levels the nonlinearity's Fourier series and
    the band-pass give, within 0.02 dB, even ones included; at
    blend 1 the even ones are absent (under -200 dB). Scaled by g,
    the input gives the output scaled by g and the same report
    (measured: test_virtual_bass_recovers_a_thud,
    test_virtual_bass_harmonics, test_virtual_bass_identities).

    What step 4 is for. The split is 6 dB down at fc and 80 dB down
    only from 1.4 fc, and the band-pass opens at 300 Hz, so a sound
    between about 250 and 350 Hz is in the low band and in `band` at
    once.
    Left in, its own frequency comes back through the band-pass
    turned against the sound: a steady 300 Hz tone then loses
    5.2 dB at its own frequency and the sound is 4.7 LU quieter full
    range for the stage (310 Hz: 0.7 LU quieter on the phone as
    well), and a 250 Hz tone 40 dB under an 80 Hz body rings on
    8.8 dB louder once the body has died away. With the step a
    steady tone from 200 Hz to 1 kHz keeps its level at its own
    frequency within 0.001 dB and gains harmonics in proportion to
    what the low band holds of it (recovered 16.4 LU at 200 Hz, 3.1
    at 300 Hz, 0.1 at 330 Hz, never less than 0, as `added` is); a
    tone from 385 Hz up comes back unchanged (what is added to it
    is under -78 dB, and under -130 dB at 1 kHz); and that quiet
    250 Hz tone keeps its level within 0.01 dB (measured:
    test_virtual_bass_keeps_the_fundamental).

    What it costs. The low band of the split is linear-phase and
    starts some milliseconds ahead of a dead-start onset, and the
    nonlinearity lifts that faint start: on the 80 Hz body the
    output reaches -23 dB re its peak in the last millisecond
    before the onset, is under -60 dB earlier than 9 ms before it,
    and is nothing earlier than the split's half-length (14.5 ms).
    The envelope of step 4 is a transform of the whole clip, so
    silence after a sound moves the output a little: by -68 dB re
    its peak for a 100 Hz tone cut dead at both ends with a second
    of silence behind it, by -108 dB for the 80 Hz body
    (test_virtual_bass_identities).
    Two tones in the low band intermodulate. A harmonic made for a
    note lands on the note's own harmonic in whatever phase they
    meet: a 300 Hz note with its second and third harmonics 6 and
    12 dB down comes out 0.8 LU quieter on the phone with the third
    in sine phase and 2.0 LU louder with it reversed. The defaults
    are starting values inside the ranges the literature gives
    (drive 4 to 8, 8 to 12 dB), not settings anyone has listened
    to; drive is the one to set per sound."""
    x = _mono(x, "phone.virtual_bass")
    sr = _rate(sr)
    key = _curve(curve)
    lo, hi = (float(v) for v in band)
    if not (0.0 < fc < 0.5 * sr and 0.0 < lo < hi < 0.5 * sr):
        raise ValueError(f"fc {fc} and band {band} must lie between 0 "
                f"and half of {sr} Hz, the band's edges in order")
    if not (drive > 0.0 and 0.0 <= blend <= 1.0 and gain_db < np.inf):
        raise ValueError("drive must be positive, blend from 0 to 1 and "
                f"gain_db a number or -inf: {drive}, {blend}, {gain_db}")
    nan = float("nan")
    if len(x) == 0:
        return x.copy(), dict(recovered=nan, added=nan, loss_before=nan,
                loss_after=nan, low_db=float("-inf"))
    h = _split_fir(sr, float(fc))
    tail = len(h) // 2 + int(np.ceil(VB_HALF * sr / lo))
    dry = np.concatenate([x, np.zeros(tail)])
    low = oaconvolve(dry, h, mode="same")
    peak = float(np.abs(low).max())
    y = dry if keep_low else dry - low
    if peak > 0.0 and gain_db > -np.inf:
        u = low / peak
        t = np.tanh(drive * u)
        harm = blend * t + (1.0 - blend) * np.minimum(t, 0.0)
        # step 4. The envelope is read on the band followed by as much
        # silence again, so that the end of a clip does not reach its
        # start through the transform
        env = np.abs(hilbert(u, next_fast_len(2 * len(u))))[:len(u)]
        z = np.linspace(0.0, drive * float(env.max()), VB_SINE[0])
        harm -= (0.5 * (1.0 + blend) * drive) * np.interp(drive * env, z,
                _sine_gain(z)) * u
        sos = butter(VB_ORDER, (lo, hi), "band", fs=sr, output="sos")
        y = y + (peak * 10.0 ** (gain_db / 20.0)) * sosfilt(sos, harm)
    e_x, e_xs = _both(x, sr, curve)
    e_y, e_ys = _both(y, sr, curve)
    recovered, added = _ratio_db(e_ys, e_xs), _ratio_db(e_y, e_x)
    before = _ratio_db(e_x, e_xs) - _offset(key)
    with np.errstate(divide="ignore"):
        low_db = float(20.0 * np.log10(peak))
    return y, dict(recovered=recovered, added=added, loss_before=before,
            loss_after=before - recovered + added, low_db=low_db)
