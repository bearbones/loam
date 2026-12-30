"""Loud — how loud a sound is, how high it peaks, and how to move it.

A peak says how close a file is to clipping and almost nothing about
how loud it sounds; an RMS level counts a 40 Hz rumble the ear barely
registers the same as a 3 kHz edge it cannot ignore. ITU-R BS.1770
(the measure behind EBU R128 and every "LUFS" figure) fixes both with
two small ideas, and this module is those two ideas plus what a game
needs around them.

- K-weighting: two biquads before the power is taken. A high shelf
  (+4 dB above about 1.7 kHz, the head's own boost) and a high-pass
  at 38 Hz (the ear's loss at the bottom). The standard prints their
  coefficients for 48 kHz only; k_sos() rebuilds both from the
  analogue prototypes behind that table, so any rate gets the same
  curve.
- Gating: the mean is taken over 400 ms blocks, and blocks that are
  silence (under -70 LUFS) or far under the rest (10 LU below the
  mean of what survived) do not count, so pauses do not drag a
  reading down.

integrated() is that measure. It is the right ruler for a line of
speech, a music bed, a loop: anything a few seconds long. It is the
WRONG ruler for a click, a knock or a pop, because a 400 ms block
holds the event plus whatever silence surrounds it: under 400 ms
there is no reading at all, and just above it the reading moves by
decibels with where the event falls in the file
(experiments/e100_loudness_oracle.py prints the numbers). Three
rulers cover that ground:

  momentary_max()  the loudest 400 ms, sliding in fine steps
  short_loud()     K-weighted level through a 125 ms exponential
                   window, its maximum: the level of a sound of
                   200 ms and up, whatever its length
  event_energy()   K-weighted energy referred to one second: equal
                   for equal-energy events however short, which is
                   how the ear ranks sounds under about 50 ms
  active_loud()    K-weighted level over the part of a clip that is
                   sound, whatever silence is round it: a bark, a
                   syllable, a line under 3 s

session_loud() reads a set of such clips as one programme, their
silences taken out, and session_gain() gives the one gain that moves
the set to a target, so the lines of one voice keep their levels
against each other.

true_peak_db() reads the peak of the waveform BETWEEN the samples,
which is what a converter or a lossy codec will reproduce; it can sit
3 dB above the largest sample. limit() holds a signal under a
true-peak ceiling with a gain that only ever moves smoothly, and
normalize() moves one sound to a loudness target and says in its
report what it could not do.

small_speaker_loud() answers a different question: how loud is this
on a speaker with no bass? Two sounds equal in LUFS can sit 9 dB
apart on a phone when one of them lives under 400 Hz. PROFILES holds
three such measures, each a model of a small speaker and the ruler
read through it.

Channels: a mono signal is `(n,)`, stereo is `(n, 2)` with channel
weights 1.0 and 1.0. Every K-weighted reading takes
`mono_as="dual"|"single"`. "dual", the default, reads a mono asset as
it is played: into both speakers at full level, 3.01 dB above the
same samples in one speaker. "single" is the standard's reading of a
one-channel programme and what a file-based meter prints for a mono
file. More than two channels raise: the weights depend on a layout
this module is not told.

Units: LUFS for K-weighted readings (LU for differences), dBTP for
true peak, dB re full scale for the rest. Silence reads -inf; a
reading that does not exist is NaN.
"""

from functools import lru_cache

import numpy as np
from scipy.fft import next_fast_len, rfft, rfftfreq
from scipy.ndimage import minimum_filter1d
from scipy.signal import (
    butter,
    firwin,
    lfilter,
    oaconvolve,
    resample_poly,
    sosfilt,
)

from . import files

# --- BS.1770 K-weighting: the analogue prototypes behind the 48 kHz
# table (shelf corner Hz, shelf gain dB, shelf Q, the exponent that
# splits the shelf gain onto its band term; high-pass corner Hz, Q).
# BS.1770 prints the 48 kHz coefficients only: these six constants
# are not the standard's. They, and the coefficient expressions in
# _k_design, are transcribed from libebur128's filter initialisation
# (ebur128_init_filter in ebur128/ebur128.c; MIT licence, Copyright
# (c) 2011 Jan Kokemüller; the permission notice is reproduced in
# docs/recorded-audio.md under Acknowledgements). The scaling of the
# high-pass numerator is this module's own.
K_SHELF = (1681.974450955533, 3.999843853973347, 0.7071752369554196,
        0.4996667741545416)
K_HP = (38.13547087602444, 0.5003270373238773)
K_REF_SR = 48000    # the rate the standard's table is printed for
K_MIN_SR = 22050    # below this the clip is first taken up past K_REF_SR
# the standard's own table, for the controls (stage: b0 b1 b2 a0 a1 a2)
K_TABLE_48K = (
        (1.53512485958697, -2.69169618940638, 1.19839281085285,
            1.0, -1.69065929318241, 0.73248077421585),
        (1.0, -2.0, 1.0, 1.0, -1.99004745483398, 0.99007225036621))

BLOCK_S = 0.4       # gating block
HOP_S = 0.1         # 75 % overlap
ABS_GATE = -70.0    # LUFS
REL_GATE = -10.0    # LU under the mean of the blocks past ABS_GATE
OFFSET = -0.691     # makes a 997 Hz sine read its mean-square level
SHORT_S = 3.0       # under this an integrated reading is flagged
TAIL_S = 0.1        # silence appended so a filter's ring is counted
ACTIVE_REL_DB = 30.0    # active_loud: how far under the loudest frame
ACTIVE_FRAME_S = 0.010  # ... a sample's frame may sit, and that frame

TP_RATE = 192000    # true peak: oversample to at least this
TP_HALF = 64        # ... through a sinc this many input samples a side
TP_BETA = 10.0      # ... under a Kaiser window: images below -100 dB
TP_CHUNK = 1 << 16  # input samples oversampled at a time
LIMIT_PASSES = 6    # limiter: most detect-and-reduce rounds (4 seen)
LIMIT_UNDER = 1e-5  # ... each aimed this fraction under the ceiling
LIMIT_MIN_S = 0.001     # ... and the shortest look-ahead that converges
NORM_PASSES = 6     # normalize: most gain-and-measure rounds
NORM_TOL = 0.05     # ... the miss, in dB, at which it stops
NORM_UNDER_DB = 1e-8    # ... a gain held by the peak aims this far under
NORM_PUSH_DB = 3.0  # ... the most gain added to make up for the limiter
NORM_DEEP_DB = 12.0     # ... the most the limiter is asked to take off
NORM_KEEP = 0.25    # ... and the least of a push that must come through


# ---------------------------------------------------------------- guards

_rate = files._rate     # one rate check for the wing


def _planes(x, mono_as: str = "dual"):
    """(samples as (n, ch) float64, weight per channel)."""
    if mono_as not in ("dual", "single"):
        raise ValueError(f'mono_as must be "dual" or "single": {mono_as!r}')
    x = files._sound(x)         # float, finite, (n,) or (n, ch)
    if x.ndim == 1:
        x = x[:, None]
    ch = x.shape[1]
    if ch == 1:
        return x, np.array([2.0 if mono_as == "dual" else 1.0])
    if ch == 2:
        return x, np.array([1.0, 1.0])
    raise ValueError(
            f"{ch} channels: surround weights depend on the channel "
            "layout; measure a stereo fold or one channel at a time")


def _db(power) -> float:
    """10 log10 of a power; zero reads -inf without a warning."""
    with np.errstate(divide="ignore"):
        return float(10.0 * np.log10(power))


# ------------------------------------------------------------ K-weighting

def k_sos(sr: int) -> np.ndarray:
    """The two K-weighting biquads for rate sr as second-order
    sections, shape (2, 6): the high shelf, then the high-pass.

    Both are bilinear transforms of the analogue prototypes the
    standard's 48 kHz table was made from (constants and expressions
    transcribed from libebur128: see K_SHELF), so at 48000 the table
    comes back to the last printed digit. One departure, in the
    high-pass numerator. The table prints it as (1, -2, 1), which
    is a passband gain of
    +0.043 dB at 48 kHz. libebur128 and ffmpeg keep those three
    numbers at every rate, which lifts the passband a further
    0.04 dB at 24 kHz and lowers it 0.02 dB at 96 kHz; pyloudnorm
    scales them to unity gain and reads 0.04 LU under the table at
    every rate, 48 kHz included. Here the numerator is scaled so the
    passband gain is the 48 kHz table's at every rate. Largest
    departure from the 48 kHz response between 20 Hz and the lower
    of 20 kHz and 0.45 sr, this design then the literal numerator:
    96 kHz 0.006 and 0.028 dB; 44.1 kHz 0.002 and 0.005; 32 kHz 0.010
    and 0.032; 24 kHz 0.025 and 0.068; 22.05 kHz 0.031 and 0.082;
    16 kHz 0.066 and 0.152. What is left is the bilinear transform
    bending the shelf near 2.6 kHz, which grows as the rate falls:
    hence K_MIN_SR, below which k_weight() first raises the rate."""
    return np.array(_k_design(_rate(sr)))


@lru_cache(maxsize=16)
def _k_design(sr: int) -> tuple:
    f0, gain_db, q, split = K_SHELF
    k = np.tan(np.pi * f0 / sr)
    vh = 10.0 ** (gain_db / 20.0)
    vb = vh ** split
    a0 = 1.0 + k / q + k * k
    shelf = [(vh + vb * k / q + k * k) / a0, 2.0 * (k * k - vh) / a0,
            (vh - vb * k / q + k * k) / a0, 1.0, 2.0 * (k * k - 1.0) / a0,
            (1.0 - k / q + k * k) / a0]
    f0, q = K_HP
    k = np.tan(np.pi * f0 / sr)
    a0 = 1.0 + k / q + k * k
    k48 = np.tan(np.pi * f0 / K_REF_SR)
    g = (1.0 + k48 / q + k48 * k48) / a0    # exactly 1 at 48 kHz
    hp = [g, -2.0 * g, g, 1.0, 2.0 * (k * k - 1.0) / a0,
            (1.0 - k / q + k * k) / a0]
    return (tuple(shelf), tuple(hp))


def k_weight(x, sr: int):
    """K-weight a signal -> (y, rate). Mono or (n, ch); the channel
    layout is kept. The rate comes back because it may change: below
    K_MIN_SR (22.05 kHz) the signal is first oversampled by the
    smallest whole factor that reaches 48 kHz (3 at 16 kHz, 6 at
    8 kHz, 5 at 11.025 kHz), where the design is the standard's
    table (48 kHz) or within 0.002 dB of it (55.125 kHz), rather
    than trusting a shelf designed that close to Nyquist.

    The interpolator is the true-peak one (_tp_fir): flat to 0.47 of
    the clip's rate and -6 dB at its Nyquist, so the clip's whole
    band is counted. What it costs is the last 6 % under Nyquist,
    half kept and half mirrored just above: white noise that fills
    the band reads 0.06 LU under an exact band-limited copy at 8 kHz
    and 0.05 at 16 kHz, pink noise 0.02, and a recording whose own
    anti-alias filter emptied that band, nothing. files.resample is
    not used here: its transition band lies wholly under Nyquist (it
    must, to keep aliases out) and would read the same white noise
    0.34 to 0.42 LU low. The filters start from rest, as if silence
    came before the clip."""
    sr = _rate(sr)
    x = np.asarray(x, dtype=np.float64)
    if sr < K_MIN_SR:
        up = -(-K_REF_SR // sr)
        if len(x):
            x = resample_poly(x, up, 1, axis=0, window=_tp_fir(up))
        sr *= up
    if len(x) == 0:
        return x.copy(), sr
    return sosfilt(k_sos(sr), x, axis=0), sr


def _k_power(x, sr: int, mono_as: str, tail_s: float = 0.0):
    """(K-weighted power per sample summed over the channels with
    their weights, rate it is at). tail_s of silence is appended
    first when the clip is to be read as it sits inside silence,
    with the filters' ring past its last sample. Below K_MIN_SR
    such a clip also gets TP_HALF samples of silence in front: there
    it is oversampled, and the interpolator rings that far ahead of
    a clip that starts mid-sound (0.0003 dB of a 100 ms burst cut
    square at 8 kHz, which the burst has inside silence and would
    lose at the head of the array)."""
    planes, w = _planes(x, mono_as)
    if tail_s > 0.0 and len(planes):
        lead = TP_HALF if _rate(sr) < K_MIN_SR else 0
        tail = int(round(tail_s * _rate(sr)))
        ch = planes.shape[1]
        planes = np.concatenate([np.zeros((lead, ch)), planes,
                np.zeros((tail, ch))])
    y, rate = k_weight(planes, sr)
    # channel by channel: a matrix product would hand a trivial sum
    # to the BLAS thread pool
    p = w[0] * y[:, 0] ** 2
    for c in range(1, y.shape[1]):
        p += w[c] * y[:, c] ** 2
    return p, rate


def _slide_means(p: np.ndarray, block: int, hop: int) -> np.ndarray:
    """Mean of p over every block of `block` samples, one block per
    `hop`, whatever the two lengths: whole blocks only. Where the hop
    divides the block this is _block_means (exact sums); otherwise
    the sums are differences of one running total, good to about
    1e-12 of the clip's energy, which is why only a maximum is taken
    from them."""
    if block % hop == 0:
        return _block_means(p, hop, block // hop)
    if len(p) < block:
        return np.zeros(0)
    c = np.concatenate(([0.0], np.cumsum(p)))
    a = np.arange(0, len(p) - block + 1, hop)
    return (c[a + block] - c[a]) / block


def _block_means(p: np.ndarray, hop: int, per: int) -> np.ndarray:
    """Mean of p over every block of per * hop samples, one block per
    hop: whole blocks only. Hop sums are exact pairwise sums and a
    block is the sum of `per` of them, so no running total drifts."""
    n = len(p) // hop
    if n < per:
        return np.zeros(0)
    sums = p[:n * hop].reshape(n, hop).sum(axis=1)
    win = np.lib.stride_tricks.sliding_window_view(sums, per)
    return win.sum(axis=1) / (per * hop)


# ---------------------------------------------------------------- rulers

def integrated_report(x, sr: int, mono_as: str = "dual") -> dict:
    """Integrated loudness with what stands behind it: dict(lufs,
    secs, blocks, kept, gate_lufs, short).

    lufs       BS.1770-4 programme loudness: 400 ms blocks every
               100 ms; blocks at or under -70 LUFS dropped; then
               blocks at or under 10 LU below the mean of the rest
               dropped; the mean of what is left. NaN when the clip
               is shorter than one block (there is nothing to
               average), -inf when no block passes -70.
    secs       duration measured.
    blocks     blocks in the clip; kept: blocks that passed both
               gates.
    gate_lufs  the relative gate that was applied (NaN without one).
    short      True under 3 s. The number is still the standard's,
               but it rests on fewer than 27 blocks, each a quarter
               new, and the relative gate is set by the very event
               it is gating: treat it as a rough figure and prefer
               short_loud() or event_energy()."""
    return _gate(*_k_power(x, sr, mono_as))


def _gate(p: np.ndarray, rate: int) -> dict:
    """integrated_report() of a K-weighted power track at `rate`."""
    secs = len(p) / rate
    z = _block_means(p, int(round(HOP_S * rate)), int(round(BLOCK_S / HOP_S)))
    out = dict(lufs=float("nan"), secs=secs, blocks=len(z), kept=0,
            gate_lufs=float("nan"), short=secs < SHORT_S)
    if len(z) == 0:
        return out
    with np.errstate(divide="ignore"):
        lj = OFFSET + 10.0 * np.log10(z)
    past = lj > ABS_GATE
    if not past.any():
        out["lufs"] = float("-inf")
        return out
    gate = OFFSET + _db(z[past].mean()) + REL_GATE
    keep = past & (lj > gate)
    out.update(lufs=OFFSET + _db(z[keep].mean()), kept=int(keep.sum()),
            gate_lufs=gate)
    return out


def integrated(x, sr: int, mono_as: str = "dual") -> float:
    """Integrated loudness in LUFS (ITU-R BS.1770-4 / EBU R128): see
    integrated_report() for the gates and for the `short` flag this
    plain float cannot carry. NaN under 400 ms; -inf for silence.

    mono_as="dual" (default) reads a mono clip as a game engine or a
    browser plays it, the same samples in both speakers; "single"
    reads it as one channel, 3.01 LU lower, which is what a meter
    prints for a mono file. A 997 Hz sine peaking at -23 dBFS reads
    -26.0 as "single" and -23.0 as "dual" or as identical stereo."""
    return integrated_report(x, sr, mono_as)["lufs"]


def momentary_max(x, sr: int, mono_as: str = "dual",
        hop_s: float = 0.01) -> float:
    """The loudest 400 ms of the clip in LUFS: momentary loudness
    (ungated K-weighted mean square over 400 ms), its maximum.

    hop_s is the step the window slides by; the window itself is
    400 ms whatever the step. An EBU meter refreshes every 100 ms,
    but on that grid a 400 ms event reads up to 0.58 dB low depending
    on where it starts (50 ms off the grid, an eighth of it falls
    outside every block); 10 ms, the default, holds that to 0.06 dB
    so the reading belongs to the sound and not to its place in the
    file. Pass 0.1 to match a meter step for step.

    A clip shorter than 400 ms is measured as it would be heard, with
    silence after it: one block, zero-padded. For such a clip this is
    event_energy() + 3.98 dB."""
    if hop_s <= 0.0:
        raise ValueError(f"hop_s must be positive: {hop_s}")
    p, rate = _k_power(x, sr, mono_as)
    hop = max(1, int(round(hop_s * rate)))
    block = int(round(BLOCK_S * rate))
    if len(p) < block:
        p = np.concatenate([p, np.zeros(block - len(p))])
    return OFFSET + _db(_slide_means(p, block, hop).max())


def short_loud(x, sr: int, window_s: float = 0.125,
        mono_as: str = "dual") -> float:
    """Level of a short sound in LUFS: K-weighted power through a
    one-pole (exponential) smoother of time constant window_s, its
    maximum.

    125 ms is the "fast" constant of a sound level meter and close to
    the ear's own integration time: a steady sound reaches its true
    level within 1 dB after 200 ms (0.98 dB under at 200 ms, 0.18 at
    400, 0.01 at 800), so sounds of 200 ms and up read their level
    whatever their length, where a 400 ms block reads a 200 ms sound
    3 dB low. Under about 50 ms the reading falls with the length of
    the event (8.3 dB under at 20 ms): there the ear follows energy,
    and so does this ruler (an event much shorter than the window
    reads event_energy() + 9.03 dB, drifting 0.5 dB under that at
    30 ms and 1.6 dB at 100 ms: 10 log10((1 - exp(-T / 0.125)) / T)
    less 9.03), but event_energy() says it without a window in the
    way. Over clicks of 1 to 50 ms the two stand 8.19 to 9.02 dB
    apart, where that form gives 8.19 at 50 ms and 9.01 at 1 ms.
    Clicks more than that 0.82 dB apart in energy therefore come out
    in one order on both; closer ones of different length may not: a
    50 ms click holding 0.5 dB more energy than a 1 ms one reads
    0.30 dB lower here (tools/test_mic_loud.py:
    test_short_loud_and_event_energy_rank_clicks_alike).

    Defined for any length. 0.1 s of silence is appended before
    filtering, as event_energy() appends it, so the high-pass ring
    of a low click is counted and nothing depends on where the sound
    sits in the file: read only as far as its last sample, 10 ms of
    40 Hz cut tight is 2.35 dB under the same click inside silence
    (same test). A steady signal reads its integrated loudness."""
    if window_s <= 0.0:
        raise ValueError(f"window_s must be positive: {window_s}")
    p, rate = _k_power(x, sr, mono_as, tail_s=TAIL_S)
    if len(p) == 0:
        return float("-inf")
    a = 1.0 - np.exp(-1.0 / (window_s * rate))
    return OFFSET + _db(lfilter([a], [1.0, a - 1.0], p).max())


def event_energy(x, sr: int, mono_as: str = "dual") -> float:
    """K-weighted energy of the whole clip referred to one second, in
    LUFS: the loudness the clip would read if its energy were spread
    evenly over 1 s (a sound exposure level).

    For events under about 50 ms (a click, a tick, a pop, one knock)
    the ear ranks by energy, not by level: a 10 ms burst and a 30 ms
    burst of the same energy are equally loud though their levels
    differ by 4.8 dB. Equal-energy events read equal here whatever
    their length or place in the file, and silence around the event
    changes nothing. It is NOT a level: doubling a steady sound's
    length adds 3.01 dB, so use it to compare events, not beds.
    0.1 s of silence is appended before filtering so the high-pass
    ring of a low thump is counted."""
    p, rate = _k_power(x, sr, mono_as, tail_s=TAIL_S)
    return OFFSET + _db(p.sum() / rate)


def _active(p: np.ndarray, rate: int, rel_db: float,
        frame_s: float) -> np.ndarray:
    """The part of a power track that is the sound: the samples whose
    own frame, the frame_s of power centred on the sample, is within
    rel_db of the loudest such frame. One frame per sample, so
    nothing depends on where a frame grid would fall. Half a frame
    of silence is put before the track, the half frame a clip inside
    silence has before its first sample. Empty for silence."""
    if not rel_db > 0.0:
        raise ValueError(f"rel_db must be positive: {rel_db}")
    if not frame_s > 0.0:
        raise ValueError(f"frame_s must be positive: {frame_s}")
    f = max(1, int(round(frame_s * rate)))
    p = np.concatenate([np.zeros(f // 2), p])
    c = np.concatenate([np.zeros(f // 2 + 1), np.cumsum(p)])
    c = np.concatenate([c, np.full(f - 1 - f // 2, c[-1])])
    z = c[f:] - c[:-f]          # the frame around each sample of p
    top = z.max(initial=0.0)
    return p[(z >= top * 10.0 ** (-rel_db / 10.0)) & (top > 0.0)]


def _active_power(x, sr: int, rel_db: float, frame_s: float,
        mono_as: str) -> tuple:
    """(K-weighted power of the active samples of one clip, rate).
    TAIL_S and a frame of silence are appended first, so that a clip
    cut tight has the ring and the half frame past its last sample
    that the same clip has inside silence (and, at a rate that is
    oversampled, the ring before its first: see _k_power)."""
    p, rate = _k_power(x, sr, mono_as, tail_s=TAIL_S + frame_s)
    return _active(p, rate, rel_db, frame_s), rate


def active_loud(x, sr: int, rel_db: float = ACTIVE_REL_DB,
        frame_s: float = ACTIVE_FRAME_S, mono_as: str = "dual") -> float:
    """Level of the sound in a clip in LUFS, whatever silence the
    clip carries: the K-weighted mean square over the samples that
    are sound. A sample is sound when the frame_s of power centred
    on it is within rel_db of the loudest such frame.

    For a bark, a syllable, a line under 3 s: where integrated() has
    no reading (under 400 ms) or one that moves with the padding. A
    100 ms burst under four paddings reads the same here to 1e-9 dB,
    where integrated() moves 1.06 LU and a plain K-weighted mean
    5.6 dB. There is a frame for every sample, not a grid of them:
    on a grid of whole 10 ms frames a 20 ms burst reads 1.76 dB
    apart with where it starts. Steady noise reads its ungated
    K-weighted level (6 s of pink noise 0.016 dB under it: the half
    frame at each end is counted). A gain of g dB moves the reading
    by g, because the threshold hangs from the clip's own loudest
    frame (tools/test_mic_loud.py:
    test_active_loud_reads_the_sound_not_the_padding).

    Register (test_active_loud_register). The reading belongs to
    its threshold: say rel_db beside it.
    - A decaying sound has no edge, so the threshold decides how
      much of the tail is averaged in. An exponential decay reads
      10 log10((1 - 10 ** (-rel_db / 10)) / rel_db) plus a constant:
      2.21 dB lower at 50 than at 30. Measured on tones and noise
      decaying 60 dB in 0.1 to 2 s: 1.93 to 2.20 dB lower at 50,
      1.33 to 1.80 dB higher at 20. A speech-like line, which has
      edges, reads 0.19 dB lower at 50 and 0.50 higher at 20.
    - The part-filled frames at the two edges of a sound count as
      sound, so a burst of T seconds reads about
      10 log10(T / (T + frame_s)) under its level: 0.05 dB at
      800 ms, 0.21 at 200, 0.43 at 100, 0.84 at 50, 1.93 at 20 and
      3.42 at 10 ms, where short_loud() reads the 100 ms burst 2.63
      and the 20 ms one 8.57 low. From 100 ms up the reading is the
      level within half a decibel; under about 50 ms use
      event_energy().
    - frame_s moves it the same way: a speech-like line reads
      0.15 dB higher with 5 ms frames and 0.17 lower with 20 ms.

    TAIL_S and a frame of silence are appended before filtering, as
    event_energy() appends one, so a clip cut tight reads as it does
    inside silence, at 8 kHz as at 48 (_k_power). -inf for silence
    and for no samples."""
    p, _ = _active_power(x, sr, rel_db, frame_s, mono_as)
    return OFFSET + _db(p.mean()) if len(p) else float("-inf")


def _clips(clips) -> list:
    """A set of clips as a list. An array is refused: it is one
    signal, and read as a set it would be one clip per sample."""
    if isinstance(clips, np.ndarray):
        raise ValueError("clips is a list of signals at one rate; pass "
                "one signal as [x]")
    clips = list(clips)
    if not clips:
        raise ValueError("no clips")
    return clips


def session_loud(clips, sr: int, rel_db: float = ACTIVE_REL_DB,
        mono_as: str = "dual") -> float:
    """Loudness of a set of clips read as one programme, in LUFS:
    the sound of each clip as active_loud() finds it (the samples
    within rel_db of that clip's own loudest 10 ms frame), joined
    end to end with the silence left out, and read as integrated()
    reads: 400 ms blocks, both gates.

    For the lines of one voice from one session. Read one at a time,
    short lines have no steady integrated reading: ten speech-like
    lines of 0.9 to 2.4 s levelled alike by active_loud() read
    3.8 LU apart on integrated(), which counts each line's pauses
    with it. Read as a set, those ten lines at -30.0 read -29.99
    (tools/test_mic_loud.py: test_session_loud_reads_the_set).

    One rate for the set. `sr` is the rate of every clip, as a
    signal's rate always travels beside it: a clip recorded at
    another rate is brought to it by the caller with
    files.resample(). Nothing here can tell a clip at the wrong
    rate from a lower voice, and a list of rates raises. Brought
    to 24 and 44.1 kHz the ten lines above read within 0.003 LU of
    their 48 kHz reading, and at 16 kHz 0.017 LU under it, the
    resampler having taken their top 800 Hz. Mono and stereo clips
    may share a set; an array in place of the list raises, since it
    is one signal.

    Silence round any clip changes nothing, and a gain of g dB on
    every clip moves the reading by g. The order of the clips does
    matter, a little: the first and last 300 ms of the join lie in
    fewer blocks than the rest. Over 24 orders the ten level-matched
    lines spread 0.08 LU, and the same lines at levels up to 7 dB
    apart 0.42 LU.

    NaN when the set holds under 400 ms of sound in all. -inf when
    it holds more and no 400 ms block of it passes the -70 LUFS
    gate, which active_loud() does not have and this reading, being
    integrated()'s, does: ten lines at -75.0 on active_loud() read
    -inf as a set, and at -65.0 they read -64.99."""
    parts, rate = _session(_clips(clips), sr, rel_db, mono_as)
    return _gate(np.concatenate(parts), rate)["lufs"]


def _session(clips: list, sr: int, rel_db: float, mono_as: str) -> tuple:
    """(the active K-weighted power of each clip, the rate it is
    at)."""
    parts = [_active_power(x, sr, rel_db, ACTIVE_FRAME_S, mono_as)
            for x in clips]
    return [p for p, _ in parts], parts[0][1]


# ------------------------------------------------------------- true peak

def _factor(sr: int) -> int:
    """Smallest EVEN oversampling factor that reaches TP_RATE. Even,
    so the point midway between two samples is on the grid: that is
    where a tone at sr/4 with its samples at 45 degrees hides its
    peak, and a factor of 5 (44.1 kHz) would read it 0.11 dB low."""
    return 2 * max(1, -(-TP_RATE // (2 * sr)))


@lru_cache(maxsize=8)
def _tp_fir(factor: int) -> np.ndarray:
    """The interpolation filter for a whole factor: a Kaiser-windowed
    sinc with its -6 dB point exactly at the input's Nyquist, so its
    zero crossings fall on the input samples and the oversampled
    waveform passes through every one of them."""
    h = firwin(2 * TP_HALF * factor + 1, 1.0 / factor,
            window=("kaiser", TP_BETA))
    h.setflags(write=False)
    return h


def _peak_env(planes: np.ndarray, sr: int, factor: int) -> np.ndarray:
    """For each input sample n, the largest magnitude the oversampled
    waveform takes over [n, n + 1) on any channel, the sample itself
    included. Oversampled a chunk at a time with enough context on
    both sides that the chunks join exactly, so memory stays at one
    chunk however long the clip."""
    n = len(planes)
    q = np.abs(planes).max(axis=1)
    if factor == 1:
        return q
    h = _tp_fir(factor)
    pad = TP_HALF + 8           # the filter's reach, in input samples
    for a in range(0, n, TP_CHUNK):
        b = min(n, a + TP_CHUNK)
        lo, hi = max(0, a - pad), min(n, b + pad)
        up = resample_poly(planes[lo:hi], factor, 1, axis=0, window=h)
        part = np.abs(up[(a - lo) * factor:(b - lo) * factor]).max(axis=1)
        np.maximum(q[a:b], part.reshape(-1, factor).max(axis=1), out=q[a:b])
    return q


def true_peak_db(x, sr: int, factor=None) -> float:
    """True peak in dBTP: the largest magnitude of the waveform the
    samples describe, between the samples as well as on them, over
    all channels. -inf for silence.

    The signal is oversampled by the smallest even factor that
    reaches 192 kHz (4 at 48 kHz, 6 at 44.1 kHz, 8 at 24 kHz, 2 at
    96 kHz and above) through a polyphase Kaiser-windowed sinc, 64
    input samples a side: flat within 0.0001 dB to 0.47 sr, -6 dB at
    Nyquist, images under -99 dB from 0.525 sr. It passes through
    the samples themselves, so the reading is never below the sample
    peak. BS.1770 asks for at least 192 kHz because the reading can
    only miss a peak that falls between two oversampled points: at
    4 x the worst miss is 0.17 dB for a tone at sr/4 and 0.69 dB at
    Nyquist, and nothing for the sustained tones the controls use.
    factor overrides the choice (8 halves those angles and quarters
    the misses).

    Two things that are the waveform's and not the meter's. A tone
    that starts or stops dead has a true peak above its amplitude
    (the band-limited edge rings: +0.1 dB on a sine cut at full
    swing). And for energy within a few percent of Nyquist the peak
    depends on the reconstruction filter: on white noise this
    reading, ffmpeg's and an ideal brick wall differ by up to 0.3 dB.
    files.resample is not used here because its transition band
    lies wholly under Nyquist (it must, to keep aliases out) and
    would read such material 0.1 to 0.3 dB low."""
    sr = _rate(sr)
    planes, _ = _planes(x)
    if factor is None:
        factor = _factor(sr)
    if int(factor) != factor or factor < 1:
        raise ValueError(f"factor must be a whole number >= 1: {factor}")
    q = _peak_env(planes, sr, int(factor))
    return 2.0 * _db(q.max()) if len(q) else float("-inf")


# ---------------------------------------------------------- small speakers

# Small-speaker loudness measures. Each entry is a model of a speaker
# with no bass plus the ruler read through it; `limit_db` is a stated
# threshold on the loss (small_speaker_loss_db) past which a sound
# is treated as gone on such a speaker. The thresholds are
# conventions carried with the measures, not measurements made in
# this repository, and phone_line has none.
#
# phone_line   for a spoken line on a phone. The speaker: 4th-order
#              Butterworth high-pass at 400 Hz and a first-order
#              low-pass at 9 kHz. The ear: the signal plus `mix` of a
#              copy high-passed at 1.5 kHz (a +3.8 dB shelf, the K
#              pre-filter in spirit). The ruler: mean square over
#              100 ms blocks every 25 ms, blocks under 10 % of the
#              mean of all blocks dropped, in dB re full scale (no
#              K offset). Defined at 48 kHz; other rates are
#              resampled to it. Filters run once, forwards. The
#              order of the ear's high-pass is this module's choice
#              (first order: a shelf with no dip); a second-order one
#              reads speech about 1 dB lower, so a level set by this
#              profile is only comparable with one set by the same
#              `ear` entry.
# phone_knock  for a knock or a thump. The speaker: 12 dB/octave at
#              500 Hz, applied to the spectrum as the power response
#              (f/500)^4 / (1 + (f/500)^4), over the clip and
#              TAIL_S of silence after it so that the filter's ring
#              is counted and not wrapped round. The ruler: energy
#              referred to one second, dB re full scale.
# laptop_220   for an effect on a laptop or a phone. The speaker: a
#              4th-order Butterworth high-pass at 220 Hz. The ruler:
#              momentary_max(), the loudest K-weighted 400 ms.
PROFILES = {
    "phone_line": dict(measure="gated", sr=48000, hp=(4, 400.0),
            lp=(1, 9000.0), ear=(1, 1500.0, 0.55), block_s=0.1,
            hop_s=0.025, gate=0.1, limit_db=None),
    "phone_knock": dict(measure="energy", hp=(2, 500.0), limit_db=-7.0),
    "laptop_220": dict(measure="momentary", hp=(4, 220.0), limit_db=-9.0),
}

# Measured phone loudspeakers, as data: PROFILES above are models with
# a stated corner, these are tables. Each entry is the gain in dB of a
# phone's own speaker in the 23 third-octave bands of PHONE_BANDS_HZ,
# relative to the mean of that phone's seven bands from 1 to 4 kHz,
# plus the slopes (dB per octave) at which the curve is continued
# `below` its first band and `above` its last. The gains are
# statistics, band by band, of published third-octave measurements of
# phones playing pink noise through their loudspeakers (the spectra
# Notebookcheck prints in its phone reviews: fifteen phones reviewed
# 2021 to 2026, each at its highest volume setting, the microphone
# 15 cm away; credited in docs/recorded-audio.md): `typical` is the
# median, `thin` and `full` the quartiles,
# and `moderate` the mean of the two phones that were measured about
# 10 dB quieter than the rest. On five of the fifteen the bands from
# 100 to 160 Hz were within 10 dB of the room, so those three columns
# are upper bounds. The slopes are a model, not a measurement. No
# ruler in this module reads these tables: loam.mic.phone does
# (phone.CURVES is this dict).
PHONE_BANDS_HZ = (
        100.0, 125.0, 160.0, 200.0, 250.0, 315.0, 400.0, 500.0, 630.0,
        800.0, 1000.0, 1250.0, 1600.0, 2000.0, 2500.0, 3150.0, 4000.0,
        5000.0, 6300.0, 8000.0, 10000.0, 12500.0, 16000.0)
PHONE_CURVES = {
    "typical": dict(db=(
        -38.0, -32.4, -25.9, -23.5, -20.5, -18.4, -15.7, -11.2, -8.1,
        -5.9, -3.1, -1.6, -1.3, 0.8, 1.5, 1.5, 2.0,
        1.2, -0.6, -1.8, -4.3, -8.7, -17.2), below=12.0, above=24.0),
    "thin": dict(db=(
        -42.8, -35.6, -27.8, -26.8, -22.7, -21.6, -20.5, -15.2, -13.1,
        -7.5, -4.7, -2.2, -2.5, 0.3, 0.3, 0.7, 1.1,
        -0.3, -2.4, -4.5, -6.1, -11.1, -17.8), below=12.0, above=24.0),
    "full": dict(db=(
        -33.3, -29.3, -20.1, -17.6, -17.7, -14.2, -12.9, -7.2, -6.8,
        -4.8, -1.9, 0.2, 0.6, 1.5, 2.1, 2.4, 3.6,
        2.9, 1.0, -0.2, -1.1, -4.6, -14.7), below=12.0, above=24.0),
    "moderate": dict(db=(
        -23.0, -13.2, -9.6, -6.6, -6.5, -4.8, -6.8, -5.8, -3.9,
        -4.4, -5.8, -1.9, 0.9, 2.0, 0.7, 0.3, 3.8,
        4.9, 8.7, 7.4, 1.9, 0.1, -17.1), below=12.0, above=24.0),
}


def _profile(profile) -> dict:
    if isinstance(profile, dict):
        return profile
    if profile not in PROFILES:
        raise ValueError(f"unknown profile {profile!r}; one of "
                f"{sorted(PROFILES)} or a dict in their form")
    return PROFILES[profile]


def _mono_only(x, what: str) -> np.ndarray:
    x = files._sound(x)
    if x.ndim != 1:
        raise ValueError(f"{what} models one speaker and takes a mono "
                "signal: call files.to_mono first")
    return x


def _gated(x, sr: int, p: dict, through: bool) -> float:
    """Block-gated mean square, dB re full scale, of the ear-weighted
    signal, through the speaker or not."""
    x = _mono_only(x, "a gated speaker profile")
    if len(x) == 0:
        return float("-inf")    # as every other ruler reads no samples
    rate = p.get("sr") or sr
    if rate != sr:
        x = files.resample(x, sr, rate)
    if through:
        for key, kind in (("hp", "high"), ("lp", "low")):
            if p.get(key):
                order, hz = p[key]
                x = sosfilt(butter(order, hz, kind, fs=rate, output="sos"), x)
    if p.get("ear"):
        order, hz, mix = p["ear"]
        sos = butter(order, hz, "high", fs=rate, output="sos")
        x = x + mix * sosfilt(sos, x)
    hop = int(round(p["hop_s"] * rate))
    per = int(round(p["block_s"] / p["hop_s"]))
    pw = x * x
    if len(pw) < per * hop:
        pw = np.concatenate([pw, np.zeros(per * hop - len(pw))])
    z = _block_means(pw, hop, per)
    keep = z >= p["gate"] * z.mean()
    return _db(z[keep].mean())


def _energy(x, sr: int, p: dict, through: bool) -> float:
    """Energy referred to 1 s, dB re full scale, with the speaker's
    analogue power response laid on the spectrum.

    A response laid on a spectrum is a filter run round a loop of the
    transform's length: on the clip's own length the speaker's ring
    would wrap from the end of the sound onto its start, and the
    reading would move with the silence after it (a clip of one
    sample has only a 0 Hz bin, where the response is zero). So the
    transform is taken over the clip plus TAIL_S of silence, as
    event_energy() appends one: the ring of a 500 Hz corner is over
    in a few milliseconds."""
    x = _mono_only(x, "an energy speaker profile")
    if not through or len(x) == 0:
        return _db(np.sum(x * x) / sr)
    order, hz = p["hp"]
    nfft = next_fast_len(len(x) + int(round(TAIL_S * sr)), real=True)
    pw = np.abs(rfft(x, nfft)) ** 2
    pw[1:len(pw) - (nfft % 2 == 0)] *= 2.0      # both halves of the spectrum
    r = (rfftfreq(nfft, 1.0 / sr) / hz) ** (2 * order)
    return _db(np.sum(pw * r / (1.0 + r)) / nfft / sr)


def _speaker(x, sr: int, profile, through: bool, mono_as: str) -> float:
    sr = _rate(sr)
    p = _profile(profile)
    kind = p["measure"]
    if kind == "gated":
        return _gated(x, sr, p, through)
    if kind == "energy":
        return _energy(x, sr, p, through)
    if kind != "momentary":
        raise ValueError(f"profile measure {kind!r} is not known")
    planes, _ = _planes(x, mono_as)
    if through and len(planes):
        order, hz = p["hp"]
        planes = sosfilt(butter(order, hz, "high", fs=sr, output="sos"),
                planes, axis=0)
    return momentary_max(planes, sr, mono_as)


def small_speaker_loud(x, sr: int, profile="phone_line",
        mono_as: str = "dual") -> float:
    """How loud a sound is on a speaker with no bass, by one of the
    named measures in PROFILES (or a dict in their form). dB.

    The profiles do not share a scale: "phone_line" and "phone_knock"
    read dB re full scale, "laptop_220" reads LUFS. Compare sounds
    within a profile, never across. The phone profiles model one
    speaker and take mono; "laptop_220" follows mono_as like every
    K-weighted reading here. The default is the spoken-line measure
    because levelling a recorded voice for a phone is what this is
    reached for first."""
    return _speaker(x, sr, profile, True, mono_as)


def small_speaker_loss_db(x, sr: int, profile="laptop_220",
        mono_as: str = "dual") -> float:
    """What the small speaker takes away: the profile's reading
    through its speaker minus the same ruler without the speaker, in
    dB (0 = nothing lost, -9 = nine dB fainter). A sound living under
    the speaker's corner loses tens of dB and effectively vanishes;
    compare with the profile's `limit_db` (-9 for "laptop_220", -7
    for "phone_knock") to gate on it. NaN for silence.

    The default is "laptop_220" because it is the one with a stated
    pass/fail limit for effects."""
    return (_speaker(x, sr, profile, True, mono_as)
            - _speaker(x, sr, profile, False, mono_as))


# --------------------------------------------------------------- limiter

def _gain(need: np.ndarray, attack: int, hold: int) -> np.ndarray:
    """The limiter's gain from the gain each sample needs (<= 1).

    Sliding minimum over the last attack + hold samples, then a Hann
    moving average over the next attack samples. Every minimum that
    enters the average at sample n was taken over a window holding n,
    so each is <= need[n] and so is their weighted mean: the gain
    cannot overshoot, whatever the signal. Around one isolated peak
    the gain falls over `attack` samples, meets the need exactly at
    the peak, stays there for `hold` samples and rises over `attack`.
    Where nothing within reach needs reducing the gain is exactly
    1.0."""
    n = len(need)
    size = attack + hold + 1
    padded = np.concatenate([need, np.ones(attack)])
    low = minimum_filter1d(padded, size, origin=(size - 1) // 2,
            mode="constant", cval=1.0)          # min of [k - size + 1, k]
    w = np.hanning(attack + 3)[1:-1]
    cut = oaconvolve(1.0 - low, w / w.sum(), mode="valid")  # over [n, n+attack]
    busy = minimum_filter1d(low, attack + 1, origin=-((attack + 1) // 2),
            mode="constant", cval=1.0)[:n] < 1.0
    g = np.where(busy, 1.0 - cut, 1.0)
    return np.clip(np.minimum(g, need), 0.0, 1.0)


def _limiter(x, sr: int, ceiling_dbtp: float, lookahead_s: float,
        hold_s: float) -> np.ndarray:
    sr = _rate(sr)
    if lookahead_s < 0.0 or hold_s < 0.0:
        raise ValueError("lookahead_s and hold_s cannot be negative")
    planes, _ = _planes(x)
    c = 10.0 ** (ceiling_dbtp / 20.0)
    factor = _factor(sr)
    attack = max(1, int(round(max(lookahead_s, LIMIT_MIN_S) * sr)))
    hold = int(round(hold_s * sr))
    y = planes.copy()
    for _ in range(LIMIT_PASSES):
        q = _peak_env(y, sr, factor)
        if len(q) == 0 or q.max() <= c:
            break
        aim = c * (1.0 - LIMIT_UNDER)
        y *= _gain(aim / np.maximum(q, aim), attack, hold)[:, None]
    else:
        # the last resort, for a signal the rounds did not settle:
        # what is left over is taken off the whole clip, so the
        # ceiling holds whatever else. It aims under the ceiling as
        # the rounds do: a gain that lands on it exactly can read a
        # rounding error over
        top = _peak_env(y, sr, factor).max()
        if top > c:
            y *= c * (1.0 - LIMIT_UNDER) / top
    return y.reshape(np.shape(x))


def limit(x, sr: int, ceiling_dbtp: float = -1.0,
        lookahead_s: float = 0.005, hold_s: float = 0.01) -> np.ndarray:
    """Hold a signal under a TRUE-peak ceiling with a look-ahead gain
    that cannot overshoot. Mono or (n, 2); same shape and length out,
    no delay (the look-ahead is taken from the samples themselves).

    Whatever true_peak_db() reads on the input, it reads at most
    ceiling_dbtp on the output. A signal already under the ceiling
    comes back sample for sample, and so does every stretch farther
    than lookahead_s + hold_s from an over.

    How: the oversampled waveform gives each sample the gain it
    needs; a sliding minimum spreads each need over the look-ahead
    and the hold; a Hann moving average of the look-ahead's length
    rounds the corners (see _gain for why that cannot overshoot).
    One gain serves both channels, so the image does not move. The
    waveform is turned down, never clipped. Because a slowly moving
    gain times a signal is not exactly that signal's waveform scaled,
    the true peak is measured again and the round repeated on what is
    left: the first round leaves at most a few parts in 10^4 over,
    the second lands under. Each round aims 0.0001 dB under the
    ceiling so the last residue falls inside it.

    ceiling_dbtp  -1.0: the headroom EBU R128 asks for, and what a
                  lossy encoder needs so its own overshoot stays
                  under full scale.
    lookahead_s   5 ms: the gain falls along a raised cosine of this
                  length, which keeps the spectrum of the gain change
                  under a few hundred hertz, a dip, not a click.
                  Anything under 1 ms is taken as 1 ms. A gain that
                  moves from one sample to the next is a waveshaper:
                  it makes new peaks between the samples about as
                  fast as it removes them (with no look-ahead each
                  round leaves half of the overs, and noise 10 dB
                  hot is still 0.17 dB over after six), where 1 ms
                  settles in three or four rounds.
    hold_s        10 ms: the gain stays down this long after a peak
                  before it rises (over lookahead_s again). Half a
                  cycle at 50 Hz: without it the gain would follow
                  each half-wave of a bass note and bend it.

    Register. The ceiling holds on this module's own meter: 4 times
    oversampling at 48 kHz, the 192 kHz that BS.1770 asks for. A
    finer reconstruction finds what that grid steps over (see
    true_peak_db: up to 0.17 dB for a tone at sr/4, 0.69 dB at
    Nyquist). Measured on outputs limited to -1 dBTP: white noise
    reads -0.70 at 16 times and -0.53 on a 16 times FFT
    interpolation, a tone at 0.4 sr started at phase zero -0.56 on
    both, and the controls' tone at sr/4 or anything band-limited
    well under Nyquist, -1.00 on all three. For a master that must
    hold on any meter, set the ceiling half a decibel lower.

    Should LIMIT_PASSES rounds (6; no signal tried has needed more
    than 4) leave something over, it is taken off the whole clip by
    one gain, aimed 0.0001 dB under the ceiling like the rounds: the
    ceiling is the promise kept, and that is the one case in which
    samples far from an over move.

    The promise is about these float samples. Rounding them to PCM
    moves the true peak by a fraction of a step either way (16 bits:
    up to 0.0003 dB at -1 dBTP), which rulers.flags() allows for."""
    return _limiter(x, sr, ceiling_dbtp, lookahead_s, hold_s)


# ------------------------------------------------------------- normalize

def _measure(x, sr: int, mode: str, mono_as: str, profile) -> float:
    if mode == "integrated":
        return integrated(x, sr, mono_as)
    if mode == "short":
        return short_loud(x, sr, mono_as=mono_as)
    if mode == "active":
        return active_loud(x, sr, mono_as=mono_as)
    if mode == "speaker":
        return small_speaker_loud(x, sr, profile, mono_as)
    raise ValueError('mode must be "integrated", "short", "active" or '
            f'"speaker": {mode!r}')


def _reach(x, sr: int, target: float, measured: float, mode: str,
        mono_as: str, profile) -> tuple:
    """The one gain that brings x to target on the ruler, with no
    ceiling in the way -> (gain in dB, x under that gain, its
    reading).

    target - measured is that gain wherever the reading follows a
    gain, and it is tried first. An integrated reading does not
    follow one near the absolute gate: the gate stands at -70 LUFS
    whatever the gain, so levelling a quiet take up lifts its pauses
    over it; they enter the mean the relative gate hangs from, that
    gate drops, quieter blocks count, and the reading lands under
    the target (a take at -42 LUFS over a room at -78 dBFS, asked
    for -23, reads -23.73). Levelling down does the reverse. So the
    result is measured and the gain moved by the miss, again, until
    the reading is within NORM_TOL of the target or NORM_PASSES
    rounds are spent. Each round can only move the gain the same
    way (more gain never takes a block back out of the reading), so
    the rounds do not hunt; the closest one is returned, and what is
    left of the miss is the report's shortfall."""
    gain = target - measured
    best = None
    for _ in range(NORM_PASSES):
        y = files.gain_db(x, gain)
        got = _measure(y, sr, mode, mono_as, profile)
        miss = target - got
        if best is None or abs(miss) < abs(best[0]):
            best = (miss, gain, y, got)
        if not np.isfinite(miss) or abs(miss) < NORM_TOL:
            break
        gain += miss
    return best[1:]


def normalize(x, sr: int, target: float, peak_db: float = -1.0,
        mode: str = "integrated", limit: bool = False,
        mono_as: str = "dual", profile="phone_line"):
    """Move a sound to a loudness target by one gain -> (y, report).

    The gain is target - measured wherever the reading follows a
    gain. An "integrated" reading does not when the gain carries
    the take's pauses across the -70 LUFS gate, so the result is
    measured and the gain corrected until it reads within 0.05 dB of
    the target (_reach); a miss that is left is in the report.

    target   the reading wanted, in the units of the mode.
    mode     which ruler: "integrated" (LUFS; lines, beds, anything
             over about 3 s), "short" (short_loud, LUFS; effects),
             "active" (active_loud at its default threshold of
             30 dB, LUFS; one bark or short line on its own),
             "speaker" (small_speaker_loud with `profile`). The
             default is the standard measure; for a clip under 3 s
             the report says `short=True` and "short" is the better
             ruler.
    peak_db  true-peak ceiling in dBTP, default -1.0 (as limit()).
    limit    what to do when the gain would push the peak past the
             ceiling. False (default): give only as much gain as the
             peak allows and report the shortfall; the sound keeps
             its dynamics and nothing is hidden. True: give the gain
             and run limit(), then make up what the limiter took
             back, within bounds (below).

    With limit=True the gain is still ONE static gain before the
    limiter, and everything in the clip rises by it: the pauses and
    the noise floor as well as the peaks the limiter then turns
    down. So the gain is bounded four ways.
    - It never exceeds the gain that reaches the target with no
      ceiling (target - measured, unless the gate moved it) by more
      than 3 dB (NORM_PUSH_DB): that much is added to make up what
      the limiter takes back, and no more.
    - It never asks the limiter for more than 12 dB (NORM_DEEP_DB)
      off the highest peak. By then the limiter is no longer
      catching peaks, it is flattening the sound: on the controls
      the thirteenth decibel of gain returns 0.10 dB of loudness on
      a speech-like signal and nothing on pink noise, and costs a
      decibel of floor either way.
    - A push is not repeated when less than a quarter of the last
      one came through (NORM_KEEP), or when it bought less than
      0.05 dB (NORM_TOL).
    - At most 6 rounds, each push scaled by how much of the last
      came through.
    The result is the least gain tried whose reading is within
    0.05 dB of the best reached, and when that is short of the
    target the report says by how much. A target the limiter cannot
    reach is therefore answered with a bounded gain and a
    shortfall, never with the clip pressed flat against the ceiling.

    report: dict(mode, target, measured, gain_db, achieved, peak_db,
    limited_by_peak, reduction_db, shortfall, short).
      measured         the reading before, achieved the reading after
      gain_db          the static gain applied (before any limiter):
                       how far the floor and the pauses moved
      peak_db          true peak of y, dBTP
      limited_by_peak  the ceiling got in the way (gain held back, or
                       the limiter worked). A gain held back stops
                       1e-8 dB under the ceiling, so peak_db never
                       reads over it
      reduction_db     the most the limiter turned any sample down,
                       dB (0.0 when it did not run): how much crest
                       was given up
      shortfall        target - achieved, dB: 0 when the target was
                       met, positive when y is quieter than asked.
                       With limited_by_peak False it is what no one
                       gain could close: the reading steps as blocks
                       cross the gate
      short            the clip is under 3 s

    A sound with no reading (silence, or under 400 ms in "integrated"
    mode) raises ValueError rather than guessing a gain, and so does
    a target that is not a finite number."""
    target = float(target)
    if not np.isfinite(target):
        raise ValueError(f"target must be a finite number: {target}")
    measured = _measure(x, sr, mode, mono_as, profile)
    if not np.isfinite(measured):
        raise ValueError(
                f"no {mode} reading for this clip ({measured}): it is "
                "silent or too short for the ruler; try mode=\"short\"")
    peak = true_peak_db(x, sr)
    gain, y, achieved = _reach(x, sr, target, measured, mode, mono_as,
            profile)
    # the ceiling is aimed just under, never landed on: a product
    # that lands on it exactly can read a rounding error over
    room = peak_db - NORM_UNDER_DB - peak
    held = gain > room
    if held and not limit:
        gain = room
        y = files.gain_db(x, gain)
        achieved = _measure(y, sr, mode, mono_as, profile)
    if held and limit:
        top = min(gain + NORM_PUSH_DB, peak_db - peak + NORM_DEEP_DB)
        gain = min(gain, top)
        best = last = None
        for _ in range(NORM_PASSES):
            y = _limiter(files.gain_db(x, gain), sr, peak_db, 0.005, 0.01)
            got = _measure(y, sr, mode, mono_as, profile)
            miss = target - got
            # how much of the last push the limiter let through
            kept = 1.0 if last is None else (got - last[1]) / (gain - last[0])
            if best is None or abs(best[0]) - abs(miss) >= NORM_TOL:
                best = (miss, gain, y)
            else:
                break               # a push that bought nothing
            if abs(miss) < NORM_TOL or gain >= top or kept < NORM_KEEP:
                break
            last = (gain, got)
            gain = min(top, gain + miss / min(1.0, kept))
        _, gain, y = best
        achieved = _measure(y, sr, mode, mono_as, profile)
    cut = 0.0
    if held and limit:
        ref = np.abs(np.asarray(x, dtype=np.float64)) * 10.0 ** (gain / 20.0)
        live = ref > 0.0
        if live.any():
            cut = -2.0 * _db(np.min(np.abs(y)[live] / ref[live]))
    return y, dict(
            mode=mode, target=target, measured=measured, gain_db=gain,
            achieved=achieved, peak_db=true_peak_db(y, sr),
            limited_by_peak=bool(held), reduction_db=max(cut, 0.0),
            shortfall=target - achieved, short=len(y) / _rate(sr) < SHORT_S)


# --------------------------------------------------------------- session

def session_gain(clips, sr: int, target: float = -20.0,
        peak_db: float = -1.0, rel_db: float = ACTIVE_REL_DB,
        mono_as: str = "dual"):
    """The one gain that brings a set of clips to a loudness target
    -> (gain_db, report). Nothing is applied and no clip is
    returned: pass the gain to files.gain_db() for every clip of
    the set, and the lines keep their levels against each other.

    target   the session_loud() reading wanted. The default,
             -20 LUFS, is a level for one voice's lines to sit at
             before a mix is made of them. It is not a loudness
             target for a mix, which is a statement about minutes of
             everything playing together and applies to no single
             clip.
    peak_db  ceiling in dBTP for the highest true peak in the set.
             A gain that would pass it stops 1e-8 dB under it, as
             in normalize(), and the report states the shortfall.
    rel_db, mono_as  as session_loud().

    Why one gain. A ruler read per line follows what is loudest in
    that line: with the loudest syllable of a 2.4 s line raised by
    6 dB, short_loud() reads 5.51 dB more and active_loud() 2.05,
    and levelling by either takes that much of the performance
    back. The set's reading moves 0.42 dB, and the line's `offset`
    below rises 1.68 dB
    (tools/test_mic_loud.py: test_session_gain_is_one_gain).

    report: dict(target, measured, active, gain_db, achieved,
    peak_db, limited_by_peak, shortfall, rel_db, secs, short, clips).
      measured         session_loud() of the set as given
      active           the set on the ruler its clips are read on:
                       the mean square of all its active samples,
                       with no blocks and no gates (LUFS, as given)
      achieved         the same read again under gain_db. Where it
                       misses the target with limited_by_peak False,
                       blocks crossed the -70 LUFS gate; the gain is
                       not corrected for that as normalize() corrects
                       its own
      peak_db          the highest true peak of the set under the
                       gain, dBTP
      shortfall        target - achieved, dB
      rel_db           the threshold the readings were taken at
      secs             seconds of sound in the set, silence left out;
                       short is True under 3 s
      clips            one dict per clip, in the order given:
                       sha12, secs (the whole clip), active (its
                       active_loud()), offset (its active less the
                       set's) and peak_db (under the gain). offset
                       is how far a line stands from the set, one
                       ruler read twice: copies of one clip read 0
                       whatever the clip, and a line turned up 8 dB
                       reads 6.44 dB higher, 8.00 against the others,
                       the set's active level having moved 1.56.
                       Taken against `measured`, which has gates the
                       clip's reading has not, six copies of a line
                       whose last 60 % is 15 dB down would read
                       -1.84.

    A set with no reading raises ValueError, and the message says
    which of two things it is: the clips are silent or hold under
    400 ms of sound in all, or no 400 ms of that sound passes the
    -70 LUFS gate (see session_loud()). So does a target that is not
    finite."""
    target = float(target)
    if not np.isfinite(target):
        raise ValueError(f"target must be a finite number: {target}")
    clips = _clips(clips)
    sr = _rate(sr)
    parts, rate = _session(clips, sr, rel_db, mono_as)
    joined = np.concatenate(parts)
    measured = _gate(joined, rate)["lufs"]
    if np.isnan(measured):
        raise ValueError(
                "no reading for this set: its clips are silent, or hold "
                "under 400 ms of sound between them")
    level = OFFSET + _db(joined.mean())
    if not np.isfinite(measured):
        raise ValueError(
                f"no reading for this set: its sound stands at {level:.1f} "
                f"LUFS and no 400 ms of it passes the {ABS_GATE:.0f} LUFS "
                "gate the set is read through")
    peaks = [true_peak_db(x, sr) for x in clips]
    gain = target - measured
    # aimed just under the ceiling, as normalize() aims
    room = peak_db - NORM_UNDER_DB - max(peaks)
    held = gain > room
    if held:
        gain = room
    achieved = _gate(joined * 10.0 ** (gain / 10.0), rate)["lufs"]
    rows = []
    for x, p, peak in zip(clips, parts, peaks, strict=True):
        own = OFFSET + _db(p.mean()) if len(p) else float("-inf")
        rows.append(dict(sha12=files.sha12(x), secs=len(x) / sr,
                active=own, offset=own - level, peak_db=peak + gain))
    secs = len(joined) / rate
    return gain, dict(
            target=target, measured=measured, active=level, gain_db=gain,
            achieved=achieved, peak_db=max(peaks) + gain,
            limited_by_peak=bool(held), shortfall=target - achieved,
            rel_db=float(rel_db), secs=secs, short=secs < SHORT_S,
            clips=rows)
