"""Rulers — what a recording is, in numbers, before anything is done
to it.

loam/ruler.py measures what loam synthesises, and a synthesised sound
has no history. A recording does: a microphone, a preamp, a
converter, perhaps a codec and somebody's export settings, and each
leaves a mark that later work trips over. A clipped take cannot be
un-clipped by turning it down. A voice that stops dead at 7 kHz has
no sibilance for an envelope to find. A room at -50 dBFS becomes a
hiss the moment the take is levelled up. This module reads those
marks, and only those: every ruler here is one loam/ruler.py lacks,
and the two it already has (crest_db, centroid_hz) are called, not
copied.

  clipped_runs()       flat tops at the waveform's own extremes
  dc_offset()          the 0 Hz component
  noise_floor_db()     level of the quietest stretches
  bandwidth_hz()       where the occupied band ends
  highpass_corner_hz() where it begins
  spur_hz()            a lone tone standing outside that band
  card()               all of them plus level, loudness, crest and
                       centroid, as one dict of plain numbers
  flags()              the card read against the intake limits
  info()               card() and flags() for a file on disk, with
                       what its container says

Channels are never summed to mono before measuring: a sum cancels
whatever the channels hold in opposite phase and averages a clipped
channel with a clean one. Faults (peak, true peak, offset, floor,
flat tops) are read on each channel and the worst is kept; power
readings (loudness, spectrum, crest, centroid) pool the channels'
power.

Every reading states its register in its docstring: what it was
calibrated on, and the signals it reads wrongly. Silence reads -inf,
a reading that does not exist is NaN.
"""

import numpy as np
from scipy.signal import welch

from . import files

# --- clipped_runs(): calibrated in tools/test_mic_rulers.py
CLIP_STEPS = 2.0    # plateau tolerance in quantisation steps (TPDF span)
CLIP_FALL = 63.0    # a run's shoulders must fall this many run-end depths
CLIP_EXACT = 2.0    # depth, in steps, of a run of equal samples
CLIP_LEVELS = 64    # gaps between the top levels that give the step
CLIP_SAME = 1e-9    # values this close (re the largest) are one level
CLIP_DIVIDE = 256   # the smallest gap is at most this many steps
CLIP_WHOLE = 0.1    # a gap this close to a whole multiple is on the lattice
CLIP_COARSE = 1.0 / 128.0   # an 8-bit step: anything coarser is waveform
CLIP_SLOPE = 0.5    # a run moving this many steps a sample is a slope

# --- noise_floor_db()
FLOOR_BLOCK_S = 0.02    # block length
FLOOR_PCT = 10.0        # percentile of block power

# --- the occupied band
BAND_DROP_DB = 35.0     # see bandwidth_hz for the calibration
BAND_OCT = 1.0 / 3.0    # width of the band whose power is compared
BAND_WIN_S = 0.7        # longest analysis window
SPUR_GAP_OCT = 1.5      # a spur stands this far from any other content
SPUR_WIDE_OCT = 0.5     # ... and is narrower than this

# --- intake limits (flags)
WARN_BAND_HZ = 12000.0  # occupied band ends under this
WARN_FLOOR_DB = -60.0   # noise floor above this, dBFS
WARN_PEAK_DB = -1.0     # true peak above this, dBTP
WARN_PEAK_SLACK_DB = 0.01   # ... by more than a file's own rounding adds
WARN_DC_DB = -50.0      # offset above this, dBFS
FLOOR_NEAR_DB = 20.0    # a floor this close to the level is no pause
DC_SIGMAS_DB = 12.0     # offset: this far over what noise alone reads


# ---------------------------------------------------------------- guards

_rate = files._rate     # one rate check for the wing


def _planes(x) -> np.ndarray:
    """Samples as (n, ch) float64, finite; integer arrays are refused
    (files._signal says why)."""
    x = files._sound(x)
    return x[:, None] if x.ndim == 1 else x


def _db(amp) -> float:
    """20 log10 of an amplitude; zero reads -inf without a warning."""
    with np.errstate(divide="ignore"):
        return float(20.0 * np.log10(amp))


def _runs(mask: np.ndarray):
    """(starts, ends) of every run of True in a 1-D mask; ends are
    exclusive."""
    edge = np.diff(np.concatenate(([0], mask.view(np.int8), [0])))
    return np.flatnonzero(edge == 1), np.flatnonzero(edge == -1)


# ------------------------------------------------------------- flat tops

def _levels(v: np.ndarray) -> np.ndarray:
    """The CLIP_LEVELS + 1 highest distinct values of a channel,
    ascending. Values closer than CLIP_SAME of the largest magnitude
    are one level: sin(a) and sin(pi - a) differ in the last bit."""
    n = len(v)
    k = min(n, 1 << 16)
    eps = CLIP_SAME * float(np.max(np.abs(v)))

    def distinct(a):
        u = np.unique(a)
        return u[np.concatenate(([True], np.diff(u) > eps))]

    u = distinct(np.partition(v, n - k)[n - k:])
    if len(u) <= CLIP_LEVELS and k < n:
        u = distinct(v)
    return u[-(CLIP_LEVELS + 1):]


def _step(v: np.ndarray) -> float:
    """Quantisation step of the lattice the top of a channel sits on,
    or 0.0 when it sits on none.

    Read from the gaps between the highest distinct values: at the
    top because that is where it is used, and because a fade or a
    gain ride elsewhere in the clip fills the lattice in without
    touching the crests. The step is the largest value every gap is
    a whole multiple of: the smallest gap over m, for the smallest
    whole m up to CLIP_DIVIDE that leaves every gap within
    CLIP_WHOLE of a whole multiple. Not simply the smallest gap: a
    tone whose period is a whole number of samples takes a few dozen
    values, none of them neighbours. Samples on no lattice have
    unrelated gaps, fail for every m and read 0.0, with one
    exception: a top that is a slope. Where the highest values are
    the successive samples of a ramp (a sawtooth whose period is a
    whole number of samples, a decay that starts dead at its
    largest sample), their gaps are even and the "step" read is the
    slope per sample. Nothing in the values tells that from a coarse
    lattice, so clipped_runs() tells it from the runs: see _slopes.

    Samples that have been through float32 need more care. A 24-bit
    take turned down and kept as float32 sits exactly on float32's
    grid and only near its own, coarser lattice, and it is the
    coarse one that makes the samples of a crest equal. So a step no
    coarser than float32's grid at that value is not believed, and
    neither is a failure to find one in samples float32 can hold
    (unless they are whole 24-bit numbers, a PCM file's, or take
    fewer values than the reading needs, a test tone's). In both
    cases the step is read as the mean of the smallest gaps, those
    within two float32 steps of the smallest: no gap between two
    levels of a lattice is smaller than its step, so this never
    reads much too fine, and it reads too coarse where the top
    levels are not neighbours, which costs sensitivity and no false
    alarm.

    Also 0.0 when the step would be coarser than an 8-bit one: no
    format quantises that coarsely, so the gap is the waveform's (a
    square wave has two values and one gap)."""
    top = _levels(v)
    gaps = np.diff(top)
    if len(gaps) == 0:
        return 0.0
    least = float(gaps.min())
    grid = float(np.spacing(np.float32(abs(top[-1]))))
    m = np.arange(1, CLIP_DIVIDE + 1)
    steps = (gaps / least)[None, :] * m[:, None]
    whole = np.abs(steps - np.rint(steps)).max(axis=1) < CLIP_WHOLE
    if whole.any():
        q = least / float(m[np.argmax(whole)])
        doubt = q <= grid
    else:
        q = 0.0
        pcm = top * float(1 << 23)
        doubt = (len(gaps) == CLIP_LEVELS
                 and np.array_equal(top, top.astype(np.float32))
                 and not np.array_equal(pcm, np.rint(pcm)))
    if doubt:
        # at or under, so the smallest gap itself always counts: where
        # the top value is zero float32's grid is too fine to add
        q = float(np.mean(gaps[gaps <= least + 2.5 * grid]))
    return 0.0 if q > CLIP_COARSE else q


def _passes(q: float, tol) -> list:
    """The (tolerance, depth) pairs a channel is searched with, as
    linear amplitudes. depth is how far a run's own ends may sit
    under the true crest, the unit a fall is counted in.

    A tolerance given by the caller is used alone. Otherwise samples
    with no step (q = 0) are searched for exact plateaus, and any
    fall at all counts. Samples with one are searched twice:

    - within CLIP_STEPS steps, the span TPDF dither moves a plateau
      over (and half a step more, so that a lattice which is not
      exact in binary keeps its second step), where the ends may be
      CLIP_STEPS + 3 steps down: the tolerance, rounding, and dither
      on the largest sample and on the end itself;
    - exactly, for a plateau left exact, with a depth of CLIP_EXACT
      steps: one for rounding, which is all that puts the ends of a
      run of equal samples under the crest, and as much again
      because the step may be read too fine (_step). This search is
      two and a half times as sensitive as the first."""
    if tol is not None:
        return [(float(tol), float(tol) + 3.0 * q)]
    if q == 0.0:
        return [(0.0, 0.0)]
    return [((CLIP_STEPS + 0.5) * q, (CLIP_STEPS + 3.0) * q),
            (0.0, CLIP_EXACT * q)]


def _slopes(v: np.ndarray, a: np.ndarray, length: np.ndarray,
        q: float) -> np.ndarray:
    """Which candidate runs are a slope and not a plateau: every
    sample of the run differs from the one before it by CLIP_SLOPE
    steps or more, all in the same direction.

    The search within CLIP_STEPS steps of the top admits three
    samples a step apart, which is what dither can make of a plateau
    and also what a ramp one step per sample steep is, and _step
    reads exactly that step from a ramp. A plateau is several
    samples at ONE level: dither scatters them about it, up and
    down, and a rounding error is far under half a step. A run that
    only climbs or only falls is the waveform passing through. The
    price: a dithered plateau of exactly three samples comes out in
    strict order one time in 43 (the outer values of TPDF dither
    have a probability of 1/8 each), and is then not counted; a
    longer one cannot span the tolerance in order."""
    d = np.diff(v)
    out = np.zeros(len(a), dtype=bool)
    for way in (d >= CLIP_SLOPE * q, d <= -CLIP_SLOPE * q):
        c = np.concatenate(([0], np.cumsum(way)))
        out |= c[a + length - 1] - c[a] == length - 1
    return out & (length > 1)


def _plateaus(v: np.ndarray, min_run: int, tol: float, depth: float):
    """Candidate flat tops at the upper extreme of one channel ->
    (starts, lengths, fall): every run of at least min_run samples
    within tol of the maximum, and for each how far the waveform
    falls beside it, in units of depth. The fall is the largest of
    six probes, at a quarter, a half and one run length beyond each
    end; a probe beyond the clip is not taken. inf where depth is
    zero and there is any fall at all."""
    none = (np.zeros(0, np.int64), np.zeros(0, np.int64), np.zeros(0))
    n = len(v)
    hi = float(v.max())
    if abs(hi) <= tol or hi == float(v.min()):
        return none             # the extreme is silence, or all there is
    a, b = _runs(v >= hi - tol)
    keep = b - a >= min_run
    a, b = a[keep], b[keep]
    if len(a) == 0:
        return none
    length = b - a
    drop = np.zeros(len(a))
    for frac in (0.25, 0.5, 1.0):
        off = np.ceil(length * frac).astype(np.int64)
        for at in (a - off, b - 1 + off):
            ok = (at >= 0) & (at < n)
            drop = np.maximum(drop, np.where(
                    ok, hi - v[np.clip(at, 0, n - 1)], 0.0))
    with np.errstate(divide="ignore", invalid="ignore"):
        fall = np.where(drop > 0.0, drop / depth, 0.0)
    return a, length, fall


def clipped_runs(x, sr: int, min_run: int = 3, tol=None) -> np.ndarray:
    """Flat-topped runs -> int array (k, 2) of (start, length) in
    samples, in order of time. Empty when there are none.

    A converter that runs out of range holds its last value, so a
    clipped crest is a plateau: several samples at one level with the
    waveform falling steeply away on either side. The level need not
    be full scale. A take clipped at the recorder and turned down
    later is just as broken and peaks wherever the gain left it, so
    the plateau is looked for at the waveform's OWN extremes, the
    largest and the smallest sample of each channel, wherever they
    are.

    Two things besides a clip put equal samples at the top, and both
    are measured away:

    - Quantisation. A 25 Hz sine at 48 kHz moves less than one 16-bit
      step across the three samples at its crest, so they are equal,
      and an unclipped PCM file would read a run on every cycle. So
      the step is read from the samples (_step) and a run must be
      FLANKED by a fall. A smooth crest whose ends sit a depth d
      under its top has, by its own curvature, fallen about 16 d one
      run length further out (a parabola through three samples, read
      three beyond); a clipped one falls as far as the waveform was
      going. The fall is read a quarter, a half and one run length
      beyond each end and the largest kept, in units of d.
    - Dither. TPDF dither moves a plateau by one step either way, so
      a lattice is searched twice (_passes): for runs within two
      steps of the top, where d is five steps, and for runs of
      exactly equal samples, where d is two.
    - A slope. Three samples of a ramp one step per sample steep lie
      within two steps of its top, and the jump a sawtooth or a hard
      onset has beside them is a fall. They are not at one level: a
      run found within two steps whose samples only climb or only
      fall, half a step or more each time, is left out (_slopes).

    CLIP_FALL, the fall a run must show, is 63 d. Measured on
    UNCLIPPED signals (sines from 20 Hz to 3 kHz and noise low-passed
    from 30 Hz to 3 kHz, at 44.1, 48 and 96 kHz, in 8, 16 and 24
    bits, with and without dither, from full level to 40 dB under):
    the largest fall beside a crest is 26.6 d in the search within
    two steps and 11.0 d in the exact one. Measured on sines from
    50 Hz to 2 kHz with 0.5 dB CLIPPED off the crest, turned down by
    up to 20 dB and written as 16 or 24 bits, with and without
    dither: the smallest fall is 150 d in the search within two
    steps. 63 is the geometric mean of 26.6 and 150. With it, in a
    dithered 16-bit file, 0.1 dB of clipping is found down to 12 dB
    under full scale, 0.25 and 0.5 dB down to 20, 1 dB down to 30
    and 3 dB down to 40; an exact plateau is found about 10 dB
    further down, and in 24 bits all of them are found at -50.

    min_run  shortest run counted, default 3 samples: two equal
             samples at a crest happen whenever a sine's peak falls
             midway between them.
    tol      plateau tolerance as a linear amplitude, searched once
             (d is tol plus three steps); None (default) is the two
             searches above. Pass one for a plateau known to carry
             noise.
    sr       not used by the detection, which is a fact about samples;
             it is here so every ruler is called the same way. Divide
             by it for seconds.

    Mono or (n, ch): each channel is searched on its own and the
    runs of all of them come back together. A run two channels share
    sample for sample is listed once, so a mono take stored as two
    channels reads what the mono take reads.

    A square wave. A naive square (two values) is a sine clipped all
    the way, and it reads one run per half cycle; so does a polyBLEP
    pulse, whose tops are flat between its corrected samples. That is
    the right reading: the ruler states a fact about the waveform,
    not a verdict on how it came about, and only the caller knows a
    square was meant. A square built from its harmonics has ripple
    where the tops would be and reads nothing.

    Register: exact plateaus, or plateaus moved only by dither, AT
    the channel's extremes.
    - A clipped take that was then faded or gain-ridden keeps only
      the plateaus left at the top (a 3 ms and a 10 ms fade take 5 of
      440 runs from a 220 Hz tone).
    - One that was resampled, filtered or sent through a lossy codec
      has ripple where its plateaus were and reads nothing: a sine
      clipped at half its height reads 440 runs, and none after a
      48 to 44.1 kHz resample.
    - A fall is counted in steps, 126 of them at the least, so a
      signal whose whole swing is smaller (an 8-bit file under
      -6 dBFS, a 16-bit one under -54) cannot show one and reads
      nothing. Nor can a waveform of a few values less than an 8-bit
      step apart, which passes for a coarse file: a square wave
      under -48 dBFS.
    - A take that went through a gain and float32 has its step
      estimated, not read (_step). Its plateaus are found, but a
      test tone whose period is a whole number of samples, clipped
      hard and kept that way, has too few values to estimate from
      and can read half its runs, or under -12 dBFS none.
    - A level of digital zero is silence, not a plateau.
    - With tol given, every run within tol counts, slopes included:
      a ramp cut dead then reads a run at its top."""
    _rate(sr)
    planes = _planes(x)
    if min_run < 1:
        raise ValueError(f"min_run must be at least 1: {min_run}")
    if tol is not None and tol < 0.0:
        raise ValueError(f"tol is a linear amplitude: {tol}")
    n = len(planes)
    found = [np.zeros((0, 2), dtype=np.int64)]
    for c in range(planes.shape[1] if n else 0):
        # the two extremes apart: a square's tops and bottoms touch
        for v in (planes[:, c], -planes[:, c]):
            mark = np.zeros(n + 1, dtype=np.int64)
            q = _step(v)
            for t, depth in _passes(q, tol):
                a, length, fall = _plateaus(v, int(min_run), t, depth)
                keep = fall > CLIP_FALL
                if tol is None and t > 0.0:
                    keep &= ~_slopes(v, a, length, q)
                np.add.at(mark, a[keep], 1)
                np.add.at(mark, a[keep] + length[keep], -1)
            a, b = _runs(np.cumsum(mark[:-1]) > 0)
            found.append(np.stack([a, b - a], axis=1))
    return np.unique(np.concatenate(found), axis=0).astype(np.int64)


# ---------------------------------------------------------------- offset

_dc = files._dc     # Hann-weighted mean of each channel: the one
# estimate files.condition() removes and dc_offset() reads


def dc_offset(x) -> float:
    """The 0 Hz component, as a signed linear amplitude: the mean of
    the samples under a Hann window. For (n, ch) the channel with the
    largest offset is returned. 20 log10 of its magnitude is dBFS.

    Why a window: the plain mean of a clip that ends part-way through
    a cycle is not zero, and the lower the tone and the shorter the
    clip the worse it is. A clean 50 Hz tone at half scale, 0.25 s
    long and cut mid-cycle, has a plain mean of 0.0127 (-37.9 dBFS,
    which would pass for a faulty converter) and a Hann mean of
    0.00008 (-81.7 dBFS). The window's weights sum to one, so a true
    offset reads at full value: the same tone on an offset of 0.01
    reads 0.00992.

    Register: an offset that holds for the whole clip. Whatever the
    sound itself holds under about 2 / duration Hz cannot be told
    from an offset in a clip that long and is counted as one. A
    microphone passes nothing down there, but synthetic noise does,
    and how much follows from its level and its length: for white
    noise of n samples the reading scatters about zero with an RMS
    of the noise's own level less 10 log10(n / 1.5) dB (1.5 is the
    Hann window's noise bandwidth). One second at 48 kHz and
    -20 dBFS: -65.1 dBFS RMS, and the largest of 300 seeds -55.5;
    a tenth of a second: -55.1 and -46.2. flags() sets its limit
    from that law, so a short loud clip is not called offset for
    being short. An empty clip reads 0.0.

    files.condition(dc=True) subtracts this same estimate, so a
    conditioned clip reads zero here until its fades move it."""
    planes = _planes(x)
    if len(planes) == 0:
        return 0.0
    d = _dc(planes)
    return float(d[np.argmax(np.abs(d))])


# ----------------------------------------------------------------- floor

def noise_floor_db(x, sr: int, block_s: float = FLOOR_BLOCK_S,
        pct: float = FLOOR_PCT) -> float:
    """Level of the quietest stretches in dBFS (RMS, unweighted; a
    full-scale sine is -3.01): the pct-th percentile of the power of
    whole blocks of block_s seconds, taken about the offset the quiet
    blocks themselves sit on.

    In a take with pauses the quietest blocks are the room and the
    preamp, and this is the noise floor. Bursts of tone covering half
    of a clip over white noise at -70.0 dBFS read -70.2; the reading
    sits a little under the true floor because it is a low
    percentile of blocks that scatter (0.2 dB for white noise in
    20 ms blocks, 0.7 to 0.9 dB for pink noise from 20 Hz up, which
    rumbles).

    The offset. A recorder's offset is not noise and must come off
    before the power is taken, but it has to be the offset of the
    PAUSES, not the mean of the clip: the mean of a one-shot or of a
    burst cut part-way through a cycle is not zero, and subtracting
    it from a quiet block puts it there (a 5 ms thump over a floor
    at -90 dBFS would read -46.0, the level of its own mean). So
    the blocks are ranked twice. First about the median of every
    block's mean, which a few loud blocks cannot move; the blocks at
    or under the pct-th percentile of that are the quiet ones, and
    the median of THEIR means is the offset every block is then
    measured about. A constant offset comes off exactly. A rumble
    under the floor is not constant and stays in the reading: 17 Hz
    at -60 dBFS under bursts of tone reads -62.2 (each block about
    its own mean would read -69.4).

    That first ranking has a limit. A sound that swings one way only,
    by more than it varies about its own mean, and fills MOST of the
    blocks makes the median of the block means its own mean; the
    pauses then rank as the loud blocks and the reading is the
    sound's level. Rectified pulses (0.3 |sin|^4 at 150 Hz) in 70 %
    of a clip over a floor at -70 dBFS read -19.2. All three
    conditions are needed: the same pulses in 45 % of the clip read
    -70.1, and with their mean removed, as a microphone or any
    AC-coupled input delivers them, -70.1 at 70 %. It is a synthetic
    or DC-coupled signal's case (an envelope, a control signal, a
    rectified wave), and such a reading lands within FLOOR_NEAR_DB of
    the loudness, where flags() already reads "no pause found".

    In a sound WITHOUT pauses (a held tone, a music bed, a one-shot
    cut tight) the quietest blocks are still the sound, and the
    reading is only an upper bound on the floor: steady noise at
    -20 dBFS reads -20.2. A decay reads wherever its tail has fallen
    to. Nothing in the samples says which case this is; compare with
    the loudness, and treat a floor within about 20 dB of it as "no
    pause found" (flags() does: FLOOR_NEAR_DB).

    block_s  20 ms: one period of the lowest voice (50 Hz), so a
             block inside a held vowel is not emptied by landing
             between glottal pulses, and short enough to fit in the
             gap between two words (bursts 30 ms apart over a floor
             at -70 dBFS read -70.0; 50 ms blocks read -17).
    pct      10: low enough to pick the pauses of a take that is
             nine parts speech, high enough that the reading rests on
             more than one block from 0.2 s of audio up.

    Blocks of digital silence (every sample exactly zero: padding, a
    gate, a trimmed edit) are not a floor and are left out; a clip
    that is nothing else reads -inf. Shorter than one block: NaN.
    For (n, ch) each channel is read and the highest floor kept."""
    sr = _rate(sr)
    planes = _planes(x)
    if not 0.0 <= pct <= 100.0:
        raise ValueError(f"pct is a percentile: {pct}")
    m = int(round(block_s * sr))
    if m < 1:
        raise ValueError(f"block_s is shorter than a sample: {block_s}")
    nb = len(planes) // m
    if nb == 0:
        return float("nan")
    body = planes[:nb * m].reshape(nb, m, -1)
    live = np.any(body != 0.0, axis=1)                  # (nb, ch)
    mean = body.mean(axis=1)
    var = np.mean((body - mean[:, None, :]) ** 2, axis=1)
    floors = []
    for c in range(var.shape[1]):
        v, mu = var[live[:, c], c], mean[live[:, c], c]
        if len(v) == 0:
            continue
        pw = v + (mu - np.median(mu)) ** 2
        rest = np.median(mu[pw <= np.percentile(pw, pct)])
        floors.append(np.percentile(v + (mu - rest) ** 2, pct))
    if not floors:
        return float("-inf")
    return 0.5 * _db(max(floors))


# --------------------------------------------------------- occupied band

def _spectrum(planes: np.ndarray, sr: int):
    """Long-term power spectrum -> (f, p): Welch's method, Hann
    windows half overlapped, the channels' power summed; p is a
    density, so p times the bin width is power. The window is the
    largest power of two that fits in BAND_WIN_S and in the clip
    (1.5 Hz bins at 48 kHz from 0.7 s up). The clip is extended by
    half a window of silence at both ends so every sample is under
    the same total weight: without that the first and last half
    window of a one-shot, its attack, would hardly count. Each
    channel's mean is removed first. None under 16 samples."""
    n = len(planes)
    if n < 16:
        return None
    nper = 1 << int(np.floor(np.log2(min(n, BAND_WIN_S * sr))))
    hop = nper // 2
    y = planes - planes.mean(axis=0)
    ch = y.shape[1]
    y = np.concatenate([np.zeros((hop, ch)), y,
            np.zeros((hop + (-n) % hop, ch))])
    f, p = welch(y, fs=sr, window="hann", nperseg=nper, noverlap=hop,
            detrend=False, scaling="density", axis=0)
    return f, p.sum(axis=1)


def _lone(mask: np.ndarray, e: np.ndarray, power: np.ndarray):
    """Runs of occupied positions -> (first, last, lone): the index
    of each run's ends and whether it is a spur, a run narrower than
    SPUR_WIDE_OCT with SPUR_GAP_OCT of nothing on both sides (or the
    end of the spectrum). The run that holds the loudest third-octave
    is the sound itself and never a spur."""
    a, b = _runs(mask)
    b = b - 1
    at = np.log2(np.maximum(e, e[1]))
    gap = at[a[1:]] - at[b[:-1]]
    clear = ((np.concatenate(([np.inf], gap)) >= SPUR_GAP_OCT)
            & (np.concatenate((gap, [np.inf])) >= SPUR_GAP_OCT))
    lone = clear & (at[b] - at[a] < SPUR_WIDE_OCT)
    lone[np.argmax(np.maximum.reduceat(power, a))] = False
    return a, b, lone


def _edges(x, sr: int, drop_db: float):
    """(low edge, high edge, spur) of the occupied band in Hz; NaN
    for silence or a clip under 16 samples. spur is the frequency of
    the strongest lone tone outside the band, NaN when there is
    none."""
    sr = _rate(sr)
    if drop_db <= 0.0:
        raise ValueError(f"drop_db is a positive number of dB: {drop_db}")
    got = _spectrum(_planes(x), sr)
    nan = (float("nan"),) * 3
    if got is None:
        return nan
    f, p = got
    df = f[1] - f[0]
    # bin k holds [e[k], e[k + 1]]; c is the power under each edge
    e = np.concatenate(([0.0], f[:-1] + 0.5 * df, [f[-1]]))
    c = np.concatenate(([0.0], np.cumsum(p * np.diff(e))))
    ratio = 2.0 ** BAND_OCT
    above = np.interp(np.minimum(e * ratio, e[-1]), e, c) - c
    below = c - np.interp(e / ratio, e, c)
    ref = float(above.max())
    if not ref > 0.0:
        return nan
    thr = ref * 10.0 ** (-drop_db / 10.0)
    # the band above each position: a tone at f0 fills the run of
    # positions from f0 / ratio up to f0
    a, b, lone = _lone(above >= thr, e, above)
    k = int(b[~lone][-1])
    hi = e[k]
    if k + 1 < len(e):          # where the power above crosses thr
        hi += (e[k + 1] - e[k]) * (above[k] - thr) / (above[k] - above[k + 1])
    spur = float("nan")
    if lone.any():
        i = int(np.flatnonzero(lone)[np.argmax(
                np.maximum.reduceat(above, a)[lone])])
        top = np.searchsorted(e, e[b[i]] * ratio)
        spur = float(f[a[i] + np.argmax(p[a[i]:top])])
    a, b, lone = _lone(below >= thr, e, below)
    j = int(a[~lone][0])
    lo = e[j]
    if j > 0:
        lo -= (e[j] - e[j - 1]) * (below[j] - thr) / (below[j] - below[j - 1])
    return float(lo), float(hi), spur


def bandwidth_hz(x, sr: int, drop_db: float = BAND_DROP_DB) -> float:
    """Where the occupied band ends, in Hz: the highest frequency
    with anything above it. Precisely, the highest f for which the
    third-octave just above f still holds power within drop_db of
    the loudest third-octave of the long-term spectrum.

    It is the ruler for "has this been through a narrow channel?": a
    phone codec, a low-rate export, a model that works at 16 kHz and
    was upsampled afterwards each leave a spectrum that stops dead,
    and everything above the stop is empty however high the file's
    own rate is.

    Why third-octaves and not the spectrum's own bins: a third-octave
    is about the width of the ear's own band, so a tone and a band of
    noise of equal power read equal, and natural sound, whose power
    per hertz falls with frequency, is not read as band-limited for
    having a tilt. Why the band ABOVE f and not one centred on it: a
    centred band still catches the occupied band until f is a sixth
    of an octave past the edge, and reads a brick wall 12 % high.

    drop_db  how far under the loudest third-octave still counts as
             occupied, default 35 dB. Set between what must read as
             content and what must not, both measured at 16 kHz
             against the loudest third-octave. Content: the top of
             full-band noise whose power per hertz falls 9 dB per
             octave above 500 Hz (a stand-in for the long-term
             spectrum of speech, on the dull side), 31.0 dB down.
             Not content: white noise at -60 dBFS, the floor limit
             below, under a signal at -20 dBFS that stops at 7.2 kHz,
             38.8 dB down. 35 is midway.

    Known answer: noise that stops dead at 7200 Hz reads 7200 Hz
    within 0.1 % at 16, 22.05, 44.1, 48 and 96 kHz (7200.7 at 44.1,
    7200.3 at 48). Full-band noise reads Nyquist. A chain's rate
    shows as files.resample leaves it, 0.943 of the lower Nyquist: a
    pass through 16 kHz reads 7.54 kHz, through 24 kHz 11.31 kHz,
    through 32 kHz 15.08 kHz, and an mp3 at 64 kbit/s reads 16.3 kHz.
    WARN_BAND_HZ, 12 kHz, parts the 24 kHz chain from the rest.

    A lone tone does not move the edge. A line whistle at 15.7 kHz
    over a voice that stops at 4 kHz, or mains hum under a take
    high-passed at 300 Hz, is one narrow component with nothing
    around it, and counting it would call the first take full band
    and hide the second take's filter. So a run of occupied
    positions under half an octave wide (a tone alone fills a third)
    with an octave and a half or more of nothing on both sides is a
    spur: it is left out of both edges and reported by spur_hz().
    An octave and a half because a sound of odd harmonics only (a
    square wave, a stopped pipe) has its fundamental 1.25 octaves
    clear of its third, and a full series two thirds of an octave
    clear of its second: the partials of a voice, a string or a
    reed are never spurs. A tone closer to the band than that still
    counts as its edge (the whistle over a band that reaches 6 kHz
    does), and the run holding the loudest third-octave is never a
    spur, whatever stands around it.

    Register.
    - The reference is the single loudest third-octave, so ONE loud
      narrow component inside or next to the band moves every
      reading. Full-band noise falling 9 dB per octave reads
      20.8 kHz; with a 50 Hz tone at the level of the noise's own
      RMS beside it (11 dB over its loudest third-octave) it reads
      10.6 kHz, and at +6 dB 5.4 kHz. A reference that leaves the
      loudest band out reads those right and reads tonal sound
      wrong (a 1 kHz tone cut square: 57 to 2651 Hz for 854 to
      1123), which is the worse trade. Hum that loud is its own
      fault; look at highpass_corner_hz and the spectrum.
    - The edge is where content ENDS, not the corner of the filter
      that shaped it: a gentle filter's skirt is content for as long
      as it stays within drop_db. White noise through
      files.phone_channel's low-pass at 7200 Hz (four poles run both
      ways, 48 dB per octave) reads 10.3 kHz. drop_db=6 would read
      that as 6.8 kHz, and would read full-band noise falling 6 dB
      per octave as 1.7 kHz, which is why the default is not a small
      number: a small drop measures the tilt.
    - A dull source reads as a narrow band (noise falling 12 dB per
      octave reads 6.6 kHz), and a noisy take reads Nyquist, because
      its floor is within 35 dB.
    - A clip cut dead in the middle of a sound has a click at the
      cut, and a click is broadband content. One second of a 1 kHz
      tone cut square reads 854 to 1123 Hz, which is the width of
      that burst's own spectrum; with 20 ms fades it reads 970 to
      1030. A tenth of a second of noise to 7.2 kHz reads 8.2 kHz
      cut square and 7.2 kHz faded. Fade the ends (files.condition)
      to measure the sound and not the cut.

    Mono or (n, ch), the channels' power summed. NaN for silence and
    under 16 samples."""
    return _edges(x, sr, drop_db)[1]


def spur_hz(x, sr: int, drop_db: float = BAND_DROP_DB) -> float:
    """Frequency in Hz of the strongest lone tone standing outside
    the occupied band, NaN when there is none (and for silence).

    What bandwidth_hz and highpass_corner_hz leave out: one narrow
    component within drop_db of the loudest third-octave, under half
    an octave wide, with an octave and a half or more of nothing
    between it and any other content. Mains hum below a filtered
    take, a monitor's
    line whistle or a pilot tone above a narrow one. The frequency
    is the largest bin of the long-term spectrum inside the run (1.5
    Hz bins at 48 kHz from 0.7 s up).

    Known answer: a 15 734 Hz tone at -55 dBFS over noise that stops
    at 4 kHz reads 15 734 within 2 Hz, and the band still reads
    4.0 kHz; 50 Hz at -55 dBFS under noise from 300 Hz reads 50
    within 2 Hz. Register: the tone must clear the threshold (38 dB
    under the signal's RMS in the first case; at -60 dBFS it is not
    seen), and one closer than an octave and a half to the band is
    that band's edge, not a spur."""
    return _edges(x, sr, drop_db)[2]


def highpass_corner_hz(x, sr: int, drop_db: float = BAND_DROP_DB) -> float:
    """Where the occupied band begins, in Hz: the mirror of
    bandwidth_hz. The lowest f for which the third-octave just below
    f holds power within drop_db of the loudest third-octave.

    Named for what usually puts it there: a microphone's own
    roll-off, a wind filter, a phone's high-pass. Known answer: noise
    that starts dead at 120 Hz reads 120 Hz within 2 % from half a
    second up (119.6 at 48 kHz, 118.6 at 44.1).

    Register. As for bandwidth_hz, the reading is where content
    begins, not a filter's corner, and at this end every real filter
    is gentle: white noise through files.phone_channel's high-pass at
    120 Hz (two poles run both ways, 24 dB per octave) reads 83 Hz.
    Unfiltered white noise reads 4 to 14 Hz (sixteen clips of one
    and two seconds), which is the resolution: the analysis window
    is at most 0.7 s (1.5 Hz bins at 48 kHz, under a Hann window
    four bins wide), so a third-octave down there holds a bin or two
    and scatters. A shorter clip is read with the window it allows:
    a tenth of a second of the 120 Hz noise reads 106 Hz. An offset
    is removed first and does not count as content. A lone tone an
    octave and a half or more under the band (mains hum under a take
    high-passed at 300 Hz) is a spur and does not move the edge: see
    bandwidth_hz. NaN for silence."""
    return _edges(x, sr, drop_db)[0]


# ------------------------------------------------------------------ card

def _centroid(planes: np.ndarray, sr: int) -> float:
    """loam.ruler.centroid_hz at the clip's own rate; channels
    combined by their windowed power, which is the centroid of their
    summed power spectra."""
    from .. import ruler
    w = np.hanning(len(planes))
    num = den = 0.0
    for c in range(planes.shape[1]):
        power = float(np.sum((planes[:, c] * w) ** 2))
        if power > 0.0:
            num += power * ruler.centroid_hz(planes[:, c], sr=sr)
            den += power
    return num / den if den > 0.0 else float("nan")


def card(x, sr: int, mono_as: str = "dual") -> dict:
    """Everything worth knowing about a sound at intake, as one dict
    of plain numbers (no names, no paths: a card can be logged).

      sr, channels, secs   as given
      peak_db        largest sample, dBFS
      true_peak_db   largest value of the waveform between the
                     samples (loud.true_peak_db), dBTP
      lufs           integrated loudness (loud.integrated), LUFS; NaN
                     under 400 ms
      short_lufs     loudest 125 ms (loud.short_loud), LUFS
      crest_db       peak over RMS (loam.ruler.crest_db), dB
      centroid_hz    power-weighted spectral centroid
                     (loam.ruler.centroid_hz)
      bandwidth_hz, highpass_hz   the occupied band
      spur_hz        strongest lone tone outside it (spur_hz), NaN
                     when there is none
      floor_db       noise_floor_db, dBFS
      dc             dc_offset, signed linear amplitude
      clipped_runs   how many flat-topped runs
      clipped_samples   how many samples they cover

    Channels: (n,) or (n, ch); nothing is summed to mono. peak,
    true peak, dc, floor and clipped runs are the worst channel's;
    crest is the pooled peak over the pooled RMS; centroid, band and
    loudness pool the channels' power (loudness with BS.1770's
    weights, where mono_as says how a single channel is played: see
    loam.mic.loud). More than two channels have no loudness reading
    (NaN): the weights depend on a layout nobody stated.

    centroid_hz is read at the clip's own rate, over its whole band
    (0 to sr / 2), under one Hann window over the whole clip: the
    middle counts most."""
    from .. import ruler
    from . import loud
    sr = _rate(sr)
    planes = _planes(x)
    n, ch = planes.shape
    if n == 0:
        raise ValueError("nothing to measure: the clip is empty")
    peak = float(np.max(np.abs(planes)))
    nan = float("nan")
    lo, hi, spur = _edges(planes, sr, BAND_DROP_DB)
    runs = clipped_runs(planes, sr)
    two = planes[:, 0] if ch == 1 else planes
    return dict(
            sr=sr, channels=ch, secs=n / sr,
            peak_db=_db(peak),
            true_peak_db=max(loud.true_peak_db(planes[:, c], sr)
                for c in range(ch)),
            lufs=loud.integrated(two, sr, mono_as) if ch <= 2 else nan,
            short_lufs=(loud.short_loud(two, sr, mono_as=mono_as)
                if ch <= 2 else nan),
            crest_db=(float(ruler.crest_db(planes.reshape(-1)))
                if peak > 0.0 else nan),
            centroid_hz=_centroid(planes, sr),
            bandwidth_hz=hi, highpass_hz=lo, spur_hz=spur,
            floor_db=noise_floor_db(planes, sr),
            dc=dc_offset(planes),
            clipped_runs=len(runs),
            clipped_samples=int(runs[:, 1].sum()))


def _rms_db(c: dict) -> float:
    """RMS level of a card's clip in dBFS: peak less crest."""
    return c["peak_db"] - c["crest_db"]


def dc_limit_db(c: dict) -> float:
    """The offset, in dBFS, past which flags() calls a card's dc an
    offset: WARN_DC_DB, or higher where the clip is too short and
    too loud for a reading at WARN_DC_DB to mean anything.

    The Hann-weighted mean of offset-free white noise of n samples
    scatters with an RMS of the noise's level less 10 log10(n / 1.5)
    dB (dc_offset's register). The limit is never set closer than
    DC_SIGMAS_DB, 12 dB or four of those deviations, above that: one
    offset-free clip in 16 000 would cross it. A second of sound at
    -20 dBFS and 48 kHz keeps the plain -50; a tenth of a second
    moves to -43.1, where a fixed -50 calls 6 % of offset-free
    noise clips offset. A recording holds far less near 0 Hz than
    white noise does, so for real takes the limit errs towards
    silence, never towards a false alarm."""
    n = c["secs"] * c["sr"]
    rms = _rms_db(c)
    if not (n > 1.5 and np.isfinite(rms)):
        return WARN_DC_DB
    return max(WARN_DC_DB, rms - 10.0 * np.log10(n / 1.5) + DC_SIGMAS_DB)


def flags(c: dict, lossy: bool = False) -> list:
    """Read a card against the intake limits -> list of warnings,
    each one plain sentence; empty when nothing is wrong. None of
    them stops anything: they are what to know before working on the
    take.

      flat tops   any clipped run: the crests are gone for good
      peak        true peak above -1 dBTP: no room for a codec's
                  overshoot (the ceiling loud.limit holds to). By
                  more than 0.01 dB (WARN_PEAK_SLACK_DB): a file
                  levelled to that ceiling and written as PCM has
                  its true peak moved by the rounding, a few
                  ten-thousandths of a decibel at 16 bits, and is
                  not a take with no headroom
      band        occupied band ends under 12 kHz: between a chain
                  at 24 kHz (reads 11.31 kHz) and one at 32 kHz
                  (15.08 kHz)
      spur        a lone tone outside the occupied band (spur_hz):
                  hum under a filtered take, a whistle over a narrow
                  one. Not counted in the band
      floor       noise floor above -60 dBFS: levelling a quiet take
                  up by 15 dB puts such a floor at -45, where it is
                  heard between the words. The one limit here taken
                  from practice, not from measured cases. Only where
                  a pause was found: a "floor" within 20 dB
                  (FLOOR_NEAR_DB) of the loudest 125 ms is the sound
                  itself (a held tone, a bed, a tight one-shot, a
                  click in digital silence) and raises nothing, by
                  noise_floor_db's own rule. The price: a take whose
                  room really is within 20 dB of its speech is not
                  warned about either
      offset      dc beyond -50 dBFS: it costs headroom and clicks at
                  every cut. Between the readings of offset-free
                  controls (a second of white noise at -20 dBFS:
                  -65.1 dBFS RMS over 300 seeds, the largest -55.5;
                  a 41 Hz tone a tenth of a second long, -61.1) and
                  an offset of 1 % of full scale (-40 dBFS). For a
                  clip too short and loud for that to hold the limit
                  rises (dc_limit_db)
      lossy       the container says the take has already been
                  through a perceptual coder. This cannot be read
                  honestly from the samples (a coder's low-pass looks
                  like any other), so it is only ever the container's
                  word: a WAV made from an mp3 passes."""
    out = []
    if c["clipped_runs"]:
        out.append(f"flat tops: {c['clipped_runs']} clipped runs "
                f"({c['clipped_samples']} samples)")
    if c["true_peak_db"] > WARN_PEAK_DB + WARN_PEAK_SLACK_DB:
        out.append(f"peak: true peak {c['true_peak_db']:+.2f} dBTP is "
                f"above {WARN_PEAK_DB:g}")
    if c["bandwidth_hz"] < WARN_BAND_HZ:
        out.append(f"band: nothing above {c['bandwidth_hz']:.0f} Hz "
                f"(under {WARN_BAND_HZ:.0f})")
    if np.isfinite(c["spur_hz"]):
        out.append(f"spur: a lone tone at {c['spur_hz']:.0f} Hz outside "
                "the occupied band")
    # the level a pause is judged against: the loudest 125 ms, or the
    # RMS where there is no loudness reading (more than two channels)
    level = c["short_lufs"] if np.isfinite(c["short_lufs"]) else _rms_db(c)
    if c["floor_db"] > WARN_FLOOR_DB and not (
            c["floor_db"] > level - FLOOR_NEAR_DB):
        out.append(f"floor: quietest stretches at {c['floor_db']:.1f} "
                f"dBFS (above {WARN_FLOOR_DB:g})")
    limit = dc_limit_db(c)
    if _db(abs(c["dc"])) > limit:
        out.append(f"offset: dc at {_db(abs(c['dc'])):.1f} dBFS "
                f"(above {limit:.3g})")
    if lossy:
        out.append("lossy: the container holds a perceptual codec")
    return out


def info(path, mono_as: str = "dual") -> dict:
    """The intake check for a file: what its container says, card()
    of its samples, and flags() -> dict(codec, bits, lossy, frames,
    sha12, every card() entry, warnings).

    codec, bits and lossy come from files.probe (ffmpeg's codec
    names; bits is None where the container does not state a depth);
    sr, channels and frames are those of the decoded samples, read
    with files.read at the file's own rate with every channel kept.
    The channel policy is card()'s: nothing is summed to mono.
    sha12 names the take by its samples. Nothing in the result holds
    the path or the file's name.

    Needs the ffmpeg binary for anything that is not a PCM or float
    WAV, and raises MissingBackend without it."""
    meta = files.probe(path)
    x, sr = files.read(path)
    out = dict(codec=meta["codec"], bits=meta["bits"],
            lossy=bool(meta["lossy"]), frames=len(x), sha12=files.sha12(x))
    out.update(card(x, sr, mono_as))
    out["warnings"] = flags(out, lossy=out["lossy"])
    return out
