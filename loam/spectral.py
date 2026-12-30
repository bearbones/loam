"""Spectral surgery — the phase-vocoder family.

STFT the sound, operate on magnitudes and phases separately,
overlap-add back. Three classics, loam-shaped:

- freeze: grab ONE analysis frame's magnitude spectrum and
  resynthesize it forever. Each synthesis frame gets the bin's
  natural phase advance plus a little jitter — the sound holds
  still but stays alive (pure phase advance alone is a buzzy
  organ; pure random phase is noise; the blend is the trick).
  Output loops seamlessly: frames are overlap-added with wrap.
- stretch: the standard phase vocoder (Flanagan/Dolson). Phase
  differences between input frames are unwrapped to true bin
  frequencies, then re-accumulated at the output hop — time moves
  slower, pitch stays put.
- cross_synth: A's magnitudes on B's phases per frame. Give a
  choir the phases of a drum loop and the room learns to talk.

Frames: 4096/1024 hann (loam is not real-time; bigger frames,
better bass).

Under the three sits the plain transform, for anything that wants
to look at or edit a spectrogram itself: stft / istft / frame_times.
They take no sample rate (frame_times is handed one), so they serve
sound at any rate. Frames are CENTRED: frame k looks at the sound
around sample k * hop, with zeros beyond both ends, and there is
always a frame at or past the last sample. The inverse overlap-adds
the windowed frames and divides by the summed squared window, so
stft -> istft returns the sound it was given, first and last
samples included, for any window and hop that leave no sample
uncovered. A hop wider than the window's support leaves gaps and
the identity fails there: the test keeps that as its negative
control.
"""

import numpy as np
from scipy.signal import get_window

from . import SR

_NFFT = 4096
_HOP = 1024


def _window(window, nfft: int) -> np.ndarray:
    """A name scipy knows ("hann", "hamming", ("kaiser", 14.0)...)
    in its periodic, DFT-even form, or nfft weights of your own."""
    if isinstance(window, (str, tuple)):
        return get_window(window, nfft, fftbins=True)
    w = np.asarray(window, dtype=float)
    if w.shape != (nfft,):
        raise ValueError(
                f"window has shape {w.shape}, wanted ({nfft},) "
                "weights to match nfft")
    return w


def stft(x: np.ndarray, nfft: int = 2048, hop: int = 256,
        window="hann") -> np.ndarray:
    """Short-time Fourier transform of one channel: complex
    (frames, nfft // 2 + 1), frame k centred on sample k * hop.

    nfft and hop are in samples. The defaults (2048 / 256, 7/8
    overlap) are the ones the spectral prototypes settled on: fine
    enough in time to edit a spectrogram without the hop showing,
    and the squared Hann windows sum to a constant. The Hann is the
    periodic one, so a sine on a bin centre of amplitude a reads
    a * nfft / 4 in that bin, half that either side and nothing
    elsewhere.

    There are 1 + ceil(len(x) / hop) frames: the sound is padded
    with nfft // 2 zeros in front and enough behind that the last
    frame sits at or past the final sample, so the ends are covered
    as well as the middle. A sound shorter than nfft is simply
    mostly padding. Stereo raises: transform one channel at a time.
    """
    x = np.asarray(x, dtype=float)
    if x.ndim != 1:
        raise ValueError(
                f"stft takes one channel (1-D), got shape {x.shape}: "
                "pass x[:, 0], or mix down first")
    if nfft < 2 or hop < 1:
        raise ValueError(f"nfft {nfft} and hop {hop} must be >= 2, 1")
    win = _window(window, nfft)
    count = 1 + -(-len(x) // hop)
    buf = np.zeros((count - 1) * hop + nfft)
    buf[nfft // 2:nfft // 2 + len(x)] = x
    frames = np.lib.stride_tricks.sliding_window_view(buf, nfft)[::hop]
    return np.fft.rfft(frames * win, axis=1)


def istft(spec: np.ndarray, length: int, nfft: int = 2048,
        hop: int = 256, window="hann") -> np.ndarray:
    """Inverse of stft: `length` samples from complex (frames,
    nfft // 2 + 1). Pass the nfft, hop and window the analysis used.

    Each frame is windowed again and overlap-added; the sum is
    divided by the summed squared window, which is what makes an
    untouched spectrogram come back exactly rather than merely
    nearly (no constant-overlap condition is needed, only that
    every sample is covered). Where the summed squared window falls
    under 1e-8 of its peak (a hop wider than the window) the
    division is capped and the output is wrong there by design:
    nothing was analysed, so nothing is invented.
    """
    spec = np.asarray(spec, dtype=complex)
    if spec.ndim != 2 or spec.shape[1] != nfft // 2 + 1 \
            or len(spec) == 0:
        raise ValueError(
                f"istft takes (frames, {nfft // 2 + 1}) bins for nfft "
                f"{nfft}, at least one frame, got shape {spec.shape}")
    if hop < 1:
        raise ValueError(f"hop {hop} must be >= 1")
    count = len(spec)
    pad = nfft // 2
    if length < 0 or length > (count - 1) * hop + nfft - pad:
        raise ValueError(
                f"length {length} is outside what {count} frames "
                f"at hop {hop} cover")
    win = _window(window, nfft)
    frames = np.fft.irfft(spec, nfft, axis=1) * win
    # Overlap-add without a loop over frames: cut every frame into
    # hop-long strips; strip r of frame k lands on row k + r of the
    # output seen as rows of hop samples, so each strip index is one
    # whole-array add (nfft / hop of them, 8 by default).
    strips = -(-nfft // hop)
    out = np.zeros((count + strips, hop))
    norm = np.zeros((count + strips, hop))
    win2 = win * win
    for r in range(strips):
        a = r * hop
        m = min(hop, nfft - a)
        out[r:r + count, :m] += frames[:, a:a + m]
        norm[r:r + count, :m] += win2[a:a + m]
    out, norm = out.reshape(-1), norm.reshape(-1)
    out /= np.maximum(norm, 1e-8 * norm.max())
    return out[pad:pad + length]


def frame_times(count: int, hop: int, sr: float) -> np.ndarray:
    """Seconds at the centre of each of stft's first `count` frames
    (frame k sits on sample k * hop), for sound at sr Hz."""
    return np.arange(count) * hop / sr


def _frames(x: np.ndarray, nfft: int, hop: int) -> np.ndarray:
    if len(x) < nfft:           # a short sound is one padded frame
        x = np.concatenate([x, np.zeros(nfft - len(x))])
    n = 1 + max(0, (len(x) - nfft)) // hop
    idx = np.arange(nfft)[None, :] + hop * np.arange(n)[:, None]
    return x[idx] * np.hanning(nfft)[None, :]


def freeze(x: np.ndarray, at_s: float, out_s: float,
        jitter: float = 0.35, nfft: int = _NFFT, hop: int = _HOP,
        seed: int = 0) -> np.ndarray:
    """Hold the spectrum at at_s for out_s seconds, as a seamless
    loop. jitter 0..1 blends organ-steady (0) to airy (1)."""
    if x.ndim == 2:
        x = x.mean(axis=1)
    if len(x) < nfft:           # hold what there is, zero-padded
        x = np.concatenate([x, np.zeros(nfft - len(x))])
    i0 = min(int(at_s * SR), max(len(x) - nfft, 0))
    mag = np.abs(np.fft.rfft(x[i0:i0 + nfft] * np.hanning(nfft)))
    n_out = int(out_s * SR)
    out = np.zeros(n_out)
    rng = np.random.default_rng(seed)
    omega = 2.0 * np.pi * np.arange(len(mag)) * hop / nfft
    phase = rng.uniform(0, 2 * np.pi, len(mag))
    win = np.hanning(nfft)
    for k in range(int(np.ceil(n_out / hop))):
        phase = phase + omega \
            + rng.uniform(-np.pi, np.pi, len(mag)) * jitter
        frame = np.fft.irfft(mag * np.exp(1j * phase), nfft) * win
        idx = (k * hop + np.arange(nfft)) % n_out
        np.add.at(out, idx, frame)
    return out / (np.max(np.abs(out)) + 1e-12) * 0.9


def stretch(x: np.ndarray, factor: float, nfft: int = _NFFT,
        hop: int = _HOP) -> np.ndarray:
    """Phase-vocoder time stretch (factor 2 = twice as long)."""
    if x.ndim == 2:
        x = x.mean(axis=1)
    if len(x) < nfft + hop:     # a phase advance takes two frames
        x = np.concatenate([x, np.zeros(nfft + hop - len(x))])
    fr = _frames(x, nfft, hop)
    spec = np.fft.rfft(fr, axis=1)
    mag, ph = np.abs(spec), np.angle(spec)
    omega = 2.0 * np.pi * np.arange(spec.shape[1]) * hop / nfft
    dph = ph[1:] - ph[:-1] - omega[None, :]
    dph = dph - 2.0 * np.pi * np.round(dph / (2.0 * np.pi))
    true_w = omega[None, :] + dph                    # rad per hop
    n_in = len(fr)
    n_syn = max(int(round((n_in - 1) * factor)), 1)
    out = np.zeros(n_syn * hop + nfft)
    phase = ph[0].copy()
    win = np.hanning(nfft)
    for k in range(n_syn):
        pos = k / factor
        i = min(int(pos), n_in - 2)
        frac = pos - i
        m = mag[i] * (1 - frac) + mag[i + 1] * frac
        phase = phase + true_w[min(i, len(true_w) - 1)]
        out[k * hop: k * hop + nfft] += np.fft.irfft(
                m * np.exp(1j * phase), nfft) * win
    return out / (np.max(np.abs(out)) + 1e-12) * 0.9


def cross_synth(mag_src: np.ndarray, ph_src: np.ndarray,
        nfft: int = _NFFT, hop: int = _HOP,
        whiten: float = 0.5, punch: float = 0.0) -> np.ndarray:
    """A's magnitudes, B's phases (and B's transient grid). whiten
    blends in B's per-band envelope; punch (0..~2) additionally
    gates each frame by B's broadband energy — the vocoder's
    envelope follower, needed because ~90ms analysis windows smear
    transients that phases alone can't restore."""
    if mag_src.ndim == 2:
        mag_src = mag_src.mean(axis=1)
    if ph_src.ndim == 2:
        ph_src = ph_src.mean(axis=1)
    n = min(len(mag_src), len(ph_src))
    fa = np.fft.rfft(_frames(mag_src[:n], nfft, hop), axis=1)
    fb = np.fft.rfft(_frames(ph_src[:n], nfft, hop), axis=1)
    k = min(len(fa), len(fb))
    mag = np.abs(fa[:k])
    if whiten > 0.0:
        env = np.maximum(np.abs(fb[:k]), 1e-9)
        mag = mag * env ** whiten
    spec = mag * np.exp(1j * np.angle(fb[:k]))
    frames = np.fft.irfft(spec, nfft, axis=1) * np.hanning(nfft)[None, :]
    if punch > 0.0:
        eng = np.sqrt((np.abs(fb[:k]) ** 2).sum(axis=1))
        eng = (eng / (eng.max() + 1e-12)) ** punch
        frames *= eng[:, None]
    out = np.zeros(k * hop + nfft)
    for i in range(k):
        out[i * hop: i * hop + nfft] += frames[i]
    return out / (np.max(np.abs(out)) + 1e-12) * 0.9
