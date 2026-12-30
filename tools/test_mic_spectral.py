"""Ruler for the shared short-time transform and two repairs.

    python3 tools/test_mic_spectral.py
    python3 -m pytest -q tools/test_mic_spectral.py

Three things are held here, each with a known answer, a negative
control the ruler must fail, and an identity where it is a transform:

  - loam.spectral.stft / istft / frame_times, the plain rate-free
    transform. Identity: analysis then synthesis returns the sound, ends
    included. Known answers: a sine on a bin centre reads a * nfft / 4
    there, half that either side and nothing elsewhere; a click lands in
    the frame whose time is nearest; halving the spectrogram halves the
    sound. Negative controls: a Hann window with no overlap, a hop wider
    than the window, a different hop on the way back and a damaged frame
    must all fail the same identity ruler.
  - the short-input repair of freeze / stretch / cross_synth: a sound
    shorter than a frame is treated as that sound followed by silence,
    and framing of anything longer is unchanged to the bit. The framing
    the repair replaced is kept here as the control that raises.
  - loam.write_wav refusing what it used to write wrongly (mono, wrong
    channel count, NaN, inf) while valid stereo keeps its exact bytes.
    The writer it replaced is the control: given mono it produces a file
    of half the frames.

Workload: under 10 s of signal in all, nothing longer than 1 s; no
wall-clock claims. Files go to a tempfile directory only.
"""
import contextlib
import functools
import io
import os
import sys
import tempfile
import unittest
import wave
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from loam import SR, spectral, stereo, write_wav
from loam.spectral import frame_times, istft, stft

NFFT, HOP = 2048, 256           # the transform's defaults
RATE = 48000                    # only frame_times is told a rate

# Identity gate, dB of residual energy over signal energy. Measured:
# -304 to -322 dB across lengths 1..48000 and seven nfft/hop pairs; the
# failing controls sit at -23 dB (Hann, no overlap) and -3 dB (hop twice
# the window). The gate stands 50 dB above the worst true case, so a
# float32 slip (about -150 dB) is caught too.
IDENTITY_DB = -250.0

# Pairs that cover every sample: defaults, a hop that does not divide
# nfft, an odd nfft, half overlap, a quarter overlap, another window.
GOOD_PAIRS = (
    dict(nfft=2048, hop=256),
    dict(nfft=2048, hop=300),
    dict(nfft=1001, hop=250),
    dict(nfft=2048, hop=1024),
    dict(nfft=2048, hop=1536),
    dict(nfft=512, hop=128, window="hamming"),
    dict(nfft=256, hop=7, window=("kaiser", 14.0)),
)


@functools.lru_cache
def _noise(n, seed=0):
    x = np.random.default_rng(seed).standard_normal(n)
    x.setflags(write=False)
    return x


def _residual_db(x, y):
    """The identity ruler: energy of y - x over the energy of x, in dB.
    A wrong length is the worst possible residual, not an exception."""
    if y.shape != x.shape:
        return np.inf
    num = float(np.sum((y - x) ** 2))
    return 10.0 * np.log10(max(num, 1e-300) / float(np.sum(x ** 2)))


def _round_trip_db(x, **kw):
    return _residual_db(x, istft(stft(x, **kw), len(x), **kw))


def _quiet(fn, *args, **kw):
    """Call fn with its printing swallowed; return (result, text)."""
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        got = fn(*args, **kw)
    return got, out.getvalue()


def _raises(exc, fn, *args, **kw):
    """The message of the exc that fn raises, or None if it does not."""
    try:
        fn(*args, **kw)
    except exc as e:
        return str(e) or type(e).__name__
    return None


# ---- stft / istft: identity ----------------------------------------------

def test_identity_white_noise():
    x = _noise(RATE)                               # 1 s
    y = istft(stft(x), len(x))
    db = _residual_db(x, y)
    assert db < IDENTITY_DB, f"{db:.1f} dB"
    # the ends are part of the claim: frames are centred, nothing is lost
    head = float(np.abs(y[:64] - x[:64]).max())
    tail = float(np.abs(y[-64:] - x[-64:]).max())
    assert head < 1e-12 and tail < 1e-12, f"head {head:.2e} tail {tail:.2e}"


def test_identity_odd_lengths_and_pairs():
    worst = -np.inf
    for n in (1, 7, 255, 256, 257, 2047, 2048, 2049, 4999, 20001):
        worst = max(worst, _round_trip_db(_noise(n, seed=n)))
    # 20479 is one short of 20 hops of 1024: with a frame fewer (the
    # count 1 + n // hop) its last sample sits on the window's skirt and
    # the residual is -43 dB.
    for kw in GOOD_PAIRS:
        for n in (4999, 20001, 20479):
            db = _round_trip_db(_noise(n, seed=n), **kw)
            assert db < IDENTITY_DB, f"{kw} n={n}: {db:.1f} dB"
            worst = max(worst, db)
    assert worst < IDENTITY_DB, f"worst {worst:.1f} dB"


def test_shorter_than_nfft():
    for n in (1, 100, 1023, 2047):
        x = _noise(n, seed=n)
        spec = stft(x)
        want = (1 + -(-n // HOP), NFFT // 2 + 1)
        assert spec.shape == want, f"n={n}: {spec.shape} != {want}"
        db = _round_trip_db(x)
        assert db < IDENTITY_DB, f"n={n}: {db:.1f} dB"
    empty = stft(np.zeros(0))
    assert empty.shape == (1, NFFT // 2 + 1), f"{empty.shape}"
    assert istft(empty, 0).shape == (0,), f"{istft(empty, 0).shape}"


def test_frame_count_and_type():
    for n, hop in ((48000, 256), (48001, 256), (1000, 300), (300, 300)):
        spec = stft(_noise(n), hop=hop)
        assert len(spec) == 1 + -(-n // hop), f"n={n} hop={hop}: {len(spec)}"
        assert spec.dtype == np.complex128, f"{spec.dtype}"
    # integers and float32 come back as float64 sound
    y = istft(stft(np.arange(600, dtype=np.int16)), 600)
    assert y.dtype == np.float64, f"{y.dtype}"
    err = float(np.abs(y - np.arange(600)).max())
    assert err < 1e-9, f"{err:.2e}"


def test_own_window():
    x = _noise(9000)
    root = np.sqrt(0.5 - 0.5 * np.cos(2 * np.pi * np.arange(512) / 512))
    db = _round_trip_db(x, nfft=512, hop=128, window=root)
    assert db < IDENTITY_DB, f"sqrt-hann array: {db:.1f} dB"
    hann = 0.5 - 0.5 * np.cos(2 * np.pi * np.arange(NFFT) / NFFT)
    gap = float(np.abs(stft(x, window=hann) - stft(x)).max())
    assert gap < 1e-9, f"named hann is not the periodic hann: {gap:.2e}"


# ---- stft: known answers ---------------------------------------------------

def test_sine_on_a_bin_centre():
    # Gates of 1e-9 against measured 4e-15 (the bin), 1.5e-13 (its
    # neighbours) and 1.3e-13 (leak); the symmetric Hann, the near miss,
    # reads 4.9e-4, 2.4e-4 and 1.6e-4.
    k, a, n = 100, 0.5, 16384
    x = a * np.cos(2 * np.pi * k * np.arange(n) / NFFT + 0.3)
    spec = stft(x)
    centre = np.arange(len(spec)) * HOP
    inner = (centre >= NFFT // 2) & (centre + NFFT // 2 <= n)
    assert inner.sum() >= 40, f"{inner.sum()} whole frames"
    mag = np.abs(spec[inner])
    peak = a * NFFT / 4
    assert np.all(mag.argmax(axis=1) == k), f"{np.unique(mag.argmax(axis=1))}"
    off = float(np.abs(mag[:, k] / peak - 1).max())
    assert off < 1e-9, f"bin {k} off by {off:.2e} of {peak}"
    side = float(np.abs(mag[:, [k - 1, k + 1]] / (peak / 2) - 1).max())
    assert side < 1e-9, f"neighbours off by {side:.2e}"
    rest = np.delete(mag, [k - 1, k, k + 1], axis=1)
    leak = float(rest.max() / peak)
    assert leak < 1e-9, f"leak {leak:.2e} of the peak"


def test_click_lands_in_the_nearest_frame():
    n0 = 12345
    x = np.zeros(24000)
    x[n0] = 1.0
    energy = (np.abs(stft(x)) ** 2).sum(axis=1)
    t = frame_times(len(energy), HOP, RATE)
    miss = abs(float(t[int(energy.argmax())]) - n0 / RATE)
    assert miss <= HOP / 2 / RATE, f"{1e3 * miss:.3f} ms from the click"
    # frames whose window cannot reach the click hold nothing at all
    far = np.abs(t * RATE - n0) > NFFT // 2
    assert float(energy[far].max()) < 1e-20, f"{energy[far].max():.2e}"


def test_frame_times_takes_its_rate():
    t = frame_times(4, 256, 48000)
    assert np.array_equal(t, np.array([0, 256, 512, 768]) / 48000), f"{t}"
    t = frame_times(3, 100, 100.0)
    assert np.array_equal(t, [0.0, 1.0, 2.0]), f"{t}"
    assert frame_times(0, 256, 8000).shape == (0,)


def test_halved_spectrogram_is_halved_sound():
    x = _noise(20001)
    db = _residual_db(0.5 * x, istft(0.5 * stft(x), len(x)))
    assert db < IDENTITY_DB, f"{db:.1f} dB"


def _plain_istft(spec, length, nfft, hop):
    """Overlap-add one frame at a time: what istft's strips must equal."""
    win = 0.5 - 0.5 * np.cos(2 * np.pi * np.arange(nfft) / nfft)
    frames = np.fft.irfft(spec, nfft, axis=1) * win
    out = np.zeros((len(spec) - 1) * hop + nfft)
    norm = np.zeros(len(out))
    for i, frame in enumerate(frames):
        out[i * hop:i * hop + nfft] += frame
        norm[i * hop:i * hop + nfft] += win ** 2
    out /= np.maximum(norm, 1e-8 * norm.max())
    return out[nfft // 2:nfft // 2 + length]


def test_overlap_add_matches_the_plain_loop():
    # On spectrograms no sound produced, so the identity cannot carry it,
    # and with hops that divide nfft, do not, equal it and exceed it.
    rng = np.random.default_rng(7)
    for nfft, hop in ((2048, 256), (2048, 300), (1001, 250), (512, 512),
            (512, 700), (256, 1)):
        count, length = 40, 39 * hop
        spec = (rng.standard_normal((count, nfft // 2 + 1))
                + 1j * rng.standard_normal((count, nfft // 2 + 1)))
        got = istft(spec, length, nfft=nfft, hop=hop)
        want = _plain_istft(spec, length, nfft, hop)
        gap = float(np.abs(got - want).max() / np.abs(want).max())
        assert gap < 1e-12, f"nfft {nfft} hop {hop}: {gap:.2e}"


# ---- stft / istft: negative controls ---------------------------------------

def test_no_overlap_fails_identity():
    # A Hann window is zero where its frames meet: with hop == nfft the
    # samples at every joint were never analysed.
    db = _round_trip_db(_noise(20001), nfft=2048, hop=2048)
    assert -60.0 < db < 0.0, f"{db:.1f} dB"
    assert not db < IDENTITY_DB


def test_hop_wider_than_window_fails_identity():
    db = _round_trip_db(_noise(20001), nfft=2048, hop=4096)
    assert -10.0 < db < 0.0, f"{db:.1f} dB"       # half the sound is gone
    assert not db < IDENTITY_DB


def test_wrong_hop_on_the_way_back_fails_identity():
    x = _noise(20001)
    db = _residual_db(x, istft(stft(x, hop=256), len(x), hop=512))
    assert db > -10.0, f"{db:.1f} dB"
    db = _residual_db(x, istft(stft(x, window="hann"), len(x),
            window="hamming"))
    assert IDENTITY_DB + 100 < db, f"wrong window: {db:.1f} dB"


def test_damaged_frame_fails_identity():
    x = _noise(20001)
    spec = stft(x)
    spec[0] = 0.0                                   # the first frame
    y = istft(spec, len(x))
    assert not _residual_db(x, y) < IDENTITY_DB, f"{_residual_db(x, y):.1f}"
    # ... and only where that frame reached
    late = float(np.abs(y[NFFT:] - x[NFFT:]).max())
    early = float(np.abs(y[:HOP] - x[:HOP]).max())
    assert late < 1e-12 < 1e-3 < early, f"early {early:.2e} late {late:.2e}"


# ---- stft / istft: refusals ------------------------------------------------

def test_stereo_is_refused():
    for shape in ((1000, 2), (2, 1000), (10, 10, 2)):
        msg = _raises(ValueError, stft, np.zeros(shape))
        assert msg and "1-D" in msg and str(shape) in msg, f"{shape}: {msg}"


def test_bad_arguments_are_refused():
    spec = stft(_noise(4999))
    msg = _raises(ValueError, istft, spec[:, :-1], 4999)
    assert msg and "bins" in msg, f"{msg}"
    msg = _raises(ValueError, istft, spec[0], 4999)
    assert msg and "bins" in msg, f"{msg}"
    msg = _raises(ValueError, istft, spec[:0], 0)
    assert msg and "one frame" in msg, f"{msg}"
    msg = _raises(ValueError, istft, spec, 10 ** 6)
    assert msg and "length" in msg, f"{msg}"
    msg = _raises(ValueError, stft, _noise(4999), window=np.ones(100))
    assert msg and "window" in msg, f"{msg}"
    for kw in (dict(hop=0), dict(nfft=1)):
        assert _raises(ValueError, stft, _noise(4999), **kw), f"{kw}"


# ---- freeze / stretch / cross_synth on short input ------------------------

def _old_frames(x, nfft, hop):
    """The framing before the repair, kept as the control."""
    n = 1 + max(0, (len(x) - nfft)) // hop
    idx = np.arange(nfft)[None, :] + hop * np.arange(n)[:, None]
    return x[idx] * np.hanning(nfft)[None, :]


def test_frames_long_input_unchanged():
    for n in (4096, 4097, 5119, 5120, 20001):
        x = _noise(n, seed=n)
        new = spectral._frames(x, 4096, 1024)
        old = _old_frames(x, 4096, 1024)
        assert new.shape == old.shape and np.array_equal(new, old), f"n={n}"


def test_frames_pads_short_input():
    x = _noise(1000)
    fr = spectral._frames(x, 4096, 1024)
    assert fr.shape == (1, 4096), f"{fr.shape}"
    want = np.concatenate([x, np.zeros(3096)]) * np.hanning(4096)
    assert np.array_equal(fr[0], want)
    # the control: the old framing cannot take this input at all
    assert _raises(IndexError, _old_frames, x, 4096, 1024)


def test_short_input_renders():
    x = _noise(1000)
    runs = dict(
        stretch=lambda v: spectral.stretch(v, 2.0),
        stretch_one_frame=lambda v: spectral.stretch(
            np.concatenate([v, np.zeros(3500)]), 2.0),
        cross=lambda v: spectral.cross_synth(v, v[::-1].copy()),
        freeze=lambda v: spectral.freeze(v, 0.0, 0.2),
    )
    for name, fn in runs.items():
        y = fn(x)
        peak = float(np.abs(y).max())
        assert y.ndim == 1 and np.all(np.isfinite(y)), name
        assert abs(peak - 0.9) < 1e-9, f"{name}: peak {peak}"
    # nothing in, silence out (not NaN)
    y = spectral.stretch(np.zeros(0), 2.0)
    assert len(y) > 0 and not np.any(y), f"{np.abs(y).max()}"


def test_short_input_is_the_sound_then_silence():
    x = _noise(1000)
    long = np.concatenate([x, np.zeros(4096 + 1024 - len(x))])
    a, b = spectral.stretch(x, 2.0), spectral.stretch(long, 2.0)
    assert np.array_equal(a, b), "stretch"
    pad = long[:4096]
    a = spectral.cross_synth(x, x[::-1].copy())
    b = spectral.cross_synth(pad, np.concatenate([x[::-1], np.zeros(3096)]))
    assert np.array_equal(a, b), "cross_synth"
    a, b = spectral.freeze(x, 0.0, 0.2), spectral.freeze(pad, 0.0, 0.2)
    assert np.array_equal(a, b), "freeze"


# ---- write_wav --------------------------------------------------------------

def _old_write_wav(path, data):
    """The writer before the repair (its printing left out), the control."""
    pcm = (data * 32767).astype(np.int16)
    with wave.open(path, "wb") as w:
        w.setnchannels(2)
        w.setsampwidth(2)
        w.setframerate(SR)
        w.writeframes(pcm.tobytes())


def _read_back(path):
    with wave.open(path, "rb") as w:
        return (w.getnchannels(), w.getsampwidth(), w.getframerate(),
                w.getnframes(), w.readframes(w.getnframes()))


@functools.lru_cache
def _stereo_take():
    x = stereo(0.7 * _noise(SR // 2) / np.abs(_noise(SR // 2)).max(), 0.3)
    x[:4] = [[1.0, -1.0], [-1.0, 1.0], [0.0, 0.0], [0.5, -0.25]]
    x.setflags(write=False)
    return x


def test_write_wav_keeps_its_bytes():
    x = _stereo_take()
    with tempfile.TemporaryDirectory() as d:
        new, old = os.path.join(d, "new.wav"), os.path.join(d, "old.wav")
        _, text = _quiet(write_wav, new, x)
        _old_write_wav(old, x)
        ch, width, rate, frames, raw = _read_back(new)
        assert (ch, width, rate) == (2, 2, SR), f"{(ch, width, rate)}"
        assert frames == len(x), f"{frames} != {len(x)}"
        assert raw == (x * 32767).astype(np.int16).tobytes()
        with open(new, "rb") as f, open(old, "rb") as g:
            assert f.read() == g.read(), "file differs from the old writer's"
    want = (f"wrote {new}  {len(x) / SR:.1f}s  "
            f"peak={np.abs(x).max():.3f} "
            f"rms={np.sqrt(np.mean(x ** 2)):.3f}\n")
    assert text == want, f"{text!r}"


def test_write_wav_refuses_what_is_not_stereo():
    mono = np.array(_noise(1000)) * 0.1
    bad = dict(
        mono=mono, column=mono[:, None], three=np.zeros((1000, 3)),
        sideways=np.zeros((2, 1000)), cube=np.zeros((10, 2, 2)),
        empty=np.zeros((0, 2)), nested_list=[[0.0, 0.0]] * 10,
        complex=np.zeros((10, 2), dtype=complex), scalar=0.5,
    )
    with tempfile.TemporaryDirectory() as d:
        for name, data in bad.items():
            path = os.path.join(d, name + ".wav")
            msg = _raises(ValueError, write_wav, path, data)
            assert msg and "(n, 2)" in msg, f"{name}: {msg}"
            assert not os.path.exists(path), f"{name}: a file was left"


def test_write_wav_refuses_nan_and_inf():
    with tempfile.TemporaryDirectory() as d:
        for name, v in (("nan", np.nan), ("inf", np.inf), ("ninf", -np.inf)):
            x = np.array(_stereo_take())
            x[123, 1] = v
            path = os.path.join(d, name + ".wav")
            msg = _raises(ValueError, write_wav, path, x)
            assert msg and "non-finite" in msg and "1 " in msg, f"{msg}"
            assert not os.path.exists(path), f"{name}: a file was left"


def test_old_writer_halves_a_mono_take():
    # The fault the refusal is for, measured on the writer it replaced:
    # the frame-count ruler of test_write_wav_keeps_its_bytes fails it.
    mono = np.array(_noise(1000)) * 0.1
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "mono.wav")
        _old_write_wav(path, mono)
        frames = _read_back(path)[3]
    assert frames == len(mono) // 2, f"{frames}"
    assert not frames == len(mono)


# ---- runner ----------------------------------------------------------------

def _run():
    failed = skipped = 0
    tests = [(k, v) for k, v in globals().items()
            if k.startswith("test_") and callable(v)]
    for name, fn in tests:
        try:
            fn()
        except unittest.SkipTest as e:
            skipped += 1
            print(f"SKIP {name}: {e}")
        except Exception as e:      # an assert, or anything a test raised
            failed += 1
            print(f"FAIL {name}: {type(e).__name__} {e}")
        else:
            print(f"PASS {name}")
    print(f"{len(tests) - failed - skipped} ok, {skipped} skipped, "
            f"{failed} failed")
    return failed


if __name__ == "__main__":
    sys.exit(1 if _run() else 0)
