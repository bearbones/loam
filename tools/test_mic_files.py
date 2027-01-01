"""loam.mic.files keeps its promises. python3 tools/test_mic_files.py

Every capability has three controls: a known answer, a negative
control the ruler must fail (scipy's default resampling filter, a
linear-interpolating read head, an undithered write, a tagged file),
and an identity control where the function is a transform. Signals
are synthetic and at most two seconds long. Tests that need the
ffmpeg binary skip with the reason when it is absent; nothing is
written outside a temporary directory.
"""
import contextlib
import errno
import getpass
import hashlib
import os
import re
import shutil
import socket
import struct
import subprocess
import sys
import tempfile
import traceback
import unittest
import wave
from fractions import Fraction
from functools import lru_cache
from pathlib import Path

import numpy as np
from scipy.signal import butter, firwin, hilbert, resample_poly, sosfiltfilt

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from loam.mic import MissingBackend, files, loud

MARK = "QZXJ_marker_take_7731"      # stands in for a private file name
GUID_TAIL = bytes.fromhex("000000001000800000aa00389b71")
CLEAN = ("-map_metadata", "-1", "-fflags", "+bitexact")


# ------------------------------------------------------------- fixtures

@lru_cache(maxsize=32)
def _noise(sr: int = 48000, secs: float = 2.0, seed: int = 0):
    x = 0.1 * np.random.default_rng(seed).standard_normal(int(sr * secs))
    x.setflags(write=False)
    return x


@lru_cache(maxsize=32)
def _tone(hz: float, sr: int = 48000, secs: float = 1.0, amp: float = 0.5):
    x = amp * np.sin(2 * np.pi * hz * np.arange(int(sr * secs)) / sr)
    x.setflags(write=False)
    return x


@lru_cache(maxsize=32)
def _tone_noise(sr: int = 44100, secs: float = 1.5, seed: int = 1):
    """A tone a codec keeps and noise it has to work for."""
    x = _tone(440.0, sr, secs, 0.3) + 0.5 * _noise(sr, secs, seed)
    x.setflags(write=False)
    return x


def _ffmpeg(*encoders) -> str:
    """The ffmpeg binary, with the encoders a test uses, or a skip."""
    try:
        for name in encoders:
            files.need("ffmpeg", name)
        return files.need("ffmpeg")
    except MissingBackend as e:
        raise unittest.SkipTest(str(e)) from e


@contextlib.contextmanager
def _empty_path():
    """A machine without ffmpeg: nothing on PATH."""
    old = os.environ.get("PATH")
    os.environ["PATH"] = ""
    try:
        yield
    finally:
        if old is None:
            del os.environ["PATH"]
        else:
            os.environ["PATH"] = old


@contextlib.contextmanager
def _no_ffprobe():
    """A machine with ffmpeg but no ffprobe beside it."""
    real = shutil.which

    def which(name, *a, **kw):
        return None if name == "ffprobe" else real(name, *a, **kw)

    shutil.which = which
    try:
        yield
    finally:
        shutil.which = real


@contextlib.contextmanager
def _tree(root: Path):
    """Point the path guard at a stand-in work tree."""
    old = files.ROOT
    files.ROOT = root
    try:
        yield
    finally:
        files.ROOT = old


# --------------------------------------------------------------- rulers

def _tone_db(y, sr, hz) -> tuple:
    """Least-squares sine at hz: (level in dB re amplitude 1, residual
    in dB re that sine). No window, so no scalloping."""
    t = np.arange(len(y)) / sr
    a = np.stack([np.sin(2 * np.pi * hz * t), np.cos(2 * np.pi * hz * t)], 1)
    c = np.linalg.lstsq(a, y, rcond=None)[0]
    amp = float(np.hypot(*c))
    res = float(np.mean((y - a @ c) ** 2))
    return (20 * np.log10(amp + 1e-300),
            10 * np.log10(res / (0.5 * amp * amp + 1e-300) + 1e-300))


def _rms_db(y) -> float:
    return float(10 * np.log10(np.mean(np.square(y)) + 1e-300))


def _band_db(x, sr, lo, hi) -> float:
    """Power between lo and hi Hz under a Kaiser(30) window, whose
    sidelobes sit below -200 dB: out-of-band energy cannot leak in."""
    w = np.kaiser(len(x), 30.0)
    p = np.abs(np.fft.rfft(x * w)) ** 2
    f = np.fft.rfftfreq(len(x), 1.0 / sr)
    return float(10 * np.log10(np.sum(p[(f >= lo) & (f < hi)]) + 1e-300))


def _corr(a, b) -> float:
    k = min(len(a), len(b))
    a, b = a[:k], b[:k]
    return float(np.dot(a, b) / np.sqrt(np.dot(a, a) * np.dot(b, b)))


def _fir_spec(h, m) -> tuple:
    """(worst passband deviation in dB up to 0.45 of the lower rate,
    highest stopband level in dB from the lower Nyquist up) of a
    filter running at m times the lower rate."""
    n = 1 << 22
    d = 20 * np.log10(np.maximum(np.abs(np.fft.rfft(h, n)), 1e-300))
    f = np.arange(len(d)) / (n / 2) * m      # in lower Nyquists
    return float(np.max(np.abs(d[f <= 0.9]))), float(np.max(d[f >= 1.0]))


def _inst_hz(y, sr, at: float, width: int = 2400) -> float:
    """Mean instantaneous frequency around a fraction of the clip."""
    ph = np.unwrap(np.angle(hilbert(y)))
    i = int(at * len(y))
    return float((ph[i + width] - ph[i - width]) * sr / (4 * np.pi * width))


def _leaks(blob: bytes) -> list:
    """Which private strings a byte stream holds."""
    needles = {"marker": MARK, "home": str(Path.home()),
            "user": getpass.getuser(), "host": socket.gethostname()}
    return [k for k, v in needles.items()
            if len(v) >= 3 and v.encode() in blob]


def _mp3_tags(blob: bytes) -> list:
    tags = []
    if blob[:3] == b"ID3":
        tags.append("ID3v2")
    if blob[-128:-125] == b"TAG":
        tags.append("ID3v1")
    if b"APETAGEX" in blob:
        tags.append("APE")
    return tags


def _vorbis_comments(blob: bytes) -> tuple:
    """(vendor, [comments]) from the comment header of an Ogg Vorbis
    stream."""
    i = blob.index(b"\x03vorbis") + 7
    n = struct.unpack_from("<I", blob, i)[0]
    vendor = blob[i + 4:i + 4 + n].decode()
    i += 4 + n
    count = struct.unpack_from("<I", blob, i)[0]
    i += 4
    out = []
    for _ in range(count):
        n = struct.unpack_from("<I", blob, i)[0]
        out.append(blob[i + 4:i + 4 + n].decode())
        i += 4 + n
    return vendor, out


# ------------------------------------------------------ hand-built RIFF

def _chunk(cid: bytes, body: bytes, size=None) -> bytes:
    n = len(body) if size is None else size
    return cid + struct.pack("<I", n) + body + b"\x00" * (len(body) & 1)


def _fmt(tag, ch, sr, bits, width=None) -> bytes:
    width = width or bits // 8
    return struct.pack("<HHIIHH", tag, ch, sr, sr * ch * width, ch * width,
            bits)


def _fmt_ext(sub, ch, sr, bits, width=None, tail=GUID_TAIL) -> bytes:
    return (_fmt(0xFFFE, ch, sr, bits, width)
            + struct.pack("<HHIH", 22, bits, 0, sub) + tail)


def _riff(fmt, body, pre=b"", post=b"", data_size=None) -> bytes:
    chunks = (pre + _chunk(b"fmt ", fmt) + _chunk(b"data", body, data_size)
            + post)
    return b"RIFF" + struct.pack("<I", 4 + len(chunks)) + b"WAVE" + chunks


def _rifx(tag, ch, sr, bits, body: bytes) -> bytes:
    """The big-endian form: every header field and every sample with
    its bytes the other way round."""
    width = bits // 8
    fmt = struct.pack(">HHIIHH", tag, ch, sr, sr * ch * width, ch * width,
            bits)
    chunks = (b"fmt " + struct.pack(">I", len(fmt)) + fmt + b"data"
            + struct.pack(">I", len(body)) + body + b"\x00" * (len(body) & 1))
    return b"RIFX" + struct.pack(">I", 4 + len(chunks)) + b"WAVE" + chunks


def _i24(vals) -> bytes:
    return b"".join(struct.pack("<i", v)[:3] for v in vals)


def _read_bytes(blob: bytes, name: str = "a.wav"):
    """Read hand-built bytes with nothing on PATH: whatever comes back
    was parsed here, not handed to ffmpeg."""
    with tempfile.TemporaryDirectory() as d, _empty_path():
        p = Path(d) / name
        p.write_bytes(blob)
        return files.read(p)


# ------------------------------------------------------------ WAV: read

def test_read_pcm_known_values():
    ints16 = [0, 1, -1, 16384, -32768, 32767]
    x, sr = _read_bytes(_riff(_fmt(1, 1, 8000, 16),
            struct.pack("<6h", *ints16)))
    assert sr == 8000 and x.ndim == 1, f"{sr} {x.shape}"
    assert np.array_equal(x, np.array(ints16) / 32768.0), f"{x}"

    x, _ = _read_bytes(_riff(_fmt(1, 1, 8000, 8), bytes([0, 64, 128, 192,
            255])))
    assert np.array_equal(x, [-1.0, -0.5, 0.0, 0.5, 127 / 128]), f"{x}"

    ints24 = [0, 1, -1, 4194304, -8388608, 8388607]
    x, _ = _read_bytes(_riff(_fmt(1, 1, 8000, 24), _i24(ints24)))
    assert np.array_equal(x, np.array(ints24) / 8388608.0), f"{x}"

    ints32 = [0, 1, -1, 1 << 30, -(1 << 31), (1 << 31) - 1]
    x, _ = _read_bytes(_riff(_fmt(1, 1, 8000, 32),
            struct.pack("<6i", *ints32)))
    assert np.array_equal(x, np.array(ints32) / 2147483648.0), f"{x}"


def test_read_float_known_values():
    vals = [0.0, 0.25, -0.5, 1.5]
    for width, code in ((4, "f"), (8, "d")):
        x, _ = _read_bytes(_riff(_fmt(3, 1, 22050, 8 * width),
                struct.pack(f"<4{code}", *vals)))
        assert np.array_equal(x, vals), f"float{8 * width}: {x}"
        assert x.dtype == np.float64, f"{x.dtype}"


def test_read_extensible_and_channels():
    # 24-bit PCM in three channels behind the extensible tag
    ints = [1, -2, 3, 4194304, -4194304, 0]
    x, sr = _read_bytes(_riff(_fmt_ext(1, 3, 48000, 24), _i24(ints)))
    assert x.shape == (2, 3) and sr == 48000, f"{x.shape} {sr}"
    assert np.array_equal(x, np.array(ints).reshape(2, 3) / 8388608.0), f"{x}"
    # float behind the extensible tag
    x, _ = _read_bytes(_riff(_fmt_ext(3, 2, 48000, 32),
            struct.pack("<4f", 0.5, -0.5, 0.25, -0.25)))
    assert np.array_equal(x, [[0.5, -0.5], [0.25, -0.25]]), f"{x}"
    # 24 valid bits left-justified in a 32-bit container
    x, _ = _read_bytes(_riff(_fmt_ext(1, 1, 48000, 24, width=4),
            struct.pack("<2i", 1 << 30, -(1 << 30))))
    assert np.array_equal(x, [0.5, -0.5]), f"{x}"


def test_read_survives_odd_and_unknown_chunks():
    ints = [100, -200, 300]
    body = struct.pack("<3h", *ints)
    want = np.array(ints) / 32768.0
    # an odd-sized chunk carries one pad byte the size does not count;
    # a reader that forgets it lands one byte off and finds no fmt
    pre = _chunk(b"junk", b"abc") + _chunk(b"LIST", b"INFOINAM" + b"\x05"
            + b"\x00" * 3 + b"take\x00")
    post = _chunk(b"cue ", b"\x00" * 4) + _chunk(b"zzzz", b"x")
    x, _ = _read_bytes(_riff(_fmt(1, 1, 8000, 16), body, pre=pre, post=post))
    assert np.array_equal(x, want), f"{x}"
    # an odd-length data chunk (8-bit, three samples) before a chunk
    x, _ = _read_bytes(_riff(_fmt(1, 1, 8000, 8), bytes([0, 128, 255]),
            post=post))
    assert len(x) == 3, f"{len(x)}"


def test_read_streamed_sizes():
    ints = [7, -7, 9, -9]
    body = struct.pack("<4h", *ints)
    want = np.array(ints) / 32768.0
    for size in (0, 0xFFFFFFFF, len(body) + 1000):
        blob = _riff(_fmt(1, 2, 8000, 16), body, data_size=size)
        blob = blob[:4] + struct.pack("<I", 0xFFFFFFFF) + blob[8:]
        x, _ = _read_bytes(blob)
        assert x.shape == (2, 2), f"size {size:#x}: {x.shape}"
        assert np.array_equal(x.reshape(-1), want), f"size {size:#x}: {x}"
    # a torn last frame is dropped, not misread
    x, _ = _read_bytes(_riff(_fmt(1, 2, 8000, 16), body + b"\x01",
            data_size=0))
    assert x.shape == (2, 2), f"{x.shape}"


def test_read_an_empty_data_chunk_is_empty():
    """Size 0 means 'to the end' for a streamed file, but tags after
    a data chunk that really is empty are not audio."""
    tags = _chunk(b"LIST", b"INFO" + _chunk(b"INAM", b"take one\x00"))
    tags += _chunk(b"bext", b"\x7f" * 13)       # odd: carries a pad byte
    blob = _riff(_fmt(1, 1, 8000, 16), b"", post=tags)
    x, sr = _read_bytes(blob)
    assert x.shape == (0,) and sr == 8000, f"{x.shape}: {x[:4]}"
    with tempfile.TemporaryDirectory() as d:
        p = Path(d) / "e.wav"
        p.write_bytes(blob)
        assert files.probe(p)["frames"] == 0, f"{files.probe(p)}"
    # the last pad byte is often left off: still a run of chunks
    x, _ = _read_bytes(blob[:-1])
    assert len(x) == 0, f"{len(x)}"
    # negative control: the same size 0 over bytes that are NOT a run
    # of chunks is a streamed file, read to the end
    body = struct.pack("<4h", 7, -7, 9, -9)
    x, _ = _read_bytes(_riff(_fmt(1, 1, 8000, 16), body, data_size=0))
    assert np.array_equal(x * 32768.0, [7, -7, 9, -9]), f"{x}"
    # ... and a run of chunks that stops short of the end is not one
    torn = _riff(_fmt(1, 1, 8000, 16), b"", post=tags) + b"\x01\x02\x03"
    x, _ = _read_bytes(torn)
    assert len(x) > 0, "a torn tail was taken for a chunk"


def test_read_big_endian_rifx():
    """RIFX is WAVE with every field big-endian. ffmpeg takes it for
    little-endian and returns the bytes unswapped, so it is decoded
    here or refused, never passed on."""
    ints16 = [0, 1, -1, 16384, -32768, 32767]
    x, sr = _read_bytes(_rifx(1, 2, 8000, 16, struct.pack(">6h", *ints16)))
    assert sr == 8000 and x.shape == (3, 2), f"{sr} {x.shape}"
    assert np.array_equal(x.reshape(-1), np.array(ints16) / 32768.0), f"{x}"
    # negative control: the same samples read as if little-endian are
    # full-scale garbage, which is what the ffmpeg path returned
    wrong = np.frombuffer(struct.pack(">6h", *ints16), "<i2") / 32768.0
    assert np.max(np.abs(wrong - np.array(ints16) / 32768.0)) > 0.4, f"{wrong}"
    ints24 = [0, 1, -1, 4194304, -8388608, 8388607]
    body = b"".join(struct.pack(">i", v)[1:] for v in ints24)
    x, _ = _read_bytes(_rifx(1, 1, 8000, 24, body))
    assert np.array_equal(x, np.array(ints24) / 8388608.0), f"{x}"
    ints32 = [0, 1, -1, 1 << 30, -(1 << 31), (1 << 31) - 1]
    x, _ = _read_bytes(_rifx(1, 1, 8000, 32, struct.pack(">6i", *ints32)))
    assert np.array_equal(x, np.array(ints32) / 2147483648.0), f"{x}"
    x, _ = _read_bytes(_rifx(1, 1, 8000, 8, bytes([0, 64, 128, 255])))
    assert np.array_equal(x, [-1.0, -0.5, 0.0, 127 / 128]), f"{x}"
    vals = [0.0, 0.25, -0.5, 1.5]
    for width, code in ((4, "f"), (8, "d")):
        x, _ = _read_bytes(_rifx(3, 1, 22050, 8 * width,
                struct.pack(f">4{code}", *vals)))
        assert np.array_equal(x, vals), f"float{8 * width}: {x}"
    with tempfile.TemporaryDirectory() as d:
        p = Path(d) / "be.wav"
        p.write_bytes(_rifx(1, 2, 8000, 16, struct.pack(">6h", *ints16)))
        got = files.probe(p)
        assert got["codec"] == "pcm_s16be" and got["frames"] == 3, f"{got}"
        assert got["bits"] == 16 and not got["lossy"], f"{got}"
        # a big-endian file holding a codec is refused by name, with or
        # without ffmpeg on PATH: it must not reach ffmpeg at all
        p.write_bytes(_rifx(7, 1, 8000, 8, b"\xff" * 80))
        for call in (files.read, files.probe):
            try:
                call(p)
            except MissingBackend as e:
                raise AssertionError("RIFX was sent to ffmpeg") from e
            except ValueError as e:
                assert "RIFX" in str(e), f"{e}"
            else:
                raise AssertionError("a RIFX codec file was read")


def test_read_takes_the_width_from_the_bits():
    """A writer that stores a wrong nBlockAlign (bytes per sample, not
    per frame, is a known one) has still written 16-bit samples."""
    ints = np.arange(-8, 8, dtype="<i2").reshape(8, 2) * 1000
    want = ints / 32768.0
    for align in (4, 2, 8, 0, 3):
        fmt = struct.pack("<HHIIHH", 1, 2, 8000, 32000, align, 16)
        blob = _riff(fmt, ints.tobytes())
        x, _ = _read_bytes(blob)
        assert x.shape == (8, 2) and np.array_equal(x, want), \
            f"nBlockAlign {align}: {x.shape}"
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "a.wav"
            p.write_bytes(blob)
            got = files.probe(p)
        assert (got["codec"], got["frames"]) == ("pcm_s16le", 8), f"{got}"
    # negative control: the same bytes decoded at the width each wrong
    # block align states (align / channels: 1 byte, 4 bytes), by the
    # reader's own decoder, are not the samples that were written. So
    # the known answer above is one a reader that believed nBlockAlign
    # would fail
    for align in (2, 8):
        blob = _riff(struct.pack("<HHIIHH", 1, 2, 8000, 32000, align, 16),
                ints.tobytes())
        end, tag, ch, _, width, _, off, size = files._wav_parse(blob)
        assert (width, ch) == (2, 2), f"nBlockAlign {align}: width {width}"
        wrong = files._wav_samples(blob, end, tag, ch, align // ch, off, size)
        assert wrong.shape != want.shape or not np.array_equal(wrong, want), \
            f"nBlockAlign {align}: the control decodes the same"
        assert wrong.shape == (32 // align, 2), f"{align}: {wrong.shape}"
    # where the block align does mean something it is still believed:
    # an extensible container wider than its valid bits
    x, _ = _read_bytes(_riff(_fmt_ext(1, 1, 48000, 24, width=4),
            struct.pack("<2i", 1 << 30, -(1 << 30))))
    assert np.array_equal(x, [0.5, -0.5]), f"{x}"


def test_read_refuses_broken_wave():
    for blob in (b"RIFF\x04\x00\x00\x00WAVE",
            _riff(_fmt(1, 1, 8000, 16), b"")[:36]):
        try:
            _read_bytes(blob)
        except ValueError:
            continue
        raise AssertionError("a WAVE with no fmt/data chunk was accepted")


def test_read_refuses_an_absurd_rate():
    """A damaged header must not be believed: a rate of a gigahertz
    asks the resampler for a filter of 168 GB."""
    body = struct.pack("<4h", 1, 2, 3, 4)
    with tempfile.TemporaryDirectory() as d, _empty_path():
        p = Path(d) / "r.wav"
        for sr in (1, 7, 999, 768001, 999983, 1208007552):
            p.write_bytes(_riff(_fmt(1, 1, sr, 16), body))
            for call in (files.read, files.probe):
                try:
                    call(p)
                except ValueError as e:
                    assert "sample rate" in str(e), f"{e}"
                else:
                    raise AssertionError(f"{sr} Hz was believed")
        # the ends of the span are read
        for sr in (files.RATE_MIN, files.RATE_MAX):
            p.write_bytes(_riff(_fmt(1, 1, sr, 16), body))
            assert files.read(p)[1] == sr == files.probe(p)["sr"]


def test_write_takes_the_rates_read_takes():
    """A file this module wrote is one it reads back: write() refuses
    a rate outside the span read() and probe() accept, with a
    ValueError, before anything is created."""
    x = np.array([0.0, 0.5, -0.5, 0.25])
    with tempfile.TemporaryDirectory() as d:
        p = Path(d) / "r.wav"
        for sr in (1, 500, files.RATE_MIN - 1, files.RATE_MAX + 1, 800000,
                5_000_000_000):
            for bits in (16, 32):
                try:
                    files.write(p, x, sr, bits=bits)
                except ValueError as e:
                    assert f"{sr} Hz" in str(e), f"{e}"
                else:
                    raise AssertionError(f"wrote a WAV at {sr} Hz")
                assert not p.exists(), f"{sr}: a refused write left a file"
        # the ends of the span are written, and read back as written
        for sr in (files.RATE_MIN, files.RATE_MAX):
            r = files.write(p, x, sr, bits=24)
            y, back = files.read(p)
            assert back == sr == r["sr"] == files.probe(p)["sr"]
            assert r["sha12"] == files.sha12(y), f"{sr}: {r}"
        # negative control: the header such a rate would have made is
        # one read() refuses
        p.write_bytes(_riff(_fmt(1, 1, 500, 16), struct.pack("<4h", 1, 2, 3,
                4)))
        try:
            files.read(p)
        except ValueError as e:
            assert "sample rate" in str(e), f"{e}"
        else:
            raise AssertionError("read() took 500 Hz")


def test_read_agrees_with_stdlib_wave():
    """An independent writer and an independent reader."""
    ints = (np.random.default_rng(3).integers(-32768, 32768, (500, 2))
            .astype("<i2"))
    with tempfile.TemporaryDirectory() as d:
        p = str(Path(d) / "std.wav")
        with wave.open(p, "wb") as w:
            w.setnchannels(2)
            w.setsampwidth(2)
            w.setframerate(44100)
            w.writeframes(ints.tobytes())
        x, sr = files.read(p)
        assert sr == 44100 and np.array_equal(x, ints / 32768.0), f"{sr}"
        q = str(Path(d) / "own.wav")
        files.write(q, x, sr)
        with wave.open(q, "rb") as w:
            got = np.frombuffer(w.readframes(w.getnframes()), "<i2")
            meta = (w.getnchannels(), w.getsampwidth(), w.getframerate())
            frames = w.getnframes()
        assert meta == (2, 2, 44100) and frames == 500, f"{meta} {frames}"
        assert np.array_equal(got.reshape(-1, 2), ints), "samples differ"


def test_read_options_need_no_backend():
    """to_sr and mono on a plain WAV, with nothing on PATH."""
    st = np.stack([_tone(300.0, 48000, 0.25), 0.5 * _noise(48000, 0.25)], 1)
    with tempfile.TemporaryDirectory() as d:
        p = Path(d) / "st.wav"
        files.write(p, st, 48000, bits=24)
        with _empty_path():
            back, sr = files.read(p)
            m, msr = files.read(p, to_sr=16000, mono=True)
            only, osr = files.read(p, to_sr=16000)
            flat, fsr = files.read(p, mono=True)
    assert sr == 48000 and back.shape == st.shape, f"{sr} {back.shape}"
    want = files.resample(files.to_mono(back), 48000, 16000)
    assert msr == 16000 and m.shape == (4000,), f"{msr} {m.shape}"
    assert np.array_equal(m, want), f"{np.max(np.abs(m - want))}"
    assert osr == 16000 and only.shape == (4000, 2), f"{only.shape}"
    assert fsr == 48000 and np.array_equal(flat, back.mean(axis=1))
    # negative control: mono is the MEAN, not the left channel
    left = files.resample(back[:, 0], 48000, 16000)
    assert np.max(np.abs(m - left)) > 0.01, "mono took one channel"


# ----------------------------------------------------------- WAV: write

def test_write_known_bytes():
    with tempfile.TemporaryDirectory() as d:
        p = Path(d) / "k.wav"
        r = files.write(p, np.array([0.0, 0.5, -0.5, -1.0]), 8000)
        want = (b"RIFF" + struct.pack("<I", 36 + 8) + b"WAVEfmt "
                + struct.pack("<IHHIIHH", 16, 1, 1, 8000, 16000, 2, 16)
                + b"data" + struct.pack("<I", 8)
                + struct.pack("<4h", 0, 16384, -16384, -32768))
        assert p.read_bytes() == want, f"{p.read_bytes()!r}"
        assert r["frames"] == 4 and r["sr"] == 8000, f"{r}"
        assert r["channels"] == 1 and r["bits"] == 16, f"{r}"
        assert r["peak"] == 1.0 and r["clipped"] == 0, f"{r}"
        # 24-bit mono with an odd frame count pads the data chunk
        files.write(p, np.array([0.5, -0.25, 0.125]), 8000, bits=24)
        blob = p.read_bytes()
        assert len(blob) == 44 + 9 + 1 and len(blob) % 2 == 0, f"{len(blob)}"
        assert blob[44:53] == _i24([4194304, -2097152, 1048576]), "24-bit"


def test_write_headers_state_the_frames():
    """The fields that differ between mono and stereo, read by hand
    and by the standard library: other software takes the duration
    from them."""
    x = np.stack([_tone(440.0, 44100, 0.05), _noise(44100, 0.05)], axis=1)
    n = len(x)
    with tempfile.TemporaryDirectory() as d:
        for sig, ch in ((x, 2), (x[:, 0], 1)):
            for bits in (16, 24, 32):
                p = Path(d) / f"h{bits}.wav"
                files.write(p, sig, 44100, bits=bits)
                blob = p.read_bytes()
                tag, nch, sr, rate, align, depth = struct.unpack_from(
                        "<HHIIHH", blob, 20)
                width = bits // 8
                assert (nch, sr, depth) == (ch, 44100, bits), f"{bits} {ch}"
                assert rate == 44100 * ch * width, f"{bits} {ch}: {rate}"
                assert align == ch * width, f"{bits} {ch}: {align}"
                at = blob.index(b"data")
                size = struct.unpack_from("<I", blob, at + 4)[0]
                assert size == n * ch * width, f"{bits} {ch}: {size}"
                assert struct.unpack_from("<I", blob, 4)[0] == len(blob) - 8
                if bits == 32:
                    assert tag == 3 and blob[38:42] == b"fact", f"{tag}"
                    fact = struct.unpack_from("<II", blob, 42)
                    assert fact == (4, n), f"fact {fact}, {n} frames"
                got = files.probe(p)
                assert got["frames"] == n and got["channels"] == ch, f"{got}"
                if bits == 16:          # the standard library agrees
                    with wave.open(str(p), "rb") as w:
                        assert w.getnframes() == n, f"{w.getnframes()}"
                        assert w.getframerate() == 44100
                        assert w.getnchannels() == ch


def test_write_lands_whole_and_on_a_new_inode():
    """The file is written beside its destination and moved onto it:
    nothing else is left in the directory, and a path that is a hard
    link to a file elsewhere does not rewrite that file."""
    x = _tone(440.0, 16000, 0.1)
    with tempfile.TemporaryDirectory() as d:
        tree, out = Path(d).resolve() / "tree", Path(d).resolve() / "out"
        tree.mkdir()
        out.mkdir()
        kept = tree / "kept.wav"
        kept.write_bytes(b"what was there")
        link = out / "link.wav"
        try:
            os.link(kept, link)
        except OSError as e:
            raise unittest.SkipTest(f"no hard links here: {e}") from e
        with _tree(tree):
            try:
                files.write(kept, x, 16000)
            except PermissionError:
                pass
            else:
                raise AssertionError("the guard let a write into the tree")
            files.write(link, x, 16000)
        assert kept.read_bytes() == b"what was there", "written through a link"
        assert files.read(link)[0].shape == x.shape
        assert sorted(q.name for q in out.iterdir()) == ["link.wav"], \
            f"{sorted(q.name for q in out.iterdir())}"
        # negative control: writing in place goes through the link
        other = out / "other.wav"
        os.link(kept, other)
        other.write_bytes(b"in place")
        assert kept.read_bytes() == b"in place", "the control cannot fail"
        # a refused write leaves nothing behind, not even a part file
        try:
            files.write(out / "bad.wav", 4.0 * x, 16000)
        except ValueError:
            pass
        else:
            raise AssertionError("an over-range write went through")
        assert sorted(q.name for q in out.iterdir()) == ["link.wav",
                "other.wav"], f"{sorted(q.name for q in out.iterdir())}"


def test_write_read_round_trip():
    rng = np.random.default_rng(5)
    for shape in ((1001,), (1001, 2)):
        x = rng.uniform(-1.0, 1.0, shape)
        with tempfile.TemporaryDirectory() as d:
            for bits, tol in ((16, 0.5 / 32768), (24, 0.5 / 8388608),
                    (32, 6e-8)):
                p = Path(d) / f"r{bits}.wav"
                r = files.write(p, x, 48000, bits=bits)
                y, sr = files.read(p)
                err = float(np.max(np.abs(y - x)))
                assert y.shape == x.shape and sr == 48000, f"{y.shape}"
                assert err <= tol * 1.0001, f"{bits} bits: {err} > {tol}"
                # the report describes the file as stored
                assert r["sha12"] == files.sha12(y), f"{bits}: {r}"
                assert r["peak"] == float(np.max(np.abs(y))), f"{r}"
                assert r["frames"] == 1001, f"{r}"
            # negative control: 16 bits cannot meet the 24-bit bound
            y16, _ = files.read(Path(d) / "r16.wav")
            err = float(np.max(np.abs(y16 - x)))
            assert err > 0.5 / 8388608, f"{err}"


def test_write_identity_and_determinism():
    x = _noise(48000, 0.25)
    with tempfile.TemporaryDirectory() as d:
        a, b = Path(d) / "a.wav", Path(d) / "b.wav"
        for bits in (16, 24, 32):
            files.write(a, x, 48000, bits=bits)
            y, sr = files.read(a)
            files.write(b, y, sr, bits=bits)
            assert a.read_bytes() == b.read_bytes(), f"{bits}: rewrite moved"
        files.write(a, x, 48000, dither=True, seed=4)
        files.write(b, x, 48000, dither=True, seed=4)
        assert a.read_bytes() == b.read_bytes(), "same seed, other bytes"
        files.write(b, x, 48000, dither=True, seed=5)
        assert a.read_bytes() != b.read_bytes(), "the seed does nothing"


def test_write_over_range():
    x = np.array([0.0, 1.5, -2.0, 1.0, -1.0, 0.25])
    with tempfile.TemporaryDirectory() as d:
        p = Path(d) / "o.wav"
        for bits in (16, 24, 32):
            try:
                files.write(p, x, 8000, bits=bits)
            except ValueError as e:
                assert "2 samples" in str(e), f"{e}"
            else:
                raise AssertionError(f"{bits} bits: over-range was written")
            assert not p.exists(), "a refused write left a file"
            r = files.write(p, x, 8000, bits=bits, over="limit")
            y, _ = files.read(p)
            assert r["clipped"] == 2 and np.max(np.abs(y)) <= 1.0, f"{r}"
            assert y[1] > 0.9999 and y[2] == -1.0 and y[5] == 0.25, f"{y}"
            p.unlink()
        r = files.write(p, x, 8000, bits=32, over="allow")
        y, _ = files.read(p)
        assert np.array_equal(y, x) and r["clipped"] == 0, f"{y} {r}"
        assert r["peak"] == 2.0, f"{r}"
        r = files.write(p, x, 8000, bits=16, over="allow")
        y, _ = files.read(p)        # PCM saturates, never wraps
        assert r["clipped"] == 2 and y[1] > 0.9999 and y[2] == -1.0, f"{y}"


def test_write_refuses_bad_input():
    with tempfile.TemporaryDirectory() as d:
        p = Path(d) / "bad.wav"
        bad = (dict(x=np.zeros((4, 3)), sr=8000),
                dict(x=np.zeros(4), sr=8000, bits=8),
                dict(x=np.array([0.0, np.nan]), sr=8000),
                dict(x=np.array([0, 1000, -1000], dtype=np.int16), sr=8000),
                dict(x=np.zeros(4), sr=8000, over="clip"),
                dict(x=np.zeros(4), sr=44100.5))
        for kw in bad:
            try:
                files.write(p, **kw)
            except ValueError:
                continue
            raise AssertionError(f"accepted {kw}")
        assert not p.exists(), "a refused write left a file"


def test_dither_carries_what_rounding_drops():
    step = 1.0 / 32768
    n = 40000
    with tempfile.TemporaryDirectory() as d:
        p = Path(d) / "d.wav"
        # known answer: a level of 0.3 steps survives as the mean
        files.write(p, np.full(n, 0.3 * step), 48000, dither=True)
        y, _ = files.read(p)
        mean = float(np.mean(y)) / step
        assert abs(mean - 0.3) < 0.02, f"dithered mean {mean} steps"
        # negative control: plain rounding loses it entirely
        files.write(p, np.full(n, 0.3 * step), 48000)
        y, _ = files.read(p)
        assert not np.any(y), f"undithered kept {np.max(np.abs(y))}"
        # TPDF: the error power is a quarter step squared whatever the
        # signal sits at; undithered it swings from 0 to a quarter
        var = []
        for level in (0.0, 0.5):
            files.write(p, np.full(n, level * step), 48000, dither=True)
            y, _ = files.read(p)
            var.append(float(np.var(y / step - level)))
        assert all(0.235 < v < 0.265 for v in var), f"{var}"


def test_integers_and_non_finite_samples_are_refused():
    """An int16 buffer cast to float sits 90 dB over full scale, and
    one NaN through a filter is NaN everywhere it reaches."""
    ints = (1000 * np.sin(np.arange(4800) / 7.0)).astype(np.int16)
    for name, call in (
            ("resample", lambda v: files.resample(v, 48000, 44100)),
            ("warp", lambda v: files.warp(v, 48000, 1.5)),
            ("condition", lambda v: files.condition(v, 48000)),
            ("to_mono", files.to_mono), ("sha12", files.sha12),
            ("gain_db", lambda v: files.gain_db(v, -6.0))):
        try:
            call(ints)
        except ValueError as e:
            assert "integer samples (int16)" in str(e), f"{name}: {e}"
            assert "32768" in str(e), f"{name}: no scale named: {e}"
        else:
            raise AssertionError(f"{name} took int16 as float")
        # identity: the same samples as floats pass
        call(ints / 32768.0)
    for bad in (np.nan, np.inf, -np.inf):
        x = np.array(_tone(440.0, 48000, 0.1))
        x[100] = bad
        for name, call in (
                ("resample", lambda v: files.resample(v, 48000, 44100)),
                ("warp", lambda v: files.warp(v, 48000, 1.5)),
                ("condition", lambda v: files.condition(v, 48000)),
                ("trim", lambda v: files.condition(v, 48000, trim_db=-40.0)),
                ("phone", lambda v: files.phone_channel(v, 48000,
                    aac_kbps=None))):
            try:
                call(x)
            except ValueError as e:
                assert "non-finite" in str(e), f"{name} {bad}: {e}"
            else:
                raise AssertionError(f"{name} passed {bad} through")
    # negative control: what the resampler does with one NaN unchecked
    x = np.array(_tone(440.0, 48000, 0.1))
    x[100] = np.nan
    spread = resample_poly(x, 147, 160, window=files._rs_fir(147, 160))
    assert np.count_nonzero(np.isnan(spread)) > 100, "one NaN stays one"


# ----------------------------------------------------------------- sha12

def test_sha12():
    x = np.array([0.0, 0.5, -0.25])
    want = hashlib.sha256(b"1ch" + x.astype("<f8").tobytes()).hexdigest()
    assert files.sha12(x) == want[:12], f"{files.sha12(x)}"
    assert files.sha12(x) == files.sha12(x.reshape(-1, 1)), "(n,) vs (n,1)"
    assert files.sha12(x) == files.sha12(np.array([-0.0, 0.5, -0.25])), "-0"
    assert files.sha12(x) == files.sha12(x.astype(np.float32)), "dtype"
    # negative controls: one step, or a different channel split
    assert files.sha12(x) != files.sha12(x + [0, 0, 2.0 ** -40]), "one bit"
    st = np.arange(8.0).reshape(4, 2)
    assert files.sha12(st) != files.sha12(st.reshape(-1)), "stereo vs mono"


# -------------------------------------------------------------- resample

def test_resample_filter_meets_spec():
    for up, down in ((160, 147), (1, 2), (3, 1)):
        m = max(up, down)
        pb, sb = _fir_spec(files._rs_fir(up, down), m)
        print(f"  {up}/{down}: passband {pb:.2e} dB, stopband {sb:.1f} dB")
        assert pb <= 0.01, f"{up}/{down} passband ripple {pb} dB"
        # the limit is -100 dB; the filter as built measures -138.2,
        # and a lower beta (12 gives -120) must not pass for it
        assert sb <= -100.0, f"{up}/{down} stopband {sb} dB"
        assert -141.0 < sb < -135.0, f"{up}/{down} stopband {sb} dB"
        # negative control: scipy's default filter fails both limits
        pb0, sb0 = _fir_spec(firwin(20 * m + 1, 1.0 / m,
                window=("kaiser", 5.0)), m)
        assert pb0 > 0.01 and sb0 > -100.0, f"scipy default: {pb0} {sb0}"
    # negative control: a half-length of 32 periods misses the passband
    pb32, _ = _fir_spec(firwin(2 * 32 * 2 + 1, 0.94 / 2,
            window=("kaiser", 14.0)), 2)
    assert pb32 > 1.0, f"half-length 32: {pb32} dB"


def test_resample_round_trip_null():
    x = _noise(48000, 2.0)
    mid = slice(4800, -4800)
    ref = _band_db(x[mid], 48000, 20, 18000)
    y = files.resample(files.resample(x, 48000, 44100), 44100, 48000)
    assert len(y) == len(x), f"{len(y)}"
    null = _band_db((y - x)[mid], 48000, 20, 18000) - ref
    print(f"  48 -> 44.1 -> 48 null under 18 kHz: {null:.1f} dB")
    assert null < -90.0, f"round-trip null {null} dB"
    # negative control: scipy's default filter leaves audible wreckage
    z = resample_poly(resample_poly(x, 147, 160), 160, 147)
    null0 = _band_db((z - x)[mid], 48000, 20, 18000) - ref
    print(f"  scipy default filter: {null0:.1f} dB")
    assert null0 > -90.0, f"scipy default nulls to {null0} dB"
    # identity: the same rate is the same samples, as a copy
    same = files.resample(x, 48000, 48000)
    assert np.array_equal(same, x) and same is not x, "identity"


def test_resample_rejects_the_fold():
    x = _tone(13000.0, 48000, 1.0)      # above the 12 kHz Nyquist of 24 kHz
    y = files.resample(x, 48000, 24000)
    alias = _tone_db(y[2400:-2400], 24000, 11000.0)[0] - 20 * np.log10(0.5)
    print(f"  13 kHz taken 48 -> 24 kHz leaves {alias:.1f} dB at 11 kHz")
    assert alias < -90.0, f"alias at 11 kHz: {alias} dB"
    z = resample_poly(x, 1, 2)          # negative control
    alias0 = _tone_db(z[2400:-2400], 24000, 11000.0)[0] - 20 * np.log10(0.5)
    print(f"  scipy default filter leaves {alias0:.1f} dB")
    assert alias0 > -90.0, f"scipy default alias: {alias0} dB"


def test_resample_keeps_tone_time_and_shape():
    # known answer: a 1 kHz tone keeps its frequency and its level
    for sr, to in ((48000, 44100), (44100, 48000), (48000, 16000)):
        y = files.resample(_tone(1000.0, sr), sr, to)
        k = to // 10
        lvl, res = _tone_db(y[k:-k], to, 1000.0)
        dev = lvl - 20 * np.log10(0.5)
        assert abs(dev) < 0.001 and res < -100.0, f"{sr}->{to}: {dev} {res}"
    # zero phase: an impulse stays at the same time
    x = np.zeros(4800)
    x[480] = 1.0
    y = files.resample(x, 48000, 44100)
    assert int(np.argmax(np.abs(y))) == 441, f"{np.argmax(np.abs(y))}"
    # (n, ch) is each channel resampled alone
    st = np.stack([_noise(48000, 0.2), _tone(700.0, 48000, 0.2)], axis=1)
    y = files.resample(st, 48000, 44100)
    assert y.shape == (8820, 2), f"{y.shape}"
    for c in (0, 1):
        one = files.resample(st[:, c], 48000, 44100)
        assert np.allclose(y[:, c], one, rtol=0, atol=1e-12), f"channel {c}"


def test_resample_length_law():
    pairs = ((48000, 44100), (44100, 48000), (44100, 16000), (8000, 48000),
            (48000, 24000), (22050, 32000))
    for sr, to in pairs:
        for n in (1, 2, 7, 1000, 1001, 4411):
            got = len(files.resample(np.ones(n), sr, to))
            want = -(-n * to // sr)     # ceil(n * to_sr / sr)
            assert got == want, f"{sr}->{to} n={n}: {got} != {want}"
    assert len(files.resample(np.zeros(0), 48000, 44100)) == 0, "empty"
    try:
        files.resample(np.ones(8), 48000, 44100.5)
    except ValueError:
        pass
    else:
        raise AssertionError("a fractional rate was accepted")


def test_resample_refuses_a_ratio_with_huge_terms():
    """Two rates that share almost no factor need a filter of millions
    of taps (48000 -> 44101: 10.8 million, built for a clip of any
    length). The bound names both rates."""
    for sr, to in ((48000, 44101), (44101, 48000), (999983, 48000),
            (48000, 47999)):
        try:
            files.resample(np.ones(64), sr, to)
        except ValueError as e:
            assert str(sr) in str(e) and str(to) in str(e), f"{e}"
        else:
            raise AssertionError(f"{sr} -> {to} was accepted")
    # every pair of standard rates reduces under the bound
    std = (8000, 11025, 12000, 16000, 22050, 24000, 32000, 44100, 48000,
            88200, 96000, 176400, 192000, 384000, 768000)
    worst = max(max(f.numerator, f.denominator) for f in (
            Fraction(a, b) for a in std for b in std))
    assert worst == 10240 <= files.RS_TERM_MAX, f"{worst}"
    assert len(files.resample(np.ones(441), 44100, 8000)) == 80


# ------------------------------------------------------------------ warp

def _linear_read(x, ratio):
    """The naive read head: straight lines between samples."""
    pos = np.arange(int(np.ceil(len(x) / ratio))) * ratio
    return np.interp(pos, np.arange(len(x)), x, right=0.0)


def test_warp_identity():
    x = _noise(48000, 0.5)
    for curve in (1.0, np.ones(7), np.ones(len(x))):
        y = files.warp(x, 48000, curve)
        assert np.array_equal(y, x) and y is not x, (
                f"speed 1.0 moved {np.count_nonzero(y != x)} samples")
    st = np.stack([x, x[::-1]], axis=1)
    assert np.array_equal(files.warp(st, 48000, 1.0), st), "stereo"
    # why it is exact: every whole step of the table but the centre is
    # zero, where np.sinc of an integer is only nearly so
    table = files._warp_table(files.WARP_TAPS)
    whole = table[:-1][::files.WARP_Q]
    assert np.count_nonzero(whole) == 1 and whole.max() == 1.0, f"{whole}"
    assert np.max(np.abs(np.sinc(np.arange(1.0, 17.0)))) > 0.0, "the control"
    # negative control: a speed a hair off unity is not the identity
    y = files.warp(x, 48000, 1.0 + 1e-9)
    assert not np.array_equal(y[:len(x)], x[:len(y)]), "any speed is exact"


def test_warp_known_pitch_and_length():
    x = _tone(1000.0, 48000, 1.0)
    y = files.warp(x, 48000, 1.5)
    assert len(y) == 32000, f"{len(y)}"         # ceil(48000 / 1.5)
    lvl, res = _tone_db(y[2000:-2000], 48000, 1500.0)
    dev = lvl - 20 * np.log10(0.5)
    print(f"  1 kHz at speed 1.5: {dev:+.5f} dB at 1.5 kHz, rest {res:.1f} dB")
    assert abs(dev) < 0.01 and res < -90.0, f"{dev} dB, residual {res} dB"
    # negative control: the tone is no longer at 1 kHz (26 880 samples
    # is a whole number of cycles of both, so the fit cannot leak)
    gone = _tone_db(y[2000:28880], 48000, 1000.0)[0] - 20 * np.log10(0.5)
    assert gone < -90.0, f"{gone} dB left at 1 kHz"
    # half speed: an octave down, twice as long
    y = files.warp(x, 48000, 0.5)
    lvl, res = _tone_db(y[4000:-4000], 48000, 500.0)
    assert len(y) == 96000 and res < -90.0, f"{len(y)} {res}"
    # stereo is each channel alone
    st = np.stack([x[:9600], _noise(48000, 0.2)], axis=1)
    y = files.warp(st, 48000, 1.25)
    for c in (0, 1):
        one = files.warp(st[:, c], 48000, 1.25)
        assert np.allclose(y[:, c], one, rtol=0, atol=1e-12), f"channel {c}"


def test_warp_does_not_fold_or_image():
    ref = _rms_db(_tone(14400.0, 48000, 0.5))
    # speeding up: 14.4 kHz at speed 2 would be 28.8 kHz, folding to
    # 19.2 kHz. The widened sinc removes it.
    x = _tone(14400.0, 48000, 0.5)
    y = files.warp(x, 48000, 2.0)
    fold = _rms_db(y[1000:-1000]) - ref
    naive = _rms_db(_linear_read(x, 2.0)[1000:-1000]) - ref
    print(f"  fold at speed 2: sinc {fold:.1f} dB, linear read {naive:.1f} dB")
    assert fold < -90.0, f"alias {fold} dB"
    assert naive > -10.0, f"linear read should fold: {naive} dB"
    # slowing down: 12 kHz at half speed is 6 kHz plus an image at
    # 18 kHz that only a real interpolator removes
    x = _tone(12000.0, 48000, 0.5)
    img = _tone_db(files.warp(x, 48000, 0.5)[2000:-2000], 48000, 6000.0)[1]
    naive = _tone_db(_linear_read(x, 0.5)[2000:-2000], 48000, 6000.0)[1]
    print(f"  image at half speed: sinc {img:.1f} dB, linear {naive:.1f} dB")
    assert img < -90.0, f"image {img} dB"
    assert naive > -40.0, f"linear read should image: {naive} dB"
    # the top of the stated passband: 0.8 of Nyquist, an odd speed
    x = _tone(19200.0, 48000, 0.5)
    lvl, res = _tone_db(files.warp(x, 48000, 0.75)[2000:-2000], 48000,
            14400.0)
    dev = lvl - 20 * np.log10(0.5)
    print(f"  0.8 of Nyquist at speed 0.75: {dev:+.5f} dB, rest {res:.1f} dB")
    assert abs(dev) < 0.001 and res < -90.0, f"{dev} dB, residual {res} dB"
    # the register, stated so it cannot rot: from 0.8 to 1.2 of the
    # cutoff is the transition band, and a tone at 0.9 of Nyquist is
    # neither kept whole nor rid of its image
    x = _tone(21600.0, 48000, 0.5)
    lvl, res = _tone_db(files.warp(x, 48000, 0.5)[2000:-2000], 48000,
            10800.0)
    dev = lvl - 20 * np.log10(0.5)
    print(f"  0.9 of Nyquist at half speed: {dev:+.2f} dB, rest {res:.1f} dB")
    assert -0.6 < dev < -0.2 and -35.0 < res < -20.0, f"{dev} {res}"
    # past the transition the fold sits on the window's side lobes:
    # under -90 dB, not under -100 (1.22 of the cutoff is the worst)
    worst = -np.inf
    for k in (1.22, 1.25, 1.3, 1.5):
        hz = k * 12000.0                # cutoff at speed 2 is 12 kHz
        y = files.warp(_tone(hz, 48000, 0.5), 48000, 2.0)
        worst = max(worst, _rms_db(y[1000:-1000]) - _rms_db(
                _tone(hz, 48000, 0.5)))
    print(f"  worst fold beyond 1.2 of the cutoff: {worst:.1f} dB")
    assert -93.0 < worst < -90.0, f"{worst} dB"


def test_warp_follows_a_curve():
    x = _tone(1000.0, 48000, 1.0)
    # a glide from speed 1 to speed 2 over the output: two control points
    y = files.warp(x, 48000, [1.0, 2.0])
    assert len(y) == 32000, f"{len(y)}"         # mean speed 1.5
    for at, want in ((0.25, 1250.0), (0.5, 1500.0), (0.75, 1750.0)):
        hz = _inst_hz(y, 48000, at)
        assert abs(hz / want - 1.0) < 0.005, f"at {at}: {hz} Hz"
    # one value per output sample is the same call
    per = np.linspace(1.0, 2.0, len(y))
    assert np.max(np.abs(files.warp(x, 48000, per) - y)) < 1e-9, "per-sample"
    # wow: +-2 % at 5 Hz moves the pitch by +-20 Hz and keeps the length
    t = np.arange(48000) / 48000
    y = files.warp(x, 48000, 1.0 + 0.02 * np.sin(2 * np.pi * 5.0 * t))
    assert abs(len(y) - 48000) <= 1, f"{len(y)}"
    hi = _inst_hz(y, 48000, 0.25, 240)          # crest of the 5 Hz cycle
    lo = _inst_hz(y, 48000, 0.35, 240)          # trough
    assert abs(hi - 1020.0) < 2.0 and abs(lo - 980.0) < 2.0, f"{hi} {lo}"
    for bad in (0.0, -1.0, [1.0, 0.0], [[1.0, 1.0]], np.nan, [],
            np.zeros(0)):
        try:
            files.warp(x, 48000, bad)
        except ValueError:
            continue
        raise AssertionError(f"accepted ratio {bad}")


# ----------------------------------------------------------- small edits

def test_to_mono_and_gain():
    st = np.array([[1.0, 0.0, 4.0], [0.5, -0.5, 1.0]])
    assert np.array_equal(files.to_mono(st), [5 / 3, 1 / 3]), "mean"
    assert np.array_equal(files.to_mono(st, "left"), [1.0, 0.5]), "left"
    assert np.array_equal(files.to_mono(st, "right"), [0.0, -0.5]), "right"
    assert np.array_equal(files.to_mono(st, "mid"), [0.5, 0.0]), "mid"
    one = np.array([0.25, -0.5])
    got = files.to_mono(one)
    assert np.array_equal(got, one) and got is not one, "1-D identity"
    for bad in (dict(x=st, how="side"), dict(x=st[:, :1], how="right")):
        try:
            files.to_mono(**bad)
        except ValueError:
            continue
        raise AssertionError(f"accepted {bad['how']}")
    assert np.array_equal(files.gain_db(one, 0.0), one), "0 dB identity"
    up = files.gain_db(one, 20.0)
    assert np.allclose(up, one * 10.0, rtol=1e-15), f"{up}"
    assert abs(files.gain_db(one, -6.0)[0] / 0.25 - 0.501187) < 1e-6, "-6 dB"


def test_condition_identity_and_dc():
    x = _noise(48000, 0.1) + 0.1
    same = files.condition(x, 48000, dc=False, fade_in_s=0.0, fade_out_s=0.0)
    assert np.array_equal(same, x) and same is not x, "identity"
    # negative control: left alone, the clip has an offset and live ends
    raw = (float(np.mean(same)), same[0], same[-1])
    assert abs(raw[0]) > 0.09 and raw[1] != 0 and raw[2] != 0, f"{raw}"
    # known answer: the offset removed is the Hann-weighted mean, the
    # one rulers.dc_offset reads; one constant comes off, nothing else
    w = np.hanning(len(x) + 2)[1:-1]
    w = w / w.sum()
    y = files.condition(x, 48000, fade_in_s=0.0, fade_out_s=0.0)
    assert abs(float(w @ y)) < 1e-15, f"DC left: {w @ y}"
    assert np.allclose(y, x - w @ x, rtol=0, atol=1e-15), "level moved"
    assert abs(float(w @ x) - 0.1) < 2e-3, f"offset read as {w @ x}"
    # stereo: each channel loses its own offset
    st = np.stack([x, -2.0 * x], axis=1)
    y = files.condition(st, 48000, fade_in_s=0.0, fade_out_s=0.0)
    assert y.shape == st.shape, f"{y.shape}"
    assert np.max(np.abs(w @ y)) < 1e-15, f"{w @ y}"
    assert np.allclose(y[:, 1], -2.0 * y[:, 0], rtol=0, atol=1e-15), "ch"


def test_condition_adds_no_offset_to_a_cut_tone():
    """A clean low tone cut mid-cycle has no offset, though its plain
    mean says it has. Removing the plain mean would put one there."""
    sr = 48000
    cut = _tone(50.0, sr, 0.25)         # 12.5 cycles at half scale
    w = np.hanning(len(cut) + 2)[1:-1]
    w = w / w.sum()
    plain = 20 * np.log10(abs(float(np.mean(cut))))
    hann = 20 * np.log10(abs(float(w @ cut)))
    print(f"  cut 50 Hz tone: plain mean {plain:.1f} dBFS, "
            f"Hann mean {hann:.1f} dBFS")
    # negative control: the plain mean reads an offset that is not there
    assert plain > -40.0 and hann < -75.0, f"{plain} {hann}"
    y = files.condition(cut, sr, fade_in_s=0.0, fade_out_s=0.0)
    moved = 20 * np.log10(float(np.max(np.abs(y - cut))))
    assert moved < -75.0, f"a clean tone was shifted by {moved:.1f} dBFS"
    # and a real offset under the same tone comes off whole
    y = files.condition(cut + 0.01, sr, fade_in_s=0.0, fade_out_s=0.0)
    left = 20 * np.log10(float(np.max(np.abs(y - cut))))
    assert left < -75.0, f"offset left at {left:.1f} dBFS"


def test_condition_fades_trim_and_pad():
    ones = np.ones(4800)
    y = files.condition(ones, 48000, dc=False)
    a, b = 144, 480                     # 3 ms and 10 ms at 48 kHz
    assert y[0] == 0.0 and y[-1] == 0.0, f"ends {y[0]} {y[-1]}"
    want = 0.5 - 0.5 * np.cos(np.pi * np.arange(a) / a)
    assert np.allclose(y[:a], want, rtol=0, atol=1e-15), "fade-in shape"
    assert np.allclose(y[-b:], (0.5 - 0.5 * np.cos(np.pi * np.arange(b) / b))
            [::-1], rtol=0, atol=1e-15), "fade-out shape"
    assert np.all(y[a:-b] == 1.0), "the middle moved"
    # a fade longer than the clip is cut to the clip, still zero-ended
    y = files.condition(np.ones(50), 48000, dc=False)
    assert len(y) == 50 and y[0] == 0.0 and y[-1] == 0.0, f"{y[0]} {y[-1]}"
    # trim: a full-level burst in a floor 60 dB down is found exactly
    x = 5e-4 * np.sign(_noise(48000, 0.5))
    x = np.array(x)
    x[7000:12000] = 0.5 * np.sign(_noise(48000, 0.5)[7000:12000] + 1e-12)
    y = files.condition(x, 48000, dc=False, trim_db=-40.0, fade_in_s=0.0,
            fade_out_s=0.0)
    assert np.array_equal(y, x[7000:12000]), f"trim kept {len(y)} samples"
    # negative control: a threshold under the floor trims nothing
    y = files.condition(x, 48000, dc=False, trim_db=-80.0, fade_in_s=0.0,
            fade_out_s=0.0)
    assert len(y) == len(x), f"{len(y)}"
    # stereo: the trim follows the loudest channel at each sample, so a
    # take that is silent on the left keeps what the right holds
    st = np.stack([np.zeros(len(x)), x], axis=1)
    y = files.condition(st, 48000, dc=False, trim_db=-40.0, fade_in_s=0.0,
            fade_out_s=0.0)
    assert y.shape == (5000, 2), f"stereo trim kept {y.shape}"
    assert np.array_equal(y[:, 1], x[7000:12000]), "the right channel"
    both = np.stack([x, np.roll(x, 3000)], axis=1)
    y = files.condition(both, 48000, dc=False, trim_db=-40.0, fade_in_s=0.0,
            fade_out_s=0.0)
    assert len(y) == 8000, f"two bursts 3000 apart kept {len(y)}"
    # pad: digital silence at both ends, after the fades
    y = files.condition(x, 48000, trim_db=-40.0, pad_s=0.01)
    assert len(y) == 5000 + 2 * 480, f"{len(y)}"
    assert not np.any(y[:481]) and not np.any(y[-481:]), "pad is not silent"
    try:
        files.condition(x, 48000, trim_db=40.0)
    except ValueError:
        pass
    else:
        raise AssertionError("a positive trim_db was accepted")


# --------------------------------------------------------- ffmpeg: read

def test_missing_backend_is_named():
    """Without ffmpeg: WAV still reads, everything else says why."""
    x = _tone(440.0, 16000, 0.1)
    with tempfile.TemporaryDirectory() as d:
        wav, other = Path(d) / "a.wav", Path(d) / "a.flac"
        files.write(wav, x, 16000)
        other.write_bytes(b"fLaC" + b"\x00" * 64)
        mulaw = Path(d) / "mu.wav"
        mulaw.write_bytes(_riff(_fmt(7, 1, 8000, 8), b"\xff" * 80))
        with _empty_path():
            y, _ = files.read(wav)
            assert len(y) == len(x), "WAV needs no backend"
            assert files.probe(wav)["codec"] == "pcm_s16le", "probe"
            calls = (lambda: files.read(other), lambda: files.read(mulaw),
                    lambda: files.probe(other),
                    lambda: files.encode(Path(d) / "o.mp3", x, 16000),
                    lambda: files.phone_channel(x, 16000),
                    lambda: files.need("ffmpeg"))
            for i, call in enumerate(calls):
                try:
                    call()
                except MissingBackend as e:
                    assert "ffmpeg" in str(e), f"{e}"
                else:
                    raise AssertionError(f"call {i} ran without ffmpeg")
            # the filters of phone_channel need no backend
            assert len(files.phone_channel(x, 16000, aac_kbps=None)) == len(x)
        assert not (Path(d) / "o.mp3").exists(), "a failed encode left a file"


def test_need_checks_the_encoder_too():
    """need() returns the binary's path, and with an encoder name it
    also asks the build: a minimal ffmpeg has no mp3 or Vorbis
    library, and a test that needs one must skip, not fail."""
    exe = _ffmpeg()
    assert exe == shutil.which("ffmpeg") and Path(exe).is_file(), exe
    assert files.need("ffprobe" if shutil.which("ffprobe") else "ffmpeg")
    # an encoder every build has
    assert "pcm_s16le" in files._encoders(exe), "the encoder list is empty"
    assert files.need("ffmpeg", "pcm_s16le") == exe
    # negative control: one no build has
    try:
        files.need("ffmpeg", "no_such_encoder_xyz")
    except MissingBackend as e:
        assert "no_such_encoder_xyz" in str(e) and "full build" in str(e), e
    else:
        raise AssertionError("need() vouched for an encoder nobody has")
    assert "no_such_encoder_xyz" not in files._encoders(exe)
    # ... which the skip helper turns into a skip with that reason
    try:
        _ffmpeg("no_such_encoder_xyz")
    except unittest.SkipTest as e:
        assert "no_such_encoder_xyz" in str(e), f"{e}"
    else:
        raise AssertionError("a test needing a missing encoder would run")
    # a tool that is not installed is named, encoder or no encoder
    for enc in (None, "pcm_s16le"):
        try:
            files.need("no_such_tool_xyz", enc)
        except MissingBackend as e:
            assert "no_such_tool_xyz is not on PATH" in str(e), f"{e}"
        else:
            raise AssertionError("need() found a tool that is not there")


def test_read_refuses_a_playlist():
    """A take is the samples of one file. ffmpeg follows an HLS
    playlist to any local path it names, and an ffconcat script
    (under any extension) to its neighbours, and returns THEIR audio
    for the file it was given."""
    exe = _ffmpeg()
    sr = 16000
    with tempfile.TemporaryDirectory() as d:
        top = Path(d).resolve()
        (top / "elsewhere").mkdir()
        other, near = top / "elsewhere" / f"{MARK}.wav", top / "near.wav"
        files.write(other, _tone(660.0, sr, 0.5), sr)
        files.write(near, _tone(330.0, sr, 0.5), sr)
        hls, cat = top / "a.m3u8", top / "effect.mp3"
        hls.write_text("#EXTM3U\n#EXT-X-TARGETDURATION:10\n"
                "#EXT-X-MEDIA-SEQUENCE:0\n#EXTINF:0.5,\n"
                f"{other}\n#EXT-X-ENDLIST\n")
        cat.write_text("ffconcat version 1.0\nfile 'near.wav'\n")
        # negative control: ffmpeg, asked the plain way, does decode
        # the other file's half second through each of them
        for src in (hls, cat):
            raw = subprocess.run([exe, "-v", "error", "-i", str(src), "-f",
                    "s16le", "-"], capture_output=True, check=False)
            assert len(raw.stdout) == 2 * sr // 2, \
                f"{src.name}: the control read {len(raw.stdout)} bytes"
        for src in (hls, cat):
            for hide in (False, True):
                for call in (files.read, files.probe):
                    try:
                        if hide:
                            with _no_ffprobe():
                                call(src)
                        else:
                            call(src)
                    except ValueError as e:
                        text = str(e)
                    else:
                        raise AssertionError(f"{src.name} was read as audio")
                    assert "playlist or script" in text, text
                    assert MARK not in text and str(top) not in text, text
        # identity: the files they name are sound files and read as such
        assert files.read(near)[1] == sr and len(files.read(other)[0]) == 8000
    # the rule itself, on ffmpeg's names for what it found
    for fmt in ("wav", "mp3", "ogg", "mov,mp4,m4a,3gp,3g2,mj2", "aac", ""):
        files._one_file(fmt)
    for fmt in ("hls", "concat", "dash", "hls,applehttp"):
        try:
            files._one_file(fmt)
        except ValueError:
            pass
        else:
            raise AssertionError(f"{fmt} passed for a sound file")


def test_read_through_ffmpeg():
    exe = _ffmpeg()
    x = np.stack([_tone(300.0, 22050, 0.5), 0.5 * _noise(22050, 0.5),
            _tone(900.0, 22050, 0.5, 0.25)], axis=1)
    q = np.rint(x * 32768).astype("<i2")
    with tempfile.TemporaryDirectory() as d:
        raw, flac = Path(d) / "x.wav", Path(d) / "x.flac"
        raw.write_bytes(_riff(_fmt(1, 3, 22050, 16), q.tobytes()))
        subprocess.run([exe, "-v", "error", "-i", str(raw), str(flac)],
                check=True, capture_output=True)
        y, sr = files.read(flac)
        # lossless, three channels kept apart, nothing downmixed
        assert y.shape == x.shape and sr == 22050, f"{y.shape} {sr}"
        assert np.array_equal(y, q / 32768.0), f"{np.max(np.abs(y - x))}"
        info = files.probe(flac)
        assert info["codec"] == "flac" and not info["lossy"], f"{info}"
        assert info["channels"] == 3 and info["sr"] == 22050, f"{info}"
        # the two probes agree (ffprobe, or ffmpeg's banner without it)
        banner = files._probe_stderr(exe, flac)
        assert banner == ("flac", 22050, 3), f"{banner}"
        # ... and the whole read path works on a machine with ffmpeg
        # but no ffprobe beside it
        with _no_ffprobe():
            assert shutil.which("ffprobe") is None, "ffprobe is not hidden"
            y2, sr2 = files.read(flac)
            assert sr2 == 22050 and np.array_equal(y2, y), f"{sr2}"
            assert files.probe(flac) == info, f"{files.probe(flac)}"
        # read() options: mono first, then our resampler
        m, msr = files.read(flac, to_sr=16000, mono=True)
        want = files.resample(files.to_mono(y), 22050, 16000)
        assert msr == 16000 and np.array_equal(m, want), f"{msr} {m.shape}"
        # a WAV holding a codec goes the same way
        mu = Path(d) / "mu.wav"
        mu.write_bytes(_riff(_fmt(7, 1, 8000, 8), b"\xff" * 80))
        z, zsr = files.read(mu)
        assert zsr == 8000 and len(z) == 80 and not np.any(z), f"{zsr} {z[:4]}"
        assert files.probe(mu)["codec"] == "pcm_mulaw", f"{files.probe(mu)}"
        # our own 24-bit and float files, decoded by ffmpeg, agree
        for bits in (24, 32):
            own = Path(d) / f"own{bits}.wav"
            files.write(own, x[:, :2], 22050, bits=bits)
            mine, _ = files.read(own)
            theirs = subprocess.run([exe, "-v", "error", "-i", str(own),
                    "-f", "f64le", "-"], capture_output=True, check=True)
            theirs = np.frombuffer(theirs.stdout, "<f8").reshape(-1, 2)
            assert np.array_equal(mine, theirs), f"{bits} bits disagree"


# --------------------------------------------------------------- encode

def test_lag_known_answer():
    x = _noise(16000, 1.0)
    for d in (0, 1, 137, 1105):
        late = np.concatenate([np.zeros(d), x])
        assert files._lag(x, late, 4000) == d, f"late by {d}"
        assert files._lag(late, x, 4000) == -d, f"early by {d}"
    # negative control: unrelated noise has no meaningful peak
    other = _noise(16000, 1.0, seed=9)
    assert abs(_corr(x, other)) < 0.05, f"{_corr(x, other)}"


def test_encode_mp3_and_vorbis():
    _ffmpeg("libmp3lame", "libvorbis")
    sr = 44100
    x = _tone_noise(sr)
    other = _tone_noise(sr, seed=2) - _tone(440.0, sr, 1.5, 0.3)
    with tempfile.TemporaryDirectory() as d:
        for codec, ext, frame in (("mp3", "mp3", 1152), ("vorbis", "ogg",
                2048)):
            p = Path(d) / f"a.{ext}"
            r = files.encode(p, x, sr, codec=codec)
            y, ysr = files.read(p)
            assert ysr == sr and r["sr"] == sr, f"{ysr} {r}"
            assert r["secs"] == len(x) / sr, f"{r}"
            assert r["bytes"] == p.stat().st_size, f"{r}"
            assert r["sha12"] == files.sha12(x), f"{r}"
            # the default rate: 96 kbit/s per channel for mp3, 80 for
            # Vorbis, and the file is the size that rate makes
            assert r["kbit"] == (96 if codec == "mp3" else 80), f"{r}"
            assert 0.75 < r["bytes"] * 8 / 1000 / r["secs"] / r["kbit"] \
                < 1.25, f"{codec}: {r['bytes']} bytes at {r['kbit']} kbit/s"
            assert r["frames"] == len(y), f"{r} {len(y)}"
            assert files.probe(p)["lossy"], f"{files.probe(p)}"
            slip = abs(len(y) / ysr - (r["secs"] + r["delay_s"]))
            assert slip <= frame / sr, f"{codec}: {slip} s off"
            k = int(round(r["delay_s"] * sr))
            c = _corr(x, y[k:])
            c0 = _corr(other, y[k:])
            print(f"  {codec} {r['kbit']} kbit/s: {r['bytes']} bytes, "
                    f"delay {r['delay_s']} s, correlation {c:.4f}")
            assert c > 0.9, f"{codec}: correlation {c}"
            # negative control: an unrelated signal does not correlate
            assert abs(c0) < 0.9, f"{codec}: unrelated correlates {c0}"
        # to_sr goes through our resampler; secs stays the source's
        r = files.encode(Path(d) / "b.mp3", x, sr, to_sr=48000)
        y, ysr = files.read(Path(d) / "b.mp3")
        assert ysr == 48000 and r["sr"] == 48000, f"{ysr} {r}"
        assert r["secs"] == len(x) / sr, f"{r}"
        assert _corr(files.resample(x, sr, 48000), y) > 0.9, "to_sr"
        # ... also when the source is not a whole number of samples at
        # the new rate: 66 001 samples become 71 838, a fifth of a
        # sample longer than the source
        odd = x[:66001]
        r = files.encode(Path(d) / "c.mp3", odd, sr, to_sr=48000)
        assert r["frames"] == 71838 and r["secs"] == 66001 / 44100, f"{r}"
        assert r["secs"] != r["frames"] / r["sr"], "secs is the decode's"
        # stereo stays stereo, at twice the rate
        st = np.stack([x, x[::-1]], axis=1)
        r = files.encode(Path(d) / "s.ogg", st, sr, codec="vorbis")
        assert r["kbit"] == 160, f"{r}"
        assert files.encode(Path(d) / "s.mp3", st, sr)["kbit"] == 192
        y, _ = files.read(Path(d) / "s.ogg")
        assert y.shape == st.shape, f"{y.shape}"
        assert _corr(st[:, 1], y[:, 1]) > 0.9, "right channel"
        # no hidden resampling and no hidden clipping
        bad = (dict(x=_tone(440.0, 20000, 0.2), sr=20000),
                dict(x=4.0 * x, sr=sr), dict(x=x, sr=sr, codec="opus"))
        for kw in bad:
            try:
                files.encode(Path(d) / "bad.mp3", **kw)
            except ValueError:
                continue
            raise AssertionError(f"accepted {sorted(kw)}")
        assert not (Path(d) / "bad.mp3").exists(), "a refused encode wrote"


def test_encode_reports_the_peak_of_its_own_decode():
    """`peak_db` is the true peak of the file as a player decodes it.
    Known answer: a master pressed against -1 dBTP comes back over
    its ceiling, and a tone at +1.58 dBTP comes back over full scale
    (nothing clips the decode). Negative control: a steady tone at
    -1 dBTP does not fail the same check, and the master's own peak
    shows none of it. Identity: the figure is the one the file reads
    back at, at the file's rate where `to_sr` made that another."""
    _ffmpeg("libmp3lame", "libvorbis")
    sr = 44100
    hot = loud.limit(files.gain_db(_noise(sr, 2.0), 14.0), sr, -1.0)
    k = sr // 20
    ramp = 0.5 - 0.5 * np.cos(np.pi * np.arange(k) / k)
    tone = np.array(_tone(440.0, sr, 2.0, 10.0 ** (-1.0 / 20.0)))
    tone[:k] *= ramp
    tone[-k:] *= ramp[::-1]
    for x in (hot, tone):
        assert abs(loud.true_peak_db(x, sr) + 1.0) < 0.001, "the masters"
    seen = {}
    with tempfile.TemporaryDirectory() as d:
        for codec, kbit, ext in (("mp3", 64, "mp3"), ("mp3", None, "mp3"),
                ("vorbis", None, "ogg")):
            p = Path(d) / f"a.{ext}"
            r = files.encode(p, hot, sr, codec=codec, kbit=kbit)
            assert r["peak_db"] == loud.true_peak_db(*files.read(p)), f"{r}"
            calm = files.encode(p, tone, sr, codec=codec, kbit=kbit)
            seen[f"{codec} {r['kbit']}"] = (round(r["peak_db"], 2),
                    round(calm["peak_db"], 2))
            # the check: more than 0.5 dB over the master's ceiling
            assert r["peak_db"] > -0.5, f"{codec}: {r['peak_db']}"
            assert calm["peak_db"] < -0.5, f"{codec}: {calm['peak_db']}"
        print(f"  decoded true peak of a -1.00 dBTP master, limited noise "
                f"and steady tone: {seen}")
        # the decode is float: a peak over full scale is reported, not
        # clipped away
        r = files.encode(Path(d) / "o.mp3", 1.2 * tone / np.abs(tone).max(),
                sr, over="allow")
        assert r["peak_db"] > 0.5, f"{r['peak_db']}"
        # of two channels, the higher
        pair = np.stack([0.1 * tone, tone], axis=1)
        r = files.encode(Path(d) / "s.mp3", pair, sr)
        assert abs(r["peak_db"] - seen["mp3 96"][1]) < 0.5, f"{r['peak_db']}"
        # with to_sr the figure is read at the file's rate; the same
        # decode read at the source's rate is another figure
        p = Path(d) / "h.mp3"
        r = files.encode(p, hot, sr, to_sr=22050)
        dec, rate = files.read(p)
        assert rate == r["sr"] == 22050
        assert r["peak_db"] == loud.true_peak_db(dec, rate), f"{r}"
        assert abs(loud.true_peak_db(dec, sr) - r["peak_db"]) > 0.01


def _mp3_stream_kbit(blob: bytes) -> int:
    """The bitrate the SECOND frame of an mp3 states (the first is
    the gapless header frame), read from its header by the tables of
    ISO 11172-3 and 13818-3."""
    v1 = (0, 32, 40, 48, 56, 64, 80, 96, 112, 128, 160, 192, 224, 256, 320)
    v2 = (0, 8, 16, 24, 32, 40, 48, 56, 64, 80, 96, 112, 128, 144, 160)
    rates = {3: (44100, 48000, 32000), 2: (22050, 24000, 16000),
            0: (11025, 12000, 8000)}
    seen, pos = [], 0
    while len(seen) < 2:
        h = struct.unpack_from(">I", blob, pos)[0]
        assert h >> 21 == 0x7FF and (h >> 17) & 3 == 1, f"no frame at {pos}"
        ver, pad = (h >> 19) & 3, (h >> 9) & 1
        kbit = (v1 if ver == 3 else v2)[(h >> 12) & 15]
        sr = rates[ver][(h >> 10) & 3]
        seen.append(kbit)
        pos += (144 if ver == 3 else 72) * kbit * 1000 // sr + pad
    return seen[1]


def test_encode_reports_the_bitrate_the_file_holds():
    """An mp3 states one of fourteen bitrates, and which fourteen
    depends on its rate; LAME moves any other request to the nearest
    without a word. The report states what the file holds. And the
    defaults are ones the encoders take at every rate they hold."""
    _ffmpeg("libmp3lame", "libvorbis")
    sr = 48000
    x = _tone_noise(sr, 1.5)
    st = np.stack([x, x[::-1]], axis=1)
    with tempfile.TemporaryDirectory() as d:
        p = Path(d) / "a.mp3"
        # (rate, channels, kbit asked) -> kbit held
        table = (((8000, 1, None), 64), ((8000, 2, None), 64),
                ((12000, 1, None), 64), ((16000, 1, None), 96),
                ((16000, 2, None), 160), ((24000, 2, None), 160),
                ((32000, 2, None), 192), ((48000, 1, None), 96),
                ((48000, 1, 100), 96), ((48000, 1, 104), 96),
                ((48000, 1, 150), 160), ((48000, 2, 400), 320),
                ((48000, 1, 8), 32), ((24000, 1, 150), 144),
                ((11025, 1, 20), 16), ((8000, 1, 300), 64))
        for (rate, ch, ask), want in table:
            r = files.encode(p, x if ch == 1 else st, sr, kbit=ask,
                    to_sr=rate)
            held = _mp3_stream_kbit(p.read_bytes())
            assert r["kbit"] == want == held, \
                f"{rate} Hz, {ch} ch, asked {ask}: says {r['kbit']}, " \
                f"holds {held}"
            # ... and the file is the size that bitrate makes (plus
            # the header frame and the padding of a short clip)
            size = r["bytes"] * 8 / 1000 / r["secs"] / r["kbit"]
            assert 0.95 < size < 1.2, f"{rate} {ch} {ask}: {size}"
        # negative control: the request as it was asked is not what an
        # 8 kHz mp3 holds, so a report of the request (96, 192)
        # overstates the file by half as much again or by three times
        r = files.encode(p, st, sr, to_sr=8000)
        assert r["bytes"] * 8 / 1000 / r["secs"] / (files.MP3_KBIT * 2) < 0.4
        # Vorbis at the low rates: the default is one libvorbis takes
        # (80 per channel is refused under 16 kHz), mono and stereo,
        # and the decode is the source
        q = Path(d) / "a.ogg"
        for rate in (8000, 11025, 12000, 16000, 22050):
            want = 40 if rate < 16000 else 80
            for ch, sig in ((1, x), (2, st)):
                r = files.encode(q, sig, sr, codec="vorbis", to_sr=rate)
                assert r["kbit"] == want * ch and r["sr"] == rate, f"{r}"
                y, ysr = files.read(q)
                ref = files.resample(sig, sr, rate)
                assert ysr == rate and y.shape == ref.shape, f"{y.shape}"
                c = _corr(ref.reshape(len(ref), -1)[:, 0],
                        y.reshape(len(y), -1)[:, 0])
                assert c > 0.9, f"vorbis at {rate} Hz, {ch} ch: {c}"
        assert files.VORBIS_KBIT == ((16000, 40), (None, 80))
        # a target libvorbis does not take is refused in words that
        # say what to change, and nothing is left behind
        for kw in (dict(kbit=80, to_sr=8000), dict(kbit=500, to_sr=16000)):
            try:
                files.encode(Path(d) / "bad.ogg", x, sr, codec="vorbis", **kw)
            except ValueError as e:
                assert "libvorbis does not take" in str(e), f"{e}"
                assert str(d) not in str(e), f"{e}"
            else:
                raise AssertionError(f"vorbis took {kw}")
        for codec in ("mp3", "vorbis"):
            try:
                files.encode(Path(d) / "bad.ogg", x, sr, codec=codec, kbit=0)
            except ValueError as e:
                assert "kbit" in str(e), f"{e}"
            else:
                raise AssertionError(f"{codec} took 0 kbit/s")
        assert not (Path(d) / "bad.ogg").exists(), "a refused encode wrote"


def test_encode_matches_full_ffmpeg_stderr():
    """ffmpeg 7 prints 'encoder setup failed' on its first line and more
    than 400 characters of stream-thread teardown after it. encode()
    reads the whole scrubbed stderr while _run() still keeps only the
    400-character tail in the displayed RuntimeError message."""
    x = _tone(440.0, 8000, 0.2)
    tail = b"[aost#0:0/libvorbis] Task finished with error code: -22\n" * 12
    assert len(tail) > 500
    real_need, real_run = files.need, files.subprocess.run
    state = {"err": b"[libvorbis @ 0x1] encoder setup failed\n" + tail}

    def fake_run(cmd, **kw):
        return subprocess.CompletedProcess(cmd, 1, b"", state["err"])

    files.need = lambda tool="ffmpeg", encoder=None: "/usr/bin/ffmpeg"
    files.subprocess.run = fake_run
    try:
        with tempfile.TemporaryDirectory() as d:
            try:
                files.encode(Path(d) / "bad.ogg", x, 8000,
                        codec="vorbis", kbit=80)
            except ValueError as e:
                assert "libvorbis does not take 80 kbit/s" in str(e), f"{e}"
            else:
                raise AssertionError("vorbis setup failure was not caught")
            # negative control: an unrelated failure keeps the 400-char
            # tail in the shown message and omits the early line
            state["err"] = b"EARLY_LINE_BEFORE_TAIL\n" + tail
            try:
                files.encode(Path(d) / "bad.ogg", x, 8000,
                        codec="vorbis", kbit=40)
            except RuntimeError as e:
                msg = str(e)
                assert "EARLY_LINE_BEFORE_TAIL" not in msg, msg
                assert len(msg) <= len("ffmpeg failed: ") + 400, len(msg)
            else:
                raise AssertionError("unexpected success on failed encode")
    finally:
        files.need = real_need
        files.subprocess.run = real_run


def test_encode_writes_no_tags():
    exe = _ffmpeg("libmp3lame", "libvorbis")
    x = _tone_noise(44100)
    with tempfile.TemporaryDirectory() as d:
        files.encode(Path(d) / "a.mp3", x, 44100)
        blob = (Path(d) / "a.mp3").read_bytes()
        assert _mp3_tags(blob) == [], f"{_mp3_tags(blob)}"
        # the stream starts at an MPEG frame sync, not at a tag
        assert blob[0] == 0xFF and blob[1] & 0xE0 == 0xE0, f"{blob[:4]!r}"
        # unavoidable: the gapless header frame, which names the muxer,
        # and the LAME library's own version in the padding of its
        # frames. Exactly those two strings, and neither is a date, a
        # path or a name
        assert b"Info" in blob[:64] or b"Xing" in blob[:64], "no header"
        muxer = set(re.findall(rb"Lav[fc][ -~]{0,5}", blob))
        lame = set(re.findall(rb"LAME\d\.\d+[a-z]?", blob))
        print(f"  mp3 keeps: {sorted(muxer | lame)}")
        assert muxer == {b"Lavf lame"}, f"{muxer}"
        assert len(lame) == 1, f"{lame}"
        files.encode(Path(d) / "a.ogg", x, 44100, codec="vorbis")
        vendor, comments = _vorbis_comments((Path(d) / "a.ogg").read_bytes())
        print(f"  vorbis keeps: vendor {vendor!r}, comments {comments}")
        # unavoidable: the mandatory vendor string and ffmpeg's own
        # encoder comment; neither carries a version, a date or a name
        assert all(c.startswith("encoder=") for c in comments), f"{comments}"
        assert len(comments) <= 1, f"{comments}"
        for text in [vendor] + comments:
            assert not any(ch.isdigit() for ch in text), f"{text!r}"
        # negative control: files tagged the ordinary way fail the ruler
        src = Path(d) / "in.wav"
        files.write(src, x, 44100)
        for name in ("t.mp3", "t.ogg"):
            subprocess.run([exe, "-v", "error", "-i", str(src), "-metadata",
                    f"title={MARK}", str(Path(d) / name)], check=True)
        assert "ID3v2" in _mp3_tags((Path(d) / "t.mp3").read_bytes())
        _, tagged = _vorbis_comments((Path(d) / "t.ogg").read_bytes())
        assert any(MARK in c for c in tagged), f"{tagged}"


def test_mp3_header_carries_the_delay():
    """Why encode() uses a file: on a pipe the muxer cannot go back to
    write the header, and the decoded audio comes out late."""
    exe = _ffmpeg("libmp3lame")
    sr = 44100
    x = _tone_noise(sr)
    with tempfile.TemporaryDirectory() as d:
        r = files.encode(Path(d) / "a.mp3", x, sr)
        assert r["delay_s"] == 0.0 and r["frames"] == len(x), f"{r}"
        src = Path(d) / "in.wav"
        files.write(src, x, sr, bits=24)
        piped = subprocess.run([exe, "-v", "error", "-i", str(src), *CLEAN,
                "-c:a", "libmp3lame", "-b:a", "96k", "-f", "mp3", "-"],
                capture_output=True, check=True).stdout
        (Path(d) / "p.mp3").write_bytes(piped)
        y, _ = files.read(Path(d) / "p.mp3")
        late = files._lag(x, y, sr // 4)
        print(f"  piped mp3: {late} samples late, {len(y) - len(x)} extra")
        assert late > 500 and len(y) > len(x), f"{late} {len(y)}"


# --------------------------------------------------------- phone_channel

def test_phone_channel_filters():
    sr = 48000
    gains = {}
    for hz in (50.0, 120.0, 1000.0, 7200.0, 12000.0):
        x = _tone(hz, sr, 1.0)
        y = files.phone_channel(x, sr, aac_kbps=None)
        assert len(y) == len(x), f"{len(y)}"
        gains[hz] = (_tone_db(y[4800:-4800], sr, hz)[0]
                - 20 * np.log10(0.5))
    print("  gain dB: " + ", ".join(f"{k:g} Hz {v:.2f}"
            for k, v in gains.items()))
    # forwards-backwards Butterworth: -6.02 dB at each corner
    assert abs(gains[120.0] + 6.02) < 0.05, f"{gains}"
    assert abs(gains[7200.0] + 6.02) < 0.05, f"{gains}"
    assert abs(gains[1000.0]) < 0.01, f"{gains}"
    assert gains[50.0] < -28.0 and gains[12000.0] < -40.0, f"{gains}"
    # zero phase: the band-limited signal has not moved
    x = _tone_noise(sr, 1.0)
    y = files.phone_channel(x, sr, aac_kbps=None)
    assert files._lag(x, y, 2000) == 0, f"{files._lag(x, y, 2000)}"
    # identity: nothing asked, nothing done
    same = files.phone_channel(x, sr, hp_hz=None, lp_hz=None, aac_kbps=None)
    assert np.array_equal(same, x) and same is not x, "identity"
    # a corner at or above Nyquist is skipped, not an error
    low = files.phone_channel(_tone_noise(8000, 1.0), 8000, aac_kbps=None)
    assert len(low) == 8000, f"{len(low)}"
    try:
        files.phone_channel(np.zeros((100, 2)), sr, aac_kbps=None)
    except ValueError:
        pass
    else:
        raise AssertionError("stereo was accepted")
    # a clip of any length comes back at its length: the filters' end
    # padding is what the clip allows, and from 16 samples up (the
    # most scipy's own padding asks for) nothing has changed
    rng = np.random.default_rng(4)
    hp = butter(2, 120.0, "high", fs=sr, output="sos")
    lp = butter(4, 7200.0, "low", fs=sr, output="sos")
    for n in (0, 1, 2, 9, 10, 15, 16, 17, 400):
        v = 0.1 * rng.standard_normal(n)
        y = files.phone_channel(v, sr, aac_kbps=None)
        assert y.shape == (n,) and np.all(np.isfinite(y)), f"{n}: {y.shape}"
        if n >= 16:
            assert np.array_equal(y, sosfiltfilt(lp, sosfiltfilt(hp, v))), n
    # no samples in, no samples out, with or without the codec
    assert files.phone_channel(np.zeros(0), sr).shape == (0,)


def test_phone_channel_codec_round_trip():
    exe = _ffmpeg("aac")
    for sr in (44100, 16000, 20000):    # 20 kHz is not an AAC rate
        x = _tone_noise(sr, 1.5)
        band = files.phone_channel(x, sr, aac_kbps=None)
        y = files.phone_channel(x, sr)
        lag = files._lag(band, y, sr // 4)
        c = _corr(band, y)
        print(f"  {sr} Hz: lag {lag}, correlation with the band-limited "
                f"input {c:.4f}")
        assert len(y) == len(x), f"{sr}: {len(y)} != {len(x)}"
        assert lag == 0, f"{sr}: output is {lag} samples off"
        # the codec did something, and not too much
        assert 0.9 < c < 0.9999, f"{sr}: correlation {c}"
    # the bitrate asked for is the bitrate used: more bits, closer
    sr = 44100
    band = files.phone_channel(_tone_noise(sr, 1.5), sr, aac_kbps=None)
    c = {k: _corr(band, files.phone_channel(_tone_noise(sr, 1.5), sr,
            aac_kbps=k)) for k in (24, 48, 96)}
    print("  correlation by kbit/s: " + ", ".join(f"{k}: {v:.4f}"
            for k, v in c.items()))
    assert c[24] + 0.002 < c[48] < c[96] - 0.002, f"{c}"
    # negative control: the codec alone, decoded without compensation,
    # is late and too long; the alignment above is doing real work
    with tempfile.TemporaryDirectory() as d:
        src, out = Path(d) / "in.wav", Path(d) / "out.aac"
        files.write(src, band, sr, bits=24, over="limit")
        subprocess.run([exe, "-v", "error", "-i", str(src), *CLEAN, "-c:a",
                "aac", "-b:a", "48k", "-f", "adts", str(out)], check=True)
        raw, _ = files.read(out)
    late = files._lag(band, raw, sr // 4)
    print(f"  raw AAC decode: {late} samples late, {len(raw) - len(band)} "
            "extra")
    assert late > 500 and len(raw) > len(band), f"{late} {len(raw)}"


# -------------------------------------------------------------- privacy

def test_guard_out():
    root = files.ROOT
    here = Path(__file__).resolve().parents[1]
    assert root == here and (root / "loam" / "mic" / "files.py").exists(), (
            "ROOT is not the work tree")
    with tempfile.TemporaryDirectory() as d:
        link = Path(d) / "link"
        link.symlink_to(root / "loam", target_is_directory=True)
        refused = (root / "take.wav", root / "loam" / "take.wav",
                root / "tools" / "sub" / "take.ogg",
                root / "render_evil" / "take.wav",      # prefix, not parent
                root / "render" / ".." / "loam" / "take.wav",
                link / "take.wav",                      # symlink into tree
                root / "render",        # the name git ignores as a directory
                root / "render" / "x" / ".." / ".." / "render",
                root / "Render" / "take.wav", root)
        for p in refused:
            try:
                files.guard_out(p)
            except PermissionError as e:
                assert str(root) not in str(e), f"message leaks a path: {e}"
            else:
                raise AssertionError(f"guard let through {p.name}")
        allowed = (root / "render" / "take.wav",
                root / "render" / "a" / "b" / "take.mp3",
                Path(d) / "take.wav", Path(d) / "sub" / "take.wav")
        for p in allowed:
            assert files.guard_out(p) == p.resolve(), f"{p.name}"
        assert not (Path(d) / "sub").exists(), "the guard created something"
        # a relative path is judged from where it would land
        old = os.getcwd()
        os.chdir(d)
        try:
            assert files.guard_out("take.wav").parent == Path(d).resolve()
        finally:
            os.chdir(old)


def test_guard_covers_the_checkout_a_worktree_belongs_to():
    """A linked git worktree sits inside the checkout that owns it,
    and a file written there could be committed from there."""
    x = _tone(440.0, 16000, 0.1)
    with tempfile.TemporaryDirectory() as d:
        main = Path(d).resolve() / "main"
        wt = main / ".worktrees" / "wing"
        (main / ".git" / "worktrees" / "wing").mkdir(parents=True)
        wt.mkdir(parents=True)
        (wt / ".git").write_text(
                f"gitdir: {main / '.git' / 'worktrees' / 'wing'}\n")
        assert files._main_tree(wt) == main, f"{files._main_tree(wt)}"
        # negative controls: a plain checkout and a submodule own nothing
        assert files._main_tree(main) is None, "a .git directory"
        sub = main / "sub"
        sub.mkdir()
        (sub / ".git").write_text("gitdir: ../.git/modules/sub\n")
        assert files._main_tree(sub) is None, "a submodule"
        with _tree(wt):
            assert files._trees() == (wt, main), f"{files._trees()}"
            refused = (main / "take.wav", main / "loam" / "take.wav",
                    wt / "take.wav", main / ".worktrees" / "take.wav")
            for p in refused:
                try:
                    files.write(p, x, 16000)
                except PermissionError as e:
                    assert str(main) not in str(e), f"leaks a path: {e}"
                else:
                    raise AssertionError(f"guard let through {p}")
                assert not p.exists(), f"{p} was written"
            allowed = (wt / "render" / "a.wav", main / "render" / "a.wav",
                    Path(d).resolve() / "a.wav")
            for p in allowed:
                files.write(p, x, 16000)
                assert p.exists(), f"{p} was refused"
        # identity: without the link, only the tree itself is guarded
        (wt / ".git").unlink()
        with _tree(wt):
            assert files._trees() == (wt,), f"{files._trees()}"
            files.write(main / "take.wav", x, 16000)


def test_guard_covers_every_worktree_of_the_repository():
    """A linked worktree may live anywhere on disk. The repository
    lists each one under .git/worktrees/<name>/gitdir, and a take
    written into any of them could be committed from there."""
    x = _tone(440.0, 16000, 0.1)
    with tempfile.TemporaryDirectory() as d:
        top = Path(d).resolve()
        main, wing, side = top / "main", top / "main" / "wt" / "wing", \
            top / "side"
        for name, tree in (("wing", wing), ("side", side)):
            g = main / ".git" / "worktrees" / name
            g.mkdir(parents=True)
            tree.mkdir(parents=True)
            (g / "gitdir").write_text(f"{tree / '.git'}\n")
            (g / "commondir").write_text("../..\n")
            (tree / ".git").write_text(f"gitdir: {g}\n")
        other = top / "other"           # merely beside: not a worktree
        other.mkdir()
        # from a linked worktree, from the main checkout, from the
        # sibling that lives outside it: the same three trees
        for here in (wing, main, side):
            with _tree(here):
                assert set(files._trees()) == {main, wing, side}, \
                    f"from {here.name}: {files._trees()}"
                assert files._trees()[0] == here, f"{files._trees()}"
                for tree in (main, wing, side):
                    for p in (tree / "take.wav", tree / "docs" / "take.wav"):
                        try:
                            files.write(p, x, 16000)
                        except PermissionError as e:
                            assert str(top) not in str(e), f"leaks: {e}"
                        else:
                            raise AssertionError(
                                    f"from {here.name}: wrote {p}")
                        assert not p.exists(), f"{p} was written"
                    files.write(tree / "render" / "a.wav", x, 16000)
                # the innermost tree decides: main's render/ does not
                # open a worktree that sits inside main
                files.guard_out(main / "render" / "x" / "a.wav")
                # negative control: a directory that is no worktree
                files.write(other / "take.wav", x, 16000)
        # negative control: without the repository's list, the sibling
        # outside the checkout is not known (the guard as it was)
        (main / ".git" / "worktrees" / "side" / "gitdir").unlink()
        with _tree(wing):
            assert side not in files._trees(), f"{files._trees()}"
            files.write(side / "take.wav", x, 16000)
        # a worktree of a bare repository has no main checkout
        bare = top / "repo.git"
        lone = top / "lone"
        g = bare / "worktrees" / "lone"
        g.mkdir(parents=True)
        lone.mkdir()
        (g / "gitdir").write_text(f"{lone / '.git'}\n")
        (g / "commondir").write_text("../..\n")
        (lone / ".git").write_text(f"gitdir: {g}\n")
        with _tree(lone):
            assert files._trees() == (lone,), f"{files._trees()}"
            assert files._main_tree(lone) is None


def test_guard_takes_a_name_as_it_is_spelled():
    """A file may be CALLED ~draft.wav: that is a name, not somebody's
    home directory, and the guard must neither refuse it nor raise
    something that is not an OSError. A leading ~ that is a home
    directory still is one. A chain of symlinks that never ends is an
    OSError like any other path that cannot be followed."""
    x = _tone(440.0, 16000, 0.1)
    old = os.getcwd()
    with tempfile.TemporaryDirectory() as d:
        top = Path(d).resolve()
        os.chdir(top)
        try:
            for name in ("~draft.wav", "./~draft.wav", "~no_such_user_xyz",
                    "sub/~take~.wav"):
                want = top / os.path.normpath(name)
                assert files.guard_out(name) == want, f"{name}"
                r = files.write(name, x, 16000)
                assert want.is_file() and r["frames"] == len(x), f"{name}"
                assert files.read(want)[1] == 16000
                want.unlink()
            # the control: ~ and ~/x are the home directory, as in a shell
            home = Path(os.path.expanduser("~")).resolve()
            assert files.guard_out("~/zz_no_such_dir/x.wav") == \
                home / "zz_no_such_dir" / "x.wav"
            assert not (top / "~").exists(), "a directory called ~ was made"
            os.symlink("b", top / "a")
            os.symlink("a", top / "b")
            for call in (lambda: files.guard_out("a/x.wav"),
                    lambda: files.write(top / "a" / "x.wav", x, 16000)):
                try:
                    call()
                except OSError as e:
                    assert e.errno in (errno.ELOOP, errno.EEXIST), f"{e!r}"
                except RuntimeError as e:
                    raise AssertionError(f"not an OSError: {e!r}") from e
            try:
                files.write(top / "a" / "x.wav", x, 16000)
            except OSError:
                pass
            else:
                raise AssertionError("wrote through a symlink loop")
        finally:
            os.chdir(old)


def test_guard_knows_a_tree_by_what_it_is():
    """The guard compares directories, not their spelling. On a volume
    that ignores letter case a path can reach into the tree under a
    name no comparison of strings matches, because resolving a path
    does not fold its case. No such volume can be made here, so a
    tree known to the guard under a second name stands in for it: the
    path below is inside that tree and shares no prefix with its
    name."""
    x = _tone(440.0, 16000, 0.1)
    with tempfile.TemporaryDirectory() as d:
        top = Path(d).resolve()
        tree, alias = top / "tree", top / "TREE_BY_ANOTHER_NAME"
        (tree / "loam").mkdir(parents=True)
        alias.symlink_to(tree, target_is_directory=True)
        with _tree(alias):
            assert files._trees() == (alias,), f"{files._trees()}"
            for p in (tree / "take.wav", tree / "loam" / "take.wav",
                    tree / "docs" / "new" / "take.wav", tree / "render",
                    tree / "Render" / "take.wav"):
                # negative control: by spelling the path is outside
                assert not p.is_relative_to(alias), f"{p}"
                try:
                    files.write(p, x, 16000)
                except PermissionError as e:
                    assert "inside the work tree" in str(e), f"{e}"
                    assert str(top) not in str(e), f"leaks a path: {e}"
                else:
                    raise AssertionError(f"wrote {p.relative_to(top)}")
                assert not p.exists(), f"{p} was written"
            assert not (tree / "docs").exists(), "a directory was made"
            # identity: that tree's render/ is open, and so is a
            # directory beside it that is no tree at all
            files.write(tree / "render" / "a.wav", x, 16000)
            files.write(top / "beside" / "a.wav", x, 16000)
            assert (tree / "render" / "a.wav").is_file()
        # a tree that is not on disk holds nothing
        with _tree(top / "no_such_tree"):
            files.write(top / "beside" / "b.wav", x, 16000)


def test_package_exports():
    """A bare `import loam.mic` brings the four modules and the
    names the package promises, in a fresh interpreter."""
    code = ("import loam.mic as m; "
            "assert all(hasattr(m, n) for n in m.__all__), m.__all__; "
            "assert m.read is m.files.read and m.write is m.files.write; "
            "m.loud.integrated; m.rulers.card; m.phone.speaker; "
            "assert issubclass(m.MissingBackend, RuntimeError); "
            "import sys; bad = {'parselmouth', 'torch', 'soundfile', "
            "'pyloudnorm', 'pyworld'} & set(sys.modules); "
            "assert not bad, bad; print(len(m.__all__))")
    root = Path(__file__).resolve().parents[1]
    r = subprocess.run([sys.executable, "-c", code], cwd=root,
            capture_output=True, text=True, check=False)
    assert r.returncode == 0, r.stderr[-400:]
    assert int(r.stdout) == 18, r.stdout


def test_writers_obey_the_guard():
    """Against a stand-in tree, so a broken guard cannot dirty the
    real one."""
    x = _tone(440.0, 16000, 0.1)
    with tempfile.TemporaryDirectory() as d, _tree(Path(d).resolve()):
        inside, render = Path(d) / "src" / "a.wav", Path(d) / "render"
        try:
            files.write(inside, x, 16000)
        except PermissionError:
            pass
        else:
            raise AssertionError("write() ignored the guard")
        assert not inside.parent.exists(), "a refused write made a directory"
        # a fresh clone has no render/ yet, and git ignores that name
        # only as a directory: a FILE called render at the top of the
        # tree would be untracked, one `git add -A` from committed
        assert not render.exists(), "the stand-in tree is not fresh"
        for name in ("render", "./render", "src/../render"):
            try:
                files.write(Path(d) / name, x, 16000)
            except PermissionError as e:
                assert "inside the work tree" in str(e), f"{e}"
                assert str(Path(d).resolve()) not in str(e), f"{e}"
            else:
                raise AssertionError(f"wrote a file called {name}")
            assert not render.exists(), "a file called render was written"
        files.write(render / "deep" / "a.wav", x, 16000)
        assert (render / "deep" / "a.wav").exists(), "render/ was refused"
        files.write(render / "render", x, 16000)        # below it: open


def test_encode_obeys_the_guard():
    _ffmpeg("libmp3lame", "libvorbis")
    x = _tone(440.0, 16000, 0.1)
    with tempfile.TemporaryDirectory() as d, _tree(Path(d).resolve()):
        render = Path(d) / "render"
        try:
            files.encode(Path(d) / "a.mp3", x, 16000)
        except PermissionError:
            pass
        else:
            raise AssertionError("encode() ignored the guard")
        assert not (Path(d) / "a.mp3").exists(), "a refused encode wrote"
        files.encode(render / "a.ogg", x, 16000, codec="vorbis")
        assert (render / "a.ogg").exists(), "render/ was refused"
        assert sorted(q.name for q in render.iterdir()) == ["a.ogg"], \
            "a part file was left behind"


def _private_wav(d: Path) -> Path:
    """A source whose NAME and whose tags both hold the marker."""
    tag = _chunk(b"LIST", b"INFO" + _chunk(b"INAM", MARK.encode() + b"\x00")
            + _chunk(b"IART", str(Path.home()).encode() + b"\x00"))
    body = np.rint(_tone_noise(44100, 1.0) * 32768).astype("<i2").tobytes()
    p = d / f"{MARK}.wav"
    p.write_bytes(_riff(_fmt(1, 1, 44100, 16), body, pre=tag,
            post=_chunk(b"note", MARK.encode())))
    return p


def test_privacy_wav_artefacts():
    with tempfile.TemporaryDirectory() as d:
        src = _private_wav(Path(d))
        # the ruler can fail: the source itself leaks
        assert "marker" in _leaks(src.read_bytes()), "needle not found"
        assert "home" in _leaks(src.read_bytes()), "needle not found"
        x, sr = files.read(src)
        assert len(x) == 44100 and sr == 44100, f"{len(x)} {sr}"
        st = np.stack([x, -x], axis=1)
        made = []
        for i, kw in enumerate((dict(bits=16), dict(bits=24), dict(bits=32),
                dict(bits=16, dither=True), dict(bits=24, dither=True))):
            for j, sig in enumerate((x, st)):
                p = Path(d) / f"out{i}{j}.wav"
                r = files.write(p, sig, sr, **kw)
                made.append(p)
                assert MARK not in repr(r), f"{r}"
        for p in made:
            blob = p.read_bytes()
            assert _leaks(blob) == [], f"{p.name}: {_leaks(blob)}"
            assert Path(d).name.encode() not in blob, f"{p.name}: temp path"
            # nothing but the three chunks a player needs
            n_fmt = struct.unpack_from("<I", blob, 16)[0]
            rest = blob[20 + n_fmt:20 + n_fmt + 4]
            assert rest in (b"data", b"fact"), f"{p.name}: {rest!r}"


def test_privacy_encoded_artefacts():
    exe = _ffmpeg("libmp3lame", "libvorbis", "aac")
    with tempfile.TemporaryDirectory() as d:
        src = _private_wav(Path(d))
        # a tagged lossy source too, named and titled with the marker
        tagged = Path(d) / f"{MARK}.mp3"
        subprocess.run([exe, "-v", "error", "-i", str(src), "-metadata",
                f"title={MARK}", "-metadata", f"artist={getpass.getuser()}",
                str(tagged)], check=True)
        assert "marker" in _leaks(tagged.read_bytes()), "needle not found"
        made = []
        for k, source in enumerate((src, tagged)):
            x, sr = files.read(source)
            for codec, ext in (("mp3", "mp3"), ("vorbis", "ogg")):
                p = Path(d) / f"out{k}.{ext}"
                r = files.encode(p, x, sr, codec=codec)
                made.append(p)
                assert MARK not in repr(r), f"{r}"
                assert not any(isinstance(v, (str, Path))
                        and ("/" in str(v) or "\\" in str(v))
                        for v in r.values()), f"a path in the report: {r}"
            p = Path(d) / f"out{k}.wav"
            files.write(p, files.phone_channel(x, sr), sr)
            made.append(p)
        for p in made:
            blob = p.read_bytes()
            assert _leaks(blob) == [], f"{p.name}: {_leaks(blob)}"
            assert Path(d).name.encode() not in blob, f"{p.name}: temp path"


def test_every_ffmpeg_call_strips_metadata():
    exe = _ffmpeg("libmp3lame", "libvorbis", "aac")
    seen = []
    real = files._run

    def spy(cmd, ok=(0,), hide=()):
        seen.append(list(cmd))
        return real(cmd, ok, hide)

    x = _tone_noise(44100, 0.5)
    files._run = spy
    try:
        with tempfile.TemporaryDirectory() as d:
            files.encode(Path(d) / "a.mp3", x, 44100)
            files.encode(Path(d) / "a.ogg", x, 44100, codec="vorbis")
            files.read(Path(d) / "a.mp3")
            files.probe(Path(d) / "a.ogg")
            files.phone_channel(x, 44100)
            # the same reads where ffprobe is missing: the banner
            # probe is an ffmpeg call like any other
            n = len(seen)
            with _no_ffprobe():
                files.read(Path(d) / "a.mp3")
                files.probe(Path(d) / "a.ogg")
            banner = [c for c in seen[n:] if c[-len(CLEAN):] == list(CLEAN)]
            assert len(banner) == 2, f"{seen[n:]}"
    finally:
        files._run = real
    made = [c for c in seen if c[0] == exe and "-i" in c]
    assert len(made) >= 9, f"only {len(made)} ffmpeg calls seen"
    for cmd in made:
        text = " ".join(cmd)
        assert " ".join(CLEAN) in text, f"unclean call: {text}"
        # and never ffmpeg's own resampler or downmix on a read
        assert "-ar" not in cmd and "-af" not in cmd, f"{text}"
        assert "pipe:" not in text, f"{text}"
    reads = [c for c in made if c[-1] == "-"]
    assert reads and all("-ac" not in c for c in reads), "a read downmixed"


def test_ignore_rules_cover_recorded_sound():
    """Contract 9's third line of defence: git ignores the audio-only
    formats a take is likely to arrive in, in any letter case,
    anywhere in the tree. The two sets of shipped assets are the
    only exceptions."""
    git = shutil.which("git")
    if git is None:
        raise unittest.SkipTest("git is not installed")

    def ignored(name: str) -> bool:
        r = subprocess.run([git, "check-ignore", "-q", "--no-index", name],
                cwd=files.ROOT, capture_output=True, check=False)
        if r.returncode not in (0, 1):
            raise unittest.SkipTest("not a git work tree: "
                    + r.stderr.decode(errors="replace").strip()[:80])
        return r.returncode == 0

    for ext in ("wav", "w64", "aif", "aiff", "ogg", "oga", "mp3", "m4a",
            "3gp", "amr", "wma", "flac", "opus", "aac", "webm", "caf"):
        for name in (f"take.{ext}", f"take.{ext.upper()}",
                f"tools/deep/Take.{ext.capitalize()}"):
            assert ignored(name), f"{name} could be committed"
    # the controls: source is not ignored, and neither are the assets
    for name in ("loam/mic/files.py", "docs/recorded-audio.md", "take.txt",
            "harness/assets/overcrank.ogg", "harness/assets/cabinet/a.ogg"):
        assert not ignored(name), f"{name} is ignored"


def test_ffmpeg_writes_no_report_file():
    """With FFREPORT set, ffmpeg logs every run into the current
    directory: the source's full path, its tags and the time of day,
    outside the path guard."""
    exe = _ffmpeg("libmp3lame")
    x = _tone_noise(44100, 0.3)
    old_cwd, old_env = os.getcwd(), os.environ.get("FFREPORT")
    with tempfile.TemporaryDirectory() as d:
        work, cwd = Path(d) / "work", Path(d) / "cwd"
        work.mkdir()
        cwd.mkdir()
        src = _private_wav(work)
        os.chdir(cwd)
        os.environ["FFREPORT"] = "file=ffreport.log:level=32"
        try:
            # negative control: ffmpeg run the plain way leaves the log
            subprocess.run([exe, "-v", "error", "-i", str(src), "-f", "null",
                    "-"], check=True, capture_output=True)
            log = cwd / "ffreport.log"
            assert log.exists() and MARK in log.read_text(), "no report"
            log.unlink()
            files.encode(work / "a.mp3", x, 44100)
            files.read(work / "a.mp3")
            files.probe(work / "a.mp3")
            with _no_ffprobe():
                files.probe(work / "a.mp3")
            files.phone_channel(x, 44100)
            left = sorted(q.name for q in cwd.iterdir())
            assert left == [], f"left in the current directory: {left}"
        finally:
            os.chdir(old_cwd)
            if old_env is None:
                del os.environ["FFREPORT"]
            else:
                os.environ["FFREPORT"] = old_env


def test_errors_from_ffmpeg_name_no_path():
    """ffmpeg's complaint about a file it cannot read spells out the
    whole path. It is taken out before the message is cut to length:
    a path cut in half can no longer be recognised."""
    exe = _ffmpeg()
    with tempfile.TemporaryDirectory() as d:
        deep = Path(d) / ("private_" + MARK) / ("d" * 120) / ("e" * 120) \
            / ("f" * 120)
        deep.mkdir(parents=True)
        bad = deep / f"{MARK}.m4a"
        bad.write_bytes(b"\x00\x00\x00\x18ftypM4A " + b"\x07" * 4000)
        assert len(str(bad)) > 400, "the path must outrun the tail"
        # negative control: the same call with nothing hidden leaks
        try:
            files._run([exe, "-v", "error", "-i", files._src(bad), "-f",
                    "null", "-"])
        except RuntimeError as e:
            raw = str(e)
        assert MARK in raw or "ddddd" in raw, f"the control is clean: {raw}"
        old = os.getcwd()
        os.chdir(deep)
        try:
            calls = (lambda: files.read(bad), lambda: files.probe(bad),
                    lambda: files.read(bad.name), lambda: files._decode(bad))
            for hide_probe in (False, True):
                for i, call in enumerate(calls):
                    try:
                        if hide_probe:
                            with _no_ffprobe():
                                call()
                        else:
                            call()
                    except (RuntimeError, ValueError) as e:
                        text = str(e)
                    else:
                        raise AssertionError(f"call {i} read garbage")
                    for needle in (MARK, "private_", "ddddd", "eeeee",
                            Path(d).name):
                        assert needle not in text, f"call {i}: {text}"
        finally:
            os.chdir(old)


def test_error_scrub_reads_bytes_not_text():
    """A path need not be valid UTF-8. A binary prints its bytes as
    they are; decoded first, they become replacement characters that
    no spelling of the path matches, and the whole directory stays in
    the error. No ffmpeg needed: any binary that names its argument
    on stderr and fails will do."""
    echo = ("import os, sys; sys.stderr.buffer.write(b'file:' + "
            "os.fsencode(sys.argv[1]) + b': Invalid argument\\n'); "
            "sys.exit(1)")
    with tempfile.TemporaryDirectory() as d:
        top = os.fsencode(Path(d).resolve())
        plain = top + b"/private_" + MARK.encode() + b"/plain.mp3"
        odd = top + b"/private_" + MARK.encode() + b"/caf\xe9_dir/take.mp3"
        for raw in (plain, odd):
            path = Path(os.fsdecode(raw))
            # negative control: with nothing hidden the message holds
            # the directory
            try:
                files._run([sys.executable, "-c", echo, str(path)])
            except RuntimeError as e:
                assert MARK in str(e), f"the control is clean: {e}"
            try:
                files._run([sys.executable, "-c", echo, str(path)],
                        hide=(path,))
            except RuntimeError as e:
                text = str(e)
            else:
                raise AssertionError("the binary did not fail")
            assert text.endswith("failed: input: Invalid argument"), text
            assert MARK not in text and "_dir" not in text, text
            assert Path(d).name not in text, text
        # the directory alone, spelled without the file, goes too
        got = files._scrub(b"cannot open " + os.path.dirname(odd) + b"/x",
                (Path(os.fsdecode(odd)),))
        assert got == "cannot open x", got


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
