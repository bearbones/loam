"""Files — the door a recording comes in by, and the door it leaves by.

Everything else in the wing works on `(x, sr)`: float64 samples at
nominal full scale 1.0, mono as `(n,)`, more channels as `(n, ch)`,
and the rate beside them. This module is the only place that turns
bytes into that pair and back, and the only place that changes the
rate.

- read() parses RIFF/WAVE itself (PCM 8/16/24/32, float 32/64,
  WAVE_FORMAT_EXTENSIBLE, any channel count, and the big-endian
  RIFX form), because the standard library's reader stops at 16-bit
  habits and refuses float. Any other container goes through the
  ffmpeg binary as raw float32 with every channel kept: ffmpeg never
  downmixes and never resamples here.
- write() is the one WAV writer: 16 or 24-bit PCM, 32-bit float,
  optional TPDF dither, and an explicit choice about over-range
  samples. Same input, same bytes.
- resample() is a polyphase resampler at an EXACT rational ratio
  with its own Kaiser filter (scipy's default filter aliases at
  about -30 dB next to the band edge; the controls in
  tools/test_mic_files.py show it failing).
- warp() is the time-varying cousin: a read head moving at a speed
  that may change sample by sample (varispeed, wow, glides), read
  through a windowed sinc.
- to_mono(), gain_db(), condition() are the small honest edits:
  nothing here changes level unless asked.
- encode() makes mp3 and Ogg Vorbis through a temporary file and
  measures the codec's delay by decoding its own output.
- phone_channel() makes a clean signal resemble a take recorded on
  a phone (the capture side, not a phone's speaker).
- sha12() names a sound by its samples, never by its file name.
- guard_out() is the path guard every writer in the wing calls: a
  path inside the work tree is refused unless it is a file under
  render/, which git ignores.

Scaling: integer PCM divides by 2^(bits-1) on the way in and
multiplies by the same on the way out, so a PCM file read and
written back at its own depth is the same samples. The one value
that cannot make the trip is +1.0 exactly, which lands one step
under full scale.

Samples are floats. An integer array (an int16 buffer straight from
another reader) is refused rather than read 90 dB hot, and the
functions that filter or measure refuse NaN and infinities.

Privacy: no artefact written here carries a path, a user or host
name, a wall-clock time or a tag. Every ffmpeg call that writes or
decodes audio strips metadata and runs bit-exact, and ffmpeg's own
report file (FFREPORT) is switched off. Whatever ffmpeg WRITES it
reads from a temporary file with a neutral name; a READ has to name
the source to ffmpeg, and that name is taken out of any error before
it is raised.
"""

import errno
import hashlib
import mmap
import os
import re
import secrets
import shutil
import struct
import subprocess
import tempfile
from fractions import Fraction
from functools import lru_cache
from pathlib import Path

import numpy as np
from scipy.signal import butter, firwin, resample_poly, sosfiltfilt

from . import MissingBackend

ROOT = Path(__file__).resolve().parents[2]      # the work tree

# every ffmpeg call that writes or decodes audio carries these
# (contract 9)
_CLEAN = ("-map_metadata", "-1", "-fflags", "+bitexact")

# --- rates a file may state. Under 1 kHz nothing audible fits below
# Nyquist; 768 kHz is the fastest rate any converter runs at. A header
# outside the span is damage, and believing it asks for a filter of
# gigabytes.
RATE_MIN, RATE_MAX = 1000, 768000

# --- resample(): the filter, as measured in tools/test_mic_files.py
RS_BETA = 14.0      # Kaiser beta: stopband measured at -138 dB
RS_CUT = 0.94       # -6 dB point, as a fraction of the lower Nyquist
RS_HALF = 112       # half-length in periods of the lower rate
# Largest term of the reduced ratio. Every pair of standard rates
# from 8 to 768 kHz reduces under it (the worst, 768000 -> 11025, is
# 147/10240: 2.3 million taps, 18 MB); two rates with no common
# factor (48000 -> 44101) would need 10.8 million taps.
RS_TERM_MAX = 1 << 14

# --- warp(): the interpolation kernel
WARP_TAPS = 32      # zero crossings spanned at unity speed
WARP_BETA = 9.0     # Kaiser beta of the sinc window: fold at -91 dB
WARP_Q = 2048       # table entries per zero crossing
WARP_BLOCK = 1 << 14        # output samples per gathered block

_WAV_PCM, _WAV_FLOAT, _WAV_EXT = 1, 3, 0xFFFE
# tail of every KSDATAFORMAT_SUBTYPE GUID that wraps a plain format tag
_GUID_TAIL = bytes.fromhex("000000001000800000aa00389b71")

_MP3_RATES = (8000, 11025, 12000, 16000, 22050, 24000, 32000, 44100,
        48000)
# the bitrates an mp3 stream can state, kbit/s, by the highest rate of
# each family: MPEG-2.5 (8 to 12 kHz), MPEG-2 (16 to 24), MPEG-1
_MP3_KBIT = ((12000, (8, 16, 24, 32, 40, 48, 56, 64)),
        (24000, (8, 16, 24, 32, 40, 48, 56, 64, 80, 96, 112, 128, 144, 160)),
        (48000, (32, 40, 48, 56, 64, 80, 96, 112, 128, 160, 192, 224, 256,
            320)))
# encode()'s default bitrates per channel. Vorbis: (rates under, kbit)
MP3_KBIT = 96
VORBIS_KBIT = ((16000, 40), (None, 80))
# demuxers that read OTHER files: a playlist or a script, not a sound
_INDIRECT = frozenset(("concat", "hls", "applehttp", "dash", "imf",
        "webm_dash_manifest", "sdp", "rtsp"))
_AAC_RATES = _MP3_RATES + (64000, 88200, 96000)
_LOSSLESS = ("pcm_", "flac", "alac", "wavpack", "ape", "tta", "mlp",
        "truehd")


# ---------------------------------------------------------------- guards

def need(tool: str = "ffmpeg", encoder=None) -> str:
    """Path of an optional binary, or MissingBackend with the reason.
    With encoder (an ffmpeg encoder name such as "libmp3lame") the
    build must also offer it: a minimal ffmpeg has no mp3 or Vorbis
    library."""
    exe = shutil.which(tool)
    if exe is None:
        raise MissingBackend(
                f"{tool} is not on PATH; install ffmpeg (it ships "
                "ffmpeg and ffprobe) for anything that is not a "
                "PCM or float WAV")
    if encoder is not None and encoder not in _encoders(exe):
        raise MissingBackend(
                f"this ffmpeg build has no {encoder} encoder; install "
                "a full build")
    return exe


@lru_cache(maxsize=4)
def _encoders(exe: str) -> frozenset:
    out = _run([exe, "-hide_banner", "-encoders"]).stdout
    rows = (ln.split() for ln in out.decode("utf-8", "replace").splitlines())
    return frozenset(r[1] for r in rows if len(r) > 1)


def _git_dirs(root: Path):
    """(this tree's git directory, the repository's common one), or
    (None, None) when root is not the top of a git work tree. A plain
    checkout has a .git DIRECTORY, and it is both. A linked worktree
    has a .git FILE naming <common>/worktrees/<name>, where a
    `commondir` file points back at the repository; a submodule's
    file names its own directory under modules/."""
    dot = root / ".git"
    if dot.is_dir():
        return dot, dot
    try:
        text = dot.read_text()
    except (OSError, UnicodeDecodeError):
        return None, None
    m = re.match(r"gitdir:[ \t]*(.+)", text)
    if m is None:
        return None, None
    own = (root / m.group(1).strip()).resolve()
    try:
        common = (own / (own / "commondir").read_text().strip()).resolve()
    except (OSError, UnicodeDecodeError):
        common = own.parents[1] if own.parent.name == "worktrees" else own
    return own, common


def _main_tree(root: Path):
    """The checkout a linked git worktree belongs to, or None: a
    plain checkout and a submodule have no such owner, and neither
    has a worktree of a bare repository."""
    own, common = _git_dirs(root)
    if own is None or own == common or common.name != ".git":
        return None
    return common.parent


def _trees() -> tuple:
    """Every work tree the guard covers: this one first, then the
    checkout it belongs to when it is a linked worktree, then every
    other worktree the repository lists (each has a `gitdir` file
    under <common>/worktrees/ naming its own .git). A worktree may
    live anywhere on disk, beside the checkout as well as inside it,
    and a take written into any of them could be committed from
    there."""
    out = [ROOT]
    own, common = _git_dirs(ROOT)
    if common is not None:
        if common.name == ".git":
            out.append(common.parent)
        for g in sorted(common.glob("worktrees/*/gitdir")):
            try:
                out.append(Path(g.read_text().strip()).resolve().parent)
            except (OSError, UnicodeDecodeError):
                continue
    return tuple(dict.fromkeys(out))


def _resolved(path) -> Path:
    """A path made absolute, symlinks and `..` resolved. A leading
    `~` or `~user` is expanded as a shell expands it; a name that
    only begins with one (`~draft.wav`, where no such user exists)
    is a file's own name and is left as it stands. A chain of
    symlinks that never ends is an OSError (ELOOP) on every Python:
    up to 3.12 pathlib reports it as a RuntimeError whose text is
    the absolute path."""
    p = Path(os.path.expanduser(os.fspath(path)))
    try:
        return p.resolve()
    except RuntimeError:
        raise OSError(errno.ELOOP, os.strerror(errno.ELOOP),
                os.fspath(path)) from None


def _under(p: Path, tree: Path, ids: dict):
    """The part of p below tree, or None when p is not inside it.

    By spelling first. Then by identity: `ids` maps the device and
    inode of every existing directory on the way to p to that
    directory, and a tree that is one of them holds p however the
    path spells it. Resolving a path does not fold letter case, so
    on a volume that ignores case (the default on macOS and Windows)
    /Work/LOAM/take.wav is inside a tree at /Work/loam and no
    comparison of names says so."""
    if p.is_relative_to(tree):
        return p.relative_to(tree)
    try:
        st = os.stat(tree)
    except OSError:
        return None
    at = ids.get((st.st_dev, st.st_ino))
    return None if at is None else p.relative_to(at)


def guard_out(path) -> Path:
    """The path guard every writer calls first. Returns the resolved
    path, or raises PermissionError when it lies inside the loam work
    tree and is not a file under render/ (the one directory git
    ignores), so a recording or anything derived from one cannot
    land where it could be committed. Symlinks are resolved before
    the test; paths outside the tree (a temporary directory, another
    project) pass. Nothing is created.

    `render` itself is refused: the ignore rule is `render/`, which
    matches a directory, so in a fresh clone (no render/ yet) a FILE
    of that name at the top of the tree would be untracked and one
    `git add -A` from committed. Only names below it are open, and
    the name is compared as git's rule spells it: `Render/` is not
    render/, even on a volume where it is the same directory.

    Every work tree of this repository is guarded, not only the one
    this copy of loam runs from: the main checkout and each linked
    worktree, wherever it lives (_trees). The innermost tree that
    holds the path decides, and only that tree's own render/ is
    open. A tree holds a path when it is one of the path's
    directories, whatever the spelling (_under)."""
    p = _resolved(path)
    ids = {}
    for a in (p, *p.parents):
        try:
            st = os.stat(a)
        except OSError:
            continue
        ids.setdefault((st.st_dev, st.st_ino), a)
    held = [r for r in (_under(p, t, ids) for t in _trees()) if r is not None]
    if held:
        rel = min(held, key=lambda r: len(r.parts))     # the innermost tree
        if len(rel.parts) < 2 or rel.parts[0] != "render":
            raise PermissionError(
                    f"{rel} is inside the work tree; write under "
                    "render/ or outside the tree")
    return p


def _rate(sr) -> int:
    if float(sr) != int(sr) or int(sr) <= 0:
        raise ValueError(f"sample rate must be a positive integer: {sr}")
    return int(sr)


def _file_rate(sr: int) -> int:
    """A rate read from a file's header, refused outside RATE_MIN to
    RATE_MAX."""
    if not RATE_MIN <= sr <= RATE_MAX:
        raise ValueError(
                f"the file states a sample rate of {sr} Hz; rates from "
                f"{RATE_MIN} to {RATE_MAX} Hz are read")
    return sr


def _signal(x) -> np.ndarray:
    """Samples as float64, (n,) or (n, ch). Integers are refused: an
    int16 buffer cast to float would sit 90 dB over full scale and
    every ruler would read it so without complaint."""
    x = np.asarray(x)
    if x.dtype.kind in "iub":
        raise ValueError(
                f"integer samples ({x.dtype}): the wing works in float "
                "at full scale 1.0; divide PCM by 2 ** (bits - 1) "
                "first (32768.0 for int16)")
    x = np.asarray(x, dtype=np.float64)
    if x.ndim not in (1, 2):
        raise ValueError(f"expected (n,) or (n, ch), got {x.shape}")
    return x


def _sound(x) -> np.ndarray:
    """_signal, and finite: what a filter or a ruler may be handed.
    One NaN through a resampler is a NaN in every sample its filter
    reaches."""
    x = _signal(x)
    if not np.all(np.isfinite(x)):
        raise ValueError("non-finite samples")
    return x


def _dc(planes: np.ndarray) -> np.ndarray:
    """Hann-weighted mean of each channel of (n, ch): the wing's one
    estimate of an offset, shared by condition() and by
    rulers.dc_offset() so that what one removes the other reads as
    gone. The weights sum to one, so a constant comes back whole;
    the taper keeps a low tone cut part-way through a cycle from
    passing for an offset, which a plain mean lets it do."""
    w = np.hanning(len(planes) + 2)[1:-1]
    return w @ planes / w.sum()


def sha12(x) -> str:
    """Twelve hex digits of the sha256 of the samples as little-endian
    float64: the name a source goes by in anything the wing writes.
    The channel count is hashed first, so interleaved stereo cannot
    collide with a mono clip twice as long; (n,) and (n, 1) are the
    same sound and hash the same; -0.0 hashes as 0.0."""
    a = _signal(x)
    ch = 1 if a.ndim == 1 else a.shape[1]
    h = hashlib.sha256(f"{ch}ch".encode())
    h.update(np.ascontiguousarray(a + 0.0, dtype="<f8").tobytes())
    return h.hexdigest()[:12]


# ------------------------------------------------------------- WAV, read

def _wav_end(head: bytes):
    """Byte order of a WAVE file from its first twelve bytes: "<" for
    RIFF, ">" for RIFX (the big-endian form some libraries write),
    None for anything else."""
    if head[8:12] != b"WAVE":
        return None
    return {b"RIFF": "<", b"RIFX": ">"}.get(bytes(head[:4]))


def _chain(buf, pos: int, end: str) -> bool:
    """Whether the bytes from pos to the end of the file are a
    well-formed run of RIFF chunks: four printable characters, a
    size, a body and its pad byte, landing exactly on the end."""
    if pos >= len(buf):
        return False
    while pos + 8 <= len(buf):
        if not all(0x20 <= c <= 0x7E for c in bytes(buf[pos:pos + 4])):
            return False
        size = struct.unpack_from(end + "I", buf, pos + 4)[0]
        pos += 8 + size + (size & 1)
    return pos in (len(buf), len(buf) + 1)


def _wav_parse(buf):
    """Walk the chunks of a WAVE file (bytes or a memory map).
    Returns (end, tag, ch, sr, width, bits, offset, size): end is the
    byte order ("<" or ">") and width the container bytes per sample.

    Unknown chunks are skipped and odd-sized chunks carry a pad byte.
    A data size of 0xFFFFFFFF (a writer that could not seek back,
    such as a pipe) or one that overruns the file means 'to the
    end'. So does a size of 0, unless what follows is itself a
    well-formed run of chunks reaching the end of the file: then the
    data chunk really is empty and the tags after it are not audio.

    The sample width is wBitsPerSample rounded up to whole bytes.
    nBlockAlign is believed only where it can mean something else, a
    WAVE_FORMAT_EXTENSIBLE container wider than its valid bits: a
    plain PCM file whose writer stored a wrong block align (bytes per
    sample instead of per frame is a known one) decodes by its
    bits."""
    end = _wav_end(buf[:12])
    if end is None:
        raise ValueError("not a RIFF or RIFX WAVE file")
    pos, fmt, data = 12, None, None
    while pos + 8 <= len(buf):
        cid = buf[pos:pos + 4]
        size = struct.unpack_from(end + "I", buf, pos + 4)[0]
        body = pos + 8
        if cid == b"fmt " and fmt is None:
            fmt = bytes(buf[body:body + size])
        elif cid == b"data" and data is None:
            if size == 0 and _chain(buf, body, end):
                pass                    # empty, and more chunks follow
            elif size in (0, 0xFFFFFFFF) or body + size > len(buf):
                size = len(buf) - body
            data = (body, size)
        pos = body + size + (size & 1)
    if fmt is None or len(fmt) < 16 or data is None:
        raise ValueError("WAVE file without a fmt and a data chunk")
    tag, ch, sr, _, align, bits = struct.unpack_from(end + "HHIIHH", fmt)
    ext = tag == _WAV_EXT and len(fmt) >= 40
    if ext:
        # the real format tag opens the sub-format GUID, whose first
        # three fields follow the file's byte order
        guid = fmt[24:40]
        if end == "<" and guid[2:] == _GUID_TAIL:
            tag = struct.unpack_from("<H", guid)[0]
        elif end == ">" and (guid[:2] + guid[4:6] + guid[7:8] + guid[6:7]
                + guid[8:]) == _GUID_TAIL:
            tag = struct.unpack_from(">H", guid, 2)[0]
        else:
            tag = 0
    if ch == 0:
        raise ValueError("WAVE fmt chunk with 0 channels")
    _file_rate(sr)
    width = (bits + 7) // 8
    if align % ch == 0 and (width == 0 or (ext and align // ch > width)):
        width = align // ch
    return end, tag, ch, sr, width, bits, data[0], data[1]


def _wav_codec(tag: int, width: int, end: str = "<"):
    """ffmpeg's name for a sample layout this module decodes itself,
    or None for anything that must go through ffmpeg."""
    order = "le" if end == "<" else "be"
    if tag == _WAV_PCM and width in (1, 2, 3, 4):
        return "pcm_u8" if width == 1 else f"pcm_s{8 * width}{order}"
    if tag == _WAV_FLOAT and width in (4, 8):
        return f"pcm_f{8 * width}{order}"
    return None


def _wav_samples(buf, end, tag, ch, width, off, size) -> np.ndarray:
    n = size // (width * ch) * ch       # whole frames only
    if tag == _WAV_FLOAT:
        x = np.frombuffer(buf, f"{end}f{width}", n, off).astype(np.float64)
    elif width == 1:                    # 8-bit WAV is UNSIGNED
        x = (np.frombuffer(buf, np.uint8, n, off) - 128.0) / 128.0
    elif width == 3:
        b = np.frombuffer(buf, np.uint8, 3 * n, off).reshape(-1, 3)
        if end == ">":
            b = b[:, ::-1]
        v = (b[:, 0].astype(np.int32) | (b[:, 1].astype(np.int32) << 8)
                | (b[:, 2].view(np.int8).astype(np.int32) << 16))
        x = v / 8388608.0
    else:
        x = np.frombuffer(buf, f"{end}i{width}", n, off) / float(
                1 << (8 * width - 1))
    return x if ch == 1 else x.reshape(-1, ch)


# ---------------------------------------------------------- ffmpeg, read

def _env() -> dict:
    """The environment ffmpeg runs in: the caller's, without
    FFREPORT. With that variable set ffmpeg writes a log into the
    current directory, outside the path guard, holding the source's
    full path, its tags and the time of day."""
    return {k: v for k, v in os.environ.items() if k != "FFREPORT"}


def _scrub(raw: bytes, hide) -> str:
    """Take the paths in hide out of what a binary printed: each
    becomes the word "input", and what is left of its directory goes
    too. The search is made in BYTES, before the message is decoded:
    a path need not be valid UTF-8, and one that is not decodes to
    replacement characters that no spelling of the path matches."""
    for path in hide:
        full = Path(path).resolve()
        for form in ("file:" + str(full), str(full), str(path)):
            raw = raw.replace(os.fsencode(form), b"input")
        raw = raw.replace(os.fsencode(str(full.parent) + os.sep), b"")
    return raw.decode("utf-8", "replace")


def _run(cmd, ok=(0,), hide=()):
    """Run a binary. On failure the last of its stderr is raised, with
    the paths in `hide` scrubbed BEFORE the text is cut to length (a
    path cut in half can no longer be recognised); `err.stderr` holds
    the whole scrubbed text for callers that match an earlier line."""
    r = subprocess.run(cmd, capture_output=True, check=False, env=_env())
    if r.returncode not in ok:
        text = _scrub(r.stderr, hide)
        err = RuntimeError(
                f"{Path(cmd[0]).name} failed: {text.strip()[-400:]}")
        err.stderr = text
        raise err
    return r


def _src(path) -> str:
    """An input path ffmpeg cannot mistake for an option or a
    protocol."""
    return "file:" + str(Path(path).resolve())


# channel counts behind the layout names ffmpeg prints
_LAYOUTS = {"mono": 1, "stereo": 2, "2.1": 3, "3.0": 3, "3.1": 4,
        "4.0": 4, "quad": 4, "4.1": 5, "5.0": 5, "5.1": 6, "6.0": 6,
        "hexagonal": 6, "6.1": 7, "7.0": 7, "7.1": 8, "octagonal": 8}


def _one_file(fmt: str) -> None:
    """Refuse a container that is a list of OTHER files. ffmpeg
    follows an HLS playlist to any local path it names and an
    ffconcat script to its neighbours, whatever the file is called,
    and would hand back their audio as this file's. A take is the
    samples of one file. fmt is ffmpeg's name for the demuxer it
    chose, a comma-separated list where it has several."""
    names = _INDIRECT.intersection(fmt.split(","))
    if names:
        raise ValueError(
                f"a playlist or script ({sorted(names)[0]}), not a sound "
                "file: it names other files, and only a file's own "
                "samples are read")


def _probe_ffprobe(exe: str, path):
    out = _run([exe, "-v", "error", "-select_streams", "a:0",
            "-show_entries", "stream=codec_name,sample_rate,channels"
            ":format=format_name", "-of", "default=nw=1", _src(path)],
            hide=(path,)).stdout.decode()
    kv = dict(ln.split("=", 1) for ln in out.splitlines() if "=" in ln)
    _one_file(kv.get("format_name", ""))
    if "sample_rate" not in kv:
        raise ValueError("no audio stream found")
    return kv["codec_name"], int(kv["sample_rate"]), int(kv["channels"])


def _probe_stderr(exe: str, path):
    """Rate and channel count from the banner ffmpeg prints for an
    input: the fallback when ffprobe is not installed beside it.
    Nothing is written (ffmpeg stops for want of an output, status
    1), and the call carries the clean flags like every other."""
    err = _run([exe, "-hide_banner", "-nostdin", "-i", _src(path), *_CLEAN],
            ok=(0, 1), hide=(path,)).stderr.decode("utf-8", "replace")
    f = re.search(r"^Input #0, (.+?), from ", err, re.M)
    _one_file(f.group(1) if f else "")
    m = re.search(r"Stream #[^\n]*?Audio: (\w+)[^\n]*?, (\d+) Hz, "
            r"([^,\n]+)", err)
    if m is None:
        raise ValueError("no audio stream found")
    lay = m.group(3).strip()
    n = re.fullmatch(r"(\d+) channels", lay)
    name = lay.split("(")[0]
    if n is None and name not in _LAYOUTS:
        raise MissingBackend(
                f"cannot count the channels of layout {lay!r} without "
                "ffprobe; install it (it ships with ffmpeg)")
    ch = int(n.group(1)) if n else _LAYOUTS[name]
    return m.group(1), int(m.group(2)), ch


def _probe(path):
    """(codec, sr, channels) of the first audio stream. A playlist
    is refused here, before anything is decoded (_one_file)."""
    exe = shutil.which("ffprobe")
    if exe is not None:
        codec, sr, ch = _probe_ffprobe(exe, path)
    else:
        codec, sr, ch = _probe_stderr(need("ffmpeg"), path)
    return codec, _file_rate(sr), ch


def _decode(path):
    """Any container ffmpeg reads -> (x, sr, codec). Raw float32 on a
    pipe, first audio stream, all channels, the file's own rate."""
    exe = need("ffmpeg")
    codec, sr, ch = _probe(path)
    raw = _run([exe, "-nostdin", "-v", "error", "-i", _src(path),
            "-map", "0:a:0", *_CLEAN, "-c:a", "pcm_f32le", "-f", "f32le",
            "-"], hide=(path,)).stdout
    x = np.frombuffer(raw, "<f4", len(raw) // (4 * ch) * ch)
    x = x.astype(np.float64)
    return (x if ch == 1 else x.reshape(-1, ch)), sr, codec


def _head(path) -> bytes:
    with open(path, "rb") as f:
        return f.read(12)


def _rifx_only(tag: int, width: int):
    """A big-endian WAVE this module cannot decode must not go on to
    ffmpeg, which takes RIFX for little-endian and returns the bytes
    unswapped: full-scale noise, or NaN for float, with no error."""
    raise ValueError(
            f"big-endian (RIFX) WAVE with format tag {tag:#06x} and "
            f"{width}-byte samples: only PCM and float are read")


def read(path, to_sr=None, mono: bool = False):
    """Read a sound file -> (x, sr). x is float64, (n,) for one channel
    and (n, ch) for more; sr is the file's own rate unless to_sr asks
    for another, in which case resample() makes it (never ffmpeg).
    mono=True averages the channels first, which is to_mono's default;
    for any other choice read all channels and call to_mono yourself.

    PCM and float WAV are decoded here, little-endian (RIFF) or
    big-endian (RIFX). Everything else, including WAV holding a codec
    (ADPCM, mu-law, MP3), needs the ffmpeg binary and raises
    MissingBackend without it. That path returns float32 precision,
    which holds 24-bit PCM exactly. A file whose header states a rate
    outside 1 kHz to 768 kHz raises ValueError, and so does a
    playlist or a concat script, which holds no sound of its own
    (_one_file)."""
    x = None
    if _wav_end(_head(path)) is not None:
        buf = Path(path).read_bytes()
        end, tag, ch, sr, width, _, off, size = _wav_parse(buf)
        if _wav_codec(tag, width, end) is not None:
            x = _wav_samples(buf, end, tag, ch, width, off, size)
        elif end == ">":
            _rifx_only(tag, width)
    if x is None:
        x, sr, _ = _decode(path)
    if mono:
        x = to_mono(x)
    if to_sr is not None and _rate(to_sr) != sr:
        x, sr = resample(x, sr, to_sr), _rate(to_sr)
    return x, sr


def probe(path) -> dict:
    """What a file holds, without decoding it: dict(codec, sr,
    channels, bits, frames, lossy). codec uses ffmpeg's names
    (pcm_s16le, pcm_f32le, mp3, vorbis, aac, flac; pcm_s16be and its
    kin for a big-endian RIFX file). bits and frames are None where
    the container does not state them cheaply (every non-WAV file).
    lossy is True for any codec that is not PCM or a lossless packer:
    such a source has already been through a perceptual coder, which
    an intake check should say."""
    if _wav_end(_head(path)) is not None:
        # mapped, not read: only the chunk headers are touched
        with open(path, "rb") as f, mmap.mmap(f.fileno(), 0,
                access=mmap.ACCESS_READ) as buf:
            end, tag, ch, sr, width, bits, _, size = _wav_parse(buf)
        codec = _wav_codec(tag, width, end)
        if codec is not None:
            return dict(codec=codec, sr=sr, channels=ch, bits=bits,
                    frames=size // (width * ch), lossy=False)
        if end == ">":
            _rifx_only(tag, width)
    codec, sr, ch = _probe(path)
    return dict(codec=codec, sr=sr, channels=ch, bits=None, frames=None,
            lossy=not codec.startswith(_LOSSLESS))


# ------------------------------------------------------------ WAV, write

def _place(p: Path, fill) -> None:
    """Put a file at p in one step: fill(tmp) writes it beside p under
    a neutral name, and the result is moved onto p. The move gives p
    a new inode, so a path that is a hard link to a file somewhere
    else (inside the work tree, say, where the guard would have
    refused) is replaced and the other name keeps its old bytes; and
    a reader never sees half a file. Something that is not a regular
    file (a device, a pipe) is written in place."""
    p.parent.mkdir(parents=True, exist_ok=True)
    if p.exists() and not p.is_file():
        fill(p)
        return
    tmp = p.with_name(f".{secrets.token_hex(8)}.part")
    try:
        fill(tmp)
        os.replace(tmp, p)
    finally:
        tmp.unlink(missing_ok=True)


def write(path, x, sr: int, bits: int = 16, dither: bool = False,
        over: str = "raise", seed: int = 0) -> dict:
    """Write a WAV. Mono (n,) or stereo (n, 2); bits 16 or 24 is
    integer PCM, 32 is IEEE float. Returns dict(peak, frames, sr,
    channels, bits, clipped, sha12) describing the file AS STORED:
    peak is the linear sample peak a reader will see, and sha12 is
    sha12() of what read() returns for it.

    bits=16 is the default because it is what a game engine and a
    browser both take without question; use 24 for an intermediate
    and 32 to keep samples over full scale.

    dither adds TPDF noise of +-1 step (seeded, so the bytes repeat)
    before rounding to PCM: it turns the signal-dependent distortion
    of rounding into a steady noise a quarter step squared in power.
    Off by default: at 16 bits rounding error sits about 98 dB under
    a full-scale sine, and a writer that adds noise unasked breaks
    byte-for-byte rewrites.

    over says what happens to samples beyond +-1.0:
      "raise"  refuse, naming the peak and the count (the default:
               no hidden gain and no hidden clipping);
      "limit"  hard clip at full scale and report the count in
               `clipped`. A clip, not a limiter: the loudness module
               owns the gentle one;
      "allow"  keep them where the format can (float) and saturate
               where it cannot (PCM never wraps); count in `clipped`.
    +1.0 exactly is not over; in PCM it lands one step under full
    scale.

    The file is written under a temporary name beside its destination
    and moved into place, so a failed write leaves no half file and
    an existing file is replaced, never rewritten in place.

    sr must lie in the span read() accepts, 1 kHz to 768 kHz: a file
    this module wrote is one it reads back."""
    p = guard_out(path)
    sr = _rate(sr)
    if not RATE_MIN <= sr <= RATE_MAX:
        raise ValueError(
                f"cannot write a WAV at {sr} Hz: rates from {RATE_MIN} "
                f"to {RATE_MAX} Hz are written, the span read() accepts")
    x = _signal(x)
    ch = 1 if x.ndim == 1 else x.shape[1]
    if ch not in (1, 2):
        raise ValueError(f"mono or stereo only, got {ch} channels")
    if bits not in (16, 24, 32):
        raise ValueError(f"bits must be 16, 24 or 32, got {bits}")
    if over not in ("raise", "limit", "allow"):
        raise ValueError(f"over must be raise, limit or allow: {over!r}")
    _sound(x)
    flat = x.reshape(-1)
    n_over = int(np.count_nonzero(np.abs(flat) > 1.0))
    if n_over and over == "raise":
        raise ValueError(
                f"{n_over} samples over full scale (peak "
                f"{np.max(np.abs(flat)):.4f}); lower the gain or pass "
                'over="limit" or "allow"')
    if bits == 32:
        if over == "limit":
            flat = np.clip(flat, -1.0, 1.0)
        else:
            n_over = 0                  # float keeps them
        q = flat.astype("<f4")
        body, stored = q.tobytes(), q.astype(np.float64)
        # a float fmt chunk carries cbSize, and a `fact` chunk follows
        fmt = struct.pack("<HHIIHHH", _WAV_FLOAT, ch, sr, sr * ch * 4,
                ch * 4, 32, 0)
        fact = b"fact" + struct.pack("<II", 4, len(x))
    else:
        full = float(1 << (bits - 1))
        v = flat * full
        if dither:
            rng = np.random.default_rng(seed)
            v = v + (rng.random(len(v)) - rng.random(len(v)))
        q = np.clip(np.rint(v), -full, full - 1.0).astype("<i4")
        stored = q / full
        if bits == 16:
            body = q.astype("<i2").tobytes()
        else:
            body = q.view(np.uint8).reshape(-1, 4)[:, :3].tobytes()
        fmt = struct.pack("<HHIIHH", _WAV_PCM, ch, sr,
                sr * ch * bits // 8, ch * bits // 8, bits)
        fact = b""
    if len(body) > 0xFFFFFF00:
        raise ValueError("too long for a WAV file (4 GB)")
    chunks = (b"fmt " + struct.pack("<I", len(fmt)) + fmt + fact
            + b"data" + struct.pack("<I", len(body)) + body
            + b"\x00" * (len(body) & 1))
    blob = b"RIFF" + struct.pack("<I", 4 + len(chunks)) + b"WAVE" + chunks
    _place(p, lambda tmp: tmp.write_bytes(blob))
    shaped = stored if ch == 1 else stored.reshape(-1, ch)
    return dict(
            peak=float(np.max(np.abs(stored))) if len(stored) else 0.0,
            frames=len(x), sr=sr, channels=ch, bits=bits,
            clipped=n_over, sha12=sha12(shaped))


# ------------------------------------------------------------------ rate

@lru_cache(maxsize=16)
def _rs_fir(up: int, down: int) -> np.ndarray:
    """The anti-alias / anti-image filter for a ratio up/down, at the
    upsampled rate, unity gain at DC (resample_poly scales by up)."""
    m = max(up, down)
    h = firwin(2 * RS_HALF * m + 1, RS_CUT / m, window=("kaiser", RS_BETA))
    h.setflags(write=False)
    return h


def resample(x, sr: int, to_sr: int) -> np.ndarray:
    """Change the sample rate by the EXACT ratio to_sr/sr (reduced by
    fractions, so 44100 -> 48000 is 160/147 with no drift), mono or
    (n, ch). Zero phase: an event stays at the same time. The ends see
    silence beyond the clip.

    Length law: ceil(n * to_sr / sr) samples.

    The filter is a Kaiser-windowed sinc (beta 14, -6 dB at 0.94 of
    the lower Nyquist, half-length 112 periods of the lower rate).
    The limits it is held to: within 0.01 dB up to 0.45 of the lower
    rate, and below -100 dB from the lower Nyquist up, so nothing
    folds back above that floor. Measured: 1.5e-6 dB and -138 dB. A
    half-length of 32 periods with the same window is 1.3 dB down at
    0.45 of the lower rate and only 26 dB down at the fold; 96 meets
    both limits (0.001 dB), and 112 leaves room. The band from 0.90
    to 1.00 of the lower Nyquist is the transition and is lost.

    Cost: about 224 multiplies per sample at the higher of the two
    rates whatever the ratio, roughly half a second per minute of
    audio, with no memory beyond the output. A ratio with large terms
    builds a long filter once (160/147 is 35 841 taps, 0.3 MB), so
    the reduced ratio may have no term above RS_TERM_MAX, 16 384:
    every pair of standard rates passes, and two rates that share
    almost no factor (48000 -> 44101 would need 10.8 million taps)
    raise ValueError. Go through a standard rate, or use warp() where
    an effect-grade read will do."""
    x = _sound(x)
    r = Fraction(_rate(to_sr), _rate(sr))
    if r == 1 or len(x) == 0:
        return x.copy()
    if max(r.numerator, r.denominator) > RS_TERM_MAX:
        raise ValueError(
                f"{sr} -> {to_sr} Hz reduces to {r.numerator}/"
                f"{r.denominator}: no term may exceed {RS_TERM_MAX}; "
                "resample through a standard rate")
    h = _rs_fir(r.numerator, r.denominator)
    return resample_poly(x, r.numerator, r.denominator, axis=0, window=h)


@lru_cache(maxsize=4)
def _warp_table(taps: int) -> np.ndarray:
    """The interpolation kernel sinc(u) * kaiser, sampled WARP_Q times
    per zero crossing over u in [-taps/2, taps/2]. Every whole u but
    the centre is set to exactly zero (np.sinc of an integer is 4e-17,
    not 0), so a read head resting on a sample returns that sample
    and nothing else; the ends are among them, so an index clipped to
    the table reads silence. One spare entry lets the linear read
    touch k + 1."""
    half = taps // 2
    u = np.arange(-half * WARP_Q, half * WARP_Q + 1) / WARP_Q
    g = np.sinc(u) * np.kaiser(len(u), WARP_BETA)
    g[::WARP_Q] = 0.0
    g[half * WARP_Q] = 1.0
    g = np.append(g, 0.0)
    g.setflags(write=False)
    return g


def warp(x, sr: int, ratio_curve, taps: int = WARP_TAPS) -> np.ndarray:
    """Play x at a speed that may change over time: tape varispeed.
    Speed 1.5 reads the clip in two thirds of the time and a 1 kHz
    tone comes out at 1.5 kHz; 0.5 is half speed, an octave down. The
    rate stays sr. Mono or (n, ch).

    ratio_curve is one speed, or a 1-D array of speeds spread evenly
    over the OUTPUT (first value at the first output sample, last at
    the last) and joined by straight lines, so a handful of control
    points and one value per output sample are the same call. The
    whole clip is always played: the output is ceil(n / mean speed)
    samples long. Speeds must be positive.

    Each output sample is a windowed-sinc read of the input at the
    read head's fractional position: taps (default 32) zero crossings
    of a Kaiser-windowed sinc, looked up in one table and gathered
    for a block of outputs at a time. Above unity speed the sinc is
    widened by the speed, which lowers its cutoff to the new Nyquist
    so the pitch rise does not fold, and costs taps * speed
    multiplies per sample. At speed 1.0 every tap but one is exactly
    zero and the input comes back sample for sample.

    Measured with 32 taps: a tone up to 0.8 of the cutoff (Nyquist,
    or Nyquist / speed above unity) keeps its level within 0.001 dB
    with every other product below -95 dB; from 0.8 to 1.2 of the
    cutoff is the transition band (a tone at 0.9 leaves an image
    27 dB down); beyond 1.2 the fold is below -90 dB (-91.0 at
    1.22 times the cutoff: the side lobes of the Kaiser window). That
    is an effect-grade interpolator: resample() is the tool for a
    clean fixed ratio. A minute at 48 kHz takes about two seconds and
    about 150 MB."""
    x = _sound(x)
    _rate(sr)
    r = np.atleast_1d(np.asarray(ratio_curve, dtype=np.float64))
    if (r.ndim != 1 or len(r) == 0 or not np.all(np.isfinite(r))
            or np.any(r <= 0.0)):
        raise ValueError("ratio_curve must be positive: one speed or "
                "a 1-D array of speeds")
    if taps < 4 or taps % 2:
        raise ValueError(f"taps must be even and at least 4: {taps}")
    n = len(x)
    if n == 0:
        return x.copy()
    if len(r) == 1:
        m = int(np.ceil(n / r[0] - 1e-9))
        speed = np.full(m, r[0])
        pos = np.arange(m) * r[0]
    else:
        mean = float(np.sum(0.5 * (r[1:] + r[:-1])) / (len(r) - 1))
        m = int(np.ceil(n / mean - 1e-9))
        speed = np.interp(np.linspace(0.0, 1.0, m),
                np.linspace(0.0, 1.0, len(r)), r)
        pos = np.concatenate(([0.0], np.cumsum(speed[:-1])))
    half = taps // 2
    span = int(np.ceil(half * max(1.0, float(speed.max()))))
    j = np.arange(-span + 1, span + 1)
    table = _warp_table(taps)
    top = taps * WARP_Q
    pad = np.zeros((span + 1,) + x.shape[1:])
    xp = np.concatenate([pad, x, pad])
    last = len(xp) - 1
    out = np.empty((m,) + x.shape[1:])
    for a in range(0, m, WARP_BLOCK):
        p = pos[a:a + WARP_BLOCK]
        i = np.floor(p).astype(np.int64)
        # sinc cutoff re the input Nyquist: lowered above unity speed
        cut = np.minimum(1.0, 1.0 / speed[a:a + WARP_BLOCK])
        u = (j - (p - i)[:, None]) * cut[:, None]
        k = np.clip((u + half) * WARP_Q, 0.0, top)
        k0 = k.astype(np.int64)
        w = k - k0
        g = table[k0] * (1.0 - w) + table[k0 + 1] * w
        g /= g.sum(axis=1, keepdims=True)       # unity gain at DC
        seg = xp[np.clip(i[:, None] + j + span + 1, 0, last)]
        out[a:a + WARP_BLOCK] = np.einsum("bt,bt...->b...", g, seg)
    return out


# ----------------------------------------------------------- small edits

def to_mono(x, how: str = "mean") -> np.ndarray:
    """Fold channels to one, explicitly. "mean" averages every
    channel (the default: it is the only choice that treats all of
    them alike); "left" and "right" take channel 0 or 1 (a stereo
    recorder with one live capsule); "mid" is (L + R) / 2 of the
    first two channels whatever else follows. A 1-D input comes back
    as a float64 copy. Correlated channels keep their level and
    uncorrelated ones drop about 3 dB: no gain is added to hide it."""
    x = _signal(x)
    if how not in ("mean", "left", "right", "mid"):
        raise ValueError(f"how must be mean, left, right or mid: {how!r}")
    if x.ndim == 1:
        return x.copy()
    if how == "mean":
        return x.mean(axis=1)
    if how == "left":
        return x[:, 0].copy()
    if x.shape[1] < 2:
        raise ValueError(f'"{how}" needs two channels')
    return x[:, 1].copy() if how == "right" else 0.5 * (x[:, 0] + x[:, 1])


def gain_db(x, db: float) -> np.ndarray:
    """Scale by db decibels (20 log10 amplitude): +6.02 doubles."""
    return _signal(x) * 10.0 ** (db / 20.0)


def _ramp(n: int) -> np.ndarray:
    """Raised cosine from exactly 0 towards 1 over n samples."""
    return 0.5 - 0.5 * np.cos(np.pi * np.arange(n) / n)


def condition(x, sr: int, dc: bool = True, trim_db=None,
        pad_s: float = 0.0, fade_in_s: float = 0.003,
        fade_out_s: float = 0.01) -> np.ndarray:
    """Make a clip safe to place: no offset, no ragged ends. In order:

    dc        subtract each channel's offset, taken over the WHOLE
              input (the offset belongs to the recorder, and the
              quiet stretches measure it best). The offset is the
              Hann-weighted mean rulers.dc_offset() reads, not the
              plain mean: a clean 50 Hz tone a quarter second long
              and cut mid-cycle has a plain mean of 0.0127, and
              subtracting that would ADD an offset at -37.9 dBFS to
              a clip that had none. On by default: an offset costs
              headroom and clicks at both ends.
    trim_db   keep from the first to the last sample within trim_db
              of the peak (negative dB, e.g. -50); None, the default,
              keeps everything, because where a sound begins is a
              judgement the caller should make on purpose.
    fades     raised-cosine in and out. 3 ms in is shorter than a
              plosive's burst yet long enough to hide a cut; 10 ms
              out, because an ending is less sharply heard than an
              onset. With a fade above zero the first or last sample
              is exactly 0.0. A fade longer than the clip is cut to
              the clip.
    pad_s     seconds of digital silence added at both ends, after
              the fades.

    Level is otherwise untouched. Mono or (n, ch); returns a copy."""
    y = np.array(_sound(x), dtype=np.float64)
    sr = _rate(sr)
    if dc and len(y):
        y -= _dc(y.reshape(len(y), -1)).reshape(y.shape[1:])
    if trim_db is not None and len(y):
        if trim_db > 0:
            raise ValueError(f"trim_db is dB below the peak: {trim_db}")
        env = np.abs(y) if y.ndim == 1 else np.abs(y).max(axis=1)
        keep = np.flatnonzero(env >= env.max() * 10.0 ** (trim_db / 20.0))
        y = y[keep[0]:keep[-1] + 1]
    n = len(y)
    a = min(int(round(fade_in_s * sr)), n)
    b = min(int(round(fade_out_s * sr)), n)
    shape = (-1,) + (1,) * (y.ndim - 1)
    if a > 0:
        y[:a] *= _ramp(a).reshape(shape)
    if b > 0:
        y[n - b:] *= _ramp(b)[::-1].reshape(shape)
    k = int(round(pad_s * sr))
    if k > 0:
        z = np.zeros((k,) + y.shape[1:])
        y = np.concatenate([z, y, z])
    return y


# ---------------------------------------------------------------- codecs

def _lag(ref: np.ndarray, y: np.ndarray, max_lag: int) -> int:
    """Samples by which y trails ref (negative when it leads): the
    peak of their cross-correlation within +-max_lag."""
    from scipy.fft import irfft, next_fast_len, rfft
    nfft = next_fast_len(len(ref) + len(y), real=True)
    c = irfft(rfft(y, nfft) * np.conj(rfft(ref, nfft)), nfft)
    max_lag = min(max_lag, nfft // 2 - 1)
    lags = np.concatenate([np.arange(max_lag + 1), np.arange(-max_lag, 0)])
    return int(lags[np.argmax(c[lags])])


def _ffmpeg_encode(src: Path, out: Path, args) -> None:
    _run([need("ffmpeg"), "-nostdin", "-v", "error", "-y", "-i",
            _src(src), *_CLEAN, "-flags:a", "+bitexact", *args, str(out)],
            hide=(src, out))


def _kbit(codec: str, rate: int, ch: int, kbit) -> int:
    """The bitrate an encode is made at, kbit/s in all: the default
    for the codec, the rate and the channel count when kbit is None,
    and for mp3 the nearest bitrate the format can state.

    An mp3 frame states one of fourteen bitrates, and which fourteen
    depends on the rate: 8 to 64 kbit/s at 8 to 12 kHz, 8 to 160 at
    16 to 24 kHz, 32 to 320 from 32 kHz. LAME moves any other
    request to the nearest of them (the lower of two equally near)
    without a word, so the same is done here first, and what
    encode() reports is what the file holds: 96 kbit/s asked of an
    8 kHz clip is a 64 kbit/s stream.

    Vorbis is a variable-rate coder and takes the figure as a
    target; libvorbis refuses a target outside what it has tuned
    for the rate, which under 16 kHz ends at 40 kbit/s per channel
    (8 kHz) or 48 (11.025 and 12 kHz). Hence the lower default
    there."""
    if kbit is None:
        if codec == "mp3":
            kbit = MP3_KBIT * ch
        else:
            kbit = next(k for top, k in VORBIS_KBIT
                    if top is None or rate < top) * ch
    kbit = int(kbit)
    if kbit <= 0:
        raise ValueError(f"kbit must be a positive bitrate: {kbit}")
    if codec == "mp3":
        table = next(t for top, t in _MP3_KBIT if rate <= top)
        kbit = min(table, key=lambda b: (abs(b - kbit), b))
    return kbit


def encode(path_out, x, sr: int, codec: str = "mp3", kbit=None,
        to_sr=None, over: str = "raise") -> dict:
    """Encode to mp3 (libmp3lame) or Ogg Vorbis (libvorbis) with the
    ffmpeg binary. Returns dict(secs, bytes, codec, kbit, sr, delay_s,
    frames, sha12, peak_db): like write()'s, a report with no path in
    it, so it can be logged.

    secs     duration of the SOURCE, len(x) / sr: the length a player
             should be told, whatever padding the codec adds.
    delay_s  how far the decoded file trails the source, measured by
             decoding the file just written and cross-correlating it
             with what went in. ffmpeg's decoder honours the gapless
             header of an mp3 and the granule positions of Ogg, so
             this is normally 0.0; a decoder that ignores them plays
             an mp3 about 1105 samples late. It is a statement about
             ffmpeg's decoder, not about every player.
    frames   samples the decoder returns, at `sr`.
    sha12    sha12 of the source samples.
    peak_db  true peak of the DECODED file in dBTP
             (loud.true_peak_db of what ffmpeg's decoder returns, at
             `sr`): the peak a player will reproduce, and the place
             to hold a delivery file to its ceiling. A lossy coder
             keeps the spectrum and not the waveform, so a master
             pressed against a ceiling comes back over it: white
             noise limited to -1.00 dBTP decodes at +0.58 from mp3
             at 96 kbit/s, +0.12 at 64 and +0.49 from Vorbis at 80,
             while a steady tone at -1.00 comes back at -1.44 and
             -0.82 (tools/test_mic_files.py:
             test_encode_reports_the_peak_of_its_own_decode). The
             decode is float and is not clipped, so the figure can
             pass 0.
    kbit     total bitrate in kbit/s, as the file holds it. None
             picks 96 per channel for mp3 and 80 per channel for
             Vorbis: rates at which the tone-plus-noise control in
             the tests decodes with a correlation of 0.99 against
             the source. Under 16 kHz the Vorbis default is 40 per
             channel, the most libvorbis takes at 8 kHz. For mp3 the
             figure is moved to the nearest bitrate the format has
             at that rate (_kbit), so the report states the stream
             and not the request: at 8 to 12 kHz an mp3 holds 64
             kbit/s at most, at 16 to 24 kHz 160. For Vorbis it is
             the target of a variable-rate coder, and `bytes` is
             what came of it; a target libvorbis does not take at
             the rate raises ValueError.
    to_sr    resample first with resample(); ffmpeg is never allowed
             to. mp3 holds only 8 to 48 kHz in nine steps and raises
             on anything else.
    over     as in write(): lossy decoding overshoots on its own, so
             leave headroom rather than relying on "limit", and read
             peak_db to see how much was needed.

    The file is made through a temporary directory, never a pipe: on
    a pipe the mp3 muxer cannot seek back to write the header that
    carries the encoder delay. No tags are written. What cannot be
    avoided is the encoder naming itself. An mp3 holds an "Info"
    frame with the muxer string "Lavf lame", and the LAME library
    writes its own version ("LAME3.100") into the padding of its
    frames. An Ogg Vorbis file holds the vendor string "ffmpeg" and
    one comment, "encoder=Lavc libvorbis". None of these is a date,
    a path or a name; the mp3 does state which LAME made it."""
    p = guard_out(path_out)
    sr = _rate(sr)
    x = _sound(x)
    if codec not in ("mp3", "vorbis"):
        raise ValueError(f'codec must be "mp3" or "vorbis": {codec!r}')
    need("ffmpeg", "libmp3lame" if codec == "mp3" else "libvorbis")
    if len(x) == 0:
        raise ValueError("nothing to encode")
    rate = sr if to_sr is None else _rate(to_sr)
    if codec == "mp3" and rate not in _MP3_RATES:
        raise ValueError(f"mp3 cannot hold {rate} Hz; pass to_sr= one "
                f"of {_MP3_RATES}")
    y = resample(x, sr, rate)
    ch = 1 if y.ndim == 1 else y.shape[1]
    kbit = _kbit(codec, rate, ch, kbit)
    if codec == "mp3":
        name, args = "out.mp3", ("-c:a", "libmp3lame", "-id3v2_version",
                "0", "-write_xing", "1", "-f", "mp3")
    else:
        name, args = "out.ogg", ("-c:a", "libvorbis", "-f", "ogg")
    with tempfile.TemporaryDirectory() as d:
        src, out = Path(d) / "in.wav", Path(d) / name
        write(src, y, rate, bits=32, over=over)
        try:
            _ffmpeg_encode(src, out, ("-b:a", f"{kbit}k", *args))
        except RuntimeError as e:
            full = getattr(e, "stderr", str(e))
            if codec == "vorbis" and "encoder setup failed" in full:
                raise ValueError(
                        f"libvorbis does not take {kbit} kbit/s for {ch} "
                        f"channel(s) at {rate} Hz; pass another kbit "
                        "(kbit=None picks one it takes)") from None
            raise
        dec, dec_sr, _ = _decode(out)
        if dec_sr != rate:
            raise ValueError(f"{codec} at {kbit} kbit/s cannot hold "
                    f"{rate} Hz (the encoder chose {dec_sr}); pass to_sr")
        size = out.stat().st_size
        _place(p, lambda tmp: shutil.copyfile(out, tmp))
    # the first channel carries the timing (a mean can cancel)
    delay = _lag(to_mono(y, "left"), to_mono(dec, "left"),
            max_lag=rate // 4)
    # imported here because loud imports this module
    from . import loud
    return dict(secs=len(x) / sr, bytes=size, codec=codec,
            kbit=kbit, sr=rate, delay_s=delay / rate,
            frames=len(dec), sha12=sha12(x),
            peak_db=loud.true_peak_db(dec, rate))


def _both_ways(sos: np.ndarray, y: np.ndarray) -> np.ndarray:
    """A filter run forwards and backwards over y: zero phase. The
    ends are padded by reflection as scipy pads them (nine samples a
    section and three more), or by what the clip has when it is
    shorter than that, so a clip of any length comes back at its own
    length."""
    if len(y) == 0:
        return y.copy()
    pad = min(3 * (2 * len(sos) + 1), len(y) - 1)
    return sosfiltfilt(sos, y, padlen=pad)


def phone_channel(x, sr: int, hp_hz=120.0, lp_hz=7200.0,
        aac_kbps=48) -> np.ndarray:
    """Make a clean mono signal resemble a phone take: band-limit it,
    then send it through an AAC encoder and back. This is the
    capture side, a sound RECORDED by a phone; what a phone's
    speaker does to a sound played through it is another matter
    (the small-speaker profiles of loud.py). For building test
    controls, so an analysis is tried on what a phone actually
    delivers. Returns the same rate and the same length, time-aligned
    with the input (the codec's delay is found by cross-correlation
    and removed), so labels made on the clean signal still apply.

    hp_hz     high-pass corner, default 120 Hz: a phone microphone
              and its wind filter leave little below that.
    lp_hz     low-pass corner, default 7200 Hz: the top of a wideband
              voice channel. Skipped when it is not below Nyquist.
    aac_kbps  bitrate of the mono AAC round trip, default 48, the
              low end of what voice-memo recorders use. None skips
              the codec (and the need for ffmpeg).

    Both filters are Butterworth run forwards and backwards: zero
    phase, -6 dB at the corner, 24 dB/octave below and 48 dB/octave
    above. None skips a filter. A rate AAC cannot hold is taken to
    48 kHz for the codec and back with resample()."""
    x = _sound(x)
    sr = _rate(sr)
    if x.ndim != 1:
        raise ValueError("phone_channel is mono: call to_mono first")
    y = x.copy()
    if hp_hz is not None:
        y = _both_ways(butter(2, hp_hz, "high", fs=sr, output="sos"), y)
    if lp_hz is not None and lp_hz < 0.5 * sr:
        y = _both_ways(butter(4, lp_hz, "low", fs=sr, output="sos"), y)
    if aac_kbps is None or len(y) == 0:
        return y
    need("ffmpeg", "aac")
    rate = sr if sr in _AAC_RATES else 48000
    z = resample(y, sr, rate)
    with tempfile.TemporaryDirectory() as d:
        src, out = Path(d) / "in.wav", Path(d) / "out.aac"
        write(src, z, rate, bits=32, over="allow")
        _ffmpeg_encode(src, out, ("-c:a", "aac", "-b:a",
                f"{int(aac_kbps)}k", "-ac", "1", "-f", "adts"))
        dec, dec_sr, _ = _decode(out)
    if dec_sr != rate:
        raise ValueError(f"AAC at {aac_kbps} kbit/s cannot hold {rate} Hz")
    lag = _lag(z, dec, max_lag=rate // 4)
    dec = dec[lag:] if lag >= 0 else np.concatenate([np.zeros(-lag), dec])
    dec = resample(dec, rate, sr)
    out_x = np.zeros(len(x))
    k = min(len(x), len(dec))
    out_x[:k] = dec[:k]
    return out_x
