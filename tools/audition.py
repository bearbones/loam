"""Audition — a blind listening page built from a manifest.

    python3 tools/audition.py build MANIFEST --out DIR [--pool DIR]
            [--seed N] [--codec mp3|vorbis]
    python3 tools/audition.py join EXPORT KEY [--readings JSON] [--json]

A ruler says what a sound measures; only a listener says how it
sounds. build() turns a manifest (a question, a mode, and sounds
named by their sha12) into three things under one directory:

    page/index.html   the page: one file, its sounds inside it
    page/media/       the same sounds as files, under neutral ids
    key.json          private: which id is which sound, and the gains

The page plays the sounds, hides which is which, takes the verdict
the mode calls for and hands it back as a JSON file. join() sets
that file beside the key, and stats() says how far to believe it.

Modes. "rank": every sound on one screen, to be put in order. "abx":
two sounds A and B and an unknown X that is one of them, ABX_TRIALS
times. "yesno": one sound at a time, and a yes or a no.

A sound is named by files.sha12 and looked up in a pool: the WAV
files of one directory, or (x, sr) pairs handed to build(). No file
name and no path is in the manifest, the page, the key or the
verdicts. The page and its media carry ids (s01, s02, ...) dealt by
the seed; the key is the only place an id meets a sha12.

What build() does to the sounds, all of it stated in the key: one
gain per item so that all read alike on the ruler the manifest names
(_levels), and one hidden copy of one item, which is the listener
checked against themselves (_deal). What it refuses, before writing
anything: items that cannot be matched under the true-peak ceiling;
an item that is, by corr(), a copy of a recording the manifest lists
as private; the role "reference" in a question about identity; text
for the page that would carry a source's name there (_leak); and an
output directory that is not empty, whose key verdicts may still be
waiting for.

The page's script is thin on purpose: every trial is dealt here and
travels in the page, and exported() is the verdict file the page
writes, in Python, which the tests hold the script to. The deal is
seeded by the manifest itself as well as by the seed (_rng), so one
page's key says nothing about another's.
"""

import argparse
import base64
import hashlib
import json
import math
import os
import re
import sys
import unicodedata
from pathlib import Path

import numpy as np
from scipy.ndimage import maximum_filter1d
from scipy.signal import butter, fftconvolve, sosfiltfilt

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from loam.mic import files, loud, phone  # noqa: E402

FORMAT = "audition/1"               # the manifest
KEY_FORMAT = "audition-key/1"
PAGE_FORMAT = "audition-page/1"     # the data inside the page
VERDICT_FORMAT = "audition-verdicts/1"

MODES = ("rank", "abx", "yesno")
ROLES = ("candidate", "anchor", "reference", "reject_pick", "foil")
KINDS = ("identity", "artefact")    # the first is the default
# the rulers a manifest may name: each reads LUFS and follows a gain
# decibel for decibel
RULERS = {"integrated": loud.integrated, "short": loud.short_loud,
        "event": loud.event_energy}
MATCH = dict(ruler="short", tol_lu=0.5, peak_dbtp=-1.0, target=None)
ANSWERS = ("Yes", "No")             # yesno: the two buttons
ABX_TRIALS = 16                     # 12 right of 16: binom_tail 0.038
TRIALS_MAX = 64
ITEMS = dict(rank=(2, 12), abx=(2, 2), yesno=(1, 48))
GAIN_STEP_DB = 0.001                # gains are stated, and applied, to this

# corr(): a copy reads 0.95 and up, twelve other takes of the same
# voice 0.31 at most (test_corr_tells_a_copy_from_another_take), and
# the bound sits between
CORR_MAX = 0.6
CORR_FLOOR = 1e-6       # windows this far under the loudest are not judged
CORR_BAND_HZ = (300.0, 3400.0)      # both sounds are read through this band
CORR_BLOCK_S = 0.05     # the stretch of sound that gets a lag of its own
CORR_DRIFT = 0.005      # how far that lag may move, per unit of time passed
CORR_ENV_S = 0.01       # the envelopes that say where to look: their step
CORR_NEAR_S = 0.03      # and how far from their best fit a block may lie

# The phone-speaker switch of the page: phone.BIQUADS, the typical
# phone curve as a second-order high-pass and low-pass (corner in Hz,
# Q as a linear quality factor) and a gain, fitted as the digital
# filters a browser runs at 44.1 and 48 kHz. The numbers are written
# in loam.mic.phone and nowhere else; the page reads them from its
# data and runs them at the rate of the listener's audio output.
PHONE_TOGGLE = phone.BIQUADS

PAGE_DIR, MEDIA_DIR, PAGE_NAME, KEY_NAME = ("page", "media", "index.html",
        "key.json")
CODECS = {None: ("wav", "audio/wav", None),
        "mp3": ("mp3", "audio/mpeg", "libmp3lame"),
        "vorbis": ("ogg", "audio/ogg", "libvorbis")}

_KEYS = ("format", "mode", "kind", "question", "answers", "match", "items",
        "private", "corr_max", "trials", "seed")
_HEX12 = re.compile(r"[0-9a-f]{12}\Z")
_EXTS = ("wav", "w64", "aif", "aiff", "ogg", "oga", "mp3", "m4a", "3gp",
        "amr", "wma", "flac", "opus", "aac", "webm", "caf", "mp4", "mov",
        "mka", "npy", "npz")
# what a path looks like in a sentence, and what to call it. A slash
# with a letter or a digit before it ("yes/no", "24/7") or a space
# after it ("either / or") is not one
_PATHISH = (
    (re.compile(r"\\"), "a backslash"),
    (re.compile(r"(?<!\w)/\S|~\S*/"), "a path"),
    (re.compile(rf"\.(?:{'|'.join(_EXTS)})(?!\w)", re.I),
        "the extension of a sound file"),
)


# ------------------------------------------------------------- manifest

def _load(doc, what: str) -> dict:
    """A JSON object given as a dict, or as a file to read."""
    if isinstance(doc, dict):
        return doc
    try:
        doc = json.loads(Path(doc).read_text(encoding="utf-8"))
    except ValueError:
        raise ValueError(f"{what} is not JSON") from None
    if not isinstance(doc, dict):
        raise ValueError(f"{what} is not a JSON object")
    return doc


def _number(v, what: str, lo: float, hi: float) -> float:
    if isinstance(v, bool) or not isinstance(v, (int, float)) \
            or not lo <= v <= hi:
        raise ValueError(f"{what} must be a number from {lo:g} to {hi:g}")
    return float(v)


def _plan(m: dict) -> dict:
    """The manifest, checked and with its defaults filled in. A
    message names an item by its place in the list and never repeats
    text from the manifest, which may be the very name that should
    not travel."""
    if m.get("format") != FORMAT:
        raise ValueError(f'the manifest must state "format": "{FORMAT}"')
    if set(m) - set(_KEYS):
        raise ValueError(
                f"the manifest holds {len(set(m) - set(_KEYS))} key(s) "
                f"{FORMAT} does not have; it has: {', '.join(_KEYS)}")
    mode, kind = m.get("mode"), m.get("kind", KINDS[0])
    if mode not in MODES:
        raise ValueError(f"mode must be one of: {', '.join(MODES)}")
    if kind not in KINDS:
        raise ValueError(f"kind must be one of: {', '.join(KINDS)}")
    answers, match = m.get("answers", ANSWERS), m.get("match", {})
    texts = [m.get("question"), *(answers if isinstance(answers,
        (list, tuple)) else ())]
    if len(texts) != 3 or not all(isinstance(t, str) and t.strip()
            for t in texts):
        raise ValueError("question must be a sentence, and answers (if "
                "given) two labels")
    match = dict(MATCH, **match) if isinstance(match, dict) else {}
    if set(match) != set(MATCH) or not isinstance(match["ruler"], str) \
            or match["ruler"] not in RULERS:
        raise ValueError("match holds ruler (one of: "
                f"{', '.join(RULERS)}), tol_lu, peak_dbtp and target")
    match["tol_lu"] = _number(match["tol_lu"], "match.tol_lu", 0.01, 20.0)
    match["peak_dbtp"] = _number(match["peak_dbtp"], "match.peak_dbtp",
            -60.0, 0.0)
    if match["target"] is not None:
        match["target"] = _number(match["target"], "match.target",
                -100.0, 0.0)
    items = m.get("items")
    lo, hi = ITEMS[mode]
    if not isinstance(items, list) or not lo <= len(items) <= hi:
        raise ValueError(f"{mode} takes {lo} to {hi} items")
    for i, it in enumerate(items, 1):
        if not isinstance(it, dict) or set(it) != {"src", "role"}:
            raise ValueError(f"item {i} must hold src and role, and "
                    "nothing else")
        if not isinstance(it["src"], str) or not _HEX12.match(it["src"]):
            raise ValueError(f"item {i}: src must be the twelve hex "
                    "digits files.sha12 gives its sound")
        if it["role"] not in ROLES:
            raise ValueError(f"item {i}: role must be one of: "
                    f"{', '.join(ROLES)}")
        if it["role"] == "reference" and kind == "identity":
            raise ValueError(
                    f"item {i} is a reference, the untreated original, "
                    "and the question is about identity: a listener who "
                    "has just heard the original answers from memory of "
                    'it. State "kind": "artefact" if the question is '
                    "about damage, or leave the reference out")
    srcs = [it["src"] for it in items]
    if len(set(srcs)) != len(srcs):
        raise ValueError("one sound is listed twice: the hidden copy is "
                "the tool's to add")
    if [it["role"] for it in items].count("anchor") > 1:
        raise ValueError("more than one anchor")
    private = m.get("private", [])
    if not isinstance(private, list) or not all(
            isinstance(h, str) and _HEX12.match(h) for h in private):
        raise ValueError("private must be a list of sha12")
    trials = m.get("trials", ABX_TRIALS)
    if "trials" in m and mode != "abx":
        raise ValueError("trials belongs to abx")
    if isinstance(trials, bool) or not isinstance(trials, int) \
            or not 1 <= trials <= TRIALS_MAX:
        raise ValueError(f"trials must be a whole number, 1 to {TRIALS_MAX}")
    seed = m.get("seed", 0)
    if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
        raise ValueError("seed must be a whole number, 0 or more")
    return dict(mode=mode, kind=kind, question=texts[0].strip(),
            answers=[t.strip() for t in texts[1:]], match=match,
            items=[dict(it) for it in items], private=list(private),
            corr_max=_number(m.get("corr_max", CORR_MAX), "corr_max",
                0.0, 1.0),
            trials=trials, seed=seed)


def _pool(pool) -> tuple:
    """({sha12: (x, sr)}, names). pool is a directory, whose WAV files
    are read (and only those: the reader that needs no backend), or
    (x, sr) pairs already in memory. names are those files' names,
    for _leak; pairs have none."""
    if not isinstance(pool, (str, os.PathLike)):
        return {files.sha12(x): (np.asarray(x, dtype=np.float64), int(sr))
                for x, sr in pool}, []
    names = sorted(p.name for p in Path(pool).iterdir()
            if p.name.lower().endswith(".wav"))
    sounds = {}
    for i, name in enumerate(names):
        try:
            x, sr = files.read(Path(pool) / name)
        except (OSError, ValueError, RuntimeError) as e:
            raise ValueError(f"WAV {i + 1} of the pool (in name order) "
                    f"cannot be read: {_why(e)}") from None
        sounds.setdefault(files.sha12(x), (x, sr))
    return sounds, names


def _leak(text: str, names, hashes):
    """What in a text meant for the page would carry a source there,
    or None: something shaped like a path, a sound file's extension,
    the name of a WAV file of the pool (whole, or without its
    extension when that leaves three characters or more) as a word
    of its own in any letter case, or the sha12 of a sound of the
    manifest. The text and the names are compared in one Unicode
    form (NFKC), so a name a file system stores decomposed is found
    however it was typed."""
    def plain(t):
        return unicodedata.normalize("NFKC", t).casefold()

    low = plain(text)
    for rx, what in _PATHISH:
        if rx.search(low):
            return what
    names = [plain(n) for n in names]
    words = {n: "the name of a file in the pool" for n in names}
    words.update({Path(n).stem: "the name of a file in the pool"
            for n in names if len(Path(n).stem) >= 3})
    words.update({h: "the sha12 of a sound" for h in hashes})
    for word, what in sorted(words.items()):
        if re.search(rf"(?<!\w){re.escape(word)}(?!\w)", low):
            return what
    return None


# ----------------------------------------------------- the private bound

def _slide(t: np.ndarray, s: np.ndarray) -> tuple:
    """(c, zero): t at every place along s that leaves half of t or
    more over it. c is their inner product over the norm of t times
    the norm of the stretch of s under it; c[zero] is t at the start
    of s."""
    m = len(t)
    pad = np.zeros(m // 2)
    s = np.concatenate([pad, s, pad])
    dot = fftconvolve(s, t[::-1], mode="valid")
    run = np.concatenate([[0.0], np.cumsum(s * s)])
    e_s = run[m:] - run[:-m]
    e_s = np.maximum(e_s, CORR_FLOOR * e_s.max())
    return dot / np.sqrt(float(t @ t) * e_s), len(pad)


def _ncc(t: np.ndarray, s: np.ndarray, sr: int) -> float:
    """corr() for one channel each, t no longer than s, both through
    the band already: the larger of two readings.

    Whole: the largest |c| of _slide, one lag for all of t.

    By blocks: t is cut into blocks of CORR_BLOCK_S and each takes a
    lag of its own, which may differ from the lag of the block before
    by one sample and CORR_DRIFT of a block. The reading is the
    largest sum, over every such run of lags, of the blocks' inner
    products, over the norm of t times the norm of s under it. The
    lags tried lie within CORR_NEAR_S, and the drift over half of t,
    of where the two envelopes (RMS over CORR_ENV_S) fit best."""
    if len(t) == 0 or not t.any() or not s.any():
        return 0.0
    whole = min(1.0, float(np.max(np.abs(_slide(t, s)[0]))))
    b, h = round(CORR_BLOCK_S * sr), round(CORR_ENV_S * sr)
    n = len(t) // max(b, 1) * b
    if h < 1 or n < 4 * b or not t[:n].any():
        return whole
    env = [np.sqrt(np.add.reduceat(x * x, np.arange(0, len(x) - h + 1, h)))
            for x in (t, s)]
    c, zero = _slide(*env)
    w = int(CORR_NEAR_S * sr + CORR_DRIFT * len(t) / 2)
    lo = (int(np.argmax(c)) - zero) * h - w     # the first lag tried
    near = np.zeros(n + 2 * w)                  # s from there on
    i, j = max(lo, 0), min(lo + len(near), len(s))
    if j > i:
        near[i - lo:j - lo] = s[i:j]
    run = np.concatenate([[0.0], np.cumsum(near * near)])
    e_s = run[n:] - run[:2 * w + 1]
    if e_s.max() <= 0.0:
        return whole
    norm = np.sqrt(float(t[:n] @ t[:n]) * np.maximum(e_s,
        CORR_FLOOR * e_s.max()))
    reach = 2 * (1 + math.ceil(CORR_DRIFT * b)) + 1
    best = np.zeros((2, 2 * w + 1))             # by polarity, by lag
    for k in range(0, n, b):
        dot = fftconvolve(near[k:k + b + 2 * w], t[k:k + b][::-1],
                mode="valid") / norm
        best = maximum_filter1d(best, reach, axis=1, mode="constant",
                cval=-np.inf) + np.stack([dot, -dot])
    return max(whole, min(1.0, float(best.max())))


def _band(x: np.ndarray, sr: int) -> np.ndarray:
    """x through CORR_BAND_HZ, without delay (second order, run both
    ways); the upper edge stays under 0.45 of the rate."""
    lo, hi = CORR_BAND_HZ[0], min(CORR_BAND_HZ[1], 0.45 * sr)
    if hi <= lo or len(x) < 32:
        return x
    return sosfiltfilt(butter(2, [lo, hi], "band", fs=sr, output="sos"), x,
            axis=0)


def corr(a, sr_a: int, b, sr_b: int) -> float:
    """How much of one sound is the other, 0 to 1: a normalised
    cross-correlation, the shorter sound slid along the longer. The
    sign is dropped, so a copy with its polarity turned reads as a
    copy.

    Both are read at the lower of the two rates (files.resample takes
    the other down) and through CORR_BAND_HZ, 300 Hz to 3.4 kHz, so
    that what one of them carries outside the band of a voice does
    not count; every channel of one against every channel of the
    other, largest kept; at least half of the shorter sound overlaps
    the longer at every place tried. The reading is the larger of
    two (_ncc): with one lag for the whole of the shorter sound, and
    with a lag for every CORR_BLOCK_S of it that may drift by
    CORR_DRIFT, which follows a copy played a little fast or slow.

    1.0 is a copy: at any gain, at another rate, cut out of the
    longer sound or padded. Measured on the tests' speech-like
    sounds of 1.6 s (test_corr_tells_a_copy_from_another_take): a
    16-bit copy at -9 dB, the middle third and a copy at 16 kHz
    all 1.0000; a copy through a 300 Hz to 3.4 kHz band 0.995; a
    recording with a 30 Hz rumble 5 dB over the voice against its
    own 75 Hz high-pass 1.0000; the same take played 0.5 % fast or
    slow 0.95, and a take of 6 s likewise; played 1 % fast 0.77 and
    6 % fast 0.18; twelve other takes of the same voice 0.31 at
    most; noise 0.06.

    Register: a second or more of sound with a moving pitch. A
    click correlates with any click, a steady tone with any tone
    near it, and a sound of 0.4 s read 0.81 against another take of
    its own voice. Two takes that open on the same syllable at the
    same pitch read high as well: of sixty takes of the tests'
    voice, whose every take has the same resonances, one read 0.66
    against the first. A recording that has been stretched by
    several per cent, shifted or resynthesised is no longer a copy
    by this measure: the bound catches an original put in by
    mistake, and says nothing about whether a treated sound can
    still be recognised."""
    rate = min(int(sr_a), int(sr_b))
    a, b = (files.resample(np.asarray(x, dtype=np.float64), int(sr), rate)
            for x, sr in ((a, sr_a), (b, sr_b)))
    a, b = (_band(x.reshape(len(x), -1), rate) for x in (a, b))
    t, s = (a, b) if len(a) <= len(b) else (b, a)
    return max(_ncc(t[:, i], s[:, j], rate) for i in range(t.shape[1])
            for j in range(s.shape[1]))


def _clear(plan: dict, sounds: dict) -> float:
    """Refuse an item that is a private reference under another name;
    returns the largest correlation met. An item in the role
    "reference" is exempt: the role says what it is."""
    worst = 0.0
    for i, it in enumerate(plan["items"], 1):
        if it["role"] == "reference":
            continue
        for ref in plan["private"]:
            c = corr(*sounds[it["src"]], *sounds[ref])
            worst = max(worst, c)
            if c > plan["corr_max"]:
                raise ValueError(
                        f"item {i} ({it['src']}) correlates {c:.2f} with "
                        f"the private recording {ref} (bound "
                        f"{plan['corr_max']:.2f}): it is that recording "
                        "or a copy of it, and would be played to a "
                        "listener as it is")
    return worst


# -------------------------------------------------------------- loudness

def _levels(plan: dict, sounds: dict) -> tuple:
    """(target, [dict(gain_db, reading, peak_dbtp) per item]): one
    gain each, so that all read `target` on the manifest's ruler.

    Without match.target the target is the highest level that raises
    no item and leaves every item under the ceiling: the quietest
    reading, less whatever the item furthest over the ceiling needs
    taken off. With it, an item is raised as far as its true peak
    allows, and a manifest whose items then differ by more than
    tol_lu is refused. Gains are floored to GAIN_STEP_DB; reading
    and peak_dbtp describe the item after its gain. A mono item is
    read as the page plays it, into both speakers (the rulers'
    mono_as="dual")."""
    m = plan["match"]
    ruler, ceil = RULERS[m["ruler"]], m["peak_dbtp"]
    takes = [sounds[it["src"]] for it in plan["items"]]
    read, peak = [], []
    for i, (x, sr) in enumerate(takes, 1):
        read.append(ruler(x, sr))
        peak.append(loud.true_peak_db(x, sr))
        if not math.isfinite(read[-1]):
            why = ("it is silent" if read[-1] < 0.0 else "it is too "
                    "short for that ruler: name short or event")
            raise ValueError(f"item {i} has no {m['ruler']} reading: {why}")
    room = [r + ceil - p for r, p in zip(read, peak, strict=True)]
    target = m["target"]
    if target is None:
        target = min(*read, *room)
    out = []
    for (x, sr), r, p in zip(takes, read, peak, strict=True):
        g = math.floor(min(target - r, ceil - p) / GAIN_STEP_DB + 1e-9)
        g = round(g * GAIN_STEP_DB, 3) + 0.0
        out.append(dict(gain_db=g, peak_dbtp=round(p + g, 3),
                reading=round(ruler(files.gain_db(x, g), sr), 3)))
    got = [o["reading"] for o in out]
    if max(*got, target) - min(*got, target) > m["tol_lu"]:
        i = int(np.argmin(got))
        raise ValueError(
                f"the items cannot be matched within {m['tol_lu']:g} LU "
                f"under the {ceil:g} dBTP ceiling: at {target:.2f} LUFS "
                f"item {i + 1} stops {target - got[i]:.2f} LU short, its "
                f"true peak at {out[i]['peak_dbtp']:.2f} dBTP. Every "
                f"item reaches {min(room):.2f} LUFS")
    return round(target, 3), out


# ------------------------------------------------------- order and page

def _deal(plan: dict, rng) -> tuple:
    """(entries, trials). An entry is one sound as the page plays it:
    dict(id, src, role, copy). rank and yesno get one hidden copy of
    one candidate (of any item when there is no candidate); abx gets
    a copy of each of its two items, the two things X can be. Ids are
    dealt by rng, so an id says nothing of the manifest's order, and
    every trial is dealt here: the page decides nothing."""
    items, mode = plan["items"], plan["mode"]
    if mode == "abx":
        twice = [0, 1]
    else:
        pick = [i for i, it in enumerate(items)
                if it["role"] == "candidate"] or range(len(items))
        twice = [int(pick[rng.integers(len(pick))])]
    entries = [dict(it, copy=False) for it in items]
    entries += [dict(items[i], copy=True) for i in twice]
    for e, k in zip(entries, rng.permutation(len(entries)), strict=True):
        e["id"] = f"s{k + 1:02d}"
    ids = sorted(e["id"] for e in entries)
    if mode == "rank":
        trials = [dict(play=ids)]
    elif mode == "yesno":
        trials = [dict(play=i) for i in ids]
    else:
        a, b = sorted(e["id"] for e in entries[:2])
        xs = {e["src"]: e["id"] for e in entries[2:]}
        ab = {e["id"]: e["src"] for e in entries[:2]}
        trials = [dict(a=a, b=b, x=xs[ab[(a, b)[int(k)]]])
                for k in rng.integers(2, size=plan["trials"])]
    return sorted(entries, key=lambda e: e["id"]), trials


def _canon(doc) -> str:
    return json.dumps(doc, sort_keys=True, separators=(",", ":"),
            allow_nan=False)


def _rng(plan: dict, seed: int = 0):
    """The generator one build deals from. It is seeded by the whole
    manifest as checked (its sounds, its texts, its own seed) and by
    the seed argument, so two manifests do not share a deal for
    having the same shape, and the same manifest and seed deal the
    same sitting again."""
    digest = hashlib.sha256(_canon(plan).encode()).digest()
    return np.random.default_rng([int.from_bytes(digest[:8], "big"),
        int(seed)])


def _page_id(key: dict) -> str:
    """Twelve hex digits over a key as it stood before its media were
    written: all of it but `page` and the items' `decoded`."""
    rest = dict(key, items=[{k: v for k, v in e.items() if k != "decoded"}
        for e in key["items"]])
    rest.pop("page", None)
    return hashlib.sha256(_canon(rest).encode()).hexdigest()[:12]


def _put(path, blob: bytes) -> Path:
    """Write a page or a key the way files.write writes a sound:
    past the guard, whole, under a neutral temporary name first."""
    p = files.guard_out(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(f".{p.name}.part")
    try:
        tmp.write_bytes(blob)
        os.replace(tmp, p)
    finally:
        tmp.unlink(missing_ok=True)
    return p


def page_data(html: str) -> dict:
    """The data a page carries, as its own script reads it."""
    m = re.search(r'<script type="application/json" id="data">(.*?)'
            r"</script>", html, re.S)
    if m is None:
        raise ValueError("not an audition page")
    return json.loads(m.group(1))


def build(manifest, out_dir, seed: int = 0, *, pool=(), codec=None) -> dict:
    """Build a listening page: under out_dir, page/index.html,
    page/media/ and key.json. Pass page/ on, or serve it; keep
    key.json. Returns dict(page, mode, ruler, target, order, gains,
    items, corr, files), in which nothing is a path.

    manifest  a dict, or a JSON file (docs/recorded-audio.md has the
              format)
    out_dir   must pass files.guard_out and be empty or absent
    seed      deals the ids, the hidden copy and the trials, together
              with the manifest as a whole (_rng): the same manifest
              under another seed is another sitting of the same test,
              and another manifest is dealt afresh under any seed
              (test_the_deal_follows_the_manifest_and_is_fair)
    pool      where a sha12 is looked up: a directory of WAV files,
              or (x, sr) pairs
    codec     None writes 16-bit WAV at each item's own rate; "mp3"
              or "vorbis" goes through files.encode and needs ffmpeg.
              A codec may move the level, so each item's key entry
              then holds `decoded`, the ruler's reading of the file
              as it decodes, and items that no longer agree within
              the tolerance are refused. libmp3lame at its default
              bitrate returned every item 0.45 dB lower
              (test_encoded_media)

    gains maps each source's sha12 to the gain it was given, in dB;
    order is the ids as the page first plays them; items is the
    key's list (id, src, role, copy, gain_db, reading, peak_dbtp);
    corr is the largest correlation met with a private recording;
    files are the names written, relative to out_dir.

    The same manifest, pool, seed and codec give the same bytes in
    the page, the key and (as WAV) the media
    (test_build_is_deterministic_and_carries_no_name). A refused
    build leaves nothing behind."""
    plan = _plan(_load(manifest, "the manifest"))
    out = Path(out_dir)
    files.guard_out(out / KEY_NAME)
    if out.exists() and (not out.is_dir() or any(out.iterdir())):
        raise ValueError("the output directory is not empty: a build "
                "never writes over a page or the key it was made with")
    if codec not in CODECS:
        raise ValueError('codec must be None, "mp3" or "vorbis"')
    ext, mime, encoder = CODECS[codec]
    if encoder is not None:
        files.need("ffmpeg", encoder)
    sounds, names = _pool(pool)
    hashes = [it["src"] for it in plan["items"]] + plan["private"]
    for what, text in zip(("the question", "the first answer",
            "the second answer"), (plan["question"], *plan["answers"]),
            strict=True):
        why = _leak(text, names, hashes)
        if why is not None:
            raise ValueError(f"{what} holds {why}, and the page would "
                    "show it")
    lost = [h for h in hashes if h not in sounds]
    if lost:
        raise ValueError(f"not in the pool: {', '.join(lost)}")
    worst = _clear(plan, sounds)
    target, levels = _levels(plan, sounds)
    level = {it["src"]: lv for it, lv in zip(plan["items"], levels,
        strict=True)}
    entries, trials = _deal(plan, _rng(plan, seed))
    items = [dict(e, **level[e["src"]]) for e in entries]
    key = dict(format=KEY_FORMAT, mode=plan["mode"], kind=plan["kind"],
            seed=[plan["seed"], int(seed)], codec=codec, items=items,
            match=dict(plan["match"], target=target), trials=trials,
            corr=dict(bound=plan["corr_max"], worst=round(worst, 4),
                private=plan["private"]))
    key["page"] = _page_id(key)
    made, media, ruler = [], {}, RULERS[plan["match"]["ruler"]]
    try:
        for e in items:
            x, sr = sounds[e["src"]]
            p = out / PAGE_DIR / MEDIA_DIR / f"{e['id']}.{ext}"
            made.append(p)
            y = files.gain_db(x, e["gain_db"])
            if codec is None:
                files.write(p, y, sr)
            else:
                files.encode(p, y, sr, codec=codec)
                e["decoded"] = round(ruler(*files.read(p)), 3)
            media[e["id"]] = dict(type=mime, b64=base64.b64encode(
                p.read_bytes()).decode("ascii"))
        heard = [e.get("decoded", e["reading"]) for e in items]
        if max(heard) - min(heard) > plan["match"]["tol_lu"]:
            raise ValueError(f"encoded as {codec} the items read "
                    f"{max(heard) - min(heard):.2f} LU apart")
        data = dict(format=PAGE_FORMAT, page=key["page"], mode=plan["mode"],
                question=plan["question"], answers=plan["answers"],
                phone=PHONE_TOGGLE, trials=trials, media=media)
        made.append(out / PAGE_DIR / PAGE_NAME)
        _put(made[-1], _PAGE.replace("__DATA__", _canon(data).replace(
            "<", "\\u003c")).encode("utf-8"))
        made.append(out / KEY_NAME)
        _put(made[-1], (json.dumps(key, indent=1, sort_keys=True)
            + "\n").encode("utf-8"))
    except BaseException:
        for p in made:
            p.unlink(missing_ok=True)
        for d in (out / PAGE_DIR / MEDIA_DIR, out / PAGE_DIR, out):
            if d.is_dir() and not any(d.iterdir()):
                d.rmdir()
        raise
    first = trials[0]
    return dict(page=key["page"], mode=plan["mode"],
            ruler=plan["match"]["ruler"], target=target,
            order=(first["play"] if plan["mode"] == "rank" else
                [t.get("play", t.get("x")) for t in trials]),
            gains={e["src"]: e["gain_db"] for e in items}, items=items,
            corr=key["corr"]["worst"],
            files=[p.relative_to(out).as_posix() for p in made])


# ------------------------------------------------------------- verdicts

def exported(data: dict, answers, phone=False) -> dict:
    """The verdict file the page writes, for a listener who gave
    `answers`: one per trial of data (page_data), None where a trial
    was left alone (in rank, a list nobody moved or kept). An answer
    is, by mode: rank, the trial's ids from first to last; abx, the
    id of the side taken for X (the trial's a or b); yesno, "yes" or
    "no". phone says whether the
    phone-speaker switch was on, for all answers or one by one.

    This is the format's definition. The page's script builds the
    same object (test_the_pages_script_writes_what_exported_writes),
    and a simulated listener is this function fed by a rule."""
    if len(answers) != len(data["trials"]):
        raise ValueError(f"{len(data['trials'])} trials, "
                f"{len(answers)} answers")
    if isinstance(phone, bool):
        phone = [phone] * len(answers)
    return dict(format=VERDICT_FORMAT, page=data["page"], mode=data["mode"],
            answers=[dict(t=t, v=v, phone=bool(p) and v is not None)
                for t, (v, p) in enumerate(zip(answers, phone, strict=True))])


def join(export, key, readings=None) -> list:
    """Set a verdict file beside its key -> one dict per verdict,
    each naming its sounds by sha12.

    export, key  dicts, or the JSON files
    readings     what is known about the sources, set beside each
                 row as `readings`: {sha12: {...}}, or a list of
                 dicts that each hold "sha12" (what `python3 -m
                 loam.mic info --json` prints)

    rank   a row per sound, in the listener's order: dict(mode, id,
           src, role, copy, gain_db, rank, phone, readings); rank is
           1 for the first and None when the order was neither moved
           nor kept.
    yesno  a row per trial: dict(mode, trial, id, src, role, copy,
           gain_db, say, phone, readings); say is "yes", "no" or
           None.
    abx    a row per trial: dict(mode, trial, a, b, x, pick,
           correct, phone), sounds by sha12; pick and correct are
           None for a trial left alone.

    Raises ValueError when the file is not this key's (the page ids
    differ), when it holds an answer the page cannot give, and when
    the key is not as build wrote it (its page id is a digest of the
    rest of it)."""
    exp, key = _load(export, "the export"), _load(key, "the key")
    if exp.get("format") != VERDICT_FORMAT or key.get("format") != KEY_FORMAT:
        raise ValueError(f"join takes a {VERDICT_FORMAT} file and a "
                f"{KEY_FORMAT} file, in that order")
    try:
        whole = key["page"] == _page_id(key)
    except (AttributeError, KeyError, TypeError, ValueError):
        whole = False
    if not whole:
        raise ValueError("the key is not whole: its page id does not "
                "follow from the rest of it")
    if exp.get("page") != key["page"] or exp.get("mode") != key["mode"]:
        raise ValueError("these verdicts are from another page than the "
                "one this key was made with")
    if isinstance(readings, list) and all(isinstance(r, dict)
            and isinstance(r.get("sha12"), str) for r in readings):
        readings = {r["sha12"]: {k: v for k, v in r.items() if k != "sha12"}
                for r in readings}
    readings = {} if readings is None else readings
    if not isinstance(readings, dict) or not all(isinstance(v, dict)
            for v in readings.values()):
        raise ValueError("readings must be {sha12: {...}}, or a list of "
                "objects that each hold sha12")
    by_id = {e["id"]: e for e in key["items"]}
    answers, trials = exp.get("answers"), key["trials"]
    if not isinstance(answers, list) or len(answers) != len(trials) or any(
            not isinstance(a, dict) or a.get("t") != t
            for t, a in enumerate(answers)):
        raise ValueError(f"the export must hold {len(trials)} answers, "
                "numbered in order")

    def about(i, **more):
        e = by_id[i]
        return dict(mode=key["mode"], id=i, src=e["src"], role=e["role"],
                copy=e["copy"], gain_db=e["gain_db"], **more,
                readings=readings.get(e["src"], {}))

    rows = []
    for t, (a, trial) in enumerate(zip(answers, trials, strict=True)):
        v, phone = a.get("v"), bool(a.get("phone"))
        if key["mode"] == "rank":
            ok = isinstance(v, list) and all(isinstance(i, str) for i in v) \
                and sorted(v) == sorted(trial["play"])
        elif key["mode"] == "yesno":
            ok = v in ("yes", "no")
        else:
            ok = v in (trial["a"], trial["b"])
        if v is not None and not ok:
            raise ValueError(f"answer {t} is not one this page can give")
        if key["mode"] == "rank":
            rows += [about(i, rank=None if v is None else k, phone=phone)
                    for k, i in enumerate(v or trial["play"], 1)]
        elif key["mode"] == "yesno":
            rows.append(about(trial["play"], trial=t, say=v, phone=phone))
        else:
            a_, b_, x_ = (by_id[trial[k]]["src"] for k in "abx")
            pick = None if v is None else by_id[v]["src"]
            rows.append(dict(mode="abx", trial=t, a=a_, b=b_, x=x_,
                pick=pick, correct=None if v is None else pick == x_,
                phone=phone))
    return rows


def binom_tail(n: int, k: int) -> float:
    """P(X >= k) for X the number right of n fair guesses: the chance
    that a listener who hears no difference does this well or
    better. Exact: a ratio of two integers. 12 of 16 is 2517/65536,
    0.0384 (test_binomial_tail_is_exact)."""
    if not 0 <= k <= n:
        raise ValueError(f"k must lie from 0 to n: {k} of {n}")
    return sum(math.comb(n, j) for j in range(k, n + 1)) / 2 ** n


def stats(verdicts) -> dict:
    """What join()'s rows add up to, by mode.

    rank   dict(mode, n, answered, duplicate_distance, duplicate_p,
           anchor_rank). duplicate_distance is how many places apart
           the two copies of one sound were put (1: side by side).
           duplicate_p is the chance of a distance that small or
           smaller from an order drawn at random, d (2n - d - 1) /
           (n (n - 1)): 2/n for side by side, 0.15 at the least
           (twelve items and the copy). anchor_rank is where the
           anchor was put, None without one.
    abx    dict(mode, trials, answered, correct, p): p is
           binom_tail(answered, correct).
    yesno  dict(mode, trials, answered, hits, signals, hit_rate,
           false_alarms, foils, false_alarm_rate, duplicate_same).
           A foil is an item in the role "foil" and a signal any
           other; a hit is a "yes" to a signal, a false alarm a
           "yes" to a foil, over the trials answered. A rate with
           nothing under it is NaN. duplicate_same says whether the
           two copies of one sound got one answer.

    A reading that does not exist (nothing answered, no copy) is
    None. These describe one sitting of one listener on one device:
    see docs/recorded-audio.md for what they do not show."""
    rows = list(verdicts)
    if not rows:
        raise ValueError("no verdicts")
    mode = rows[0]["mode"]
    if mode == "abx":
        done = [r for r in rows if r["correct"] is not None]
        right = sum(r["correct"] for r in done)
        return dict(mode=mode, trials=len(rows), answered=len(done),
                correct=right, p=binom_tail(len(done), right))
    said = "rank" if mode == "rank" else "say"
    by_src = {}
    for r in rows:
        by_src.setdefault(r["src"], []).append(r[said])
    pair = next((v for v in by_src.values() if len(v) == 2
        and None not in v), None)
    if mode == "rank":
        n, d = len(rows), None if pair is None else abs(pair[0] - pair[1])
        return dict(mode=mode, n=n, answered=rows[0]["rank"] is not None,
                duplicate_distance=d, anchor_rank=next((r["rank"]
                    for r in rows if r["role"] == "anchor"), None),
                duplicate_p=None if d is None else
                d * (2 * n - d - 1) / (n * (n - 1)))
    done = [r for r in rows if r["say"] is not None]
    foil = [r["say"] == "yes" for r in done if r["role"] == "foil"]
    sig = [r["say"] == "yes" for r in done if r["role"] != "foil"]
    return dict(mode=mode, trials=len(rows), answered=len(done),
            hits=sum(sig), signals=len(sig),
            hit_rate=sum(sig) / len(sig) if sig else math.nan,
            false_alarms=sum(foil), foils=len(foil),
            false_alarm_rate=sum(foil) / len(foil) if foil else math.nan,
            duplicate_same=None if pair is None else pair[0] == pair[1])


# ------------------------------------------------------------- the page
#
# One file: its style, its script and its sounds (base64, decoded by
# the browser on the first tap) are inside it and it asks the network
# for nothing, so it runs from a file as well as from a server. Its
# text is the manifest's question and the names of its controls. The
# script's first half, down to the test for `document`, is plain
# logic, and the tests run it under node; they run the second half
# there too, against a stand-in document and audio context.

_PAGE = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Audition</title>
<style>
:root { color-scheme: light dark; overscroll-behavior-y: contain; }
body { font: 1.05rem/1.4 system-ui, sans-serif; margin: 0 auto;
  max-width: 34rem; padding: 1rem; }
h1 { font-size: 1.25rem; font-weight: 600; }
button, .switch { font: inherit; min-height: 3rem; min-width: 3.5rem;
  padding: 0 1rem; margin: 0.25rem 0.25rem 0.25rem 0;
  border: 1px solid; border-radius: 0.5rem; background: none;
  color: inherit; touch-action: manipulation; }
button[aria-pressed="true"] { background: Highlight; color: HighlightText; }
.switch { display: inline-flex; align-items: center; gap: 0.5rem; }
.switch input { width: 1.5rem; height: 1.5rem; }
ol { padding-left: 2rem; }
li { margin: 0.25rem 0; }
.row { margin: 0.75rem 0; }
#count { display: inline-block; min-width: 4rem; text-align: center; }
textarea { box-sizing: border-box; width: 100%; font: 0.8rem monospace; }
</style>
</head>
<body>
<h1 id="question"></h1>
<label class="switch"><input type="checkbox" id="phone">Phone speaker</label>
<div id="stage"></div>
<div class="row" id="nav"><button type="button" id="prev">Previous</button>
<span id="count"></span><button type="button" id="next">Next</button></div>
<div class="row"><button type="button" id="save">Save verdicts</button></div>
<textarea id="out" rows="8" readonly aria-label="Verdicts"></textarea>
<script type="application/json" id="data">__DATA__</script>
<script>
(function (root) {
"use strict";

function fresh(data) {
  return {data: data, at: 0, phone: false,
    answers: data.trials.map(function () { return null; })};
}

function put(state, t, v) {
  state.answers[t] = {v: v, phone: state.phone};
}

function verdicts(state) {
  return {format: "audition-verdicts/1", page: state.data.page,
    mode: state.data.mode,
    answers: state.answers.map(function (a, t) {
      return {t: t, v: a ? a.v : null, phone: a ? a.phone : false};
    })};
}

function order(state, t) {
  var a = state.answers[t];
  return a ? a.v : state.data.trials[t].play;
}

function moved(now, i, by) {
  var j = i + by, out = now.slice();
  if (j < 0 || j >= out.length) { return out; }
  out[i] = now[j];
  out[j] = now[i];
  return out;
}

function wire(ctx, p) {
  var input = ctx.createGain(), dry = ctx.createGain(), wet = ctx.createGain();
  var hp = ctx.createBiquadFilter(), lp = ctx.createBiquadFilter();
  hp.type = "highpass";
  hp.frequency.value = p.hp_hz;
  lp.type = "lowpass";
  lp.frequency.value = p.lp_hz;
  /* these two filter types take their Q in decibels */
  hp.Q.value = 20 * Math.log(p.hp_q) / Math.LN10;
  lp.Q.value = 20 * Math.log(p.lp_q) / Math.LN10;
  input.connect(dry);
  dry.connect(ctx.destination);
  input.connect(hp);
  hp.connect(lp);
  lp.connect(wet);
  wet.connect(ctx.destination);
  function set(on) {
    dry.gain.value = on ? 0 : 1;
    wet.gain.value = on ? Math.pow(10, p.gain_db / 20) : 0;
  }
  set(false);
  return {input: input, set: set, hp: hp, lp: lp, dry: dry, wet: wet};
}

root.Audition = {fresh: fresh, put: put, verdicts: verdicts,
  order: order, moved: moved, wire: wire};
if (typeof document === "undefined") { return; }

function $(id) { return document.getElementById(id); }
var data = JSON.parse($("data").textContent), state = fresh(data);
var ctx = null, graph = null, source = null, lit = null, sounds = {};
var turn = 0, saved = true;

function el(tag, text) {
  var e = document.createElement(tag);
  if (text !== undefined) { e.textContent = text; }
  return e;
}

function button(text, fn) {
  var b = el("button", text);
  b.type = "button";
  b.addEventListener("click", function () { fn(b); });
  return b;
}

function light(b) {
  if (lit) { lit.setAttribute("aria-pressed", "false"); }
  lit = b;
  if (lit) { lit.setAttribute("aria-pressed", "true"); }
}

function stop() {
  turn += 1;  /* a sound asked for and not yet decoded is not wanted */
  if (source) {
    source.onended = null;
    try { source.stop(0); } catch (e) { /* never started */ }
    source = null;
  }
  light(null);
}

function bytes(b64) {
  var s = atob(b64), a = new Uint8Array(s.length), i;
  for (i = 0; i < s.length; i += 1) { a[i] = s.charCodeAt(i); }
  return a.buffer;
}

function load(id, then, fail) {
  if (sounds[id]) { then(sounds[id]); return; }
  ctx.decodeAudioData(bytes(data.media[id].b64), function (buf) {
    sounds[id] = buf;
    then(buf);
  }, fail);
}

function play(id, b) {
  var again = lit === b, mine;
  stop();
  if (again) { return; }
  if (!ctx) {
    ctx = new (window.AudioContext || window.webkitAudioContext)();
    graph = wire(ctx, data.phone);
    graph.set(state.phone);
  }
  if (ctx.resume) { ctx.resume(); }
  light(b);
  mine = turn;
  load(id, function (buf) {
    if (turn !== mine) { return; }
    source = ctx.createBufferSource();
    source.buffer = buf;
    source.connect(graph.input);
    source.onended = function () { source = null; light(null); };
    source.start(0);
  }, function () {
    if (turn === mine) { light(null); }
  });
}

function player(id, name) {
  var b = button(name, function (me) { play(id, me); });
  b.setAttribute("aria-pressed", "false");
  return b;
}

function row(parts) {
  var d = el("div");
  d.className = "row";
  parts.forEach(function (p) { d.appendChild(p); });
  return d;
}

function report() {
  $("out").value = JSON.stringify(verdicts(state), null, 1);
}

function step(by) {
  var t = state.at + by;
  if (t >= 0 && t < data.trials.length) { state.at = t; show(); }
}

function answer(t, v) {
  put(state, t, v);
  saved = false;
  report();
}

/* the buttons of a trial stay where they are when one is pressed,
   so the one pressed keeps the keyboard */
function choices(t, pairs) {
  var made = [];
  function mark() {
    var a = state.answers[t];
    made.forEach(function (m) {
      m.b.setAttribute("aria-pressed", a && a.v === m.v ? "true" : "false");
    });
  }
  pairs.forEach(function (p) {
    made.push({v: p[1], b: button(p[0], function () {
      stop();
      answer(t, p[1]);
      mark();
    })});
  });
  mark();
  return row(made.map(function (m) { return m.b; }));
}

function ranking(t, trial) {
  var list = el("ol"), rows = {}, kept;
  function draw() {
    order(state, t).forEach(function (i) { list.appendChild(rows[i]); });
    kept.setAttribute("aria-pressed", state.answers[t] ? "true" : "false");
  }
  function move(id, by, me) {
    var now = order(state, t);
    answer(t, moved(now, now.indexOf(id), by));
    draw();
    me.focus();
  }
  trial.play.forEach(function (id, k) {
    var li = el("li");
    li.appendChild(player(id, String.fromCharCode(65 + k)));
    li.appendChild(button("Up", function (me) { move(id, -1, me); }));
    li.appendChild(button("Down", function (me) { move(id, 1, me); }));
    rows[id] = li;
  });
  kept = button("Keep order", function () {
    answer(t, order(state, t));
    draw();
  });
  draw();
  return [list, row([kept])];
}

function show() {
  var t = state.at, trial = data.trials[t], stage = $("stage");
  stop();
  stage.textContent = "";
  if (data.mode === "rank") {
    ranking(t, trial).forEach(function (e) { stage.appendChild(e); });
  } else if (data.mode === "abx") {
    stage.appendChild(row([player(trial.a, "A"), player(trial.b, "B"),
      player(trial.x, "X")]));
    stage.appendChild(choices(t, [["X is A", trial.a],
      ["X is B", trial.b]]));
  } else {
    stage.appendChild(row([player(trial.play, "Play")]));
    stage.appendChild(choices(t, [[data.answers[0], "yes"],
      [data.answers[1], "no"]]));
  }
  $("count").textContent = (t + 1) + " / " + data.trials.length;
  report();
}

$("question").textContent = data.question;
$("nav").hidden = data.trials.length < 2;
state.phone = $("phone").checked;
$("prev").addEventListener("click", function () { step(-1); });
$("next").addEventListener("click", function () { step(1); });
$("phone").addEventListener("change", function () {
  state.phone = $("phone").checked;
  if (graph) { graph.set(state.phone); }
});
window.addEventListener("beforeunload", function (e) {
  if (!saved) {
    e.preventDefault();
    e.returnValue = "";
  }
});
$("save").addEventListener("click", function () {
  var a = el("a");
  saved = true;
  a.href = URL.createObjectURL(new Blob([$("out").value],
    {type: "application/json"}));
  a.download = "verdicts-" + data.page + ".json";
  document.body.appendChild(a);
  a.click();
  document.body.removeChild(a);
});
show();
}(this));
</script>
</body>
</html>
"""


# --------------------------------------------------------- command line

def _why(e: Exception) -> str:
    """An error as one line with no directory in it: the operating
    system's messages carry the whole path, the guard's the part
    inside the tree. Input of the wrong shape is a ValueError by the
    time it gets here (_plan, join), never a traceback."""
    if isinstance(e, PermissionError) and not e.strerror:
        return "inside the work tree: write under render/ or outside it"
    if isinstance(e, OSError) and e.strerror:
        return e.strerror
    return " ".join(str(e).split()) or type(e).__name__


def _build(args) -> int:
    pool = args.pool or os.path.dirname(os.path.abspath(args.manifest))
    got = build(args.manifest, args.out, seed=args.seed, pool=pool,
            codec=args.codec)
    print(f"page {got['page']}  {got['mode']}  {len(got['items'])} sounds"
            f"  {got['ruler']} {got['target']:.2f} LUFS")
    for it in (e for e in got["items"] if not e["copy"]):
        print(f"{it['src']}  {it['role']:<11}  {it['gain_db']:+8.3f} dB  "
                f"{it['peak_dbtp']:7.2f} dBTP")
    print("wrote " + "  ".join(f for f in got["files"]
        if MEDIA_DIR not in f) + f"  {PAGE_DIR}/{MEDIA_DIR}/")
    return 0


def _join(args) -> int:
    readings = None
    if args.readings:
        readings = json.loads(Path(args.readings).read_text())
    rows = join(args.export, args.key, readings)
    summary = stats(rows)
    if args.json:           # strict JSON: a rate that does not exist is null
        print(json.dumps(dict(verdicts=rows, stats={k: None if isinstance(
            v, float) and math.isnan(v) else v for k, v in summary.items()}),
            indent=1, allow_nan=False))
        return 0
    for r in rows:
        if r["mode"] == "abx":
            print(f"{r['trial'] + 1:>3}  x {r['x']}  pick {r['pick']}")
        else:
            print(f"{r.get('rank', r.get('say'))!s:>4}  {r['src']}  "
                    f"{r['role']}{' (copy)' if r['copy'] else ''}")
    for k, v in summary.items():
        print(f"{k}: {v:.4f}" if isinstance(v, float) else f"{k}: {v}")
    return 0


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="python3 tools/audition.py",
            description="Build a blind listening page from a manifest, "
            "and read the verdicts it hands back.")
    sub = p.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("build", help="manifest -> page, media and key")
    a.add_argument("manifest", metavar="MANIFEST")
    a.add_argument("--out", required=True, metavar="DIR",
            help="empty or absent; refused inside the work tree unless "
            "under render/")
    a.add_argument("--pool", metavar="DIR",
            help="directory of WAV files the manifest's sha12 are looked "
            "up in (default: the manifest's own)")
    a.add_argument("--seed", type=int, default=0,
            help="another sitting of the same manifest (default 0)")
    a.add_argument("--codec", choices=("mp3", "vorbis"),
            help="encode the media (needs ffmpeg) instead of 16-bit WAV")
    a.set_defaults(run=_build)
    b = sub.add_parser("join", help="verdicts and key -> rows and stats")
    b.add_argument("export", metavar="EXPORT")
    b.add_argument("key", metavar="KEY")
    b.add_argument("--readings", metavar="JSON",
            help="readings by sha12 to set beside each row")
    b.add_argument("--json", action="store_true",
            help="rows and stats as JSON instead of text")
    b.set_defaults(run=_join)
    args = p.parse_args(argv)
    try:
        return args.run(args)
    except (OSError, ValueError, RuntimeError) as e:
        print(f"audition: {_why(e)}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
