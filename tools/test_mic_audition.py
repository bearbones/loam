"""tools/audition.py keeps its promises. python3 tools/test_mic_audition.py

A listening page cannot be heard by a test, so the listeners here
are simulated: a rule that turns a page's trials into answers, sent
through exported(), the same verdict file the page writes, and on
through join() and stats(). A listener who ranks by a hidden score
plus noise is the known answer (the distance between the two copies
of one sound has a closed form); a listener who guesses is the
negative control; and build -> export -> join giving back the
hashes that went in is the identity. The statistics are checked
against exact arithmetic, the refusals each against the case that
passes, and the page's own script is run under node where node is
installed (the test skips with the reason where it is not): its
logic alone, and the whole of it against a stand-in document whose
controls are pressed one by one.

Signals are synthetic and at most 1.6 s. Tests that need ffmpeg
skip without it; nothing is written outside a temporary directory.
Run as a script, each PASS is followed by what was measured beside
its target.
"""
import ast
import base64
import contextlib
import getpass
import io
import itertools
import json
import math
import os
import re
import shutil
import socket
import subprocess
import sys
import tempfile
import traceback
import unicodedata
import unittest
from fractions import Fraction
from functools import lru_cache
from pathlib import Path

import numpy as np
from scipy.signal import butter, freqz, sosfilt, sosfiltfilt, sosfreqz
from scipy.stats import binom, multivariate_normal, norm

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))
import audition  # noqa: E402

from loam.mic import MissingBackend, files, loud, phone  # noqa: E402

MARK = "QZXJ_marker_take_7731"      # stands in for a private file name
SR = 24000
GAINS = (0.0, -3.0, 2.0, -6.0, 1.0, -1.0)       # dB, voice by voice
ALLOWED = {"argparse", "base64", "hashlib", "json", "math", "os", "re",
        "sys", "unicodedata", "pathlib", "numpy", "scipy", "loam"}
NOTES = []
_KEEP = []          # temporary directories that live as long as the run


def _note(what: str, measured, target) -> None:
    """Remember a measured value beside its target for the runner."""
    NOTES.append(f"{what}: {measured} (target {target})")


# ------------------------------------------------------------- fixtures

@lru_cache(maxsize=64)
def _voice(seed: int, sr: int = SR, secs: float = 1.6, f0: float = 120.0):
    """Something shaped like speech at 0.08 RMS: a gliding harmonic
    source through three resonances, cut into syllables of 90 to 260
    ms. Every seed is another take of the same voice."""
    rng = np.random.default_rng(seed)
    n = int(sr * secs)
    t = np.arange(n) / sr
    env, pos = np.zeros(n), 0.05
    while pos < secs - 0.3:
        d = rng.uniform(0.09, 0.26)
        a, b = int(pos * sr), int((pos + d) * sr)
        env[a:b] = np.sqrt(np.hanning(b - a)) * rng.uniform(0.3, 1.0)
        pos += d + rng.uniform(0.03, 0.12)
    hz = f0 * 2.0 ** (0.25 * np.sin(2 * np.pi * rng.uniform(0.3, 0.9) * t
        + rng.uniform(0.0, 6.0)) + 0.03 * np.sin(2 * np.pi * 5.0 * t))
    ph = 2 * np.pi * np.cumsum(hz) / sr
    src = sum(np.sin(h * ph) / h for h in range(1, 31))
    x = np.zeros(n)
    for f, g in ((600.0, 1.0), (1400.0, 0.5), (2600.0, 0.25)):
        sos = butter(1, [f / 1.15, f * 1.15], "band", fs=sr, output="sos")
        x += g * sosfilt(sos, src)
    x *= env
    x *= 0.08 / np.sqrt(np.mean(x * x))
    x.setflags(write=False)
    return x


@lru_cache(maxsize=1)
def _pool() -> tuple:
    """Six takes at six levels, the last at 48 kHz: ((x, sr), ...)."""
    out = [(files.gain_db(_voice(s), g), SR)
            for s, g in zip(range(1, 6), GAINS, strict=False)]
    return (*out, (files.gain_db(_voice(6, 48000), GAINS[5]), 48000))


def _hashes() -> list:
    return [files.sha12(x) for x, _ in _pool()]


def _manifest(mode: str = "rank", n: int = 6, roles=(), **more) -> dict:
    roles = dict(enumerate(roles))
    return dict(format="audition/1", mode=mode,
            question="Which is the clearest?",
            items=[dict(src=h, role=roles.get(i, "candidate"))
                for i, h in enumerate(_hashes()[:n])], **more)


def _pool_dir(d: Path, n: int = 6) -> list:
    """The first n of the pool as 24-bit WAV files, each named with
    the marker -> their hashes as read back."""
    return [files.write(d / f"{MARK} {i}.wav", x, sr, bits=24)["sha12"]
            for i, (x, sr) in enumerate(_pool()[:n])]


def _tmp() -> Path:
    d = tempfile.TemporaryDirectory()
    _KEEP.append(d)
    return Path(d.name)


@lru_cache(maxsize=16)
def _built(mode: str = "rank", seed: int = 0, roles=()) -> tuple:
    """(directory, what build returned, the page's data, the key) of
    one build with the pool in memory."""
    out = _tmp() / "out"
    n = 2 if mode == "abx" else 6
    got = audition.build(_manifest(mode, n, roles), out, seed, pool=_pool())
    page = (out / "page" / "index.html").read_text(encoding="utf-8")
    return (out, got, audition.page_data(page),
            json.loads((out / "key.json").read_text()))


def _refused(fn, *words) -> str:
    """fn must raise ValueError; returns the message, which must hold
    every one of `words`."""
    try:
        fn()
    except ValueError as e:
        assert all(w in str(e) for w in words), f"{e}"
        return str(e)
    raise AssertionError("not refused")


def _unjoined(exp: dict, key: dict, *words) -> str:
    """join() must refuse this export beside this key."""
    return _refused(lambda: audition.join(exp, key), *words)


def _leaks(blob: bytes, *more) -> list:
    """Which private strings a byte stream holds."""
    needles = {"marker": MARK, "home": str(Path.home()),
            "user": getpass.getuser(), "host": socket.gethostname(),
            **{f"extra {i}": m for i, m in enumerate(more)}}
    return [k for k, v in needles.items()
            if len(v) >= 3 and v.encode() in blob]


@contextlib.contextmanager
def _tree(root: Path):
    """Point the path guard at a stand-in work tree."""
    old = files.ROOT
    files.ROOT = root
    try:
        yield
    finally:
        files.ROOT = old


# ------------------------------------------- simulated listeners

def _scores(key: dict, by_src: dict) -> dict:
    """What a listener hears in each id: the hidden score of its
    source. The two copies of one sound score alike."""
    return {e["id"]: by_src[e["src"]] for e in key["items"]}


def _ranker(data: dict, score: dict, noise: float, rng) -> list:
    """Ranks by score plus noise, best first; noise None guesses."""
    ids = data["trials"][0]["play"]
    if noise is None:
        return [[ids[i] for i in rng.permutation(len(ids))]]
    heard = {i: score[i] + noise * rng.standard_normal() for i in ids}
    return [sorted(ids, key=lambda i: -heard[i])]


def _abx(data: dict, key: dict, p_right: float, rng) -> list:
    """Takes the right side with probability p_right."""
    src = {e["id"]: e["src"] for e in key["items"]}
    out = []
    for t in data["trials"]:
        right, wrong = ((t["a"], t["b"]) if src[t["a"]] == src[t["x"]]
                else (t["b"], t["a"]))
        out.append(right if rng.random() < p_right else wrong)
    return out


def _verdicts(mode: str, answers, phone=False, readings=None) -> list:
    _, _, data, key = _built(mode)
    return audition.join(audition.exported(data, answers, phone), key,
            readings)


# ------------------------------------------------------------ statistics

def test_binomial_tail_is_exact():
    """Against integer arithmetic for every n to 24, and against
    scipy; the control is the point probability, which is not the
    tail."""
    assert audition.binom_tail(16, 12) == 2517 / 65536
    for n in range(1, 25):
        for k in range(n + 1):
            exact = Fraction(sum(math.comb(n, j) for j in range(k, n + 1)),
                    2 ** n)
            got = audition.binom_tail(n, k)
            assert got == float(exact), f"{n} {k}: {got} {exact}"
            assert abs(got - binom.sf(k - 1, n, 0.5)) < 1e-12, f"{n} {k}"
    assert audition.binom_tail(16, 0) == 1.0, "guessing always does this well"
    assert audition.binom_tail(16, 16) == 2.0 ** -16
    # 12 of 16 is the fewest that passes at 0.05
    p12, p11 = audition.binom_tail(16, 12), audition.binom_tail(16, 11)
    assert p12 < 0.05 < p11, f"{p12} {p11}"
    assert abs(binom.pmf(12, 16, 0.5) - p12) > 0.01, "a point, not a tail"
    _refused(lambda: audition.binom_tail(16, 17), "17 of 16")
    _note("12 of 16, and 11 of 16", f"{p12:.4f}, {p11:.4f}",
            "0.0384 = 2517/65536, 0.1051")


def _rank_rows(order, twin=(0, 1), anchor=None) -> list:
    """join()'s rows for a ranking of len(order) sounds, of which the
    two in `twin` are copies of one."""
    return [dict(mode="rank", id=f"s{i}", rank=k, src=f"h{min(i, twin[0])}"
        if i in twin else f"h{i}", role="anchor" if i == anchor else
        "candidate") for k, i in enumerate(order, 1)]


def test_duplicate_p_counts_the_orders():
    """duplicate_p against every order there is: of the n! orders of
    n sounds, the share that puts the copies d places apart or
    nearer. The mean distance over all orders is (n + 1) / 3."""
    for n in (3, 5, 6):
        dist = []
        for order in itertools.permutations(range(n)):
            st = audition.stats(_rank_rows(order, anchor=2))
            assert st["anchor_rank"] == order.index(2) + 1, f"{st}"
            assert st["duplicate_distance"] == abs(
                    order.index(0) - order.index(1)), f"{st}"
            dist.append((st["duplicate_distance"], st["duplicate_p"]))
        for d, p in set(dist):
            share = sum(1 for e, _ in dist if e <= d) / len(dist)
            assert abs(p - share) < 1e-12, f"n {n} d {d}: {p} {share}"
        mean = sum(d for d, _ in dist) / len(dist)
        assert abs(mean - (n + 1) / 3) < 1e-12, f"{mean}"
    st = audition.stats(_rank_rows((0, 1, 2, 3, 4, 5, 6)))
    assert st["duplicate_p"] == 2 / 7, f"{st}"
    assert st["anchor_rank"] is None and st["n"] == 7, f"{st}"


def test_a_ranking_listener_puts_the_copies_together():
    """The known answer. A listener who ranks by a hidden score plus
    Gaussian noise puts the copies 1 + sum_j P(sound j falls between
    them) places apart on average, and each P is a bivariate normal
    area; with no noise that is 1 exactly."""
    _, _, data, key = _built("rank")
    hidden = dict(zip(_hashes(), (0.0, 1.0, 2.0, 3.0, 4.0, 5.0), strict=True))
    score = _scores(key, hidden)
    twin = next(e["src"] for e in key["items"] if e["copy"])
    rng = np.random.default_rng(0)
    area = multivariate_normal([0.0, 0.0], [[1.0, 0.5], [0.5, 1.0]])
    for noise, runs in ((0.0, 50), (0.7, 3000), (2.0, 3000)):
        got = [audition.stats(_verdicts("rank", _ranker(data, score, noise,
            rng)))["duplicate_distance"] for _ in range(runs)]
        if noise == 0.0:
            assert set(got) == {1}, f"{set(got)}"
            continue
        want = 1.0
        for h, s in hidden.items():
            if h != twin:
                z = (s - hidden[twin]) / (noise * math.sqrt(2.0))
                want += 2.0 * (norm.cdf(z) - area.cdf([z, z]))
        err = abs(np.mean(got) - want) / (np.std(got) / math.sqrt(runs))
        assert err < 3.5, f"noise {noise}: {np.mean(got)} vs {want}"
        _note(f"copies apart, noise {noise} of a step",
                f"{np.mean(got):.3f}", f"{want:.3f} by closed form")


def test_a_guessing_ranker_puts_the_copies_apart():
    """The negative control: orders drawn at random leave the copies
    (n + 1) / 3 places apart on average, 2.67 for seven sounds, and
    side by side 2 times in 7."""
    _, _, data, key = _built("rank")
    rng = np.random.default_rng(1)
    st = [audition.stats(_verdicts("rank", _ranker(data, {}, None, rng)))
            for _ in range(3000)]
    dist = np.array([s["duplicate_distance"] for s in st])
    assert st[0]["n"] == 7, f"{st[0]}"
    assert 2.55 < dist.mean() < 2.78, f"{dist.mean()}"
    assert dist.mean() > 1.5, "a guesser's copies are more than a place apart"
    near = float(np.mean(dist == 1))
    assert 0.26 < near < 0.31, f"{near}"
    assert all(s["duplicate_p"] == 2 / 7 for s in st
            if s["duplicate_distance"] == 1)
    _note("guessing: copies apart, and side by side", f"{dist.mean():.3f}, "
            f"{near:.3f}", "2.667 and 0.286")


def test_a_guessing_listener_does_not_pass_abx():
    """16 trials. A guesser passes at 0.05 as often as the tail says
    (0.0384) and no more; a listener right 19 times in 20 passes
    nearly always; one who is always right reads 2^-16."""
    _, got, data, key = _built("abx")
    assert len(data["trials"]) == 16 == audition.ABX_TRIALS
    rng = np.random.default_rng(2)

    def sitting(p_right):
        return audition.stats(_verdicts("abx", _abx(data, key, p_right, rng)))

    first = sitting(0.5)
    assert first["p"] > 0.05 and first["trials"] == 16, f"{first}"
    guess = [sitting(0.5) for _ in range(4000)]
    passed = float(np.mean([s["p"] <= 0.05 for s in guess]))
    right = float(np.mean([s["correct"] for s in guess]))
    assert 0.028 < passed < 0.049, f"{passed}"
    assert 7.85 < right < 8.15, f"{right}"
    keen = float(np.mean([sitting(0.95)["p"] <= 0.05 for _ in range(500)]))
    assert keen > 0.99, f"{keen}"
    sure = sitting(1.0)
    assert sure["correct"] == 16 and sure["p"] == 2.0 ** -16, f"{sure}"
    # p is over the trials answered: twelve right and four left alone
    # is twelve of twelve, not twelve of sixteen
    part = audition.stats(_verdicts("abx", _abx(data, key, 1.0, rng)[:12]
        + [None] * 4))
    assert (part["trials"], part["answered"], part["correct"]) == (16, 12,
            12) and part["p"] == 2.0 ** -12 != audition.binom_tail(16, 12)
    # X is one of two hidden copies, and each trial's X is its own draw
    xs = {t["x"] for t in data["trials"]}
    assert len(xs) == 2 and not xs & {data["trials"][0]["a"],
            data["trials"][0]["b"]}, f"{xs}"
    assert got["order"] == [t["x"] for t in data["trials"]]
    _note("guessers passing at 0.05, of 4000", f"{passed:.4f}",
            "0.0384, the tail at 12 of 16")
    _note("a listener right 95 % of the time passes", f"{keen:.3f}", "> 0.99")


def test_yes_no_rates_are_counts():
    """Hit rate over the items that are not foils, false-alarm rate
    over the foils, each counted here by hand."""
    roles = ("candidate", "foil", "reject_pick", "foil", "candidate", "foil")
    _, _, data, key = _built("yesno", 0, roles)
    role = {e["id"]: e["role"] for e in key["items"]}
    ids = [t["play"] for t in data["trials"]]
    assert len(ids) == 7 and sorted(role.values()).count("foil") == 3

    def sitting(rule, phone=False):
        answers = [rule(i) for i in ids]
        st = audition.stats(audition.join(audition.exported(data, answers,
            phone), key))
        return st, answers

    st, _ = sitting(lambda i: "no" if role[i] == "foil" else "yes")
    assert (st["hit_rate"], st["false_alarm_rate"]) == (1.0, 0.0), f"{st}"
    assert (st["hits"], st["signals"], st["foils"]) == (4, 4, 3), f"{st}"
    assert st["duplicate_same"] is True, f"{st}"
    # the control: a listener who says yes to everything has the same
    # hit rate, and only the foils tell the two apart
    st, _ = sitting(lambda i: "yes")
    assert (st["hit_rate"], st["false_alarm_rate"]) == (1.0, 1.0), f"{st}"
    rng = np.random.default_rng(3)
    st, said = sitting(lambda i: ("yes", "no", None)[rng.integers(3)])
    done = [(role[i], a) for i, a in zip(ids, said, strict=True) if a]
    sig = [a == "yes" for r, a in done if r != "foil"]
    foil = [a == "yes" for r, a in done if r == "foil"]
    assert st["answered"] == len(done) < st["trials"] == 7, f"{st}"
    assert (st["hits"], st["signals"]) == (sum(sig), len(sig)), f"{st}"
    assert (st["false_alarms"], st["foils"]) == (sum(foil), len(foil))
    assert st["hit_rate"] == sum(sig) / len(sig), f"{st}"
    # the two copies answered differently, and nothing answered at all
    twin = [e["id"] for e in key["items"] if e["src"] == next(
        e["src"] for e in key["items"] if e["copy"])]
    st, _ = sitting(lambda i: "yes" if i == twin[0] else "no")
    assert st["duplicate_same"] is False, f"{st}"
    st, _ = sitting(lambda i: None)
    assert st["answered"] == 0 and st["duplicate_same"] is None, f"{st}"
    assert math.isnan(st["hit_rate"]) and math.isnan(st["false_alarm_rate"])


# ----------------------------------------------------------------- build

def test_build_writes_a_page_its_media_and_a_key():
    out, got, data, key = _built("rank")
    names = sorted(p.relative_to(out).as_posix() for p in out.rglob("*")
            if p.is_file())
    assert names == sorted(got["files"]), f"{names}"
    assert names == ["key.json", "page/index.html"] + [
            f"page/media/s0{i}.wav" for i in range(1, 8)], f"{names}"
    # one hidden copy, of a candidate; ids say nothing of the order
    assert [e["id"] for e in key["items"]] == [f"s0{i}" for i in range(1, 8)]
    assert sum(e["copy"] for e in key["items"]) == 1, f"{key['items']}"
    assert sorted({e["src"] for e in key["items"]}) == sorted(_hashes())
    assert [e["src"] for e in key["items"][:6]] != _hashes(), "ids in order"
    assert got["order"] == data["trials"][0]["play"] == sorted(got["order"])
    assert got["page"] == data["page"] == key["page"]
    assert got["gains"] == {e["src"]: e["gain_db"] for e in key["items"]}
    # the page carries each file, byte for byte, and 16-bit WAV at the
    # item's own rate
    rate = dict(zip(_hashes(), (sr for _, sr in _pool()), strict=True))
    for e in key["items"]:
        p = out / "page" / "media" / f"{e['id']}.wav"
        m = data["media"][e["id"]]
        assert base64.b64decode(m["b64"]) == p.read_bytes(), e["id"]
        meta = files.probe(p)
        assert (m["type"], meta["codec"], meta["sr"]) == ("audio/wav",
                "pcm_s16le", rate[e["src"]]), f"{meta}"
    # the switch's numbers are the library's, written once
    assert audition.PHONE_TOGGLE is phone.BIQUADS
    assert data["phone"] == phone.BIQUADS, f"{data['phone']}"
    assert set(data) == {"format", "page", "mode", "question", "answers",
            "phone", "trials", "media"}, f"{set(data)}"


def test_loudness_is_matched_by_the_ruler_named():
    """Known answer: the media read alike on the manifest's ruler.
    Negative: the same check on the sounds as they came fails.
    Identity: the item that needs no gain is written as it came."""
    for name, ruler in audition.RULERS.items():
        out = _tmp() / "out"
        got = audition.build(_manifest(match=dict(ruler=name)), out,
                pool=_pool())
        key = json.loads((out / "key.json").read_text())
        assert key["match"] == dict(ruler=name, tol_lu=0.5, peak_dbtp=-1.0,
                target=got["target"]), f"{key['match']}"
        media = {e["src"]: files.read(out / "page" / "media"
            / f"{e['id']}.wav") for e in key["items"]}
        after = [ruler(*media[h]) for h in _hashes()]
        before = [ruler(x, sr) for x, sr in _pool()]
        assert max(after) - min(after) < 0.02, f"{name}: {after}"
        assert max(before) - min(before) > 7.5, f"{name}: {before}"
        assert max(abs(a - got["target"]) for a in after) < 0.02, f"{after}"
        # nothing is raised without a target: the quietest sets it
        gains = [got["gains"][h] for h in _hashes()]
        assert max(gains) == 0.0 and min(gains) < -7.5, f"{gains}"
        still = _hashes()[gains.index(0.0)]
        assert abs(got["target"] - min(before)) < 0.001, f"{got['target']}"
        with tempfile.TemporaryDirectory() as d:
            x, sr = dict(zip(_hashes(), _pool(), strict=True))[still]
            files.write(Path(d) / "a.wav", x, sr)
            same = next(e["id"] for e in key["items"] if e["src"] == still)
            assert (Path(d) / "a.wav").read_bytes() == (out / "page"
                    / "media" / f"{same}.wav").read_bytes(), "gain 0 moved it"
        for e in key["items"]:
            assert abs(e["reading"] - ruler(*media[e["src"]])) < 0.002, f"{e}"
            assert abs(e["peak_dbtp"] - loud.true_peak_db(
                *media[e["src"]])) < 0.01, f"{e}"
        _note(f"{name}: spread after, before", f"{max(after) - min(after):.4f}"
                f", {max(before) - min(before):.2f} LU", "< 0.02, > 7.5")


def test_items_that_cannot_be_matched_are_refused():
    """A target some item cannot reach under the true-peak ceiling is
    refused with the level every item does reach; that level builds,
    and the gains then stop at the ceiling."""
    peaks = [loud.true_peak_db(x, sr) for x, sr in _pool()]
    reads = [loud.short_loud(x, sr) for x, sr in _pool()]
    reach = min(r - 1.0 - p for r, p in zip(reads, peaks, strict=True))
    out = _tmp() / "out"
    msg = _refused(lambda: audition.build(_manifest(match=dict(
        target=reach + 0.7)), out, pool=_pool()), "cannot be matched within "
        "0.5 LU under the -1 dBTP ceiling", f"reaches {reach:.2f} LUFS")
    assert not out.exists(), "a refused build wrote"
    assert re.search(r"item \d stops 0\.7\d LU short", msg), msg
    got = audition.build(_manifest(match=dict(target=round(reach, 2) - 0.01)),
            out, pool=_pool())
    assert max(e["peak_dbtp"] for e in got["items"]) <= -1.0, f"{got}"
    assert max(got["gains"].values()) > 5.0, "a target raises"
    # a wider tolerance is the manifest's to state
    audition.build(_manifest(match=dict(target=reach + 0.7, tol_lu=1.0)),
            _tmp() / "out", pool=_pool())
    # an item over the ceiling as it came: the level comes down to it
    hot = files.gain_db(_voice(9), -10.0)
    hot[100] = 0.99                             # quiet, and one loud click
    got = audition.build(dict(_manifest(n=2), items=[
        dict(src=files.sha12(hot), role="candidate"),
        dict(src=_hashes()[0], role="candidate")]), _tmp() / "out",
        pool=[*_pool(), (hot, SR)])
    assert loud.true_peak_db(hot, SR) > -0.2
    assert max(e["peak_dbtp"] for e in got["items"]) <= -1.0, f"{got}"
    assert max(got["gains"].values()) < 0.0, f"{got['gains']}"
    # no reading, no match: the reason names the ruler
    brief, hush = _voice(1)[2000:6800], np.zeros(SR)
    for x, ruler, why in ((brief, "integrated", "too short"),
            (hush, "short", "it is silent")):
        m = dict(_manifest("yesno", match=dict(ruler=ruler)), items=[
            dict(src=files.sha12(x), role="candidate")])
        _refused(lambda m=m, x=x: audition.build(m, _tmp() / "out",
            pool=[(x, SR)]), f"item 1 has no {ruler} reading", why)
    _note("level every item reaches under -1 dBTP", f"{reach:.2f} LUFS",
            "the refusal states it; 0.7 LU above it is refused")


def test_corr_tells_a_copy_from_another_take():
    """The ruler behind the private bound. Copies read near 1,
    whatever was done to their level, rate, length or band, and
    through a speed change of 0.5 % or a rumble that only one of the
    two carries; other takes of the same voice, a take played 6 %
    fast and noise read far under CORR_MAX. The control for the
    blocks is the reading with one lag for the whole sound, which
    loses a copy played 0.2 % fast."""
    ref = np.asarray(_voice(1))
    n = len(ref)
    quiet = np.rint(files.gain_db(ref, -9.0) * 32768.0) / 32768.0
    band = sosfiltfilt(butter(2, [300.0, 3400.0], "band", fs=SR,
        output="sos"), ref)
    copies = {
        "itself": (ref, SR),
        "16-bit at -9 dB": (quiet, SR),
        "polarity turned": (-ref, SR),
        "the middle third": (ref[n // 3:2 * n // 3], SR),
        "padded": (np.concatenate([np.zeros(5000), ref, np.zeros(9000)]), SR),
        "at 16 kHz": (files.resample(ref, SR, 16000), 16000),
        "beside another take": (np.stack([_voice(5), ref], 1), SR),
        "300 Hz to 3.4 kHz": (band, SR),
    }
    got = {k: audition.corr(x, sr, ref, SR) for k, (x, sr) in copies.items()}
    assert all(v > 0.9999 for k, v in got.items() if k != "300 Hz to 3.4 kHz")
    assert 0.99 < got["300 Hz to 3.4 kHz"] < 0.999, f"{got}"
    # a recording with rumble 5 dB over the voice, and its high-pass
    raw = ref + 0.2 * np.sin(2 * np.pi * 30.0 * np.arange(n) / SR)
    clean = sosfiltfilt(butter(4, 75.0, "high", fs=SR, output="sos"), raw)
    rumble = audition.corr(clean, SR, raw, SR)
    assert rumble > 0.9999, f"{rumble}"
    # played a little fast or slow, at 1.6 s and at 6 s
    long = np.asarray(_voice(1, SR, 6.0))
    drift = [audition.corr(files.warp(x, SR, 1.0 + pct / 100.0), SR, x, SR)
            for x, pct in ((ref, 0.05), (ref, 0.1), (ref, 0.2), (ref, 0.5),
                (ref, -0.5), (long, 0.02), (long, 0.5))]
    assert min(drift) > 0.93 and min(drift[:3]) > 0.98, f"{drift}"
    one_lag = float(np.max(np.abs(audition._slide(audition._band(files.warp(
        ref, SR, 1.002), SR), audition._band(ref, SR))[0])))
    assert one_lag < audition.CORR_MAX < drift[2], f"{one_lag}"
    takes = [audition.corr(_voice(s), SR, ref, SR) for s in range(2, 14)]
    # further out the voice repeats itself: of sixty takes one opens
    # on the first take's syllable at its pitch, and reads as a copy
    wide = sorted(audition.corr(_voice(s), SR, ref, SR)
            for s in range(2, 62))
    assert 0.6 < wide[-1] < 0.72 and 0.5 < wide[-2] < 0.6, f"{wide[-3:]}"
    fast = audition.corr(files.warp(ref, SR, 1.06), SR, ref, SR)
    some = audition.corr(files.warp(ref, SR, 1.01), SR, ref, SR)
    noise = audition.corr(0.1 * np.random.default_rng(0).standard_normal(n),
            SR, ref, SR)
    assert 0.2 < max(takes) < 0.4 and fast < 0.25 and noise < 0.1, \
        f"{max(takes)} {fast} {noise}"
    assert max(takes) < audition.CORR_MAX < min(drift)
    assert fast < some < min(drift) and 0.65 < some < 0.85, f"{some}"
    assert audition.corr(ref, SR, ref, SR) == audition.corr(ref, SR, ref, SR)
    assert audition.corr(np.zeros(1000), SR, ref, SR) == 0.0
    # a stretch 100 dB under the loudest is not judged; one 40 dB
    # under it is
    other = np.asarray(_voice(2))
    faint, low = (audition.corr(other, SR, np.concatenate([ref,
        files.gain_db(other, db)]), SR) for db in (-100.0, -40.0))
    assert faint < 0.4 and low > 0.9999, f"{faint} {low}"
    # the register: a sound of 0.4 s is one or two syllables, and
    # another take of the same voice can pass for a copy of it
    brief = max(audition.corr(_voice(s, secs=0.4), SR, ref, SR)
            for s in range(20, 32))
    assert brief > audition.CORR_MAX, f"{brief}"
    _note("copies: least, and through a 300-3400 Hz band",
            f"{min(v for k, v in got.items() if k != '300 Hz to 3.4 kHz'):.6f}"
            f", {got['300 Hz to 3.4 kHz']:.3f}", "> 0.9999, 0.995")
    _note("rumble against its high-pass; 0.5 % fast at 1.6 s and 6 s",
            f"{rumble:.4f}; {drift[3]:.3f}, {drift[6]:.3f}", "1.0000; 0.95")
    _note("0.2 % fast with one lag for the whole sound, and by blocks",
            f"{one_lag:.3f}, {drift[2]:.3f}", "under the bound, 0.99")
    _note("other takes (most of 12), 1 % and 6 % fast, noise",
            f"{max(takes):.3f}, {some:.3f}, {fast:.3f}, {noise:.3f}",
            f"0.31, 0.77, 0.18, 0.06; CORR_MAX is {audition.CORR_MAX}")
    _note("other takes of 0.4 s (most of 12)", f"{brief:.3f}",
            "over the bound: outside the register")
    _note("sixty other takes: the two that read highest",
            f"{wide[-1]:.3f}, {wide[-2]:.3f}", "0.66, 0.55")


def test_a_private_recording_is_refused_as_an_item():
    ref, other = np.asarray(_voice(1)), np.asarray(_voice(7))
    copy = np.rint(files.gain_db(ref, -9.0) * 32768.0) / 32768.0
    pool = [*_pool(), (copy, SR), (other, SR)]
    h_ref, h_copy, h_other = _hashes()[0], files.sha12(copy), files.sha12(
            other)

    def manifest(src, role="candidate", **more):
        return dict(_manifest(n=2, private=[h_ref], **more), items=[
            dict(src=_hashes()[1], role="candidate"),
            dict(src=src, role=role)])

    out = _tmp() / "out"
    msg = _refused(lambda: audition.build(manifest(h_copy), out, pool=pool),
            f"item 2 ({h_copy}) correlates 1.00", h_ref, "bound 0.60")
    assert not out.exists(), "a refused build wrote"
    _refused(lambda: audition.build(manifest(h_ref), out, pool=pool),
            "correlates 1.00")
    assert _leaks(msg.encode()) == [], msg
    # the recording played 0.2 % fast is still the recording
    fast = files.warp(ref, SR, 1.002)
    _refused(lambda: audition.build(manifest(files.sha12(fast)), out,
        pool=[*pool, (fast, SR)]), "correlates 0.99")
    assert not out.exists(), "a refused build wrote"
    # the controls: another take passes and its reading is kept; the
    # bound is the manifest's; and a reference is what it says it is
    got = audition.build(manifest(h_other), out, pool=pool)
    key = json.loads((out / "key.json").read_text())
    assert 0.05 < got["corr"] < 0.4 and key["corr"] == dict(bound=0.6,
            worst=got["corr"], private=[h_ref]), f"{key['corr']}"
    audition.build(manifest(h_copy, corr_max=1.0), _tmp() / "out", pool=pool)
    audition.build(manifest(h_ref, "reference", kind="artefact"),
            _tmp() / "out", pool=pool)
    _refused(lambda: audition.build(manifest(h_ref, "reference"),
        _tmp() / "out", pool=pool), "item 2 is a reference",
        "about identity", '"kind": "artefact"')
    _refused(lambda: audition.build(manifest(h_other), _tmp() / "out",
        pool=_pool()), f"not in the pool: {h_other}")


def test_text_that_names_a_source_is_refused():
    """Nothing typed into a manifest reaches the page with a path, a
    sound file's extension, the name of a pool file or a hash in it;
    and the refusal does not repeat it."""
    names = [f"{MARK}.wav", "ab.wav", "Evening Take.WAV", "air.wav",
            unicodedata.normalize("NFD", "caf\u00e9 one.wav")]
    hashes = _hashes()
    bad = {f"Is {MARK} the cleaner one?": "the name of a file",
            f"Is {MARK.lower()}.wav clean?": "the extension",
            "Is evening take better?": "the name of a file",
            "Is air the better one?": "the name of a file",
            "Is caf\u00e9 one better?": "the name of a file",
            "Is AB.WAV better?": "the extension",
            "Compare with /srv/takes/one": "a path",
            "Compare with ~/takes/one": "a path",
            "Compare with ~guest/takes/one": "a path",
            "Compare with ../raw/one": "a path",
            "Compare with the first [/srv/takes/one]": "a path",
            "Compare with the first:/srv/takes/one": "a path",
            "Compare with `/srv/takes/one`": "a path",
            "Compare with the first,/srv/takes/one": "a path",
            "Compare with file:///srv/takes/one": "a path",
            "Compare with //nas/takes/one": "a path",
            "Compare with \uff0fsrv\uff0ftakes\uff0fone": "a path",
            "Compare with C:/takes/one": "a path",
            "Compare with C:\\takes\\one": "a backslash",
            "Is line3.flac better?": "the extension",
            f"Is {hashes[2]} better?": "the sha12 of a sound"}
    for text, why in bad.items():
        got = audition._leak(text, names, hashes)
        assert got is not None and got.startswith(why), f"{text!r}: {got}"
    # "fairer" holds a name and is not it: a name counts as a word
    for text in ("Which is the clearest?", "Yes/no: is A or B "
            "brighter?", "Heard 24/7, which tires first?", "Either / or?",
            "Is ab better?", "Is it an evening recording? Take your time.",
            "Rate the wave of level, e.g. flat.", "Which is the fairer?"):
        assert audition._leak(text, names, hashes) is None, text
    # through build, from a directory whose files carry the name
    with tempfile.TemporaryDirectory() as d:
        pool, out = Path(d) / "pool", Path(d) / "out"
        clean = dict(_manifest("yesno"), items=[dict(src=h, role="candidate")
            for h in _pool_dir(pool, 3)])
        (pool / "notes.txt").write_text("not a sound")
        text = f"Is it {MARK} 0?"
        for change, why in ((dict(question=text), "the question"),
                (dict(answers=[text, "No"]), "the first answer"),
                (dict(answers=["Yes", text]), "the second answer")):
            m = dict(clean, **change)
            msg = _refused(lambda m=m: audition.build(m, out, pool=pool),
                    f"{why} holds the name of a file in the pool")
            assert MARK not in msg and not out.exists(), msg
        # a path after a bracket, and the hash of an item or of a
        # private recording, each through build
        held = _hashes()[4]
        for m, why in (
                (dict(clean, question="Clearer than the first "
                    f"[{Path.home()}/takes/{MARK}]?"), "a path"),
                (dict(clean, question=f"Is {clean['items'][0]['src']} it?"),
                    "the sha12 of a sound"),
                (dict(clean, question=f"Is it {held}?", private=[held]),
                    "the sha12 of a sound")):
            msg = _refused(lambda m=m: audition.build(m, out, pool=pool),
                    f"the question holds {why}")
            assert _leaks(msg.encode()) == [] and not out.exists(), msg
        # an item is a hash and a role, and its refusal echoes neither
        for it in (dict(src=f"{MARK}.wav", role="candidate"),
                dict(src=_hashes()[0], role="candidate", label=MARK),
                dict(src=_hashes()[0], role=MARK)):
            m = dict(clean, items=[it, clean["items"][1]])
            msg = _refused(lambda m=m: audition.build(m, out, pool=pool),
                    "item 1")
            assert MARK not in msg and not out.exists(), msg
        msg = _refused(lambda: audition.build(dict(clean, **{MARK: 1}),
            out, pool=pool), "1 key(s) audition/1 does not have")
        assert MARK not in msg, msg
        # the control: the same pool, the manifest as it was
        got = audition.build(clean, out, pool=pool)
        assert sorted(got["gains"]) == sorted(
                it["src"] for it in clean["items"]), f"{got}"


def test_manifests_that_are_refused():
    out = _tmp() / "out"
    base = _manifest()
    two = base["items"][:2]
    cases = (
        (dict(base, format="audition/2"), "audition/1"),
        (dict(base, mode="pairs"), "mode must be one of"),
        (dict(base, kind="taste"), "kind must be one of"),
        (dict(base, question=" "), "question must be a sentence"),
        (dict(base, answers=["Yes"]), "two labels"),
        (dict(base, items=base["items"][:1]), "rank takes 2 to 12 items"),
        (dict(base, mode="abx"), "abx takes 2 to 2 items"),
        (dict(base, items=[two[0], two[0]]), "listed twice"),
        (dict(base, items=[dict(t, role="anchor") for t in two]),
            "more than one anchor"),
        (dict(base, trials=8), "trials belongs to abx"),
        (dict(base, mode="abx", items=two, trials=0), "trials must be"),
        (dict(base, match=dict(ruler="active")), "match holds ruler"),
        (dict(base, match=dict(ruler=["short"])), "match holds ruler"),
        (dict(base, match=dict(peak_dbtp=1.0)), "match.peak_dbtp"),
        (dict(base, match=dict(tol_lu=0.0)), "match.tol_lu"),
        (dict(base, match=dict(tol_lu=True)), "match.tol_lu"),
        (dict(base, mode="yesno", items=[dict(src=f"{i:012x}",
            role="candidate") for i in range(49)]),
            "yesno takes 1 to 48 items"),
        (dict(base, mode="abx", items=two, trials=65), "trials must be"),
        (dict(base, private=["take one"]), "private must be a list"),
        (dict(base, corr_max=1.5), "corr_max"),
        (dict(base, seed=-1), "seed must be"),
    )
    for m, why in cases:
        _refused(lambda m=m: audition.build(m, out, pool=_pool()), why)
        assert not out.exists(), why
    _refused(lambda: audition.build(base, out, pool=_pool(), codec="flac"),
            "codec must be")
    # a page that is there stays there: its key may be waiting
    audition.build(base, out, pool=_pool())
    before = (out / "key.json").read_bytes()
    _refused(lambda: audition.build(base, out, 1, pool=_pool()),
            "not empty")
    assert (out / "key.json").read_bytes() == before
    # inside a work tree nothing is written, render/ excepted
    with tempfile.TemporaryDirectory() as d, _tree(Path(d).resolve()):
        try:
            audition.build(base, Path(d) / "pages" / "one", pool=_pool())
        except PermissionError as e:
            assert "inside the work tree" in str(e), f"{e}"
        else:
            raise AssertionError("build() ignored the guard")
        assert not (Path(d) / "pages").exists(), "a refused build wrote"
        audition.build(base, Path(d) / "render" / "one", pool=_pool())
        assert (Path(d) / "render" / "one" / "key.json").exists()


def test_build_is_deterministic_and_carries_no_name():
    """Identity: the same manifest, pool and seed give the same bytes.
    Negative: another seed gives another page. And neither the page
    nor the key nor the media holds a name, a path, a user or a host,
    nor the page anything that says which sound is which."""
    with tempfile.TemporaryDirectory() as d:
        pool = Path(d) / MARK
        hashes = _pool_dir(pool)
        m = dict(_manifest(), seed=5, items=[dict(src=h, role=r)
            for h, r in zip(hashes, ("anchor", "reject_pick",
                *["candidate"] * 4), strict=True)])
        (Path(d) / "m.json").write_text(json.dumps(m))
        runs = [audition.build(Path(d) / "m.json", Path(d) / name, seed,
            pool=pool) for name, seed in (("a", 0), ("b", 0), ("c", 1))]
        blobs = [{p.relative_to(Path(d) / name).as_posix(): p.read_bytes()
            for p in sorted((Path(d) / name).rglob("*")) if p.is_file()}
            for name in "abc"]
        assert blobs[0] == blobs[1] and runs[0] == runs[1], "not the same"
        assert len(blobs[0]) == 9, f"{sorted(blobs[0])}"
        assert blobs[0]["key.json"] != blobs[2]["key.json"]
        assert blobs[0]["page/index.html"] != blobs[2]["page/index.html"]
        assert runs[0]["page"] != runs[2]["page"]
        assert runs[0]["gains"] == runs[2]["gains"], "a seed moved a gain"
        for name, blob in blobs[0].items():
            assert _leaks(blob, Path(d).name) == [], f"{name}: {_leaks(blob)}"
        assert _leaks(repr(runs[0]).encode(), Path(d).name) == []
        page, key = blobs[0]["page/index.html"], blobs[0]["key.json"]
        # the sounds apart (base64 holds any short string by chance):
        # the page around them, and the data beside them
        data = audition.page_data(page.decode())
        shell = re.sub(rb'(id="data">).*?(</script>)', rb"\1\2", page,
                flags=re.S)
        page = shell + json.dumps(dict(data, media=sorted(
            data["media"]))).encode()
        # the ruler can fail: the key is where a hash and a role are
        told = [*hashes, "anchor", "reject_pick", "candidate", "copy",
                "role", "reading", "peak_dbtp"]
        assert all(w.encode() in key for w in told), "the key is not whole"
        assert [w for w in told if w.encode() in page] == [], "the page tells"
        # the page asks nothing of the network
        for needle in (b"http", b"//", b"src=", b"href=", b"url(", b"@import",
                b"fetch(", b"XMLHttpRequest", b"WebSocket", b"Date",
                b"navigator", b"localStorage", b"cookie"):
            assert needle not in page, f"{needle!r} in the page"
        # and says its question and the names of its controls
        text = re.sub(rb"<(script|style)\b.*?</\1>", b"", shell, flags=re.S)
        words = re.sub(rb"<[^>]*>", b"\n", text).decode().split("\n")
        assert sorted(w.strip() for w in words if w.strip()) == [
                "Audition", "Next", "Phone speaker", "Previous",
                "Save verdicts"], f"{words}"
        assert data["question"] == m["question"], data["question"]


def _fake(mode: str, n: int, tag: int = 0, **more) -> dict:
    """A manifest of n sounds that exist nowhere: enough to deal."""
    return dict(dict(format="audition/1", mode=mode, question="Which?",
        items=[dict(src=f"{tag:04x}{i:08x}", role="candidate")
            for i in range(n)]), **more)


def _sides(plan: dict, rng) -> str:
    """One ABX deal as the side X is on, trial by trial."""
    entries, trials = audition._deal(plan, rng)
    src = {e["id"]: e["src"] for e in entries}
    return "".join("A" if src[t["x"]] == src[t["a"]] else "B"
            for t in trials)


def test_the_deal_follows_the_manifest_and_is_fair():
    """Known answer: over 400 sittings X is on either side half the
    time at every trial, is the same side as the trial before half
    the time, and the hidden copy is of each candidate alike.
    Negative: a generator that does not know the manifest hands forty
    manifests one answer sheet. Identity: the same manifest and seed
    deal the same sitting."""
    plans = [audition._plan(_fake("abx", 2, tag)) for tag in range(40)]
    sheets = [_sides(q, audition._rng(q)) for q in plans]
    assert len(set(sheets)) == 40, f"{len(set(sheets))} sheets for 40"
    blind = {_sides(q, np.random.default_rng([0, 0])) for q in plans}
    assert len(blind) == 1, "the ruler cannot fail"
    assert sheets[0] == _sides(plans[0], audition._rng(plans[0], 0))
    # the manifest's seed and its texts are part of what is dealt from
    one = plans[0]
    for change in (dict(seed=1), dict(question="Which one?"), dict(trials=8)):
        q = audition._plan(_fake("abx", 2, 0, **change))
        assert _sides(q, audition._rng(q))[:8] != sheets[0][:8], f"{change}"
    sit = np.array([[c == "A" for c in _sides(one, audition._rng(one, k))]
        for k in range(400)])
    side = sit.mean(0)
    same = float(np.mean(sit[:, 1:] == sit[:, :-1]))
    assert 0.4 < side.min() and side.max() < 0.6, f"{side}"
    assert 0.47 < same < 0.53, f"{same}"
    # rank: which candidate is copied, and where the two copies start
    q = audition._plan(dict(_fake("rank", 6), items=[
        dict(it, role=r) for it, r in zip(_fake("rank", 6)["items"],
            ("anchor", *["candidate"] * 5), strict=True)]))
    twin, apart = [], []
    for k in range(400):
        entries, _ = audition._deal(q, audition._rng(q, k))
        src = next(e["src"] for e in entries if e["copy"])
        at = [i for i, e in enumerate(entries) if e["src"] == src]
        twin.append(src)
        apart.append(at[1] - at[0])
    count = sorted(twin.count(h) for h in set(twin))
    assert len(count) == 5 and q["items"][0]["src"] not in twin, f"{count}"
    assert 50 < count[0] and count[-1] < 110, f"{count}"
    near = float(np.mean(np.array(apart) == 1))
    assert 0.21 < near < 0.36, f"{near}"
    _note("X on side A, least and most over 16 trials; same side as the "
            "trial before", f"{side.min():.3f}, {side.max():.3f}; "
            f"{same:.3f}", "0.5, of 400 sittings")
    _note("copies of each of 5 candidates; copies starting side by side",
            f"{count}; {near:.3f}", "80 each; 2/7 = 0.286")


def test_a_question_cannot_end_the_pages_data():
    """The data sits in a script element, so "<" never goes in as it
    is: a question that opens a comment and a script is shown as
    typed and ends nothing. The control is the page without the
    escape, which holds one script element more."""
    text = "Is <!--<script> the louder one?"
    out = _tmp() / "out"
    audition.build(dict(_manifest(n=2), question=text), out, pool=_pool())
    page = (out / "page" / "index.html").read_text(encoding="utf-8")
    data = audition.page_data(page)
    assert data["question"] == text and len(data["media"]) == 3, f"{data}"
    assert page.count("<script") == 2 and "<!--" not in page
    assert "\\u003c!--\\u003cscript>" in page, "not escaped"
    raw = audition._PAGE.replace("__DATA__", audition._canon(data))
    assert raw.count("<script") == 3 and "<!--" in raw, "the ruler cannot fail"


def test_build_export_join_gives_back_the_hashes():
    """Identity, through every mode: what join() says an id was is
    the sound in that id's media file."""
    sound = dict(zip(_hashes(), _pool(), strict=True))
    readings = [dict(sha12=h, lufs=-20.0 - i) for i, h in enumerate(_hashes())]
    for mode in audition.MODES:
        out, got, data, key = _built(mode)
        rng = np.random.default_rng(4)
        if mode == "rank":
            answers = _ranker(data, {}, None, rng)
        elif mode == "abx":
            answers = _abx(data, key, 0.5, rng)
        else:
            answers = ["yes", "no", None, "yes", "no", "no", "yes"]
        exp = audition.exported(data, answers, phone=True)
        assert exp == json.loads(json.dumps(exp)), "not plain JSON"
        assert set(exp) == {"format", "page", "mode", "answers"}, f"{exp}"
        assert not [h for h in _hashes() if h in json.dumps(exp)], "a hash"
        (out / "verdicts.json").write_text(json.dumps(exp))
        rows = audition.join(out / "verdicts.json", out / "key.json", readings)
        assert rows == audition.join(exp, key, {r["sha12"]: dict(
            lufs=r["lufs"]) for r in readings}), "a file and a dict differ"
        n = 2 if mode == "abx" else 6
        if mode == "abx":
            assert {r["a"] for r in rows} | {r["b"] for r in rows} == set(
                    _hashes()[:n]), f"{rows[0]}"
            assert all(r["x"] in (r["a"], r["b"]) and r["phone"]
                    for r in rows), f"{rows[0]}"
            x = data["trials"][3]["x"]      # an id of the page, not a side
            _unjoined(audition.exported(data, [None] * 3 + [x] + [None] * 12),
                    key, "answer 3 is not one")
            ids = {e["src"]: e["id"] for e in key["items"] if not e["copy"]}
            assert [ids[r["pick"]] for r in rows] == answers
            continue
        assert {r["src"] for r in rows} == set(_hashes()[:n]), f"{rows[0]}"
        assert len(rows) == n + 1 and sum(r["copy"] for r in rows) == 1
        for r in rows:
            x, sr = sound[r["src"]]
            want = np.rint(files.gain_db(x, r["gain_db"]) * 32768.0) / 32768.0
            have, rate = files.read(out / "page" / "media" / f"{r['id']}.wav")
            assert rate == sr and np.array_equal(have, want), r["id"]
            assert r["gain_db"] == got["gains"][r["src"]], f"{r}"
            assert r["readings"] == dict(lufs=-20.0 - _hashes().index(
                r["src"])), f"{r}"
        if mode == "rank":
            assert [r["id"] for r in rows] == answers[0], "not in their order"
            assert [r["rank"] for r in rows] == list(range(1, 8))
            assert all(r["phone"] for r in rows), "the switch was on"
        else:
            assert [r["say"] for r in rows] == answers
            assert [r["phone"] for r in rows] == [a is not None
                    for a in answers], "a trial left alone has no switch"
            _unjoined(audition.exported(data, ["maybe"] + answers[1:]), key,
                    "answer 0 is not one")
            # a list that is short, or numbered out of order
            for bent in (exp["answers"][:-1], exp["answers"][::-1]):
                _unjoined(dict(exp, answers=bent), key,
                        "7 answers, numbered in order")
    # the controls: another page's verdicts, and answers no page gives
    _, _, data, key = _built("rank")
    _, _, other, _ = _built("rank", 1)
    order = data["trials"][0]["play"]
    assert other["page"] != data["page"]
    _refused(lambda: audition.join(audition.exported(other, [order]), key),
            "another page")
    _refused(lambda: audition.join(dict(audition.exported(data, [order]),
        mode="abx"), key), "another page")
    for v in (order[:-1], order[:-1] + ["s99"], "s01", [1, 2, 3, 4, 5, 6, 7],
            order + order[:1]):
        _refused(lambda v=v: audition.join(audition.exported(data, [v]), key),
                "answer 0 is not one this page can give")
    _refused(lambda: audition.join(key, key), "in that order")
    _refused(lambda: audition.exported(data, []), "1 trials, 0 answers")
    # a key is as build wrote it or it is refused: its page id is a
    # digest of the rest of it
    blank = audition.exported(data, [None])
    for bent in (dict(key, items=key["items"][1:]), dict(key, trials=[{}]),
            dict(key, items=[dict(key["items"][0], role="foil"),
                *key["items"][1:]]), {k: v for k, v in key.items()
                    if k != "trials"}, dict(key, items="s01")):
        _refused(lambda bent=bent: audition.join(blank, bent),
                "the key is not whole")
    for junk in ([dict(lufs=-20.0)], "none", {_hashes()[0]: -20.0}):
        _refused(lambda junk=junk: audition.join(blank, key, junk),
                "readings must be")
    # nothing moved: a row per sound, no rank, and stats says so
    rows = audition.join(audition.exported(data, [None]), key)
    st = audition.stats(rows)
    assert [r["rank"] for r in rows] == [None] * 7 and not st["answered"]
    assert st["duplicate_distance"] is None and st["duplicate_p"] is None


def test_encoded_media():
    """codec="mp3": the media and what the page carries are mp3, and
    the key states the level each decodes to. This encoder returns
    every item 0.45 dB lower, so the items still agree; an encoder
    that moves them apart (here a stand-in that takes 2 dB off one
    item) is refused."""
    try:
        files.need("ffmpeg", "libmp3lame")
    except MissingBackend as e:
        raise unittest.SkipTest(str(e)) from e
    out = _tmp() / "out"
    got = audition.build(_manifest(n=3), out, pool=_pool(), codec="mp3")
    key = json.loads((out / "key.json").read_text())
    data = audition.page_data((out / "page" / "index.html").read_text())
    assert key["codec"] == "mp3" and len(got["files"]) == 6, f"{got['files']}"
    off = []
    for e in key["items"]:
        p = out / "page" / "media" / f"{e['id']}.mp3"
        m = data["media"][e["id"]]
        assert m["type"] == "audio/mpeg", f"{m['type']}"
        assert base64.b64decode(m["b64"]) == p.read_bytes(), e["id"]
        assert files.probe(p)["codec"] == "mp3", f"{files.probe(p)}"
        assert _leaks(p.read_bytes(), out.parent.name) == [], e["id"]
        assert abs(loud.short_loud(*files.read(p)) - e["decoded"]) < 0.001
        off.append(e["decoded"] - e["reading"])
    assert -0.6 < min(off) and max(off) < -0.3, f"{off}"
    assert max(off) - min(off) < 0.02, f"{off}"
    assert "decoded" not in _built("rank")[3]["items"][0], "WAV is as written"
    real = files.encode

    def lower(path, x, sr, **kw):
        return real(path, files.gain_db(x, -2.0 * (Path(path).stem == "s02")),
                sr, **kw)

    files.encode = lower
    try:
        msg = _refused(lambda: audition.build(_manifest(n=3),
            out.parent / "apart", pool=_pool(), codec="mp3"),
            "encoded as mp3 the items read")
    finally:
        files.encode = real
    assert re.search(r"read (1\.9|2\.0)\d LU apart", msg), msg
    assert not (out.parent / "apart").exists(), "a refused build wrote"
    # and from the command line
    with tempfile.TemporaryDirectory() as d:
        (Path(d) / "m.json").write_text(json.dumps(dict(_manifest(n=2),
            items=[dict(src=h, role="candidate")
                for h in _pool_dir(Path(d), 2)])))
        code, _, err = _run("build", Path(d) / "m.json", "--out",
                Path(d) / "o", "--codec", "mp3")
        assert code == 0 and sorted(p.name for p in (Path(d) / "o" / "page"
            / "media").iterdir()) == ["s01.mp3", "s02.mp3", "s03.mp3"], err
    # an encoder's refusal part-way leaves nothing behind
    odd = (files.resample(_voice(2), SR, 20000), 20000)
    m = dict(_manifest(n=2), items=[dict(src=_hashes()[0], role="candidate"),
        dict(src=files.sha12(odd[0]), role="candidate")])
    for seed in range(3):       # wherever the ids put the odd one
        _refused(lambda seed=seed: audition.build(m, out.parent / "odd", seed,
            pool=[*_pool(), odd], codec="mp3"), "mp3 cannot hold 20000 Hz")
        assert not (out.parent / "odd").exists(), "a failed build left files"
    _note("mp3 as decoded, against the level before", f"{min(off):+.3f} to "
            f"{max(off):+.3f} LU", "-0.45, alike for every item")


# ------------------------------------------------------ the page's script

_NODE = r"""
const vm = require("vm");
const job = JSON.parse(require("fs").readFileSync(0, "utf8"));
const box = {};
vm.runInNewContext(job.script, box);
const A = box.Audition;
const verdicts = job.runs.map(function (run) {
  const st = A.fresh(job.data);
  run.forEach(function (step) {
    st.phone = step.phone;
    if (step.v === null) { return; }
    if (!Array.isArray(step.v)) { A.put(st, step.t, step.v); return; }
    // a ranking is reached one move at a time, as on the page
    let now = job.data.trials[step.t].play;
    step.v.forEach(function (id, k) {
      for (let i = now.indexOf(id); i > k; i -= 1) {
        now = A.moved(now, i, -1);
      }
    });
    A.put(st, step.t, now);
  });
  return A.verdicts(st);
});
function node() {
  return {gain: {value: 1}, frequency: {value: 0}, Q: {value: 1}, to: [],
    connect: function (n) { this.to.push(n); }};
}
const ctx = {destination: node(), createGain: node,
  createBiquadFilter: node};
const g = A.wire(ctx, job.data.phone);
function gains() { return [g.dry.gain.value, g.wet.gain.value]; }
const off = gains();
g.set(true);
const on = gains();
g.set(false);
console.log(JSON.stringify({verdicts: verdicts, off: off, on: on,
  back: gains(), hp: [g.hp.type, g.hp.frequency.value, g.hp.Q.value],
  lp: [g.lp.type, g.lp.frequency.value, g.lp.Q.value],
  chain: g.input.to.length === 2 && g.input.to[0] === g.dry &&
    g.input.to[1] === g.hp && g.hp.to[0] === g.lp && g.lp.to[0] === g.wet &&
    g.wet.to[0] === ctx.destination && g.dry.to[0] === ctx.destination,
  edges: [A.moved(["a", "b"], 0, -1), A.moved(["a", "b"], 1, 1),
    A.moved(["a", "b"], 1, -1)], dom: typeof box.document}));
"""


def _node(out: Path, data: dict, runs, edit=lambda s: s) -> dict:
    """Run the page's own script under node, with no document: its
    first half is plain logic. runs is a list of sittings, each a
    list of dict(t, v, phone)."""
    exe = shutil.which("node")
    if exe is None:
        raise unittest.SkipTest("node is not on PATH; the page's script "
                "is not run")
    page = (out / "page" / "index.html").read_text(encoding="utf-8")
    script = re.search(r"<script>\n(.*?)</script>", page, re.S).group(1)
    r = subprocess.run([exe, "-e", _NODE], input=json.dumps(dict(
        script=edit(script), data=data, runs=runs)), capture_output=True,
        text=True, check=False, timeout=120)
    assert r.returncode == 0, r.stderr[-800:]
    return json.loads(r.stdout)


def test_the_pages_script_writes_what_exported_writes():
    """The script's verdict object, for answers given in any order
    with the switch on or off, is exported()'s; a ranking reached by
    single moves is the ranking. The control is a script with one
    word changed."""
    rng = np.random.default_rng(5)
    for mode in audition.MODES:
        out, _, data, key = _built(mode)
        sittings = []
        for _ in range(6):
            if mode == "rank":
                answers = _ranker(data, {}, None, rng)
            elif mode == "abx":
                answers = _abx(data, key, 0.5, rng)
            else:
                answers = [("yes", "no", None)[rng.integers(3)]
                        for _ in data["trials"]]
            phone = [bool(rng.integers(2)) for _ in answers]
            sittings.append((answers, phone))
        runs = [[dict(t=int(t), v=a[t], phone=p[t])
            for t in rng.permutation(len(a))] for a, p in sittings]
        got = _node(out, data, runs)
        want = [audition.exported(data, a, p) for a, p in sittings]
        assert got["verdicts"] == want, f"{mode}: {got['verdicts'][0]}"
        for v in got["verdicts"]:
            audition.join(v, key)
        assert got["dom"] == "undefined", "the logic touched a document"
        assert got["edges"] == [["a", "b"], ["a", "b"], ["b", "a"]]
        bent = _node(out, data, runs, lambda s: s.replace(
            "a ? a.phone : false", "false"))
        assert bent["verdicts"] != want, "the ruler cannot fail"
    blank = _node(out, data, [[]])["verdicts"][0]
    assert blank == audition.exported(data, [None] * len(data["trials"]))


def test_the_phone_switch_is_two_biquads_and_a_gain():
    """On a stand-in audio context: off is the sound as it is; on is
    phone.BIQUADS, a high-pass at 1000 Hz and a low-pass at 8000 Hz
    in series and +4.1 dB. A Web Audio high-pass or low-pass takes
    its Q in decibels: 0.41 is -7.74 dB and 0.52 is -5.68 dB, and a
    script that hands the numbers over as they are is the control."""
    out, _, data, _ = _built("rank")
    cut = phone.BIQUADS
    got = _node(out, data, [])
    assert got["off"] == [1, 0] == got["back"], f"{got['off']}"
    assert cut["gain_db"] == 4.1 and got["on"][0] == 0 and abs(
        got["on"][1] - 10 ** (4.1 / 20)) < 1e-12, f"{got['on']}"
    assert got["chain"], "not input -> high-pass -> low-pass -> out"
    for name, kind, q_db in (("hp", "highpass", -7.744),
            ("lp", "lowpass", -5.680)):
        assert got[name][:2] == [kind, cut[f"{name}_hz"]], f"{got[name]}"
        assert abs(got[name][2] - 20.0 * math.log10(cut[f"{name}_q"])) < 1e-9
        assert abs(got[name][2] - q_db) < 0.001, f"{got[name]}"
    plain = _node(out, data, [], lambda s: s.replace(
        "20 * Math.log(p.hp_q) / Math.LN10", "p.hp_q"))
    assert plain["hp"][2] == cut["hp_q"] != got["hp"][2], "the ruler cannot fail"
    _note("Q handed to the two filters", f"{got['hp'][2]:.3f}, "
            f"{got['lp'][2]:.3f} dB", "-7.744, -5.680")


# The switch as Chrome 158.0.8127.88 ran it (headless, x86-64 Linux):
# the page's own wire() on an OfflineAudioContext at each rate, the
# switch on, one second of a unit impulse rendered and read at each
# frequency by a Fourier sum. Rate: ((Hz, dB), ...), read by hand.
# getFrequencyResponse on the two filters, with the gain added, gave
# the same figures within 0.001 dB.
CHROME = {
    44100: ((100, -36.097), (300, -18.193), (1000, -3.735), (2000, 0.642),
        (4000, 1.717), (8000, -1.788), (10000, -4.699), (16000, -17.771)),
    48000: ((100, -36.094), (300, -18.190), (1000, -3.739), (2000, 0.625),
        (4000, 1.667), (8000, -1.796), (10000, -4.548), (16000, -15.805))}
# five numbers fitted to analogue prototypes of the same two filters
# (see phone.BIQUADS): run as biquads they are another response
ANALOGUE = dict(hp_hz=887.0, hp_q=0.46, lp_hz=6145.0, lp_q=0.89,
        gain_db=1.9)


def _switch_db(hz, sr: int, cut: dict) -> np.ndarray:
    """A high-pass, a low-pass and a gain as the page asks a browser
    for them, in dB at hz: the coefficients of the Web Audio
    specification, where the Q of these two filter types is in
    decibels and alpha = sin(w0) / (2 * 10^(Q / 20)), fed the Q the
    page's script hands over. A second way to the response, written
    from the specification, for any five constants."""
    out = np.full(len(hz), float(cut["gain_db"]))
    for kind in ("hp", "lp"):
        w = 2.0 * math.pi * cut[f"{kind}_hz"] / sr
        q_db = 20.0 * math.log(cut[f"{kind}_q"]) / math.log(10.0)
        c, a = math.cos(w), math.sin(w) / (2.0 * 10.0 ** (q_db / 20.0))
        b = np.array([1.0, -2.0, 1.0]) * (1.0 + c) / 2.0 if kind == "hp" \
            else np.array([1.0, 2.0, 1.0]) * (1.0 - c) / 2.0
        _, h = freqz(b, [1.0 + a, -2.0 * c, 1.0 - a], worN=hz, fs=sr)
        out = out + 20.0 * np.log10(np.abs(h))
    return out


def _phone(x, sr: int, rate: int):
    """The Phone speaker switch in Python: the sound taken to the
    rate of the audio output, as a browser decodes it, and through
    phone.biquads() there, the library's own sections."""
    return sosfilt(phone.biquads(rate), files.resample(x, sr, rate), axis=0)


def test_the_phone_switch_moves_the_match():
    """The switch is the library's filter, and the gains are set
    without it. Known answer: the response a browser gave the page's
    filters (CHROME) is that of phone.biquads() at 44.1 and at
    48 kHz, and of the specification's formulas fed the page's
    constants. Negative: the same formulas fed a fit to analogue
    prototypes are 6.5 dB or more from the browser at 16 kHz.
    Through the switch, a take, the same take low-passed at 3.4 kHz
    and a higher voice, matched within 0.02 LU, read 0.8 LU apart,
    more than the tolerance, and every sound reads 6 to 7 LU lower:
    the switch's gain does not hold the level. Negative: without the
    switch the same check finds them together. Identity: five takes
    of one voice stay within 0.3 LU through it."""
    off, spec, wrong = {}, {}, {}
    for sr, read in CHROME.items():
        hz = np.array([h for h, _ in read], dtype=float)
        db = np.array([d for _, d in read])
        assert {100, 300, 1000, 2000, 8000, 10000, 16000} <= set(hz)
        _, h = sosfreqz(phone.biquads(sr), worN=hz, fs=sr)
        off[sr] = float(np.abs(20.0 * np.log10(np.abs(h)) - db).max())
        spec[sr] = float(np.abs(_switch_db(hz, sr, audition.PHONE_TOGGLE)
            - db).max())
        miss = np.abs(_switch_db(hz, sr, ANALOGUE) - db)
        wrong[sr] = (float(miss.max()), float(hz[miss.argmax()]))
    assert max(off.values()) < 0.002, f"{off}"
    assert max(spec.values()) < 0.002, f"{spec}"
    assert all(w > 6.0 and at == 16000.0 for w, at in wrong.values()), \
        f"the ruler cannot fail: {wrong}"
    take = np.asarray(_voice(1))
    dull = sosfilt(butter(4, 3400.0, fs=SR, output="sos"), take)
    sets = {"treated": [take, dull, np.asarray(_voice(1, SR, 1.6, 200.0))],
            "takes": [np.asarray(_voice(s)) for s in range(1, 6)]}
    dry, wet, drop = {}, {}, []
    for name, xs in sets.items():
        out = _tmp() / "out"
        got = audition.build(dict(_manifest(n=2), items=[dict(
            src=files.sha12(x), role="candidate") for x in xs]), out,
            pool=[(x, SR) for x in xs])
        ids = {e["src"]: e["id"] for e in got["items"]}
        heard = [files.read(out / "page" / "media" / f"{ids[files.sha12(x)]}"
            ".wav") for x in xs]
        was = [loud.short_loud(y, sr) for y, sr in heard]
        dry[name] = max(was) - min(was)
        for rate in CHROME:
            now = [loud.short_loud(_phone(y, sr, rate), rate)
                for y, sr in heard]
            wet[name, rate] = max(now) - min(now)
            drop += [w - d for w, d in zip(now, was, strict=True)]
    assert dry["treated"] < 0.02 and dry["takes"] < 0.02, f"{dry}"
    for rate in CHROME:
        treated, takes = wet["treated", rate], wet["takes", rate]
        assert 0.6 < treated < 1.0, f"{wet}"
        assert treated > audition.MATCH["tol_lu"] > takes, f"{wet}"
        assert takes < 0.3, f"{wet}"
    assert -7.3 < min(drop) and max(drop) < -5.5, f"{drop}"
    _note("the browser against phone.biquads(), worst of eight, at "
            "44.1 and 48 kHz", f"{off[44100]:.4f}, {off[48000]:.4f} dB",
            "< 0.002")
    _note("the analogue fit against the browser, at 16 kHz",
            f"{wrong[44100][0]:.2f}, {wrong[48000][0]:.2f} dB",
            "6.88, 6.52")
    _note("apart with the switch on at 44.1 and 48 kHz: treated set, "
            "five takes", f"{wet['treated', 44100]:.2f} and "
            f"{wet['treated', 48000]:.2f}, {wet['takes', 44100]:.2f} and "
            f"{wet['takes', 48000]:.2f} LU",
            "0.79 and 0.78, 0.21 and 0.20; 0.001 with it off")
    _note("each sound with the switch on", f"{min(drop):+.2f} to "
            f"{max(drop):+.2f} LU", "-6.8 to -6.0")


_DOM = r"""
const vm = require("vm");
const job = JSON.parse(require("fs").readFileSync(0, "utf8"));
// a document with what the page's second half uses and no more. As in
// a browser, an element taken out of the document loses the focus,
// and one appended again is taken out first
const doc = {activeElement: null};
function El(tag) {
  this.tag = tag; this.kids = []; this.at = {}; this.on = {};
  this.parent = null; this.text = "";
}
El.prototype = {
  removeChild: function (c) {
    this.kids.splice(this.kids.indexOf(c), 1);
    c.parent = null;
    if (!doc.body.contains(doc.activeElement)) {
      doc.activeElement = doc.body;
    }
  },
  appendChild: function (c) {
    if (c.parent) { c.parent.removeChild(c); }
    c.parent = this;
    this.kids.push(c);
    return c;
  },
  contains: function (c) {
    for (; c; c = c.parent) { if (c === this) { return true; } }
    return false;
  },
  setAttribute: function (k, v) { this.at[k] = String(v); },
  addEventListener: function (k, f) {
    (this.on[k] = this.on[k] || []).push(f);
  },
  click: function () {
    (this.on.click || []).forEach(function (f) { f({}); });
  },
  focus: function () {
    if (doc.body.contains(this)) { doc.activeElement = this; }
  },
  get textContent() {
    return this.text + this.kids.map(function (k) {
      return k.textContent;
    }).join("");
  },
  set textContent(v) {
    const me = this;
    this.kids.slice().forEach(function (k) { me.removeChild(k); });
    this.text = v;
  },
  all: function (tag) {
    return this.kids.reduce(function (out, k) {
      return out.concat(k.all(tag));
    }, this.tag === tag ? [this] : []);
  }
};
const ids = {};
doc.body = doc.activeElement = new El("body");
["data", "question", "stage", "nav", "prev", "next", "phone", "save", "out",
  "count"].forEach(function (id) {
  ids[id] = doc.body.appendChild(new El("div"));
});
ids.data.text = JSON.stringify(job.data);
doc.getElementById = function (id) { return ids[id]; };
doc.createElement = function (tag) { return new El(tag); };
// sounds: a decode waits until it is let through; a source is live
// from start to stop
const waiting = [], live = [], win = {};
function node() {
  return {gain: {value: 1}, frequency: {value: 0}, Q: {value: 1},
    connect: function () {}};
}
const box = {document: doc, atob: atob, Blob: function () {},
  URL: {createObjectURL: function () { return "blob:"; }},
  addEventListener: function (k, f) { win[k] = f; },
  AudioContext: function () {
    return {destination: node(), createGain: node, createBiquadFilter: node,
      resume: function () {},
      decodeAudioData: function (b, ok) { waiting.push(ok); },
      createBufferSource: function () {
        const s = {connect: function () {},
          start: function () { live.push(s); },
          stop: function () { live.splice(live.indexOf(s), 1); }};
        return s;
      }};
  }};
box.window = box;
vm.runInNewContext(job.script, box);
function control(text, k) {
  if (text[0] === "#") { return ids[text.slice(1)]; }
  return doc.body.all("button").filter(function (b) {
    return b.textContent === text;
  })[k || 0];
}
const out = job.steps.map(function (step) {
  const what = step[0], b = step.length > 1 ? control(step[1], step[2]) : null;
  let held = null;
  if (what === "click") { b.click(); }
  if (what === "press") { doc.activeElement.click(); }
  if (what === "focus") { b.focus(); }
  if (what === "decode") {
    waiting.splice(0).forEach(function (ok) { ok({}); });
  }
  if (what === "leave") {
    held = false;
    win.beforeunload({preventDefault: function () { held = true; }});
  }
  const a = doc.activeElement;
  return {live: live.length, held: held, focus: a.tag + ":" + a.textContent,
    lit: doc.body.all("button").filter(function (x) {
      return x.at["aria-pressed"] === "true";
    }).map(function (x) { return x.textContent; }),
    rows: doc.body.all("li").map(function (li) {
      return li.kids[0].textContent;
    }),
    v: JSON.parse(ids.out.value).answers.map(function (x) { return x.v; })};
});
console.log(JSON.stringify(out));
"""


def _dom(mode: str, steps, edit=lambda s: s) -> list:
    """Run the whole of a page's script under node against a stand-in
    document and audio context, and press its controls: steps are
    ("click" or "focus", label or "#id", which of that label), ("press",)
    which clicks whatever has the focus, ("decode",) which lets every
    waiting decode finish, and ("leave",) which asks the page whether
    it may be left. Returns the state after each
    step: the sources playing, the buttons lit, the list's order, the
    control with the focus, the answers, and what leaving was told."""
    out, _, data, _ = _built(mode)
    exe = shutil.which("node")
    if exe is None:
        raise unittest.SkipTest("node is not on PATH; the page's script "
                "is not run")
    page = (out / "page" / "index.html").read_text(encoding="utf-8")
    script = re.search(r"<script>\n(.*?)</script>", page, re.S).group(1)
    assert script != edit(script) or edit("x") == "x", "the edit hit nothing"
    r = subprocess.run([exe, "-e", _DOM], input=json.dumps(dict(
        script=edit(script), data=data, steps=steps)), capture_output=True,
        text=True, check=False, timeout=120)
    assert r.returncode == 0, r.stderr[-800:]
    return json.loads(r.stdout)


def test_the_page_on_a_stand_in_document():
    """The script's second half, pressed control by control. Each
    behaviour has the script that lacks it as its control."""
    # a sound asked for three times before it has decoded plays once,
    # and one more press stops it
    taps = [("click", "Play")] * 3 + [("decode",), ("click", "Play")]
    got = _dom("yesno", taps)
    assert [g["live"] for g in got] == [0, 0, 0, 1, 0], f"{got}"
    assert got[3]["lit"] == ["Play"] and got[4]["lit"] == [], f"{got[3]}"
    twice = _dom("yesno", taps, lambda s: s.replace(
        "if (turn !== mine) { return; }", ""))
    assert twice[3]["live"] == 2 and twice[4]["live"] == 1, "cannot fail"
    got = _dom("abx", [("click", "A"), ("click", "B"), ("click", "A"),
        ("decode",), ("click", "X"), ("decode",), ("click", "X is A")])
    assert [g["live"] for g in got] == [0, 0, 0, 1, 0, 1, 0], f"{got}"
    assert got[3]["lit"] == ["A"] and got[5]["lit"] == ["X"], f"{got[3]}"
    # an answer leaves its button where it is, lit and with the focus
    _, _, data, key = _built("abx")
    first = data["trials"][0]
    got = _dom("abx", [("focus", "X is A"), ("click", "X is A"),
        ("click", "X is B")])
    assert [g["focus"] for g in got] == ["button:X is A"] * 3, f"{got}"
    assert [g["lit"] for g in got[1:]] == [["X is A"], ["X is B"]]
    assert [g["v"][0] for g in got] == [None, first["a"], first["b"]]
    # rank: a move keeps the focus on the button that made it
    order = "ABCDEFG"
    down = [("focus", "Down", 0)] + [("press",)] * 3
    got = _dom("rank", down)
    assert ["".join(g["rows"]) for g in got] == [order, "BACDEFG", "BCADEFG",
            "BCDAEFG"], f"{got[-1]['rows']}"
    assert [g["focus"] for g in got] == ["button:Down"] * 4, f"{got}"
    lost = _dom("rank", down, lambda s: s.replace("me.focus();", ""))
    assert lost[1]["focus"].startswith("body:"), "the ruler cannot fail"
    assert "".join(lost[-1]["rows"]) == "BACDEFG", f"{lost[-1]['rows']}"
    # rank: the order as shown is an answer once it is kept, and none
    # before; a kept order joins as that order
    _, _, data, key = _built("rank")
    shown = data["trials"][0]["play"]
    got = _dom("rank", [("click", "A"), ("decode",), ("click", "Keep order"),
        ("click", "Up", 1)])
    assert [g["v"][0] for g in got] == [None, None, shown, [shown[1],
        shown[0], *shown[2:]]], f"{got}"
    assert [("Keep order" in g["lit"]) for g in got] == [False, False, True,
            True], f"{got}"
    assert audition.exported(data, got[2]["v"])["answers"][0]["v"] == shown
    st = [audition.stats(audition.join(audition.exported(data, g["v"]), key))
            for g in got[1:3]]
    assert [x["answered"] for x in st] == [False, True], f"{st}"
    # leaving: the page holds on while an answer is not yet saved
    got = _dom("yesno", [("leave",), ("click", "Yes"), ("leave",),
        ("click", "#save"), ("leave",), ("click", "No"), ("leave",)])
    assert [g["held"] for g in got] == [False, None, True, None, False, None,
            True], f"{[g['held'] for g in got]}"
    free = _dom("yesno", [("click", "Yes"), ("leave",)], lambda s: s.replace(
        "saved = false;", ""))
    assert free[1]["held"] is False, "the ruler cannot fail"


# ---------------------------------------------------------- command line

def _run(*args, cwd=None):
    """python3 tools/audition.py ... -> (exit status, stdout, stderr)"""
    env = dict(os.environ, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
    r = subprocess.run([sys.executable, str(ROOT / "tools" / "audition.py"),
        *map(str, args)], capture_output=True, text=True, check=False,
        env=env, cwd=cwd)
    return r.returncode, r.stdout, r.stderr


def test_cli_builds_and_joins_and_names_no_directory():
    with tempfile.TemporaryDirectory() as d:
        d = Path(d)
        roles = dict(zip(_pool_dir(d, 3), ("candidate", "foil", "foil"),
            strict=True))
        m = dict(_manifest("yesno"), items=[dict(src=h, role=r)
            for h, r in roles.items()])
        (d / "m.json").write_text(json.dumps(m))
        code, out, err = _run("build", d / "m.json", "--out", d / "out")
        assert code == 0 and err == "", f"{code} {err}"
        assert _leaks((out + err).encode(), d.name) == [], out
        rows = out.splitlines()
        key = json.loads((d / "out" / "key.json").read_text())
        assert rows[0].startswith(f"page {key['page']}  yesno  4 sounds  "
                "short "), rows[0]
        assert len(rows) == 5 and sorted(r.split()[:2] for r in rows[1:4]) \
            == sorted([h, r] for h, r in roles.items()), out
        assert rows[-1] == "wrote page/index.html  key.json  page/media/"
        # --seed is build's seed: another sitting, the one build deals
        code, _, err = _run("build", d / "m.json", "--out", d / "s1",
                "--seed", 1)
        other = json.loads((d / "s1" / "key.json").read_text())
        assert code == 0 and other["seed"] == [0, 1], f"{code} {err}"
        assert key["page"] != other["page"] == audition.build(d / "m.json",
                d / "s1b", 1, pool=d)["page"], other["page"]
        # a sitting, written as the page writes it, and joined
        data = audition.page_data((d / "out" / "page"
            / "index.html").read_text())
        (d / "v.json").write_text(json.dumps(audition.exported(data,
            ["yes"] * 4)))
        code, out, err = _run("join", d / "v.json", d / "out" / "key.json",
                "--json")
        assert code == 0 and err == "", f"{code} {err}"
        got = json.loads(out)
        want = audition.join(d / "v.json", d / "out" / "key.json")
        assert got["verdicts"] == want and got["stats"] == audition.stats(
                want), out
        assert got["stats"]["false_alarm_rate"] == 1.0, f"{got['stats']}"
        (d / "r.json").write_text(json.dumps([dict(sha12=h, lufs=-20.0 - i)
            for i, h in enumerate(roles)]))
        code, out, err = _run("join", d / "v.json", d / "out" / "key.json",
                "--json", "--readings", d / "r.json")
        assert code == 0 and [r["readings"] for r in json.loads(out)[
            "verdicts"]] == [dict(lufs=-20.0 - list(roles).index(r["src"]))
                for r in want], out
        # strict JSON: a rate with nothing under it prints as null
        (d / "v0.json").write_text(json.dumps(audition.exported(data,
            [None] * 4)))
        code, out, err = _run("join", d / "v0.json", d / "out" / "key.json",
                "--json")
        assert code == 0 and "NaN" not in out, out
        assert json.loads(out)["stats"]["hit_rate"] is None, out
        code, out, err = _run("join", d / "v.json", d / "out" / "key.json")
        assert code == 0 and "false_alarm_rate: 1.0000" in out, out
        assert _leaks((out + err).encode(), d.name) == [], out
        # refusals: one line on stderr, exit 1, no directory, no name;
        # input of the wrong shape is refused the same way
        (d / "r1.json").write_text('[{"lufs": -20.0}]')
        (d / "r2.json").write_text('"none"')
        (d / "m2.json").write_text(json.dumps(dict(m, match=dict(
            ruler=["short"]))))
        join = ("join", d / "v.json", d / "out" / "key.json", "--readings")
        for args, why in (
                ((*join, d / "r1.json"), "readings must be"),
                ((*join, d / "r2.json"), "readings must be"),
                ((*join, d / "m.json"), "readings must be"),
                (("build", d / "m2.json", "--out", d / "o2"),
                    "match holds ruler"),
                (("build", d / "m.json", "--out", d / "out"), "not empty"),
                (("build", d / "none.json", "--out", d / "o2"),
                    "No such file or directory"),
                (("build", d / "m.json", "--out", d / "o2", "--pool",
                    d / "out"), "not in the pool"),
                (("join", d / "out" / "key.json", d / "v.json"),
                    "in that order")):
            code, out, err = _run(*args)
            assert code == 1 and out == "", f"{args[0]}: {code} {out}"
            assert err.startswith("audition: ") and why in err, err
            assert len(err.splitlines()) == 1, err
            assert _leaks(err.encode(), d.name) == [], err
        assert not (d / "o2").exists(), "a refused build wrote"
        code, out, err = _run("build", d / "m.json")
        assert code == 2 and out == "" and "--out" in err, f"{code} {err}"
        # the guard, against a stand-in tree and in this process
        err = io.StringIO()
        with _tree(d.resolve()), contextlib.redirect_stderr(err):
            code = audition.main(["build", str(d / "m.json"), "--out",
                str(d / "o3")])
        assert code == 1 and err.getvalue() == ("audition: inside the work "
                "tree: write under render/ or outside it\n"), err.getvalue()
        assert not (d / "o3").exists(), "a refused build wrote"


def test_audition_imports_only_what_a_tool_may():
    """numpy, scipy, the standard library, and of loam only
    loam.mic.files, loam.mic.loud and loam.mic.phone."""
    tree = ast.parse((ROOT / "tools" / "audition.py").read_text())
    seen, ours = set(), set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            seen |= {a.name.split(".")[0] for a in node.names}
        elif isinstance(node, ast.ImportFrom) and node.level == 0:
            seen.add(node.module.split(".")[0])
            if node.module.startswith("loam"):
                ours |= {f"{node.module}.{a.name}" for a in node.names}
    assert seen <= ALLOWED, f"{seen - ALLOWED}"
    assert ours == {"loam.mic.files", "loam.mic.loud",
            "loam.mic.phone"}, f"{ours}"


# ---------------------------------------------------------------- runner

def _main() -> int:
    fails = skips = 0
    tests = [(k, v) for k, v in globals().items()
            if k.startswith("test_") and callable(v)]
    for name, fn in tests:
        NOTES.clear()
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
        for line in NOTES:
            print(f"     {line}")
    print(f"{len(tests) - fails - skips} ok, {skips} skipped, {fails} failed")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(_main())
