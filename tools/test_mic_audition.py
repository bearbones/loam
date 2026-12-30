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
installed (the test skips with the reason where it is not).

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
import unittest
from fractions import Fraction
from functools import lru_cache
from pathlib import Path

import numpy as np
from scipy.signal import butter, sosfilt, sosfiltfilt
from scipy.stats import binom, multivariate_normal, norm

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))
import audition  # noqa: E402

from loam.mic import MissingBackend, files, loud  # noqa: E402

MARK = "QZXJ_marker_take_7731"      # stands in for a private file name
SR = 24000
GAINS = (0.0, -3.0, 2.0, -6.0, 1.0, -1.0)       # dB, voice by voice
ALLOWED = {"argparse", "base64", "hashlib", "json", "math", "os", "re",
        "sys", "pathlib", "numpy", "scipy", "loam"}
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
    roles = ("candidate", "foil", "candidate", "foil", "candidate", "foil")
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
    assert data["phone"] == dict(hp_hz=887.0, hp_q=0.46, lp_hz=6145.0,
            lp_q=0.89, gain_db=1.9), f"{data['phone']}"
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
    whatever was done to their level, rate, length or band; other
    takes of the same voice, a take played 6 % fast and noise read
    far under CORR_MAX."""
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
    assert 0.93 < got["300 Hz to 3.4 kHz"] < 0.97, f"{got}"
    takes = [audition.corr(_voice(s), SR, ref, SR) for s in range(2, 14)]
    fast = audition.corr(files.warp(ref, SR, 1.06), SR, ref, SR)
    noise = audition.corr(0.1 * np.random.default_rng(0).standard_normal(n),
            SR, ref, SR)
    assert 0.2 < max(takes) < 0.4 and fast < 0.25 and noise < 0.05, \
        f"{max(takes)} {fast} {noise}"
    assert max(takes) < audition.CORR_MAX < got["300 Hz to 3.4 kHz"]
    assert audition.corr(ref, SR, ref, SR) == audition.corr(ref, SR, ref, SR)
    assert audition.corr(np.zeros(1000), SR, ref, SR) == 0.0
    # the register: a sound of 0.4 s is one or two syllables, and
    # another take of the same voice can pass for a copy of it
    brief = max(audition.corr(_voice(s, secs=0.4), SR, ref, SR)
            for s in range(20, 32))
    assert brief > audition.CORR_MAX, f"{brief}"
    _note("copies: least, and through a 300-3400 Hz band",
            f"{min(v for k, v in got.items() if k != '300 Hz to 3.4 kHz'):.6f}"
            f", {got['300 Hz to 3.4 kHz']:.3f}", "> 0.9999, 0.95")
    _note("other takes (most of 12), 6 % fast, noise", f"{max(takes):.3f}, "
            f"{fast:.3f}, {noise:.3f}", f"under CORR_MAX {audition.CORR_MAX}")
    _note("other takes of 0.4 s (most of 12)", f"{brief:.3f}",
            "over the bound: outside the register")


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
    names, hashes = [f"{MARK}.wav", "ab.wav", "Evening Take.WAV"], _hashes()
    bad = {f"Is {MARK} the cleaner one?": "the name of a file",
            f"Is {MARK.lower()}.wav clean?": "the extension",
            "Is evening take better?": "the name of a file",
            "Is AB.WAV better?": "the extension",
            "Compare with /srv/takes/one": "a path",
            "Compare with ~/takes/one": "a path",
            "Compare with ../raw/one": "a path",
            "Compare with C:\\takes\\one": "a backslash",
            "Is line3.flac better?": "the extension",
            f"Is {hashes[2]} better?": "the sha12 of a sound"}
    for text, why in bad.items():
        got = audition._leak(text, names, hashes)
        assert got is not None and got.startswith(why), f"{text!r}: {got}"
    for text in ("Which is the clearest?", "Yes/no: is A or B "
            "brighter?", "Heard 24/7, which tires first?", "Either / or?",
            "Is ab better?", "Is it an evening recording? Take your time.",
            "Rate the wave of level, e.g. flat."):
        assert audition._leak(text, names, hashes) is None, text
    # through build, from a directory whose files carry the name
    with tempfile.TemporaryDirectory() as d:
        pool, out = Path(d) / "pool", Path(d) / "out"
        clean = dict(_manifest("yesno"), items=[dict(src=h, role="candidate")
            for h in _pool_dir(pool, 3)])
        (pool / "notes.txt").write_text("not a sound")
        for field, why in (("question", "the question"),
                ("answers", "the second answer")):
            text = f"Is it {MARK} 0?"
            m = dict(clean, **{field: text if field == "question"
                else ["Yes", text]})
            msg = _refused(lambda m=m: audition.build(m, out, pool=pool),
                    f"{why} holds the name of a file in the pool")
            assert MARK not in msg and not out.exists(), msg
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
        (dict(base, match=dict(peak_dbtp=1.0)), "match.peak_dbtp"),
        (dict(base, match=dict(tol_lu=0.0)), "match.tol_lu"),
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
        else:
            assert [r["say"] for r in rows] == answers
            assert [r["phone"] for r in rows] == [a is not None
                    for a in answers], "a trial left alone has no switch"
    # the controls: another page's verdicts, and answers no page gives
    _, _, data, key = _built("rank")
    _, _, other, _ = _built("rank", 1)
    order = data["trials"][0]["play"]
    assert other["page"] != data["page"]
    _refused(lambda: audition.join(audition.exported(other, [order]), key),
            "another page")
    for v in (order[:-1], order[:-1] + ["s99"], "s01", [1, 2, 3, 4, 5, 6, 7]):
        _refused(lambda v=v: audition.join(audition.exported(data, [v]), key),
                "answer 0 is not one this page can give")
    _refused(lambda: audition.join(key, key), "in that order")
    _refused(lambda: audition.exported(data, []), "1 trials, 0 answers")
    # nothing moved: a row per sound, no rank, and stats says so
    rows = audition.join(audition.exported(data, [None]), key)
    st = audition.stats(rows)
    assert [r["rank"] for r in rows] == [None] * 7 and not st["answered"]
    assert st["duplicate_distance"] is None and st["duplicate_p"] is None


def test_encoded_media():
    """codec="mp3": the media and what the page carries are mp3, and
    the key states the level each decodes to. This encoder returns
    every item 0.45 dB lower, so the items still agree; an encoder
    that moved them apart would be refused."""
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
    a high-pass at 887 Hz and a low-pass at 6145 Hz in series and
    +1.9 dB. A Web Audio high-pass or low-pass takes its Q in
    decibels: 0.46 is -6.74 dB and 0.89 is -1.01 dB, and a script
    that hands the numbers over as they are is the control."""
    out, _, data, _ = _built("rank")
    got = _node(out, data, [])
    assert got["off"] == [1, 0] == got["back"], f"{got['off']}"
    assert got["on"][0] == 0 and abs(got["on"][1] - 10 ** (1.9 / 20)) < 1e-12
    assert got["chain"], "not input -> high-pass -> low-pass -> out"
    for name, kind, hz, q in (("hp", "highpass", 887.0, 0.46),
            ("lp", "lowpass", 6145.0, 0.89)):
        assert got[name][:2] == [kind, hz], f"{got[name]}"
        assert abs(got[name][2] - 20.0 * math.log10(q)) < 1e-9, f"{got[name]}"
    plain = _node(out, data, [], lambda s: s.replace(
        "20 * Math.log(p.hp_q) / Math.LN10", "p.hp_q"))
    assert plain["hp"][2] == 0.46 != got["hp"][2], "the ruler cannot fail"
    _note("Q handed to the two filters", f"{got['hp'][2]:.3f}, "
            f"{got['lp'][2]:.3f} dB", "-6.745, -1.012")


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
        # refusals: one line on stderr, exit 1, no directory, no name
        for args, why in (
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
    loam.mic.files and loam.mic.loud."""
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
    assert ours == {"loam.mic.files", "loam.mic.loud"}, f"{ours}"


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
