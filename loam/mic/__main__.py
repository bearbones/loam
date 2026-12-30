"""The wing from a shell: look at a take, and level one.

    python3 -m loam.mic info FILE... [--json] [--names]
            [--mono-as dual|single]
    python3 -m loam.mic level FILE --to LUFS --out PATH
            [--mode integrated|short|active|speaker] [--profile NAME]
            [--peak DB] [--limit] [--bits 16|24|32] [--force]
            [--json] [--names]

info prints rulers.info() for each file as one aligned row, then the
warnings; level moves a file to a loudness target with
loud.normalize() and writes a WAV.

What is printed on stdout names a take by its sha12, the twelve hex
digits of its decoded samples, and by nothing else: a table or a
JSON report pasted into a note or redirected into a file says what
was measured and not what the file was called or where it lives.
Rows come in the order the files were given. --names labels by the
last part of each path as it was typed, for a terminal nobody is
copying from: in place of the sha12 in a table or a text report,
beside it in JSON. Errors go to stderr and name the file that way
always (a file that cannot be read has no sha12); no stream ever
holds a directory.

level never writes over its own source, and writes over another
existing file only with --force.

Exit status: 0 done; 1 a file could not be read, measured or
written (the others are still done); 2 the command line was wrong;
3 level wrote its file but the target was not reached: the peak
ceiling held the gain back, or with --limit the limiter could not
make up the difference within its bounds, or (the ceiling not in
the way) the reading did not follow the gain. The message says
which.
"""

import argparse
import json
import math
import os
import sys
from pathlib import Path

from . import files

MISS_DB = 0.1       # level: a miss under this is the target met

# info table: (heading, key, format); a reading that does not exist
# (NaN) prints as "-"
_COLS = (
    ("rate", "sr", "{:d}"),
    ("ch", "channels", "{:d}"),
    ("codec", "codec", "{}"),
    ("secs", "secs", "{:.2f}"),
    ("peak", "peak_db", "{:.1f}"),
    ("tpeak", "true_peak_db", "{:.1f}"),
    ("LUFS", "lufs", "{:.1f}"),
    ("short", "short_lufs", "{:.1f}"),
    ("crest", "crest_db", "{:.1f}"),
    ("centr", "centroid_hz", "{:.0f}"),
    ("hpass", "highpass_hz", "{:.0f}"),
    ("band", "bandwidth_hz", "{:.0f}"),
    ("floor", "floor_db", "{:.1f}"),
    ("dc", "dc_db", "{:.1f}"),
    ("clip", "clipped_runs", "{:d}"),
)


def _label(arg: str) -> str:
    """The name a file goes by in anything printed: the last part of
    its path, with any byte that is not UTF-8 shown as a replacement
    character (such a name reaches Python as a lone surrogate, which
    no stream can print)."""
    name = os.path.basename(os.path.normpath(arg)) or arg
    return os.fsencode(name).decode("utf-8", "replace")


def _spellings(arg: str) -> list:
    """The ways a message may spell the path of arg, longest first:
    resolved, absolute, and as typed. Nothing here may raise: this
    runs while an error is being reported, and a name the resolver
    cannot follow (a symlink loop, on Python up to 3.12) is simply
    not spelled that way."""
    full = Path(os.path.expanduser(arg))
    out = [full.absolute(), Path(arg)]
    try:
        out.insert(0, full.resolve())
    except (OSError, RuntimeError):
        pass
    return out


def _why(e: Exception, arg: str) -> str:
    """An error as one line with no directory in it. The operating
    system's own messages carry the whole path; ffmpeg's complaint
    about a file it cannot read is scrubbed where it is raised
    (files._run), and once more here."""
    if isinstance(e, MemoryError):
        text = "not enough memory to read or measure this file"
    elif isinstance(e, OSError) and e.strerror:
        text = e.strerror
    elif isinstance(e, PermissionError):
        # files.guard_out: its message spells the path out
        text = ("inside the work tree: write under render/ or "
                "outside the tree")
    else:
        text = str(e) or type(e).__name__
    for path in _spellings(arg):
        text = text.replace(str(path), _label(arg))
        text = text.replace(str(path.parent) + os.sep, "")
    return " ".join(text.split())


def _fail(arg: str, e: Exception) -> None:
    print(f"loam.mic: {_label(arg)}: {_why(e, arg)}", file=sys.stderr)


def _plain(v):
    """A value JSON can hold: NaN and the infinities become null."""
    if isinstance(v, float) and not math.isfinite(v):
        return None
    if isinstance(v, dict):
        return {k: _plain(u) for k, u in v.items()}
    if isinstance(v, (list, tuple)):
        return [_plain(u) for u in v]
    return v


def _cell(fmt: str, v) -> str:
    if v is None or (isinstance(v, float) and math.isnan(v)):
        return "-"
    return fmt.format(v)


def _table(rows, head: str) -> str:
    """Rows of (label, info dict) as text: labels left, numbers
    right, one heading line."""
    head = [head] + [h for h, _, _ in _COLS]
    body = []
    for name, d in rows:
        d = dict(d)
        dc = abs(d["dc"])
        d["dc_db"] = 20.0 * math.log10(dc) if dc > 0.0 else -math.inf
        body.append([name] + [_cell(f, d[k]) for _, k, f in _COLS])
    wide = [max(len(r[i]) for r in [head] + body) for i in range(len(head))]
    lines = []
    for r in [head] + body:
        cells = [r[0].ljust(wide[0])]
        cells += [c.rjust(w) for c, w in zip(r[1:], wide[1:], strict=True)]
        lines.append("  ".join(cells).rstrip())
    return "\n".join(lines)


# everything a file can do wrong: unreadable, not audio, a backend
# missing or failing, a header that asks for more memory than exists
_BAD = (OSError, ValueError, RuntimeError, MemoryError)


def _info(args) -> int:
    from . import rulers
    rows, bad = [], 0
    for arg in args.files:
        try:
            rows.append((_label(arg), rulers.info(arg, args.mono_as)))
        except _BAD as e:
            _fail(arg, e)
            bad += 1
    if args.json:
        print(json.dumps([dict(dict(file=name) if args.names else {},
                **_plain(d)) for name, d in rows], indent=1))
    elif rows:
        shown = [(name if args.names else d["sha12"], d) for name, d in rows]
        print(_table(shown, "file" if args.names else "take"))
        print("levels in dB re full scale (peak, floor, dc), dBTP "
                "(tpeak) and LUFS; centr, hpass and band in Hz")
        for name, d in shown:
            for w in d["warnings"]:
                print(f"{name}: {w}")
    return 1 if bad else 0


def _depth(meta: dict) -> int:
    """Bits for the levelled copy: the source's own depth where the
    writer has it (16 or 24-bit PCM, 32-bit float), else 24, which
    holds anything an 8-bit or a lossy source carried."""
    codec = meta["codec"]
    for stem, bits in (("pcm_s16", 16), ("pcm_s24", 24), ("pcm_f32", 32)):
        if codec.startswith(stem):
            return bits
    return 24


def _taken(arg: str, out: Path, force: bool):
    """Why `level` may not write to out, or None. Its own source is
    never written over: the take would be gone, requantised by its
    own levelled copy. Any other file that is already there needs
    --force."""
    if not out.exists():
        return None
    try:
        if os.path.samefile(arg, out):
            return "is the source itself: choose another --out"
    except OSError:
        pass
    return None if force else "exists: pass --force to replace it"


def _level(args) -> int:
    from . import loud
    arg = args.file
    try:
        out = files.guard_out(args.out)
        why = _taken(arg, out, args.force)
        if why is not None:
            raise FileExistsError(0, why)
    except OSError as e:
        _fail(args.out, e)
        return 1
    try:
        meta = files.probe(arg)
        x, sr = files.read(arg)
        y, rep = loud.normalize(x, sr, args.to, peak_db=args.peak,
                mode=args.mode, limit=args.limit, mono_as=args.mono_as,
                profile=args.profile)
        bits = args.bits or _depth(meta)
    except _BAD as e:
        _fail(arg, e)
        return 1
    try:
        wrote = files.write(out, y, sr, bits=bits)
    except _BAD as e:
        _fail(args.out, e)
        return 1
    missed = abs(rep["shortfall"]) > MISS_DB
    unit = "LUFS" if args.mode != "speaker" else "dB"
    named = dict(file=_label(arg), out=_label(args.out)) if args.names else {}
    report = dict(named, source=files.sha12(x), sha12=wrote["sha12"], sr=sr,
            bits=bits, frames=wrote["frames"], **rep)
    if args.json:
        print(json.dumps(_plain(report), indent=1))
    else:
        a, b = ((named["file"], named["out"]) if args.names
                else (report["source"], report["sha12"]))
        print(f"{a} -> {b}  ({sr} Hz, {bits} bit)")
        print(f"  {args.mode:<10} {rep['measured']:8.2f} -> "
                f"{rep['achieved']:.2f} {unit}  (target {rep['target']:.2f})")
        print(f"  gain       {rep['gain_db']:+8.2f} dB")
        if rep["reduction_db"] > 0.0:
            print(f"  limiter    {-rep['reduction_db']:+8.2f} dB at the "
                    "highest peak")
        print(f"  true peak  {rep['peak_db']:8.2f} dBTP  "
                f"(ceiling {args.peak:.2f})")
        if rep["short"] and args.mode == "integrated":
            print("  under 3 s: an integrated reading is rough here; "
                    "--mode short is the better ruler")
    if missed:
        if not rep["limited_by_peak"]:
            # the ceiling was never in the way, so neither message
            # about it is true
            why = "the reading did not follow the gain"
            if args.mode == "integrated":
                why += (": blocks of the take cross the -70 LUFS gate "
                        "as the gain moves (--mode short has no gate)")
        elif args.limit:
            why = ("the limiter could not make up the difference within "
                    f"its bounds (gain {rep['gain_db']:+.2f} dB, "
                    f"{rep['reduction_db']:.2f} dB taken off the peaks)")
        else:
            why = ("the peak ceiling held the gain back (--limit may "
                    "bring it closer)")
        print(f"loam.mic: {_label(arg)}: {rep['shortfall']:+.2f} dB short "
                f"of the target: {why}", file=sys.stderr)
        return 3
    return 0


def _parser() -> argparse.ArgumentParser:
    from . import loud
    p = argparse.ArgumentParser(prog="python3 -m loam.mic",
            description="Look at a recorded take, and level one.")
    sub = p.add_subparsers(dest="cmd", required=True)
    mono = dict(choices=("dual", "single"), default="dual",
            help="how a mono file is played: into both speakers "
            "(dual, the default) or one (single, 3 LU lower: what a "
            "file meter prints)")

    a = sub.add_parser("info", help="the intake check: one row per file",
            description="Container, level, loudness, occupied band, "
            "noise floor, offset and clipped runs of each file, then "
            "what to know before working on it.")
    a.add_argument("files", nargs="+", metavar="FILE")
    a.add_argument("--json", action="store_true",
            help="one JSON list instead of the table")
    a.add_argument("--names", action="store_true",
            help="label rows by file name instead of sha12 (not for "
            "output that will be kept)")
    a.add_argument("--mono-as", **mono)
    a.set_defaults(run=_info)

    b = sub.add_parser("level", help="move a file to a loudness target",
            description="One gain to reach the target, never past "
            "the true-peak ceiling; writes a WAV. Exit 3 when the "
            "result is short of the target.")
    b.add_argument("file", metavar="FILE")
    b.add_argument("--to", type=float, required=True, metavar="LUFS",
            help="the reading wanted (dB re full scale for the phone "
            "speaker profiles)")
    b.add_argument("--out", required=True, metavar="PATH",
            help="WAV to write; refused inside the work tree unless "
            "under render/")
    b.add_argument("--mode", default="integrated",
            choices=("integrated", "short", "active", "speaker"),
            help="the ruler: integrated (default; lines and beds over "
            "3 s), short (effects), active (one short line, its "
            "silence left out), speaker (a small-speaker profile)")
    b.add_argument("--profile", default="phone_line",
            choices=sorted(loud.PROFILES),
            help="small-speaker measure for --mode speaker "
            "(default phone_line)")
    b.add_argument("--peak", type=float, default=-1.0, metavar="DB",
            help="true-peak ceiling in dBTP (default -1.0)")
    b.add_argument("--limit", action="store_true",
            help="reach the target through a limiter when the ceiling "
            "is in the way, instead of stopping short")
    b.add_argument("--bits", type=int, choices=(16, 24, 32),
            help="depth of the WAV (default: the source's when it is "
            "16, 24 or 32-float, else 24)")
    b.add_argument("--force", action="store_true",
            help="replace PATH if it exists (never the source itself)")
    b.add_argument("--json", action="store_true",
            help="the report as JSON instead of text")
    b.add_argument("--names", action="store_true",
            help="name the two files in the report instead of by "
            "sha12 (JSON holds both)")
    b.add_argument("--mono-as", **mono)
    b.set_defaults(run=_level)
    return p


def main(argv=None) -> int:
    args = _parser().parse_args(argv)
    return args.run(args)


if __name__ == "__main__":
    sys.exit(main())
