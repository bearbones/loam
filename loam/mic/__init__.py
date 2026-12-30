"""loam.mic — what came through a microphone.

The rest of loam synthesises: every sound starts as numbers and a
seed. This wing takes sound that already exists (a recorded voice,
a foley take, a reference effect) and reads it, measures it,
reshapes it and writes it back out. The rules below are deltas to
loam's own, not a second culture.

1. Rate travels with the signal. Kernels are `f(x, sr, ...)`, a
   target rate is always called `to_sr`, and `read` returns
   `(x, sr)`. There is no clip class.
2. One-shots. Nothing wraps; a tail extends the array.
3. No hidden gain. Nothing peak-normalises. Level moves only by an
   explicit gain or a loudness target, and over-range on write
   raises unless the caller says `over="limit"` or `"allow"`.
4. Channels are explicit: `(n,)` or `(n, ch)` float64, and nothing
   mixes down on its own (`to_mono` is the caller's call). Functions
   that model one channel raise on 2-D.
5. Deterministic PCM: `seed: int = 0`, no wall clock. Encoded bytes
   (mp3, vorbis) are not promised identical across ffmpeg builds.
6. Dependencies: numpy, scipy and the standard library. The ffmpeg
   binary is optional; a function that needs it raises
   `MissingBackend` with the reason, and tests skip with it.
7. No implicit analysis. A kernel never runs a pitch tracker or a
   segmenter behind the caller's back.
8. Every analysis states the band and the rate it ran on.
9. Private input stays private. Writers refuse paths inside any
   work tree of the repository outside `render/` (`guard_out`); no
   artefact carries a path, a user or host name, a wall-clock time
   or a source file name; a source is named by `sha12` of its
   decoded samples, on the command line too; every ffmpeg call
   that writes or decodes audio strips metadata, and what ffmpeg
   says about a file it cannot read has the path taken out before
   it is raised.
10. Three controls per capability: a known answer, a negative
    control the ruler must fail, and an identity control.

Signals are float64 at nominal full scale 1.0, mono as `(n,)` and
multi-channel as `(n, ch)`.

What is where. The package's own names are the doors and the small
edits, everything that turns a file into `(x, sr)` and back or moves
samples without judging them: `read`, `probe`, `write`, `encode`,
`resample`, `warp`, `to_mono`, `gain_db`, `condition`,
`phone_channel`, `sha12`, `guard_out`, `need`, and `MissingBackend`.
Measures and level moves stay behind their module's name, because
the name is half of what they say: `loud.integrated`,
`loud.active_loud`, `loud.session_gain`, `loud.limit`,
`loud.normalize`, `rulers.card`, `rulers.info`, and for a sound as a
phone's own speaker plays it `phone.speaker`, `phone.loss`,
`phone.virtual_bass`. All four modules are imported with the
package:

    from loam.mic import read, write, loud, phone, rulers

`python3 -m loam.mic info FILE...` and `level FILE --to LUFS --out
PATH` are the same things from a shell. docs/recorded-audio.md is
the reference.
"""


class MissingBackend(RuntimeError):
    """An optional backend (the ffmpeg binary) is absent. The
    message is the reason and, where there is one, the install line.
    Tests turn it into a skip."""


# MissingBackend is defined above these imports because files.py
# imports it from here.
from . import files, loud, phone, rulers  # noqa: E402
from .files import (  # noqa: E402
    condition,
    encode,
    gain_db,
    guard_out,
    need,
    phone_channel,
    probe,
    read,
    resample,
    sha12,
    to_mono,
    warp,
    write,
)

__all__ = [
    "MissingBackend",
    "condition",
    "encode",
    "files",
    "gain_db",
    "guard_out",
    "loud",
    "need",
    "phone",
    "phone_channel",
    "probe",
    "read",
    "resample",
    "rulers",
    "sha12",
    "to_mono",
    "warp",
    "write",
]
