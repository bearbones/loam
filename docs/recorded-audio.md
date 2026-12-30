# Recorded sound: `loam.mic`

The rest of loam synthesises sound from numbers and a seed. `loam.mic` works on
sound that already exists (a recorded voice, a foley take, a reference effect):
it reads and writes files, changes the sample rate, measures level, loudness,
noise floor, occupied band and clipping, moves a sound to a loudness
target, and reads a sound as a phone's own speaker plays it. This page is
the reference for the wing: its contract, its dependency tiers, how it keeps
private recordings private, the public API, every ruler with its controls
and the range it is valid in, the theory behind what is implemented, and the
known limits. `tools/audition.py`, which builds a blind listening page from
such sounds, has its own section.

Claims are tagged with their source. `(measured: name)` names the test in
`tools/test_mic_*.py`, or the experiment under `experiments/`, that
exercises the behaviour described. A test asserts a bracket around each
figure, in places a wide one, and run as a script it prints some of the
figures themselves. A figure the test prints can be read from its output. A
figure it does not print was measured once, on the build named under
Verification, and the test holds only the bracket around it. `(unpinned)`
marks a value that was measured once during development and is not pinned
by a test at all. `(literature: ...)` names a published source;
`(closed form)` marks a value that follows from a formula stated beside it.

```python
from loam.mic import read, write, loud, rulers

x, sr = read("render/take.wav")
print(rulers.card(x, sr))
y, report = loud.normalize(x, sr, -18.0)
write("render/take_level.wav", y, sr, bits=24)
```

## Terms

- **Take**: one recording: the samples of one file, as `read` returns them.
- **One-shot**: a sound played once from its first sample to its last, as
  opposed to the seamless loops the rest of loam renders.
- **Ruler**: a function that measures a signal and returns numbers without
  changing it: every function of `loam.mic.rulers` and every measure of
  `loam.mic.loud`.
- **Card**: the dict `rulers.card` returns: every reading of one take as
  plain numbers, with no name and no path in it.
- **Control**: a test signal whose correct reading is known beforehand; rule
  10 of the contract names the three kinds.
- **Register**: the conditions under which a ruler's reading means what its
  name says.
- **Profile**: one entry of `loud.PROFILES`: a model of a small speaker and
  the ruler read through it.
- **Set**: the clips that are levelled together by one gain, such as the
  lines of one voice from one session (`loud.session_loud`,
  `loud.session_gain`).
- **Active**: the part of a clip that is sound and not the silence round
  it, as `loud.active_loud` finds it.
- **Speech-like signal**: the tests' synthetic stand-in for a voice, a
  gliding harmonic source through three resonances cut into syllables and
  pauses (`_talk` in `tools/test_mic_loud.py`).
- **`sha12`**: twelve hex digits of the SHA-256 of a take's decoded samples,
  the name a take goes by in output.

## Contract

The wing follows loam's existing rules with these differences.

1. **The rate travels with the signal.** Every kernel is `f(x, sr, ...)`. A
   target rate is always named `to_sr`. `read` returns `(x, sr)`; there is no
   clip class and no module-level rate. Functions shared with the rest of loam
   (`loam.spectral.stft`, `istft`) take no rate at all; `frame_times` takes it
   as a required argument.
2. **One-shots.** Nothing wraps around the end of the array. A tail (a filter's
   ring, a pad) extends the array.
3. **No hidden gain.** Nothing peak-normalises. Level changes only through
   `gain_db`, `loud.normalize` or `loud.limit`, each of which states the gain
   it applies. `loud.session_gain` computes a gain for a set of clips and
   applies none. `write` and `encode` raise on samples beyond full scale
   unless the caller passes `over="limit"` or `over="allow"`.
4. **Channels are explicit.** Signals are float64 at nominal full scale
   1.0, `(n,)` for one channel and `(n, ch)` for more. No function mixes
   channels down on its own: `to_mono`, or `read(..., mono=True)`, is always
   the caller's call. Functions that model one channel (`phone_channel`, the
   phone speaker profiles) raise on 2-D input; the loudness measures,
   `limit`, `write` and `encode` take one or two channels; the other file
   functions and the rulers take any number.
5. **Deterministic PCM.** Randomness takes `seed: int = 0` and
   `np.random.default_rng(seed)`; nothing reads the clock. The same input
   gives the same WAV bytes. Encoded bytes (mp3, Vorbis) are not promised to
   be identical across ffmpeg builds.
6. **Dependencies in tiers** (see below). A function whose backend is
   absent raises `MissingBackend` with the reason; tests skip with that
   reason.
7. **No implicit analysis.** A kernel does not run a pitch tracker or a
   segmenter on its own initiative. A function that needs such a result takes
   it as an argument. No function in the wing runs one.
8. **Every analysis states its band and rate.** Each ruler's docstring and its
   entry below say what band it reads and at what rate (for example,
   `card()["centroid_hz"]` is read at the clip's own rate and covers 0 to
   half of it; a K-weighted reading of a clip under 22.05 kHz is taken on a
   copy oversampled to 48 kHz or just past it).
9. **Private input stays private**, by mechanisms that are tested (see
   Privacy).
10. **Three controls per capability**: a known-answer control, a negative
    control that the ruler must fail, and an identity control (neutral
    parameters change nothing, or the reading does not move under a change
    that should not move it). Each gate is set between measured true and
    false cases.

## Dependency tiers

| Tier | What | Where it may be imported |
| --- | --- | --- |
| 0 | numpy, scipy, the standard library | anywhere under `loam/`; everything in `loam.mic` |
| 0, optional binary | `ffmpeg` (and `ffprobe` beside it) | called as a subprocess by `loam.mic.files`; absent, the functions that need it raise `MissingBackend` |
| out of tree | model-based or GPL packages (parselmouth, torch, onnxruntime) | never under `loam/`; only in out-of-process scripts under `tools/` or `experiments/` |

What works without ffmpeg: reading and writing PCM and float WAV (with
`to_sr` and `mono`), `resample`, `warp`, the small edits, every loudness
measure, every ruler, everything in `loam.mic.phone`, `info` and `level` on
WAV files, and `phone_channel(..., aac_kbps=None)`. What needs it: reading any other
container, `encode`, `probe` on non-WAV files, and the AAC stage of
`phone_channel` (measured: `test_missing_backend_is_named`,
`test_read_options_need_no_backend`).
`files.need("ffmpeg", encoder)` returns the binary's path or raises
`MissingBackend`, also when the binary is there and its build lacks the
encoder (measured: `test_need_checks_the_encoder_too`).

## Privacy

Recordings are often private; the repository is public. The wing uses six
mechanisms.

- **Path guard.** Every writer (`write`, `encode`, the `level` command) calls
  `files.guard_out(path)` first. It resolves the path (symlinks and `..`
  included) and raises `PermissionError` when the result is inside a work
  tree of the loam repository and not a file below that tree's `render/`,
  the directory git ignores. `render` itself is refused: the ignore rule
  matches a directory of that name, so in a fresh clone a file called
  `render` would be untracked. A tree holds a path when it is one of the
  path's own directories, compared by device and inode as well as by name,
  so a spelling that differs only in letter case, on a volume that ignores
  case, is still inside; the name `render` is compared as the ignore rule
  spells it. A leading `~` or `~user` is a home directory, as in a shell; a
  name that only begins with a tilde (`~draft.wav`) is a file's name. Every
  work tree counts: the one the code runs from,
  the checkout a linked worktree belongs to, and every other worktree git
  lists for that checkout, wherever it lies on disk. Where trees nest, the
  innermost one holding the path decides, and only its own `render/` is open.
  A path outside all of them passes (measured: `test_guard_out`,
  `test_guard_covers_the_checkout_a_worktree_belongs_to`,
  `test_guard_covers_every_worktree_of_the_repository`,
  `test_writers_obey_the_guard`, `test_encode_obeys_the_guard`,
  `test_guard_takes_a_name_as_it_is_spelled`,
  `test_guard_knows_a_tree_by_what_it_is`,
  `test_cli_level_refuses_a_path_inside_the_tree`).
- **Writes land whole and on a new file.** `write` and `encode` write to a
  temporary sibling and rename it over the target. A reader never sees half a
  file, and a hard link made to the old target (in some other directory, a
  tracked one included) keeps the old bytes instead of receiving the new
  ones (measured: `test_write_lands_whole_and_on_a_new_inode`). The `level`
  command refuses to write over its own source, and over any other existing
  file without `--force` (measured:
  `test_cli_level_never_writes_over_a_take`).
- **Ignore rules.** `.gitignore` covers `render/`, `.venv/` and, in any
  letter case and anywhere in the tree, files ending in `wav`, `w64`, `aif`,
  `aiff`, `ogg`, `oga`, `mp3`, `m4a`, `3gp`, `amr`, `wma`, `flac`, `opus`,
  `aac`, `webm` and `caf`. The two sets of shipped assets under
  `harness/assets/` are the exceptions (measured:
  `test_ignore_rules_cover_recorded_sound`). Files ending in `mp4`, `mov`,
  `mka`, `npy` or `npz` are not ignored outside `render/`: the repository
  renders films and uses numpy, and a rule for them would hide files that
  belong in it.
- **No identifying content in artefacts or messages.** Nothing the wing
  writes holds an absolute path, a user or host name, a wall-clock time, a
  tag or the source file's name. A WAV written here holds a `fmt ` chunk, a
  `data` chunk and, for float, a `fact` chunk. Every ffmpeg call that
  writes or decodes audio carries `-map_metadata -1 -fflags +bitexact`. The
  two calls that do neither, the `ffmpeg -encoders` query and the `ffprobe`
  header read, carry no such flags and write nothing. Every call runs with
  `FFREPORT` removed from its environment, so ffmpeg writes no log of its
  command line.
  Whatever ffmpeg writes, it reads from a temporary file with a neutral
  name. A read has to name the source file to ffmpeg; when ffmpeg fails,
  its message has that path replaced by `input` and the directory removed
  before the error is raised. The message is searched as bytes, so a path
  that is not valid UTF-8 is found as well. Report dictionaries (`write`,
  `encode`,
  `card`, `info`) hold no path (measured: `test_privacy_wav_artefacts`,
  `test_privacy_encoded_artefacts`, `test_every_ffmpeg_call_strips_metadata`,
  `test_ffmpeg_writes_no_report_file`,
  `test_errors_from_ffmpeg_name_no_path`,
  `test_error_scrub_reads_bytes_not_text`, `test_encode_writes_no_tags`,
  `test_info_reads_a_file_and_keeps_its_name_out`).
- **One file in, one file read.** `read` and `probe` refuse a playlist or a
  script (HLS, DASH, ffconcat and their kin, under any extension), which
  ffmpeg would follow to other files on the machine and decode in place of
  the one it was given (measured: `test_read_refuses_a_playlist`).
- **Sources are named by content.** `sha12(x)` is twelve hex digits of the
  SHA-256 of the decoded samples; `info` and `write` return it. The command
  line labels every row and report on standard output with it, and prints a
  file name there only with `--names`. Error messages go to standard error
  and name the file by the last component of its path (a file that cannot
  be read has no `sha12`); no stream holds a directory. A name that is not
  valid UTF-8 is printed with a replacement character for each such byte
  (measured:
  `test_cli_info_prints_an_aligned_table_and_no_name`,
  `test_cli_info_json_is_strict_and_complete`,
  `test_cli_errors_carry_no_directory`,
  `test_cli_reports_an_error_whatever_the_file_is_called`).

Working on a private recording:

1. Keep the recording under `render/` or outside the work tree. Do not place
   it elsewhere in the tree: the ignore rules cover common audio extensions,
   not every one, and no video container or array file.
2. Write results under `render/` or outside the tree. The writers refuse
   anything else inside the tree.
3. Refer to a take by its `sha12` in notes and logs, not by its file name.
   Do not use `--names` for output that will be kept.
4. Do not paste readings of a private recording into the repository, its
   log, issues or pull requests. Tests, experiments and documentation use
   synthetic signals only.

What the mechanisms do not remove. An encoded file names its encoder: an mp3
holds an `Info` frame with the string `Lavf lame`, and LAME writes its own
version (`LAME3.100` on the build named under Verification) into frame
padding; an Ogg Vorbis file holds the vendor string `ffmpeg` and one
comment, `encoder=Lavc libvorbis`. None of them is a date, a path or a name
(measured: `test_encode_writes_no_tags`). The guard knows only the loam
repository: a path inside some other repository passes. And the error scrub
removes the path it was given; a message that spells the same file some
other way (a second mount point) is not recognised.

## Public API

`import loam.mic` imports the four modules. The package's own names are the
functions that turn a file into `(x, sr)` and back or edit samples without
judging them, plus `MissingBackend`:

    read  probe  write  encode  resample  warp  to_mono  gain_db
    condition  phone_channel  sha12  guard_out  need  MissingBackend
    files  loud  phone  rulers

Measures and level changes are reached through their module (`loud.integrated`,
`loud.active_loud`, `loud.session_gain`, `loud.limit`, `loud.normalize`,
`rulers.card`, `rulers.info`, `phone.speaker`, `phone.loss`), because several
of their names are only clear with the module name in front
(measured: `test_package_exports`).

Units used below: samples are linear amplitude re full scale 1.0; dBFS is
20 log10 of an amplitude (a full-scale sine has an RMS level of -3.01 dBFS);
LUFS is the K-weighted loudness of BS.1770, LU a difference of two such
readings; dBTP is a true-peak level; rates are in Hz, durations in seconds.
Silence reads `-inf`; a reading that does not exist is `NaN`.

Samples are floats. Every function that takes samples refuses an integer
array (an `int16` buffer from another reader) with a `ValueError` that names
the division to apply, because read as it stands such a buffer would measure
90 dB over full scale; the functions that filter, measure or write refuse
`NaN` and infinities (measured:
`test_integers_and_non_finite_samples_are_refused`, `test_channels`,
`test_card_known_answers`).

### `loam.mic.files`

| Function | Returns | Notes |
| --- | --- | --- |
| `read(path, to_sr=None, mono=False)` | `(x, sr)` | PCM 8/16/24/32-bit, float 32/64 and `WAVE_FORMAT_EXTENSIBLE` WAV with any channel count are parsed in numpy, little-endian (`RIFF`) or big-endian (`RIFX`). The sample width comes from the stated bits per sample; the block alignment is believed only for an extensible container wider than its samples. A `data` chunk of size 0 is empty when a well-formed chain of chunks follows it and a streamed file otherwise. Anything else goes through ffmpeg as raw float32 with every channel kept at the file's own rate. A header that states a rate outside 1 kHz to 768 kHz raises `ValueError`, and so does a playlist or script that names other files (see Privacy). `to_sr` resamples with `resample`; `mono=True` is `to_mono(x, "mean")`. |
| `probe(path)` | `dict(codec, sr, channels, bits, frames, lossy)` | Header only. `codec` uses ffmpeg's names (`pcm_s16le`, `pcm_f32le`, `mp3`, `vorbis`, `aac`, `flac`; `pcm_s16be` and its kin for `RIFX`). `bits` and `frames` are `None` for non-WAV files. `lossy` is true for any codec that is not PCM or a lossless packer. Refuses what `read` refuses. |
| `write(path, x, sr, bits=16, dither=False, over="raise", seed=0)` | `dict(peak, frames, sr, channels, bits, clipped, sha12)` | Mono or stereo WAV; 16 or 24-bit PCM, or 32-bit float, at a rate from 1 kHz to 768 kHz (the span `read` accepts; any other raises `ValueError`). The dict describes the file as stored: `sha12` equals `sha12(read(path)[0])`. `dither=True` adds seeded TPDF noise of one step either way before rounding. `over`: `"raise"` refuses samples beyond 1.0, `"limit"` hard-clips them, `"allow"` keeps them in float and saturates in PCM. Creates parent directories; the file appears whole, by a rename (see Privacy). |
| `resample(x, sr, to_sr)` | array | Exact rational ratio, zero phase. Length `ceil(n * to_sr / sr)`. The same rate returns a copy. Non-integer rates raise, and so does a ratio whose reduced form has a term above 16 384 (48 000 → 44 101). |
| `warp(x, sr, ratio_curve, taps=32)` | array | Varispeed. `ratio_curve` is one speed or a non-empty 1-D array of speeds spread evenly over the output and joined by straight lines. Speed 1.5 plays a 1 kHz tone at 1.5 kHz in two thirds of the time. Length `ceil(n / mean speed)`. |
| `to_mono(x, how="mean")` | `(n,)` | `"mean"`, `"left"`, `"right"`, or `"mid"` ((L + R) / 2 of the first two channels). No make-up gain. |
| `gain_db(x, db)` | array | Scales by `10 ** (db / 20)`. |
| `condition(x, sr, dc=True, trim_db=None, pad_s=0.0, fade_in_s=0.003, fade_out_s=0.01)` | array | In order: subtract each channel's offset (the Hann-weighted mean over the whole input, the estimate `rulers.dc_offset` reads); trim to the first and last sample within `trim_db` (negative dB) of the peak; raised-cosine fades (first and last sample exactly 0.0); pad both ends with `pad_s` of silence. Length: trimmed length plus two pads. |
| `encode(path_out, x, sr, codec="mp3", kbit=None, to_sr=None, over="raise")` | `dict(secs, bytes, codec, kbit, sr, delay_s, frames, sha12, peak_db)` | mp3 (libmp3lame) or Ogg Vorbis (`codec="vorbis"`) through a temporary file. `secs` is the duration of the source, `len(x) / sr`. `delay_s` is measured by decoding the file just written, and `peak_db` is the true peak of that decode in dBTP, over all channels: the peak of the file as delivered, which is where a peak ceiling is checked (see `encode` under File and rate transforms). `kbit` is the bitrate of the whole file in kbit/s; `None` picks 96 per channel for mp3 and, for Vorbis, 80 per channel from 16 kHz up and 40 below. An mp3 states one of fourteen bitrates set by its rate (8 to 64 kbit/s at 8 to 12 kHz, 8 to 160 at 16 to 24 kHz, 32 to 320 from 32 kHz): a request is moved to the nearest of them and the report's `kbit` is the one the file holds. A Vorbis target libvorbis does not take at that rate raises `ValueError`. `to_sr` resamples with `resample`; ffmpeg is never asked to. An mp3 at a rate other than 8, 11.025, 12, 16, 22.05, 24, 32, 44.1 or 48 kHz raises. |
| `phone_channel(x, sr, hp_hz=120.0, lp_hz=7200.0, aac_kbps=48)` | `(n,)` | Mono only. Zero-phase Butterworth high-pass and low-pass, then an AAC round trip, time-aligned with the input; same rate, same length, for a clip of any length. Any stage may be `None`. Models the capture side, a sound recorded by a phone, for building test controls that resemble such a recording. It does not model a phone's speaker: playback through a small speaker is what `loud.PROFILES` and `loam.mic.phone` model. |
| `sha12(x)` | `str` | 12 hex digits of SHA-256 over the channel count and the samples as little-endian float64. `(n,)` and `(n, 1)` hash alike; `-0.0` hashes as `0.0`. |
| `guard_out(path)` | `Path` | The resolved path, or `PermissionError` (see Privacy). Creates nothing. |
| `need(tool="ffmpeg", encoder=None)` | `str` | Path of the binary, or `MissingBackend`; with `encoder`, also checks that the build offers it. |

PCM scaling is `2 ** (bits - 1)` in both directions, so a PCM file read and
written at its own depth is byte-identical (measured:
`test_write_identity_and_determinism`, `test_write_known_bytes`). The one
value that cannot make the trip is +1.0: it maps to `2 ** (bits - 1)`, one
more than the largest PCM value, and is stored one step under full scale
(closed form).

### `loam.mic.loud`

Every K-weighted reading takes `mono_as="dual" | "single"`. `"dual"`, the
default, reads a one-channel clip as it is played by a stereo device (the
same samples in both speakers); `"single"` reads it as one channel, 3.01 LU
lower, which is the standard's reading of a one-channel programme. Stereo is
`(n, 2)` with channel weights 1.0 and 1.0. More than two channels raise
`ValueError`.

| Function | Returns | Notes |
| --- | --- | --- |
| `k_sos(sr)` | `(2, 6)` array | The two K-weighting biquads (high shelf, then high-pass) for any rate. |
| `k_weight(x, sr)` | `(y, rate)` | K-weights a signal. Below 22 050 Hz the signal is first oversampled by the smallest whole factor that reaches 48 kHz (3 at 16 kHz, 5 at 11.025 kHz, 6 at 8 kHz), so the returned rate may differ. |
| `integrated(x, sr, mono_as="dual")` | LUFS | BS.1770-4 gated programme loudness. `NaN` under 400 ms; `-inf` when no block passes -70 LUFS. |
| `integrated_report(x, sr, mono_as="dual")` | `dict(lufs, secs, blocks, kept, gate_lufs, short)` | The same with its evidence. `short` is true under 3 s. |
| `momentary_max(x, sr, mono_as="dual", hop_s=0.01)` | LUFS | The loudest 400 ms, sliding in `hop_s` steps; the window is 400 ms whatever the step. A clip under 400 ms is zero-padded to one block. |
| `short_loud(x, sr, window_s=0.125, mono_as="dual")` | LUFS | Maximum of K-weighted power through a one-pole smoother with time constant `window_s`, over the clip and 0.1 s of silence after it. |
| `event_energy(x, sr, mono_as="dual")` | LUFS | K-weighted energy of the whole clip referred to one second. |
| `active_loud(x, sr, rel_db=30.0, frame_s=0.010, mono_as="dual")` | LUFS | K-weighted mean square over the active part of the clip: the samples whose own frame (`frame_s` of power centred on the sample) is within `rel_db` of the loudest such frame. `-inf` for silence. |
| `session_loud(clips, sr, rel_db=30.0, mono_as="dual")` | LUFS | `clips` is a list of signals, all at the one rate `sr`. The active part of each, joined without the silence and read as `integrated` reads. `NaN` when the set holds under 400 ms of sound; `-inf` when it holds more and no block of it passes -70 LUFS. |
| `session_gain(clips, sr, target=-20.0, peak_db=-1.0, rel_db=30.0, mono_as="dual")` | `(gain_db, report)` | The one gain that brings the set to `target` on `session_loud`, held at the true-peak ceiling of the highest clip. Applies nothing: the caller passes the gain to `gain_db` for each clip. `report = dict(target, measured, active, gain_db, achieved, peak_db, limited_by_peak, shortfall, rel_db, secs, short, clips)`; `measured` is the set's `session_loud`, `active` the mean square of all its active samples with no blocks and no gates, `secs` the sound in the set with the silence left out, `short` is true under 3 s of it, and `clips` holds one `dict(sha12, secs, active, offset, peak_db)` per clip in the order given, `offset` being the clip's `active_loud` less the set's `active`. Raises when the set has no reading, and the message says whether the set holds too little sound or sound that the -70 LUFS gate drops. |
| `true_peak_db(x, sr, factor=None)` | dBTP | Peak of the oversampled waveform over all channels. `factor` defaults to the smallest even factor that reaches 192 kHz. |
| `small_speaker_loud(x, sr, profile="phone_line", mono_as="dual")` | dB | Loudness through a model of a small speaker. `profile` is a name in `PROFILES` or a dict in the same form. |
| `small_speaker_loss_db(x, sr, profile="laptop_220", mono_as="dual")` | dB | The profile's reading through its speaker minus the same ruler without it. Negative means fainter; `NaN` for silence. |
| `limit(x, sr, ceiling_dbtp=-1.0, lookahead_s=0.005, hold_s=0.01)` | array | Look-ahead true-peak limiter. Same shape and length, no delay. A look-ahead under 1 ms is taken as 1 ms. |
| `normalize(x, sr, target, peak_db=-1.0, mode="integrated", limit=False, mono_as="dual", profile="phone_line")` | `(y, report)` | One gain to reach `target` on the ruler named by `mode` (`"integrated"`, `"short"`, `"active"`, which is `active_loud` at its default threshold, or `"speaker"`). The gain is checked on the ruler and corrected (at most six rounds) where the reading does not move by the gain given. Without `limit`, the gain stops at the true-peak ceiling and the report states the shortfall. With `limit=True` the gain is followed by `limit()` and raised to make up what the limiter took back, within bounds (see its entry below). `report = dict(mode, target, measured, gain_db, achieved, peak_db, limited_by_peak, reduction_db, shortfall, short)`; `shortfall` is `target - achieved`. `short` is true for a clip under 3 s, in every mode: under that length an `"integrated"` reading rests on few blocks and `"short"` is the better ruler. Raises when the clip has no reading in that mode or the target is not a finite number. |

`PROFILES` holds three small-speaker measures. They do not share a scale.
They model playback, a sound leaving a small speaker; `files.phone_channel`
models capture, a sound recorded by a phone, and neither stands in for the
other.
Each entry is a dict; `phone_line` in full:

    dict(measure="gated", sr=48000, hp=(4, 400.0), lp=(1, 9000.0),
         ear=(1, 1500.0, 0.55), block_s=0.1, hop_s=0.025, gate=0.1,
         limit_db=None)

- `measure` picks the ruler: `"gated"`, `"energy"` or `"momentary"`.
- `hp` and `lp` are the speaker's Butterworth high-pass and low-pass as
  `(order, corner in Hz)`. `"energy"` applies `hp` to the spectrum as that
  filter's power response, over the clip and 0.1 s of silence after it;
  `lp`, `sr`, `ear`, `block_s`, `hop_s` and `gate`
  are read by `"gated"` only.
- `sr` is the rate the measure is computed at; a clip at another rate is
  resampled to it.
- `ear` is `(order, corner in Hz, mix)`: the reading is taken on the signal
  plus `mix` of a copy high-passed at that corner, with or without the
  speaker.
- `block_s` and `hop_s` are the block length and the step in seconds;
  `gate` is the fraction of the mean block power under which a block is
  dropped.
- `limit_db` is a threshold on the loss `small_speaker_loss_db` returns, in
  dB: a loss below it (more negative) means the sound is treated as gone on
  that speaker. No function applies it; the caller compares the loss with
  it. `None` means the profile states no threshold.

| Name | Speaker model | Ruler | Unit | `limit_db` |
| --- | --- | --- | --- | --- |
| `phone_line` | 4th-order Butterworth high-pass at 400 Hz, first-order low-pass at 9 kHz; mono only; computed at 48 kHz | signal plus 0.55 of a copy high-passed at 1.5 kHz (first order), mean square over 100 ms blocks every 25 ms, blocks under 10 % of the mean of all blocks dropped | dB re full scale | none |
| `phone_knock` | power response `(f/500)^4 / (1 + (f/500)^4)` applied to the spectrum of the clip and 0.1 s of silence after it; mono only | energy referred to one second | dB re full scale | -7 |
| `laptop_220` | 4th-order Butterworth high-pass at 220 Hz | `momentary_max` | LUFS | -9 |

`PHONE_BANDS_HZ` and `PHONE_CURVES` hold measured phone speakers as tables.
No function of `loam.mic.loud` reads them; `loam.mic.phone` does (see A
phone's own speaker).

### `loam.mic.rulers`

Channels are never summed to mono before measuring. Faults (peak, true peak,
offset, floor, clipped runs) are read per channel and the worst is kept;
power readings (loudness, spectrum, crest, centroid) pool the channels'
power.

| Function | Returns | Notes |
| --- | --- | --- |
| `clipped_runs(x, sr, min_run=3, tol=None)` | int array `(k, 2)` | `(start, length)` in samples of each flat-topped run, in time order. `min_run` is the shortest run counted, in samples. `tol` is how far under the channel's largest sample a sample may sit and still belong to a plateau, as a linear amplitude; `None` runs the two built-in searches (within two quantisation steps of the top, for dithered files, and exactly at it); in the first, a run whose samples all move the same way is a slope and is left out. `sr` is validated and otherwise unused. |
| `dc_offset(x)` | signed linear amplitude | Hann-weighted mean; the channel with the largest offset. |
| `noise_floor_db(x, sr, block_s=0.02, pct=10.0)` | dBFS (RMS) | The `pct`-th percentile of block power, taken about the offset of the quiet blocks themselves, all-zero blocks excluded. `NaN` under one block; `-inf` for digital silence. |
| `bandwidth_hz(x, sr, drop_db=35.0)` | Hz | Upper edge of the occupied band, lone tones left out. `NaN` for silence or under 16 samples. |
| `highpass_corner_hz(x, sr, drop_db=35.0)` | Hz | Lower edge of the occupied band, lone tones left out. |
| `spur_hz(x, sr, drop_db=35.0)` | Hz | Frequency of the strongest lone tone outside the occupied band; `NaN` when there is none. |
| `card(x, sr, mono_as="dual")` | dict of `int`/`float` | `sr, channels, secs, peak_db, true_peak_db, lufs, short_lufs, crest_db, centroid_hz, bandwidth_hz, highpass_hz, spur_hz, floor_db, dc, clipped_runs, clipped_samples`. Raises on an empty clip. |
| `dc_limit_db(c)` | dBFS | `c` is a card. The offset past which `flags` warns for it: -50, or higher for a clip too short and loud for -50 to mean anything. |
| `flags(c, lossy=False)` | list of `str` | `c` is a card. Warnings, each prefixed `flat tops:`, `peak:`, `band:`, `spur:`, `floor:`, `offset:` or `lossy:`. |
| `info(path, mono_as="dual")` | dict | `codec, bits, lossy, frames, sha12`, every `card` entry, and `warnings`. Holds no path. |

Intake limits used by `flags`: any clipped run; true peak more than 0.01 dB
above -1 dBTP; occupied band ending under 12 kHz; a lone tone outside the band; noise floor
above -60 dBFS, unless that floor is within 20 dB of the loudest 125 ms, in
which case no pause was found and nothing is said; offset beyond
`dc_limit_db` (-50 dBFS for a second of ordinary sound); a lossy codec named
by the container.

### Command line

    python3 -m loam.mic info FILE... [--json] [--names]
            [--mono-as dual|single]
    python3 -m loam.mic level FILE --to LUFS --out PATH
            [--mode integrated|short|active|speaker] [--profile NAME]
            [--peak DB]
            [--limit] [--bits 16|24|32] [--force] [--json] [--names]
            [--mono-as dual|single]

`info` prints one aligned row per file (`rulers.info`), in the order the
files were given, then a line of units and the warnings. Rows are labelled
by `sha12`; `--names` labels them by file name instead. `level` runs
`loud.normalize` and writes a WAV at the source's depth (16 or 24-bit PCM in
either byte order, 32-bit float), or 24-bit for any other source; its report
names the source and the result by `sha12` (`source`, `sha12`). With
`--names` the text report names the two files in place of those, and the
JSON report holds the names (`file`, `out`) beside them. `level` never
writes over its own source and
replaces another existing file only with `--force`. `--json` prints strict
JSON with `NaN` and infinities as `null`. Exit status: 0 done; 1 a file
could not be read, measured or written (the other files are still
processed); 2 usage error; 3 `level` wrote its file but the result is more
than 0.1 dB short of the target, and the message says which of three
things happened: the peak ceiling held the gain back, the limiter could not
make up the difference, or, with the ceiling not in the way, the reading
did not follow the gain (a target under the -70 LUFS gate)
(measured: `test_cli_level_reaches_the_target_or_says_it_did_not`,
`test_cli_level_says_what_held_it_when_it_was_not_the_peak`,
`test_cli_level_keeps_the_sources_depth`,
`test_cli_level_modes_and_refusals`,
`test_cli_goes_on_after_a_file_it_cannot_take`).

### Shared with the rest of loam

- `loam.spectral.stft(x, nfft=2048, hop=256, window="hann")` returns complex
  frames `(frames, nfft // 2 + 1)` for a 1-D signal; frame `k` is centred on
  sample `k * hop`; there are `1 + ceil(len(x) / hop)` frames. The `"hann"`
  window is the periodic form.
- `loam.spectral.istft(spec, length, nfft=2048, hop=256, window="hann")`
  overlap-adds and divides by the summed squared window.
- `loam.spectral.frame_times(count, hop, sr)` returns the centre of each
  frame in seconds.
- `loam.spectral.freeze`, `stretch` and `cross_synth` accept inputs shorter
  than one frame; a short sound behaves as that sound followed by silence.
- `loam.write_wav(path, data)` raises `ValueError` unless `data` is a real
  `(n, 2)` array with finite samples.

## A phone's own speaker: `loam.mic.phone`

`loud.PROFILES` models a small speaker as a wall: a high-pass with a corner,
under which a sound is gone. Measured phone speakers have a different shape,
a tilt of some 8 dB per octave from 250 Hz up to 1.5 kHz and steeper below,
a plateau from 2 to 8 kHz and a fall above 10 kHz. A sound is not there or
gone on such a speaker; it is fainter by an amount that depends on where its
energy lies. `loam.mic.phone` holds four such responses as tables and
measures that amount.

### The curves

`phone.CURVES` (the same object as `loud.PHONE_CURVES`, where the numbers are
written) holds four entries, each `dict(db, below, above)`: `db` is 23 gains
in dB, one for each third-octave band of `phone.BANDS_HZ` (100 Hz to 16 kHz,
nominal centres); `below` and `above` are the slopes, in dB per octave, at
which the curve is continued under 100 Hz (12) and over 16 kHz (24). Each
phone's gains were taken relative to the mean of that phone's own seven
bands from 1 to 4 kHz, and the tables are statistics of such gains. The
seven bands of a table therefore average 0 only for the median and for the
mean of two: -0.03 dB on `typical`, 0.00 on `moderate`, -1.00 on `thin` and
+1.21 on `full` (measured: `test_curves_are_the_tables`).

| Name | What it is | 100 Hz | 250 Hz | 500 Hz | 1 kHz | 2 kHz | 4 kHz | 8 kHz | 16 kHz |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `typical` | band-by-band median of fifteen phones | -38.0 | -20.5 | -11.2 | -3.1 | 0.8 | 2.0 | -1.8 | -17.2 |
| `thin` | lower quartile | -42.8 | -22.7 | -15.2 | -4.7 | 0.3 | 1.1 | -4.5 | -17.8 |
| `full` | upper quartile | -33.3 | -17.7 | -7.2 | -1.9 | 1.5 | 3.6 | -0.2 | -14.7 |
| `moderate` | mean of the two phones measured about 10 dB quieter | -23.0 | -6.5 | -5.8 | -5.8 | 2.0 | 3.8 | 7.4 | -17.1 |

The gains are statistics of published third-octave measurements of phones
playing pink noise through their own loudspeakers, each at its highest
volume setting, the microphone 15 cm away: the spectra Notebookcheck prints
in its phone reviews, fifteen phones reviewed from 2021 to 2026 (see
Acknowledgements). No table is any one phone's measurement. On five of the fifteen phones the
bands from 100 to 160 Hz were within 10 dB of the room, so those three
columns are upper bounds. The slopes outside the table are a model, not a
measurement. A curve passed to any function below is a name in `CURVES` or a
dict in the same form; a gain of `None` or `NaN` marks a band that was not
measured, and the curve then runs straight between its neighbours. A
negative `below`, a curve that rises without end toward 0 Hz, is refused
with a `ValueError` (measured: `test_curves_are_the_tables`).

### Functions

Every function takes mono and raises on 2-D input; a speaker is one channel
and `files.to_mono` is the caller's call.

| Function | Returns | Notes |
| --- | --- | --- |
| `curve_db(hz, curve="typical")` | dB, float or array | The curve at any frequency: straight lines between the band centres on a log-frequency axis, the two slopes outside them. 0 Hz reads `-inf` unless `below` is 0. |
| `fir(sr, curve="typical", taps=4096)` | `(taps,)`, read-only | The curve as a minimum-phase FIR filter (cepstral method). The design is cached, also for a curve with bands not measured, written as `None` or as `NaN`. |
| `speaker(x, sr, curve="typical")` | `(n + taps - 1,)` | `x` through `fir()`, the filter's ring kept: 4096 taps up to 48 kHz, 8192 to 96 kHz, 16384 to 192 kHz. No gain is added or taken back. Nothing comes out before the input starts; a click's peak comes out at the filter's largest tap, at most one sample on up to 48 kHz, three samples on at 96 kHz and seven or eight at 192 kHz (21 to 42 microseconds from 44.1 kHz up). |
| `offset_db(curve="typical")` | LU | What `loss` subtracts so that white noise from 1 to 4 kHz reads 0: -1.05 for `typical`, -0.15 for `thin`, -2.11 for `full`, -1.24 for `moderate` (closed form: an integral of the curve and the K-weighting over the band). |
| `loss(x, sr, curve="typical")` | LU | The K-weighted level of `x` minus the K-weighted level of `speaker(x)`, minus `offset_db(curve)`. Positive is fainter. Energies over the whole clip and 0.1 s after it, ungated, read as one channel. `NaN` for silence and for no samples. |
| `relative_loss(x, sr, ref, ref_sr, curve="typical")` | LU | `loss(x)` minus `loss(ref)`, each at its own rate: how much more the phone takes from a sound than from a reference sound. The offset cancels. |
| `biquads(sr)` | `(2, 6)` array | `BIQUADS` as second-order sections for `scipy.signal.sosfilt`: the high-pass with the gain in it, then the low-pass. Raises when `sr` is not above twice the low-pass corner. |
| `virtual_bass(x, sr, fc=275.0, drive=6.0, blend=0.5, band=(300.0, 1000.0), gain_db=10.0, keep_low=True, curve="typical")` | `(y, report)` | Harmonics of the band under `fc`, with that band itself taken back out of them, band-passed to `band` and added at `gain_db`. `y` is `len(x)` plus a tail (1339 samples at 48 kHz by default) and is not limited. `report = dict(recovered, added, loss_before, loss_after, low_db)`: `recovered` is the rise in K-weighted level through `curve`, `added` the rise full range, both in LU; `loss_after = loss_before - recovered + added`; `low_db` is the peak of the band under `fc` in dBFS. `keep_low=False` leaves that band out of `y`. `gain_db=-inf` mutes the harmonics. |

`BIQUADS = dict(hp_hz=1000.0, hp_q=0.41, lp_hz=8000.0, lp_q=0.52,
gain_db=4.1)` is the `typical` curve as a second-order high-pass, a
second-order low-pass and a gain, for a preview where a 4096-tap filter is
too much. The filters are the Audio EQ Cookbook's, which a Web Audio
`BiquadFilterNode` computes; that node takes the Q of a low-pass or a
high-pass in decibels, 20 log10 of the figure here. The constants are a
least-squares fit, in dB over the 23 bands, of the two filters as they run
at 44.1 and at 48 kHz. The Phone speaker switch of `tools/audition.py`
runs them; Chrome 158 gave them the response of `biquads()` within
0.0011 dB (see The page under Listening tests).

### What a phone takes

`loss` on the `typical` curve, at 48 kHz:

| Sound | Loss, LU | Test |
| --- | --- | --- |
| White noise, 1 to 4 kHz | 0.00 (within 0.03 over three seeds, on every curve) | `test_loss_reads_zero_on_the_reference_band` |
| Tone, 1 kHz | 4.15 | `test_loss_of_tones_is_the_table` |
| Tone, 500 Hz | 12.25 | |
| Tone, 300 Hz | 19.89 | |
| Tone, 200 Hz | 24.53 | |
| Tone, 100 Hz | 38.99 | |
| Speech-shaped noise (power flat from 100 to 500 Hz, 9 dB per octave down above) | 8.11 (7.97 to 8.13 over three seeds) | `test_loss_of_speech_shaped_noise` |
| The same, low-passed at 1.5 kHz (24 dB per octave) | 10.53 | |
| The same, low-passed at 1 kHz | 12.24 | |
| The same, low-passed at 500 Hz | 17.00 | |
| Impact body: an 80 Hz sine decaying with a 60 ms time constant | 39.98 (38.16 at 30 ms, 41.22 at 120 ms) | `test_loss_of_impact_bodies` |
| Impact body, 200 Hz | 24.36 | |
| Impact body, 500 Hz | 12.26 | |

The speech-shaped noise loses 8.74 LU on `thin`, 7.60 on `full` and 5.32 on
`moderate`. A sound with the spectrum of plain speech is therefore already
some 8 LU down on this scale, and a threshold belongs on `relative_loss`
against such a sound, not on `loss`: the 500 Hz low-pass reads 8.9 LU more
than the plain noise.

### Controls

- **Known answer**: a tone at a band centre loses the table's value there
  less the offset, within 0.07 dB over the 23 bands of `typical`; the
  reading is the same within 0.05 dB for a 500 Hz tone at 16, 44.1, 48 and
  96 kHz (measured: `test_loss_of_tones_is_the_table`). `fir()` returns the
  table at the band centres under Nyquist within 0.18 dB at 48 kHz, 0.17 at
  44.1 kHz, 0.11 at 32 kHz and less at every lower rate, worst of the four
  curves (0.06 dB for `typical` at 48 kHz), and within 0.2 dB between the
  centres from 40 Hz to 0.49 of the rate. Under the table the filter
  follows the 12 dB per octave down to 5 Hz within 0.5 dB and has -115 dB
  at 0 Hz (`typical` at 48 kHz); the curve is held above -150 dB for the
  design, which a table's curve is under only below 0.21 Hz (measured:
  `test_fir_reproduces_the_table`).
- **Negative control**: the three profiles of `loud.PROFILES` take 0.68,
  3.01 and 0.01 dB from the 500 Hz tone that `loss` reads 12.25 LU down
  (measured: `test_wall_profiles_miss_the_tilt`). Pink noise from 1 to
  4 kHz reads +0.40 LU, not 0: the offset is defined on white noise
  (measured: `test_loss_reads_zero_on_the_reference_band`). A filter of
  1024 taps at 48 kHz is up to 0.69 dB from the table, and the default
  4096 taps are 0.32 dB out at 96 kHz and 0.69 dB at 192 kHz: the error
  follows `sr / taps`, which `speaker()` holds at or under 11.8 Hz
  (measured: `test_fir_reproduces_the_table`).
- **Identity**: a flat curve (23 zeros, both slopes 0) is one tap of 1.0,
  and `speaker()` then returns the input followed by zeros within 1e-12
  (measured: `test_fir_reproduces_the_table`,
  `test_speaker_is_identity_on_a_flat_curve`). `loss` reads 0 on it, and
  does not move with a gain or with silence round the sound (measured:
  `test_loss_reads_zero_on_the_reference_band`).
- **`BIQUADS`**: against the table the two filters are 0.88 dB RMS out at
  48 kHz and 0.85 dB at 44.1 kHz, worst band 2.3 dB (160 Hz) at both; a
  search started from the constants stays beside them. Negative control:
  887 Hz with Q 0.46, 6145 Hz with Q 0.89 and +1.9 dB, the least-squares
  fit of two analogue prototypes (RMS 1.15 dB, worst band 2.8 dB as
  prototypes), are 5.1 dB out at 16 kHz as biquads at 48 kHz and 7.5 dB at
  44.1 kHz, where the bilinear transform bends the low-pass. Register:
  44.1 and 48 kHz; at 24, 32 and 96 kHz the worst band is 6.0 to 6.5 dB out
  (measured: `test_biquads_follow_the_typical_curve`).
- **`virtual_bass`**, on the 80 Hz impact body (loss 39.98 LU). Known
  answer: the defaults recover 23.51 LU for 1.99 LU added, and the loss
  falls to 18.45 LU; drive 1, 2, 4, 8, 12 recovers 5.1, 10.9, 18.9, 26.3,
  29.5 LU for 0.03, 0.18, 0.96, 2.90, 4.23 LU added; `keep_low=False`
  recovers the same and takes 2.36 LU off the level full range. The
  harmonics of a steady 80 Hz tone are at the levels the Fourier series of
  the nonlinearity and the band-pass give, within 0.02 dB. Negative
  control: a plain gain of 1.99 dB recovers 1.99 LU, exactly what it adds;
  twice the band under 250 Hz added to the sound adds 9.29 LU full range
  for 7.54 LU on the phone; and at `blend=1` the even harmonics are absent
  (under -200 dB). Identity: with `gain_db=-inf` the output is the input
  followed by zeros, sample for sample; the band the split takes from an
  80 Hz tone is the tone within 0.01 dB, and from a 1 kHz tone nothing
  (under -90 dB); an input scaled by 0.1 gives the output scaled by 0.1 and
  the same report (measured: `test_virtual_bass_recovers_a_thud`,
  `test_virtual_bass_harmonics`, `test_virtual_bass_identities`).
- **`virtual_bass` adds harmonics and leaves the sound's own frequencies**.
  The split is 6 dB down at `fc` and 80 dB down from 1.4 `fc`, and the
  band-pass opens at 300 Hz, so a sound between about 250 and 350 Hz is in
  the low band and in `band` at once. The low band is therefore taken back out
  of what the nonlinearity returns: the gain a sine keeps through it at its
  own frequency, read at the band's envelope, times the band. Known answer:
  a steady tone from 200 Hz to 1 kHz keeps its level at its own frequency
  within 0.001 dB; `recovered` is 16.35 LU at 200 Hz, 3.07 at 300 Hz, 0.08
  at 330 Hz, and neither it nor `added` is under 0; from 385 Hz up nothing
  is added (under -78 dB re the tone, under -130 dB at 1 kHz); a 250 Hz
  tone 40 dB under the 80 Hz body keeps its level within 0.01 dB after the
  body has died away. Negative control: with the low band left in, a
  300 Hz tone loses 5.2 dB at its own frequency and the sound is 4.7 LU
  quieter full range for the stage, a 310 Hz tone is 0.7 LU quieter on the
  phone, and the quiet 250 Hz tone rings on 8.8 dB louder. Identity: the
  gain taken out is 1 for a small sine and 4 / (pi z) for a sine of large
  amplitude z (measured: `test_virtual_bass_keeps_the_fundamental`).
- **Register of `virtual_bass`**: what arrives on the phone is the pitch of
  a low sound, not its weight. The split is linear-phase, and the
  nonlinearity lifts its faint start ahead of a dead-start onset: on the
  80 Hz body the output is at -23 dB re its peak in the last millisecond
  before the onset and under -60 dB earlier than 9 ms before it (measured:
  `test_virtual_bass_recovers_a_thud`). The envelope the low band is
  taken out by is a transform of the whole clip, so silence after a sound
  moves the output a little: by -68 dB re its peak for a 100 Hz tone cut
  dead at both ends with a second of silence behind it, by -108 dB for the
  80 Hz body (measured: `test_virtual_bass_identities`). Two tones in the
  low band intermodulate. A harmonic made for a note lands on the note's own
  harmonic in whatever phase they meet: a 300 Hz note with its second and
  third harmonics 6 and 12 dB down comes out 0.8 LU quieter on the phone
  with the third in sine phase (that harmonic 3.5 dB down) and 2.0 LU
  louder with it reversed (measured:
  `test_virtual_bass_keeps_the_fundamental`). The defaults lie inside the
  ranges the literature gives (drive 4 to 8, 8 to 12 dB of gain) and have
  not been set by listening.

### Measuring a phone: `tools/mic_phone_measure.py`

    python3 tools/mic_phone_measure.py make OUT.wav [--seed N] [--force]
    python3 tools/mic_phone_measure.py analyse REC [--mono HOW] [--seed N]

`make` writes a 24-second test signal as a 24-bit WAV at 48 kHz, through
`files.write`: a 1 ms click, an exponential sweep from 100 Hz to 20 kHz in
5 s at -12 dBFS, a second click 6 s after the first, 6.5 s of silence, and
three 3 s runs of pink noise at -30, -20 and -12 dBFS whose peaks are held
at three times their RMS (the file peaks at 0.75). It refuses to replace a
file without `--force`. `analyse` reads a recording of that signal, made at
44.1 kHz or more with a measurement microphone, and prints JSON:
`dict(source, sr, drift_ppm, hz, curve, over_room_db, runs)`. `curve` is an
entry in the form of `CURVES` with the mean of its seven bands from 1 to
4 kHz at 0, as one phone's gains are (the tables `thin` and `full`, being
quartiles, sit at -1.00 and +1.21 dB there), and goes to `speaker` or
`loss` as it is; `null` marks a band not measured. `source` is the
recording's `sha12`; the output names no file. `--seed` is the seed the
file was made with. The same two steps are `signal()`, `make()` and
`analyse()` in the module.

How it reads the recording: the sweep is found, then the two clicks; the
recording is resampled with `files.warp` so that the clicks are 6 s apart,
which removes the difference between the phone's clock and the recorder's;
the sweep is divided out, which leaves an impulse response; that response
is read through a gate of 5 ms, which shuts out later reflections and is
used from 630 Hz up, and through a window of 150 ms, used from 160 Hz to
1 kHz and moved to the gate's level over the three bands they share, where
the curve is the mean of the two; the silent stretch gets the same
treatment, and a band that does not stand 10 dB over it is dropped. In the
three shared bands a band must stand over the room in both readings, and
only such bands set the long window's level. The bands at 100 and 125 Hz
are never read. `runs` holds the band levels of each noise run against the
file's own, the run's level from 1 to 4 kHz taken out as `gain_db`: a phone
that turns its bass down as the level goes up shows it there.

What it refuses, each with a one-line reason: a clipped recording, one with
flat tops at its extremes (`rulers.clipped_runs`), since clipping takes
most from the plateau the curve is referred to and nothing in the reading
would show it; a recording whose two clicks do not correlate to 0.5 (they
are missing, or under the room's noise), since a clock offset read from
noise would be applied like any other; one whose clicks are more than 10 ms
off their spacing, 1667 ppm, which is as far as an offset is read; one that
does not hold the whole signal; and one in which a sweep band from 1 to
4 kHz does not stand over the room. A take whose noise runs or silence are
digital zeros is read, and its runs come back `null`.

Controls, on simulated recordings (the test signal through `speaker()`,
then a resampling, a delay and added noise):

- **Known answer**: the `typical` curve with a clock 300 ppm slow, 0.37 s of
  delay and room noise at -20 dBFS rising 9 dB per octave toward the bass.
  The offset is read as 300 ppm within 1; the bands from 160 to 315 Hz,
  3.6 to 8.9 dB over the room, are dropped; each band kept is within 0.1 dB
  of the curve's band level plus what noise at its margin can add (+0.37 dB
  at 400 Hz, 13 dB over the room) and within 0.82 dB of the table. A
  third-octave band level is not the curve's value at the band's centre
  where the curve bends: with no noise the bands are within 0.03 dB of the
  band levels and 0.64 dB of the table (16 kHz). Speech-shaped noise reads
  the same loss through the measured entry as through the table, within
  0.3 LU. The noise run at -30 dBFS is under that room in every band and
  reads nothing; the runs at -20 and -12 dBFS keep 13 and 14 bands
  (measured: `test_measure_recovers_a_known_curve`,
  `test_measure_gate_shuts_out_a_reflection`). The same recording made at
  44.1 kHz, with no room, gives the curve within 0.03 dB and the three run
  gains within 0.01 dB of those at 48 kHz; a clock 1500 ppm slow after 9 s
  of lead-in, where the resampling moves the first click by 13.5 ms, is
  read as 1500 ppm within 1 with every band within 0.05 dB (measured:
  `test_measure_at_another_rate_seed_and_lead`).
- **Negative control**: kept in spite of the room, 160 and 200 Hz read 9.4
  and 5.5 dB too high (measured: `test_measure_recovers_a_known_curve`).
  With a clock 800 ppm fast and no resampling the bands from 8 kHz up read
  3.4 to 10.1 dB short, their part of the response having arrived before
  the gate opens; resampled, every band is within 0.05 dB (measured:
  `test_measure_needs_the_clock_corrected`). With noise from 560 to 710 Hz
  at -26 dBFS in the room, 630 Hz stands only 7.7 dB over it through the
  long window and is dropped, and the bands kept are within 0.15 dB; read
  anyway it is 1.3 dB high and the bands from 160 to 500 Hz are 0.46 to
  0.60 dB low (measured:
  `test_measure_drops_a_band_by_its_weaker_reading`). The signal of seed 1
  read with seed 0 has runs up to 1.2 dB from the file's own (measured:
  `test_measure_at_another_rate_seed_and_lead`).
- **The clicks**: the correlation of the two clicks, 1 for two stretches
  that are the same but for a shift, must reach 0.5. Thirty rooms of each
  kind on the clicks as `typical` plays them: in white noise at -40 dBFS
  every lag is right and the correlation is 0.87 or more; at -30 dBFS every
  lag is right from 0.39, and such a room is refused with the rest. The
  wrong lags (13 of 30 or more in white and pink noise at -20 dBFS, in
  white noise at -12 dBFS and in the 9 dB per octave room at full scale)
  come with 0.27 or less, and noise against noise or a click against noise
  reads 0.11 or less. A reflection 3 dB under the click at 5 ms lowers
  nothing. Recordings with the first click missing, with both missing under
  hiss at -70 dBFS, in white noise at -16 dBFS and in pink noise at
  -20 dBFS are refused; in white noise at -40 dBFS the offset is read as
  300 ppm within 1. Clocks 1800 and 3000 ppm apart are refused by that
  figure. A recording with the input 6 dB or 14 dB too hot (5 and 11554
  flat tops) is refused as clipped; a 16-bit copy of the test file itself
  holds 14 flat tops, where the crests of its noise runs were held, and is
  refused too (measured: `test_measure_refuses_what_it_cannot_read`).
- **Identity**: the test signal as its own recording reads an offset of 0,
  three runs with no gain, and a curve flat within 0.31 dB (measured:
  `test_measure_of_its_own_signal_is_flat`); so does the signal of another
  seed read with that seed (measured:
  `test_measure_at_another_rate_seed_and_lead`).
- **Register**: an offset of 300 ppm left uncorrected moves no band by more
  than 0.5 dB, because the gate follows the response's peak; the resampling
  matters from several hundred ppm (measured:
  `test_measure_needs_the_clock_corrected`). A reflection 5 ms behind the
  direct sound and 10 dB under it moves the bands under 600 Hz by up to
  2.1 dB and those from 630 Hz up by no more than 0.14 dB (measured:
  `test_measure_gate_shuts_out_a_reflection`): under 600 Hz the reading
  holds the room. The 0.31 dB of the identity is the sweep's lower edge, at
  100 Hz, on a response still at full level there; a phone's is not. The
  tool has been run on simulated recordings only.

### Not modelled

The model is the magnitude curve and nothing else. Not modelled: the
distortion of the driver; the phone's own processing (its equaliser, its
limiter, the protection that turns the bass down as the level goes up), so
no function here follows a sound through such a chain at a stated playback
level, and every result is independent of level where a real phone's is
not; directivity; a covered port. `virtual_bass` makes harmonics with a
nonlinearity only: it does not find the pitch of a tonal sound and
synthesise harmonics for it. The curves were measured at one level each,
and the extension under 100 Hz and over 16 kHz is a slope chosen, not
measured.

## Rulers, measures and their controls

Each entry gives the known answer, the negative control (a wrong ruler or a
broken input shown failing), the identity control, and the register: the
conditions under which the reading means what its name says.

### File and rate transforms

| Capability | Known answer | Negative control | Identity |
| --- | --- | --- | --- |
| WAV read | Hand-built files of each sample format decode to the stated values, big-endian `RIFX` included; agreement with the standard library's `wave` module in both directions at 16 bits; a 16-bit file whose header states a wrong block alignment still reads as 16-bit (`test_read_pcm_known_values`, `test_read_float_known_values`, `test_read_big_endian_rifx`, `test_read_takes_the_width_from_the_bits`, `test_read_agrees_with_stdlib_wave`) | Files without a `fmt ` or `data` chunk, and headers stating a rate under 1 kHz or over 768 kHz, are refused; `RIFX` samples read as little-endian are not the samples written (`test_read_refuses_broken_wave`, `test_read_refuses_an_absurd_rate`) | Odd-sized and unknown chunks, and streamed sizes of 0 or 0xFFFFFFFF, change nothing; an empty `data` chunk before a `LIST` chunk reads as no samples, not as that chunk's bytes (`test_read_survives_odd_and_unknown_chunks`, `test_read_streamed_sizes`, `test_read_an_empty_data_chunk_is_empty`) |
| WAV write | Error at most half a step at 16 and 24 bits, 6e-8 in float32; every header field states the file; rates of 1 kHz and 768 kHz are written and read back (`test_write_read_round_trip`, `test_write_headers_state_the_frames`, `test_write_takes_the_rates_read_takes`) | 16 bits cannot meet the 24-bit bound (same test); over-range raises (`test_write_over_range`); a rate of 999 Hz or 768 001 Hz, whose header `read` would refuse, raises | Read then write at the same depth is byte-identical; the same dither seed gives the same bytes (`test_write_identity_and_determinism`) |
| Dither | A constant of 0.3 step survives as a mean of 0.3 ± 0.02 step; error power 0.235 to 0.265 step² at two levels | Without dither the same constant is stored as zeros | (`test_dither_carries_what_rounding_drops`) |
| `resample` | A 1 kHz tone keeps its level within 0.001 dB with residual under -100 dB; an impulse at sample 480 of 48 kHz lands at 441 of 44.1 kHz (`test_resample_keeps_tone_time_and_shape`) | scipy's default filter: round trip nulls only to -53.8 dB and leaves the 13 kHz fold at -18.5 dB (`test_resample_round_trip_null`, `test_resample_rejects_the_fold`) | The same rate returns equal samples; 48 → 44.1 → 48 kHz nulls to -147.3 dB under 18 kHz |
| `warp` | 1 kHz at speed 1.5 reads 1.5 kHz at +0.00012 dB, everything else -104.2 dB down, length 32 000 (`test_warp_known_pitch_and_length`) | A linear-interpolating read head folds at 0.0 dB and images at -15.3 dB where the sinc gives -102.9 and -104.3 dB (`test_warp_does_not_fold_or_image`) | Speed 1.0 returns the input sample for sample, because every whole step of the kernel table but the centre is exactly zero, where `np.sinc` of a whole number is about 4e-17; a speed of 1 + 1e-9 does not (`test_warp_identity`) |
| `condition` | An offset of 0.1 under noise is read and removed as one constant; fades have the stated shape and exact zero ends (`test_condition_identity_and_dc`, `test_condition_fades_trim_and_pad`) | A plain mean reads a clean 50 Hz tone cut mid-cycle as an offset at -37.9 dBFS; the Hann mean reads -81.7 dBFS (`test_condition_adds_no_offset_to_a_cut_tone`) | `dc=False` with no fades returns equal samples |
| `encode` | mp3 at 96 kbit/s and Vorbis at 80 kbit/s decode with correlation 0.9941 and 0.9909 against the source; `secs` equals `len(x) / sr` (`test_encode_mp3_and_vorbis`). The reported `kbit` is the bitrate the mp3's frame header states, for sixteen combinations of rate, channels and request: a stereo default is 64 kbit/s at 8 kHz, 160 at 16 kHz and 192 at 32 kHz. Vorbis encodes at its default at 8, 11.025, 12, 16 and 22.05 kHz, mono and stereo (`test_encode_reports_the_bitrate_the_file_holds`). `peak_db`: white noise limited to -1.00 dBTP decodes at +0.12 and +0.58 dBTP from mp3 at 64 and 96 kbit/s and at +0.49 from Vorbis at 80; a tone written at +1.58 dBTP comes back over full scale, the decode being float and unclipped (`test_encode_reports_the_peak_of_its_own_decode`) | An unrelated signal correlates under 0.9; a file tagged the ordinary way fails the tag scanner (`test_encode_writes_no_tags`). An 8 kHz stereo mp3 asked for 192 kbit/s is under 0.4 of the size that figure states; Vorbis asked for 80 kbit/s mono at 8 kHz raises. A steady tone at -1.00 dBTP decodes at -1.44 dBTP from mp3 and -0.82 from Vorbis and does not fail the check the limited noise fails (a decode more than 0.5 dB over the master's ceiling) | Decoded length equals the source length; delay 0.0 s (`test_mp3_header_carries_the_delay`); `peak_db` is `true_peak_db` of the file read back, to the last bit, at the file's own rate when `to_sr` made that another |
| `phone_channel` | Filter gains: 50 Hz -30.68 dB, 120 Hz -6.02, 1 kHz -0.00, 7.2 kHz -6.02, 12 kHz -46.89 (`test_phone_channel_filters`) | The raw AAC decode is 1024 samples late and 1434 samples longer than the input | Lag 0 and equal length after compensation at 44.1, 16 and 20 kHz (`test_phone_channel_codec_round_trip`); clips of 0 to 17 samples come back at their length, and from 16 samples up the filters are scipy's `sosfiltfilt` at its default padding, sample for sample (`test_phone_channel_filters`) |

Register of `resample`: flat to 0.45 of the lower rate; the band from 0.90 to
1.00 of the lower Nyquist is transition and is lost. Register of `warp`: flat
to 0.8 of its cutoff (Nyquist at or below unity speed, Nyquist divided by the
speed above it); from 0.8 to 1.2 of the cutoff is transition, where a tone at
0.9 of Nyquist played at half speed is 0.38 dB low with an image 27.1 dB
down; beyond 1.2 of the cutoff the worst fold is -91.0 dB (measured:
`test_warp_does_not_fold_or_image`). `warp` is suited to effects; `resample`
is the tool for a clean fixed ratio.

Register of `encode`'s `peak_db`: a lossy coder keeps the spectrum of a
sound and not its waveform, so the peaks of the decode are not the peaks of
the master. A master that a limiter has pressed against its ceiling comes
back over it, by 1.1 to 1.6 dB in the three encodes above, while a steady
tone comes back 0.44 dB under its level from mp3 and 0.18 dB over it from
Vorbis. The ceiling of a delivery file is therefore checked on `peak_db`,
and the headroom the master needs is whatever brings that figure under the
ceiling. The figure is the peak ffmpeg's decoder returns at the file's own
rate; it is not clipped at full scale.

### Which ruler for which sound

Each level ruler has a register, and a sound is levelled on the ruler whose
register holds it.

| Material | Level ruler | What the ruler is for |
| --- | --- | --- |
| Lines of 3 s or more, beds, loops | `integrated`, per clip | Programme loudness. Under 3 s it rests on few blocks and counts the pauses of the clip with the sound. |
| Barks, syllables, lines under 3 s | `session_gain` for the set, one voice from one session; `active_loud` per clip (the report's `offset`) to find a clip that stands apart | One gain for the set keeps the lines' levels against each other; a ruler read per line follows the loudest syllable of that line. |
| Effects longer than about 50 ms | `short_loud` | The level of the loudest 125 ms, wherever the sound sits in the file. |
| Clicks shorter than about 50 ms | `event_energy` | Energy, which is how sounds that short are ranked by the ear (see Theory). |
| Every asset | `true_peak_db`, at most -1 dBTP, read on the decoded delivery file (`encode`'s `peak_db`) | Headroom is judged on the waveform a player reproduces. |

On clicks of 1 to 50 ms `short_loud` reads 8.19 to 9.02 dB over
`event_energy`: over tone bursts from 40 Hz to 4 kHz, noise bursts and
decaying tones, cut tight or inside silence. The offset falls with the
length `T` of the click as `10 log10((1 - exp(-T / 0.125)) / T)`, which is
9.01 dB at 1 ms and 8.19 dB at 50 ms (closed form). Two clicks more than
that 0.82 dB apart in energy therefore come out in the same order on both
rulers, as eight clicks set 1.5 dB apart do. Closer than that, the order
can turn on length: a 50 ms click holding 0.5 dB more energy than a 1 ms
click reads 0.30 dB lower on `short_loud`, and holding 0.9 dB more, 0.10 dB
higher. Past 50 ms the offset leaves that span (7.43, 6.03 and 0.97 dB at
100, 200 and 800 ms), and an 800 ms tone holding 0.5 dB more energy than
the loudest of the eight clicks is first of the nine on `event_energy` and
sixth on `short_loud` (measured:
`test_short_loud_and_event_energy_rank_clicks_alike`).

A target belongs to the ruler it is read on and to the thing it is a target
for. `session_gain`'s default of -20 LUFS is an anchor for the lines of one
voice: a level for them to sit at before a mix is made. A programme
loudness target such as the -23 LUFS of EBU R 128 describes a whole
programme or mix, minutes of everything playing together (literature: EBU
R 128). No function in the wing normalises an asset to a whole-mix target,
and a single asset levelled to such a figure is not thereby at the level of
a mix.

### `loud.integrated`

- **Reads**: gated programme loudness, LUFS, of the whole clip.
- **Known answer**: a 997 Hz sine peaking at -23 dBFS reads -26.0103 as one
  channel, -23.0000 as `"dual"` and -23.0000 as identical stereo (measured:
  `test_sine_997_reads_its_level`). EBU Tech 3341 test cases 1 to 5 read
  -22.993, -32.993, -23.014, -23.014 and -22.979 against targets of -23, -33,
  -23, -23 and -23 ± 0.1 (measured: `test_ebu_3341_gating_cases`). Tones at
  100 Hz and 10 kHz read -1.135 and +4.042 dB against their own mean-square
  level (measured: `test_tones_follow_the_k_curve`).
- **Negative control**: without the gates, cases 3 and 4 read -24.16 and
  -25.13 (same test).
- **Identity**: the reading follows a gain exactly while no block crosses
  the absolute gate (sweeps 18 and 20 dB apart
  differ by those amounts within 1.8e-14 dB; measured:
  `e100_loudness_oracle`); an anti-phase stereo pair reads the same as the
  in-phase pair (measured: `test_channels`).
- **Independent meter**: against ffmpeg's `ebur128` on seven synthetic
  materials at seven rates, within 0.007 LU at 44.1 and 48 kHz and within
  0.047 LU from 22.05 kHz up (measured: `e100_loudness_oracle`).
  `test_agrees_with_ffmpeg_ebur128` holds three materials at 48, 44.1 and
  24 kHz to 0.1 LU.
- **Register**: sounds of 3 s and longer. Under 400 ms there is no reading.
  Between 400 ms and 3 s the number is the standard's but rests on few
  blocks, and `integrated_report` sets `short`. A sound surrounded by silence
  reads below its level (see Theory). Rates from 22.05 kHz are measured with
  a filter designed for that rate; lower rates are first oversampled by a
  whole factor to 48 kHz or just past it. That step counts the clip's whole
  band: against its exact band-limited copy, white noise at 8, 11.025 and
  16 kHz reads -0.056, -0.049 and -0.046 LU, where going up through
  `resample` would read -0.424, -0.383 and -0.343 LU (measured:
  `test_low_rates_count_their_whole_band`).
- **The absolute gate**: a 997 Hz tone at -69 LUFS reads -69.0 and at -71 it
  is silence (`-inf`); 20 s at -65, 4 s at -45 and 2 s at -30 read -34.82,
  where a gate that dropped the -65 stretch would read -30 (measured:
  `test_absolute_gate_is_at_minus_70`). The gate is a fixed level, so the
  reading is not linear in gain across it: a quiet take whose pauses lie
  under -70 LUFS, turned up by 19.45 dB, reads 18.72 dB higher, because
  its pauses now pass the gate and are averaged in (measured:
  `test_normalize_follows_the_reading_across_the_gate`).

### `loud.momentary_max`

- **Reads**: the loudest 400 ms, LUFS.
- **Known answer**: a 200 ms burst reads -3.037 dB against the steady tone
  (closed form: half the block is filled, -3.01).
- **Negative control**: on a 100 ms grid, a 400 ms burst reads up to 0.574 dB
  differently depending on where it starts.
- **Identity**: at the default 10 ms step the same burst at four offsets
  spreads 0.026 dB; a 200 ms burst at the start of a clip reads -3.04 dB at
  steps of 10, 30, 100, 150 and 300 ms, because the window stays 400 ms
  whatever the step (measured: `test_momentary_max_belongs_to_the_sound`).
- **Register**: sounds of 400 ms and longer. A shorter sound is diluted by
  the silence that fills the block.

### `loud.short_loud`

- **Reads**: the level of a short sound, LUFS: the maximum of K-weighted
  power smoothed with a 125 ms time constant.
- **Known answer**: bursts of 200, 400 and 800 ms at one level read -23.985,
  -23.174 and -22.998 (within 1 dB of each other, the longest at its level).
- **Negative control**: `momentary_max` on the same bursts reads -26.031,
  -23.007 and -22.993 (measured: `test_short_loud_reads_level_from_200_ms`).
- **Identity**: silence around the sound changes the reading by less than
  1e-6 dB (measured: `e100_loudness_oracle`). That includes the silence
  after a low click, whose high-pass ring outlasts it: 0.1 s of silence is
  appended before filtering, and 54 clicks of 1 to 50 ms read the same cut
  tight and inside silence within 1e-9 dB. Read only as far as the last
  sample, 2 ms of 200 Hz cut tight is 0.84 dB and 10 ms of 40 Hz 2.35 dB
  under the same click in silence (measured:
  `test_short_loud_and_event_energy_rank_clicks_alike`).
- **Register**: sounds of 200 ms and longer read their level within 1 dB
  (closed form: `1 - exp(-T / 0.125)` is -0.98 dB at 200 ms). Below about
  50 ms the reading falls with the length of the event; use `event_energy`.

### `loud.event_energy`

- **Reads**: K-weighted energy referred to one second, LUFS. It is an
  exposure, not a level: doubling the length of a steady sound adds 3.01 dB.
- **Known answer**: bursts of 10, 30 and 100 ms with equal energy read
  -26.969, -26.979 and -26.982.
- **Negative control**: the RMS level of the same bursts reads -10.0, -14.77
  and -20.0 dB; `short_loud` reads -18.10, -18.44 and -19.56 (measured:
  `test_event_energy_ranks_short_events_by_energy`).
- **Identity**: a 30 ms click placed at four positions in silence reads the
  same to 1e-6 dB, where `integrated` moves by 0.969 LU (measured:
  `test_integrated_misleads_on_a_short_sound`).
- **Register**: comparing events shorter than about 50 ms with each other.
  Not for beds or lines.

### `loud.active_loud`

- **Reads**: the K-weighted level, LUFS, of the active part of a clip: the
  samples whose own 10 ms frame is within `rel_db` (30 dB) of the loudest
  such frame. There is one frame per sample, centred on it, and the clip is
  measured as it sits in silence.
- **Known answer**: 6 s of pink noise and 2 s of a 997 Hz tone read 0.016
  and 0.022 dB under their plain K-weighted level; the half frame beyond
  each end of the sound is counted with it.
- **Negative control**: with a 100 ms burst under four paddings
  `integrated` moves 1.06 LU and the plain K-weighted mean 5.61 dB. With
  the same threshold on a grid of whole 10 ms frames, a 20 ms burst moved
  in 1 ms steps reads 1.76 dB apart. With one frame of silence appended in
  place of 0.1 s and a frame, 200 ms of 40 Hz cut square reads 0.157 dB
  over the same tone inside silence. With no silence put before a clip
  that is oversampled, a 100 ms burst cut square moves with its padding by
  0.00026 dB at 8 kHz, 0.00014 at 11.025 kHz and 0.00006 at 16 kHz.
- **Identity**: the four paddings and the clip cut tight read the same
  within 1e-9 dB, at 48 kHz and, for a burst cut square, at 8, 11.025 and
  16 kHz, where `short_loud` and `event_energy` hold to the same; so do
  the ten starts of the 20 ms burst and the 40 Hz tone cut tight; a gain
  of -40, +6 or +17.3 dB moves the reading by that gain within 1e-9 dB; an
  anti-phase stereo pair reads as the mono clip (measured:
  `test_active_loud_reads_the_sound_not_the_padding`).
- **Register**: sounds from about 100 ms up, read with their threshold
  stated beside the figure. The part-filled frames at the two edges of a
  sound count as sound, so a burst of `T` seconds reads about
  `10 log10(T / (T + frame_s))` under its level: 0.05 dB at 800 ms, 0.21 at
  200 ms, 0.43 at 100 ms, 0.84 at 50 ms, 1.93 at 20 ms and 3.42 at 10 ms
  (`short_loud` reads the 100 ms burst 2.63 dB and the 20 ms one 8.57 dB
  low). A decaying sound has no edge, and the threshold decides how much of
  its tail is averaged in: an exponential decay reads
  `10 log10((1 - 10^(-rel_db / 10)) / rel_db)` plus a constant, which is
  2.21 dB lower at 50 dB than at 30 (closed form); tones and noise falling
  60 dB in 0.1 to 2 s read 1.93 to 2.20 dB lower at 50 dB and 1.33 to
  1.80 dB higher at 20. A speech-like line of 1.75 s, which has edges,
  reads 0.19 dB lower at 50 dB and 0.50 dB higher at 20; with 5 ms frames
  it reads 0.15 dB higher and with 20 ms frames 0.17 dB lower (measured:
  `test_active_loud_register`).

### `loud.session_loud`, `loud.session_gain`

- **Reads**: the loudness of a set of clips as one programme, LUFS: the
  active part of each clip (by that clip's own loudest frame), joined end
  to end, through the blocks and gates of `integrated`. `session_gain`
  returns the distance from that reading to a target as one gain, held at
  the true-peak ceiling, and applies nothing.
- **One rate for the set**: `sr` is the rate of every clip. A clip at
  another rate is resampled by the caller with `files.resample`; an array
  carries no rate, so a clip passed at the wrong one is read as a different
  sound and is not detected. Ten speech-like lines brought to 24 and
  44.1 kHz read within 0.003 LU of their 48 kHz reading, and at 16 kHz
  0.017 LU under it, where the band from 7.2 to 8 kHz lies in the
  resampler's transition. Mono and stereo clips may share a set. An array in place of
  the list, an empty list and a list of rates raise.
- **Known answer**: ten speech-like lines of 0.9 to 2.43 s, each at -30.0
  on `active_loud`, read -29.99 as a set (measured:
  `test_session_loud_reads_the_set`). The gain `session_gain` returns for
  the same lines at their own levels, applied to each with `gain_db`,
  brings the set to -20 LUFS within 1e-9 dB. The report's `active` is
  the set on the clips' own ruler: -30.0 for the ten lines at -30.0, and
  for 0.5 s of tone beside 1 s of it 6 dB down, their mean by length
  within 0.01 dB. With one line of the ten turned up 8 dB the set reads
  1.64 dB higher, its `active` 1.56 dB higher, and that line's `offset`
  rises 6.44 dB, 8.00 dB against every other line's (measured:
  `test_session_gain_is_one_gain`).
- **Negative control**: read one at a time on `integrated`, the ten lines
  at one active level are 3.82 LU apart, because each reading counts the
  pauses of its own line. A ruler read per line follows the loudest part
  of the line: with the loudest syllable of a 2.43 s line raised 6 dB,
  `short_loud` reads 5.51 dB more and `active_loud` 2.05 dB more, where the
  set's reading moves 0.42 dB and the line's `offset` 1.68 dB. An offset
  taken against the set's gated reading would compare two rulers: six
  copies of a line with its last 60 % turned down 15 dB would each read
  -1.84 dB, and six copies of a tone or of noise falling 60 dB in 2 s
  -0.73 dB, because the relative gate drops from the set what
  `active_loud` keeps in the clip.
- **Identity**: silence round any clip, a duplicated channel, and stereo
  beside mono clips change nothing (1e-9 dB), also at 16 kHz round clips
  that start mid-sound; a gain on every clip moves the reading by that
  gain; a set already at its target gets a gain of exactly 0.0; six
  copies of one clip each read an `offset` of 0 within 1e-9 dB, whatever
  the clip; the clips handed to `session_gain` are not changed.
- **The ceiling**: asked for more than the highest true peak allows, the
  gain stops 1e-8 dB under `peak_db`, at -1 dBTP as at -3,
  `limited_by_peak` is true and `shortfall` states what is missing
  (measured: `test_session_gain_is_one_gain`).
- **The threshold and the channel reading**: at `rel_db=50` the ten lines
  read 0.198 LU lower as a set and the report states the 50; with
  `mono_as="single"` the gain to a target is 3.01 dB more.
- **The absolute gate**: the set is read through the -70 LUFS gate of
  `integrated`, which `active_loud` does not have. The ten lines at -65.0
  on `active_loud` read -64.99 as a set; at -75.0 each line still has its
  reading and the set reads `-inf`, and `session_gain` raises with a
  message that names the gate and the level the sound stands at (measured:
  `test_session_loud_reads_the_set`, `test_session_gain_is_one_gain`).
- **Register**: sets holding 400 ms of sound or more between them; under
  3 s of it the report sets `short` (six of the ten lines hold 2.83 s and
  set it, seven hold 3.23 s and do not). The order of the clips moves the
  reading, because the first and last 300 ms of the join lie in fewer
  blocks than the rest: over 24 orders the ten level-matched lines spread
  0.085 LU, and the same lines at their own levels, up to 7 dB apart,
  0.42 LU (measured: `test_session_loud_reads_the_set`).

### `loud.true_peak_db`

- **Reads**: the largest magnitude of the band-limited waveform between and
  on the samples, dBTP.
- **Known answer**: a sine at a quarter of the rate with its samples at 45°
  reads +3.0103 dB above its sample peak at 24, 44.1, 48, 96 and 192 kHz
  (measured: `test_true_peak_of_fs4_at_45_degrees`). A sine at 0.23 of the
  rate at six phases is within 0.00025 dB of its amplitude (measured:
  `test_true_peak_of_a_sine_at_any_phase`). Noise band-limited to 0.4 of the
  rate is within 0.0054 dB of a 16× FFT interpolation (measured:
  `test_true_peak_against_a_brick_wall`).
- **Negative control**: the sample peak of that noise is 0.08 dB low; an odd
  oversampling factor of 5 reads the 45° sine at +2.9027 dB.
- **Identity**: oversampling in chunks gives the same reading as in one
  piece (measured: `test_true_peak_chunks_join`).
- **Independent meter**: within 0.11 dB of ffmpeg, which prints 0.1 dB steps
  (measured: `e100_loudness_oracle`).
- **Register**: content up to about 0.47 of the rate, the band over which
  the interpolation filter is flat within 0.0001 dB (unpinned). For energy
  within a few percent of Nyquist the peak depends on the reconstruction
  filter, and meters differ.

### `loud.small_speaker_loud`, `loud.small_speaker_loss_db`

- **Reads**: a level through a model of a speaker without bass, and what
  that speaker removes.
- **Known answer**: `phone_line` reads a 1 kHz sine of amplitude 0.2 at
  -15.480 against -15.488 from the filters' closed forms, and loses 48.17 dB
  at 100 Hz (closed form 48.16). `phone_knock` loses 12.303, 3.010 and
  0.017 dB at 250, 500 and 2000 Hz (closed form 12.30, 3.01, 0.02).
  `laptop_220` loses 24.101, 3.010 and 0.000 dB at 110, 220 and 1000 Hz
  (closed form 24.10, 3.01, 0) (measured: `test_phone_line_profile`,
  `test_phone_knock_profile`, `test_laptop_220_profile`).
- **Negative control**: with half of a clip silent, a plain mean falls
  3.010 dB where the gated `phone_line` reading moves 0.082 dB. A 90 Hz
  thump loses 28.25 dB against the `phone_knock` limit of -7; a 900 Hz knock
  loses 0.48 dB. A 1 kHz tone at 24 kHz read as if it were at 48 kHz moves
  the `phone_line` reading by more than 0.5 dB.
- **A clip cut tight**: `phone_knock` reads a clip the same with or without
  silence after it, within 1e-6 dB: 20 ms of 100 Hz reads -35.89, 50 ms of
  60 Hz -36.26, a 2 ms pulse -36.51 and one sample -46.91, each within
  0.1 dB of the same Butterworth filter run in time with its ring. The
  spectrum of the bare clip, where the filter's ring wraps round onto the
  clip, differs from those by more than 1 dB (measured:
  `test_phone_knock_profile`). A speech-like clip reads within 0.3 dB on
  `phone_line` at 48, 44.1 and 24 kHz, and an empty clip reads `-inf`
  (measured: `test_phone_line_profile`).
- **The gate of `phone_line`**: a tenth of the mean of all blocks. One second
  at full level, one 12 dB down and two of silence read 2.85 dB under the
  loud second alone, against 2.74 for whole seconds in closed form
  (`10 log10((1 + 0.063) / 2)`); a gate at a tenth of the loudest block
  would drop the quiet second and read 0.0 (measured:
  `test_phone_line_profile`).
- **Identity**: a signal with nothing under the corner loses less than
  0.01 dB on `laptop_220`.
- **Register**: comparison of sounds within one profile. The speakers are
  models with stated corners, not measurements of a device.

### `loud.limit`

- **Does**: holds the true peak at or under a ceiling with a gain that moves
  smoothly; the waveform is turned down, not clipped.
- **Known answer**: fourteen signals from +0.00 to +13.93 dBTP all read
  -1.0001 dBTP after limiting at -1 (measured:
  `test_limiter_never_passes_the_ceiling`). Around one peak with an attack of
  100 samples and a hold of 200, the gain falls from sample 900, holds from
  1000 to 1200 and is back at 1.0 by 1301 (measured:
  `test_limiter_gain_cannot_overshoot`). One over at 48 kHz moves the samples
  from 49, 241 and 961 before it at look-aheads of 1, 5 and 20 ms (measured:
  `test_limiter_lookahead_is_the_reach_before_a_peak`).
- **Negative control**: a hard clip at -1 dBFS reads +0.002 dBTP on the
  quarter-rate tone. Without the hold, the gain ripples 0.615 dB on a 60 Hz
  tone; with it, 0.0000 dB (measured:
  `test_limiter_hold_keeps_bass_straight`).
- **Identity**: a signal under the ceiling is returned sample for sample;
  with isolated overs, 2896 of 72 000 samples move, none farther than 720
  samples (15 ms) from an over (measured:
  `test_limiter_is_identity_under_the_ceiling`). Half a second of quiet
  noise before a second that is over comes back sample for sample at every
  setting, a look-ahead of zero included (measured:
  `test_limiter_settles_without_touching_the_quiet_part`).
- **Register**: the ceiling holds on the meter the limiter uses, four times
  oversampled at 48 kHz. A finer meter finds what lies between its points:
  the same limited white noise reads -0.70 dBTP at sixteen times and -0.53
  on a sixteen-times FFT interpolation, while a speech-like signal reads
  -0.995 on both (measured: `test_limiter_ceiling_is_on_its_own_meter`). For
  a master that must hold on any meter, set the ceiling half a decibel
  lower. A look-ahead under 1 ms is taken as 1 ms, because with none the
  detect-and-reduce rounds do not settle: with that floor removed the same
  clip runs out of rounds (measured:
  `test_limiter_settles_without_touching_the_quiet_part`). If six rounds
  ever leave an over, the remainder is taken off the whole clip, so the
  ceiling holds at the price of the identity away from the overs; that trim
  aims 0.0001 dB under the ceiling like every round, and the result reads
  -1.000087 dBTP (measured:
  `test_limiter_last_resort_holds_the_ceiling`). The ceiling is a statement
  about the float samples returned. Rounding to PCM moves each sample by up
  to half a step (a whole one with dither) and the true peak with it: over
  24 seeds of a speech-like signal levelled to -1 dBTP, a 16-bit file read
  back at most 0.0003 dB over the ceiling and a 24-bit one 0.000001 dB
  (unpinned; `test_peak_flag_allows_for_a_levelled_file` holds six seeds
  under 0.001 dB).

### `loud.normalize`

- **Known answer**: pink noise to -23 LUFS needs +1.067 dB and reads
  -23.0000 afterwards. With `peak_db=-3` the gain stops 2 dB sooner and the
  true peak reads -3.0000. A gain held by the peak stops 1e-8 dB under the
  ceiling, so that the result reads at or under it, not a rounding error
  over: over eight seeds of noise the peak is within 1e-6 dB of the ceiling
  and never above (measured:
  `test_normalize_reaches_the_target_or_says_why`).
- **Across the gate**: a quiet take at -42.45 LUFS over a room at -78 dBFS,
  asked for -23, reads -23.73 after the plain gain of +19.45 dB, because
  the room has crossed the -70 LUFS gate and more blocks are averaged.
  `normalize` gives +20.18 dB and the result reads -23.00, with the true
  peak well under the ceiling and `limited_by_peak` false, with or without
  `limit`. The correction is monotone: more gain never takes a block out.
  A target under the gate has no reading to reach: asked for -80, the
  report states `achieved` as `-inf` and an infinite `shortfall`, and does
  not blame the peak (measured:
  `test_normalize_follows_the_reading_across_the_gate`).
- **Negative control**: asked for -8 LUFS without the limiter, the result
  reads -11.359 with the true peak at -1.0000 and a reported shortfall of
  3.359.
- **Identity**: asking for the reading the clip already has returns the
  input sample for sample with a gain of 0.0 (measured:
  `test_normalize_reaches_the_target_or_says_why`).
- **With the limiter**: pink noise reaches -10 LUFS at -10.007 with the peak
  at -1.0001; asked for -8 it ends at -8.254 with a reported shortfall of
  0.254 (measured: `test_normalize_reaches_the_target_or_says_why`). A
  speech-like signal whose true peak stands about 17 dB over its loudness
  (unpinned), asked for 1, 2 and 4 dB more than that peak allows, is within
  0.009, 0.044 and 0.017 dB of the target in 2, 2 and 3 rounds, with 0.06,
  0.24 and 1.31 dB of gain added to make up what the limiter took back;
  pink noise asked for -9 LUFS is within 0.05 dB in at most three rounds
  (measured: `test_normalize_makes_up_what_the_limiter_took`).
- **Bounds**: the gain is one static gain before the limiter, so the pauses
  and the noise floor rise by exactly `gain_db`. It never exceeds the plain
  gain by more than 3 dB, and never asks the limiter for more than 12 dB off
  the highest peak. A quiet speech-like take over a floor at -70 dBFS, asked
  for 30 dB or 60 dB more than its peak allows, gets the same gain both
  times (its headroom plus 12 dB), a floor risen by that gain to within
  0.3 dB, `reduction_db` of 12.0 and a reported shortfall of 24 and 54 dB;
  giving the whole gain and limiting puts the floor 18 dB higher still
  (measured: `test_normalize_bounds_the_gain_it_gives`).
- **Active mode**: a 100 ms burst inside silence, 280 ms in all, is
  brought to -20.0 on `active_loud` within 1e-9 dB, where the default mode
  raises for want of a reading; asked for the reading it has, it comes back
  sample for sample; with `mono_as="single"` it gets 3.01 dB more gain and
  reads -20.0 as one channel (measured: `test_normalize_active_mode`).
- **Register**: `"integrated"` for sounds over 3 s, `"short"` for effects,
  `"active"` for one short line levelled on its own (a set of them is
  `session_gain`'s), `"speaker"` for a level on a small-speaker profile. With `limit=True`,
  targets a few decibels past the peak; further than that the report's
  `shortfall` is the answer.

### `rulers.clipped_runs`

- **Reads**: plateaus at each channel's own largest and smallest sample,
  flanked by a steep fall. The level need not be full scale.
- **Known answer**: a 220 Hz tone at 48 kHz clipped at half height and turned
  down to 0.3 reads 440 runs of 72 to 74 samples, as float, 16-bit, 16-bit
  dithered and 24-bit dithered (measured:
  `test_clipped_runs_counts_a_clipped_sine`).
- **Negative control**: a 25 Hz sine in 16 bits holds 25 runs of three equal
  samples at its crests (the test asserts at least 20), which a count of
  equal samples reports, and reads 0 runs (measured:
  `test_clipped_runs_pass_unclipped_signals`).
- **Identity**: a gain, an offset and a duplicated channel move no run; one
  clipped channel beside a clean one returns that channel's runs, where a
  mono sum reads none (measured:
  `test_clipped_runs_identity_channels_and_register`).
- **Gate**: a run must be flanked by a fall of more than 63 run-end depths.
  The depth `d` of a run is how far its own end samples may sit under the
  true crest: five quantisation steps in the search within two steps, two
  in the exact search, `tol` plus three steps when `tol` is given. The fall
  is the largest drop of the waveform under the channel's extreme a quarter,
  a half and one run length beyond each end, counted in units of `d`.
  Samples on no quantisation lattice are searched for exact plateaus only,
  and beside those any fall counts. On unclipped signals the largest fall
  measured is 26.6; on sines with 0.5 dB clipped off and turned down by up
  to 20 dB the smallest is 150.4; 63 is their geometric mean (measured:
  `test_clipped_runs_gate_sits_between_crests_and_clips`).
- **Register**: plateaus that are still flat and still at the extremes.
  After a 3 ms and a 10 ms fade the tone above reads 435 of its 440 runs;
  after a 48 → 44.1 kHz resample it reads none. Filtering and lossy coding
  remove plateaus in the same way. A square wave reads one run per half
  cycle; that is a statement about the waveform, not about how it was made
  (measured: `test_clipped_runs_on_square_waves`).
- **A slope is not a plateau**: where a channel's highest samples are the
  successive samples of a ramp, their even spacing reads as a quantisation
  step, three of them lie within two "steps" of the top and the jump beside
  them is a fall. A run found within two steps whose samples all move the
  same way, each by half a step or more, is therefore left out. Sawtooth
  waves with a period of a whole number of samples (50 and 100 Hz at
  44.1 kHz; in the 100 Hz one the search finds 100 such runs a second), a
  hard onset
  with an exponential decay and a ramp cut dead, in float64, 24 bits and
  float32, all read 0 runs and raise no flag; the same sawtooth with its top
  cut flat reads its 99 runs of 24 samples. The cost is on the shortest
  dithered plateaus: three dithered samples of one level come out in strict
  order 3 times in 128 and are then left out; longer runs lose
  correspondingly less, and the 440 runs of the dithered tone above are all
  kept. With `tol` given the rule is not applied: every run within `tol`
  counts, the three samples under a sawtooth's top included (measured:
  `test_clipped_runs_leave_a_slope_out`).

### `rulers.dc_offset`

- **Reads**: the 0 Hz component as a signed linear amplitude, by a
  Hann-weighted mean.
- **Known answer**: offsets of +0.01 and -0.02 under a 50 Hz tone read within
  1 %; the worst channel of a pair is returned.
- **Negative control**: the plain mean of a clean half-scale 50 Hz tone,
  0.25 s long and cut mid-cycle, is -37.9 dBFS; the Hann mean is -81.7 dBFS.
- **Identity**: what `files.condition` leaves reads under -65 dBFS
  (measured: `test_dc_offset_reads_an_offset_not_a_cut_cycle`).
- **Gate**: `flags` warns beyond -50 dBFS, between what offset-free sound
  reads and an offset of 1 % of full scale (-40 dBFS). What offset-free
  white noise reads follows from its level and its length: an RMS of the
  level less `10 log10(n / 1.5)` dB for `n` samples (closed form; 1.5 is the
  Hann window's noise bandwidth). Over 300 seeds at -20 dBFS and 48 kHz: one
  second reads -64.8 dBFS RMS (law -65.1), the largest -55.5; a tenth of a
  second -55.3 (law -55.1), the largest -46.2, with 6.3 % of the clips past
  -50. So for a short loud clip the limit rises to 12 dB over the law
  (`dc_limit_db`: -43.1 for that tenth of a second), which clears every
  seed, and a real offset of 1 % in the same clip is still reported
  (measured: `test_dc_of_offset_free_noise_follows_its_length`).
- **Register**: an offset that holds for the whole clip. Content below about
  2 / duration Hz cannot be told from an offset and is counted as one.

### `rulers.noise_floor_db`

- **Reads**: the level of the quietest 20 ms blocks, dBFS RMS, unweighted,
  taken about the offset those blocks sit on.
- **Known answer**: a gated tone over white noise at -70.0 dBFS reads -70.2
  at 44.1 and 48 kHz; an offset or zero padding does not move it (measured:
  `test_noise_floor_reads_the_pauses`). Bursts cut half a cycle late over
  floors at -70 and -90 dBFS read -70.17 and -90.17, and a 5 ms one-sided
  thump over a floor at -90 reads -90.30 (measured:
  `test_noise_floor_is_taken_about_the_pauses_own_offset`). Bursts 30 ms
  apart over a floor at -70 read -69.99 (measured:
  `test_noise_floor_block_fits_between_two_words`).
- **Negative control**: steady noise at -20 dBFS reads -20.2: without a pause
  the quietest blocks are the sound itself. The same percentile taken about
  the mean of the whole clip reads the three cases above at -60.76, -61.23
  and -46.01, the level of the clip's own mean. Blocks of 50 ms read the
  30 ms gaps at -17.4.
- **Identity**: halving the gain moves the reading 6.0206 dB (measured:
  `test_noise_floor_without_pauses_is_only_a_bound`); an offset of 0.02
  under the cut bursts and the thump moves it less than 0.05 dB.
- **Register**: takes with pauses. Without a pause the reading is an upper
  bound on the floor; `flags` treats a floor within 20 dB of the loudest
  125 ms as "no pause found" and raises nothing. The reading sits slightly
  under the true floor because it is a low percentile of scattering blocks
  (0.2 dB for white noise; 0.7 dB for the pink noise from 20 Hz up of
  `test_noise_floor_reads_the_pauses`, which brackets it between 0 and
  1.5 dB). A
  rumble under the floor is noise, not offset, and stays in the reading:
  17 Hz at -60 dBFS reads -62.2, where each block about its own mean would
  read -69.4. The pauses are found by ranking blocks about the median of
  their means, which fails for a sound that swings one way only, by more
  than it varies, and fills most of the blocks: rectified pulses
  (`0.3 |sin|^4` at 150 Hz) in 70 % of a clip over a floor at -70 dBFS read
  -19.23, the level of the pulses. All three conditions are needed: the
  same pulses in 45 % of the clip read -70.17, and with their mean removed,
  as a microphone delivers them, -70.05 at 70 %. `flags` says nothing in
  that case, the reading being within 20 dB of the loudness (measured:
  `test_noise_floor_register_one_sided_sound`).

### `rulers.bandwidth_hz`, `rulers.highpass_corner_hz`, `rulers.spur_hz`

- **Reads**: where the occupied band ends and begins: the highest (lowest)
  frequency whose adjacent third-octave still holds power within `drop_db` of
  the loudest third-octave of the long-term spectrum, lone tones left out.
  Analysis window at most 0.7 s, at the clip's own rate, 0 to half of it.
- **Known answer**: noise occupying exactly 120 to 7200 Hz reads 7200.3 and
  119.6 Hz at 48 kHz, and within 0.2 % and 3 % at 16, 44.1, 48 and 96 kHz;
  full-band noise reads above 0.995 of Nyquist (measured:
  `test_band_reads_a_dead_stop`).
- **Negative control**: `drop_db=6` reads full-band noise falling 6 dB per
  octave as ending at 1.7 kHz; the default reads it as full band (measured:
  `test_band_a_small_drop_is_the_wrong_ruler`).
- **Identity**: a gain, an offset, a duplicated channel and an anti-phase
  pair read the same edges to 1e-6 (measured:
  `test_band_identity_and_channels`).
- **Lone tones**: a run of occupied positions under half an octave wide with
  an octave and a half or more of nothing on both sides is a spur. It moves
  neither edge and `spur_hz` names it. A 15 734 Hz tone at -55 dBFS over
  noise that stops at 4 kHz leaves the band at 4.0 kHz and reads 15 734 Hz
  within 2 Hz; 50 Hz at -55 dBFS under noise from 300 Hz leaves the lower
  edge at 300 Hz and reads 50 Hz. A tone under the threshold is not seen; a
  tone at 10 kHz over the 4 kHz band, a gap of one octave, is that band's
  edge; the partials of a
  whole or an odd-only harmonic series are never spurs (the widest gap, from
  a fundamental to its third harmonic, is 1.25 octaves); and the run holding
  the loudest third-octave is never a spur (measured:
  `test_band_leaves_a_lone_tone_out`).
- **Gate**: `drop_db=35` lies between content (the top third-octave of noise
  falling 9 dB per octave, 31.0 dB down at 16 kHz) and non-content (a white
  floor at -60 dBFS under a -20 dBFS signal that stops at 7.2 kHz, 38.8 dB
  down) (measured: `test_band_drop_sits_between_content_and_floor`). The
  12 kHz intake limit lies between a chain through 24 kHz (reads 11.31 kHz)
  and one through 32 kHz (15.08 kHz) (measured:
  `test_band_limit_parts_a_24k_chain_from_a_32k_one`).
- **Register**: the edge is where content ends, not the corner of the filter
  that shaped it. White noise through `phone_channel`'s 7200 Hz low-pass
  reads 10.28 kHz, and through its 120 Hz high-pass 83 Hz. A dull source
  reads narrow; a noisy take reads Nyquist; a clip cut square has a click at
  the cut, which is broadband (0.1 s of the 7.2 kHz noise reads 8.2 kHz cut
  square and 7.2 kHz faded). Every reading is referred to the single loudest
  third-octave, so one loud narrow component beside a full-band sound pulls
  the threshold up: noise falling 9 dB per octave reads 20.8 kHz alone and
  with a 50 Hz tone 10 dB under its RMS, 10.6 kHz with the tone at its RMS
  and 5.4 kHz with it 6 dB over (measured:
  `test_band_one_loud_tone_moves_the_reference`).

### `rulers.card`, `rulers.flags`, `rulers.info`

- **Known answer**: a half-scale 997 Hz tone reads peak -6.02 dBFS, loudness
  -6.04 LUFS (`"dual"`) and -9.05 (`"single"`), crest 3.06 dB, centroid
  997 Hz; under 400 ms `lufs` is `NaN` (measured: `test_card_known_answers`).
  `clipped_samples` is the number of samples the runs cover (measured:
  `test_clipped_runs_counts_a_clipped_sine`). Of two channels the true peak
  is the worse one's, whichever it is (measured: `test_card_channel_policy`).
- **Centroid**: read at the clip's own rate over its whole band. `card`
  reads a 1 kHz tone at 1000 Hz at 22.05, 44.1, 48 and 96 kHz, and white
  noise at a quarter of the rate at 48 and 96 kHz; two channels pool by
  power (1 kHz beside 4 kHz a tenth as large reads 1030 Hz, not 2500).
  Negative control: `loam.ruler.centroid_hz` handed a 48 kHz clip without
  its rate reads the 1 kHz tone at 918.75 Hz, and a 44.1 kHz copy of 96 kHz
  white noise reads 10.3 kHz (measured: `test_card_centroid_at_any_rate`).
- **Flags**: each of the sample-based warnings fires alone on its own fault
  and a clean take raises none (measured: `test_flags_fire_one_at_a_time`).
  Each limit is held from both sides: a true peak of -0.9 dBTP, a band of
  11.9 kHz, a floor at -59 dBFS and an offset of 0.004 of either sign each
  raise their one warning, and -1.1, 12.1 kHz, -61 and 0.002 raise none
  (measured: `test_flags_limits_sit_where_they_are_stated`). The peak
  warning allows 0.01 dB: a file levelled to -1 dBTP by `loud.normalize`
  or `loud.limit` and written as 16-bit or 24-bit PCM, dithered or not,
  reads up to 0.0003 dB over on the way back in and raises no warning,
  where a file 0.02 dB over does (measured:
  `test_peak_flag_allows_for_a_levelled_file`). The floor
  warning needs a pause: steady noise at -20 dBFS, a tone with tremolo and a
  tight one-shot all read a "floor" above -60 and raise nothing, where a
  gated tone over a room at -50 dBFS is reported (measured:
  `test_floor_flag_needs_a_pause`).
- **Identity**: halving the gain moves the level readings 6.0206 dB and
  nothing else; a 24-bit WAV round trip changes no reading by more than 0.1 %
  (measured: `test_card_identity_through_gain_and_a_file`).
- **Register**: `centroid_hz` is one Hann window over the whole clip, so the
  middle counts most. The `lossy` warning is the container's word only: the
  same samples in a WAV raise no such warning (measured:
  `test_info_takes_the_containers_word_for_lossy`).

### `loam.spectral.stft`, `istft`

- **Known answer**: a sine on a bin centre reads `a * nfft / 4` in that bin
  and half that in its neighbours (measured: `test_sine_on_a_bin_centre`); a
  click lands in the frame nearest to it (measured:
  `test_click_lands_in_the_nearest_frame`).
- **Negative control**: a Hann window with `hop == nfft` returns the input
  with a residual of -23.2 dB; Hann analysis with Hamming synthesis, -30.2 dB
  (measured: `test_no_overlap_fails_identity`,
  `test_wrong_hop_on_the_way_back_fails_identity`, which assert a residual
  between -60 and 0 dB for the first and above -150 dB for the second).
- **Identity**: with the default sizes, `istft(stft(x), len(x))` returns `x`
  with a residual under -300 dB for lengths from 255 to 48 000 samples; the
  gate is -250 dB
  (measured: `test_identity_white_noise`,
  `test_identity_odd_lengths_and_pairs`).
- **Register**: one channel, any rate (the transform takes none). The
  identity holds for any window and hop that leave every sample covered,
  with the same sizes on the way back; every frame is held in memory.

## Listening tests: `tools/audition.py`

A ruler measures a sound; how it sounds is a listener's verdict.
`tools/audition.py` builds a blind listening page from a manifest and reads
back the verdicts the page hands out. It is a tool, not part of the package:
it imports `loam.mic.files`, `loam.mic.loud`, `loam.mic.phone`, numpy, scipy
and the standard library (measured:
`test_audition_imports_only_what_a_tool_may`).

    python3 tools/audition.py build MANIFEST --out DIR [--pool DIR]
            [--seed N] [--codec mp3|vorbis]
    python3 tools/audition.py join EXPORT KEY [--readings JSON] [--json]

`build` writes three things under `DIR`, which must pass the path guard and
be empty or absent:

    DIR/page/index.html   the page: one file, with its sounds inside it
    DIR/page/media/       the same sounds as files, under neutral ids
    DIR/key.json          which id is which sound, and the gains

`page/` is what a listener is given, as a folder, as the one HTML file, or
served as static files. `key.json` stays with whoever built the page.
`join` prints one row per verdict and the statistics; exit status 0 done,
1 refused (one line on standard error, with no directory in it), 2 usage
error (measured: `test_cli_builds_and_joins_and_names_no_directory`).

| Function | Returns | Notes |
| --- | --- | --- |
| `build(manifest, out_dir, seed=0, *, pool=(), codec=None)` | `dict(page, mode, ruler, target, order, gains, items, corr, files)` | `manifest` is a dict or a JSON file. `pool` is a directory of WAV files or a sequence of `(x, sr)` pairs. `gains` maps each source's `sha12` to its gain in dB; `order` is the ids as the page first plays them; `files` are names relative to `out_dir`. Nothing returned is a path. |
| `join(export, key, readings=None)` | list of dicts | One row per ranked sound (`rank`), per trial (`abx`, `yesno`); every sound named by `sha12`. `readings` is `{sha12: {...}}` or a list of dicts that each hold `sha12` (the output of `python3 -m loam.mic info --json`), set beside each row of `rank` and `yesno`. Raises `ValueError` when the verdicts are from another page than the key's, when an answer is not one the page can give, when the key is not as `build` wrote it, and when `readings` has another shape. |
| `stats(verdicts)` | dict | The statistics of `join`'s rows (see below). |
| `exported(data, answers, phone=False)` | dict | The verdict file the page writes for the given answers. It defines the format; simulated listeners in the tests are this function fed by a rule. |
| `page_data(html)` | dict | The data a page carries. |
| `corr(a, sr_a, b, sr_b)` | 0 to 1 | How much of one sound is the other: a normalised cross-correlation in the band of a voice that follows a small change of speed (see The private bound). |
| `binom_tail(n, k)` | probability | P(X ≥ k) for n fair guesses, as a ratio of two integers. |

### The manifest

    {
      "format": "audition/1",
      "mode": "rank",
      "kind": "artefact",
      "question": "Which is the clearest?",
      "match": {"ruler": "short", "tol_lu": 0.5},
      "items": [
        {"src": "3b0e5a9c41d2", "role": "candidate"},
        {"src": "9f27c6d80a15", "role": "anchor"},
        {"src": "c4d1e83f6b70", "role": "reference"}
      ],
      "private": ["c4d1e83f6b70"],
      "seed": 0
    }

| Field | Value | Default |
| --- | --- | --- |
| `format` | `"audition/1"` | required |
| `mode` | `"rank"`, `"abx"` or `"yesno"` | required |
| `kind` | `"identity"` (who or what is heard) or `"artefact"` (damage, quality) | `"identity"` |
| `question` | the sentence shown above the controls | required |
| `answers` | the two button labels of `yesno` | `["Yes", "No"]` |
| `match` | `ruler`: `"integrated"`, `"short"` or `"event"`; `tol_lu`; `peak_dbtp`; `target` in LUFS | `"short"`, 0.5, -1.0, none |
| `items` | a list of `{"src": sha12, "role": role}` and nothing else | required |
| `private` | `sha12` of recordings no item may be a copy of | `[]` |
| `corr_max` | the bound on `corr` against each private recording | 0.6 |
| `trials` | `abx` only: the number of trials, 1 to 64 | 16 |
| `seed` | a whole number | 0 |

A sound is named by its `sha12` and by nothing else. It is looked up in a
pool: the WAV files of one directory (`--pool`, by default the directory
the manifest is in), each read and hashed, or pairs of samples and rate
passed to `build`. A manifest therefore holds no file name and no path, a
sound can be renamed or moved without the manifest changing, and a
manifest that names a sound the pool does not hold is refused with the
hash. Other containers are converted to WAV first; the pool reader needs
no backend.

| Mode | Items | The page shows | A verdict is | Hidden copy |
| --- | --- | --- | --- | --- |
| `rank` | 2 to 12 | every sound in a list, each with a play button and Up and Down | the list from first to last | one, of a candidate |
| `abx` | exactly 2 | per trial, play buttons A, B and X and the choices "X is A", "X is B" | the side taken for X | X is always one of two copies, one of each item |
| `yesno` | 1 to 48 | per trial, one play button and the two answers | yes or no | one, of a candidate |

| Role | Meaning |
| --- | --- |
| `candidate` | a sound under test |
| `anchor` | one deliberately poor sound; at most one per manifest |
| `reference` | the untreated original. Refused when `kind` is `"identity"`, where hearing the original gives the answer away; in an `"artefact"` manifest it is exempt from the private bound |
| `reject_pick` | a sound already rejected, put back in as a check |
| `foil` | a sound that is not what the question asks about (another speaker through the same chain); `yesno` counts a yes to one as a false alarm |

One generator deals the ids, the hidden copy and every trial. It is seeded
by a digest of the whole manifest as checked, with its defaults filled in
(the sounds, the roles, the texts, the match, the manifest's own `seed`),
and by the `seed` argument. Two manifests therefore do not share a deal for
having the same number of items, and the same manifest under another `seed`
argument is another sitting of the same test. The same manifest and `seed`
deal the same sitting again: whoever has read its key is no longer blind to
it, and takes the next sitting under another seed. Over 400 sittings of one
`abx` manifest X was on side A between 0.47 and 0.55 of the time at each of
the 16 trials and on the same side as the trial before 0.499 of the time;
forty manifests under the default seeds had forty different answer sheets,
and under a generator seeded without the manifest, one (measured:
`test_the_deal_follows_the_manifest_and_is_fair`).

### What `build` does to the sounds

- **Loudness.** Each item gets one gain so that all read alike on the ruler
  the manifest names, a mono item read as the page plays it (`mono_as=
  "dual"`). Without `match.target` the common level is the highest that
  raises no item and leaves every true peak at or under `peak_dbtp`. With
  `match.target` an item is raised as far as its true peak allows, and a
  manifest whose items then read more than `tol_lu` apart is refused; the
  message gives the level every item reaches. Gains are floored to
  0.001 dB, applied as stated and written to the key. On six speech-like
  sounds spread over 8 dB the media read within 0.001 LU of each other on
  each of the three rulers (measured:
  `test_loudness_is_matched_by_the_ruler_named`,
  `test_items_that_cannot_be_matched_are_refused`).
- **Media.** 16-bit WAV through `files.write` at each item's own rate, or
  mp3 or Ogg Vorbis through `files.encode` with `--codec`. A codec may move
  the level: each item's key entry then holds `decoded`, the ruler's reading
  of the file as it decodes, and items that no longer agree within `tol_lu`
  are refused. libmp3lame at its default bitrate returned every item
  0.45 dB lower (measured: `test_encoded_media`).
- **The hidden copy.** One candidate (any item, when there is no candidate)
  is entered twice under two ids. The two files hold the same bytes.
- **Ids.** `s01`, `s02`, ... dealt by the seed, so an id says nothing about
  the manifest's order. Media files are named by id.

The same manifest, pool, seed and codec give the same bytes in the page and
the key, and as WAV in the media (measured:
`test_build_is_deterministic_and_carries_no_name`).

### What `build` refuses

Every refusal but an encoder's is raised before anything is written, and
a build that an encoder stops part-way removes what it wrote (measured:
`test_manifests_that_are_refused`, `test_encoded_media`).

- **An output directory that is not empty.** A page already there has a key
  that verdicts may still need.
- **A path inside the work tree** outside `render/`, by `files.guard_out`.
- **Items that cannot be matched** under the true-peak ceiling, or that have
  no reading on the ruler (silence; under 400 ms on `"integrated"`).
- **A copy of a private recording** (see below).
- **`reference` in an identity question.**
- **Text that would carry a source to the page.** The question and the
  answers are refused when they hold a backslash; a slash that begins a
  path, which is any slash followed by something other than a space and
  not preceded by a letter or a digit (`/...`, `./...`, `C:/...`,
  `[/...`, `file:///...`, `//host/...`), or a `~` with a slash after it
  in the same word; the extension of a sound file; the `sha12` of an item
  or of a private recording of the manifest; or the name of a WAV file in
  the pool directory (with its extension, or without it when three
  characters or more remain) as a word of its own in any letter case.
  Text and names are compared in Unicode form NFKC, so a name the file
  system stores decomposed is found when it is typed composed, and a
  full-width slash is a slash. An item holds `src` and `role` only, and
  `src` must be twelve hex digits, so a label or a file name has no field
  to travel in. No refusal repeats the text it refuses (measured:
  `test_text_that_names_a_source_is_refused`).

### The private bound

`corr` says how much of one sound is the other, from 0 to 1. Both sounds
are taken to the lower of their two rates and through one band, 300 Hz to
3.4 kHz (second order, zero phase), so that rumble, hum or hiss that only
one of them carries does not count. The shorter is then slid along the
longer, with at least half of it overlapping, and read two ways; the larger
reading is returned, the largest over every pair of channels.

- **One lag for the whole sound**: the largest absolute inner product over
  the norm of the shorter times the norm of the stretch of the longer under
  it.
- **A lag for every block**: the shorter sound is cut into blocks of 50 ms
  and each takes a lag of its own, which may differ from the lag of the
  block before by one sample and 0.5 % of a block. The reading is the
  largest sum of the blocks' inner products over all such runs of lags
  (found exactly, block by block), over the same norms. The lags tried lie
  within 30 ms, and the drift over half the sound, of where the two
  envelopes (RMS in 10 ms steps) fit best. This follows a copy played a
  little fast or slow, as a copy made on another device's clock is.

An item that reads above `corr_max` against a recording listed in `private`
is refused, and the largest reading met is written to the key.

| Compared with a 1.6 s speech-like sound | `corr` |
| --- | --- |
| a copy at -9 dB in 16 bits; its middle third; a copy at 16 kHz; a copy with silence added; a copy with its polarity turned | 1.0000 |
| a copy through a 300 Hz to 3.4 kHz band | 0.995 |
| the sound with a 30 Hz rumble 5 dB over it, against its own 75 Hz high-pass | 1.0000 |
| the same take played 0.2 % fast | 0.99 (0.36 with one lag for the whole sound) |
| the same take played 0.5 % fast or slow; a 6 s take played 0.5 % fast | 0.95 |
| the same take played 1 % fast | 0.77 |
| the same take played 6 % fast | 0.18 |
| twelve other takes of the same synthetic voice | 0.31 at most |
| white noise | 0.06 |

(measured: `test_corr_tells_a_copy_from_another_take`,
`test_a_private_recording_is_refused_as_an_item`). Register: a second or
more of sound with a moving pitch. A click correlates with any click and a
steady tone with any tone near it; twelve takes of 0.4 s read up to 0.81
against another take of the same synthetic voice, above the bound. Two
takes that open on the same syllable at the same pitch read high too: of
sixty takes of the synthetic voice, whose takes all have the same
resonances, one read 0.66 against the first and the next 0.55. A refusal
of a sound that is not a copy is lifted with `corr_max` in the manifest.
A stretch more than 60 dB under the loudest is not judged. The bound
catches an untreated original listed by mistake. It does not judge a
treated sound: a recording that has been stretched by several per cent,
shifted in pitch or resynthesised is not a copy by this measure, and may
still be recognised.

### The page

One HTML file with its style, its script and its sounds (base64) inside
it. It requests nothing from the network, sets no cookie and stores
nothing, so it runs from a `file://` address as well as from a server
(measured: `test_build_is_deterministic_and_carries_no_name`, which checks
that the page holds no address, no source hash and no role). Its text is
the manifest's question and the names of its controls: Phone speaker, the
play buttons (letters in `rank`; A, B, X; Play), Up, Down, Keep order,
"X is A", "X is B", the two answers, Previous, Next, Save verdicts, and a
count of trials. A sound starts only when its button is pressed and stops
when the button is pressed again; one sound plays at a time, also when a
button is pressed again before its sound has decoded. An answer or a move
leaves the focus on the button that gave it. In `rank`, the order on the
screen becomes the answer when a sound is moved or Keep order is pressed.
Save verdicts downloads `verdicts-<page id>.json`; the same JSON is always
shown in a text box below the button, to copy where a download is not
possible. With an answer given and not yet saved, the page asks the
browser to confirm before it is left or reloaded (measured:
`test_the_page_on_a_stand_in_document`, which presses the controls of the
page's script under node against a stand-in document and audio context,
and skips without node).

The order of every trial is dealt by `build` and travels in the page; the
script only records answers. Its verdict object is the one `exported`
returns, for answers given in any order with the switch on or off, and a
ranking reached by single moves is that ranking (measured:
`test_the_pages_script_writes_what_exported_writes`, which runs the script
under node and skips without it).

    {"format": "audition-verdicts/1", "page": "80c8b8da5bf4", "mode": "abx",
     "answers": [{"t": 0, "v": "s03", "phone": false}, ...]}

`v` is the list of ids from first to last (`rank`; `null` until a sound is
moved or the order is kept), the id of the side taken (`abx`), `"yes"` or
`"no"` (`yesno`), and `null` for a trial not answered. `phone` is the state
of the Phone speaker switch when the answer was given. The file holds ids
only: no hash, no name, no time and nothing about the browser.

The Phone speaker switch routes playback through two Web Audio biquad
filters in series and a gain: a second-order high-pass at 1000 Hz with Q
0.41, a second-order low-pass at 8000 Hz with Q 0.52, and +4.1 dB. The
constants are `phone.BIQUADS`, the `typical` phone curve fitted as digital
filters at 44.1 and 48 kHz (see A phone's own speaker); `PHONE_TOGGLE` in
`tools/audition.py` is that object, and the numbers travel in the page's
data. Web Audio computes these two filter types with the Audio EQ
Cookbook's coefficients and takes their Q in decibels, with
alpha = sin(w0) / (2 * 10^(Q / 20)), so the script hands over
20 log10 of each Q, -7.744 dB and -5.680 dB, and the browser's filters are
the sections `phone.biquads()` returns; the gain follows the two filters
where `biquads()` has it in the first (measured:
`test_the_phone_switch_is_two_biquads_and_a_gain`). Read in Chrome 158
from the page's own filter chain on an `OfflineAudioContext`, the response
is that of `phone.biquads()` within 0.0011 dB at eight frequencies from
100 Hz to 16 kHz, at 44.1 and at 48 kHz (measured:
`test_the_phone_switch_moves_the_match`, which holds the browser's figures
as constants):

| Rate | 100 Hz | 300 Hz | 1 kHz | 2 kHz | 4 kHz | 8 kHz | 10 kHz | 16 kHz |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 44.1 kHz | -36.097 | -18.193 | -3.735 | 0.642 | 1.717 | -1.788 | -4.699 | -17.771 |
| 48 kHz | -36.094 | -18.190 | -3.739 | 0.625 | 1.667 | -1.796 | -4.548 | -15.805 |

The filters run at the rate of the listener's audio output, to which the
browser converts each sound as it decodes it. The switch models a
frequency response and nothing else: no distortion, no limiter, no level
ceiling.

### The key

`key.json` is the only file in which an id meets a `sha12`:

    format, page, mode, kind, seed, codec
    match    ruler, tol_lu, peak_dbtp, target (the common level, LUFS)
    items    per id: id, src, role, copy, gain_db, reading, peak_dbtp
             (and decoded, for encoded media)
    trials   as dealt: the same list the page carries
    corr     bound, worst (largest reading met), private

`page` is twelve hex digits of a SHA-256 over the rest of the key as it
stood before the media were written; the page and every verdict file carry
it. `join` refuses verdicts whose page id is not the key's, and a key
whose page id does not follow from the rest of it, which is any key that
was cut short or changed. The key
holds hashes and readings of the sources, no name and no path. `join`
gives back, for every id, the hash of the sound that is in that id's media
file (measured: `test_build_export_join_gives_back_the_hashes`).

### What the statistics mean

| Mode | `stats` returns | Meaning |
| --- | --- | --- |
| `rank` | `n, answered, duplicate_distance, duplicate_p, anchor_rank` | `duplicate_distance` is how many places apart the two copies of one sound were put (1 is side by side). `duplicate_p` is the share of all orders of `n` sounds that put them that near or nearer, `d (2n - d - 1) / (n (n - 1))`. `anchor_rank` is the place of the anchor. |
| `abx` | `trials, answered, correct, p` | `p` is `binom_tail(answered, correct)`: the probability that a listener who hears no difference, and guesses, is right this often or more. 12 of 16 gives 2517/65536 = 0.0384, 11 of 16 gives 0.105. |
| `yesno` | `trials, answered, hits, signals, hit_rate, false_alarms, foils, false_alarm_rate, duplicate_same` | A signal is an item that is not a foil. `hit_rate` is the share of signals answered yes, `false_alarm_rate` the share of foils answered yes, over the trials answered; `NaN` with none. `duplicate_same` is whether the two copies got one answer. |

Controls:

| Capability | Known answer | Negative control | Identity |
| --- | --- | --- | --- |
| Binomial tail | Equals integer arithmetic for every `k` and `n` up to 24, and scipy's survival function to 1e-12 | The point probability of 12 of 16 is not the tail | `binom_tail(n, 0)` is 1 (`test_binomial_tail_is_exact`) |
| Duplicate distance | `duplicate_p` equals the count over all orders of 3, 5 and 6 sounds; a simulated listener ranking by a hidden score plus Gaussian noise puts the copies as far apart as the closed form (a sum of bivariate normal areas) says: 1.24 against 1.228 at a noise of 0.7 of a score step, 1.95 against 1.915 at 2.0, over 3000 sittings each | A listener who orders at random puts the copies 2.65 places apart on average (closed form `(n + 1) / 3` = 2.667 for seven) and side by side in 0.290 of sittings (2/7) | With no noise the copies are side by side in every sitting (`test_duplicate_p_counts_the_orders`, `test_a_ranking_listener_puts_the_copies_together`, `test_a_guessing_ranker_puts_the_copies_apart`) |
| ABX | A listener right 19 times in 20 passes at 0.05 in more than 99 % of 500 sittings; always right reads 2^-16; twelve right with four trials left alone reads 2^-12 | Of 4000 guessing sittings 0.046 pass at 0.05 (closed form 0.0384; the bracket is 3.5 standard errors) | (`test_a_guessing_listener_does_not_pass_abx`) |
| The deal | Over 400 sittings X is on either side half the time at every trial (0.47 to 0.55) and on the side of the trial before 0.499 of the time; each of five candidates is the one copied 65 to 91 times | A generator seeded without the manifest deals forty manifests one answer sheet | The same manifest and seed deal the same sitting (`test_the_deal_follows_the_manifest_and_is_fair`) |
| Yes/no | Rates equal counts made by hand for a listener answering at random, unanswered trials left out | A listener who says yes to everything has a hit rate of 1 and a false-alarm rate of 1 | Yes to every signal and no to every foil reads 1 and 0 (`test_yes_no_rates_are_counts`) |
| Loudness match | The media read within 0.001 LU of each other on the ruler named (bracket 0.02) | The sounds as they came differ by 7.8 to 8.3 LU on the same check; a target 0.7 LU above what the peak ceiling allows is refused | The item that needs no gain is written byte for byte as `files.write` writes its source (`test_loudness_is_matched_by_the_ruler_named`, `test_items_that_cannot_be_matched_are_refused`) |
| Private bound | Copies read 0.95 to 1.0000, through a band, a rumble only one carries and a speed change of 0.5 %, and are refused as items | Twelve other takes, a take played 6 % fast and noise read 0.31 at most and pass; with one lag for the whole sound a copy played 0.2 % fast reads 0.36 | A sound against itself reads 1; an item in the role `reference` passes in an artefact question (`test_corr_tells_a_copy_from_another_take`, `test_a_private_recording_is_refused_as_an_item`) |
| Page and key | Every media file holds its source at the gain the key states, to the 16-bit step | Another seed gives another page and another key; verdicts from another page are refused by `join` | The same manifest and seed give the same bytes; build, export and join return the hashes that went in (`test_build_is_deterministic_and_carries_no_name`, `test_build_export_join_gives_back_the_hashes`) |
| The page's script | Its verdict object equals `exported` for six sittings in each mode | A script with one expression changed does not | A page nobody touched exports every answer as `null` (`test_the_pages_script_writes_what_exported_writes`) |
| The page's controls | A sound asked for three times before it has decoded plays once; an answer and a move keep the focus; Keep order records the order shown; leaving is held up while an answer is unsaved | The script without its guard starts two sounds; without the refocus a move drops the focus; without the unsaved mark leaving is not held up | A page whose sounds were only played exports `null`, and after Save verdicts it may be left (`test_the_page_on_a_stand_in_document`) |
| Phone speaker switch | The page's constants are `phone.BIQUADS`; Q of -7.744 dB and -5.680 dB handed to the two filters, gain 10^(4.1/20), high-pass into low-pass into the output | A script that hands Q over as a plain number gives 0.41, not -7.744 | Off is gain 1 on the direct path and 0 on the filtered one, before and after a round trip (`test_the_phone_switch_is_two_biquads_and_a_gain`) |
| The match through the switch | `phone.biquads()` has the response read from Chrome 158's rendering of the page's filter chain at eight frequencies, within 0.0011 dB at 44.1 kHz and 0.0004 dB at 48 kHz, and so have the Web Audio specification's formulas fed the page's constants; through it at 48 kHz a take, the same take low-passed at 3.4 kHz and a higher voice read 0.78 LU apart | The specification's formulas fed the fit to analogue prototypes (887 Hz, 6145 Hz, +1.9 dB) are 6.88 dB from the browser at 16 kHz at 44.1 kHz and 6.52 dB at 48 kHz; the same three sounds without the switch read 0.001 LU apart | Five takes of one voice stay within 0.20 LU through it (`test_the_phone_switch_moves_the_match`) |

What the statistics do not show:

- **One listener, one device, one sitting.** A pass is evidence that this
  listener told these sounds apart on the device and at the volume used.
  It says nothing about another listener, a phone speaker when the test
  was taken on headphones, or the same listener after practice.
- **`p` is not the probability that there is no difference.** It is the
  rate at which guessing does as well. One sitting in 26 passes by
  guessing (0.0384), so a pass among many sittings or many pairs is
  expected by chance.
- **A fail is not inaudibility.** A listener who is right 70 % of the time
  hears a difference and passes 12 of 16 in 45 % of sittings; one who is
  right 60 % of the time passes in 17 % (closed form: the upper tail of a
  binomial with that probability).
- **Copies side by side are weak evidence.** `duplicate_p` for adjacent
  copies is 2/n: 0.29 for seven sounds, and 0.15 at the least (twelve
  items and the copy). Copies far apart say the ranking is not repeatable;
  copies together do not say it is.
- **Yes/no rates rest on few trials.** With four signals the hit rate
  moves in steps of 0.25. No measure that separates sensitivity from a
  habit of saying yes is computed; compare `hit_rate` with
  `false_alarm_rate`.
- **Loudness matching is by one ruler, without the switch.** Two sounds
  matched on a K-weighted reading can still differ in loudness to the ear.
  The gains are set on the sounds as they are; the Phone speaker switch
  then takes down everything below its 1000 Hz corner, by a different
  amount for each sound. Through `phone.biquads()` at 48 kHz, sounds
  matched within 0.001 LU read 0.78 LU apart when they differ in spectrum
  (a take, the same take low-passed at 3.4 kHz, a higher voice), more
  than the 0.5 LU tolerance, and 0.20 LU apart when they are five takes
  of one voice (0.79 and 0.21 LU at 44.1 kHz); each read 6.0 to 6.8 LU
  lower than without it, so the switch's +4.1 dB does not hold the level
  (measured: `test_the_phone_switch_moves_the_match`). A row of `join`
  with `phone` true was heard through the switch: the gain and the
  readings beside it describe the sound before the switch.

### Limits of the tool

- The tests run the page's script under node, its second half against a
  stand-in document and audio context, and never open a browser. Decoding
  of the embedded sounds, the filter nodes, the download and touch
  behaviour are checked by hand only: in headless Chrome 158 from a
  `file://` address the three modes ran, every embedded WAV decoded, with
  the switch off the rendered output equalled the decoded sound, with it
  on the response was the one tabled under The page, a button
  tapped three times with its decode held back 250 ms started one sound,
  the focus stayed on a button pressed from the keyboard, and a reload
  with unsaved answers raised the browser's leave prompt; headless Firefox
  157 drew the page (unpinned). No phone browser has run the page.
- The page is blind to a listener using it, not to someone who inspects
  it: the two copies of one sound are the same bytes, and in `abx` X is
  one of two ids. It is blind once per manifest and seed: the same two
  deal the same sitting.
- The page keeps nothing between loads. A reload loses the answers given;
  the leave prompt is the browser's to show, and it is not shown for a tab
  the browser discards in the background. The page asks the browser not
  to reload on a pull down (`overscroll-behavior`); no phone browser has
  run it (unpinned).
- With the Phone speaker switch on, the output is not peak-checked: the
  filters and the +4.1 dB can exceed full scale on a sound that was
  matched close to the ceiling.
- The switch's filters run at the rate of the listener's audio output,
  whatever it is. Its constants are fitted at 44.1 and 48 kHz and the
  browser's response was read at those two rates; at 96 kHz the worst
  band is 6.4 dB from the `typical` curve (see `BIQUADS` under A phone's
  own speaker), and the page does not ask for a rate.
- The page holds its media as base64, four thirds of their size (closed
  form), and decodes a sound on its first play.
- The text check knows paths, extensions, hashes and the names of pool
  files. A name typed into a question in any other form is not detected,
  and neither is a path written straight after a letter or a digit
  (`takes/raw/one` reads as `yes/no` does). A pool file named with an
  ordinary word (`take.wav`) causes a question that uses that word to be
  refused, and so does a slash after a sign (`+/-`).
- The command line answers input of the wrong shape (a manifest, a key, a
  verdict file or readings) with one line and exit status 1. A defect in
  the tool itself would still print a Python traceback, which names the
  tool's own directory.

## Theory

### Loudness

**K-weighting.** BS.1770 measures loudness as a mean square taken after two
second-order filters: a high shelf that lifts the band above about 1.7 kHz by
4 dB, modelling the acoustic effect of the head, and a high-pass at 38 Hz
(literature: ITU-R BS.1770-4, Annex 1). The standard prints coefficients for
48 kHz only. `k_sos` rebuilds both filters for any rate by a bilinear
transform of the analogue prototypes behind that table; at 48 kHz the result
matches the table to 8.9e-16 (measured: `test_k_table_comes_back_at_48k`).
The printed high-pass numerator `(1, -2, 1)` has a passband gain slightly
above unity at 48 kHz. Implementations that keep those three numbers at every
rate (libebur128, and ffmpeg's `ebur128` after it) move the passband with
the rate. Here the numerator is scaled so the passband gain equals the
48 kHz table's at every rate. The six constants of the two prototypes and
the expressions that turn them into coefficients are transcribed from
libebur128's filter initialisation, whose licence notice is under
Acknowledgements; the scaling of the numerator is this wing's own. The
largest departure from the 48 kHz response between 20 Hz and the lower of
20 kHz and 0.45 of the rate is then:

| Rate | This design | Literal numerator |
| --- | --- | --- |
| 96 kHz | 0.0062 dB | 0.0278 dB |
| 44.1 kHz | 0.0015 dB | 0.0053 dB |
| 32 kHz | 0.0103 dB | 0.0319 dB |
| 24 kHz | 0.0248 dB | 0.0679 dB |
| 22.05 kHz | 0.0309 dB | 0.0817 dB |
| 16 kHz | 0.0659 dB | 0.1522 dB |

(measured: `e100_loudness_oracle`, which prints both columns;
`test_k_curve_holds_across_rates` prints the first and the 24 kHz entry of
the second). The remaining departure is the bilinear transform bending the
shelf, and it grows as the rate falls. Below 22.05 kHz the wing therefore
oversamples the clip by the smallest whole factor that reaches 48 kHz (to
48 kHz from 8 and 16 kHz, to 55.125 kHz from 11.025 kHz) and uses the filter
for that rate, which is the standard's own table at 48 kHz and within
0.002 dB of it at 55.125 kHz (unpinned). The interpolator is the true-peak
one, with its -6 dB point at the clip's Nyquist frequency, so the clip's
whole band is counted: against its exact band-limited copy, white noise that
fills the band reads -0.046 to -0.056 LU. `resample`, whose transition band
lies under Nyquist, would read it -0.343 to -0.424 LU (measured:
`test_low_rates_count_their_whole_band`; on its own clips
`e100_loudness_oracle` prints -0.046 to -0.055 and -0.344 to -0.424).
On band-limited clips from 22.05 to 32 kHz the readings stay within 0.006 LU
of the same clip resampled to 48 kHz, where ffmpeg's stay within 0.053 LU
(measured: `e100_loudness_oracle`).

The offset of -0.691 dB in the loudness formula cancels the K-curve's gain at
997 Hz, so a 997 Hz sine reads its mean-square level: -3.01 dB under its peak
(literature: ITU-R BS.1770-4). The curve's gain is -1.135 dB at 100 Hz and
+4.042 dB at 10 kHz relative to each tone's own level; relative to a 997 Hz
tone of equal amplitude the readings are -1.826 and +3.351 LU (measured:
`test_tones_follow_the_k_curve`).

**Gating.** K-weighted power is averaged over 400 ms blocks that overlap by
75 %. Blocks at or under -70 LUFS are dropped; the mean of the rest sets a
relative gate 10 LU below it; blocks at or under that gate are dropped; the
loudness is the mean of what remains (literature: ITU-R BS.1770-4; EBU R 128;
EBU Tech 3341). The gates keep pauses from lowering the reading of a
programme. In a case with 20 s at -75, 4 s at -36 and 2 s at -20 LUFS the
reading is -20.323 with a relative gate at -34.87 (measured:
`test_absolute_gate_sets_the_relative_one`).

**Why integrated loudness misreads short sounds.** The measure is built on
400 ms blocks, so it has no value for a sound shorter than one block, and
for a sound not much longer the blocks contain the sound together with the
silence around it. Measured on a 1 kHz burst at a fixed level (peak -20 dBFS,
steady reading -19.99 LUFS), alone and with 0.5 s of silence before and 1.5 s
after (measured: `e100_loudness_oracle`):

| Length | `integrated`, alone | `integrated`, in silence | `momentary_max` | `short_loud` | `event_energy` |
| --- | --- | --- | --- | --- | --- |
| 10 ms | none | -36.59 | -36.59 | -31.70 | -40.57 |
| 30 ms | none | -31.43 | -31.43 | -26.87 | -35.41 |
| 100 ms | none | -26.07 | -26.07 | -22.62 | -30.05 |
| 200 ms | none | -24.00 | -23.03 | -20.98 | -27.01 |
| 400 ms | -20.01 | -22.44 | -20.01 | -20.17 | -23.99 |
| 800 ms | -20.00 | -21.38 | -19.99 | -20.00 | -20.97 |
| 2 s | -19.99 | -20.60 | -19.99 | -19.99 | -16.99 |

The level of the burst never changes, yet the integrated reading in silence
is 14.2 LU lower at 10 ms than at 400 ms, and still 0.61 LU under the level
at 2 s, because the blocks that straddle the ends of the sound pass the
relative gate and count. The reading also depends on where the sound sits
relative to the block grid: a 30 ms click moved through silence in 12.5 ms
steps reads between -16.05 and -15.08 LUFS, a spread of 0.969 LU, while
`short_loud` and `event_energy` do not move (measured:
`e100_loudness_oracle`; `test_integrated_misleads_on_a_short_sound`). For a
0.3 s clip ffmpeg prints -70.0, its floor value; `integrated` returns `NaN`.

Two rulers cover short sounds. `short_loud` smooths K-weighted power with a
one-pole filter of time constant 125 ms, the "fast" time weighting of a
sound level meter (literature: IEC 61672-1), and takes the maximum: it
reaches the level of a steady sound within 1 dB after 200 ms and is
independent of position. `event_energy` is the K-weighted counterpart of a
sound exposure level, the total energy referred to one second (literature:
ISO 1996-1). The loudness of a sound much shorter than the ear's integration
time follows its energy rather than its level (literature: Zwislocki 1969,
"Temporal summation of loudness: an analysis", J. Acoust. Soc. Am. 46).
Bursts of 10, 30 and 100 ms with equal energy have levels 10 dB apart and
read within 0.013 dB of each other on `event_energy` (measured:
`test_event_energy_ranks_short_events_by_energy`). `momentary_max` slides
its 400 ms block in 10 ms steps because on a meter's 100 ms grid the reading
of a 400 ms burst depends on its position by 0.574 dB, against 0.048 dB at
10 ms (measured: `e100_loudness_oracle`).

**Short lines.** A bark or a line of a second or two is longer than those
two rulers are for and shorter than `integrated` is for: its integrated
reading averages the line's own pauses and leading silence with the sound.
`active_loud` removes the silence instead of gating blocks. It marks a
sample as sound when the 10 ms of K-weighted power centred on it is within
30 dB of the loudest such stretch, and averages the power of the marked
samples. The threshold is relative to the clip, so the reading follows a
gain exactly and has no absolute gate. The clip is read as it sits inside
silence: 0.1 s and a frame of silence are appended before filtering, and
below 22.05 kHz, where the clip is oversampled, 64 samples of silence are
put in front, the reach of the interpolator ahead of a clip that starts
mid-sound. `short_loud` and `event_energy` are read the same way. Lines
are still not levelled one by one, because any per-line reading follows
what is loudest in that line and levelling by it removes the differences a
performance put there.
`session_loud` joins the marked samples of all the lines of a set and
applies the block gating of BS.1770 to the join, its -70 LUFS gate
included, and `session_gain` moves the whole set by one gain (measured:
`test_session_gain_is_one_gain`).

**True peak and inter-sample peaks.** Samples describe a band-limited
waveform whose maximum can fall between two samples. A sine at a quarter of
the rate sampled at 45°, 135°, ... has four equal samples per cycle at 0.707
of its amplitude: its sample peak is 3.01 dB under its true peak. A
converter, a resampler or a lossy codec reconstructs the waveform, so
headroom has to be judged on the true peak (literature: ITU-R BS.1770-4,
Annex 2). `true_peak_db` oversamples to at least 192 kHz through a polyphase
Kaiser-windowed sinc (64 input samples a side, beta 10) whose -6 dB point is
at the input's Nyquist frequency, so the interpolated waveform passes through
the original samples and the reading is never below the sample peak. The
factor is even, so the midpoint between two samples is on the grid; with a
factor of 5 the 45° sine reads 0.11 dB low (measured:
`test_true_peak_of_fs4_at_45_degrees`). A reading can only miss a peak that
falls between two oversampled points; for a tone at frequency `f` oversampled
to rate `R` the largest miss is `-20 log10(cos(pi f / R))`, which at four
times the rate is 0.17 dB at a quarter of the rate and 0.69 dB at Nyquist
(closed form). A hard clip at -1 dBFS leaves a true peak of +0.002 dBTP on
the quarter-rate tone, which is why the limiter works on the oversampled
waveform (measured: `test_limiter_never_passes_the_ceiling`).

`limit` computes, for each sample, the gain that brings the oversampled peak
near it to the ceiling; takes the sliding minimum of that gain over the
look-ahead plus the hold; and smooths the result with a Hann moving average
as long as the look-ahead. Every minimum entering the average at a sample was
taken over a window containing that sample, so each is at most the gain the
sample needs and so is their weighted mean: the gain cannot overshoot
(measured: `test_limiter_gain_cannot_overshoot`, against a loop written from
that description). A slowly varying gain multiplied by a signal is not
exactly a scaled copy of its waveform, so the true peak is measured again
and the round repeated; each round aims 0.0001 dB under the ceiling. With
the default look-ahead and hold the controls settle in at most three
measurements, and with a 1 ms look-ahead and no hold in four; the bound is
six. The shorter the look-ahead, the faster the gain moves and the more the
product departs from a scaled copy, which is why a look-ahead under 1 ms is
taken as 1 ms (measured:
`test_limiter_settles_without_touching_the_quiet_part`).

`normalize(limit=True)` applies one gain and then the limiter, measures, and
raises the gain by the miss divided by the share of the last raise that came
through the limiter. It stops when the reading is within 0.05 dB of the
target, when a raise buys less than 0.05 dB or less than a quarter of
itself, at 3 dB over the plain gain, at 12 dB of limiting, or after six
rounds. Past 12 dB the limiter is flattening the sound, not catching peaks:
on the speech-like control the thirteenth decibel of gain returns 0.10 dB of
loudness and on pink noise nothing (unpinned), and either way the floor
rises by the whole decibel (measured:
`test_normalize_makes_up_what_the_limiter_took`,
`test_normalize_bounds_the_gain_it_gives`).

**Mono and dual mono.** BS.1770 sums the weighted power of the channels. A
one-channel file measured as one channel therefore reads 3.01 LU below the
same samples played from two speakers, which is how a stereo device plays a
mono asset. `mono_as="dual"` (the default) gives the second reading,
`"single"` the first. A 997 Hz sine peaking at -23 dBFS reads -26.01 as
`"single"` and -23.00 as `"dual"` or as two identical channels (measured:
`test_sine_997_reads_its_level`). File-based meters such as ffmpeg's read a
mono file as one channel; compare with `mono_as="single"`. Use one convention
for all assets that will be compared.

**Small speakers.** K-weighting removes little at low frequencies: 1.13 dB
at 100 Hz. A phone or laptop speaker reproduces almost nothing there. Two
sounds with equal LUFS can therefore differ widely in loudness on such a
speaker when one of them has its energy at low frequencies. A speech-like
signal and a copy low-passed at 300 Hz, both normalised to -23 LUFS, read
8.74 dB apart on the `phone_line` profile (measured:
`test_lufs_equal_is_not_phone_equal`). The profiles put a model of the
speaker's high-pass in front of a ruler, and `small_speaker_loss_db` reports
what the speaker removes: a tone an octave under the `laptop_220` corner
loses 24.1 dB, and a 90 Hz thump loses 28.25 dB on `phone_knock` (measured:
`test_laptop_220_profile`, `test_phone_knock_profile`).

### Resampling

**The Kaiser design.** `resample` converts by the exact rational ratio
`to_sr / sr` reduced to lowest terms `up / down` (44.1 → 48 kHz is 160/147):
conceptually, insert `up - 1` zeros between samples, low-pass, and keep every
`down`-th sample; a polyphase implementation computes only the samples that
are kept (literature: Crochiere and Rabiner 1983, *Multirate Digital Signal
Processing*). The low-pass must remove both the images created by the zeros
and anything that would alias, so its stopband has to start at the lower of
the two Nyquist frequencies. The filter is a sinc with its -6 dB point at
0.94 of the lower Nyquist under a Kaiser window with beta 14, 112 periods of
the lower rate on each side (`2 * 112 * max(up, down) + 1` taps; 35 841 for
160/147). Kaiser's formulas give the stopband attenuation `A` from
`beta = 0.1102 (A - 8.7)`, which is 135.7 dB for beta 14, and the transition
width from `N - 1 = (A - 7.95) / (2.285 dw)`, which for this length is 0.079
of the lower Nyquist, centred on the cutoff: from 0.90 to 0.98 (literature:
Kaiser 1974, "Nonrecursive digital filter design using the I0-sinh window
function", Proc. IEEE ISCAS; closed form). The filter is symmetric, so the
conversion has zero phase: an event stays at the same time.

**The measured response.** For ratios 160/147, 1/2 and 3/1 the response
deviates by at most 1.52e-6 dB up to 0.45 of the lower rate and is at or below
-138.2 dB from the lower Nyquist up (measured:
`test_resample_filter_meets_spec`). The length matters: with the same window
and cutoff, 32 periods a side is more than 1 dB down at 0.45 of the lower
rate (asserted by the same test).

**Aliasing.** The negative control is scipy's default filter for
`resample_poly` (Kaiser beta 5, 10 periods a side, -6 dB at the lower
Nyquist itself). It fails both limits of the specification (same test).
Converting 48 → 44.1 → 48 kHz and subtracting the original leaves -53.8 dB
under 18 kHz with that filter and -147.3 dB with this one (measured:
`test_resample_round_trip_null`). A 13 kHz tone taken from 48 to 24 kHz lies
above the new Nyquist of 12 kHz and folds to 11 kHz: the default filter
leaves it at -18.5 dB relative to the tone, this one at -160.2 dB (measured:
`test_resample_rejects_the_fold`).

The price of a stopband that starts at Nyquist is the transition band under
it: content between 0.90 and 1.00 of the lower Nyquist is attenuated. A
signal passed through a lower rate and back reads 0.943 of that rate's
Nyquist on `bandwidth_hz` (measured:
`test_band_limit_parts_a_24k_chain_from_a_32k_one`), and full-band noise
resampled to 48 kHz reads 0.077 to 0.102 LU lower than at its own rate
(measured: `e100_loudness_oracle`).

**The windowed-sinc warp.** `warp` moves a read head through the input at a
speed that may change from sample to sample; the head's position is the
running sum of the speed. Each output sample is the band-limited
interpolation of the input at the head's fractional position: a sum over
neighbouring input samples weighted by a Kaiser-windowed sinc (beta 9)
spanning 32 zero crossings, read from a table of 2048 entries per zero
crossing with linear interpolation between entries (literature: Smith and
Gosset 1984, "A flexible sampling-rate conversion method", Proc. IEEE
ICASSP). Above unity speed the pitch rises and content would pass the Nyquist
frequency, so the sinc is widened by the speed, which lowers its cutoff to
the new limit and raises the number of input samples per output to 32 times
the speed. The weights are normalised to unit gain at 0 Hz. At speed 1.0 the
head lands on the samples, every weight but one is zero, and the input is
returned. A 14.4 kHz tone at speed 2 would fold to 19.2 kHz: the widened sinc
leaves -102.9 dB where a linear-interpolating read head leaves 0.0 dB. A
12 kHz tone at half speed leaves an image at -104.3 dB against -15.3 dB
(measured: `test_warp_does_not_fold_or_image`). A glide from speed 1 to 2
reads 1250, 1500 and 1750 Hz at a quarter, half and three quarters of the
output within 0.5 %, and a ±2 % modulation at 5 Hz moves a 1 kHz tone to
1020 and 980 Hz (measured: `test_warp_follows_a_curve`).

### Encoder delay

Transform codecs process overlapping frames, and their filter banks delay
the signal. An mp3 encoder writes whole frames of 1152 samples (literature:
ISO/IEC 11172-3), so a decoded file starts with the combined delay of
encoder and decoder and ends with padding to a frame boundary; for
libmp3lame decoded by ffmpeg that delay is measured below at 1105 samples.
The encoder records the delay and the padding in the `Info`/`Xing` header
frame so that a decoder can remove both, but the muxer can only write that
header by seeking back to the start of the file after encoding. `encode`
therefore writes through a temporary file. Measured on 1.5 s at 44.1 kHz:
the file made that way decodes with ffmpeg to exactly the source length with
a delay of 0.0 s, while the same encoding sent through a pipe decodes 1105
samples late and 1818 samples longer than the source (measured:
`test_mp3_header_carries_the_delay`). Ogg Vorbis carries sample positions in
its page headers and decodes at 0.0 s delay (measured:
`test_encode_mp3_and_vorbis`). A raw AAC (ADTS) stream has no such header:
its decode is 1024 samples late and 1434 samples longer than the input,
which `phone_channel` finds by cross-correlation and removes (measured:
`test_phone_channel_codec_round_trip`).

Consequently the duration of an encoded asset cannot be taken from the
encoded file: it depends on whether the decoder honours the header. `encode`
returns `secs`, the duration of the source, as the length a player should be
told, and `delay_s`, the delay measured by decoding its own output with
ffmpeg. A player that ignores the header plays the mp3 about 1105 samples
late and long by the padding.

## Known limits

Files

- `guard_out` covers every work tree of the loam repository it runs from.
  Other repositories are not recognised. Where the copy in use is a
  submodule or a worktree of a bare repository, only its own tree is
  guarded. Its comparison of directories by device and inode is tested
  with a tree reached under a second name, not on a volume that ignores
  letter case; on such a volume `Render/` is refused although it is the
  directory git ignores.
- `read` tells a playlist from a sound file by the name ffmpeg gives the
  container (`hls`, `concat`, `dash`, `imf`, `sdp`, `rtsp` and their
  aliases). A container outside that list that refers to other files is
  not recognised. ffmpeg has opened the first file a playlist names by the
  time it reports the container; nothing of that file is returned.
- `encode` moves an mp3 bitrate to the nearest the format states (the lower
  of two equally near) and takes a Vorbis bitrate as libvorbis's target; the
  span libvorbis accepts depends on rate and channel count and is not
  tabulated here, so an explicit `kbit` outside it raises after ffmpeg has
  been run.
- `encode`'s `delay_s` and `peak_db` describe ffmpeg's decoder; another
  decoder may return other peaks. `encode` reports `peak_db` and does not
  act on it: a file that decodes over full scale is written all the same.
  Encoded files name their encoder (see Privacy).
- `phone_channel` models a phone as a recorder (its microphone band and its
  codec). It says nothing about how a sound plays on a phone's speaker.
- The ffmpeg read path returns float32 precision: exact for 16 and 24-bit
  sources, not for a 32-bit integer source in a non-WAV container. It names
  the source file on ffmpeg's command line, where other users of the same
  machine can see it while the read runs.
- `read` returns any channel count; `write` and `encode` take mono or stereo
  only, so a multichannel file cannot be written back without choosing
  channels, and `level` cannot process one.
- A big-endian (`RIFX`) file is read only as PCM or float; one holding a
  codec raises instead of being handed to ffmpeg.
- A WAV `data` chunk declared with size 0 and followed by bytes that do not
  form a chain of chunks is read to the end of the file (the convention for
  streamed files).
- Without `ffprobe`, rate and channel count come from ffmpeg's banner and a
  table of layout names; an unlisted layout raises `MissingBackend`.
- `to_mono(x, "mid")` equals `"mean"` for two channels; it differs only when
  more channels follow.
- `resample` refuses a ratio whose reduced form has a term above 16 384,
  because the filter grows with the larger term (48 000 → 44 101 would need
  10.8 million taps). Every pair of standard rates passes.
- `warp` is effect grade (see its register) and gathers a block of taps in
  memory per 16 384 output samples.
- A write replaces its target by a rename, so the target's own hard links
  and permissions are not carried over; a target that is not a regular file
  (a pipe, a device) is written in place.

Loudness

- The default `mono_as="dual"` is 3.01 LU above the reading a file-based
  meter prints for a mono file.
- Below 22.05 kHz the K-weighted rulers measure an oversampled copy. White
  noise that fills the band reads up to 0.056 LU under its exact
  band-limited copy (measured: `test_low_rates_count_their_whole_band`).
  ffmpeg, which designs its filter at the clip's own rate with the 48 kHz
  numerator, reads white noise 0.150 LU higher than loam at 16 kHz and
  0.368 LU higher at 8 kHz, and band-limited clips at 16 kHz within
  0.095 LU (measured: `e100_loudness_oracle`).
- The small-speaker profiles are models. `phone_line`'s ear filter is first
  order and its filters run once, forwards; a level set with one `ear` entry
  is comparable only with levels set with the same entry. The `limit_db`
  values are stated thresholds, not measurements made in this repository.
- `true_peak_db` depends on its reconstruction filter for energy within a few
  percent of Nyquist; it does not use `resample`, whose transition band lies
  under Nyquist.
- `limit` holds its ceiling on a meter four times oversampled (at 48 kHz); a
  finer meter can read up to half a decibel more on material with energy
  near Nyquist (see its register). It oversamples the whole clip once per
  round; outputs read 0.0001 dB under the ceiling. Its two parameters are
  not interchangeable: the sliding minimum spans the look-ahead plus the
  hold, the moving average only the look-ahead. If its rounds do not settle
  it trims the whole clip, which no control here needs. The ceiling holds
  on the float samples; a 16-bit file of them can read 0.0003 dB over (see
  its register).
- `normalize(mode="integrated")` corrects its gain for blocks that cross the
  -70 LUFS gate, in at most six rounds and to within 0.05 dB. The reading it
  lands on is the gated one: the pauses that came over the gate are part of
  it. A target under -70 LUFS cannot be reached in that mode.
- `normalize(limit=True)` does not reach a target far beyond the peak: pink
  noise asked for -8 LUFS under -1 dBTP ends 0.254 LU short, and the report
  says so. Its bounds (3 dB of make-up, 12 dB of limiting) are set on
  synthetic speech-like and pink signals.
- More than two channels have no loudness reading.
- `active_loud` depends on its threshold and its frame, most on decaying
  sounds (about 2 dB between 30 and 50 dB), and reads a sound shorter than
  about 50 ms low by 0.8 dB or more (see its register). Two readings are
  comparable when both were taken at the same `rel_db` and `frame_s`.
- `session_loud` depends on the order of the clips, by 0.42 LU for ten
  lines up to 7 dB apart. `session_gain` does not correct its gain for
  blocks that cross the -70 LUFS gate as `normalize` does; `achieved` and
  `shortfall` state the miss. A set whose every block lies under that gate
  has no reading, though each of its clips has one on `active_loud`:
  `session_loud` returns `-inf` and `session_gain` raises. Both take one
  rate for the whole set and cannot detect a clip passed at another.
- `session_gain`'s `offset` is a difference of two `active_loud` readings
  and carries that ruler's register: the threshold decides how much of a
  line's quiet tail is averaged into its reading.
- `short_loud` and `event_energy` differ by 8.19 to 9.02 dB on clicks of 1
  to 50 ms, so two clicks of different length less than 0.82 dB apart in
  energy can come out in either order depending on the ruler.
- `integrated` and `momentary_max` read a clip as it stands in the array.
  `short_loud`, `event_energy`, `active_loud` and the two set functions
  append silence for the filters' ring and, below 22.05 kHz, put silence
  before the clip for the interpolator's.
- The assignment of rulers to materials, its 50 ms boundary between
  `event_energy` and `short_loud`, and the 30 dB threshold are conventions
  set on synthetic signals; none has been checked by listening.
- The profiles of `PROFILES` model playback through a small speaker and
  `files.phone_channel` models capture by a phone.
- `loam.mic.phone` is a magnitude curve at one level; what it leaves out is
  listed under Not modelled in its section, and its measuring tool has been
  run on simulated recordings only.

Rulers

- `clipped_runs` finds plateaus only while they are flat and at the
  channel's extremes (see its register). It counts falls in quantisation
  steps and needs a swing of at least 126 steps. For samples that passed
  through a gain and float32 the step is estimated; a hard-clipped test tone
  whose period is a whole number of samples can then read too few runs or
  none. A run of three dithered samples is left out about once in 43 as a
  slope (see its entry). Its calibration and its zero-false-positive checks
  use synthetic sines, sawtooth waves, decays and low-passed noise only.
- `bandwidth_hz` and `highpass_corner_hz` read where content ends, not a
  filter's corner, and refer every reading to the single loudest
  third-octave: one narrow component as loud as the rest of the sound
  together (heavy mains hum beside speech) lowers the upper reading (see
  their register). A lone tone is only recognised as a spur when it stands
  an octave and a half clear of everything else. `drop_db=35` was set on
  synthetic tilted noise, and the -60 dBFS floor limit is a conventional
  value; neither has been checked against recorded speech.
- `noise_floor_db` is an upper bound for a sound without pauses, and a
  rumble under the floor reads a few decibels under its level. A sound that
  swings one way only and fills most of the clip (a rectified or
  DC-coupled signal, not a microphone's) is read in place of the pauses
  (see its register). `flags` says
  nothing about a floor within 20 dB of the loudest 125 ms, so a take whose
  room really is that close to its speech is not warned about.
- `dc_offset` counts content below about 2 / duration Hz as offset. The
  limit `flags` applies allows for white noise of the clip's level and
  length; a recording holds less near 0 Hz than white noise does.
- `card()["centroid_hz"]` is weighted by one Hann window over the whole
  clip.
- The `lossy` warning comes from the container only.
- The peak warning uses true peak (dBTP), not sample peak, and allows
  0.01 dB over the limit for the rounding of a PCM file.

Shared code

- `loam.write_wav` validates shape and finiteness only. Samples beyond full
  scale still wrap in its 16-bit conversion; rule 3 of the contract is
  enforced by `loam.mic.files.write`, not by `loam.write_wav`.
- `stft` holds every frame in memory. Its `"hann"` window is the periodic
  form, while `freeze`, `stretch` and `cross_synth` keep the symmetric
  `np.hanning`. The identity holds for any hop that leaves every sample
  covered by the window, not only for constant-overlap-add hops.
- `loam.ruler.centroid_hz` takes the rate as a keyword, `sr`, and assumes
  loam's own 44.1 kHz without it.
- The tests for `loam.spectral` and `loam.write_wav` are in
  `tools/test_mic_spectral.py`.

Running the checks

- `experiments/e100_loudness_oracle.py` and the command-line tests set
  `OPENBLAS_NUM_THREADS=1`; set it for other scripts on a machine that is
  busy with other work.
- Floating-point results compared across processes are compared to nine
  digits, because a BLAS sum differs in the last bits with the thread count.

## Verification

    python3 -m pytest -q tools/test_mic_*.py
    uv run --no-project --with numpy --with scipy --with pytest \
        python -m pytest -q -rs tools/test_mic_*.py
    ruff check --select E,F,I,W,B,UP,NPY loam/mic tools/test_mic_*.py \
        tools/audition.py tools/mic_phone_measure.py
    python3 dev_smoke.py; echo "exit $?"
    python3 experiments/e100_loudness_oracle.py

The second line runs the same tests in a clean environment that holds
numpy, scipy and pytest and nothing else: no module under `loam/mic/` and
no test imports anything more. Each test file also
runs as a script (`python3 tools/test_mic_loud.py`), prints the measured
values it reports, and ends with a count of tests passed, skipped and
failed. `dev_smoke.py` must not be piped: its exit status is the result.
`e100_loudness_oracle.py` compares `loam.mic.loud` with ffmpeg's `ebur128`
over seven rates and seven synthetic materials, and with exact band-limited
copies of white noise at 8, 11.025 and 16 kHz. When the `pyebur128` package
can be imported it adds a third meter, libebur128 through its Python
binding, and two checks; without the package it prints a note and leaves
the column out. The package is not a dependency of loam and is supplied for
the one run:

    uv run --no-project --with numpy --with scipy --with pyebur128 \
        python experiments/e100_loudness_oracle.py

With pyebur128 0.1.1 (libebur128 1.2.6), `integrated` is within 0.004 LU of
libebur128 at 44.1 and 48 kHz and within 0.051 LU from 22.05 kHz up, ffmpeg
and libebur128 are within 0.007 LU of each other over the 49 clips, and the
true-peak readings differ by up to 0.21 dB (pink noise at 16 kHz; libebur128
oversamples four times under 96 kHz) (measured: `e100_loudness_oracle`).
The experiment writes its readings to `render/e100/readings.json`, or to
`<outdir>/e100/readings.json` when an output directory is given as its
argument; that directory must pass the path guard.

The figures on this page were measured on one build: Python 3.12.3, numpy
2.4.6 and scipy 1.18.0 on x86-64 Linux, and ffmpeg 6.1.1 as packaged by
Ubuntu 24.04 (6.1.1-3ubuntu5), with libmp3lame, libvorbis and ffmpeg's
native AAC encoder. The figures that depend on the ffmpeg build are the
encoder strings under Privacy, the correlations 0.9941 and 0.9909 of the mp3
and Vorbis round trips, the 1105 and 1818 samples of a piped mp3, the 1024
and 1434 samples of a raw AAC decode, the decoded peaks of `encode`
(+0.12, +0.58 and +0.49 dBTP for the limited noise, -1.44 and -0.82 for the
tone), and the agreement with `ebur128`
(0.007 and 0.047 LU, 0.11 dB of true peak). Other builds may print other
numbers while the tests' brackets (a correlation above 0.9, a decode more
than 500 samples late, a limited master decoding more than 0.5 dB over its
ceiling and a tone not, agreement within 0.1 LU) still hold.

## Acknowledgements

The phone-speaker tables (`loud.PHONE_CURVES`, `phone.CURVES`) are medians,
quartiles and a two-phone mean computed from the pink-noise third-octave
spectra that Notebookcheck (notebookcheck.net) publishes with its phone
reviews, measured by its stated method: a calibrated measurement microphone
15 cm from the device, pink noise, highest volume setting. Each phone was
first referred to its own mean from 1 to 4 kHz. The statistics, the slopes
outside the table and every figure derived from them are this library's;
the measurements are theirs.

The six constants of the K-weighting prototypes (`K_SHELF` and `K_HP` in
`loam/mic/loud.py`) and the expressions that turn them into biquad
coefficients (`_k_design`) are transcribed from the filter initialisation
of libebur128 (`ebur128_init_filter` in `ebur128/ebur128.c`). ITU-R BS.1770
prints the 48 kHz coefficients only; the constants are not the standard's.
libebur128 is distributed under the MIT licence:

    Copyright (c) 2011 Jan Kokemüller

    Permission is hereby granted, free of charge, to any person obtaining a
    copy of this software and associated documentation files (the
    "Software"), to deal in the Software without restriction, including
    without limitation the rights to use, copy, modify, merge, publish,
    distribute, sublicense, and/or sell copies of the Software, and to
    permit persons to whom the Software is furnished to do so, subject to
    the following conditions:

    The above copyright notice and this permission notice shall be included
    in all copies or substantial portions of the Software.

    THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS
    OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF
    MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT.
    IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY
    CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT,
    TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE
    SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.
