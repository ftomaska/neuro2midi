# neuro2midi

Turn suite2p calcium imaging into an Ableton project, then lay the result back
over the imaging video.

A companion to [roi-blink-overlay](https://github.com/ftomaska/roi-blink-overlay):
the same `ops.npy` / `stat.npy` / `iscell.npy` / `spks.npy` that drive the
blinking ROI movie are read here, mapped onto drums, chords and melody,
and written out as a Standard MIDI File. When the bounce comes back from
Ableton, the last panel muxes it onto the video.

```
suite2p ──▶ analyse ──▶ pick cells ──▶ .mid ──▶ Ableton ──▶ bounce ──▶ synced .mp4
```

![neuro2midi](gui_screenshot.png)

*Running on the synthetic test recording: drum cells orange, the chord group
blue, melodic cells shaded by pitch, with the piano roll previewing exactly
what will be exported.*

## Install

```bash
pip install -r requirements.txt
python -m neuro2midi
```

Put the `neuro2midi/` folder next to `roi_blink_overlay.py` (or anywhere on
your `PYTHONPATH`) and it will reuse that file's loaders directly — the same
`.mat` and object-array spike-time handling, so MCMC output that works in the
blink tool works here. If it is not importable, equivalent loaders built in
are used instead, so the tool also runs standalone.

ffmpeg is needed to render video and to mux the bounce onto it. Either install
it normally or rely on `imageio-ffmpeg`, which ships a binary.

## The quality gate

Before anything musical happens, cells are filtered by the **kurtosis** of
their dF/F trace — the standard sparseness measure, and the cheapest honest
proxy for whether a cell is worth listening to. A cell with clear, isolated
transients on a quiet baseline is strongly leptokurtic; a flat or
noise-dominated ROI is not. The threshold defaults to **10** and is a slider in
the GUI (`--min-kurtosis` on the CLI); **0 turns the gate off**.

This is the **raw (Pearson) kurtosis**, `m4/m2²`, where a Gaussian scores 3 —
the same convention MATLAB's `kurtosis()` uses, so a threshold you already
trust from another pipeline means the same thing here. Pass `--excess-kurtosis`
(or `kurtosis_excess=True`) for the scipy convention, which is 3 lower.

The gate runs *before* role assignment, so drums and chord groups only ever
form among cells that passed, and excluded cells stay out of the bulk
selection buttons too — "select all" will not resurrect them.

Every run logs the full distribution (min, p5, median, p95, max) whether or
not cells fail, because the right threshold is recording-dependent and that
spread is the only way to choose one. If nothing passes, the log suggests a
value near the median rather than leaving you guessing.

One interaction worth knowing: kurtosis rewards *sparseness*, so a cell that
fires very densely — including a metronomic one that would make an excellent
drum — scores low and can be gated out. If your drum candidates vanish when
you raise the threshold, that is why. Reassign by hand, or run the analysis
with the gate open and then raise it.

## Continuously-firing cells

A calcium transient takes the better part of a second to decay, so a cell
cannot genuinely produce events several times a second. When one appears to,
the event detector is triggering on noise — and after quantisation such a cell
lands on **every single grid step**, which is the wall of notes that swamps a
mix. In one real export, four melodic tracks were firing at 7–24 notes per
second with a median gap of exactly one sixteenth.

Cells above **max events/s** (default 2.0 — about as fast as a real transient
can repeat back to back) are dropped as artefacts before roles are assigned.
Set it to 0 to disable the check. Every run logs the rate distribution
(median, p90, p99, max) so the ceiling can be set from your own data, and if
more than half the cells trip it the log says plainly that the spks event
threshold is probably too low.

Drums have a floor as well as a ceiling: **min drum events/s** (0.04) keeps a
cell that fires four times in ten minutes from being handed the kick. A drum
should be *active* and repetitive — which is exactly what a cell hitting the
same note over and over looks like — without being one of the runaway cells.

## How cells become music

### Drums — cells with a rhythm

Cells are ranked by **spectral peak prominence**: the power spectrum of the
event train (Welch's method, so one lucky burst can't manufacture a peak),
with the tallest peak measured against the *median* power in the same band.
That ratio is scale-free, so it compares fairly across cells firing at wildly
different rates. Flat noise sits near 1×; a cell with real rhythm runs to 8×
and beyond.

This matters because real calcium activity is nowhere near metronomic. A cell
whose firing rate is genuinely modulated at 1 Hz can easily have an inter-event
interval CV so high that any regularity score reads ~0.1 — invisible — while
its spectrum shows an unmistakable 8× peak at exactly 1 Hz. Ranking on the
spectrum finds those cells; scoring on intervals does not. The older
interval-regularity method is still available as `interval` if you want it.

Because a repeating event puts equal power at *every* harmonic of its rate, the
tallest bin is often 2f or 3f. The lowest peak within half the height of the
tallest is taken as the fundamental, so a cell firing every 2 s is not reported
as a 0.4 s cycle.

That cycle is converted to a tempo and octave-folded into a musical window
(70–160 BPM by default), so a cell firing every 2 seconds and one every 0.5
seconds both read as 120 BPM. The folded tempi vote, weighted by prominence,
and the winner is proposed as the project tempo. The slowest-cycling drum cell
gets the kick, the fastest the hats, with snare and toms between.

If nothing clears the threshold, the top-ranked cells are offered anyway and
the log says they're weak — an empty drum list is never a useful answer. Turn
that off with `--no-suggest` if you'd rather have nothing.

### Chords — cells that fire together

Among the remaining cells, pairwise correlations are computed on the smoothed
activity and clustered greedily: the strongest remaining pair seeds a group,
then any cell whose *mean* correlation to the whole group clears the threshold
joins it. That keeps chords tight instead of letting one hub cell drag in
everything it brushes against.

Only the **3 tightest** groups survive, scored by mean intra-group
correlation. A recording will happily yield twenty-odd correlated groups, and
twenty-odd chord tracks is not something anyone can mix.

Each group fires as a chord built from its own members' pitches. Correlated
cells often sit at similar baseline F, which would collapse the chord to a
unison — so colliding voices are lifted to the next pitch the scale allows,
preserving the baseline-derived ordering.

### Melody — pitch from baseline fluorescence

Each cell's baseline is the **30th percentile** of its own F trace. Across
cells, the **10th to 90th percentile** of that baseline distribution is
stretched across **4 continuous octaves** centred on middle C; cells outside
that window clip to the extremes rather than running off the keyboard.
Optionally the result snaps to a scale — major, minor, harmonic minor, the
modes, major/minor pentatonic, blues, whole tone — or stays chromatic.

### Ensembles — what actually reaches the DAW

The melodic cells are then split into **2 ensembles**, each of which becomes
one instrument track. By default the split is by register — a low voice and a
high voice — which follows straight from the baseline-F mapping and gives two
clearly distinct parts; `correlation` groups cells that fire together instead,
and `space` splits by position in the field of view. A melodic cell that does
not make an ensemble simply does not play.

Runner-up voices are not thrown away. The next-best correlated groups and the
leftover melodic cells ride along as **alternate tracks** — `Chord alt 1`,
`Melody alt 2` — so you can audition them in Ableton and delete the ones you
don't want, rather than re-running the analysis to get them back. Two of each
by default; set the alternates to 0 for primaries only.

So a session arrives in Ableton as roughly six primary tracks — drums, three
chords, two melodies — plus a handful of spares, rather than one per cell.
All the counts are controls, and `max cells per ensemble` thins the members
of each.

Every one of these numbers is a control in the GUI. Nothing here is baked in.

## Timing

Two modes, switchable per export:

- **Quantised** snaps notes to a grid (1/4 down to 1/32, with triplets), with a
  *strength* control for partial quantisation and a *swing* control that pushes
  every second grid step toward a triplet feel.
- **Real time** follows the recording clock exactly, so the raw temporal
  structure of the activity survives intact.

### Max track length

**Max track length (min)** caps the length of the *result*: the MIDI export
and the video both stop there, so they always match and still need no offset.
0 means the whole recording.

It is deliberately expressed in output minutes rather than recording minutes,
because that is the number you actually care about — how long the piece is. At
2x speed, a 3-minute cap covers 6 minutes of recording. One control governs
both exports, so there is no way to end up with a 3-minute video against a
9-minute bounce.

### The playback-speed factor

This is the one setting that matters for sync. The blink-overlay tool renders
video at `fps × playback_speed` (default 2×). Set the same factor here and the
MIDI is compressed by the same amount, so music and movie run on one clock.

The alignment contract is:

> **MIDI beat 0 == recording time 0.**

Notes are written at their absolute position in the recording, divided by the
speed factor. A bounce that starts at bar 1 with no count-in lines up at offset
zero — no nudging required.

## Exporting to Ableton

Choose how tracks are split:

| mode | result |
|---|---|
| `grouped` | three tracks: Drums, Chords, Melody |
| `per_group` | Drums, one track per chord group, Melody *(default)* |
| `per_cell` | one track per cell — maximum freedom, one instrument each |

Drums always land on MIDI channel 10 so Ableton's Drum Rack maps them without
help. In Ableton: **File ▸ Import MIDI File**, set the project to the tempo the
export reports, and start at bar 1.

Notes that quantisation collapses onto the same pitch and tick are merged
rather than double-triggered, and any note still sounding when its own pitch
retriggers is clipped — so nothing arrives stuck or overlapping.

Every export writes a `.json` sidecar next to the `.mid` recording the tempo,
grid, speed factor, expected audio length and the full cell→note map. The sync
step reads it to check your bounce before muxing.

## Rendering the video

Panel 8 offers three looks, and **`both`** is the default: the ROI masks
glow as each cell fires *and* concentric wavefronts travel out from them, like
a pebble dropped in a pond. Bigger events make brighter waves that reach
further, each in its part's colour, so overlapping cells interfere the way real
ripples do. `blink` is the roi-blink-overlay look alone; `ripple` is the rings
alone.

The waves default to 65 px/s and **0.55 opacity** so they stay a background
texture — the blinking masks tell you which cell fired, the ripples carry the
motion without competing for attention. The ROI fills are washed pastel
(**mask pastel**, 0.45) for the same reason: a lit mask reads as a pale tint
of its part rather than a saturated block.

A **looping preview** sits under those sliders and animates one ripple
continuously, following speed, opacity, rings, spacing, fade and reach as you
move them. Tk's canvas has no alpha channel, so it fakes transparency by
pre-blending the stroke against the background it sits on — which is what the
renderer's screen-blend does against a dark field, so what you see tracks what
you get. Click it to pause.

Rings are drawn as **hairline vector strokes** by default — a triangular
anti-aliased kernel about a pixel wide, crisp at the crest and gone within a
pixel or two (`gaussian` gives the older soft glow instead). Their colour is
washed toward white by 0.3, which keeps the hue readable while leaving the
strokes pale; past about 0.5 the hue disappears entirely and everything turns
white, so the slider is worth nudging rather than pushing.

Wave speed, ring spacing, ring count, thickness, fade, wash, opacity and reach
are all controls. Internally each cell's neighbourhood is stored once in distance
order, so a frame only touches the thin annulus a wavefront actually occupies
rather than its whole bounding box — about four times faster than the obvious
implementation.

In every style, only the playing cells appear — with two further differences
from the original tool. Only cells that are actually
playing appear, each in the colour of the part it plays (orange drums, one hue
per chord group, melody on a green-to-blue ramp following pitch), with the
silent cells left as faint grey outlines for anatomical context. And the blinks
can be driven by the **exported notes** rather than the raw calcium events.

That second one is the whole game. Once you quantise, the notes no longer sit
where the calcium events were — in a typical export two thirds of them move.
A video blinking on raw events would visibly drift against the music within a
few bars. Driving both from the same note list keeps them locked: what pops on
screen is exactly what you hear. Switch to `events` when you want the video to
be true to the recording instead of to the music.

Frame rate is `fs × playback_speed`, the same factor the MIDI export uses, so
the video and the bounce come out the same length by construction. τ rise and
decay shape the blink envelope, brightness scales it, and the tail adds a
moment at the end for the last transient to fade rather than cutting hard.

### Previewing without rendering everything

**Render a short preview first** (on by default) renders a few seconds, opens
it, and asks before committing to the full render — so a look you don't like
costs seconds instead of minutes. The preview length is in seconds of *video*,
so it means the same thing whatever the playback speed.

Length itself is set once, in section 5 — see below.

Both the clip and the full bounce start at recording time zero, so no offset
is ever introduced — the clip is simply the head of the same timeline. The
sync step reads a sidecar written next to the .mp4, recognises the video as a
deliberate clip, and keeps the overlapping head of the audio rather than
complaining that the two lengths differ. So the normal loop is: limit the
render, bounce the *full* piece from Ableton once, and mux — you get the first
N minutes with the right music under it.

Tick **apply the limit to the MIDI export too** if you would rather keep the
Ableton project short as well; leave it off to keep the full arrangement and
let the mux do the clipping.

### Rendering faster

Cost scales with pixels and frames, so there are two direct levers:
**render scale** (0.5 renders a quarter of the pixels) and **frame step**
(2 draws every other frame and halves the output fps, keeping the same
duration). Together they are roughly 4x faster — measured 1.72s → 0.45s on
the test clip. The **encoder** preset trades compression for speed on top of
that. Drop to 0.5 / 2 while auditioning a look, then go back to 1.0 / 1 for
the final render.

The biggest win is often upstream: dropping continuously-firing cells removes
most of the wavefronts, and the ripple field is what the renderer spends its
time on.

Render, and the file is handed straight to the sync panel below.

## Syncing the bounce to video

Point panel 9 at the imaging video and the Ableton bounce.

**Check** compares the bounce against what the export predicted and warns if
the durations disagree — almost always a sign the Ableton project is at the
wrong tempo, or was exported from somewhere other than bar 1.

**Mux** writes the final MP4. The video stream is copied, not re-encoded, so it
is fast and lossless. Options: an offset in seconds (positive delays the audio,
negative trims its head), gain, a fade-out, whether the result follows the
video length / the audio length / whichever is shorter, and an optional
time-stretch that forces the bounce to the video's exact duration.

## Selecting cells

Click any cell on the mean image to select it; its baseline, event count,
detected period, folded tempo and assigned note appear on the right, with its
activity trace underneath. The four buttons above reassign its role.

For bulk work: **all / none / invert / reset**, plus **keep busiest N**, which
silences everything except the N cells with the most events. A real recording
with 300 cells will otherwise produce an unlistenable wall of notes — start
with 10–20 and add from there.

The piano roll under the image previews exactly what will be exported, and
updates as you change grid, swing, tempo or roles.

## Command line

The GUI is optional. Everything is scriptable:

```bash
# analyse, export MIDI, and render the matching blink video in one pass
python -m neuro2midi --cli /path/to/suite2p/plane0 -o session.mid \
    --scale "minor pentatonic" --root A --speed 2 --grid 1/16 \
    --render-video blink.mp4

# after bouncing from Ableton, lay the audio back over it
python -m neuro2midi --cli --mux --video blink.mp4 --audio bounce.wav \
    --midi session.mid -o synced.mp4
```

`--help` lists every parameter. Or use it as a library:

```python
from neuro2midi import s2p_io, analysis, midi_out

rec    = s2p_io.load_recording('/path/to/suite2p/plane0')
result = analysis.analyse(rec, scale='minor pentatonic', root='A')
notes  = analysis.build_notes(result)
midi_out.write_midi('out.mid', notes, bpm=result.bpm_suggested, speed=2.0)
```

## Inputs

| file | required | used for |
|---|---|---|
| `stat.npy` | yes | ROI pixel masks, for the canvas and click selection |
| `ops.npy` | recommended | frame rate and mean projection |
| `iscell.npy` | recommended | which ROIs to keep |
| `F.npy` | recommended | baseline fluorescence → pitch |
| `Fneu.npy` | optional | neuropil correction |
| `spks.npy` | optional | event times and velocities |
| MCMC spike times | optional | overrides `spks.npy` as the event source |

`.npy` object arrays, NaN-padded 2-D arrays and `.mat` files (v5, v7, v7.3) are
all accepted for spike times. With neither `spks.npy` nor an MCMC file, events
are thresholded from dF/F.

## Tests

```bash
python tests/test_pipeline.py                    # 172 checks
xvfb-run -a python tests/test_gui.py             # 56 checks, drives the real GUI
```

The suite builds a synthetic recording with known structure planted in it —
cells cycling at exactly 2.0 / 1.0 / 0.5 s, a correlated trio, a baseline
ladder, rate-modulated Poisson cells that are rhythmic but irregular, sparse
high-contrast cells and noise-only ROIs spanning the kurtosis range — and
verifies the analysis recovers all of it: that the tempo vote lands on 120 BPM,
that pitch spans exactly four octaves and stays in key, that the spectral
method finds the irregular rhythmic cells the interval method provably misses,
and that the MIDI we write is parsed identically by `mido`. The video tests
render real MP4s and check the blink timing lands back on the recording clock;
the A/V tests generate clips with ffmpeg and mux them.
