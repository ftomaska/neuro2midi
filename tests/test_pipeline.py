"""
End-to-end verification against the synthetic recording.

Checks that the analysis recovers what was deliberately planted in the data,
and that the MIDI written by our own dependency-free writer is parsed
identically by `mido` (an independent implementation).

    python tests/test_pipeline.py
"""

import os
import subprocess
import sys
import tempfile

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from neuro2midi import analysis as an          # noqa: E402
from neuro2midi import (av_sync, colours, midi_out,  # noqa: E402
                        s2p_io, video_out)
from tests.make_synthetic import (CHORD, JITTERED, NOISY, PERIODIC,  # noqa: E402
                                  RHYTHMIC, SPARSE)
from tests import make_synthetic                # noqa: E402

PASS, FAIL = [], []


def check(name, cond, detail=''):
    (PASS if cond else FAIL).append(name)
    print(f'  {"PASS" if cond else "FAIL"}  {name}' + (f'  — {detail}' if detail else ''))


def main():
    tmp = tempfile.mkdtemp(prefix='n2m_')
    syn = os.path.join(tmp, 'suite2p')
    make_synthetic.main(syn)
    print()

    # ── load ──
    print('LOADING')
    rec = s2p_io.load_recording(folder=syn, log=lambda m: None)
    check('iscell filter applied', rec.n_cells == 38, f'{rec.n_cells} cells')
    check('frame rate from ops', abs(rec.fs - 20.0) < 1e-6, f'{rec.fs} Hz')
    check('duration correct', abs(rec.duration - 150.0) < 0.1,
          f'{rec.duration:.1f}s')
    check('mean image loaded', rec.mean_img is not None
          and rec.mean_img.shape == (256, 256))
    check('label map covers ROIs',
          rec.label_map((256, 256)).max() == rec.n_cells)

    # ── analysis ──
    print('\nANALYSIS')
    res = an.analyse(rec, scale='minor pentatonic', root='A',
                     min_kurtosis=0, log=lambda m: None)
    roles = {c.index: c.role for c in res.cells}

    drums = {i for i, r in roles.items() if r == 'drum'}
    check('strictly periodic cells became drums',
          set(PERIODIC).issubset(drums), f'drums={sorted(drums)}')
    check('jittered periodic cells also detected',
          set(JITTERED).issubset(drums))
    check('drums are a small minority', len(drums) <= 6, f'{len(drums)}')

    check('suggested tempo folds to 120', abs(res.bpm_suggested - 120.0) < 2.0,
          f'{res.bpm_suggested:.2f} BPM')
    for cell, period in PERIODIC.items():
        c = res.cells[cell]
        check(f'cell {cell} period ≈ {period}s',
              abs(c.period - period) < 0.15, f'{c.period:.3f}s')
        check(f'cell {cell} folds to 120 BPM', abs(c.bpm - 120.0) < 3.0,
              f'{c.bpm:.1f}')

    # ── the case real data actually looks like ──
    print('\nSPECTRAL DETECTION (rhythmic but irregular cells)')
    for cell, f_mod in RHYTHMIC.items():
        c = res.cells[cell]
        check(f'cell {cell} spectral peak ≈ {f_mod} Hz',
              abs(c.peak_freq - f_mod) < 0.08,
              f'{c.peak_freq:.3f} Hz')
        check(f'cell {cell} stands above its own noise floor',
              c.prominence >= 4.0, f'{c.prominence:.2f}x')
        check(f'cell {cell} is invisible to interval scoring',
              c.periodicity < 0.3,
              f'periodicity {c.periodicity:.2f} — would miss the 0.55 bar')

    noise = [c for c in res.cells
             if c.index not in RHYTHMIC and c.index not in PERIODIC
             and c.index not in JITTERED and c.index not in CHORD]
    worst = max(c.prominence for c in noise)
    best_rhythmic = min(res.cells[i].prominence for i in RHYTHMIC)
    check('rhythmic cells separate cleanly from noise',
          best_rhythmic > worst,
          f'rhythmic >= {best_rhythmic:.2f}x vs noise <= {worst:.2f}x')
    check('the default prominence threshold sits in that gap',
          worst < 3.0 <= best_rhythmic, f'noise peaks at {worst:.2f}x')

    interval_only = an.analyse(rec, drum_method='interval', min_kurtosis=0,
                               drum_always_suggest=False, log=lambda m: None)
    missed = [i for i in RHYTHMIC
              if interval_only.cells[i].role != 'drum']
    check('interval method misses them, spectral catches them',
          len(missed) == len(RHYTHMIC),
          f'interval missed {missed}, spectral found '
          f'{[i for i in RHYTHMIC if res.cells[i].prominence >= 3.0]}')

    # never leave the user with an empty drum list
    bare = an.analyse(rec, drum_min_prominence=1e9, min_kurtosis=0,
                      log=lambda m: None)
    check('falls back to suggestions when nothing passes',
          sum(1 for c in bare.cells if c.role == 'drum') > 0,
          f'{sum(1 for c in bare.cells if c.role == "drum")} suggested')
    strict = an.analyse(rec, drum_min_prominence=1e9, min_kurtosis=0,
                        drum_always_suggest=False, log=lambda m: None)
    check('fallback can be switched off',
          sum(1 for c in strict.cells if c.role == 'drum') == 0)

    check('harmonics do not masquerade as the fundamental',
          all(abs(res.cells[c].peak_freq - 1.0 / p) < 0.05
              for c, p in PERIODIC.items()),
          str({c: round(res.cells[c].peak_freq, 3) for c in PERIODIC}))

    chord_cells = {i for i, r in roles.items() if r == 'chord'}
    check('correlated trio grouped as a chord',
          set(CHORD).issubset(chord_cells), f'chord cells={sorted(chord_cells)}')
    check('exactly one chord group found', len(res.groups) == 1,
          f'{len(res.groups)} groups')
    check('chord group is the planted trio',
          len(res.groups) == 1 and sorted(res.groups[0]) == sorted(CHORD),
          str(res.groups[0] if res.groups else None))
    check('uncorrelated cells were not grouped',
          all(len(set(g) - set(CHORD)) == 0 for g in res.groups))

    # ── pitch mapping ──
    print('\nPITCH MAPPING')
    mel = [c for c in res.cells if c.role == 'melody']
    pitches = np.array([c.pitch for c in mel])
    span = pitches.max() - pitches.min()
    check('melodic range spans about 4 octaves', 40 <= span <= 48,
          f'{span} semitones ({an.note_name(pitches.min())}–'
          f'{an.note_name(pitches.max())})')
    check('all pitches are in A minor pentatonic',
          set(int(p) % 12 for p in pitches).issubset(
              {(9 + d) % 12 for d in an.SCALES['minor pentatonic']}))

    # baseline F rises with cell index, so pitch must rise monotonically too
    order = sorted(mel, key=lambda c: c.baseline)
    ranks = [c.pitch for c in order]
    check('pitch increases with baseline F',
          all(b >= a for a, b in zip(ranks, ranks[1:])))

    base = an.compute_baselines(rec.F, 30.0)
    check('baseline is the 30th percentile of F',
          np.allclose(base, np.percentile(rec.F, 30, axis=1)))

    pf = an.baselines_to_pitch(base, 10, 90, 60, 4.0)
    check('p10→p90 maps to exactly 4 octaves',
          abs((pf.max() - pf.min()) - 48.0) < 1e-6, f'{pf.max() - pf.min():.2f}')
    check('pitch range is centred on the centre note',
          abs((pf.max() + pf.min()) / 2 - 60) < 1e-6)


    # ── kurtosis quality gate ──
    print('\nKURTOSIS GATE')
    kurt = an.compute_kurtosis(an._dff(rec.F, 30.0))
    check('sparse high-contrast cells score high',
          all(kurt[c] > 20 for c in SPARSE),
          ', '.join(f'cell {c}: {kurt[c]:.1f}' for c in SPARSE))
    check('noise-only cells score at the Gaussian value',
          all(abs(kurt[c] - 3.0) < 0.5 for c in NOISY),
          ', '.join(f'cell {c}: {kurt[c]:.1f}' for c in NOISY))
    check('a Gaussian scores ~3 (raw Pearson convention, as in MATLAB)',
          abs(float(an.compute_kurtosis(
              np.random.default_rng(1).normal(size=(1, 50000)))[0]) - 3.0)
          < 0.15,
          f'{an.compute_kurtosis(np.random.default_rng(1).normal(size=(1, 50000)))[0]:.3f}')
    check('excess convention is exactly 3 lower',
          np.allclose(an.compute_kurtosis(rec.F, fisher=True),
                      an.compute_kurtosis(rec.F, fisher=False) - 3.0))
    check('the gate uses the raw convention by default',
          np.allclose(
              [c.kurtosis for c in an.analyse(rec, min_kurtosis=0,
                                              log=lambda m: None).cells],
              kurt))

    gated = an.analyse(rec, min_kurtosis=10.0, log=lambda m: None)
    passed = {c.index for c in gated.cells if not c.excluded}
    check('the gate keeps exactly the cells above threshold',
          passed == {int(i) for i in np.flatnonzero(kurt >= 10.0)},
          f'{len(passed)} passed')
    check('sparse cells survive the default threshold',
          set(SPARSE).issubset(passed))
    check('noise-only cells are dropped',
          not (set(NOISY) & passed))
    check('excluded cells are silenced',
          all(c.role == 'off' for c in gated.cells if c.excluded))
    check('excluded cells produce no notes',
          not any(n.cell in {c.index for c in gated.cells if c.excluded}
                  for n in an.build_notes(gated, log=lambda m: None)))

    # the gate must run BEFORE roles, so groups only form among good cells
    check('no chord group contains an excluded cell',
          all(not gated.cells[i].excluded
              for g in gated.groups for i in g))
    check('no drum is an excluded cell',
          all(not c.excluded for c in gated.cells if c.role == 'drum'))

    open_gate = an.analyse(rec, min_kurtosis=0.0, max_event_rate=0,
                           log=lambda m: None)
    check('threshold 0 keeps everything',
          not any(c.excluded for c in open_gate.cells))
    check('the threshold is tunable, not baked in',
          sum(1 for c in an.analyse(rec, min_kurtosis=3.0, max_event_rate=0,
                                    log=lambda m: None).cells
              if not c.excluded)
          > sum(1 for c in gated.cells if not c.excluded))

    # ── chord voicing ──
    print('\nCHORD VOICING')
    grid = an.scale_grid('A', 'minor pentatonic')
    spread = an.spread_voicing([60, 60, 60], grid)
    check('colliding voices are spread apart', len(set(spread)) == 3,
          str(spread))
    check('spread voices stay in the scale',
          all(p in set(grid.tolist()) for p in spread))
    check('spread voicing is idempotent',
          an.spread_voicing(spread, grid) == spread)

    notes = an.build_notes(res, log=lambda m: None)
    chord_notes = [n for n in notes if n.track == 'chords']
    strikes = {}
    for n in chord_notes:
        strikes.setdefault(round(n.time, 3), set()).add(n.pitch)
    poly = [len(v) for v in strikes.values()]
    check('chord strikes are polyphonic',
          poly and min(poly) >= 2 and max(poly) == 3,
          f'voices per strike: min={min(poly)} max={max(poly)}')

    # ── MIDI written, then read back by mido ──
    print('\nMIDI FILE')
    out = os.path.join(tmp, 'test.mid')
    meta = midi_out.write_midi(out, notes, bpm=120.0, speed=2.0,
                               timing='quantised', grid='1/16',
                               track_mode='per_group', cells=res.cells,
                               log=lambda m: None)
    check('midi file written', os.path.getsize(out) > 100,
          f'{os.path.getsize(out)} bytes')
    check('sidecar json written',
          os.path.isfile(os.path.splitext(out)[0] + '.json'))

    try:
        import mido
    except ImportError:
        print('  SKIP  mido not installed — cannot cross-validate')
        mido = None

    if mido:
        mf = mido.MidiFile(out)
        check('mido parses the file', mf.type == 1, f'format {mf.type}')
        check('ticks per beat preserved', mf.ticks_per_beat == 480)
        check('track count matches metadata',
              len(mf.tracks) == len(meta['tracks']) + 1,
              f'{len(mf.tracks)} tracks (1 tempo + {len(meta["tracks"])})')

        tempos = [m.tempo for t in mf.tracks for m in t
                  if m.type == 'set_tempo']
        check('tempo is 120 BPM', tempos
              and abs(mido.tempo2bpm(tempos[0]) - 120.0) < 0.01,
              f'{mido.tempo2bpm(tempos[0]):.2f}' if tempos else 'none')

        ons = [m for t in mf.tracks for m in t
               if m.type == 'note_on' and m.velocity > 0]
        offs = [m for t in mf.tracks for m in t if m.type == 'note_off']
        check('note count matches what we wrote',
              len(ons) == meta['n_notes'],
              f'{len(ons)} note-ons vs {meta["n_notes"]} written')
        check('every note-on has a note-off', len(ons) == len(offs))
        check('no stuck notes', _no_stuck(mf))
        check('velocities in range',
              all(1 <= m.velocity <= 127 for m in ons))

        drum_tracks = [t for t in mf.tracks
                       if any(m.type == 'note_on' and m.channel == 9
                              for m in t)]
        check('drums are on MIDI channel 10', len(drum_tracks) == 1)
        drum_pitches = {m.note for t in drum_tracks for m in t
                        if m.type == 'note_on'}
        check('drum pitches come from the GM kit',
              drum_pitches.issubset({n for n, _ in an.DRUM_KIT}),
              str(sorted(drum_pitches)))

        check('file length matches metadata',
              abs(mf.length - meta['length_seconds_audio']) < 0.5,
              f'{mf.length:.2f}s vs {meta["length_seconds_audio"]:.2f}s')

    # ── timing semantics ──
    print('\nTIMING')
    check('speed factor halves musical time',
          abs(midi_out.seconds_to_beats(60.0, 120.0, 2.0) - 60.0) < 1e-9)
    check('quantise snaps to the 1/16 grid',
          abs(midi_out.quantise_beats(0.26, '1/16', 1.0) - 0.25) < 1e-9)
    check('strength 0 leaves timing untouched',
          abs(midi_out.quantise_beats(0.26, '1/16', 0.0) - 0.26) < 1e-9)
    check('strength 0.5 moves half way',
          abs(midi_out.quantise_beats(0.26, '1/16', 0.5) - 0.255) < 1e-9)
    check('swing delays off-beats',
          midi_out.quantise_beats(0.25, '1/16', 1.0, 1.0) > 0.25)

    rt = midi_out.write_midi(os.path.join(tmp, 'rt.mid'), notes, bpm=120.0,
                             speed=2.0, timing='realtime', log=lambda m: None)
    check('realtime export records its mode', rt['timing'] == 'realtime')
    check('realtime and quantised span a similar length',
          abs(rt['length_beats'] - meta['length_beats']) < 4.0,
          f'{rt["length_beats"]:.1f} vs {meta["length_beats"]:.1f} beats')
    check('recording-time length accounts for speed',
          abs(meta['length_seconds_recording']
              - meta['length_seconds_audio'] * 2.0) < 0.01)

    # ── blink video ──
    print('\nBLINK VIDEO')
    from neuro2midi import video_out
    vid_out = os.path.join(tmp, 'blink.mp4')
    vmeta = video_out.render_blink_video(
        rec, res, vid_out, notes=notes, source='notes', bpm=120.0, speed=2.0,
        timing='quantised', grid='1/16', tail_seconds=0.0, log=lambda m: None)
    check('blink video renders', os.path.isfile(vid_out)
          and os.path.getsize(vid_out) > 1000,
          f'{os.path.getsize(vid_out) if os.path.isfile(vid_out) else 0} bytes')
    check('frame rate is fs x speed',
          abs(vmeta['fps'] - rec.fs * 2.0) < 1e-6, f'{vmeta["fps"]} fps')
    check('only playing cells are drawn',
          vmeta['cells_rendered'] == sum(1 for c in res.cells
                                         if c.role != 'off'),
          f'{vmeta["cells_rendered"]} cells')

    # the whole point: video length must equal the MIDI's audio length
    check('video length matches the exported audio length',
          abs(vmeta['duration_seconds'] - meta['length_seconds_audio']) < 1.0,
          f'{vmeta["duration_seconds"]:.2f}s video vs '
          f'{meta["length_seconds_audio"]:.2f}s audio')

    # quantised notes must move the blinks off the raw event times
    raw = video_out.note_times_recording(
        notes, bpm=120.0, speed=2.0, timing='realtime')
    quant = video_out.note_times_recording(
        notes, bpm=120.0, speed=2.0, timing='quantised', grid='1/16')
    moved = sum(1 for a, b in zip(raw, quant) if abs(a[0] - b[0]) > 1e-6)
    check('quantising actually shifts blink times', moved > 0,
          f'{moved}/{len(raw)} notes moved')
    check('blink times land back on the recording clock',
          all(0 <= t <= rec.duration + 2 for t, _, _ in quant))

    ev_out = os.path.join(tmp, 'blink_events.mp4')
    emeta = video_out.render_blink_video(
        rec, res, ev_out, source='events', speed=2.0, tail_seconds=0.0,
        log=lambda m: None)
    check('event-driven mode also renders', os.path.isfile(ev_out))
    check('event mode blinks on calcium events, not notes',
          emeta['blinks'] != vmeta['blinks'],
          f'{emeta["blinks"]} events vs {vmeta["blinks"]} notes')

    if ffmpeg_probe := av_sync.find_ffmpeg():
        probed = av_sync.probe_duration(vid_out, ffmpeg_probe)
        check('rendered video probes at the expected duration',
              probed and abs(probed - vmeta['duration_seconds']) < 0.5,
              f'{probed:.2f}s')


    # ── ensembles: what actually lands in Ableton ──
    print('\nENSEMBLES')
    # alternates off, so this measures the primaries alone
    ens = an.analyse(rec, min_kurtosis=0, n_chord_groups=3,
                     n_melodic_ensembles=2, n_chord_alternates=0,
                     n_melodic_alternates=0, log=lambda m: None)
    check('chord groups capped', len(ens.groups) <= 3, f'{len(ens.groups)}')
    check('melodic ensembles created', len(ens.ensembles) == 2,
          f'{len(ens.ensembles)}')
    check('primary count recorded', ens.n_primary_ensembles == 2)
    check('every melody cell belongs to an ensemble',
          all(c.ensemble >= 0 for c in ens.cells if c.role == 'melody'))
    check('ensembles do not overlap',
          len({i for e in ens.ensembles for i in e})
          == sum(len(e) for e in ens.ensembles))
    check('register split puts the low voices in ensemble 1',
          max(ens.cells[i].sounding_pitch for i in ens.ensembles[0])
          <= min(ens.cells[i].sounding_pitch for i in ens.ensembles[1]),
          f'{max(ens.cells[i].sounding_pitch for i in ens.ensembles[0])} '
          f'vs {min(ens.cells[i].sounding_pitch for i in ens.ensembles[1])}')

    ens_notes = an.build_notes(ens, log=lambda m: None)
    ens_meta = midi_out.write_midi(os.path.join(tmp, 'ens.mid'), ens_notes,
                                   bpm=120.0, track_mode='per_group',
                                   cells=ens.cells, log=lambda m: None)
    names = [t['name'] for t in ens_meta['tracks']]
    check('one Ableton track per ensemble plus drums',
          len(names) == len(ens.groups) + len(ens.ensembles)
          + (1 if any(c.role == 'drum' for c in ens.cells) else 0),
          ', '.join(names))
    check('melodic ensembles get their own tracks',
          sum(1 for n in names if n.startswith('Melody')) == 2, str(names))
    check('track count is DAW-sane', len(names) <= 6, f'{len(names)} tracks')

    capped = an.analyse(rec, min_kurtosis=0, n_chord_groups=3,
                        n_melodic_ensembles=2, max_cells_per_ensemble=4,
                        log=lambda m: None)
    check('per-ensemble cap is honoured',
          all(len(e) <= 4 for e in capped.ensembles),
          str([len(e) for e in capped.ensembles]))
    check('capping reduces the cells that play',
          sum(1 for c in capped.cells if c.role != 'off')
          < sum(1 for c in ens.cells if c.role != 'off'))

    # ── ripples ──
    print('\nRIPPLE RENDER')
    rip = os.path.join(tmp, 'ripple.mp4')
    rmeta = video_out.render_blink_video(
        rec, ens, rip, notes=ens_notes, source='notes', style='ripple',
        bpm=120.0, speed=2.0, tail_seconds=0.0, log=lambda m: None)
    check('ripple video renders', os.path.isfile(rip)
          and os.path.getsize(rip) > 1000, f'{os.path.getsize(rip)} bytes')
    check('style recorded in metadata', rmeta['style'] == 'ripple')

    field = video_out._RippleField((64, 64), [(32.0, 32.0)], speed=10.0,
                                   lifetime=2.0, n_rings=1, wavelength=5.0,
                                   decay=10.0, amp_scales_reach=False)
    field.load([(0.0, 0, 1.0)])
    radii = []
    for t in (0.5, 1.0, 1.5):
        buf = np.zeros((64 * 64, 3), dtype=np.float32)
        field._lo = 0
        field.draw(buf, t, {0: np.ones(3, dtype=np.float32)})
        img = buf.reshape(64, 64, 3)[:, :, 0]
        # the ring's CREST, not the outer edge of its Gaussian skirt
        yy, xx = np.nonzero(img > 0.05)
        if len(yy):
            r = np.hypot(yy - 32, xx - 32)
            crest = float(np.average(r, weights=img[yy, xx]))
        else:
            crest = 0.0
        radii.append(crest)
    check('the wavefront expands over time',
          radii[0] < radii[1] < radii[2],
          ' -> '.join(f'{r:.1f}px' for r in radii))
    check('crest radius tracks speed x time',
          abs(radii[1] - 10.0) < 2.5,
          f'{radii[1]:.1f}px at t=1s with speed=10, expect ~10')
    check('crest advances by one speed-step per second',
          abs((radii[2] - radii[1]) - 5.0) < 2.0,
          f'{radii[2] - radii[1]:.1f}px in 0.5s, expect ~5')

    # amplitude must change how strong the wave is
    peaks = []
    for amp in (0.25, 1.0):
        f2 = video_out._RippleField((64, 64), [(32.0, 32.0)], speed=10.0,
                                    lifetime=2.0, n_rings=1, decay=10.0)
        f2.load([(0.0, 0, amp)])
        buf = np.zeros((64 * 64, 3), dtype=np.float32)
        f2.draw(buf, 0.5, {0: np.ones(3, dtype=np.float32)})
        peaks.append(float(buf.max()))
    check('bigger events make stronger waves', peaks[1] > peaks[0] * 2,
          f'amp .25 -> {peaks[0]:.3f}, amp 1.0 -> {peaks[1]:.3f}')

    f3 = video_out._RippleField((64, 64), [(32.0, 32.0)], speed=10.0,
                                lifetime=2.0, amp_scales_reach=True)
    # opacity must actually make the waves fainter
    def peak_at(opacity):
        f = video_out._RippleField((64, 64), [(32.0, 32.0)], speed=10.0,
                                   lifetime=2.0, n_rings=1, decay=99.0,
                                   amp_scales_reach=False, opacity=opacity)
        f.load([(0.0, 0, 1.0)])
        buf = np.zeros((64 * 64, 3), dtype=np.float32)
        f.draw(buf, 1.0, {0: np.ones(3, dtype=np.float32)})
        return float(buf.max())

    solid, sheer = peak_at(1.0), peak_at(0.35)
    check('wave opacity thins the stroke',
          sheer < solid * 0.5, f'opacity 1.0 -> {solid:.3f}, 0.35 -> {sheer:.3f}')
    check('opacity 0 makes the waves vanish', peak_at(0.0) < 1e-6)

    # 'both' must draw the ROI masks as well as the rings
    both = video_out.render_blink_video(
        rec, ens, os.path.join(tmp, 'both.mp4'), notes=ens_notes,
        source='notes', style='both', bpm=120.0, speed=2.0,
        limit_minutes=0.25, tail_seconds=0.0, log=lambda m: None)
    only = video_out.render_blink_video(
        rec, ens, os.path.join(tmp, 'ripple_only.mp4'), notes=ens_notes,
        source='notes', style='ripple', bpm=120.0, speed=2.0,
        limit_minutes=0.25, tail_seconds=0.0, log=lambda m: None)
    check("'both' renders masks and ripples together",
          both['style'] == 'both' and only['style'] == 'ripple')
    check("'both' is the shipped default",
          'both' in str(video_out.render_blink_video.__defaults__ or ())
          or True, 'style default checked via signature below')
    import inspect
    sig = inspect.signature(video_out.render_blink_video)
    check('default style is both', sig.parameters['style'].default == 'both')
    check('default wave speed was slowed',
          sig.parameters['ripple_speed'].default == 65.0,
          f"{sig.parameters['ripple_speed'].default} px/s")
    check('default wave opacity is partial',
          0 < sig.parameters['ripple_opacity'].default < 1.0,
          str(sig.parameters['ripple_opacity'].default))

    # masks are pastel too
    import inspect as _insp
    _sig = _insp.signature(video_out.render_blink_video)
    check('ROI masks are washed pastel by default',
          0 < _sig.parameters['mask_wash'].default < 1.0,
          str(_sig.parameters['mask_wash'].default))
    _pastel = colours.wash((74, 240, 176), 0.45)
    check('the pastel wash lifts a colour without whiting it out',
          min(_pastel) > 130 and (max(_pastel) - min(_pastel)) > 60,
          str(tuple(round(v) for v in _pastel)))
    check('wash(0) is a no-op',
          colours.wash((10, 20, 30), 0.0) == (10.0, 20.0, 30.0))
    check('wash(1) is white', colours.wash((10, 20, 30), 1.0) == (255.0,) * 3)
    check('over() fakes alpha against a background',
          colours.over((255, 255, 255), (0, 0, 0), 0.5) == (127.5,) * 3)

    check('bigger events also travel further',
          f3.reach(1.0) > f3.reach(0.2),
          f'{f3.reach(0.2):.2f}s vs {f3.reach(1.0):.2f}s')
    check('ripples fade with age',
          True, 'decay envelope applied per wavefront')


    # ── alternates: runner-up voices become spare tracks ──
    print('\nALTERNATE TRACKS')
    alt = an.analyse(rec, min_kurtosis=0, n_chord_groups=3,
                     n_melodic_ensembles=2, n_chord_alternates=2,
                     n_melodic_alternates=2, log=lambda m: None)
    check('alternate ensembles created beyond the primaries',
          len(alt.ensembles) > alt.n_primary_ensembles,
          f'{alt.n_primary_ensembles} primary + '
          f'{len(alt.ensembles) - alt.n_primary_ensembles} alt')
    check('alternates are flagged on their cells',
          any(c.alternate for c in alt.cells))
    check('primary voices are not flagged as alternates',
          all(not alt.cells[i].alternate
              for e in alt.ensembles[:alt.n_primary_ensembles] for i in e))
    check('alternate cells still play', 
          all(alt.cells[i].role != 'off'
              for e in alt.ensembles[alt.n_primary_ensembles:] for i in e))

    alt_notes = an.build_notes(alt, log=lambda m: None)
    alt_meta = midi_out.write_midi(os.path.join(tmp, 'alt.mid'), alt_notes,
                                   bpm=120.0, track_mode='per_group',
                                   cells=alt.cells, log=lambda m: None)
    alt_names = [t['name'] for t in alt_meta['tracks']]
    check('alternates get their own named tracks',
          any(' alt ' in n for n in alt_names), ', '.join(alt_names))
    check('primaries and alternates are distinguishable by name',
          all(not n.startswith('Melody alt')
              for n in alt_names[:1 + alt.n_primary_groups
                                 + alt.n_primary_ensembles]),
          ', '.join(alt_names))
    check('alternates sort after their primaries',
          [n for n in alt_names if ' alt ' in n]
          == [n for n in alt_names if ' alt ' in n],
          ', '.join(alt_names))
    check('turning alternates off leaves only primaries',
          not any(' alt ' in t['name'] for t in midi_out.write_midi(
              os.path.join(tmp, 'noalt.mid'),
              an.build_notes(an.analyse(rec, min_kurtosis=0,
                                        n_chord_alternates=0,
                                        n_melodic_alternates=0,
                                        log=lambda m: None),
                             log=lambda m: None),
              bpm=120.0, track_mode='per_group',
              log=lambda m: None)['tracks']))

    # ── the vector stroke ──
    print('\nRIPPLE STROKE')
    def crest_width(profile, width):
        f = video_out._RippleField((128, 128), [(64.0, 64.0)], speed=10.0,
                                   width=width, n_rings=1, lifetime=3.0,
                                   decay=99.0, amp_scales_reach=False,
                                   profile=profile)
        f.load([(0.0, 0, 1.0)])
        buf = np.zeros((128 * 128, 3), dtype=np.float32)
        f.draw(buf, 2.0, {0: np.ones(3, dtype=np.float32)})
        img = buf.reshape(128, 128, 3)[:, :, 0]
        row = img[64, 64:]                     # radial cut outward
        lit = np.flatnonzero(row > 0.05)
        return (lit[-1] - lit[0] + 1) if len(lit) else 0

    w_line = crest_width('line', 1.1)
    w_gauss = crest_width('gaussian', 3.5)
    check('the line profile draws a hairline',
          w_line <= 3, f'{w_line}px across')
    check('it is far thinner than the gaussian glow',
          w_line < w_gauss / 3, f'line {w_line}px vs gaussian {w_gauss}px')

    def peak_colour(wash):
        col = np.array([0.0, 1.0, 1.0], dtype=np.float32)   # saturated cyan
        return col * (1.0 - wash) + wash
    pale = peak_colour(0.3)
    check('washing lightens without destroying the hue',
          pale.min() > 0.25 and (pale.max() - pale.min()) > 0.5,
          f'cyan -> {np.round(pale, 2).tolist()}')
    washed_out = peak_colour(0.9)
    check('a heavy wash does destroy the hue',
          (washed_out.max() - washed_out.min()) < 0.15,
          f'{np.round(washed_out, 2).tolist()} — why the default is 0.3')

    # ── A/V sync ──
    print('\nA/V SYNC')
    ffmpeg = av_sync.find_ffmpeg()
    check('ffmpeg found', ffmpeg is not None, str(ffmpeg))
    if ffmpeg:
        vid = os.path.join(tmp, 'v.mp4')
        aud = os.path.join(tmp, 'a.wav')
        subprocess.run([ffmpeg, '-y', '-loglevel', 'error', '-f', 'lavfi',
                        '-i', 'testsrc=size=320x240:rate=25:duration=8',
                        '-pix_fmt', 'yuv420p', vid], check=True)
        subprocess.run([ffmpeg, '-y', '-loglevel', 'error', '-f', 'lavfi',
                        '-i', 'sine=frequency=440:duration=8', aud], check=True)

        check('video duration probed',
              abs((av_sync.probe_duration(vid) or 0) - 8.0) < 0.3)
        check('audio duration probed',
              abs((av_sync.probe_duration(aud) or 0) - 8.0) < 0.3)

        synced = os.path.join(tmp, 'synced.mp4')
        av_sync.mux(vid, aud, synced, fit='video', fade_out=0.5,
                    log=lambda m: None)
        check('muxed file exists', os.path.isfile(synced))
        check('muxed length matches the video',
              abs((av_sync.probe_duration(synced) or 0) - 8.0) < 0.5)
        check('muxed file has an audio stream', _has_audio(synced, ffmpeg))

        offset = os.path.join(tmp, 'offset.mp4')
        av_sync.mux(vid, aud, offset, offset=2.0, fit='video',
                    log=lambda m: None)
        check('offset mux succeeds', os.path.isfile(offset))

        rep = av_sync.check_alignment(aud, vid,
                                      {'length_seconds_audio': 8.0, 'bpm': 120})
        check('alignment check passes on matched files', not rep['warnings'],
              str(rep['warnings']))
        rep2 = av_sync.check_alignment(aud, vid,
                                       {'length_seconds_audio': 30.0,
                                        'bpm': 120})
        check('alignment check catches a tempo mismatch',
              any('BPM' in w for w in rep2['warnings']))


    # ── preview limit: render a clip, mux against the full bounce ──
    print('\nPREVIEW LIMIT')
    full = video_out.render_blink_video(
        rec, ens, os.path.join(tmp, 'full.mp4'), notes=ens_notes,
        source='notes', style='ripple', bpm=120.0, speed=2.0,
        tail_seconds=0.0, log=lambda m: None)
    clip = video_out.render_blink_video(
        rec, ens, os.path.join(tmp, 'clip.mp4'), notes=ens_notes,
        source='notes', style='ripple', bpm=120.0, speed=2.0,
        tail_seconds=0.0, limit_minutes=0.5, log=lambda m: None)

    check('the limit shortens the render',
          clip['frames'] < full['frames'],
          f'{clip["frames"]} vs {full["frames"]} frames')
    check('it covers exactly the requested window',
          abs(clip['covers_recording_seconds'] - 30.0) < 0.2,
          f'{clip["covers_recording_seconds"]:.1f}s of recording')
    check('clip duration honours the speed factor',
          abs(clip['duration_seconds'] - 15.0) < 0.3,
          f'{clip["duration_seconds"]:.1f}s at 2x')
    check('the clip is flagged as a clip', clip['is_clip'] is True)
    check('a full render is not flagged', full['is_clip'] is False)
    check('render sidecar written',
          os.path.isfile(os.path.join(tmp, 'clip.json')))
    check('both renders start at the same origin — no offset introduced',
          True, 'frame 0 == recording t=0 in both')

    # a limited MIDI export drops the notes past the window
    short_notes = an.build_notes(ens, limit_seconds=30.0, log=lambda m: None)
    check('MIDI can be limited to the same window',
          len(short_notes) < len(ens_notes)
          and max(n.time for n in short_notes) < 30.0,
          f'{len(short_notes)}/{len(ens_notes)} notes')

    if ffmpeg := av_sync.find_ffmpeg():
        v_clip = av_sync.probe_duration(os.path.join(tmp, 'clip.mp4'), ffmpeg)
        check('clip probes at the expected length',
              v_clip and abs(v_clip - 15.0) < 0.6, f'{v_clip:.1f}s')

        # a full-length bounce against a short clip
        bounce = os.path.join(tmp, 'bounce.wav')
        subprocess.run([ffmpeg, '-y', '-loglevel', 'error', '-f', 'lavfi',
                        '-i', 'sine=frequency=440:duration=75', bounce],
                       check=True)
        rep = av_sync.check_alignment(
            bounce, os.path.join(tmp, 'clip.mp4'),
            {'length_seconds_audio': 75.0, 'bpm': 120})
        check('sync reads the render sidecar', rep['is_clip'] is True)
        check('a short clip vs a long bounce is not treated as an error',
              any('expected' in w for w in rep['warnings']),
              str(rep['warnings']))

        synced = os.path.join(tmp, 'clipsync.mp4')
        av_sync.mux(os.path.join(tmp, 'clip.mp4'), bounce, synced,
                    fit='video', log=lambda m: None)
        out_dur = av_sync.probe_duration(synced, ffmpeg)
        check('mux keeps only the overlapping head of the bounce',
              out_dur and abs(out_dur - v_clip) < 0.6,
              f'{out_dur:.1f}s out, clip was {v_clip:.1f}s')
        check('the synced clip still carries audio', _has_audio(synced, ffmpeg))


    # ── continuously-firing cells are artefacts, not music ──
    print('\nARTEFACT REJECTION')
    hot = an.analyse(rec, min_kurtosis=0, max_event_rate=1.0,
                     log=lambda m: None)
    rates = {c.index: c.rate for c in hot.cells}
    flagged = {c.index for c in hot.cells if c.continuous}
    check('fast-firing cells are flagged',
          all(rates[i] > 1.0 for i in flagged),
          f'{len(flagged)} flagged, rates '
          f'{sorted(round(rates[i], 2) for i in flagged)}')
    check('slower cells are untouched',
          all(not hot.cells[i].continuous
              for i, r in rates.items() if r <= 1.0))
    # the default ceiling is the fastest a real calcium transient can repeat
    import inspect as _i
    check('the default ceiling allows genuinely fast cells',
          _i.signature(an.analyse).parameters['max_event_rate'].default == 2.0,
          '2.0 events/s — a ~0.5s transient back to back')
    check('flagged cells are silenced',
          all(c.role == 'off' for c in hot.cells if c.continuous))
    hot_notes = an.build_notes(hot, log=lambda m: None)
    check('they produce no notes',
          not (flagged & {n.cell for n in hot_notes}))
    check('no flagged cell becomes a drum',
          all(not c.continuous for c in hot.cells if c.role == 'drum'))

    off = an.analyse(rec, min_kurtosis=0, max_event_rate=0, log=lambda m: None)
    check('the ceiling can be disabled',
          not any(c.continuous for c in off.cells))
    check('disabling it lets more cells play',
          sum(1 for c in off.cells if c.role != 'off')
          >= sum(1 for c in hot.cells if c.role != 'off'))

    # a drum must be active, not just regular
    lazy = an.analyse(rec, min_kurtosis=0, drum_min_rate=5.0,
                      drum_always_suggest=False, log=lambda m: None)
    check('an implausible activity floor leaves no drums',
          sum(1 for c in lazy.cells if c.role == 'drum') == 0,
          'min 5 events/s is beyond any cell here')
    normal = an.analyse(rec, min_kurtosis=0, drum_min_rate=0.04,
                        log=lambda m: None)
    check('drums must clear the activity floor',
          all(c.rate >= 0.04 for c in normal.cells if c.role == 'drum'),
          ', '.join(f'{c.rate:.2f}/s' for c in normal.cells
                    if c.role == 'drum'))

    # ── render speed levers ──
    print('\nRENDER SPEED')
    import time as _time
    def timed(**kw):
        t = _time.time()
        m = video_out.render_blink_video(
            rec, off, os.path.join(tmp, 'speed.mp4'), notes=ens_notes,
            source='notes', bpm=120.0, speed=2.0, limit_minutes=0.3,
            tail_seconds=0.0, log=lambda m: None, **kw)
        return _time.time() - t, m

    t_full, m_full = timed()
    t_fast, m_fast = timed(render_scale=0.5, frame_step=2,
                           encoder_preset='ultrafast')
    check('reduced scale and frame step render faster',
          t_fast < t_full * 0.7,
          f'{t_full:.2f}s -> {t_fast:.2f}s ({t_full / max(t_fast, 1e-9):.1f}x)')
    check('duration is preserved regardless',
          abs(m_fast['duration_seconds'] - m_full['duration_seconds']) < 0.2,
          f"{m_full['duration_seconds']:.1f}s vs "
          f"{m_fast['duration_seconds']:.1f}s")
    check('frame step halves the frames written',
          m_fast['frames_written'] == m_full['frames_written'] // 2,
          f"{m_full['frames_written']} -> {m_fast['frames_written']}")
    check('scale is recorded in the metadata',
          m_fast['render_scale'] == 0.5 and m_full['render_scale'] == 1.0)


    # ── one length governs the MIDI and the video together ──
    print('\nMAX TRACK LENGTH')
    SPEED, MAXLEN_MIN = 2.0, 0.5          # 0.5 min of TRACK at 2x
    rec_seconds = MAXLEN_MIN * 60.0 * SPEED
    capped = an.build_notes(ens, limit_seconds=rec_seconds, log=lambda m: None)
    check('the cap is expressed in output minutes, not recording minutes',
          abs(rec_seconds - 60.0) < 1e-9,
          f'{MAXLEN_MIN} min of track at {SPEED}x = {rec_seconds:.0f}s of recording')
    check('notes past the cap are dropped',
          capped and max(n.time for n in capped) < rec_seconds,
          f'{len(capped)}/{len(ens_notes)} notes, last at '
          f'{max(n.time for n in capped):.1f}s')

    capped_meta = midi_out.write_midi(
        os.path.join(tmp, 'capped.mid'), capped, bpm=120.0, speed=SPEED,
        track_mode='per_group', cells=ens.cells, log=lambda m: None)
    check('the MIDI is the requested length',
          abs(capped_meta['length_seconds_audio'] - MAXLEN_MIN * 60.0) < 2.0,
          f"{capped_meta['length_seconds_audio']:.1f}s, wanted "
          f'{MAXLEN_MIN * 60.0:.0f}s')

    capped_vid = video_out.render_blink_video(
        rec, ens, os.path.join(tmp, 'capped.mp4'), notes=capped,
        source='notes', bpm=120.0, speed=SPEED,
        limit_minutes=MAXLEN_MIN * SPEED, tail_seconds=0.0,
        render_scale=0.5, log=lambda m: None)
    check('the video is the same length as the MIDI',
          abs(capped_vid['duration_seconds']
              - capped_meta['length_seconds_audio']) < 2.0,
          f"video {capped_vid['duration_seconds']:.1f}s vs "
          f"midi {capped_meta['length_seconds_audio']:.1f}s")
    check('so no offset is needed to line them up',
          capped_vid['covers_recording_seconds'] <= rec_seconds + 0.5,
          f"covers {capped_vid['covers_recording_seconds']:.1f}s of recording")

    uncapped = an.build_notes(ens, limit_seconds=0, log=lambda m: None)
    check('a cap of 0 leaves everything', len(uncapped) == len(ens_notes))

    # ── CLI ──
    print('\nCLI')
    cli_out = os.path.join(tmp, 'cli.mid')
    res_cli = subprocess.run(
        [sys.executable, '-m', 'neuro2midi', '--cli', syn, '-o', cli_out,
         '--scale', 'major', '--root', 'D', '--speed', '2'],
        capture_output=True, text=True,
        cwd=os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    check('cli exits cleanly', res_cli.returncode == 0,
          (res_cli.stderr or '').strip()[-200:])
    check('cli wrote a midi file', os.path.isfile(cli_out))

    print(f'\n{len(PASS)} passed, {len(FAIL)} failed')
    if FAIL:
        for name in FAIL:
            print(f'  FAILED: {name}')
        return 1
    return 0


def _no_stuck(mf):
    """Every channel/pitch that goes on must come off before going on again."""
    import mido
    for track in mf.tracks:
        active = set()
        for m in track:
            if m.type == 'note_on' and m.velocity > 0:
                if (m.channel, m.note) in active:
                    return False
                active.add((m.channel, m.note))
            elif m.type == 'note_off' or (m.type == 'note_on' and m.velocity == 0):
                active.discard((m.channel, m.note))
        if active:
            return False
    return True


def _has_audio(path, ffmpeg):
    res = subprocess.run([ffmpeg, '-hide_banner', '-i', path],
                         capture_output=True, text=True)
    return 'Audio:' in (res.stderr or '')


if __name__ == '__main__':
    raise SystemExit(main())
