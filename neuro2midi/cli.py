"""
cli.py — headless neuro2midi, for batch jobs and for scripting from MATLAB.

    python -m neuro2midi --cli /path/to/suite2p/plane0 -o session.mid \
        --scale "minor pentatonic" --root A --speed 2 --grid 1/16

    python -m neuro2midi --cli --mux --video blink.mp4 --audio bounce.wav \
        -o synced.mp4
"""

from __future__ import annotations

import argparse
import os
import sys

from . import analysis as an
from . import av_sync, midi_out, s2p_io


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog='neuro2midi --cli',
        description='suite2p calcium imaging → Ableton-ready MIDI')
    p.add_argument('folder', nargs='?', help='suite2p output folder')
    p.add_argument('-o', '--out', default=None, help='output .mid (or .mp4 with --mux)')
    p.add_argument('--cli', action='store_true', help=argparse.SUPPRESS)

    g = p.add_argument_group('inputs')
    g.add_argument('--mcmc', help='MCMC spike-time file (.npy/.mat)')
    g.add_argument('--fs', type=float, help='override frame rate (Hz)')
    g.add_argument('--neuropil', type=float, default=0.7)

    g = p.add_argument_group('pitch')
    g.add_argument('--baseline-pct', type=float, default=30.0)
    g.add_argument('--pitch-lo', type=float, default=10.0)
    g.add_argument('--pitch-hi', type=float, default=90.0)
    g.add_argument('--octaves', type=float, default=4.0)
    g.add_argument('--center', type=int, default=60)
    g.add_argument('--scale', default='chromatic', choices=list(an.SCALES))
    g.add_argument('--root', default='C')
    g.add_argument('--invert', action='store_true')

    g = p.add_argument_group('roles')
    g.add_argument('--threshold', type=float, default=0.15,
                   help='spks event threshold (fraction of each cell peak)')
    g.add_argument('--min-kurtosis', type=float, default=10.0,
                   help='drop cells whose dF/F kurtosis is below this — raw '
                        'Pearson definition, Gaussian = 3, as in MATLAB '
                        '(default 10; 0 keeps everything)')
    g.add_argument('--excess-kurtosis', action='store_true',
                   help='use excess kurtosis (Gaussian = 0) instead, i.e. 3 '
                        'lower than the default convention')
    g.add_argument('--max-event-rate', type=float, default=2.0,
                   help='drop cells firing faster than this (events/s) as '
                        'detector artefacts; 0 disables')
    g.add_argument('--drum-min-rate', type=float, default=0.04,
                   help='a drum cell must be at least this active (events/s)')
    g.add_argument('--drum-method', default='spectral',
                   choices=['spectral', 'interval'],
                   help='rank drum candidates by FFT peak prominence '
                        '(default) or interval regularity')
    g.add_argument('--prominence', type=float, default=3.0,
                   help='min spectral peak prominence for a drum cell')
    g.add_argument('--periodicity', type=float, default=0.55,
                   help='min interval regularity (--drum-method interval)')
    g.add_argument('--no-suggest', action='store_true',
                   help='return no drums rather than falling back to the '
                        'top-ranked cells when none pass')
    g.add_argument('--max-drums', type=int, default=6)
    g.add_argument('--bpm-window', nargs=2, type=float, default=[70.0, 160.0])
    g.add_argument('--corr', type=float, default=0.5,
                   help='min correlation for chord grouping')
    g.add_argument('--chord-size', type=int, default=4)
    g.add_argument('--chord-ensembles', type=int, default=3,
                   help='keep only the N tightest chord groups (default 3)')
    g.add_argument('--melodic-ensembles', type=int, default=2,
                   help='split melodic cells into N ensembles (default 2)')
    g.add_argument('--chord-alternates', type=int, default=2,
                   help='extra runner-up chord groups as spare tracks')
    g.add_argument('--melodic-alternates', type=int, default=2,
                   help='extra melodic ensembles as spare tracks')
    g.add_argument('--melodic-split', default='register',
                   choices=['register', 'correlation', 'space'])
    g.add_argument('--max-per-ensemble', type=int, default=0,
                   help='cap members of each ensemble (0 = no cap)')
    g.add_argument('--no-drums', action='store_true')
    g.add_argument('--no-chords', action='store_true')

    g = p.add_argument_group('timing')
    g.add_argument('--bpm', type=float, help='override the suggested tempo')
    g.add_argument('--realtime', action='store_true',
                   help='do not quantise; follow the recording clock')
    g.add_argument('--grid', default='1/16', choices=list(midi_out.GRIDS))
    g.add_argument('--strength', type=float, default=1.0)
    g.add_argument('--swing', type=float, default=0.0)
    g.add_argument('--speed', type=float, default=1.0,
                   help='video playback speed-up used for the render')
    g.add_argument('--tracks', default='per_group',
                   choices=['grouped', 'per_group', 'per_cell'])
    g.add_argument('--gate', type=float, default=0.25)
    g.add_argument('--merge', type=float, default=0.3)
    g.add_argument('--no-spread', action='store_true',
                   help='do not lift chord voices that land on the same pitch')

    g = p.add_argument_group('blink video')
    g.add_argument('--render-video', metavar='OUT.mp4',
                   help='render the playing cells blinking over the mean '
                        'projection')
    g.add_argument('--blink-source', default='notes',
                   choices=['notes', 'events'],
                   help='blink on the exported notes (locked to the music) '
                        'or on raw calcium events')
    g.add_argument('--style', default='both',
                   choices=['blink', 'ripple', 'both'],
                   help='ROI glow, pond ripples, or both (default both)')
    g.add_argument('--ripple-speed', type=float, default=65.0)
    g.add_argument('--ripple-wavelength', type=float, default=20.0)
    g.add_argument('--ripple-rings', type=int, default=3)
    g.add_argument('--ripple-width', type=float, default=1.1)
    g.add_argument('--ripple-profile', default='line',
                   choices=['line', 'gaussian'],
                   help='hairline vector stroke (default) or soft glow')
    g.add_argument('--ripple-wash', type=float, default=0.3,
                   help='0 = full colour, 1 = white (default 0.3, pale)')
    g.add_argument('--ripple-opacity', type=float, default=0.55,
                   help='how solid the waves are, 0-1 (default 0.55)')
    g.add_argument('--mask-wash', type=float, default=0.45,
                   help='pastel the ROI masks toward white, 0-1 '
                        '(default 0.45)')
    g.add_argument('--preview-seconds', type=float, default=0.0,
                   help='render a short preview clip first (0 = straight to '
                        'the full render)')
    g.add_argument('--ripple-decay', type=float, default=0.6)
    g.add_argument('--ripple-lifetime', type=float, default=1.6)
    g.add_argument('--tau-rise', type=float, default=0.08)
    g.add_argument('--tau-decay', type=float, default=0.55)
    g.add_argument('--brightness', type=float, default=1.0)
    g.add_argument('--hide-inactive', action='store_true')
    g.add_argument('--tail', type=float, default=1.5)
    g.add_argument('--render-scale', type=float, default=1.0,
                   help='render at a fraction of full resolution (0.5 is ~4x '
                        'faster)')
    g.add_argument('--frame-step', type=int, default=1,
                   help='render every Nth frame; same duration, lower fps')
    g.add_argument('--encoder-preset', default='veryfast',
                   choices=['ultrafast', 'veryfast', 'medium', 'slow'])
    g.add_argument('--max-length', type=float, default=0.0,
                   help='max length of the RESULT in minutes — caps the MIDI '
                        'and the video together (0 = no cap). At 2x speed, 3 '
                        'covers 6 minutes of recording.')

    g = p.add_argument_group('video sync')
    g.add_argument('--mux', action='store_true', help='mux audio onto video')
    g.add_argument('--video')
    g.add_argument('--audio')
    g.add_argument('--offset', type=float, default=0.0)
    g.add_argument('--gain', type=float, default=0.0)
    g.add_argument('--fit', default='video', choices=['video', 'audio', 'shortest'])
    g.add_argument('--stretch', action='store_true')
    g.add_argument('--fade', type=float, default=0.0)
    g.add_argument('--midi', help='.mid/.json sidecar to check alignment against')
    return p


def main(argv=None) -> int:
    args = build_parser().parse_args(argv if argv is not None else sys.argv[1:])
    log = print

    if args.mux:
        if not (args.video and args.audio):
            log('--mux needs --video and --audio')
            return 2
        meta = av_sync.load_sidecar(args.midi) if args.midi else {}
        rep = av_sync.check_alignment(args.audio, args.video, meta)
        for w in rep['warnings']:
            log('! ' + w)
        out = args.out or os.path.splitext(args.video)[0] + '_synced.mp4'
        av_sync.mux(args.video, args.audio, out, offset=args.offset,
                    gain_db=args.gain, fit=args.fit,
                    stretch_to_video=args.stretch, fade_out=args.fade, log=log)
        return 0

    if not args.folder:
        log('give a suite2p folder (or use --mux). --help for options.')
        return 2

    rec = s2p_io.load_recording(folder=args.folder, mcmc_path=args.mcmc,
                                fs=args.fs, neuropil_coeff=args.neuropil,
                                log=log)
    log(f'{rec.n_cells} cells · {rec.duration:.1f}s · {rec.fs:.2f} Hz')

    result = an.analyse(
        rec, baseline_pct=args.baseline_pct, pitch_p_lo=args.pitch_lo,
        pitch_p_hi=args.pitch_hi, center_note=args.center,
        octaves=args.octaves, invert_pitch=args.invert,
        scale=args.scale, root=args.root, spks_threshold=args.threshold,
        min_kurtosis=args.min_kurtosis,
        max_event_rate=args.max_event_rate,
        drum_min_rate=args.drum_min_rate,
        kurtosis_excess=args.excess_kurtosis,
        drum_method=args.drum_method,
        drum_min_periodicity=args.periodicity,
        drum_min_prominence=args.prominence,
        drum_always_suggest=not args.no_suggest,
        max_drums=args.max_drums,
        bpm_lo=args.bpm_window[0], bpm_hi=args.bpm_window[1],
        corr_r_min=args.corr, corr_max_size=args.chord_size,
        n_chord_groups=args.chord_ensembles,
        n_melodic_ensembles=args.melodic_ensembles,
        n_chord_alternates=args.chord_alternates,
        n_melodic_alternates=args.melodic_alternates,
        melodic_method=args.melodic_split,
        max_cells_per_ensemble=args.max_per_ensemble,
        enable_drums=not args.no_drums, enable_chords=not args.no_chords,
        log=log)

    notes = an.build_notes(result, gate_seconds=args.gate,
                           chord_merge=args.merge,
                           chord_spread=not args.no_spread,
                           limit_seconds=(args.max_length * 60.0 * args.speed
                                          if args.max_length > 0 else 0.0),
                           log=log)
    out = args.out or os.path.join(rec.source_dir or '.', 'neuro2midi.mid')
    midi_out.write_midi(out, notes, bpm=args.bpm or result.bpm_suggested,
                        timing='realtime' if args.realtime else 'quantised',
                        grid=args.grid, strength=args.strength,
                        swing=args.swing, speed=args.speed,
                        track_mode=args.tracks, cells=result.cells, log=log)

    if args.render_video and args.preview_seconds > 0:
        from . import video_out as _vo
        prev = os.path.splitext(args.render_video)[0] + '_preview.mp4'
        log(f'-- preview: first {args.preview_seconds:g}s of video')
        _vo.render_blink_video(
            rec, result, prev, notes=notes, source=args.blink_source,
            style=args.style, bpm=args.bpm or result.bpm_suggested,
            speed=args.speed,
            timing='realtime' if args.realtime else 'quantised',
            grid=args.grid, strength=args.strength, swing=args.swing,
            ripple_speed=args.ripple_speed,
            ripple_wavelength=args.ripple_wavelength,
            ripple_rings=args.ripple_rings, ripple_width=args.ripple_width,
            ripple_profile=args.ripple_profile, ripple_wash=args.ripple_wash,
            ripple_opacity=args.ripple_opacity, mask_wash=args.mask_wash,
            ripple_decay=args.ripple_decay,
            ripple_lifetime=args.ripple_lifetime,
            tau_rise=args.tau_rise, tau_decay=args.tau_decay,
            gain=args.brightness, show_inactive=not args.hide_inactive,
            tail_seconds=args.tail,
            limit_minutes=(args.preview_seconds * args.speed) / 60.0, log=log)

    if args.render_video:
        from . import video_out
        video_out.render_blink_video(
            rec, result, args.render_video, notes=notes,
            source=args.blink_source, style=args.style,
            ripple_speed=args.ripple_speed,
            ripple_wavelength=args.ripple_wavelength,
            ripple_rings=args.ripple_rings, ripple_width=args.ripple_width,
            ripple_profile=args.ripple_profile, ripple_wash=args.ripple_wash,
            ripple_opacity=args.ripple_opacity, mask_wash=args.mask_wash,
            ripple_decay=args.ripple_decay,
            ripple_lifetime=args.ripple_lifetime,
            bpm=args.bpm or result.bpm_suggested, speed=args.speed,
            timing='realtime' if args.realtime else 'quantised',
            grid=args.grid, strength=args.strength, swing=args.swing,
            tau_rise=args.tau_rise, tau_decay=args.tau_decay,
            gain=args.brightness, show_inactive=not args.hide_inactive,
            tail_seconds=args.tail,
            limit_minutes=args.max_length * args.speed,
            render_scale=args.render_scale, frame_step=args.frame_step,
            encoder_preset=args.encoder_preset, log=log)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
