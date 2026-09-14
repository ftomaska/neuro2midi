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
    g.add_argument('--periodicity', type=float, default=0.55,
                   help='min periodicity for a cell to become a drum')
    g.add_argument('--max-drums', type=int, default=6)
    g.add_argument('--bpm-window', nargs=2, type=float, default=[70.0, 160.0])
    g.add_argument('--corr', type=float, default=0.5,
                   help='min correlation for chord grouping')
    g.add_argument('--chord-size', type=int, default=4)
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
        drum_min_periodicity=args.periodicity, max_drums=args.max_drums,
        bpm_lo=args.bpm_window[0], bpm_hi=args.bpm_window[1],
        corr_r_min=args.corr, corr_max_size=args.chord_size,
        enable_drums=not args.no_drums, enable_chords=not args.no_chords,
        log=log)

    notes = an.build_notes(result, gate_seconds=args.gate,
                           chord_merge=args.merge,
                           chord_spread=not args.no_spread, log=log)
    out = args.out or os.path.join(rec.source_dir or '.', 'neuro2midi.mid')
    midi_out.write_midi(out, notes, bpm=args.bpm or result.bpm_suggested,
                        timing='realtime' if args.realtime else 'quantised',
                        grid=args.grid, strength=args.strength,
                        swing=args.swing, speed=args.speed,
                        track_mode=args.tracks, cells=result.cells, log=log)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
