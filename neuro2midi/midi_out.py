"""
midi_out.py — Standard MIDI File writer (no external dependencies).

Writes a format-1 SMF that Ableton imports cleanly: one tempo map track plus
either three grouped instrument tracks, one track per chord group, or one
track per cell. Timing can follow the recording clock exactly or snap to a
musical grid with adjustable strength and swing.

A sidecar .json records every timing parameter so the video-sync step can line
the Ableton bounce back up with the imaging movie without guesswork.
"""

from __future__ import annotations

import json
import os
import struct
from dataclasses import asdict

import numpy as np

DRUM_CHANNEL = 9  # zero-based; "channel 10" in every DAW's UI

GRIDS = {
    '1/4':   1.0,
    '1/4T':  2.0 / 3.0,
    '1/8':   0.5,
    '1/8T':  1.0 / 3.0,
    '1/16':  0.25,
    '1/16T': 1.0 / 6.0,
    '1/32':  0.125,
}


# ── Low-level SMF encoding ───────────────────────────────────────────────────

def _vlq(value: int) -> bytes:
    """Variable-length quantity used for MIDI delta times."""
    value = max(0, int(value))
    out = bytearray([value & 0x7F])
    value >>= 7
    while value:
        out.insert(0, (value & 0x7F) | 0x80)
        value >>= 7
    return bytes(out)


def _meta(kind: int, payload: bytes) -> bytes:
    return bytes([0xFF, kind]) + _vlq(len(payload)) + payload


def _track_chunk(events: list) -> bytes:
    """events: list of (abs_tick, order, bytes). Deltas computed here."""
    events = sorted(events, key=lambda e: (e[0], e[1]))
    body = bytearray()
    last = 0
    for tick, _order, payload in events:
        body += _vlq(tick - last) + payload
        last = tick
    body += _vlq(0) + _meta(0x2F, b'')  # end of track
    return b'MTrk' + struct.pack('>I', len(body)) + bytes(body)


def _name_event(name: str) -> bytes:
    return _meta(0x03, name.encode('latin-1', 'replace')[:120])


# ── Timing ───────────────────────────────────────────────────────────────────

def quantise_beats(beats: float, grid: str = '1/16', strength: float = 1.0,
                   swing: float = 0.0) -> float:
    """
    Snap a position in beats to `grid`. `strength` 0..1 blends between the
    original and the snapped position; `swing` 0..1 pushes every second grid
    step toward a triplet feel.
    """
    step = GRIDS.get(grid, 0.25)
    idx = round(beats / step)
    snapped = idx * step
    if swing > 0 and idx % 2 == 1:
        snapped += swing * (step / 3.0)
    return beats + float(np.clip(strength, 0.0, 1.0)) * (snapped - beats)


def seconds_to_beats(t: float, bpm: float, speed: float = 1.0) -> float:
    """Recording seconds → beats, after dividing by the video playback speed."""
    return (float(t) / max(1e-9, speed)) * (bpm / 60.0)


# ── Main writer ──────────────────────────────────────────────────────────────

def write_midi(path: str, notes: list, *,
               bpm: float = 120.0,
               ticks_per_beat: int = 480,
               timing: str = 'quantised',      # 'quantised' | 'realtime'
               grid: str = '1/16',
               strength: float = 1.0,
               swing: float = 0.0,
               speed: float = 1.0,
               track_mode: str = 'grouped',    # 'grouped'|'per_group'|'per_cell'
               cells: list | None = None,
               time_sig: tuple = (4, 4),
               min_note_ticks: int = 12,
               log=print) -> dict:
    """
    Write `notes` (list of analysis.NoteEvent) to a .mid file.
    Returns a metadata dict (also written next to the file as .json).
    """
    if not notes:
        raise ValueError('No notes to write — select some cells first.')

    bpm = float(bpm) if bpm and bpm > 0 else 120.0
    quantised = str(timing).lower().startswith('quant')

    # ── group notes into tracks ──
    buckets: dict[str, list] = {}

    def bucket_for(nv):
        if track_mode == 'per_cell':
            if nv.track == 'drums':
                return f'Cell {nv.cell} · drum'
            return f'Cell {nv.cell}'
        if track_mode == 'per_group':
            if nv.track == 'drums':
                return 'Drums'
            # build_notes already worked out the destination name, including
            # whether this voice is a primary or an alternate
            if nv.label:
                return nv.label
            if nv.track == 'chords':
                return f'Chord {nv.group + 1}'
            return f'Melody {nv.group + 1}' if nv.group >= 0 else 'Melody'
        return {'drums': 'Drums', 'chords': 'Chords'}.get(nv.track, 'Melody')

    for nv in notes:
        buckets.setdefault(bucket_for(nv), []).append(nv)

    # stable, musical track order
    def sort_key(name):
        head = 0 if name.startswith('Drums') or name.endswith('drum') else (
            1 if name.startswith('Chord') else 2)
        if ' alt ' in name:      # alternates sort after their primaries
            head += 0.5
        # "Melody 10" must sort after "Melody 2", not between 1 and 2
        trailing = name.rsplit(' ', 1)[-1]
        return (head, name.rsplit(' ', 1)[0] if trailing.isdigit() else name,
                int(trailing) if trailing.isdigit() else 0)

    names = sorted(buckets.keys(), key=sort_key)

    # ── channel assignment ──
    channels = {}
    free = [c for c in range(16) if c != DRUM_CHANNEL]
    ci = 0
    for name in names:
        is_drum = all(nv.track == 'drums' for nv in buckets[name])
        if is_drum:
            channels[name] = DRUM_CHANNEL
        else:
            channels[name] = free[ci % len(free)]
            ci += 1

    # ── tempo map track ──
    num, den = time_sig
    tempo_us = int(round(60_000_000.0 / bpm))
    meta_events = [
        (0, 0, _name_event('neuro2midi')),
        (0, 1, _meta(0x51, struct.pack('>I', tempo_us)[1:])),
        (0, 2, _meta(0x58, bytes([int(num),
                                  int(np.log2(max(1, den))), 24, 8]))),
    ]
    chunks = [_track_chunk(meta_events)]

    total_ticks = 0
    written = 0
    merged = 0
    kept_per_track = {}
    for name in names:
        ch = channels[name]

        # ── place every note on the tick grid ──
        placed = []
        for nv in buckets[name]:
            b = seconds_to_beats(nv.time, bpm, speed)
            if quantised:
                b = quantise_beats(b, grid, strength, swing)
            start = int(round(max(0.0, b) * ticks_per_beat))
            d_beats = seconds_to_beats(nv.duration, bpm, speed)
            length = max(min_note_ticks, int(round(d_beats * ticks_per_beat)))
            placed.append({'start': start, 'end': start + length,
                           'pitch': int(np.clip(nv.pitch, 0, 127)),
                           'vel': int(np.clip(nv.velocity, 1, 127))})

        # ── resolve same-pitch overlaps ──
        # A note that is still sounding when the same pitch retriggers would
        # leave a stuck or truncated note in the DAW, so each note is clipped
        # to the next attack of its own pitch. Notes that quantisation has
        # collapsed onto the same tick merge into one, keeping the louder
        # velocity rather than double-triggering.
        by_pitch = {}
        for nt in placed:
            by_pitch.setdefault(nt['pitch'], []).append(nt)

        keep = []
        for pitch, group in by_pitch.items():
            group.sort(key=lambda n: n['start'])
            prev = None
            for nt in group:
                if prev is not None and nt['start'] <= prev['start']:
                    prev['vel'] = max(prev['vel'], nt['vel'])
                    prev['end'] = max(prev['end'], nt['end'])
                    merged += 1
                    continue
                if prev is not None and prev['end'] > nt['start']:
                    prev['end'] = max(prev['start'] + 1, nt['start'])
                keep.append(nt)
                prev = nt

        events = [(0, 0, _name_event(name))]
        for nt in keep:
            end = max(nt['start'] + 1, nt['end'])
            # order 0 = note-off, 1 = note-on, so anything landing on the same
            # tick releases before it re-attacks
            events.append((nt['start'], 1,
                           bytes([0x90 | ch, nt['pitch'], nt['vel']])))
            events.append((end, 0, bytes([0x80 | ch, nt['pitch'], 0])))
            total_ticks = max(total_ticks, end)
            written += 1
        kept_per_track[name] = len(keep)
        chunks.append(_track_chunk(events))

    header = b'MThd' + struct.pack('>IHHH', 6, 1, len(chunks), ticks_per_beat)
    with open(path, 'wb') as fh:
        fh.write(header)
        for c in chunks:
            fh.write(c)

    beats_total = total_ticks / ticks_per_beat
    meta = {
        'file': os.path.basename(path),
        'bpm': bpm,
        'ticks_per_beat': ticks_per_beat,
        'timing': 'quantised' if quantised else 'realtime',
        'grid': grid if quantised else None,
        'quantise_strength': strength if quantised else None,
        'swing': swing if quantised else None,
        'playback_speed': speed,
        'time_signature': [int(num), int(den)],
        'track_mode': track_mode,
        'tracks': [{'name': n, 'channel': channels[n],
                    'notes': kept_per_track.get(n, 0)} for n in names],
        'n_notes': written,
        'merged_duplicates': merged,
        'length_beats': round(beats_total, 4),
        'length_seconds_audio': round(beats_total * 60.0 / bpm, 4),
        'length_seconds_recording': round(beats_total * 60.0 / bpm * speed, 4),
        'bars_4_4': round(beats_total / 4.0, 2),
    }
    if cells:
        meta['cell_map'] = [
            {'cell': c.index, 'roi': c.roi_id, 'role': c.role,
             'pitch': c.sounding_pitch, 'label': c.label, 'group': c.group,
             'baseline_F': round(float(c.baseline), 3),
             'bpm': round(float(c.bpm), 2),
             'periodicity': round(float(c.periodicity), 3)}
            for c in cells if c.role != 'off']

    side = os.path.splitext(path)[0] + '.json'
    with open(side, 'w') as fh:
        json.dump(meta, fh, indent=2)

    log(f'wrote {written} notes across {len(names)} track(s) → '
        f'{os.path.basename(path)}'
        + (f' ({merged} duplicates merged by quantisation)' if merged else ''))
    log(f'  {bpm:.1f} BPM · {meta["bars_4_4"]:.1f} bars · '
        f'{meta["length_seconds_audio"]:.1f}s of audio '
        f'({meta["timing"]}{", " + grid if quantised else ""})')
    log(f'  timing sidecar → {os.path.basename(side)}')
    return meta
