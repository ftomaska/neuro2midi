"""
av_sync.py — lay the Ableton bounce back over the imaging video.

The alignment contract is simple, and it is what makes this step reliable:

    MIDI beat 0 == recording time 0.

Every note is written at its absolute position in the recording (divided by the
playback-speed factor used for the video render), so a bounce that starts at
bar 1 with no count-in already lines up at offset 0. The sidecar JSON written
next to the .mid carries the speed factor and expected audio length, so this
module can check the bounce actually matches and warn when it does not.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess

AUDIO_EXTS = ('.wav', '.aif', '.aiff', '.flac', '.mp3', '.m4a', '.ogg')
VIDEO_EXTS = ('.mp4', '.mov', '.avi', '.mkv', '.webm')


def find_ffmpeg() -> str | None:
    """System ffmpeg first, then the binary imageio-ffmpeg ships with."""
    exe = shutil.which('ffmpeg')
    if exe:
        return exe
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        return None


def _run(cmd: list) -> subprocess.CompletedProcess:
    return subprocess.run(cmd, capture_output=True, text=True,
                          encoding='utf-8', errors='replace')


_DUR_RE = re.compile(r'Duration:\s*(\d+):(\d\d):(\d\d(?:\.\d+)?)')


def probe_duration(path: str, ffmpeg: str | None = None) -> float | None:
    """Seconds, parsed from ffmpeg's own banner (no ffprobe required)."""
    ffmpeg = ffmpeg or find_ffmpeg()
    if not ffmpeg or not os.path.isfile(path):
        return None
    res = _run([ffmpeg, '-hide_banner', '-i', path])
    m = _DUR_RE.search(res.stderr or '')
    if not m:
        return None
    h, mi, s = m.groups()
    return int(h) * 3600 + int(mi) * 60 + float(s)


def load_sidecar(midi_or_json: str) -> dict:
    """Read the timing sidecar written alongside a .mid."""
    path = midi_or_json
    if path.lower().endswith('.mid') or path.lower().endswith('.midi'):
        path = os.path.splitext(path)[0] + '.json'
    if not os.path.isfile(path):
        return {}
    try:
        with open(path) as fh:
            return json.load(fh)
    except Exception:
        return {}


def load_video_sidecar(video_path: str) -> dict:
    """Read the render metadata written next to a rendered .mp4, if present."""
    side = os.path.splitext(video_path)[0] + '.json'
    if not os.path.isfile(side):
        return {}
    try:
        with open(side) as fh:
            data = json.load(fh)
        return data if 'frames' in data or 'style' in data else {}
    except Exception:
        return {}


def check_alignment(audio_path: str, video_path: str, meta: dict,
                    ffmpeg: str | None = None,
                    video_meta: dict | None = None) -> dict:
    """
    Compare the bounce against what the MIDI export predicted.
    Returns a report dict; `warnings` is a list of human-readable strings.

    A video rendered with a preview limit is SHORTER than the bounce on
    purpose. Both still start at recording time 0, so the overlap is simply
    the first N minutes and a length difference is expected, not a fault.
    """
    ffmpeg = ffmpeg or find_ffmpeg()
    a = probe_duration(audio_path, ffmpeg)
    v = probe_duration(video_path, ffmpeg)
    if video_meta is None:
        video_meta = load_video_sidecar(video_path)
    is_clip = bool(video_meta.get('is_clip'))
    expected = meta.get('length_seconds_audio')
    report = {'audio_duration': a, 'video_duration': v,
              'expected_audio': expected, 'ratio': None,
              'is_clip': is_clip, 'warnings': []}

    if a and expected:
        ratio = a / expected
        report['ratio'] = round(ratio, 4)
        if abs(ratio - 1.0) > 0.05:
            report['warnings'].append(
                f'Bounce is {a:.1f}s but the MIDI spans {expected:.1f}s '
                f'({ratio:.2f}x). Check the Ableton tempo is '
                f'{meta.get("bpm", "?")} BPM and that you exported from bar 1.')
    if a and v and abs(a - v) > 1.0:
        if is_clip and a > v:
            report['warnings'].append(
                f'Video is a {v:.1f}s preview clip of a {a:.1f}s bounce — '
                f'the first {v:.1f}s of audio will be used. This is expected.')
        elif is_clip and a < v:
            report['warnings'].append(
                f'Bounce ({a:.1f}s) is SHORTER than the preview clip '
                f'({v:.1f}s) — the tail of the video will be silent.')
        else:
            report['warnings'].append(
                f'Audio ({a:.1f}s) and video ({v:.1f}s) differ by '
                f'{abs(a - v):.1f}s — the tail will be cut or padded.')
    if not a:
        report['warnings'].append(f'Could not read a duration from {os.path.basename(audio_path)}.')
    if not v:
        report['warnings'].append(f'Could not read a duration from {os.path.basename(video_path)}.')
    return report


def _atempo_chain(factor: float) -> list:
    """ffmpeg's atempo only accepts 0.5–2.0 per instance; chain as needed."""
    out, f = [], float(factor)
    if f <= 0:
        return ['atempo=1.0']
    while f < 0.5:
        out.append('atempo=0.5')
        f /= 0.5
    while f > 2.0:
        out.append('atempo=2.0')
        f /= 2.0
    out.append(f'atempo={f:.6f}')
    return out


def mux(video_path: str, audio_path: str, out_path: str, *,
        offset: float = 0.0,
        gain_db: float = 0.0,
        fit: str = 'shortest',        # 'shortest' | 'video' | 'audio'
        stretch_to_video: bool = False,
        fade_out: float = 0.0,
        reencode_video: bool = False,
        ffmpeg: str | None = None,
        log=print) -> str:
    """
    Mux `audio_path` onto `video_path`.

    offset  > 0  delays the audio by that many seconds
            < 0  trims that much off the head of the audio
    fit     'shortest' ends at whichever runs out first; 'video' holds the
            video length (padding the audio with silence); 'audio' keeps the
            whole bounce, freezing on the last video frame.
    stretch_to_video time-stretches the bounce to exactly match the video.
    """
    ffmpeg = ffmpeg or find_ffmpeg()
    if not ffmpeg:
        raise RuntimeError(
            'ffmpeg not found. Install it, or `pip install imageio-ffmpeg`.')
    for p, what in ((video_path, 'video'), (audio_path, 'audio')):
        if not os.path.isfile(p):
            raise FileNotFoundError(f'{what} file not found: {p}')

    v_dur = probe_duration(video_path, ffmpeg)
    a_dur = probe_duration(audio_path, ffmpeg)

    cmd = [ffmpeg, '-y', '-hide_banner', '-loglevel', 'error']

    # video input (optionally looping its last frame for fit='audio')
    cmd += ['-i', video_path]

    # audio input, with head-trim for negative offsets
    if offset < 0:
        cmd += ['-ss', f'{abs(offset):.6f}']
    elif offset > 0:
        cmd += ['-itsoffset', f'{offset:.6f}']
    cmd += ['-i', audio_path]

    filters = []
    if stretch_to_video and v_dur and a_dur and a_dur > 0:
        factor = a_dur / v_dur      # >1 means speed the audio up
        filters += _atempo_chain(factor)
        log(f'stretching audio by {1 / factor:.4f}x to match video length')
    if abs(gain_db) > 1e-6:
        filters.append(f'volume={gain_db:.2f}dB')
    if offset > 0:
        # itsoffset alone can leave a negative-timestamp gap; pad the head
        filters.append('apad=pad_dur=0')
    if fit == 'video' and v_dur:
        filters.append('apad')
        if fade_out > 0:
            filters.append(f'afade=t=out:st={max(0, v_dur - fade_out):.3f}:'
                           f'd={fade_out:.3f}')
    elif fade_out > 0 and a_dur:
        filters.append(f'afade=t=out:st={max(0, a_dur - fade_out):.3f}:'
                       f'd={fade_out:.3f}')

    cmd += ['-map', '0:v:0', '-map', '1:a:0']
    if filters:
        cmd += ['-af', ','.join(filters)]

    cmd += ['-c:v', 'libx264', '-pix_fmt', 'yuv420p', '-crf', '18'] \
        if reencode_video else ['-c:v', 'copy']
    cmd += ['-c:a', 'aac', '-b:a', '320k', '-ar', '48000']

    if fit == 'shortest':
        cmd += ['-shortest']
    elif fit == 'video' and v_dur:
        cmd += ['-t', f'{v_dur:.3f}']
    # fit == 'audio': let it run; the video stream simply ends early

    cmd += [out_path]

    if fit == 'video' and v_dur and a_dur and a_dur > v_dur + 0.5:
        log(f'clipping the overlap: keeping the first {v_dur:.1f}s of a '
            f'{a_dur:.1f}s bounce (both start at the same origin)')
    log('ffmpeg: ' + ' '.join(os.path.basename(c) if os.path.sep in c else c
                              for c in cmd[1:]))
    res = _run(cmd)
    if res.returncode != 0:
        tail = (res.stderr or '').strip().splitlines()[-6:]
        raise RuntimeError('ffmpeg failed:\n' + '\n'.join(tail))
    if not os.path.isfile(out_path):
        raise RuntimeError('ffmpeg reported success but wrote no file.')

    out_dur = probe_duration(out_path, ffmpeg)
    log(f'wrote {os.path.basename(out_path)}'
        + (f' ({out_dur:.1f}s)' if out_dur else ''))
    return out_path
