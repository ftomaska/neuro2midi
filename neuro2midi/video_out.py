"""
video_out.py — render the selected cells blinking over the mean projection.

Same idea as roi-blink-overlay, with two differences that matter here:

  * only cells that are actually playing appear, coloured by the part they
    play — so what you watch is what you hear;
  * blinks can be driven by the exported NOTES rather than the raw calcium
    events. That is the important one: once the MIDI is quantised, its notes
    no longer sit at the original event times, so a video blinking on raw
    events would visibly drift against the music. Driving both from the same
    note list keeps them locked.

Frame rate is `fs × playback_speed`, the same factor the MIDI export uses, so
the rendered video and the Ableton bounce are the same length by construction.
"""

from __future__ import annotations

import os

import numpy as np

from . import colours, midi_out

# roi_blink_overlay's kernel, when it is importable — identical maths either way
try:  # pragma: no cover
    from roi_blink_overlay import build_kernel as _rbo_build_kernel
except Exception:
    _rbo_build_kernel = None


def build_kernel(tau_rise: float, tau_decay: float, fps: float) -> np.ndarray:
    """Double-exponential GECI kernel, peak-normalised."""
    if _rbo_build_kernel is not None:
        return _rbo_build_kernel(tau_rise, tau_decay, fps)
    dt = 1.0 / fps
    t = np.arange(0, 5 * max(tau_rise, tau_decay) + dt, dt)
    kern = np.clip(np.exp(-t / tau_decay) - np.exp(-t / tau_rise), 0, None)
    if kern.max() > 0:
        kern /= kern.max()
    return kern.astype(np.float32)


def note_times_recording(notes, *, bpm: float, speed: float = 1.0,
                         timing: str = 'quantised', grid: str = '1/16',
                         strength: float = 1.0, swing: float = 0.0):
    """
    Where each note actually lands, expressed back in RECORDING seconds.

    A note is quantised in beats, which is musical time; multiplying back out
    by the speed factor returns it to the imaging clock, which is what the
    video is indexed by.
    """
    quantised = str(timing).lower().startswith('quant')
    out = []
    for n in notes:
        b = midi_out.seconds_to_beats(n.time, bpm, speed)
        if quantised:
            b = midi_out.quantise_beats(b, grid, strength, swing)
        t_rec = max(0.0, b) * 60.0 / bpm * speed
        out.append((t_rec, int(n.cell), float(n.velocity) / 127.0))
    return out


def _impulse_traces(stamps, n_cells, n_frames, fs, kern, gain=1.0):
    """Stamp each blink onto its cell's row, then convolve with the kernel."""
    from scipy.signal import fftconvolve

    raw = np.zeros((n_cells, n_frames), dtype=np.float32)
    for t, cell, amp in stamps:
        if not (0 <= cell < n_cells):
            continue
        f = int(round(t * fs))
        if 0 <= f < n_frames:
            raw[cell, f] = max(raw[cell, f], amp)

    traces = np.zeros_like(raw)
    for i, row in enumerate(raw):
        if row.any():
            traces[i] = fftconvolve(row, kern, mode='full')[:n_frames]
    return np.clip(traces * gain, 0.0, 1.0)


def render_blink_video(rec, result, output_path: str, *,
                       notes=None,
                       source: str = 'notes',        # 'notes' | 'events'
                       bpm: float = 120.0,
                       speed: float = 2.0,
                       timing: str = 'quantised',
                       grid: str = '1/16',
                       strength: float = 1.0,
                       swing: float = 0.0,
                       tau_rise: float = 0.08,
                       tau_decay: float = 0.55,
                       gain: float = 1.0,
                       alpha_max: float = 0.9,
                       contrast=(0.1, 99.9),
                       base_dim: float = 0.55,
                       show_inactive: bool = True,
                       tail_seconds: float = 1.5,
                       quality: int = 8,
                       progress_cb=None,
                       cancel_event=None,
                       log=print) -> dict:
    """
    Write an MP4 of the playing cells blinking over the mean projection.

    source='notes'  blink on the exported notes (locked to the music)
    source='events' blink on the raw calcium events (true to the recording)
    """
    try:
        import imageio
    except ImportError as exc:
        raise RuntimeError(
            'imageio is needed to render video: pip install "imageio[ffmpeg]" '
            'imageio-ffmpeg') from exc

    def prog(frac, msg):
        if progress_cb:
            progress_cb(frac, msg)

    def cancelled():
        return cancel_event is not None and cancel_event.is_set()

    if rec.mean_img is None:
        raise ValueError('No mean projection in ops.npy — cannot render.')

    cells = result.cells
    playing = [c for c in cells if c.role != 'off']
    if not playing:
        raise ValueError('No cells are playing — nothing to render.')

    fs = rec.fs
    prog(0.01, 'Preparing…')

    # ── background ──
    im = np.asarray(rec.mean_img, dtype=np.float32)
    lo, hi = np.percentile(im, contrast)
    base = np.clip((im - lo) / max(hi - lo, 1e-6), 0.0, 1.0) * base_dim
    Ly, Lx = base.shape
    base_flat = np.repeat(base.reshape(-1, 1), 3, axis=1).astype(np.float32)

    # faint outline of the cells that are not playing, for context
    if show_inactive:
        off_rgb = np.array(colours.OFF_RGB, dtype=np.float32) / 255.0
        for c in cells:
            if c.role != 'off':
                continue
            idx = _pixels(rec, c.index, Ly, Lx)
            if len(idx):
                base_flat[idx] = 0.82 * base_flat[idx] + 0.18 * off_rgb

    # ── which cells blink, when ──
    n_cells = rec.n_cells
    n_frames = rec.n_frames + int(round(max(0.0, tail_seconds) * fs))
    kern = build_kernel(tau_rise, tau_decay, fs)

    if source == 'notes':
        if not notes:
            raise ValueError('source="notes" needs the exported note list.')
        stamps = note_times_recording(notes, bpm=bpm, speed=speed,
                                      timing=timing, grid=grid,
                                      strength=strength, swing=swing)
        log(f'blinking on {len(stamps)} notes '
            f'({"quantised " + grid if timing.startswith("quant") else "real time"})')
    else:
        stamps = []
        for c in playing:
            ev = result.events[c.index]
            am = result.amps[c.index]
            for k, t in enumerate(ev):
                stamps.append((float(t), c.index,
                               float(am[k]) if k < len(am) else 1.0))
        log(f'blinking on {len(stamps)} calcium events')

    playing_idx = {c.index for c in playing}
    stamps = [s for s in stamps if s[1] in playing_idx]
    traces = _impulse_traces(stamps, n_cells, n_frames, fs, kern, gain)

    # ── colours and pixel masks for the playing cells only ──
    prog(0.05, 'Building ROI masks…')
    plo, phi = colours.melodic_pitch_range(cells)
    mask_idx, cmap, rows = [], [], []
    for c in playing:
        idx = _pixels(rec, c.index, Ly, Lx)
        if not len(idx):
            continue
        mask_idx.append(idx)
        cmap.append(np.array(colours.cell_colour(c, plo, phi),
                             dtype=np.float32) / 255.0)
        rows.append(c.index)
    if not mask_idx:
        raise ValueError('Playing cells have no pixels in stat.npy.')

    all_idx = np.concatenate(mask_idx)
    owner = np.concatenate([np.full(len(m), k, dtype=np.int32)
                            for k, m in enumerate(mask_idx)])
    cmap = np.stack(cmap)
    sel = traces[np.array(rows)]        # [n_playing x n_frames]

    # ── write ──
    fps_out = fs * speed
    writer = imageio.get_writer(output_path, fps=fps_out, quality=quality,
                                macro_block_size=None, codec='libx264',
                                pixelformat='yuv420p')
    log(f'{n_frames} frames @ {fps_out:.2f} fps → '
        f'{n_frames / fps_out:.1f}s of video, {len(mask_idx)} cells')
    step = max(1, n_frames // 200)
    try:
        for f in range(n_frames):
            if cancelled():
                writer.close()
                raise InterruptedError('Cancelled.')
            if f % step == 0:
                prog(0.05 + 0.95 * f / n_frames,
                     f'Frame {f + 1}/{n_frames}')

            alpha = np.minimum(1.0, alpha_max * sel[:, f])
            px_a = alpha[owner]
            live = px_a > 0.004
            frame = base_flat.copy()
            if live.any():
                i = all_idx[live]
                a = px_a[live, None]
                frame[i] = (1 - a) * frame[i] + a * cmap[owner[live]]
            writer.append_data(
                (frame.reshape(Ly, Lx, 3) * 255).clip(0, 255).astype(np.uint8))
        writer.close()
    except Exception:
        try:
            writer.close()
        except Exception:
            pass
        raise

    prog(1.0, 'Done')
    meta = {'file': os.path.basename(output_path), 'frames': n_frames,
            'fps': round(fps_out, 4), 'speed': speed,
            'duration_seconds': round(n_frames / fps_out, 3),
            'cells_rendered': len(mask_idx), 'source': source,
            'blinks': len(stamps)}
    log(f'wrote {os.path.basename(output_path)} '
        f'({meta["duration_seconds"]:.1f}s)')
    return meta


def _pixels(rec, cell_index, Ly, Lx):
    """Flat pixel indices for one cell, clipped to the image."""
    try:
        s = rec.stat[cell_index]
        y = np.clip(np.asarray(s['ypix']).astype(int), 0, Ly - 1)
        x = np.clip(np.asarray(s['xpix']).astype(int), 0, Lx - 1)
        return np.ravel_multi_index((y, x), (Ly, Lx))
    except Exception:
        return np.zeros(0, dtype=np.int64)
