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


class _RippleField:
    """
    Expanding concentric wavefronts, one set per firing cell — a pebble
    dropped into the field of view.

    Each cell's centroid is fixed, so the distance-from-centre map inside its
    maximum reach is computed once and reused for every ripple that cell ever
    emits. That cache is what makes this affordable: per frame we only
    evaluate a ring profile over a cached array, never recompute geometry.
    """

    def __init__(self, shape, centroids, *, speed=90.0, width=4.0,
                 wavelength=18.0, n_rings=3, decay=0.55, lifetime=1.6,
                 amp_scales_reach=True, max_active=160,
                 max_cached_cells=150, profile='line', opacity=1.0):
        self.Ly, self.Lx = shape
        self.centroids = centroids
        self.speed = float(speed)
        self.width = max(0.8, float(width))
        self.wavelength = max(2.0, float(wavelength))
        self.n_rings = max(1, int(n_rings))
        self.decay = max(1e-3, float(decay))
        self.lifetime = max(0.05, float(lifetime))
        self.amp_scales_reach = amp_scales_reach
        self.max_active = int(max_active)
        self.max_cached_cells = int(max_cached_cells)
        self.profile = profile
        self.opacity = float(np.clip(opacity, 0.0, 1.0))
        self._lut = None
        self._band = None

        # furthest a wavefront can travel before it is culled
        self.r_max = (self.speed * self.lifetime
                      + self.n_rings * self.wavelength + 4.0)
        self._cache = {}

    def _geometry(self, cell):
        """
        Pixels around this cell, sorted by distance from its centre.

        A wavefront only touches a thin annulus — a few pixels either side of
        the current radius — but that annulus moves outward every frame.
        Storing the neighbourhood ONCE in distance order means each frame can
        binary-search the band it needs and touch only those pixels, instead
        of evaluating a ring profile across the whole bounding box. For a
        150px radius that is a few thousand pixels rather than ~180,000.
        """
        hit = self._cache.get(cell)
        if hit is not None:
            return hit
        cy, cx = self.centroids[cell]
        rad = int(np.ceil(self.r_max)) + 2
        y0, y1 = max(0, int(cy) - rad), min(self.Ly, int(cy) + rad + 1)
        x0, x1 = max(0, int(cx) - rad), min(self.Lx, int(cx) + rad + 1)
        if y1 <= y0 or x1 <= x0:
            hit = (None, None)
        else:
            yy = np.arange(y0, y1, dtype=np.float32)[:, None] - cy
            xx = np.arange(x0, x1, dtype=np.float32)[None, :] - cx
            dist = np.sqrt(yy * yy + xx * xx).ravel()
            flat = (np.arange(y0, y1)[:, None] * self.Lx
                    + np.arange(x0, x1)[None, :]).ravel()
            order = np.argsort(dist)
            hit = (dist[order].astype(np.float32),
                   flat[order].astype(np.int32))
        if len(self._cache) < self.max_cached_cells:
            self._cache[cell] = hit
        return hit

    def reach(self, amp: float) -> float:
        """Stronger events throw their wave further."""
        return self.lifetime * (0.45 + 0.55 * float(np.clip(amp, 0, 1))) \
            if self.amp_scales_reach else self.lifetime

    def load(self, stamps):
        """Sort the wavefronts once so playback can sweep through them."""
        stamps = sorted(stamps, key=lambda s: s[0])
        self._t0 = np.array([s[0] for s in stamps], dtype=np.float64)
        self._cell = [int(s[1]) for s in stamps]
        self._amp = [float(s[2]) for s in stamps]
        self._lo = 0           # first ripple that might still be alive
        return len(stamps)

    def draw(self, rgb_flat, t, colour_map):
        """Add every ripple alive at time `t` onto the [H*W, 3] float image."""
        if getattr(self, '_t0', None) is None or not len(self._t0):
            return
        # Frames advance monotonically, so the window of live ripples only
        # ever slides forward — no need to rescan the whole event list.
        while (self._lo < len(self._t0)
               and t - self._t0[self._lo] > self.lifetime):
            self._lo += 1
        hi = int(np.searchsorted(self._t0, t, side='right'))

        live = []
        for i in range(self._lo, hi):
            age = t - self._t0[i]
            amp = self._amp[i]
            if age > self.reach(amp):
                continue
            env = amp * float(np.exp(-age / self.decay))
            if env < 0.008:
                continue
            live.append((env, age, self._cell[i], amp))
        if not live:
            return
        # under heavy firing, keep the strongest waves rather than all of them
        if len(live) > self.max_active:
            live.sort(key=lambda x: -x[0])
            live = live[:self.max_active]

        band = self.band                 # beyond this the stroke is nothing
        for env, age, cell, amp in live:
            dist, flat = self._geometry(cell)
            if dist is None:
                continue
            col = colour_map[cell]
            front = self.speed * age
            for k in range(self.n_rings):
                r_k = front - k * self.wavelength
                if r_k < 0:
                    break
                lo = int(np.searchsorted(dist, r_k - band, side='left'))
                hi = int(np.searchsorted(dist, r_k + band, side='right'))
                if hi <= lo:
                    continue
                d = dist[lo:hi] - r_k
                lobe = self._profile(d) * (env * self.opacity / (1.0 + k))
                idx = flat[lo:hi]
                tile = rgb_flat[idx]
                # screen-blend, so overlapping waves build up without clipping
                rgb_flat[idx] = tile + (1.0 - tile) * lobe[:, None] * col[None, :]

    @property
    def band(self):
        """Half-width of the stroke — how far from the crest it still paints."""
        if self._band is None:
            self._band = (self.width if self.profile == 'line'
                          else 3.0 * self.width)
        return self._band

    def _profile(self, d):
        """
        Ring cross-section, from a lookup table rather than exp() per pixel.

        'line'      a triangular kernel one `width` wide — the anti-aliased
                    hairline a vector renderer would draw, crisp at the crest
                    and gone within a pixel or two.
        'gaussian'  a soft glow, several pixels of falloff either side.
        """
        if self._lut is None:
            n = 512
            xs = np.linspace(0.0, self.band, n, dtype=np.float32)
            if self.profile == 'line':
                lut = np.clip(1.0 - xs / max(1e-6, self.width), 0.0, 1.0)
                lut = lut ** 0.75      # slight lift so a 1px stroke still reads
            else:
                lut = np.exp(-(xs * xs) / (2.0 * self.width * self.width))
            self._lut = lut.astype(np.float32)
            self._lut_scale = (n - 1) / self.band
        i = np.abs(d) * self._lut_scale
        np.clip(i, 0, len(self._lut) - 1, out=i)
        return self._lut[i.astype(np.int32)]


def render_blink_video(rec, result, output_path: str, *,
                       notes=None,
                       source: str = 'notes',        # 'notes' | 'events'
                       style: str = 'both',          # 'blink'|'ripple'|'both'
                       ripple_speed: float = 65.0,
                       ripple_width: float = 1.1,
                       ripple_wavelength: float = 18.0,
                       ripple_rings: int = 3,
                       ripple_decay: float = 0.55,
                       ripple_lifetime: float = 1.6,
                       ripple_amp_reach: bool = True,
                       ripple_profile: str = 'line',
                       ripple_wash: float = 0.3,
                       ripple_opacity: float = 0.55,
                       mask_wash: float = 0.45,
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
                       limit_minutes: float = 0.0,
                       quality: int = 8,
                       render_scale: float = 1.0,
                       encoder_preset: str = 'veryfast',
                       frame_step: int = 1,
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

    # Rendering at reduced resolution is the cheapest real speed-up: cost is
    # roughly proportional to pixel count. Every spatial quantity scales with
    # it, so the picture is the same, just smaller.
    sc = float(np.clip(render_scale, 0.1, 1.0))
    if sc < 0.999:
        from PIL import Image as _Im
        h0, w0 = base.shape
        nh, nw = max(2, int(round(h0 * sc))), max(2, int(round(w0 * sc)))
        base = np.asarray(_Im.fromarray(base).resize((nw, nh), _Im.BILINEAR),
                          dtype=np.float32)
        ripple_speed *= sc
        ripple_wavelength *= sc
        ripple_width = max(0.8, ripple_width * sc)
        log(f'rendering at {sc:.2f}x scale → {nw}x{nh}')
    Ly, Lx = base.shape
    base_flat = np.repeat(base.reshape(-1, 1), 3, axis=1).astype(np.float32)

    # faint outline of the cells that are not playing, for context
    if show_inactive:
        off_rgb = np.array(colours.OFF_RGB, dtype=np.float32) / 255.0
        for c in cells:
            if c.role != 'off':
                continue
            idx = _pixels(rec, c.index, Ly, Lx, sc)
            if len(idx):
                base_flat[idx] = 0.82 * base_flat[idx] + 0.18 * off_rgb

    # ── which cells blink, when ──
    n_cells = rec.n_cells
    # A preview limit cuts the render short so you are not waiting on the
    # whole recording to judge a look. Both clips still start at t=0, so the
    # bounce lines up against the shortened video without any offset.
    limit_s = max(0.0, float(limit_minutes)) * 60.0
    covered = min(rec.duration, limit_s) if limit_s > 0 else rec.duration
    n_frames = int(round(covered * fs)) + int(round(max(0.0, tail_seconds) * fs))
    n_frames = max(1, min(n_frames, rec.n_frames
                          + int(round(max(0.0, tail_seconds) * fs))))
    if limit_s > 0 and covered < rec.duration:
        log(f'preview limit: first {covered / 60.0:.2f} min of '
            f'{rec.duration / 60.0:.2f} min '
            f'({covered / speed:.1f}s of video at {speed:g}x)')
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
    if limit_s > 0:
        # keep a little past the edge so a wave still crossing the boundary
        # is not cut off mid-flight
        stamps = [s for s in stamps if s[0] <= covered + max(2.0, tail_seconds)]
    traces = _impulse_traces(stamps, n_cells, n_frames, fs, kern, gain)

    # ── colours and pixel masks for the playing cells only ──
    prog(0.05, 'Building ROI masks…')
    plo, phi = colours.melodic_pitch_range(cells)
    mask_idx, cmap, rows = [], [], []
    for c in playing:
        idx = _pixels(rec, c.index, Ly, Lx, sc)
        if not len(idx):
            continue
        mask_idx.append(idx)
        # the ROI fills are washed toward white as well, so a lit mask reads
        # as a pale tint of its part rather than a saturated block
        cmap.append(np.array(
            colours.wash(colours.cell_colour(c, plo, phi), mask_wash),
            dtype=np.float32) / 255.0)
        rows.append(c.index)
    if not mask_idx:
        raise ValueError('Playing cells have no pixels in stat.npy.')

    all_idx = np.concatenate(mask_idx)
    owner = np.concatenate([np.full(len(m), k, dtype=np.int32)
                            for k, m in enumerate(mask_idx)])
    cmap = np.stack(cmap)
    sel = traces[np.array(rows)]        # [n_playing x n_frames]

    # ── ripples ──
    want_ripple = style in ('ripple', 'both')
    want_blink = style in ('blink', 'both')
    field = ripple_colours = None
    if want_ripple:
        cents = rec.centroids() * sc
        field = _RippleField((Ly, Lx), cents, speed=ripple_speed,
                             width=ripple_width, wavelength=ripple_wavelength,
                             n_rings=ripple_rings, decay=ripple_decay,
                             lifetime=ripple_lifetime,
                             amp_scales_reach=ripple_amp_reach,
                             profile=ripple_profile,
                             opacity=ripple_opacity)
        ripple_colours = {}
        wash = float(np.clip(ripple_wash, 0.0, 1.0))
        for c in playing:
            col = np.array(colours.cell_colour(c, plo, phi),
                           dtype=np.float32) / 255.0
            # blend toward white: the hue survives, the intensity does not
            ripple_colours[c.index] = col * (1.0 - wash) + wash
        n_wave = field.load(stamps)
        log(f'ripples: {n_wave} wavefronts, {ripple_speed:g} px/s, '
            f'{ripple_rings} ring(s), {ripple_profile} stroke '
            f'{ripple_width:g}px, wash {wash:.2f}, '
            f'opacity {ripple_opacity:.2f}, reach {field.r_max:.0f}px')

    # ── write ──
    step_n = max(1, int(frame_step))
    fps_out = fs * speed / step_n
    if step_n > 1:
        log(f'frame step {step_n} → {fps_out:.1f} fps out '
            f'(same duration, fewer frames to draw)')
    writer = imageio.get_writer(output_path, fps=fps_out, quality=quality,
                                macro_block_size=None, codec='libx264',
                                pixelformat='yuv420p',
                                ffmpeg_params=['-preset', str(encoder_preset)])
    log(f'{n_frames} frames @ {fps_out:.2f} fps → '
        f'{n_frames / fps_out:.1f}s of video, {len(mask_idx)} cells')
    step = max(1, n_frames // 200)
    frames_out = 0
    try:
        for f in range(0, n_frames, step_n):
            if cancelled():
                writer.close()
                raise InterruptedError('Cancelled.')
            if f % step == 0:
                prog(0.05 + 0.95 * f / n_frames,
                     f'Frame {f + 1}/{n_frames}')

            frame = base_flat.copy()

            if want_blink:
                alpha = np.minimum(1.0, alpha_max * sel[:, f])
                px_a = alpha[owner]
                live = px_a > 0.004
                if live.any():
                    i = all_idx[live]
                    a = px_a[live, None]
                    frame[i] = (1 - a) * frame[i] + a * cmap[owner[live]]

            if want_ripple:
                field.draw(frame, f / fs, ripple_colours)

            writer.append_data(
                (frame.reshape(Ly, Lx, 3) * 255).clip(0, 255).astype(np.uint8))
            frames_out += 1
        writer.close()
    except Exception:
        try:
            writer.close()
        except Exception:
            pass
        raise

    prog(1.0, 'Done')
    meta = {'file': os.path.basename(output_path), 'style': style,
            'render_scale': sc, 'frame_step': step_n,
            'frames_written': frames_out,
            'limit_minutes': float(limit_minutes) or None,
            'covers_recording_seconds': round(covered, 3),
            'is_clip': bool(limit_s > 0 and covered < rec.duration),
            'frames': n_frames,
            'fps': round(fps_out, 4), 'speed': speed,
            'duration_seconds': round(frames_out / fps_out, 3),
            'cells_rendered': len(mask_idx), 'source': source,
            'blinks': len(stamps)}
    side = os.path.splitext(output_path)[0] + '.json'
    try:
        import json
        with open(side, 'w') as fh:
            json.dump(meta, fh, indent=2)
    except Exception:
        pass
    log(f'wrote {os.path.basename(output_path)} '
        f'({meta["duration_seconds"]:.1f}s'
        + (', clip' if meta['is_clip'] else ', full recording') + ')')
    return meta


def _pixels(rec, cell_index, Ly, Lx, scale=1.0):
    """Flat pixel indices for one cell, scaled and clipped to the image."""
    try:
        s = rec.stat[cell_index]
        y = np.asarray(s['ypix']).astype(np.float64) * scale
        x = np.asarray(s['xpix']).astype(np.float64) * scale
        y = np.clip(np.rint(y).astype(int), 0, Ly - 1)
        x = np.clip(np.rint(x).astype(int), 0, Lx - 1)
        flat = np.ravel_multi_index((y, x), (Ly, Lx))
        return np.unique(flat) if scale < 0.999 else flat
    except Exception:
        return np.zeros(0, dtype=np.int64)
