"""
s2p_io.py — Suite2p input handling for neuro2midi.

Reuses the loaders from roi_blink_overlay.py when that module is importable
(drop this package next to it, or keep both on the PYTHONPATH). Falls back to
self-contained equivalents so the MIDI tool also runs standalone.

Everything downstream works with a single `Recording` object.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

# ── Borrow loaders from the blink-overlay tool when available ────────────────
_HAVE_RBO = False
try:  # pragma: no cover - depends on the user's install
    from roi_blink_overlay import (  # type: ignore
        load_stat as _rbo_load_stat,
        load_iscell as _rbo_load_iscell,
        load_ops as _rbo_load_ops,
        load_spiketimes as _rbo_load_spiketimes,
    )
    _HAVE_RBO = True
except Exception:  # ImportError, or missing PIL/imageio in a headless env
    _rbo_load_stat = _rbo_load_iscell = _rbo_load_ops = _rbo_load_spiketimes = None


DEFAULT_FS = 22.93  # same default the blink-overlay app uses


# ── Loaders ──────────────────────────────────────────────────────────────────

def load_stat(path: str) -> list:
    if _HAVE_RBO:
        return _rbo_load_stat(path)
    return list(np.load(path, allow_pickle=True))


def load_iscell(path: str) -> np.ndarray:
    if _HAVE_RBO:
        return _rbo_load_iscell(path)
    return np.load(path, allow_pickle=True)


def load_ops(path: str) -> dict:
    if _HAVE_RBO:
        return _rbo_load_ops(path)
    raw = np.load(path, allow_pickle=True)
    return raw.item() if raw.ndim == 0 else dict(raw)


def load_spiketimes(path: str) -> list:
    """
    Spike times in seconds, one array per unit. Handles the same formats as
    roi_blink_overlay (object arrays, NaN-padded 2-D arrays, .mat files) —
    this is the hook for MCMC output.
    """
    if _HAVE_RBO:
        return [np.asarray(s, dtype=np.float64) for s in _rbo_load_spiketimes(path)]
    return _fallback_load_spiketimes(path)


def _fallback_load_spiketimes(path: str) -> list:
    raw = np.load(path, allow_pickle=True)
    if raw.ndim == 0:
        raw = raw.item()
    if isinstance(raw, dict):
        for key in ('spiketimes', 'spks', 'spike_times', 'spikeTimes', 'st'):
            if key in raw:
                raw = raw[key]
                break
    if isinstance(raw, np.ndarray) and raw.dtype == object:
        return [np.asarray(s, dtype=np.float64).ravel() for s in raw]
    arr = np.asarray(raw, dtype=np.float64)
    if arr.ndim == 1:
        arr = arr[np.newaxis, :]
    return [row[np.isfinite(row)] for row in arr]


def load_matrix(path: str, key_aliases=()) -> np.ndarray:
    """Load a [N_roi x T] matrix from .npy (F.npy, Fneu.npy, spks.npy)."""
    raw = np.load(path, allow_pickle=True)
    if raw.ndim == 0:
        raw = raw.item()
    if isinstance(raw, dict):
        for key in key_aliases:
            if key in raw:
                raw = raw[key]
                break
    arr = np.asarray(raw, dtype=np.float32)
    if arr.ndim == 1:
        arr = arr[np.newaxis, :]
    return arr


# ── Recording container ──────────────────────────────────────────────────────

@dataclass
class Recording:
    """
    Everything neuro2midi needs, already filtered to iscell==1 cells.

    F          [n_cells x T]  raw fluorescence (neuropil-corrected if Fneu given)
    spks       [n_cells x T]  deconvolved activity, or None
    spiketimes list of arrays of event times in seconds (from spks or MCMC)
    stat       list of per-cell dicts with ypix/xpix (iscell-filtered)
    """
    fs: float = DEFAULT_FS
    mean_img: np.ndarray | None = None
    F: np.ndarray | None = None
    spks: np.ndarray | None = None
    spiketimes: list = field(default_factory=list)
    stat: list = field(default_factory=list)
    cell_ids: np.ndarray | None = None   # original suite2p ROI indices
    source_dir: str = ''
    spike_source: str = ''               # 'spks.npy' or 'MCMC'

    # ── derived ──
    @property
    def n_cells(self) -> int:
        if self.F is not None:
            return self.F.shape[0]
        return len(self.spiketimes)

    @property
    def n_frames(self) -> int:
        for m in (self.F, self.spks):
            if m is not None:
                return m.shape[1]
        if self.spiketimes:
            longest = max((st.max() if len(st) else 0.0)
                          for st in self.spiketimes)
            return int(np.ceil(longest * self.fs)) + 1
        return 0

    @property
    def duration(self) -> float:
        return self.n_frames / self.fs if self.fs else 0.0

    def centroids(self) -> np.ndarray:
        """[n_cells x 2] (y, x) ROI centres, for spatial ordering / drawing."""
        out = np.zeros((self.n_cells, 2), dtype=np.float32)
        for i, s in enumerate(self.stat[:self.n_cells]):
            try:
                out[i] = (float(np.mean(s['ypix'])), float(np.mean(s['xpix'])))
            except Exception:
                out[i] = (0.0, 0.0)
        return out

    def label_map(self, shape) -> np.ndarray:
        """
        [H x W] int array: 0 = background, i+1 = cell i. Used for click
        hit-testing on the canvas.
        """
        lab = np.zeros(shape, dtype=np.int32)
        h, w = shape
        for i, s in enumerate(self.stat[:self.n_cells]):
            try:
                ypix = np.asarray(s['ypix']).astype(int)
                xpix = np.asarray(s['xpix']).astype(int)
            except Exception:
                continue
            ok = (ypix >= 0) & (ypix < h) & (xpix >= 0) & (xpix < w)
            lab[ypix[ok], xpix[ok]] = i + 1
        return lab


# ── Folder scanning ──────────────────────────────────────────────────────────

S2P_FILES = ('ops.npy', 'stat.npy', 'iscell.npy', 'F.npy', 'Fneu.npy', 'spks.npy')


def scan_suite2p_folder(folder: str) -> dict:
    """
    Find suite2p outputs in `folder`, or in folder/suite2p/plane0 etc.
    Returns {name: path} for whatever was found.
    """
    folder = str(folder)
    candidates = [Path(folder)]
    for sub in ('suite2p/plane0', 'plane0', 'suite2p'):
        candidates.append(Path(folder) / sub)
    # also accept being handed the parent of a suite2p dir
    for d in candidates:
        if (d / 'stat.npy').is_file() or (d / 'ops.npy').is_file():
            found = {}
            for name in S2P_FILES:
                p = d / name
                if p.is_file():
                    found[name] = str(p)
            found['_dir'] = str(d)
            return found
    return {}


def _neuropil_correct(F: np.ndarray, Fneu: np.ndarray | None,
                      coeff: float = 0.7) -> np.ndarray:
    if Fneu is None:
        return F
    n = min(F.shape[0], Fneu.shape[0])
    t = min(F.shape[1], Fneu.shape[1])
    out = F[:n, :t] - coeff * Fneu[:n, :t]
    return out.astype(np.float32)


def events_from_spks(spks: np.ndarray, fs: float, threshold: float = 0.15
                     ) -> tuple[list, list]:
    """
    Turn deconvolved spks into event times + amplitudes.

    Each row is normalised by its own peak (scale-invariant, matching the
    blink-overlay tool's behaviour) and frames at or above `threshold` become
    events. Consecutive suprathreshold frames are collapsed into one event at
    their local maximum so a slow transient does not fire a burst of notes.

    Returns (times[list of arrays, seconds], amps[list of arrays, 0..1]).
    """
    spks = np.asarray(spks, dtype=np.float32)
    row_max = spks.max(axis=1, keepdims=True)
    row_max = np.where(row_max > 0, row_max, 1.0)
    norm = spks / row_max

    dt = 1.0 / fs
    times, amps = [], []
    for row in norm:
        above = row >= threshold
        if not above.any():
            times.append(np.zeros(0, dtype=np.float64))
            amps.append(np.zeros(0, dtype=np.float32))
            continue
        # split into runs of consecutive True frames
        idx = np.flatnonzero(above)
        splits = np.split(idx, np.flatnonzero(np.diff(idx) > 1) + 1)
        peak_frames = np.array([run[int(np.argmax(row[run]))] for run in splits])
        times.append(peak_frames * dt)
        amps.append(row[peak_frames].astype(np.float32))
    return times, amps


def load_recording(folder: str | None = None,
                   ops_path: str | None = None,
                   stat_path: str | None = None,
                   iscell_path: str | None = None,
                   f_path: str | None = None,
                   fneu_path: str | None = None,
                   spks_path: str | None = None,
                   mcmc_path: str | None = None,
                   fs: float | None = None,
                   neuropil_coeff: float = 0.7,
                   log=print) -> Recording:
    """
    Build a Recording from a suite2p folder and/or explicit file paths.
    Explicit paths win over anything found by scanning `folder`.
    """
    found = scan_suite2p_folder(folder) if folder else {}
    ops_path = ops_path or found.get('ops.npy')
    stat_path = stat_path or found.get('stat.npy')
    iscell_path = iscell_path or found.get('iscell.npy')
    f_path = f_path or found.get('F.npy')
    fneu_path = fneu_path or found.get('Fneu.npy')
    spks_path = spks_path or found.get('spks.npy')

    rec = Recording(source_dir=found.get('_dir', folder or ''))

    # ops → fs + mean image
    if ops_path and os.path.isfile(ops_path):
        ops = load_ops(ops_path)
        rec.fs = float(ops.get('fs', DEFAULT_FS) or DEFAULT_FS)
        for key in ('meanImg', 'meanImgE', 'max_proj', 'refImg'):
            if key in ops and ops[key] is not None:
                rec.mean_img = np.asarray(ops[key], dtype=np.float32)
                break
        log(f'ops.npy: fs={rec.fs:.3f} Hz'
            + (f', meanImg {rec.mean_img.shape}' if rec.mean_img is not None else ''))
    if fs:
        rec.fs = float(fs)

    if not stat_path or not os.path.isfile(stat_path):
        raise FileNotFoundError('stat.npy is required (ROI pixel masks).')
    stat_all = load_stat(stat_path)

    # iscell filter
    if iscell_path and os.path.isfile(iscell_path):
        iscell = load_iscell(iscell_path)
        flags = np.asarray(iscell)[:, 0] if np.asarray(iscell).ndim > 1 \
            else np.asarray(iscell)
        keep = np.flatnonzero(flags == 1)
        log(f'iscell.npy: keeping {len(keep)}/{len(flags)} ROIs')
    else:
        keep = np.arange(len(stat_all))
        log(f'no iscell.npy — keeping all {len(keep)} ROIs', )

    keep = keep[keep < len(stat_all)]
    rec.cell_ids = keep
    rec.stat = [stat_all[i] for i in keep]

    # fluorescence → baseline pitch mapping needs this
    if f_path and os.path.isfile(f_path):
        F_all = load_matrix(f_path, ('F', 'f'))
        Fneu_all = (load_matrix(fneu_path, ('Fneu', 'fneu'))
                    if fneu_path and os.path.isfile(fneu_path) else None)
        F_all = _neuropil_correct(F_all, Fneu_all, neuropil_coeff)
        idx = keep[keep < F_all.shape[0]]
        rec.F = F_all[idx]
        log(f'F.npy: {rec.F.shape[0]} cells x {rec.F.shape[1]} frames'
            + (f' (neuropil-corrected, r={neuropil_coeff})' if Fneu_all is not None
               else ' (no Fneu — raw F)'))

    # deconvolved activity
    if spks_path and os.path.isfile(spks_path):
        spks_all = load_matrix(spks_path, ('spks', 'S', 'spike_matrix'))
        idx = keep[keep < spks_all.shape[0]]
        rec.spks = spks_all[idx]
        rec.spike_source = 'spks.npy'
        log(f'spks.npy: {rec.spks.shape[0]} cells x {rec.spks.shape[1]} frames')

    # MCMC spike times override spks as the event source
    if mcmc_path and os.path.isfile(mcmc_path):
        st_all = load_spiketimes(mcmc_path)
        rec.spiketimes = [st_all[i] for i in keep if i < len(st_all)]
        rec.spike_source = 'MCMC'
        log(f'MCMC spike times: {len(rec.spiketimes)} units')

    if rec.F is None and rec.spks is None and not rec.spiketimes:
        raise FileNotFoundError(
            'Need at least one of F.npy, spks.npy or an MCMC spike-time file.')

    return rec
