"""
analysis.py — turning calcium activity into musical roles, pitches and notes.

The mapping rules implemented here:

  1. DRUMS   Cells with strongly periodic activity whose period folds onto a
             common tempo are proposed as percussion. Their folded BPMs vote
             on a suggested project tempo.
  2. CHORDS  Among the remaining cells, well-correlated cells are clustered;
             each cluster fires as a chord built from its members' own pitches.
  3. MELODY  Everything else is pitched from its baseline fluorescence: the
             30th percentile of each cell's F trace, with the 10th–90th
             percentile of that distribution stretched across 4 continuous
             octaves, optionally snapped to a scale.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

# ── Scales ───────────────────────────────────────────────────────────────────

SCALES = {
    'chromatic':       list(range(12)),
    'major':           [0, 2, 4, 5, 7, 9, 11],
    'minor':           [0, 2, 3, 5, 7, 8, 10],
    'harmonic minor':  [0, 2, 3, 5, 7, 8, 11],
    'dorian':          [0, 2, 3, 5, 7, 9, 10],
    'phrygian':        [0, 1, 3, 5, 7, 8, 10],
    'lydian':          [0, 2, 4, 6, 7, 9, 11],
    'mixolydian':      [0, 2, 4, 5, 7, 9, 10],
    'major pentatonic': [0, 2, 4, 7, 9],
    'minor pentatonic': [0, 3, 5, 7, 10],
    'blues':           [0, 3, 5, 6, 7, 10],
    'whole tone':      [0, 2, 4, 6, 8, 10],
}

NOTE_NAMES = ['C', 'C#', 'D', 'D#', 'E', 'F', 'F#', 'G', 'G#', 'A', 'A#', 'B']

# General MIDI percussion, ordered slowest-cycling cell → fastest.
DRUM_KIT = [
    (36, 'Kick'), (38, 'Snare'), (45, 'Low Tom'), (47, 'Mid Tom'),
    (50, 'High Tom'), (39, 'Clap'), (51, 'Ride'), (42, 'Closed Hat'),
    (46, 'Open Hat'), (37, 'Rimshot'), (49, 'Crash'), (54, 'Tambourine'),
]


def note_name(pitch: int) -> str:
    return f'{NOTE_NAMES[int(pitch) % 12]}{int(pitch) // 12 - 1}'


def root_to_pc(root: str) -> int:
    root = str(root).strip().upper().replace('♯', '#').replace('♭', 'B')
    aliases = {'DB': 1, 'EB': 3, 'GB': 6, 'AB': 8, 'BB': 10}
    if root in aliases:
        return aliases[root]
    for i, n in enumerate(NOTE_NAMES):
        if root == n:
            return i
    return 0


# ── Data structures ──────────────────────────────────────────────────────────

@dataclass
class CellInfo:
    index: int                 # index within the iscell-filtered set
    roi_id: int = -1           # original suite2p ROI index
    centroid: tuple = (0.0, 0.0)

    baseline: float = 0.0      # 30th-percentile F
    kurtosis: float = 0.0      # kurtosis of dF/F (Pearson: Gaussian = 3)
    excluded: bool = False     # failed the kurtosis gate; stays out of bulk ops
    alternate: bool = False    # a runner-up voice, exported as a spare track
    continuous: bool = False   # fires too fast to be real transients
    pitch_float: float = 60.0  # continuous pitch before snapping
    pitch: int = 60            # final MIDI pitch

    n_events: int = 0
    rate: float = 0.0          # events / second
    period: float = 0.0        # seconds, dominant cycle
    bpm: float = 0.0           # period folded into the musical tempo window
    periodicity: float = 0.0   # 0..1 confidence (interval-based)
    regularity: float = 0.0
    peak_freq: float = 0.0     # Hz, dominant spectral peak
    prominence: float = 0.0    # spectral peak power / median band power

    @property
    def rhythm_score(self) -> float:
        """Whichever measure drum detection was asked to rank on."""
        return self.prominence if self.prominence else self.periodicity

    role: str = 'melody'       # 'off' | 'drum' | 'chord' | 'melody'
    auto_role: str = 'melody'  # what the analysis proposed, before hand edits
    group: int = -1            # chord-group id
    auto_group: int = -1
    ensemble: int = -1         # melodic-ensemble id (melody cells only)
    drum_note: int = 36
    drum_name: str = 'Kick'
    voiced_pitch: int | None = None   # chord pitch after voice-spreading

    @property
    def sounding_pitch(self) -> int:
        if self.role == 'chord' and self.voiced_pitch is not None:
            return int(self.voiced_pitch)
        return int(self.pitch)

    @property
    def label(self) -> str:
        if self.role == 'drum':
            return self.drum_name
        return note_name(self.sounding_pitch)


@dataclass
class NoteEvent:
    time: float          # seconds, recording timebase
    pitch: int
    velocity: int
    duration: float      # seconds
    track: str           # 'drums' | 'chords' | 'melody'
    cell: int
    group: int = -1
    label: str = ''      # destination track name, e.g. 'Chord 2', 'Melody alt 1'


@dataclass
class AnalysisResult:
    cells: list = field(default_factory=list)         # list[CellInfo]
    groups: list = field(default_factory=list)        # chord groups
    ensembles: list = field(default_factory=list)     # melodic ensembles
    n_primary_groups: int = 0     # groups beyond this are alternates
    n_primary_ensembles: int = 0
    bpm_suggested: float = 120.0
    bpm_candidates: list = field(default_factory=list)
    events: list = field(default_factory=list)        # list[np.ndarray] times
    amps: list = field(default_factory=list)          # list[np.ndarray] 0..1
    traces: np.ndarray | None = None                  # smoothed activity
    corr: np.ndarray | None = None                    # correlation matrix
    pitch_grid: np.ndarray | None = None              # pitches the scale allows
    scale: str = 'chromatic'
    root: str = 'C'


# ── Baseline → pitch ─────────────────────────────────────────────────────────

def compute_kurtosis(traces: np.ndarray, fisher: bool = False) -> np.ndarray:
    """
    Per-cell kurtosis — the sparseness/"spikiness" of each trace.

    A cell with clear, isolated calcium transients sitting on a quiet baseline
    is strongly leptokurtic; a flat or noise-dominated ROI is not. It is the
    cheapest honest proxy for whether a cell is worth listening to.

    Default is the RAW (Pearson) definition, m4/m2², where a Gaussian scores 3
    — the same convention MATLAB's kurtosis() uses, so thresholds carry over
    from an existing pipeline unchanged. fisher=True subtracts 3 to give the
    excess kurtosis scipy returns by default.
    """
    x = np.asarray(traces, dtype=np.float64)
    if x.ndim == 1:
        x = x[None, :]
    mu = x.mean(axis=1, keepdims=True)
    d = x - mu
    m2 = (d ** 2).mean(axis=1)
    m4 = (d ** 4).mean(axis=1)
    with np.errstate(divide='ignore', invalid='ignore'):
        k = np.where(m2 > 0, m4 / (m2 ** 2), 0.0)
    k = np.nan_to_num(k, nan=0.0, posinf=0.0)
    return k - 3.0 if fisher else k


def compute_baselines(F: np.ndarray, pct: float = 30.0) -> np.ndarray:
    """Per-cell baseline fluorescence = `pct`-th percentile of its own trace."""
    F = np.asarray(F, dtype=np.float64)
    return np.percentile(F, pct, axis=1)


def baselines_to_pitch(baselines: np.ndarray,
                       p_lo: float = 10.0, p_hi: float = 90.0,
                       center: int = 60, octaves: float = 4.0,
                       invert: bool = False) -> np.ndarray:
    """
    Stretch the p_lo..p_hi percentile range of the baseline distribution across
    `octaves` continuous octaves centred on `center`. Cells outside that
    percentile window clip to the extremes rather than running off the keyboard.
    """
    b = np.asarray(baselines, dtype=np.float64)
    span = octaves * 12.0
    lo = float(np.percentile(b, p_lo))
    hi = float(np.percentile(b, p_hi))
    if not np.isfinite(lo) or not np.isfinite(hi) or hi <= lo:
        return np.full(b.shape, float(center))
    frac = np.clip((b - lo) / (hi - lo), 0.0, 1.0)
    if invert:
        frac = 1.0 - frac
    return center - span / 2.0 + frac * span


def scale_grid(root: str = 'C', scale: str = 'chromatic') -> np.ndarray:
    """Every MIDI pitch belonging to the scale, ascending."""
    degrees = SCALES.get(scale, SCALES['chromatic'])
    pc = root_to_pc(root)
    allowed = {(pc + d) % 12 for d in degrees}
    return np.array([n for n in range(128) if n % 12 in allowed], dtype=int)


def snap_to_scale(pitch_float: np.ndarray, root: str = 'C',
                  scale: str = 'chromatic') -> np.ndarray:
    """Nearest member of the scale; 'chromatic' just rounds."""
    p = np.asarray(pitch_float, dtype=np.float64)
    degrees = SCALES.get(scale, SCALES['chromatic'])
    if scale == 'chromatic' or len(degrees) == 12:
        return np.rint(np.clip(p, 0, 127)).astype(int)
    grid = scale_grid(root, scale)
    idx = np.abs(p[:, None] - grid[None, :]).argmin(axis=1)
    return grid[idx].astype(int)


def spread_voicing(pitches, grid: np.ndarray | None = None) -> list:
    """
    Make a chord out of voices that may have collapsed onto the same note.

    Correlated cells often sit at similar baseline F, so their mapped pitches
    can coincide — which would sound like one note played louder, not a chord.
    Duplicates are lifted to the next distinct pitch the scale allows, keeping
    the baseline-derived ordering intact.
    """
    out = []
    for p in sorted(int(x) for x in pitches):
        if not out or p > out[-1]:
            out.append(p)
            continue
        if grid is not None and len(grid):
            higher = grid[grid > out[-1]]
            out.append(int(higher[0]) if len(higher) else out[-1] + 1)
        else:
            out.append(out[-1] + 1)
    return [int(np.clip(p, 0, 127)) for p in out]


# ── Periodicity / tempo ──────────────────────────────────────────────────────

def _autocorr(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    x = x - x.mean()
    if not np.any(x):
        return np.zeros_like(x)
    n = len(x)
    nfft = int(2 ** np.ceil(np.log2(2 * n)))
    spec = np.fft.rfft(x, nfft)
    ac = np.fft.irfft(spec * np.conj(spec), nfft)[:n]
    if ac[0] <= 0:
        return np.zeros_like(ac)
    return ac / ac[0]


def spectral_peak(times: np.ndarray, duration: float, fs: float,
                  f_lo: float = 0.03, f_hi: float | None = None,
                  min_events: int = 4) -> tuple[float, float]:
    """
    Dominant rhythm by power spectrum. Returns (peak_frequency_hz, prominence).

    Real calcium events are nowhere near regular enough for an interval-based
    regularity score to fire, but a cell that tends to recur at some rate still
    puts a bump in its power spectrum. Welch's method averages that estimate
    over overlapping windows so one lucky burst cannot create a peak.

    `prominence` is the peak's power divided by the MEDIAN power in the search
    band — a scale-free contrast ratio, so it is comparable across cells with
    wildly different event counts. Flat noise sits near 1; a clear rhythm runs
    to 10 and beyond.
    """
    from scipy.signal import welch

    t = np.asarray(times, dtype=np.float64)
    t = t[np.isfinite(t)]
    if len(t) < min_events or duration <= 0 or fs <= 0:
        return 0.0, 0.0

    n_bins = max(16, int(np.ceil(duration * fs)))
    counts, _ = np.histogram(t, bins=n_bins, range=(0.0, duration))
    counts = counts.astype(np.float64)
    if counts.sum() <= 0:
        return 0.0, 0.0

    # ~20 s windows, power-of-two, but never longer than the recording
    nperseg = int(min(n_bins, max(256, 2 ** int(np.ceil(np.log2(max(8, fs * 20)))))))
    nperseg = max(16, min(nperseg, n_bins))
    try:
        freqs, power = welch(counts, fs=fs, nperseg=nperseg,
                             detrend='constant', scaling='spectrum')
    except Exception:
        return 0.0, 0.0

    if f_hi is None:
        f_hi = min(5.0, 0.45 * fs)
    band = (freqs >= f_lo) & (freqs <= f_hi) & (power > 0)
    if band.sum() < 4:
        return 0.0, 0.0

    fb, pb = freqs[band], power[band]
    backdrop = float(np.median(pb))
    if backdrop <= 0:
        return 0.0, 0.0

    # A repeating event puts equal power at every harmonic of its rate, so the
    # tallest bin is often 2f or 3f rather than f itself — which would report a
    # cell firing every 2 s as a 0.4 s cycle. Take the LOWEST peak that is
    # within half the height of the tallest: that is the fundamental.
    pmax = float(pb.max())
    try:
        from scipy.signal import find_peaks
        idx, _ = find_peaks(pb)
    except Exception:
        idx = np.array([], dtype=int)
    if len(idx) == 0:
        idx = np.array([int(np.argmax(pb))])

    strong = [i for i in idx if pb[i] >= 0.5 * pmax]
    k = int(min(strong)) if strong else int(np.argmax(pb))
    return float(fb[k]), float(pb[k] / backdrop)


def fold_bpm(bpm: float, lo: float = 70.0, hi: float = 160.0) -> float:
    """Octave-fold a tempo into a common musical window."""
    if bpm <= 0 or not np.isfinite(bpm):
        return 0.0
    guard = 0
    while bpm < lo and guard < 12:
        bpm *= 2.0
        guard += 1
    while bpm > hi and guard < 24:
        bpm /= 2.0
        guard += 1
    return float(bpm)


def analyse_periodicity(times: np.ndarray, duration: float, fs: float,
                        min_events: int = 6,
                        bpm_lo: float = 70.0, bpm_hi: float = 160.0
                        ) -> tuple[float, float, float, float]:
    """
    Returns (period_sec, folded_bpm, periodicity_score, regularity).

    Combines two views of rhythm: how regular the inter-event intervals are
    (robust for sparse calcium events), and the height of the autocorrelation
    peak near that interval (confirms an actual repeating cycle).
    """
    t = np.asarray(times, dtype=np.float64)
    t = t[np.isfinite(t)]
    if len(t) < min_events or duration <= 0:
        return 0.0, 0.0, 0.0, 0.0

    iei = np.diff(np.sort(t))
    iei = iei[iei > 0]
    if len(iei) < 2:
        return 0.0, 0.0, 0.0, 0.0

    med = float(np.median(iei))
    cv = float(np.std(iei) / np.mean(iei)) if np.mean(iei) > 0 else 9.0
    regularity = float(np.clip(1.0 - cv, 0.0, 1.0))

    # autocorrelation of the binned event train
    n_bins = max(8, int(np.ceil(duration * fs)))
    counts, _ = np.histogram(t, bins=n_bins, range=(0.0, duration))
    ac = _autocorr(counts.astype(np.float64))

    lo_lag = max(1, int(round(0.5 * med * fs)))
    hi_lag = min(len(ac) - 1, int(round(2.0 * med * fs)))
    if hi_lag > lo_lag:
        seg = ac[lo_lag:hi_lag + 1]
        k = int(np.argmax(seg))
        ac_peak = float(seg[k])
        period = (lo_lag + k) / fs
    else:
        ac_peak = 0.0
        period = med

    if not np.isfinite(period) or period <= 0:
        period = med

    score = float(np.clip(0.6 * regularity + 0.4 * np.clip(ac_peak, 0.0, 1.0),
                          0.0, 1.0))
    return period, fold_bpm(60.0 / period, bpm_lo, bpm_hi), score, regularity


def suggest_bpm(bpms, weights, bpm_lo: float = 70.0, bpm_hi: float = 160.0,
                bandwidth: float = 3.0) -> tuple[float, list]:
    """
    Weighted mode of the folded tempo votes. Returns (bpm, ranked_candidates)
    where candidates are (bpm, support) tuples.
    """
    bpms = np.asarray([b for b in bpms if b > 0], dtype=np.float64)
    weights = np.asarray(list(weights)[:len(bpms)], dtype=np.float64) \
        if len(weights) else np.ones_like(bpms)
    if len(bpms) == 0:
        return 120.0, []
    grid = np.arange(bpm_lo, bpm_hi + 0.25, 0.25)
    dens = np.zeros_like(grid)
    for b, w in zip(bpms, weights):
        dens += w * np.exp(-0.5 * ((grid - b) / bandwidth) ** 2)
    best = float(grid[int(np.argmax(dens))])

    # rank local maxima as alternatives
    cands = []
    for i in range(1, len(grid) - 1):
        if dens[i] >= dens[i - 1] and dens[i] > dens[i + 1] and dens[i] > 0:
            cands.append((float(grid[i]), float(dens[i])))
    cands.sort(key=lambda c: -c[1])
    return best, cands[:5]


# ── Correlation → chord groups ───────────────────────────────────────────────

def smooth_traces(mat: np.ndarray, fs: float, sigma_s: float = 0.3
                  ) -> np.ndarray:
    """Gaussian-smooth each row; used for correlation and for display."""
    mat = np.asarray(mat, dtype=np.float64)
    sigma = max(1.0, sigma_s * fs)
    half = int(np.ceil(3 * sigma))
    x = np.arange(-half, half + 1)
    k = np.exp(-0.5 * (x / sigma) ** 2)
    k /= k.sum()
    out = np.empty_like(mat)
    for i, row in enumerate(mat):
        out[i] = np.convolve(row, k, mode='same')
    return out


def correlation_matrix(traces: np.ndarray) -> np.ndarray:
    t = np.asarray(traces, dtype=np.float64)
    if t.shape[0] < 2:
        return np.zeros((t.shape[0], t.shape[0]))
    std = t.std(axis=1)
    std = np.where(std > 0, std, 1.0)
    z = (t - t.mean(axis=1, keepdims=True)) / std[:, None]
    c = (z @ z.T) / t.shape[1]
    np.fill_diagonal(c, 0.0)
    return np.nan_to_num(c)


def rank_groups(groups: list, corr: np.ndarray, n_keep: int) -> list:
    """
    Keep only the `n_keep` tightest chord groups.

    Twenty-odd chord tracks is unusable in a DAW. Groups are scored by their
    mean intra-group correlation — how convincingly the members really belong
    together — and only the best survive.
    """
    if n_keep <= 0 or len(groups) <= n_keep:
        return groups

    def tightness(g):
        pairs = [corr[a, b] for i, a in enumerate(g) for b in g[i + 1:]]
        return float(np.mean(pairs)) if pairs else 0.0

    return [g for g in sorted(groups, key=tightness, reverse=True)[:n_keep]]


def melodic_ensembles(cells: list, n_ensembles: int = 2,
                      method: str = 'register',
                      corr: np.ndarray | None = None,
                      max_per_ensemble: int = 0) -> list:
    """
    Split the melodic cells into a small number of ensembles, each of which
    becomes ONE instrument track.

    'register'    by pitch — a low voice and a high voice, which follows
                  directly from the baseline-F mapping and gives two clearly
                  distinct musical parts.
    'correlation' cells that tend to fire together share an ensemble.
    'space'       by position in the field of view.

    `max_per_ensemble` keeps only the most active members of each, which is
    the blunt instrument for thinning a busy recording.
    """
    mel = [c for c in cells if c.role == 'melody']
    if not mel or n_ensembles <= 0:
        return []
    n_ensembles = min(n_ensembles, len(mel))

    if method == 'correlation' and corr is not None and len(mel) > n_ensembles:
        order = _correlation_order(mel, corr)
    elif method == 'space':
        order = sorted(mel, key=lambda c: (c.centroid[0], c.centroid[1]))
    else:  # register
        order = sorted(mel, key=lambda c: c.sounding_pitch)

    # contiguous, near-equal slices of the ordering
    ensembles, n = [], len(order)
    for k in range(n_ensembles):
        lo, hi = (k * n) // n_ensembles, ((k + 1) * n) // n_ensembles
        members = order[lo:hi]
        if max_per_ensemble > 0:
            members = sorted(members, key=lambda c: -c.n_events)[:max_per_ensemble]
        if members:
            ensembles.append(sorted(c.index for c in members))
    return ensembles


def _correlation_order(mel: list, corr: np.ndarray) -> list:
    """Greedy nearest-neighbour chain, so correlated cells end up adjacent."""
    idx = [c.index for c in mel]
    by_index = {c.index: c for c in mel}
    remaining = set(idx)
    start = idx[0]
    chain = [start]
    remaining.discard(start)
    while remaining:
        last = chain[-1]
        nxt = max(remaining, key=lambda j: corr[last, j])
        chain.append(nxt)
        remaining.discard(nxt)
    return [by_index[i] for i in chain]


def find_correlation_groups(corr: np.ndarray, candidates: list,
                            r_min: float = 0.5, max_size: int = 4,
                            min_size: int = 2) -> list:
    """
    Greedy agglomeration: repeatedly seed a group with the strongest remaining
    pair, then admit any candidate whose *mean* correlation to the whole group
    clears r_min. Keeps chords tight rather than letting one hub cell drag in
    everything it touches.
    """
    avail = set(int(c) for c in candidates)
    groups = []
    while len(avail) >= 2:
        idx = sorted(avail)
        sub = corr[np.ix_(idx, idx)]
        if sub.size == 0 or sub.max() < r_min:
            break
        a, b = np.unravel_index(int(np.argmax(sub)), sub.shape)
        group = [idx[a], idx[b]]
        pool = [i for i in idx if i not in group]
        while len(group) < max_size and pool:
            means = [float(np.mean(corr[i, group])) for i in pool]
            j = int(np.argmax(means))
            if means[j] < r_min:
                break
            group.append(pool.pop(j))
        if len(group) >= min_size:
            groups.append(sorted(group))
        avail -= set(group)
    return groups


# ── Full analysis ────────────────────────────────────────────────────────────

def analyse(rec, *,
            baseline_pct: float = 30.0,
            pitch_p_lo: float = 10.0, pitch_p_hi: float = 90.0,
            center_note: int = 60, octaves: float = 4.0,
            invert_pitch: bool = False,
            scale: str = 'chromatic', root: str = 'C',
            spks_threshold: float = 0.15,
            min_kurtosis: float = 10.0,
            kurtosis_excess: bool = False,
            max_event_rate: float = 2.0,
            drum_min_rate: float = 0.04,
            drum_method: str = 'spectral',       # 'spectral' | 'interval'
            drum_min_periodicity: float = 0.55,
            drum_min_prominence: float = 3.0,
            drum_always_suggest: bool = True,
            drum_min_events: int = 6,
            max_drums: int = 6,
            bpm_lo: float = 70.0, bpm_hi: float = 160.0,
            corr_r_min: float = 0.5, corr_max_size: int = 4,
            n_chord_groups: int = 3,
            n_melodic_ensembles: int = 2,
            n_chord_alternates: int = 2,
            n_melodic_alternates: int = 2,
            melodic_method: str = 'register',
            max_cells_per_ensemble: int = 0,
            enable_drums: bool = True, enable_chords: bool = True,
            log=print) -> AnalysisResult:
    """Run the whole classification and pitch assignment over a Recording."""
    from .s2p_io import events_from_spks

    n = rec.n_cells
    fs = rec.fs
    duration = rec.duration

    # ── events ──
    if rec.spike_source == 'MCMC' and rec.spiketimes:
        events = [np.asarray(st, dtype=np.float64) for st in rec.spiketimes]
        amps = [np.ones(len(st), dtype=np.float32) for st in events]
        log(f'events: MCMC spike times ({sum(len(e) for e in events)} total)')
    elif rec.spks is not None:
        events, amps = events_from_spks(rec.spks, fs, spks_threshold)
        log(f'events: spks.npy @ thresh={spks_threshold:.2f} '
            f'({sum(len(e) for e in events)} total)')
    else:
        # last resort: threshold dF/F
        dff = _dff(rec.F, baseline_pct)
        events, amps = events_from_spks(np.clip(dff, 0, None), fs,
                                        spks_threshold)
        log('events: derived from dF/F (no spks.npy or MCMC file)')

    while len(events) < n:
        events.append(np.zeros(0))
        amps.append(np.zeros(0))

    # ── baseline → pitch ──
    if rec.F is not None:
        baselines = compute_baselines(rec.F, baseline_pct)
    else:
        baselines = np.arange(n, dtype=np.float64)
        log('no F.npy — pitches fall back to cell order', )
    pitch_f = baselines_to_pitch(baselines, pitch_p_lo, pitch_p_hi,
                                 center_note, octaves, invert_pitch)
    pitches = snap_to_scale(pitch_f, root, scale)

    # ── quality gate ──
    # Applied BEFORE any role assignment, so drums and chord groups are only
    # ever formed among cells whose traces are actually worth listening to.
    if rec.F is not None:
        kurt = compute_kurtosis(_dff(rec.F, baseline_pct), kurtosis_excess)
    elif rec.spks is not None:
        kurt = compute_kurtosis(rec.spks, kurtosis_excess)
    else:
        kurt = np.full(n, np.inf)   # nothing to judge on — let everything past

    cents = rec.centroids()
    cells = []
    for i in range(n):
        period, bpm, score, reg = analyse_periodicity(
            events[i], duration, fs, drum_min_events, bpm_lo, bpm_hi)
        pk_f, prom = spectral_peak(events[i], duration, fs)
        if drum_method == 'spectral' and pk_f > 0:
            # the spectrum, not the interval statistics, defines the cycle
            period = 1.0 / pk_f
            bpm = fold_bpm(60.0 * pk_f, bpm_lo, bpm_hi)
        k_i = float(kurt[i]) if i < len(kurt) else 0.0
        # a threshold of 0 or less means "no gate" — kurtosis can legitimately
        # be slightly negative, so a literal >= 0 would still drop cells
        fails = min_kurtosis > 0 and k_i < min_kurtosis
        cells.append(CellInfo(
            peak_freq=pk_f, prominence=prom,
            kurtosis=k_i, excluded=fails,
            index=i,
            roi_id=int(rec.cell_ids[i]) if rec.cell_ids is not None else i,
            centroid=(float(cents[i][0]), float(cents[i][1])),
            baseline=float(baselines[i]) if i < len(baselines) else 0.0,
            pitch_float=float(pitch_f[i]), pitch=int(pitches[i]),
            n_events=int(len(events[i])),
            rate=float(len(events[i]) / duration) if duration else 0.0,
            period=period, bpm=bpm, periodicity=score, regularity=reg,
            role='off' if (fails or not len(events[i])) else 'melody',
        ))

    if np.isfinite(kurt).all() and n:
        n_pass = sum(1 for c in cells if not c.excluded)
        unit = 'excess kurtosis' if kurtosis_excess else 'kurtosis'
        log(f'kurtosis gate: {n_pass}/{n} cells pass '
            + (f'({unit} >= {min_kurtosis:g}'
               + ('' if kurtosis_excess else ', Gaussian = 3') + ')'
               if min_kurtosis > 0 else '(gate off)'))
        # always report the spread — it is the only way to pick a sane
        # threshold for a given recording
        qs = np.percentile(kurt, [5, 50, 95])
        log(f'  distribution: min {kurt.min():.1f}  p5 {qs[0]:.1f}  '
            f'median {qs[1]:.1f}  p95 {qs[2]:.1f}  max {kurt.max():.1f}')
        if n_pass == 0:
            log(f'  nothing passed — try a threshold near {qs[1]:.0f} '
                f'to keep the better half, or 0 to keep everything')

    # ── reject cells that never stop firing ──
    # A calcium transient has a decay of the order of a second, so a cell
    # cannot genuinely produce events several times a second — that rate means
    # the detector is triggering on noise, and after quantisation such a cell
    # lands on EVERY grid step, which is the mush that swamps a mix.
    if max_event_rate and max_event_rate > 0:
        hot = [c for c in cells if c.rate > max_event_rate]
        for c in hot:
            c.continuous = True
            c.excluded = True
            c.role = 'off'
        rates = np.array([c.rate for c in cells if c.n_events])
        if len(rates):
            q = np.percentile(rates, [50, 90, 99])
            log(f'firing rate: median {q[0]:.2f}/s  p90 {q[1]:.2f}/s  '
                f'p99 {q[2]:.2f}/s  max {rates.max():.2f}/s')
        if hot:
            log(f'dropped {len(hot)} continuously-firing cell(s) '
                f'(> {max_event_rate:g} events/s) as artefacts'
                + (f' — worst {max(c.rate for c in hot):.1f}/s' if hot else ''))
            if len(hot) > 0.5 * max(1, sum(1 for c in cells if c.n_events)):
                log('  more than half the cells fire that fast — the spks '
                    'event threshold is probably too low', )

    # ── drums: the most convincingly periodic cells ──
    drum_idx = []
    if enable_drums:
        spectral = drum_method == 'spectral'
        # A drum cell has to actually be ACTIVE — a handful of events over ten
        # minutes makes no groove — while staying under the artefact ceiling.
        eligible = [c for c in cells
                    if c.n_events >= drum_min_events and c.bpm > 0
                    and not c.excluded
                    and c.rate >= drum_min_rate
                    and (not max_event_rate or c.rate <= max_event_rate)]
        if spectral:
            eligible.sort(key=lambda c: -c.prominence)
            passing = [c for c in eligible
                       if c.prominence >= drum_min_prominence]
            bar = f'prominence >= {drum_min_prominence:.1f}'
        else:
            eligible.sort(key=lambda c: -c.periodicity)
            passing = [c for c in eligible
                       if c.periodicity >= drum_min_periodicity]
            bar = f'periodicity >= {drum_min_periodicity:.2f}'

        ranked = passing[:max_drums]
        # Real recordings are rarely metronomic, so rather than returning
        # nothing when the bar is not met, fall back to the best-ranked cells
        # and say plainly that they are weak.
        weak = False
        if not ranked and drum_always_suggest and eligible:
            ranked = eligible[:min(3, max_drums)]
            weak = True

        # slowest cycle gets the kick, fastest gets the hats
        ranked.sort(key=lambda c: -c.period)
        for slot, c in enumerate(ranked):
            c.role = 'drum'
            c.drum_note, c.drum_name = DRUM_KIT[slot % len(DRUM_KIT)]
            drum_idx.append(c.index)

        if weak:
            best = max((c.prominence if spectral else c.periodicity)
                       for c in ranked)
            log(f'drums: nothing cleared {bar} — suggesting the '
                f'{len(drum_idx)} most rhythmic cells anyway '
                f'(best {"prominence" if spectral else "periodicity"} '
                f'{best:.2f}). Lower the threshold or reassign by hand.')
        else:
            log(f'drums: {len(drum_idx)} cells by '
                f'{"spectral peak" if spectral else "interval regularity"} '
                f'({bar})')

    def _weight(c):
        return c.prominence if drum_method == 'spectral' else c.periodicity

    bpm_suggested, bpm_cands = suggest_bpm(
        [cells[i].bpm for i in drum_idx],
        [_weight(cells[i]) for i in drum_idx], bpm_lo, bpm_hi)
    if not drum_idx:
        # fall back to a tempo vote from every cell that shows any rhythm
        floor = 1.5 if drum_method == 'spectral' else 0.2
        votes = [(c.bpm, _weight(c)) for c in cells
                 if c.bpm > 0 and _weight(c) > floor and not c.excluded]
        if votes:
            bpm_suggested, bpm_cands = suggest_bpm(
                [v[0] for v in votes], [v[1] for v in votes], bpm_lo, bpm_hi)
    log(f'suggested tempo: {bpm_suggested:.1f} BPM')

    # ── chords: correlated non-drum cells ──
    if rec.spks is not None:
        act = smooth_traces(rec.spks, fs)
    elif rec.F is not None:
        act = smooth_traces(_dff(rec.F, baseline_pct), fs)
    else:
        act = np.zeros((n, max(2, rec.n_frames)))
    corr = correlation_matrix(act)

    groups = []
    n_primary_groups = 0
    if enable_chords:
        cand = [c.index for c in cells
                if c.role not in ('drum', 'off') and c.n_events > 0]
        found = find_correlation_groups(corr, cand, corr_r_min, corr_max_size)
        # Runner-up groups are not thrown away — they ride along as spare
        # tracks so the good cells in them stay auditionable in the DAW.
        total_groups = n_chord_groups + max(0, n_chord_alternates)
        groups = rank_groups(found, corr, total_groups)
        n_primary_groups = min(n_chord_groups, len(groups))
        if max_cells_per_ensemble > 0:
            groups = [sorted(sorted(g, key=lambda i: -cells[i].n_events)
                             [:max_cells_per_ensemble]) for g in groups]
            groups = [g for g in groups if len(g) >= 2]
        for g, members in enumerate(groups):
            for i in members:
                cells[i].role = 'chord'
                cells[i].group = g
        for g, members in enumerate(groups):
            if g >= n_primary_groups:
                for i in members:
                    cells[i].alternate = True
        dropped = len(found) - len(groups)
        n_alt = len(groups) - n_primary_groups
        log(f'chords: {n_primary_groups} ensemble(s)'
            + (f' + {n_alt} alternate(s)' if n_alt > 0 else '')
            + f' from {len(found)} correlated groups (r >= {corr_r_min:.2f}), '
            f'{sum(len(g) for g in groups)} cells'
            + (f' — dropped {dropped} looser group(s)' if dropped > 0 else ''))

    # remember the proposal so hand edits can be undone or inverted
    for c in cells:
        c.auto_role, c.auto_group = c.role, c.group

    n_primary_ensembles = 0
    total_ens = n_melodic_ensembles + max(0, n_melodic_alternates)
    ensembles = melodic_ensembles(cells, total_ens, melodic_method,
                                  corr, max_cells_per_ensemble)
    n_primary_ensembles = min(n_melodic_ensembles, len(ensembles))
    kept = {i for ens in ensembles for i in ens}
    for e, members in enumerate(ensembles):
        for i in members:
            cells[i].ensemble = e
            if e >= n_primary_ensembles:
                cells[i].alternate = True
    # a melodic cell that did not make an ensemble simply does not play
    for c in cells:
        if c.role == 'melody' and c.index not in kept:
            c.role = 'off'
    if ensembles:
        sizes = ', '.join(str(len(e)) for e in ensembles)
        n_alt_e = len(ensembles) - n_primary_ensembles
        log(f'melody: {n_primary_ensembles} ensemble(s)'
            + (f' + {n_alt_e} alternate(s)' if n_alt_e > 0 else '')
            + f' by {melodic_method} ({sizes} cells)')

    n_mel = sum(1 for c in cells if c.role == 'melody')
    log(f'melody: {n_mel} cells across '
        f'{octaves:.0f} octaves centred on {note_name(center_note)}'
        + (f', snapped to {root} {scale}' if scale != 'chromatic' else ''))

    return AnalysisResult(cells=cells, groups=groups, ensembles=ensembles,
                          n_primary_groups=n_primary_groups,
                          n_primary_ensembles=n_primary_ensembles,
                          bpm_suggested=bpm_suggested,
                          bpm_candidates=bpm_cands,
                          events=events, amps=amps, traces=act, corr=corr,
                          pitch_grid=scale_grid(root, scale),
                          scale=scale, root=root)


def _dff(F: np.ndarray, pct: float = 30.0) -> np.ndarray:
    if F is None:
        return np.zeros((0, 0))
    F = np.asarray(F, dtype=np.float64)
    f0 = np.percentile(F, pct, axis=1, keepdims=True)
    f0 = np.where(np.abs(f0) > 1e-9, f0, 1.0)
    return (F - f0) / f0


# ── Score building ───────────────────────────────────────────────────────────

def _ens_label(kind: str, idx: int, n_primary: int) -> str:
    """'Chord 2' for a primary voice, 'Chord alt 1' for a runner-up."""
    if idx < 0:
        return kind
    if idx < n_primary:
        return f'{kind} {idx + 1}'
    return f'{kind} alt {idx - n_primary + 1}'


def build_notes(result: AnalysisResult, *,
                vel_min: int = 45, vel_max: int = 120, vel_gamma: float = 0.7,
                duration_mode: str = 'fixed',
                gate_seconds: float = 0.25,
                gate_max: float = 4.0,
                decay_tau: float = 0.7,
                chord_merge: float = 0.3,
                chord_full_voicing: bool = True,
                chord_spread: bool = True,
                include_roles=('drum', 'chord', 'melody'),
                limit_seconds: float = 0.0,
                log=print) -> list:
    """
    Convert classified cells + event times into NoteEvents (still in recording
    seconds — quantisation and tempo scaling happen at MIDI-write time).
    """
    cells = result.cells
    events, amps = result.events, result.amps
    notes: list[NoteEvent] = []

    def vel(a: float) -> int:
        a = float(np.clip(a, 0.0, 1.0)) ** vel_gamma
        return int(np.clip(round(vel_min + a * (vel_max - vel_min)), 1, 127))

    def dur(i: int, k: int, t: float) -> float:
        if duration_mode == 'until_next':
            ev = events[i]
            nxt = ev[k + 1] if k + 1 < len(ev) else t + gate_seconds
            return float(np.clip(nxt - t, 0.02, gate_max))
        if duration_mode == 'decay':
            return float(np.clip(decay_tau * 1.5, 0.02, gate_max))
        return float(np.clip(gate_seconds, 0.02, gate_max))

    # drums + melody: one note per event
    for c in cells:
        if c.role not in include_roles or c.role in ('off', 'chord'):
            continue
        ev, am = events[c.index], amps[c.index]
        for k, t in enumerate(ev):
            a = float(am[k]) if k < len(am) else 1.0
            if c.role == 'drum':
                notes.append(NoteEvent(float(t), c.drum_note, vel(a),
                                       min(0.12, gate_seconds), 'drums',
                                       c.index))
            else:
                notes.append(NoteEvent(
                    float(t), c.pitch, vel(a), dur(c.index, k, float(t)),
                    'melody', c.index, c.ensemble,
                    _ens_label('Melody', c.ensemble,
                               result.n_primary_ensembles)))

    # chords: merge member events into strikes
    if 'chord' in include_roles:
        for g, members in enumerate(result.groups):
            # give every voice in the chord its own pitch
            if chord_spread:
                voiced = spread_voicing([cells[i].pitch for i in members],
                                        result.pitch_grid)
                order = sorted(members, key=lambda i: cells[i].pitch)
                pitch_of = {i: voiced[k] for k, i in enumerate(order)}
            else:
                pitch_of = {i: cells[i].pitch for i in members}
            for i in members:
                cells[i].voiced_pitch = pitch_of[i]

            stamped = []
            for i in members:
                for k, t in enumerate(events[i]):
                    a = float(amps[i][k]) if k < len(amps[i]) else 1.0
                    stamped.append((float(t), i, a))
            if not stamped:
                continue
            stamped.sort()
            clusters, cur = [], [stamped[0]]
            for item in stamped[1:]:
                if item[0] - cur[-1][0] <= chord_merge:
                    cur.append(item)
                else:
                    clusters.append(cur)
                    cur = [item]
            clusters.append(cur)

            for cl in clusters:
                t0 = cl[0][0]
                a = float(np.mean([x[2] for x in cl]))
                fired = {x[1] for x in cl}
                voices = members if chord_full_voicing else sorted(fired)
                seen = set()
                for i in voices:
                    p = pitch_of.get(i, cells[i].pitch)
                    if p in seen:
                        continue
                    seen.add(p)
                    notes.append(NoteEvent(
                        t0, p, vel(a if i in fired else a * 0.75),
                        float(np.clip(gate_seconds if duration_mode == 'fixed'
                                      else decay_tau * 1.5, 0.02, gate_max)),
                        'chords', i, g,
                        _ens_label('Chord', g, result.n_primary_groups)))

    if limit_seconds and limit_seconds > 0:
        before = len(notes)
        notes = [nv for nv in notes if nv.time < limit_seconds]
        log(f'limited to the first {limit_seconds / 60.0:.2f} min '
            f'({len(notes)}/{before} notes)')

    notes.sort(key=lambda nv: (nv.time, nv.pitch))
    log(f'built {len(notes)} notes '
        f'({sum(1 for nv in notes if nv.track == "drums")} drum, '
        f'{sum(1 for nv in notes if nv.track == "chords")} chord, '
        f'{sum(1 for nv in notes if nv.track == "melody")} melody)')
    return notes
