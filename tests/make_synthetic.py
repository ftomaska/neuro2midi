"""
Generate a synthetic suite2p output with known ground truth, so the analysis
can be checked against what it is supposed to find.

Ground truth planted in the data
--------------------------------
  cells 0,1,2    strictly periodic at 2.0 / 1.0 / 0.5 s  → all fold to 120 BPM
  cells 10,11,12 near-identical burst times              → one chord group
  cells 20,21    moderately periodic, jittered           → borderline drums
  everything else Poisson                                → melody
  baseline F rises linearly with cell index              → pitch ladder
"""

import os
import sys

import numpy as np

FS = 20.0
N_FRAMES = 3000            # 150 s
N_CELLS = 40
IMG = 256

PERIODIC = {0: 2.0, 1: 1.0, 2: 0.5}
JITTERED = {20: 1.5, 21: 0.75}
CHORD = [10, 11, 12]

# Rate-modulated Poisson cells: rhythmic in the spectrum but with wildly
# irregular intervals, the way real calcium data actually behaves. These are
# the cells interval-regularity scoring misses and the FFT should find.
RHYTHMIC = {30: 1.0, 31: 0.6}      # cell -> modulation frequency in Hz

# Kurtosis spans the quality range: a few sparse, high-contrast transients on a
# quiet baseline (what a good cell looks like) against flat noise-only ROIs.
SPARSE = [32, 33]                  # few large events  -> high kurtosis
NOISY = [34, 35]                   # no events, noise  -> low kurtosis


def main(out_dir):
    rng = np.random.default_rng(7)
    os.makedirs(out_dir, exist_ok=True)

    spks = np.zeros((N_CELLS, N_FRAMES), dtype=np.float32)
    F = np.zeros((N_CELLS, N_FRAMES), dtype=np.float32)

    def stamp(row, frames, amp=1.0):
        frames = np.asarray(frames, dtype=int)
        frames = frames[(frames >= 0) & (frames < N_FRAMES)]
        spks[row, frames] = amp * rng.uniform(0.7, 1.0, len(frames))

    # perfectly periodic cells
    for cell, period in PERIODIC.items():
        stamp(cell, np.arange(0, N_FRAMES, period * FS))

    # jittered periodic cells
    for cell, period in JITTERED.items():
        base = np.arange(0, N_FRAMES, period * FS)
        stamp(cell, base + rng.normal(0, 0.10 * period * FS, len(base)))

    # a correlated trio: same underlying burst times, small per-cell jitter
    burst = np.sort(rng.choice(np.arange(40, N_FRAMES - 40), 45, replace=False))
    for cell in CHORD:
        stamp(cell, burst + rng.normal(0, 1.5, len(burst)))

    # rhythmic but irregular: inhomogeneous Poisson, rate modulated at f Hz
    t_s = np.arange(N_FRAMES) / FS
    for cell, f_mod in RHYTHMIC.items():
        rate = 0.11 * (1.0 + 0.95 * np.sin(2 * np.pi * f_mod * t_s))
        frames = np.flatnonzero(rng.random(N_FRAMES) < np.clip(rate, 0, 1))
        stamp(cell, frames)

    # sparse, high-contrast cells — the ones a kurtosis gate should keep
    for cell in SPARSE:
        stamp(cell, rng.choice(np.arange(50, N_FRAMES - 50), 7, replace=False),
              amp=1.0)

    # everything else: Poisson
    others = [i for i in range(N_CELLS)
              if i not in PERIODIC and i not in JITTERED and i not in CHORD
              and i not in RHYTHMIC and i not in SPARSE and i not in NOISY]
    for cell in others:
        n = rng.integers(25, 90)
        stamp(cell, rng.choice(N_FRAMES, n, replace=False))

    # fluorescence: baseline ladder + calcium transients from spks + noise
    tau = 0.8 * FS
    kern = np.exp(-np.arange(0, 6 * tau) / tau).astype(np.float32)
    for i in range(N_CELLS):
        baseline = 200.0 + 40.0 * i                      # the pitch ladder
        transient = np.convolve(spks[i], kern, mode='full')[:N_FRAMES]
        # sparse cells get big transients on a quiet baseline (high kurtosis);
        # the noise-only cells get no transients at all (low kurtosis)
        amp = 900.0 if i in SPARSE else 150.0
        noise = 4.0 if i in SPARSE else 12.0
        F[i] = baseline + amp * transient + rng.normal(0, noise, N_FRAMES)
    Fneu = (0.3 * F + rng.normal(0, 5.0, F.shape)).astype(np.float32)

    # ROIs: an 8x5 grid of 7x7 squares
    stat = []
    for i in range(N_CELLS):
        cy = 24 + (i // 8) * 44
        cx = 24 + (i % 8) * 30
        yy, xx = np.meshgrid(np.arange(cy - 3, cy + 4),
                             np.arange(cx - 3, cx + 4), indexing='ij')
        stat.append({'ypix': yy.ravel().astype(np.int32),
                     'xpix': xx.ravel().astype(np.int32),
                     'lam': np.ones(yy.size, dtype=np.float32)})

    mean_img = rng.normal(300, 40, (IMG, IMG)).astype(np.float32)
    for s in stat:
        mean_img[s['ypix'], s['xpix']] += 250.0

    iscell = np.ones((N_CELLS, 2), dtype=np.float32)
    iscell[:, 1] = 0.9
    iscell[38:, 0] = 0            # two rejected ROIs, to exercise filtering

    np.save(os.path.join(out_dir, 'spks.npy'), spks)
    np.save(os.path.join(out_dir, 'F.npy'), F)
    np.save(os.path.join(out_dir, 'Fneu.npy'), Fneu)
    np.save(os.path.join(out_dir, 'stat.npy'),
            np.array(stat, dtype=object), allow_pickle=True)
    np.save(os.path.join(out_dir, 'iscell.npy'), iscell)
    np.save(os.path.join(out_dir, 'ops.npy'),
            np.array({'fs': FS, 'meanImg': mean_img,
                      'Ly': IMG, 'Lx': IMG}, dtype=object),
            allow_pickle=True)

    # an MCMC-style spike-time file (object array of second-valued arrays)
    st = np.empty(N_CELLS, dtype=object)
    for i in range(N_CELLS):
        st[i] = (np.flatnonzero(spks[i] > 0) / FS).astype(np.float64)
    np.save(os.path.join(out_dir, 'mcmc_spiketimes.npy'), st,
            allow_pickle=True)

    print(f'wrote synthetic suite2p to {out_dir}')
    print(f'  {N_CELLS} cells ({int(iscell[:, 0].sum())} pass iscell), '
          f'{N_FRAMES} frames @ {FS} Hz = {N_FRAMES / FS:.0f}s')
    print(f'  periodic: {PERIODIC}  jittered: {JITTERED}  chord: {CHORD}')
    print(f'  rhythmic-but-irregular: {RHYTHMIC}')
    print(f'  sparse (high kurtosis): {SPARSE}   noise-only: {NOISY}')


if __name__ == '__main__':
    main(sys.argv[1] if len(sys.argv) > 1 else 'synthetic_s2p')
