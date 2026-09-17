"""
app.py — neuro2midi GUI.

Load a suite2p output, let the analysis propose which cells are drums, which
correlated cells form chords and where everything sits pitch-wise, adjust any
of it by clicking cells on the mean image, then export MIDI for Ableton and
lay the bounce back over the imaging video.
"""

from __future__ import annotations

import os
import queue
import threading
import traceback
from pathlib import Path

import numpy as np
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

from . import analysis as an
from . import av_sync, colours, midi_out, video_out
from . import s2p_io
from .theme import (ACCENT, ACCENT2, BORDER, BTN_PRIMARY_ABG, BTN_PRIMARY_BG,
                    BTN_PRIMARY_FG, BTN_SECONDARY_ABG, BTN_SECONDARY_BG,
                    BTN_SECONDARY_FG, BTN_UTIL_ABG, BTN_UTIL_BG, BTN_UTIL_FG,
                    DANGER, DARK_BG, FIELD_BG, LBL_FONT, MONO_FONT, MUTED,
                    PANEL_BG, ROLE_COLOURS, TEXT, UI_FONT, WARN, FileRow,
                    ParamRow, RipplePreview, SectionLabel, SliderRow,
                    mk_button)

try:
    from PIL import Image, ImageTk
    HAVE_PIL = True
except Exception:
    HAVE_PIL = False

ROLES = ('off', 'drum', 'chord', 'melody')


def _open_file(path):
    """Best-effort 'show me this file' — never fatal if it does not work."""
    import subprocess
    import sys as _sys
    try:
        if _sys.platform == 'darwin':
            subprocess.Popen(['open', path])
        elif os.name == 'nt':
            os.startfile(path)      # noqa: S606
        else:
            subprocess.Popen(['xdg-open', path])
    except Exception:
        pass


_hex = colours.hex_of


class App(tk.Tk):

    # ── construction ─────────────────────────────────────────────────────────

    def __init__(self):
        super().__init__()
        self.title('neuro2midi — calcium imaging → Ableton')
        self.configure(bg=DARK_BG)
        self.geometry('1480x940')
        self.minsize(1150, 720)

        self.rec: s2p_io.Recording | None = None
        self.result: an.AnalysisResult | None = None
        self.notes: list = []
        self.meta: dict = {}

        self._label_map = None
        self._cell_pix = []          # flat pixel indices per cell
        self._base_rgb = None        # uint8 [H,W,3] background
        self._photo = None
        self._img_scale = 1.0
        self._img_off = (0, 0)
        self._sel = None
        self._busy = False
        self._q = queue.Queue()

        self._paths = {}
        self._build_ui()
        self.after(80, self._poll)
        self.after(300, lambda: getattr(self, 'ripple_preview', None)
                   and self.ripple_preview.start())
        self._log('Load a suite2p folder to begin.', 'info')
        if not HAVE_PIL:
            self._log('Pillow not installed — the ROI canvas is disabled. '
                      'pip install Pillow', 'err')

    def _build_ui(self):
        outer = tk.Frame(self, bg=DARK_BG)
        outer.pack(fill='both', expand=True)

        side_wrap = tk.Frame(outer, bg=PANEL_BG, width=372)
        side_wrap.pack(side='left', fill='y')
        side_wrap.pack_propagate(False)
        self._build_sidebar(side_wrap)

        right = tk.Frame(outer, bg=DARK_BG)
        right.pack(side='left', fill='both', expand=True)

        self._build_roi_panel(right)
        self._build_bottom(right)

    # ── sidebar ──────────────────────────────────────────────────────────────

    def _build_sidebar(self, parent):
        canvas = tk.Canvas(parent, bg=PANEL_BG, highlightthickness=0, width=356)
        sb = tk.Scrollbar(parent, orient='vertical', command=canvas.yview,
                          bg=PANEL_BG, troughcolor=DARK_BG, bd=0,
                          highlightthickness=0, activebackground=BORDER)
        inner = tk.Frame(canvas, bg=PANEL_BG)
        inner.bind('<Configure>',
                   lambda e: canvas.configure(scrollregion=canvas.bbox('all')))
        canvas.create_window((0, 0), window=inner, anchor='nw', width=350)
        canvas.configure(yscrollcommand=sb.set)
        canvas.pack(side='left', fill='both', expand=True)
        sb.pack(side='right', fill='y')

        def _wheel(event):
            delta = -1 * (event.delta // 120) if event.delta else (
                1 if event.num == 5 else -1)
            canvas.yview_scroll(delta, 'units')

        for seq in ('<MouseWheel>', '<Button-4>', '<Button-5>'):
            canvas.bind_all(seq, _wheel)

        pad = dict(fill='x', padx=12, pady=(0, 4))
        f = inner

        tk.Label(f, text='neuro2midi', bg=PANEL_BG, fg=ACCENT,
                 font=('Helvetica', 15, 'bold')).pack(anchor='w', padx=12,
                                                      pady=(12, 0))
        tk.Label(f, text='suite2p → MIDI → Ableton → video', bg=PANEL_BG,
                 fg=MUTED, font=LBL_FONT).pack(anchor='w', padx=12,
                                               pady=(0, 8))

        # ── 1. input ──
        SectionLabel(f, '1 · input').pack(**pad)
        mk_button(f, 'Load suite2p folder…', BTN_SECONDARY_BG,
                  BTN_SECONDARY_FG, BTN_SECONDARY_ABG,
                  command=self._browse_folder).pack(**pad)
        self.row_mcmc = FileRow(f, 'MCMC spike times (optional)',
                                [('NPY / MAT', '*.npy *.mat'), ('All', '*.*')],
                                self._on_mcmc)
        self.row_mcmc.pack(**pad)
        self.p_fps = ParamRow(f, 'frame rate (Hz)', '', width=8)
        self.p_fps.pack(**pad)
        self.p_neu = ParamRow(f, 'neuropil coeff', '0.7', width=8)
        self.p_neu.pack(**pad)
        self.lbl_data = tk.Label(f, text='no data loaded', bg=PANEL_BG,
                                 fg=MUTED, font=LBL_FONT, anchor='w',
                                 justify='left', wraplength=326)
        self.lbl_data.pack(**pad)

        # ── 2. events + pitch ──
        SectionLabel(f, '2 · events & pitch').pack(**pad)
        self.s_thresh = SliderRow(f, 'spks event threshold', 0.02, 0.9, 0.15)
        self.s_thresh.pack(**pad)
        self.p_basepct = ParamRow(f, 'baseline percentile', '30', width=8)
        self.p_basepct.pack(**pad)
        self.s_kurt = SliderRow(f, 'min kurtosis', 0.0, 60.0, 10.0,
                                resolution=0.5)
        self.s_kurt.pack(**pad)
        tk.Label(f, text='Kurtosis of dF/F, raw (Gaussian = 3), same as '
                         "MATLAB's kurtosis(). Cells below this are dropped "
                         'before roles are assigned — set 0 to keep '
                         'everything.',
                 bg=PANEL_BG, fg=MUTED, font=('Helvetica', 8), anchor='w',
                 justify='left', wraplength=326).pack(**pad)
        self.p_maxrate = ParamRow(f, 'max events/s', '1.5', width=8)
        self.p_maxrate.pack(**pad)
        tk.Label(f, text='A calcium transient takes about a second to decay, '
                         'so a cell firing faster than this is the detector '
                         'triggering on noise. Those cells land on every grid '
                         'step and swamp the mix. 0 disables the check.',
                 bg=PANEL_BG, fg=MUTED, font=('Helvetica', 8), anchor='w',
                 justify='left', wraplength=326).pack(**pad)
        prow = tk.Frame(f, bg=PANEL_BG)
        prow.pack(**pad)
        self.p_plo = ParamRow(prow, 'pitch pct lo', '10', width=5)
        self.p_plo.pack(side='left', expand=True, fill='x')
        self.p_phi = ParamRow(prow, 'hi', '90', width=5)
        self.p_phi.pack(side='left', expand=True, fill='x', padx=(8, 0))
        self.p_oct = ParamRow(f, 'octave span', '4', width=8)
        self.p_oct.pack(**pad)
        self.p_center = ParamRow(f, 'centre note (MIDI)', '60', width=8)
        self.p_center.pack(**pad)

        srow = tk.Frame(f, bg=PANEL_BG)
        srow.pack(**pad)
        tk.Label(srow, text='scale', bg=PANEL_BG, fg=TEXT,
                 font=LBL_FONT).pack(side='left')
        self.v_scale = tk.StringVar(value='chromatic')
        ttk.Combobox(srow, textvariable=self.v_scale, width=15,
                     state='readonly',
                     values=list(an.SCALES.keys())).pack(side='left', padx=6)
        self.v_root = tk.StringVar(value='C')
        ttk.Combobox(srow, textvariable=self.v_root, width=4, state='readonly',
                     values=an.NOTE_NAMES).pack(side='right')

        self.v_invert = tk.BooleanVar(value=False)
        self._check(f, 'invert (high baseline F → low pitch)',
                    self.v_invert).pack(**pad)

        # ── 3. drums ──
        SectionLabel(f, '3 · drums (periodic cells)').pack(**pad)
        self.v_drums = tk.BooleanVar(value=True)
        self._check(f, 'detect percussion cells', self.v_drums).pack(**pad)
        mrow2 = tk.Frame(f, bg=PANEL_BG)
        mrow2.pack(**pad)
        tk.Label(mrow2, text='rank by', bg=PANEL_BG, fg=TEXT,
                 font=LBL_FONT).pack(side='left')
        self.v_drummethod = tk.StringVar(value='spectral')
        ttk.Combobox(mrow2, textvariable=self.v_drummethod, width=18,
                     state='readonly',
                     values=['spectral', 'interval']).pack(side='right')
        tk.Label(f, text='"spectral" ranks cells by how far their strongest '
                         'FFT peak stands above their own noise floor — the '
                         'one that works on real, irregular data.',
                 bg=PANEL_BG, fg=MUTED, font=('Helvetica', 8), anchor='w',
                 justify='left', wraplength=326).pack(**pad)
        self.s_prom = SliderRow(f, 'min peak prominence', 1.0, 20.0, 3.0,
                                resolution=0.1)
        self.s_prom.pack(**pad)
        self.s_period = SliderRow(f, 'min periodicity (interval)',
                                  0.2, 0.95, 0.55)
        self.s_period.pack(**pad)
        self.v_alwayssuggest = tk.BooleanVar(value=True)
        self._check(f, 'always suggest the top cells if none pass',
                    self.v_alwayssuggest).pack(**pad)
        self.p_drumrate = ParamRow(f, 'min drum events/s', '0.04', width=8)
        self.p_drumrate.pack(**pad)
        self.p_maxdrum = ParamRow(f, 'max drum cells', '6', width=8)
        self.p_maxdrum.pack(**pad)
        brow = tk.Frame(f, bg=PANEL_BG)
        brow.pack(**pad)
        self.p_bpmlo = ParamRow(brow, 'tempo window', '70', width=5)
        self.p_bpmlo.pack(side='left', expand=True, fill='x')
        self.p_bpmhi = ParamRow(brow, 'to', '160', width=5)
        self.p_bpmhi.pack(side='left', expand=True, fill='x', padx=(8, 0))

        # ── 4. chords ──
        SectionLabel(f, '4 · chords (correlated cells)').pack(**pad)
        self.v_chords = tk.BooleanVar(value=True)
        self._check(f, 'group correlated cells into chords',
                    self.v_chords).pack(**pad)
        self.s_corr = SliderRow(f, 'min correlation r', 0.1, 0.95, 0.5)
        self.s_corr.pack(**pad)
        self.p_chordmax = ParamRow(f, 'max notes per chord', '4', width=8)
        self.p_chordmax.pack(**pad)
        self.p_nchord = ParamRow(f, 'chord ensembles', '3', width=8)
        self.p_nchord.pack(**pad)
        self.p_nmel = ParamRow(f, 'melodic ensembles', '2', width=8)
        self.p_nmel.pack(**pad)
        arow = tk.Frame(f, bg=PANEL_BG)
        arow.pack(**pad)
        self.p_naltc = ParamRow(arow, 'alt chords', '2', width=5)
        self.p_naltc.pack(side='left', expand=True, fill='x')
        self.p_naltm = ParamRow(arow, 'alt melodies', '2', width=5)
        self.p_naltm.pack(side='left', expand=True, fill='x', padx=(8, 0))
        tk.Label(f, text='Runner-up cells ride along as spare tracks '
                         '("Chord alt 1"), so you can audition them in Ableton '
                         'instead of losing them. 0 for none.',
                 bg=PANEL_BG, fg=MUTED, font=('Helvetica', 8), anchor='w',
                 justify='left', wraplength=326).pack(**pad)
        erow = tk.Frame(f, bg=PANEL_BG)
        erow.pack(**pad)
        tk.Label(erow, text='split melody by', bg=PANEL_BG, fg=TEXT,
                 font=LBL_FONT).pack(side='left')
        self.v_melmethod = tk.StringVar(value='register')
        ttk.Combobox(erow, textvariable=self.v_melmethod, width=12,
                     state='readonly',
                     values=['register', 'correlation', 'space']).pack(
            side='right')
        self.p_maxens = ParamRow(f, 'max cells per ensemble', '0', width=8)
        self.p_maxens.pack(**pad)
        tk.Label(f, text='Each ensemble becomes ONE Ableton track. 3 chord + '
                         '2 melodic + drums = 6 tracks. 0 = no cap on members.',
                 bg=PANEL_BG, fg=MUTED, font=('Helvetica', 8), anchor='w',
                 justify='left', wraplength=326).pack(**pad)

        mk_button(f, '⟳  Analyse', BTN_PRIMARY_BG, BTN_PRIMARY_FG,
                  BTN_PRIMARY_ABG, font=('Helvetica', 11, 'bold'),
                  command=self._run_analysis).pack(fill='x', padx=12,
                                                   pady=(8, 10))

        # ── 5. tempo & timing ──
        SectionLabel(f, '5 · tempo & timing').pack(**pad)
        self.lbl_bpm = tk.Label(f, text='suggested tempo: —', bg=PANEL_BG,
                                fg=ACCENT, font=MONO_FONT, anchor='w')
        self.lbl_bpm.pack(**pad)
        self.p_bpm = ParamRow(f, 'project BPM', '120', width=8)
        self.p_bpm.pack(**pad)
        self.v_timing = tk.StringVar(value='quantised')
        trow = tk.Frame(f, bg=PANEL_BG)
        trow.pack(**pad)
        for val, txt in (('quantised', 'quantised'), ('realtime', 'real time')):
            tk.Radiobutton(trow, text=txt, value=val, variable=self.v_timing,
                           bg=PANEL_BG, fg=TEXT, selectcolor=FIELD_BG,
                           activebackground=PANEL_BG, activeforeground=ACCENT,
                           font=LBL_FONT, highlightthickness=0, bd=0,
                           command=self._refresh_pianoroll).pack(side='left',
                                                                 padx=(0, 12))
        grow = tk.Frame(f, bg=PANEL_BG)
        grow.pack(**pad)
        tk.Label(grow, text='grid', bg=PANEL_BG, fg=TEXT,
                 font=LBL_FONT).pack(side='left')
        self.v_grid = tk.StringVar(value='1/16')
        ttk.Combobox(grow, textvariable=self.v_grid, width=7, state='readonly',
                     values=list(midi_out.GRIDS.keys())).pack(side='right')
        self.s_strength = SliderRow(f, 'quantise strength', 0.0, 1.0, 1.0)
        self.s_strength.pack(**pad)
        self.s_swing = SliderRow(f, 'swing', 0.0, 1.0, 0.0)
        self.s_swing.pack(**pad)
        self.p_speed = ParamRow(f, 'video playback speed', '2.0', width=8)
        self.p_speed.pack(**pad)
        self.p_maxlen = ParamRow(f, 'max track length (min)', '0', width=8)
        self.p_maxlen.pack(**pad)
        tk.Label(f, text='Length of the RESULT — the MIDI, the bounce and the '
                         'video all stop here. At 2x speed, 3 minutes of track '
                         'covers 6 minutes of recording. 0 = the whole thing.',
                 bg=PANEL_BG, fg=MUTED, font=('Helvetica', 8), anchor='w',
                 justify='left', wraplength=326).pack(**pad)
        tk.Label(f, text='Must match the speed-up used when you rendered the '
                         'blink-overlay video, or audio and video will drift.',
                 bg=PANEL_BG, fg=MUTED, font=('Helvetica', 8), anchor='w',
                 justify='left', wraplength=326).pack(**pad)

        # ── 6. note shaping ──
        SectionLabel(f, '6 · note shaping').pack(**pad)
        vrow = tk.Frame(f, bg=PANEL_BG)
        vrow.pack(**pad)
        self.p_vmin = ParamRow(vrow, 'velocity', '45', width=5)
        self.p_vmin.pack(side='left', expand=True, fill='x')
        self.p_vmax = ParamRow(vrow, 'to', '120', width=5)
        self.p_vmax.pack(side='left', expand=True, fill='x', padx=(8, 0))
        drow = tk.Frame(f, bg=PANEL_BG)
        drow.pack(**pad)
        tk.Label(drow, text='note length', bg=PANEL_BG, fg=TEXT,
                 font=LBL_FONT).pack(side='left')
        self.v_dur = tk.StringVar(value='fixed')
        ttk.Combobox(drow, textvariable=self.v_dur, width=12, state='readonly',
                     values=['fixed', 'until_next', 'decay']).pack(side='right')
        self.p_gate = ParamRow(f, 'gate (s)', '0.25', width=8)
        self.p_gate.pack(**pad)
        self.p_merge = ParamRow(f, 'chord merge window (s)', '0.30', width=8)
        self.p_merge.pack(**pad)
        self.v_voicing = tk.BooleanVar(value=True)
        self._check(f, 'always play full chord voicing',
                    self.v_voicing).pack(**pad)
        self.v_spread = tk.BooleanVar(value=True)
        self._check(f, 'spread colliding chord voices',
                    self.v_spread).pack(**pad)

        # ── 7. export ──
        SectionLabel(f, '7 · export midi').pack(**pad)
        mrow = tk.Frame(f, bg=PANEL_BG)
        mrow.pack(**pad)
        tk.Label(mrow, text='tracks', bg=PANEL_BG, fg=TEXT,
                 font=LBL_FONT).pack(side='left')
        self.v_trackmode = tk.StringVar(value='per_group')
        ttk.Combobox(mrow, textvariable=self.v_trackmode, width=12,
                     state='readonly',
                     values=['grouped', 'per_group', 'per_cell']
                     ).pack(side='right')
        mk_button(f, '♪  Export .mid', BTN_PRIMARY_BG, BTN_PRIMARY_FG,
                  BTN_PRIMARY_ABG, font=('Helvetica', 11, 'bold'),
                  command=self._export_midi).pack(fill='x', padx=12,
                                                  pady=(4, 10))

        # ── 8. render the blink video ──
        SectionLabel(f, '8 · render blink video').pack(**pad)
        vrow2 = tk.Frame(f, bg=PANEL_BG)
        vrow2.pack(**pad)
        tk.Label(vrow2, text='blink on', bg=PANEL_BG, fg=TEXT,
                 font=LBL_FONT).pack(side='left')
        self.v_blinksrc = tk.StringVar(value='notes')
        ttk.Combobox(vrow2, textvariable=self.v_blinksrc, width=18,
                     state='readonly',
                     values=['notes', 'events']).pack(side='right')
        tk.Label(f, text='"notes" follows the exported MIDI, so the blinks '
                         'land exactly where you hear them. "events" follows '
                         'the raw calcium activity.',
                 bg=PANEL_BG, fg=MUTED, font=('Helvetica', 8), anchor='w',
                 justify='left', wraplength=326).pack(**pad)
        strow = tk.Frame(f, bg=PANEL_BG)
        strow.pack(**pad)
        tk.Label(strow, text='style', bg=PANEL_BG, fg=TEXT,
                 font=LBL_FONT).pack(side='left')
        self.v_style = tk.StringVar(value='both')
        ttk.Combobox(strow, textvariable=self.v_style, width=18,
                     state='readonly',
                     values=['blink', 'ripple', 'both']).pack(side='right')
        tk.Label(f, text='"ripple" sends a wave out from each firing cell, '
                         'like a pebble in a pond — brighter and further for '
                         'bigger events.',
                 bg=PANEL_BG, fg=MUTED, font=('Helvetica', 8), anchor='w',
                 justify='left', wraplength=326).pack(**pad)
        rrow = tk.Frame(f, bg=PANEL_BG)
        rrow.pack(**pad)
        self.p_rspeed = ParamRow(rrow, 'wave px/s', '65', width=5)
        self.p_rspeed.pack(side='left', expand=True, fill='x')
        self.p_rwave = ParamRow(rrow, 'spacing', '20', width=5)
        self.p_rwave.pack(side='left', expand=True, fill='x', padx=(8, 0))
        rrow2 = tk.Frame(f, bg=PANEL_BG)
        rrow2.pack(**pad)
        self.p_rrings = ParamRow(rrow2, 'rings', '3', width=5)
        self.p_rrings.pack(side='left', expand=True, fill='x')
        self.p_rwidth = ParamRow(rrow2, 'thickness', '1.1', width=5)
        self.p_rwidth.pack(side='left', expand=True, fill='x', padx=(8, 0))
        rrow4 = tk.Frame(f, bg=PANEL_BG)
        rrow4.pack(**pad)
        tk.Label(rrow4, text='stroke', bg=PANEL_BG, fg=TEXT,
                 font=LBL_FONT).pack(side='left')
        self.v_rprofile = tk.StringVar(value='line')
        ttk.Combobox(rrow4, textvariable=self.v_rprofile, width=12,
                     state='readonly',
                     values=['line', 'gaussian']).pack(side='right')
        self.s_rwash = SliderRow(f, 'colour wash (toward white)', 0.0, 0.9, 0.3)
        self.s_rwash.pack(**pad)
        self.s_ropacity = SliderRow(f, 'wave opacity', 0.05, 1.0, 0.55)
        self.s_ropacity.pack(**pad)
        self.s_maskwash = SliderRow(f, 'mask pastel', 0.0, 0.9, 0.45)
        self.s_maskwash.pack(**pad)

        # live loop so speed and opacity can be set by eye
        self.ripple_preview = RipplePreview(f, self._preview_params)
        self.ripple_preview.pack(fill='x', padx=12, pady=(6, 2))
        rrow3 = tk.Frame(f, bg=PANEL_BG)
        rrow3.pack(**pad)
        self.p_rdecay = ParamRow(rrow3, 'fade (s)', '0.6', width=5)
        self.p_rdecay.pack(side='left', expand=True, fill='x')
        self.p_rlife = ParamRow(rrow3, 'reach (s)', '1.6', width=5)
        self.p_rlife.pack(side='left', expand=True, fill='x', padx=(8, 0))

        trow2 = tk.Frame(f, bg=PANEL_BG)
        trow2.pack(**pad)
        self.p_taurise = ParamRow(trow2, 'τ rise', '0.08', width=5)
        self.p_taurise.pack(side='left', expand=True, fill='x')
        self.p_taudecay = ParamRow(trow2, 'decay', '0.55', width=5)
        self.p_taudecay.pack(side='left', expand=True, fill='x', padx=(8, 0))
        self.s_gain = SliderRow(f, 'brightness', 0.2, 4.0, 1.0)
        self.s_gain.pack(**pad)
        self.v_showoff = tk.BooleanVar(value=True)
        self._check(f, 'show non-playing cells faintly',
                    self.v_showoff).pack(**pad)
        self.p_tail = ParamRow(f, 'tail (s)', '1.5', width=8)
        self.p_tail.pack(**pad)
        srow2 = tk.Frame(f, bg=PANEL_BG)
        srow2.pack(**pad)
        self.p_rscale = ParamRow(srow2, 'render scale', '1.0', width=5)
        self.p_rscale.pack(side='left', expand=True, fill='x')
        self.p_fstep = ParamRow(srow2, 'frame step', '1', width=5)
        self.p_fstep.pack(side='left', expand=True, fill='x', padx=(8, 0))
        prow3 = tk.Frame(f, bg=PANEL_BG)
        prow3.pack(**pad)
        tk.Label(prow3, text='encoder', bg=PANEL_BG, fg=TEXT,
                 font=LBL_FONT).pack(side='left')
        self.v_preset = tk.StringVar(value='veryfast')
        ttk.Combobox(prow3, textvariable=self.v_preset, width=12,
                     state='readonly',
                     values=['ultrafast', 'veryfast', 'medium',
                             'slow']).pack(side='right')
        tk.Label(f, text='Cost scales with pixels and frames. Scale 0.5 with '
                         'frame step 2 renders roughly 4x faster at the same '
                         'duration — good for auditioning, then go back to 1.0.',
                 bg=PANEL_BG, fg=MUTED, font=('Helvetica', 8), anchor='w',
                 justify='left', wraplength=326).pack(**pad)
        tk.Label(f, text='Length is set once in section 5 (max track length) '
                         'and applies to the MIDI and the video together, so '
                         'they always match.',
                 bg=PANEL_BG, fg=MUTED, font=('Helvetica', 8), anchor='w',
                 justify='left', wraplength=326).pack(**pad)
        self.v_previewfirst = tk.BooleanVar(value=True)
        self._check(f, 'render a short preview first',
                    self.v_previewfirst).pack(**pad)
        self.p_previewsec = ParamRow(f, 'preview length (s)', '12', width=8)
        self.p_previewsec.pack(**pad)
        self.prog = ttk.Progressbar(f, mode='determinate', maximum=100)
        self.prog.pack(fill='x', padx=12, pady=(2, 2))
        mk_button(f, '🎥  Render video', BTN_SECONDARY_BG, BTN_SECONDARY_FG,
                  BTN_SECONDARY_ABG, font=('Helvetica', 11, 'bold'),
                  command=self._render_video).pack(fill='x', padx=12,
                                                   pady=(2, 10))

        # ── 9. video sync ──
        SectionLabel(f, '9 · sync ableton bounce to video').pack(**pad)
        self.row_video = FileRow(f, 'imaging video',
                                 [('Video', '*.mp4 *.mov *.avi *.mkv'),
                                  ('All', '*.*')],
                                 lambda p: self._paths.__setitem__('video', p))
        self.row_video.pack(**pad)
        self.row_audio = FileRow(f, 'ableton bounce',
                                 [('Audio', '*.wav *.aif *.aiff *.mp3 *.flac'),
                                  ('All', '*.*')],
                                 lambda p: self._paths.__setitem__('audio', p))
        self.row_audio.pack(**pad)
        self.p_offset = ParamRow(f, 'audio offset (s)', '0.0', width=8)
        self.p_offset.pack(**pad)
        self.p_gain = ParamRow(f, 'gain (dB)', '0.0', width=8)
        self.p_gain.pack(**pad)
        frow = tk.Frame(f, bg=PANEL_BG)
        frow.pack(**pad)
        tk.Label(frow, text='length', bg=PANEL_BG, fg=TEXT,
                 font=LBL_FONT).pack(side='left')
        self.v_fit = tk.StringVar(value='video')
        ttk.Combobox(frow, textvariable=self.v_fit, width=10, state='readonly',
                     values=['video', 'audio', 'shortest']).pack(side='right')
        self.v_stretch = tk.BooleanVar(value=False)
        self._check(f, 'time-stretch bounce to video length',
                    self.v_stretch).pack(**pad)
        self.p_fade = ParamRow(f, 'fade out (s)', '0.5', width=8)
        self.p_fade.pack(**pad)
        brow2 = tk.Frame(f, bg=PANEL_BG)
        brow2.pack(fill='x', padx=12, pady=(2, 16))
        mk_button(brow2, 'Check', BTN_UTIL_BG, BTN_UTIL_FG, BTN_UTIL_ABG,
                  command=self._check_align).pack(side='left', expand=True,
                                                  fill='x', padx=(0, 4))
        mk_button(brow2, '🎬  Mux', BTN_SECONDARY_BG, BTN_SECONDARY_FG,
                  BTN_SECONDARY_ABG, command=self._do_mux).pack(
            side='left', expand=True, fill='x', padx=(4, 0))

    def _check(self, parent, text, var):
        return tk.Checkbutton(parent, text=text, variable=var, bg=PANEL_BG,
                              fg=TEXT, selectcolor=FIELD_BG, anchor='w',
                              activebackground=PANEL_BG,
                              activeforeground=ACCENT, font=LBL_FONT,
                              highlightthickness=0, bd=0)

    # ── right-hand panels ────────────────────────────────────────────────────

    def _build_roi_panel(self, parent):
        wrap = tk.Frame(parent, bg=DARK_BG)
        wrap.pack(fill='both', expand=True, padx=10, pady=(10, 0))

        bar = tk.Frame(wrap, bg=DARK_BG)
        bar.pack(fill='x', pady=(0, 6))
        tk.Label(bar, text='Click a cell to select it · set its role below',
                 bg=DARK_BG, fg=MUTED, font=LBL_FONT).pack(side='left')
        for role in ROLES:
            mk_button(bar, role, ROLE_COLOURS[role], '#0d0f14',
                      font=('Helvetica', 9, 'bold'),
                      command=lambda r=role: self._set_role(r)).pack(
                side='right', padx=3)
        tk.Label(bar, text='set role:', bg=DARK_BG, fg=TEXT,
                 font=LBL_FONT).pack(side='right', padx=(12, 4))

        bar2 = tk.Frame(wrap, bg=DARK_BG)
        bar2.pack(fill='x', pady=(0, 6))
        tk.Label(bar2, text='select:', bg=DARK_BG, fg=TEXT,
                 font=LBL_FONT).pack(side='left', padx=(0, 6))
        for txt, which in (('all', 'all'), ('none', 'none'),
                           ('invert', 'invert'), ('reset', 'reset')):
            mk_button(bar2, txt, BTN_UTIL_BG, BTN_UTIL_FG, BTN_UTIL_ABG,
                      font=LBL_FONT,
                      command=lambda w=which: self._bulk_role(w)).pack(
                side='left', padx=2)
        tk.Label(bar2, text='  keep busiest melodic', bg=DARK_BG, fg=TEXT,
                 font=LBL_FONT).pack(side='left', padx=(10, 4))
        self.v_topn = tk.StringVar(value='12')
        tk.Entry(bar2, textvariable=self.v_topn, width=5, bg=FIELD_BG,
                 fg=TEXT, relief='flat', font=MONO_FONT, justify='right',
                 insertbackground=TEXT, highlightthickness=1,
                 highlightbackground=BORDER).pack(side='left')
        mk_button(bar2, 'apply', BTN_UTIL_BG, BTN_UTIL_FG, BTN_UTIL_ABG,
                  font=LBL_FONT,
                  command=lambda: self._bulk_role('top')).pack(side='left',
                                                               padx=4)
        self.lbl_active = tk.Label(bar2, text='', bg=DARK_BG, fg=MUTED,
                                   font=LBL_FONT)
        self.lbl_active.pack(side='right')

        body = tk.Frame(wrap, bg=DARK_BG)
        body.pack(fill='both', expand=True)

        self.canvas = tk.Canvas(body, bg='#05070a', highlightthickness=1,
                                highlightbackground=BORDER, cursor='hand2')
        self.canvas.pack(side='left', fill='both', expand=True)
        self.canvas.bind('<Button-1>', self._on_canvas_click)
        self.canvas.bind('<Configure>', lambda e: self._redraw_canvas())

        info = tk.Frame(body, bg=PANEL_BG, width=250)
        info.pack(side='right', fill='y', padx=(8, 0))
        info.pack_propagate(False)
        SectionLabel(info, 'selected cell').pack(fill='x', padx=10, pady=(8, 2))
        self.lbl_cell = tk.Label(info, text='—', bg=PANEL_BG, fg=TEXT,
                                 font=MONO_FONT, anchor='nw', justify='left',
                                 wraplength=228)
        self.lbl_cell.pack(fill='x', padx=10)
        SectionLabel(info, 'activity').pack(fill='x', padx=10, pady=(10, 2))
        self.trace_canvas = tk.Canvas(info, bg='#05070a', height=110,
                                      highlightthickness=1,
                                      highlightbackground=BORDER)
        self.trace_canvas.pack(fill='x', padx=10)
        SectionLabel(info, 'summary').pack(fill='x', padx=10, pady=(10, 2))
        self.lbl_summary = tk.Label(info, text='—', bg=PANEL_BG, fg=MUTED,
                                    font=('Courier', 9), anchor='nw',
                                    justify='left', wraplength=228)
        self.lbl_summary.pack(fill='both', padx=10, pady=(0, 10))

    def _build_bottom(self, parent):
        bottom = tk.Frame(parent, bg=DARK_BG)
        bottom.pack(fill='x', padx=10, pady=10)

        tk.Label(bottom, text='PIANO ROLL PREVIEW', bg=DARK_BG, fg=ACCENT,
                 font=('Helvetica', 9, 'bold'), anchor='w').pack(fill='x')
        self.roll = tk.Canvas(bottom, bg='#05070a', height=150,
                              highlightthickness=1, highlightbackground=BORDER)
        self.roll.pack(fill='x', pady=(2, 8))
        self.roll.bind('<Configure>', lambda e: self._refresh_pianoroll())

        self.log = tk.Text(bottom, height=8, bg='#080a10', fg=TEXT,
                           font=('Courier', 9), relief='flat', bd=0,
                           highlightthickness=1, highlightbackground=BORDER,
                           wrap='word')
        self.log.pack(fill='x')
        for tag, col in (('ok', ACCENT), ('err', DANGER), ('warn', WARN),
                         ('info', ACCENT2), ('', TEXT)):
            self.log.tag_config(tag, foreground=col)
        self.log.config(state='disabled')

    # ── logging / threading ──────────────────────────────────────────────────

    def _log(self, msg, level=''):
        self._q.put(('log', str(msg), level))

    def _poll(self):
        try:
            while True:
                item = self._q.get_nowait()
                if item[0] == 'log':
                    self.log.config(state='normal')
                    self.log.insert('end', item[1] + '\n', item[2])
                    self.log.see('end')
                    self.log.config(state='disabled')
                elif item[0] == 'call':
                    item[1]()
        except queue.Empty:
            pass
        self.after(80, self._poll)

    def _ui(self, fn):
        self._q.put(('call', fn))

    def _thread(self, fn):
        if self._busy:
            self._log('busy — wait for the current job to finish', 'warn')
            return

        def runner():
            self._busy = True
            try:
                fn()
            except Exception as exc:
                self._log(f'error: {exc}', 'err')
                self._log(traceback.format_exc()[-600:], 'err')
            finally:
                self._busy = False

        threading.Thread(target=runner, daemon=True).start()

    # ── parameter gathering ──────────────────────────────────────────────────

    def _gather(self) -> dict:
        """
        Snapshot every control into plain Python values.

        Tk variables may only be touched from the thread running the event
        loop, so worker threads never read a widget — they are handed this
        dict instead.
        """
        return dict(
            fs=self.p_fps.get_float(None),
            neuropil=self.p_neu.get_float(0.7) or 0.7,
            mcmc=self._paths.get('mcmc'),
            baseline_pct=self.p_basepct.get_float(30) or 30,
            pitch_lo=self.p_plo.get_float(10) or 10,
            pitch_hi=self.p_phi.get_float(90) or 90,
            center=self.p_center.get_int(60) or 60,
            octaves=self.p_oct.get_float(4) or 4,
            invert=self.v_invert.get(),
            scale=self.v_scale.get(), root=self.v_root.get(),
            threshold=self.s_thresh.get(),
            min_kurtosis=self.s_kurt.get(),
            max_rate=self.p_maxrate.get_float(1.5),
            drum_min_rate=self.p_drumrate.get_float(0.04) or 0.0,
            periodicity=self.s_period.get(),
            drum_method=self.v_drummethod.get(),
            prominence=self.s_prom.get(),
            always_suggest=self.v_alwayssuggest.get(),
            max_drums=self.p_maxdrum.get_int(6) or 6,
            bpm_lo=self.p_bpmlo.get_float(70) or 70,
            bpm_hi=self.p_bpmhi.get_float(160) or 160,
            corr=self.s_corr.get(),
            chord_size=self.p_chordmax.get_int(4) or 4,
            n_chord_groups=self.p_nchord.get_int(3) or 0,
            n_melodic_ensembles=self.p_nmel.get_int(2) or 0,
            n_chord_alternates=self.p_naltc.get_int(2) or 0,
            n_melodic_alternates=self.p_naltm.get_int(2) or 0,
            melodic_method=self.v_melmethod.get(),
            max_cells_per_ensemble=self.p_maxens.get_int(0) or 0,
            style=self.v_style.get(),
            rspeed=self.p_rspeed.get_float(65.0) or 65.0,
            ropacity=self.s_ropacity.get(),
            maskwash=self.s_maskwash.get(),
            preview_first=self.v_previewfirst.get(),
            preview_seconds=self.p_previewsec.get_float(12.0) or 12.0,
            rwave=self.p_rwave.get_float(20.0) or 20.0,
            rrings=self.p_rrings.get_int(3) or 3,
            rwidth=self.p_rwidth.get_float(1.1) or 1.1,
            rprofile=self.v_rprofile.get(),
            rwash=self.s_rwash.get(),
            rdecay=self.p_rdecay.get_float(0.6) or 0.6,
            rlife=self.p_rlife.get_float(1.6) or 1.6,
            drums=self.v_drums.get(), chords=self.v_chords.get(),
            bpm=self.p_bpm.get_float(120) or 120,
            timing=self.v_timing.get(), grid=self.v_grid.get(),
            strength=self.s_strength.get(), swing=self.s_swing.get(),
            speed=self.p_speed.get_float(1.0) or 1.0,
            vmin=self.p_vmin.get_int(45) or 45,
            vmax=self.p_vmax.get_int(120) or 120,
            dur_mode=self.v_dur.get(),
            gate=self.p_gate.get_float(0.25) or 0.25,
            merge=self.p_merge.get_float(0.3) or 0.3,
            voicing=self.v_voicing.get(), spread=self.v_spread.get(),
            track_mode=self.v_trackmode.get(),
            video=self.row_video.get() or self._paths.get('video', ''),
            audio=self.row_audio.get() or self._paths.get('audio', ''),
            offset=self.p_offset.get_float(0.0) or 0.0,
            gain=self.p_gain.get_float(0.0) or 0.0,
            fit=self.v_fit.get(), stretch=self.v_stretch.get(),
            fade=self.p_fade.get_float(0.0) or 0.0,
            blink_source=self.v_blinksrc.get(),
            tau_rise=self.p_taurise.get_float(0.08) or 0.08,
            tau_decay=self.p_taudecay.get_float(0.55) or 0.55,
            vgain=self.s_gain.get(),
            show_inactive=self.v_showoff.get(),
            tail=self.p_tail.get_float(1.5) or 0.0,
            max_len_min=self.p_maxlen.get_float(0.0) or 0.0,
            rscale=self.p_rscale.get_float(1.0) or 1.0,
            fstep=self.p_fstep.get_int(1) or 1,
            preset=self.v_preset.get(),
        )

    # ── loading ──────────────────────────────────────────────────────────────

    def _on_mcmc(self, path):
        self._paths['mcmc'] = path
        self.row_mcmc.set_status('ok')
        self._log(f'MCMC file queued: {os.path.basename(path)} '
                  f'(reload the folder to apply)', 'info')

    def _browse_folder(self):
        folder = filedialog.askdirectory(title='Select suite2p output folder')
        if not folder:
            return
        self._paths['folder'] = folder
        opts = self._gather()
        self._thread(lambda: self._load_data(folder, opts))

    def _load_data(self, folder, opts):
        """Runs on a worker thread — `opts` must already be a plain dict."""
        self._log(f'── loading {folder}', 'info')
        rec = s2p_io.load_recording(
            folder=folder,
            mcmc_path=opts['mcmc'],
            fs=opts['fs'],
            neuropil_coeff=opts['neuropil'],
            log=lambda m: self._log('  ' + m))
        self.rec = rec
        self.result = None
        self.notes = []
        self._sel = None

        txt = (f'{rec.n_cells} cells · {rec.n_frames} frames · '
               f'{rec.fs:.2f} Hz · {rec.duration:.1f}s'
               f'\nevents from: {rec.spike_source or "dF/F"}')
        self._ui(lambda: self.lbl_data.config(text=txt, fg=ACCENT))
        self._ui(lambda: self.p_fps.set(f'{rec.fs:.3f}'))
        self._prepare_canvas()
        self._log(f'loaded {rec.n_cells} cells', 'ok')
        self._log('now press Analyse.', 'info')

    def _prepare_canvas(self):
        if not HAVE_PIL or self.rec is None:
            return
        rec = self.rec
        img = rec.mean_img
        if img is None:
            h = int(max(np.max(np.asarray(s['ypix'])) for s in rec.stat)) + 1
            w = int(max(np.max(np.asarray(s['xpix'])) for s in rec.stat)) + 1
            img = np.zeros((h, w), dtype=np.float32)
        img = np.asarray(img, dtype=np.float32)
        lo, hi = np.percentile(img, [1, 99.5])
        if hi <= lo:
            hi = lo + 1.0
        norm = np.clip((img - lo) / (hi - lo), 0, 1)
        grey = (norm * 165).astype(np.uint8)
        self._base_rgb = np.dstack([grey, grey, grey])

        h, w = img.shape
        self._label_map = rec.label_map((h, w))
        self._cell_pix = []
        for s in rec.stat[:rec.n_cells]:
            try:
                y = np.asarray(s['ypix']).astype(int)
                x = np.asarray(s['xpix']).astype(int)
                ok = (y >= 0) & (y < h) & (x >= 0) & (x < w)
                self._cell_pix.append(np.ravel_multi_index((y[ok], x[ok]),
                                                           (h, w)))
            except Exception:
                self._cell_pix.append(np.zeros(0, dtype=np.int64))
        self._ui(self._redraw_canvas)

    # ── canvas drawing ───────────────────────────────────────────────────────

    def _cell_colour(self, c, plo, phi):
        return colours.cell_colour(c, plo, phi)

    def _overlay_rgb(self):
        if self._base_rgb is None:
            return None
        rgb = self._base_rgb.copy()
        flat = rgb.reshape(-1, 3)
        if self.result is None:
            for pix in self._cell_pix:
                if len(pix):
                    flat[pix] = (0.45 * flat[pix] + 0.55 *
                                 np.array([74, 80, 100])).astype(np.uint8)
            return rgb

        plo, phi = colours.melodic_pitch_range(self.result.cells)
        for c in self.result.cells:
            pix = self._cell_pix[c.index] if c.index < len(self._cell_pix) else None
            if pix is None or not len(pix):
                continue
            col = np.array(self._cell_colour(c, plo, phi), dtype=np.float32)
            alpha = 0.30 if c.role == 'off' else 0.72
            if self._sel is not None and c.index == self._sel:
                col = np.array([255, 255, 255], dtype=np.float32)
                alpha = 0.95
            flat[pix] = ((1 - alpha) * flat[pix] + alpha * col).astype(np.uint8)
        return rgb

    def _redraw_canvas(self):
        if not HAVE_PIL or self._base_rgb is None:
            return
        rgb = self._overlay_rgb()
        if rgb is None:
            return
        cw = max(50, self.canvas.winfo_width())
        ch = max(50, self.canvas.winfo_height())
        h, w = rgb.shape[:2]
        scale = min(cw / w, ch / h)
        nw, nh = max(1, int(w * scale)), max(1, int(h * scale))
        im = Image.fromarray(rgb).resize((nw, nh), Image.NEAREST)
        self._photo = ImageTk.PhotoImage(im)
        self._img_scale = scale
        self._img_off = ((cw - nw) // 2, (ch - nh) // 2)
        self.canvas.delete('all')
        self.canvas.create_image(self._img_off[0], self._img_off[1],
                                 image=self._photo, anchor='nw')

    def _on_canvas_click(self, event):
        if self._label_map is None:
            return
        ox, oy = self._img_off
        x = int((event.x - ox) / max(1e-6, self._img_scale))
        y = int((event.y - oy) / max(1e-6, self._img_scale))
        h, w = self._label_map.shape
        if 0 <= x < w and 0 <= y < h:
            lab = int(self._label_map[y, x])
            self._sel = (lab - 1) if lab > 0 else None
        else:
            self._sel = None      # clicking the letterbox clears the selection
        self._redraw_canvas()
        self._show_cell()

    def _show_cell(self):
        if self._sel is None or self.result is None:
            self.lbl_cell.config(text='—')
            self.trace_canvas.delete('all')
            return
        c = self.result.cells[self._sel]
        lines = [
            f'cell {c.index}  (roi {c.roi_id})',
            f'role      {c.role}',
            f'note      {c.label}',
            f'baseline  {c.baseline:,.1f}',
            f'kurtosis  {c.kurtosis:.1f}'
            + ('  (below cut)' if c.excluded and not c.continuous else '')
            + ('  (always firing)' if c.continuous else ''),
            f'events    {c.n_events}  ({c.rate:.2f}/s)',
            f'period    {c.period:.2f}s → {c.bpm:.1f} BPM',
            f'fft peak  {c.peak_freq:.3f} Hz',
            f'prominence {c.prominence:.2f}×',
            f'periodic. {c.periodicity:.2f}',
        ]
        if c.group >= 0:
            mates = [str(i) for i in self.result.groups[c.group]
                     if i != c.index]
            lines.append(f'chord {c.group + 1} with {", ".join(mates)}')
        self.lbl_cell.config(text='\n'.join(lines))
        self._draw_trace(c)

    def _draw_trace(self, c):
        cv = self.trace_canvas
        cv.delete('all')
        if self.result is None or self.result.traces is None:
            return
        w = max(50, cv.winfo_width())
        h = max(40, cv.winfo_height())
        tr = np.asarray(self.result.traces[c.index], dtype=np.float64)
        if tr.size < 2:
            return
        lo, hi = float(tr.min()), float(tr.max())
        if hi <= lo:
            hi = lo + 1.0
        n = min(len(tr), w)
        idx = np.linspace(0, len(tr) - 1, n).astype(int)
        vals = (tr[idx] - lo) / (hi - lo)
        pts = []
        for i, v in enumerate(vals):
            pts += [i * (w / max(1, n - 1)), h - 6 - v * (h - 16)]
        cv.create_line(*pts, fill=ACCENT, width=1)
        dur = self.rec.duration if self.rec else 1.0
        for t in self.result.events[c.index]:
            x = (float(t) / max(1e-9, dur)) * w
            cv.create_line(x, h - 5, x, h, fill=WARN, width=1)

    # ── analysis ─────────────────────────────────────────────────────────────

    def _run_analysis(self):
        if self.rec is None:
            messagebox.showwarning('No data', 'Load a suite2p folder first.')
            return
        opts = self._gather()
        self._thread(lambda: self._analysis_job(opts))

    def _analysis_job(self, opts):
        self._log('── analysing', 'info')
        res = an.analyse(
            self.rec,
            baseline_pct=opts['baseline_pct'],
            pitch_p_lo=opts['pitch_lo'], pitch_p_hi=opts['pitch_hi'],
            center_note=opts['center'], octaves=opts['octaves'],
            invert_pitch=opts['invert'],
            scale=opts['scale'], root=opts['root'],
            spks_threshold=opts['threshold'],
            min_kurtosis=opts['min_kurtosis'],
            max_event_rate=(opts['max_rate']
                            if opts['max_rate'] is not None else 1.5),
            drum_min_rate=opts['drum_min_rate'],
            drum_method=opts['drum_method'],
            drum_min_periodicity=opts['periodicity'],
            drum_min_prominence=opts['prominence'],
            drum_always_suggest=opts['always_suggest'],
            max_drums=opts['max_drums'],
            bpm_lo=opts['bpm_lo'], bpm_hi=opts['bpm_hi'],
            corr_r_min=opts['corr'], corr_max_size=opts['chord_size'],
            n_chord_groups=opts['n_chord_groups'],
            n_melodic_ensembles=opts['n_melodic_ensembles'],
            n_chord_alternates=opts['n_chord_alternates'],
            n_melodic_alternates=opts['n_melodic_alternates'],
            melodic_method=opts['melodic_method'],
            max_cells_per_ensemble=opts['max_cells_per_ensemble'],
            enable_drums=opts['drums'], enable_chords=opts['chords'],
            log=lambda m: self._log('  ' + m))
        self.result = res
        self._ui(self._after_analysis)

    def _after_analysis(self):
        res = self.result
        self.lbl_bpm.config(
            text=f'suggested tempo: {res.bpm_suggested:.1f} BPM')
        self.p_bpm.set(f'{res.bpm_suggested:.1f}')
        self._update_summary()
        self._redraw_canvas()
        self._show_cell()
        self._rebuild_notes()
        self._update_active_label()

    def _bulk_role(self, which):
        """Turn whole sets of cells on or off without clicking each one."""
        if self.result is None:
            self._log('run Analyse first', 'warn')
            return
        cells = self.result.cells

        # cells that failed the kurtosis gate stay out of every bulk operation
        cells = [c for c in cells if not c.excluded]

        if which == 'none':
            for c in cells:
                c.role = 'off'
        elif which in ('all', 'reset'):
            for c in cells:
                c.role = c.auto_role if which == 'reset' else (
                    c.auto_role if c.auto_role != 'off' else
                    ('melody' if c.n_events else 'off'))
                c.group = c.auto_group if c.role == 'chord' else -1
        elif which == 'invert':
            for c in cells:
                if c.role == 'off':
                    c.role = c.auto_role if c.auto_role != 'off' else 'melody'
                    c.group = c.auto_group if c.role == 'chord' else -1
                else:
                    c.role = 'off'
                    c.group = -1
        elif which == 'top':
            try:
                n = int(float(self.v_topn.get()))
            except ValueError:
                n = 12
            # drums and chord groups carry the structure, so they are kept
            # regardless; the limit thins out the melodic voices, which are
            # what turn a busy recording into an unlistenable wall of notes.
            structural = {c.index for c in cells
                          if c.auto_role in ('drum', 'chord')}
            melodic = sorted((c for c in cells
                              if c.index not in structural and c.n_events),
                             key=lambda c: -c.n_events)
            keep = structural | {c.index for c in melodic[:max(0, n)]}
            for c in cells:
                if c.index in keep:
                    c.role = c.auto_role if c.auto_role != 'off' else 'melody'
                    c.group = c.auto_group if c.role == 'chord' else -1
                else:
                    c.role, c.group = 'off', -1
            self._log(f'kept {len(structural)} drum/chord cells + the '
                      f'{min(n, len(melodic))} busiest melodic cells', 'ok')

        # a chord group needs at least two surviving voices to still be a chord
        for g, members in enumerate(self.result.groups):
            live = [i for i in members if cells[i].role == 'chord']
            if len(live) < 2:
                for i in live:
                    cells[i].role, cells[i].group = 'melody', -1

        self._redraw_canvas()
        self._show_cell()
        self._rebuild_notes()
        self._update_active_label()

    def _update_active_label(self):
        if self.result is None:
            return
        n = sum(1 for c in self.result.cells if c.role != 'off')
        self.lbl_active.config(
            text=f'{n}/{len(self.result.cells)} cells playing')
        self._update_summary()

    def _update_summary(self):
        """Reflects the CURRENT roles, including anything edited by hand."""
        res = self.result
        if res is None:
            return
        counts = {r: sum(1 for c in res.cells if c.role == r) for r in ROLES}
        live_groups = {c.group for c in res.cells
                       if c.role == 'chord' and c.group >= 0}
        n_excl = sum(1 for c in res.cells if c.excluded)
        summary = [f'{counts["drum"]:>3} drum   {counts["chord"]:>3} chord',
                   f'{counts["melody"]:>3} melody {counts["off"]:>3} off',
                   f'{len(live_groups)} chord group(s)']
        n_cont = sum(1 for c in res.cells if c.continuous)
        if n_excl:
            summary.append(f'{n_excl} below kurtosis cut')
        if n_cont:
            summary.append(f'{n_cont} dropped: always firing')
        for c in sorted((c for c in res.cells if c.role == 'drum'),
                        key=lambda c: -c.period):
            summary.append(f'  {c.drum_name:<10}{c.bpm:6.1f} BPM '
                           f'{c.prominence:5.1f}×')
        ranked = sorted(res.cells, key=lambda c: -c.prominence)[:5]
        if ranked and ranked[0].prominence > 0:
            summary.append('most rhythmic:')
            for c in ranked:
                summary.append(f'  cell {c.index:<4}{c.prominence:5.1f}× '
                               f'{c.bpm:6.1f} BPM')
        if res.bpm_candidates:
            alts = ', '.join(f'{b:.0f}' for b, _ in res.bpm_candidates[1:4])
            if alts:
                summary.append(f'alt tempi: {alts}')
        self.lbl_summary.config(text='\n'.join(summary))

    def _set_role(self, role):
        if self.result is None or self._sel is None:
            self._log('select a cell on the image first', 'warn')
            return
        c = self.result.cells[self._sel]
        c.role = role
        if role == 'drum' and c.drum_note is None:
            c.drum_note, c.drum_name = an.DRUM_KIT[0]
        if role != 'chord':
            c.group = -1
        self._log(f'cell {c.index} → {role}', 'ok')
        self._redraw_canvas()
        self._show_cell()
        self._rebuild_notes()
        self._update_active_label()

    # ── notes / piano roll ───────────────────────────────────────────────────

    def _rebuild_notes(self, opts=None):
        """Always runs on the main thread — it reads and redraws widgets."""
        if self.result is None:
            return
        opts = opts if opts is not None else self._gather()
        # keep chord groups consistent with any manual role edits
        for g, members in enumerate(self.result.groups):
            self.result.groups[g] = [i for i in members
                                     if self.result.cells[i].role == 'chord']
        self.notes = an.build_notes(
            self.result,
            vel_min=opts['vmin'], vel_max=opts['vmax'],
            duration_mode=opts['dur_mode'],
            gate_seconds=opts['gate'],
            chord_merge=opts['merge'],
            chord_full_voicing=opts['voicing'],
            chord_spread=opts['spread'],
            limit_seconds=(opts['max_len_min'] * 60.0 * opts['speed']
                           if opts['max_len_min'] > 0 else 0.0),
            log=lambda m: self._log('  ' + m))
        self._refresh_pianoroll()

    def _refresh_pianoroll(self):
        cv = self.roll
        cv.delete('all')
        if not self.notes:
            return
        w = max(100, cv.winfo_width())
        h = max(60, cv.winfo_height())
        pad = 4

        bpm = self.p_bpm.get_float(120) or 120
        speed = self.p_speed.get_float(1.0) or 1.0
        quant = self.v_timing.get() == 'quantised'

        def beats(t):
            b = midi_out.seconds_to_beats(t, bpm, speed)
            if quant:
                b = midi_out.quantise_beats(b, self.v_grid.get(),
                                            self.s_strength.get(),
                                            self.s_swing.get())
            return max(0.0, b)

        pos = [(beats(n.time), n) for n in self.notes]
        bmax = max(b for b, _ in pos) or 1.0
        pitches = [n.pitch for _, n in pos]
        plo, phi = min(pitches), max(pitches)
        if phi <= plo:
            phi = plo + 1

        # bar lines
        bars = int(bmax // 4) + 1
        for bar in range(bars + 1):
            x = pad + (bar * 4 / bmax) * (w - 2 * pad)
            cv.create_line(x, 0, x, h, fill='#1a1e2a')

        colours = {'drums': ROLE_COLOURS['drum'],
                   'chords': ROLE_COLOURS['chord'],
                   'melody': ROLE_COLOURS['melody']}

        # Tk slows to a crawl past a few thousand canvas items, so very dense
        # scores are drawn as an evenly-spaced sample. The export is unaffected.
        cap = 4000
        step = max(1, len(pos) // cap)
        shown = pos[::step]
        for b, n in shown:
            x = pad + (b / bmax) * (w - 2 * pad)
            d_beats = midi_out.seconds_to_beats(n.duration, bpm, speed)
            bw = max(2.0, (d_beats / bmax) * (w - 2 * pad))
            y = h - pad - 14 - ((n.pitch - plo) / (phi - plo)) * (h - 2 * pad - 20)
            cv.create_rectangle(x, y, x + bw, y + 4, outline='',
                                fill=colours.get(n.track, TEXT))

        legend = (f'{len(self.notes)} notes · {bmax / 4:.1f} bars · '
                  f'{bpm:.0f} BPM · {an.note_name(plo)}–{an.note_name(phi)}'
                  + (f' · showing 1 in {step}' if step > 1 else ''))
        cv.create_rectangle(0, h - 14, w, h, fill='#05070a', outline='')
        cv.create_text(w - 6, h - 7, anchor='e', text=legend, fill=MUTED,
                       font=('Courier', 8))
        for i, (track, col) in enumerate(colours.items()):
            cv.create_rectangle(8 + i * 74, h - 10, 18 + i * 74, h - 5,
                                fill=col, outline='')
            cv.create_text(22 + i * 74, h - 7, anchor='w', text=track,
                           fill=MUTED, font=('Courier', 8))

    # ── export ───────────────────────────────────────────────────────────────

    def _default_out(self, suffix):
        base = self.rec.source_dir if self.rec and self.rec.source_dir else '.'
        return os.path.join(base, f'neuro2midi{suffix}')

    def _export_midi(self):
        if self.result is None:
            messagebox.showwarning('Nothing to export', 'Run Analyse first.')
            return
        opts = self._gather()
        self._rebuild_notes(opts)
        if not self.notes:
            messagebox.showwarning('Nothing to export',
                                   'No cells are producing notes.')
            return
        path = filedialog.asksaveasfilename(
            title='Save MIDI', defaultextension='.mid',
            initialfile=Path(self._default_out('.mid')).name,
            initialdir=str(Path(self._default_out('.mid')).parent),
            filetypes=[('MIDI', '*.mid')])
        if not path:
            return

        def job():
            self._log('── exporting MIDI', 'info')
            self.meta = midi_out.write_midi(
                path, self.notes,
                bpm=opts['bpm'], timing=opts['timing'], grid=opts['grid'],
                strength=opts['strength'], swing=opts['swing'],
                speed=opts['speed'], track_mode=opts['track_mode'],
                cells=self.result.cells,
                log=lambda m: self._log('  ' + m))
            self._log(f'MIDI ready → {path}', 'ok')
            self._log('In Ableton: File ▸ Import MIDI File, keep the project '
                      f'at {self.meta["bpm"]:.1f} BPM, start at bar 1.', 'info')

        self._thread(job)

    # ── live ripple preview ──────────────────────────────────────────────────

    def _preview_params(self):
        """Read by the looping preview widget, ~25x a second."""
        try:
            wash = self.s_rwash.get()
            base = colours.wash((120, 220, 235), wash)
            mask = colours.wash((120, 220, 235), self.s_maskwash.get())
            return dict(
                speed=self.p_rspeed.get_float(65.0) or 65.0,
                opacity=self.s_ropacity.get(),
                rings=self.p_rrings.get_int(3) or 3,
                wavelength=self.p_rwave.get_float(20.0) or 20.0,
                decay=self.p_rdecay.get_float(0.6) or 0.6,
                lifetime=self.p_rlife.get_float(1.6) or 1.6,
                colour=base, mask_colour=mask)
        except Exception:
            return {}

    # ── render the blink video ───────────────────────────────────────────────

    def _render_video(self):
        if self.result is None:
            messagebox.showwarning('Nothing to render', 'Run Analyse first.')
            return
        if self.rec is None or self.rec.mean_img is None:
            messagebox.showwarning('No mean projection',
                                   'ops.npy has no mean image to draw on.')
            return
        opts = self._gather()
        self._rebuild_notes(opts)
        if opts['blink_source'] == 'notes' and not self.notes:
            messagebox.showwarning('Nothing to render',
                                   'No notes — select some cells first.')
            return
        out = filedialog.asksaveasfilename(
            title='Save blink video', defaultextension='.mp4',
            initialfile='neuro2midi_blink.mp4',
            initialdir=str(Path(self._default_out('.mp4')).parent),
            filetypes=[('MP4', '*.mp4')])
        if not out:
            return
        notes = list(self.notes)

        def job():
            if opts['preview_first']:
                # A short clip first, so a look can be rejected in seconds
                # rather than after the whole render.
                prev = os.path.splitext(out)[0] + '_preview.mp4'
                secs = max(1.0, float(opts['preview_seconds']))
                self._log(f'── preview: first {secs:.0f}s of video', 'info')
                self._render_once(prev, notes, opts,
                                  limit_minutes=(secs * opts['speed']) / 60.0)
                self._log(f'preview ready → {prev}', 'ok')
                _open_file(prev)
                if not self._ask_continue(prev):
                    self._log('stopped after the preview — adjust and rerun',
                              'warn')
                    return
            self._log('── rendering blink video', 'info')
            self._render_once(out, notes, opts,
                              limit_minutes=opts['max_len_min'] * opts['speed'])
            self._log(f'video ready → {out}', 'ok')
            self._ui(lambda: self.row_video.var.set(out))
            self._ui(lambda: self.row_video.set_status('ok'))
            self._ui(lambda: self.prog.config(value=0))

        self._thread(job)

    def _render_once(self, path, notes, opts, limit_minutes):
        video_out.render_blink_video(
                self.rec, self.result, path, notes=notes,
                source=opts['blink_source'], style=opts['style'],
                ripple_speed=opts['rspeed'], ripple_wavelength=opts['rwave'],
                ripple_rings=opts['rrings'], ripple_width=opts['rwidth'],
                ripple_decay=opts['rdecay'], ripple_lifetime=opts['rlife'],
                ripple_profile=opts['rprofile'], ripple_wash=opts['rwash'],
                ripple_opacity=opts['ropacity'], mask_wash=opts['maskwash'],
                bpm=opts['bpm'], speed=opts['speed'],
                timing=opts['timing'], grid=opts['grid'],
                strength=opts['strength'], swing=opts['swing'],
                tau_rise=opts['tau_rise'], tau_decay=opts['tau_decay'],
                gain=opts['vgain'], show_inactive=opts['show_inactive'],
                tail_seconds=opts['tail'], limit_minutes=limit_minutes,
                render_scale=opts['rscale'], frame_step=opts['fstep'],
                encoder_preset=opts['preset'],
                progress_cb=self._progress,
                log=lambda m: self._log('  ' + m))

    def _ask_continue(self, preview_path):
        """Ask on the MAIN thread whether the full render should go ahead."""
        answer = {}
        done = threading.Event()

        def ask():
            try:
                answer['go'] = messagebox.askyesno(
                    'Preview rendered',
                    f'Preview saved as:\n{os.path.basename(preview_path)}\n\n'
                    'Continue with the full render?')
            except Exception:
                answer['go'] = True
            done.set()

        self._ui(ask)
        done.wait(timeout=600)
        return bool(answer.get('go', False))

    def _progress(self, frac, msg):
        self._ui(lambda: self.prog.config(value=100 * float(frac)))

    # ── video sync ───────────────────────────────────────────────────────────

    def _sync_inputs(self):
        opts = self._gather()
        if not opts['video'] or not opts['audio']:
            messagebox.showwarning('Missing files',
                                   'Choose both the imaging video and the '
                                   'Ableton bounce.')
            return None
        return opts

    def _check_align(self):
        opts = self._sync_inputs()
        if not opts:
            return
        video, audio = opts['video'], opts['audio']

        def job():
            self._log('── checking alignment', 'info')
            meta = self.meta or av_sync.load_sidecar(
                self._default_out('.json'))
            rep = av_sync.check_alignment(audio, video, meta)
            if rep.get('is_clip'):
                self._log('  video is a preview clip — comparing the overlap')
            self._log(f'  video {rep["video_duration"] or "?"}s · '
                      f'audio {rep["audio_duration"] or "?"}s · '
                      f'expected {rep["expected_audio"] or "?"}s')
            for wmsg in rep['warnings']:
                self._log('  ! ' + wmsg, 'warn')
            if not rep['warnings']:
                self._log('  alignment looks good — offset 0 should be right.',
                          'ok')

        self._thread(job)

    def _do_mux(self):
        opts = self._sync_inputs()
        if not opts:
            return
        video, audio = opts['video'], opts['audio']
        out = filedialog.asksaveasfilename(
            title='Save synced video', defaultextension='.mp4',
            initialfile='neuro2midi_synced.mp4',
            initialdir=str(Path(video).parent),
            filetypes=[('MP4', '*.mp4')])
        if not out:
            return

        def job():
            self._log('── muxing audio onto video', 'info')
            av_sync.mux(video, audio, out,
                        offset=opts['offset'], gain_db=opts['gain'],
                        fit=opts['fit'], stretch_to_video=opts['stretch'],
                        fade_out=opts['fade'],
                        log=lambda m: self._log('  ' + m))
            self._log(f'done → {out}', 'ok')

        self._thread(job)


def main():
    app = App()
    app.mainloop()


if __name__ == '__main__':
    main()
