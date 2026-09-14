"""
theme.py — dark palette + small Tk widget helpers.

Colours are kept identical to roi_blink_overlay.py so the two apps look like
siblings. If roi_blink_overlay is importable we borrow its widgets directly;
otherwise we fall back to the light-weight versions defined here.
"""

import tkinter as tk
from tkinter import filedialog

# ── Palette (matches roi_blink_overlay.py) ───────────────────────────────────
DARK_BG  = '#0d0f14'
PANEL_BG = '#13161e'
FIELD_BG = '#1a1e2a'
BORDER   = '#2e3347'
ACCENT   = '#4af0b0'
ACCENT2  = '#5b8fff'
TEXT     = '#d8dce8'
MUTED    = '#7a8296'
WARN     = '#f0a84a'
DANGER   = '#f05b5b'
BTN_BG   = '#222736'

BTN_PRIMARY_BG, BTN_PRIMARY_FG, BTN_PRIMARY_ABG = '#22c97a', '#000000', '#2ee88a'
BTN_SECONDARY_BG, BTN_SECONDARY_FG, BTN_SECONDARY_ABG = '#1a5f9e', '#ffffff', '#2070b8'
BTN_UTIL_BG, BTN_UTIL_FG, BTN_UTIL_ABG = '#2e3347', '#c8ccd8', '#3a4060'

MONO_FONT = ('Courier', 10)
UI_FONT   = ('Helvetica', 10)
LBL_FONT  = ('Helvetica', 9)

# Role colours used on the ROI canvas and piano roll
ROLE_COLOURS = {
    'off':    '#4a5064',
    'drum':   '#f0a84a',
    'chord':  '#5b8fff',
    'melody': '#4af0b0',
}


def mk_button(parent, text, bg, fg, abg=None, afg=None, font=None, **kw):
    """Flat coloured button with a hover state."""
    abg = abg or bg
    afg = afg or fg
    btn = tk.Button(parent, text=text, bg=bg, fg=fg,
                    activebackground=abg, activeforeground=afg,
                    font=font or UI_FONT, relief='flat', bd=0,
                    highlightthickness=0, cursor='hand2',
                    padx=10, pady=5, **kw)

    def _enter(_e):
        if str(btn['state']) != 'disabled':
            btn.configure(bg=abg, fg=afg)

    def _leave(_e):
        if str(btn['state']) != 'disabled':
            btn.configure(bg=bg, fg=fg)

    btn.bind('<Enter>', _enter)
    btn.bind('<Leave>', _leave)
    return btn


class SectionLabel(tk.Label):
    def __init__(self, parent, text, **kw):
        super().__init__(parent, text=text.upper(), bg=PANEL_BG, fg=ACCENT,
                         font=('Helvetica', 9, 'bold'), anchor='w',
                         pady=4, **kw)


class ParamRow(tk.Frame):
    """Label + entry box on one line."""

    def __init__(self, parent, label, default='', width=10, **kw):
        super().__init__(parent, bg=PANEL_BG, **kw)
        tk.Label(self, text=label, bg=PANEL_BG, fg=TEXT, font=LBL_FONT,
                 anchor='w').pack(side='left')
        self.var = tk.StringVar(value=str(default))
        self.entry = tk.Entry(self, textvariable=self.var, width=width,
                              bg=FIELD_BG, fg=TEXT, insertbackground=TEXT,
                              relief='flat', font=MONO_FONT,
                              highlightthickness=1, highlightbackground=BORDER,
                              highlightcolor=ACCENT2)
        self.entry.pack(side='right')

    def get(self):
        return self.var.get().strip()

    def get_float(self, default=None):
        try:
            return float(self.var.get())
        except (TypeError, ValueError):
            return default

    def get_int(self, default=None):
        try:
            return int(float(self.var.get()))
        except (TypeError, ValueError):
            return default

    def set(self, value):
        self.var.set(str(value))


class SliderRow(tk.Frame):
    """Label + slider + synced numeric entry."""

    def __init__(self, parent, label, from_, to, default,
                 resolution=0.01, command=None, **kw):
        super().__init__(parent, bg=PANEL_BG, **kw)
        self._command = command
        self._res = resolution
        self._from, self._to = from_, to

        head = tk.Frame(self, bg=PANEL_BG)
        head.pack(fill='x')
        tk.Label(head, text=label, bg=PANEL_BG, fg=TEXT, font=LBL_FONT,
                 anchor='w').pack(side='left')
        self.var = tk.StringVar(value=self._fmt(default))
        self.entry = tk.Entry(head, textvariable=self.var, width=7,
                              bg=FIELD_BG, fg=ACCENT, insertbackground=TEXT,
                              relief='flat', font=MONO_FONT, justify='right',
                              highlightthickness=1, highlightbackground=BORDER,
                              highlightcolor=ACCENT2)
        self.entry.pack(side='right')
        self.entry.bind('<Return>', self._entry_commit)
        self.entry.bind('<FocusOut>', self._entry_commit)

        self.scale = tk.Scale(self, from_=from_, to=to, resolution=resolution,
                              orient='horizontal', showvalue=0,
                              bg=PANEL_BG, fg=TEXT, troughcolor=FIELD_BG,
                              activebackground=ACCENT, highlightthickness=0,
                              bd=0, sliderrelief='flat', sliderlength=14,
                              width=8, command=self._slider_moved)
        self.scale.set(default)
        self.scale.pack(fill='x')

    def _fmt(self, v):
        return f'{float(v):.0f}' if self._res >= 1 else f'{float(v):.2f}'

    def _slider_moved(self, val):
        self.var.set(self._fmt(val))
        if self._command:
            self._command(float(val))

    def _entry_commit(self, _event=None):
        try:
            v = float(self.var.get())
        except ValueError:
            self.var.set(self._fmt(self.scale.get()))
            return
        v = max(self._from, min(self._to, v))
        self.scale.set(v)
        self.var.set(self._fmt(v))

    def get(self):
        return float(self.scale.get())

    def set(self, value):
        self.scale.set(value)
        self.var.set(self._fmt(value))


class FileRow(tk.Frame):
    """Label + path entry + Browse button, with a status dot."""

    def __init__(self, parent, label, filetypes, callback, **kw):
        super().__init__(parent, bg=PANEL_BG, **kw)
        self.callback = callback
        self.filetypes = filetypes

        head = tk.Frame(self, bg=PANEL_BG)
        head.pack(fill='x')
        self.dot = tk.Label(head, text='●', bg=PANEL_BG, fg=BORDER,
                            font=('Helvetica', 9))
        self.dot.pack(side='left', padx=(0, 4))
        tk.Label(head, text=label, bg=PANEL_BG, fg=TEXT, font=LBL_FONT,
                 anchor='w').pack(side='left')

        body = tk.Frame(self, bg=PANEL_BG)
        body.pack(fill='x', pady=(2, 0))
        self.var = tk.StringVar()
        self.entry = tk.Entry(body, textvariable=self.var, bg=FIELD_BG,
                              fg=MUTED, insertbackground=TEXT, relief='flat',
                              font=('Courier', 8), highlightthickness=1,
                              highlightbackground=BORDER, highlightcolor=ACCENT2)
        self.entry.pack(side='left', fill='x', expand=True)
        mk_button(body, '…', BTN_UTIL_BG, BTN_UTIL_FG, BTN_UTIL_ABG,
                  font=LBL_FONT, command=self._browse).pack(side='right',
                                                            padx=(4, 0))

    def _browse(self):
        path = filedialog.askopenfilename(title='Select file',
                                          filetypes=self.filetypes)
        if path:
            self.var.set(path)
            if self.callback:
                self.callback(path)

    def get(self):
        return self.var.get().strip()

    def set_status(self, state):
        self.dot.config(fg={'ok': ACCENT, 'err': DANGER,
                            'warn': WARN}.get(state, BORDER))
