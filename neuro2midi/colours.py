"""
colours.py — one colour language shared by the ROI canvas, the piano roll and
the rendered video, so a cell looks the same everywhere you see it.

  drums   warm orange
  chords  one hue per correlated group
  melody  green → blue ramp following pitch (low to high)
  off     dim grey, or invisible in the video
"""

from __future__ import annotations

import colorsys

DRUM_RGB = (240, 168, 74)
OFF_RGB = (74, 80, 100)


def pitch_colour(pitch, lo, hi):
    """Green (low) → cyan → blue (high); mirrors the melodic register."""
    span = (hi - lo) if hi > lo else 1
    f = min(1.0, max(0.0, (pitch - lo) / span))
    r, g, b = colorsys.hsv_to_rgb(0.42 + 0.22 * f, 0.75, 1.0)
    return (r * 255, g * 255, b * 255)


def group_colour(g):
    """Distinct, evenly-spread hue per chord group."""
    r, g_, b = colorsys.hsv_to_rgb((0.08 + 0.37 * max(0, g)) % 1.0, 0.72, 1.0)
    return (r * 255, g_ * 255, b * 255)


def cell_colour(cell, pitch_lo=48, pitch_hi=84):
    """RGB 0–255 for a CellInfo, by its role."""
    if cell.role == 'drum':
        return DRUM_RGB
    if cell.role == 'chord':
        return group_colour(cell.group)
    if cell.role == 'melody':
        return pitch_colour(cell.sounding_pitch, pitch_lo, pitch_hi)
    return OFF_RGB


def melodic_pitch_range(cells, default=(48, 84)):
    """The pitch span used to normalise the melody colour ramp."""
    pitches = [c.sounding_pitch for c in cells if c.role == 'melody']
    if not pitches:
        return default
    lo, hi = min(pitches), max(pitches)
    return (lo, hi if hi > lo else lo + 1)


def wash(rgb, amount=0.0):
    """Blend a colour toward white. 0 leaves it alone, 1 is pure white."""
    a = min(1.0, max(0.0, float(amount)))
    return tuple(c * (1.0 - a) + 255.0 * a for c in rgb)


def over(rgb, background=(0, 0, 0), alpha=1.0):
    """
    Flatten `rgb` at `alpha` onto an opaque background.

    Tk's canvas has no alpha channel, so the live preview fakes transparency
    by pre-blending against the colour it will actually sit on.
    """
    a = min(1.0, max(0.0, float(alpha)))
    return tuple(b + a * (c - b) for c, b in zip(rgb, background))


def hex_of(rgb):
    r, g, b = (int(max(0, min(255, v))) for v in rgb)
    return f'#{r:02x}{g:02x}{b:02x}'
