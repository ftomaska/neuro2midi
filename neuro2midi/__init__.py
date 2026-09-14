"""
neuro2midi — turn suite2p calcium imaging into Ableton-ready MIDI.

Companion to roi-blink-overlay: the same suite2p outputs that drive the
blinking ROI video are mapped onto drums, chords and melody, exported as a
Standard MIDI File, and the resulting Ableton bounce is laid back over the
imaging movie.

    from neuro2midi import s2p_io, analysis, midi_out, av_sync

    rec    = s2p_io.load_recording('/path/to/suite2p/plane0')
    result = analysis.analyse(rec, scale='minor pentatonic', root='A')
    notes  = analysis.build_notes(result)
    midi_out.write_midi('out.mid', notes, bpm=result.bpm_suggested, speed=2.0)
"""

__version__ = '0.1.0'

from . import analysis, av_sync, midi_out, s2p_io  # noqa: F401

__all__ = ['analysis', 'av_sync', 'midi_out', 's2p_io', '__version__']
