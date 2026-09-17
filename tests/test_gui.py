"""
GUI smoke test — drives the real Tk app headlessly under Xvfb.

Builds the window, loads the synthetic recording, runs the analysis, clicks a
cell on the ROI canvas, reassigns its role, redraws the piano roll and exports
a MIDI file. Anything that raises inside a callback fails the test.

    xvfb-run -a python3 tests/test_gui.py
"""

import os
import sys
import tempfile
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np  # noqa: E402

from tests import make_synthetic  # noqa: E402

PASS, FAIL = [], []


def check(name, cond, detail=''):
    (PASS if cond else FAIL).append(name)
    print(f'  {"PASS" if cond else "FAIL"}  {name}' + (f'  — {detail}' if detail else ''))


def pump(app, seconds=6.0, until=None):
    """Run the Tk event loop until `until()` is true or time runs out."""
    end = time.time() + seconds
    while time.time() < end:
        app.update()
        if until and until():
            return True
        time.sleep(0.02)
    return until() if until else True


def main():
    from neuro2midi import analysis as an
    from neuro2midi.app import App
    import neuro2midi.app as appmod

    # modal dialogs would block forever in a headless run
    appmod.messagebox.showwarning = lambda *a, **k: print(f'  [dialog] {a}')
    appmod.messagebox.showerror = lambda *a, **k: print(f'  [dialog] {a}')
    appmod.messagebox.showinfo = lambda *a, **k: None
    appmod.messagebox.askyesno = lambda *a, **k: False   # stop after preview
    appmod._open_file = lambda p: None                   # no player in CI

    tmp = tempfile.mkdtemp(prefix='n2m_gui_')
    syn = os.path.join(tmp, 'suite2p')
    make_synthetic.main(syn)
    print()

    print('GUI')
    app = App()
    app.update()
    check('window builds', app.winfo_exists() == 1)
    check('canvas present', app.canvas.winfo_exists() == 1)
    check('piano roll present', app.roll.winfo_exists() == 1)

    # ── load, through the same path the Browse button uses ──
    appmod.filedialog.askdirectory = lambda **kw: syn
    app._browse_folder()
    ok = pump(app, 30, lambda: app.rec is not None and not app._busy)
    if not ok or app.rec is None:
        print('--- app log ---')
        print(app.log.get('1.0', 'end'))
    check('folder loads without error', ok and app.rec is not None)
    check('cells loaded', app.rec is not None and app.rec.n_cells == 38,
          f'{app.rec.n_cells if app.rec else 0}')
    check('background image prepared', app._base_rgb is not None)
    check('label map built', app._label_map is not None
          and app._label_map.max() == 38)
    check('per-cell pixel index built', len(app._cell_pix) == 38)

    # ── analyse ──
    app.v_scale.set('minor pentatonic')
    app.v_root.set('A')
    app.s_kurt.set(0)          # role assertions below need the gate open
    app.p_maxrate.set('0')     # and the artefact ceiling out of the way
    app._run_analysis()
    ok = pump(app, 60, lambda: app.result is not None and not app._busy)
    pump(app, 2)
    check('analysis completes', ok and app.result is not None)
    res = app.result
    n_drums = sum(1 for c in res.cells if c.role == 'drum')
    check('drums found', 1 <= n_drums <= 6, f'{n_drums} drum cells')
    check('chord group found', len(res.groups) == 1)
    check('tempo box filled from suggestion',
          abs((app.p_bpm.get_float(0) or 0) - 120.0) < 3.0,
          app.p_bpm.get())
    check('summary panel populated', 'drum' in app.lbl_summary.cget('text'))
    check('notes built for the piano roll', len(app.notes) > 100,
          f'{len(app.notes)} notes')
    check('piano roll drew something',
          len(app.roll.find_all()) > 10, f'{len(app.roll.find_all())} items')

    # ── click a cell on the canvas ──
    app.update()
    cy, cx = app.rec.centroids()[5]
    ox, oy = app._img_off
    ev = type('E', (), {'x': int(cx * app._img_scale + ox),
                        'y': int(cy * app._img_scale + oy)})()
    app._on_canvas_click(ev)
    app.update()
    check('clicking a cell selects it', app._sel == 5, f'selected {app._sel}')
    check('cell info panel filled', 'cell 5' in app.lbl_cell.cget('text'))
    check('activity trace drawn', len(app.trace_canvas.find_all()) > 0)

    before = res.cells[5].role
    app._set_role('drum')
    pump(app, 3)
    check('role can be reassigned by hand',
          res.cells[5].role == 'drum' and before != 'drum',
          f'{before} → drum')
    check('notes rebuilt after the edit', len(app.notes) > 0)

    # clicking empty background deselects
    ev0 = type('E', (), {'x': 2, 'y': 2})()
    app._on_canvas_click(ev0)
    check('clicking background deselects', app._sel is None)

    # ── export ──
    out = os.path.join(tmp, 'gui.mid')
    app.p_speed.set('2.0')
    import neuro2midi.app as appmod
    appmod.filedialog.asksaveasfilename = lambda **kw: out
    app._export_midi()
    ok = pump(app, 30, lambda: os.path.isfile(out) and not app._busy)
    check('export writes a midi file', ok and os.path.isfile(out),
          f'{os.path.getsize(out) if os.path.isfile(out) else 0} bytes')
    check('export writes the timing sidecar',
          os.path.isfile(os.path.splitext(out)[0] + '.json'))
    check('metadata captured in the app', bool(app.meta)
          and abs(app.meta.get('bpm', 0) - 120.0) < 3.0)
    check('sidecar records the playback speed',
          app.meta.get('playback_speed') == 2.0)

    try:
        import mido
        mf = mido.MidiFile(out)
        check('exported file parses', len(mf.tracks) >= 2,
              f'{len(mf.tracks)} tracks')
    except ImportError:
        pass

    # ── option toggles should not raise ──
    for grid in ('1/4', '1/8T', '1/32'):
        app.v_grid.set(grid)
        app._refresh_pianoroll()
    app.v_timing.set('realtime')
    app._refresh_pianoroll()
    app.v_timing.set('quantised')
    app.s_swing.set(0.6)
    app._refresh_pianoroll()
    app.update()
    check('grid / timing / swing changes redraw cleanly',
          len(app.roll.find_all()) > 10)

    app.v_dur.set('until_next')
    app._rebuild_notes()
    pump(app, 2)
    check('alternative note-length mode works', len(app.notes) > 0)

    # ── bulk selection ──
    n_all = len(res.cells)
    app._bulk_role('none')
    pump(app, 2)
    check('select none silences every cell',
          all(c.role == 'off' for c in res.cells) and not app.notes)
    app._bulk_role('reset')
    pump(app, 3)
    check('reset restores the analysis proposal',
          all(c.role == c.auto_role for c in res.cells) and len(app.notes) > 0)
    app.v_topn.set('10')
    app._bulk_role('top')
    pump(app, 3)
    playing = sum(1 for c in res.cells if c.role != 'off')
    structural = sum(1 for c in res.cells if c.auto_role in ('drum', 'chord'))
    check('keep-busiest thins the melodic voices',
          playing == structural + 10,
          f'{playing} playing = {structural} drum/chord + 10 melodic')
    check('keep-busiest preserves the drums',
          sum(1 for c in res.cells if c.role == 'drum') >= 3,
          f"{sum(1 for c in res.cells if c.role == 'drum')} drums kept")
    check('keep-busiest preserves the chord group',
          sum(1 for c in res.cells if c.role == 'chord') == 3)
    check('active count label updates',
          'playing' in app.lbl_active.cget('text'),
          app.lbl_active.cget('text'))
    was_playing = {c.index for c in res.cells if c.role != 'off'}
    app._bulk_role('invert')
    pump(app, 3)
    now_playing = {c.index for c in res.cells if c.role != 'off'}
    # compare the actual sets — the two counts can coincide by chance
    check('invert flips the selection',
          now_playing and not (now_playing & was_playing),
          f'{len(was_playing)} -> {len(now_playing)}, overlap '
          f'{len(now_playing & was_playing)}')
    app._bulk_role('reset')
    pump(app, 3)


    # ── kurtosis gate through the GUI ──
    app.s_kurt.set(10)
    app._run_analysis()
    pump(app, 60, lambda: not app._busy)
    pump(app, 2)
    res2 = app.result
    n_excluded = sum(1 for c in res2.cells if c.excluded)
    check('gate slider excludes low-kurtosis cells', n_excluded > 0,
          f'{n_excluded}/{len(res2.cells)} excluded')
    check('excluded cells are silent', all(c.role == 'off' for c in res2.cells
                                           if c.excluded))
    check('summary reports the gate',
          'kurtosis' in app.lbl_summary.cget('text'),
          app.lbl_summary.cget('text').splitlines()[-1])

    # bulk "all" must not resurrect a cell the gate threw out
    app._bulk_role('all')
    pump(app, 3)
    check('bulk select-all respects the gate',
          all(c.role == 'off' for c in res2.cells if c.excluded))
    app._bulk_role('invert')
    pump(app, 3)
    check('bulk invert respects the gate',
          all(c.role == 'off' for c in res2.cells if c.excluded))

    app.s_kurt.set(0)
    app.p_maxrate.set('1.0')
    app._run_analysis()
    pump(app, 60, lambda: not app._busy)
    pump(app, 2)
    check('the rate ceiling drops continuously-firing cells',
          any(c.continuous for c in app.result.cells),
          f"{sum(1 for c in app.result.cells if c.continuous)} dropped")
    check('continuously-firing cells are silenced',
          all(c.role == 'off' for c in app.result.cells if c.continuous))
    app.p_maxrate.set('0')
    app._run_analysis()
    pump(app, 60, lambda: not app._busy)
    pump(app, 2)
    check('turning the ceiling off restores them',
          not any(c.continuous for c in app.result.cells))
    check('opening the gate brings the cells back',
          not any(c.excluded and not c.continuous
                  for c in app.result.cells),
          'kurtosis exclusions cleared; artefact drops are separate')



    # one length control drives both exports
    app.p_maxlen.set('0.2')
    app.p_speed.set('2.0')
    app._rebuild_notes()
    pump(app, 3)
    capped_last = max((n.time for n in app.notes), default=0)
    check('max track length caps the notes',
          capped_last < 0.2 * 60 * 2.0 + 1,
          f'last note {capped_last:.1f}s of recording '
          f'(0.2 min track at 2x = 24s)')
    midi_capped = os.path.join(tmp, 'capped.mid')
    appmod.filedialog.asksaveasfilename = lambda **kw: midi_capped
    app._export_midi()
    pump(app, 30, lambda: os.path.isfile(midi_capped) and not app._busy)
    check('the exported MIDI is the requested length',
          abs(app.meta.get('length_seconds_audio', 0) - 12.0) < 2.0,
          f"{app.meta.get('length_seconds_audio', 0):.1f}s, wanted 12s")
    app.p_maxlen.set('0')
    app._rebuild_notes()
    pump(app, 3)
    check('clearing the cap restores the full length',
          max((n.time for n in app.notes), default=0) > capped_last)

    # ── live ripple preview + preview-first render ──
    check('ripple preview widget exists',
          hasattr(app, 'ripple_preview')
          and app.ripple_preview.winfo_exists() == 1)
    app.ripple_preview.start()
    pump(app, 1.5)
    drawn = len(app.ripple_preview.canvas.find_all())
    check('the preview loop draws rings', drawn > 1, f'{drawn} items')
    p0 = app.ripple_preview._t
    pump(app, 0.6)
    check('the preview animates', app.ripple_preview._t != p0,
          f'phase {p0:.2f} -> {app.ripple_preview._t:.2f}')
    app.p_rspeed.set('120')
    app.s_ropacity.set(0.9)
    pump(app, 0.5)
    params = app._preview_params()
    check('the preview follows the sliders',
          params['speed'] == 120.0 and abs(params['opacity'] - 0.9) < 0.01,
          f"{params['speed']} px/s, opacity {params['opacity']}")
    app.ripple_preview.toggle()
    check('the preview can be paused', not app.ripple_preview._running)
    app.ripple_preview.start()
    app.p_rspeed.set('65')
    app.s_ropacity.set(0.55)

    # preview-first: render the short clip, then stop (askyesno stubbed False)
    vid = os.path.join(tmp, 'gui_render.mp4')
    appmod.filedialog.asksaveasfilename = lambda **kw: vid
    app.v_previewfirst.set(True)
    app.p_previewsec.set('2')
    app.p_speed.set('2.0')
    app.s_kurt.set(0)
    app._render_video()
    ok = pump(app, 120, lambda: not app._busy
              and os.path.isfile(os.path.splitext(vid)[0] + '_preview.mp4'))
    prev_path = os.path.splitext(vid)[0] + '_preview.mp4'
    if not (ok and os.path.isfile(prev_path)):
        print('--- app log (render) ---')
        print(app.log.get('1.0', 'end')[-1800:])
    check('preview clip is rendered first', ok and os.path.isfile(prev_path),
          f'{os.path.getsize(prev_path) if os.path.isfile(prev_path) else 0} bytes')
    check('declining the prompt skips the full render',
          not os.path.isfile(vid), 'full render correctly not started')

    # now accept, and the full render should follow
    appmod.messagebox.askyesno = lambda *a, **k: True
    app.p_maxlen.set('0.1')     # 0.1 min of TRACK, both midi and video
    app.p_rscale.set('0.5')
    app.p_fstep.set('2')
    app._render_video()
    ok = pump(app, 180, lambda: not app._busy and os.path.isfile(vid))
    check('accepting runs the full render', ok and os.path.isfile(vid),
          f'{os.path.getsize(vid) if os.path.isfile(vid) else 0} bytes')
    # the path is handed over on the main thread, which runs after the file
    # lands — pump the loop before asserting on the widget
    pump(app, 5, lambda: app.row_video.get() == vid)
    check('the rendered video is handed to the sync panel',
          app.row_video.get() == vid, app.row_video.get()[-40:])

    # ── screenshot for the record ──
    shot = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                        '..', 'gui_screenshot.png')
    try:
        app._sel = 5
        app._redraw_canvas()
        app._show_cell()
        app.update()
        time.sleep(0.4)
        app.update()
        from PIL import ImageGrab
        ImageGrab.grab(xdisplay=os.environ.get('DISPLAY', '')).save(shot)
        print(f'  screenshot → {os.path.abspath(shot)}')
    except Exception as exc:
        print(f'  (no screenshot: {exc})')

    app.destroy()
    print(f'\n{len(PASS)} passed, {len(FAIL)} failed')
    for name in FAIL:
        print(f'  FAILED: {name}')
    return 1 if FAIL else 0


if __name__ == '__main__':
    raise SystemExit(main())
