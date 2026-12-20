"""The window, driven with fake mouse events; no sound is played and no dialog opens."""
import ctypes
import struct
import subprocess
import sys
import tempfile
import time
import tkinter as tk
import unittest
import wave
from pathlib import Path
from tkinter import ttk
from ctypes import wintypes
from types import SimpleNamespace
from unittest import mock

import numpy as np

import song
import studio

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "midi2nbs"))
from test_midi2nbs import midi, note, tempo  # tiny MIDI files

N = song.NOTE
JET = "random jetsound"  # sounds as long as its delay is on
RATE = studio.preview.RATE


def texts(widget):
    """The text of every label, choice and button in the window."""
    shown = (ttk.Label, tk.Label, ttk.Radiobutton, ttk.Checkbutton, ttk.Button)
    found = [widget.cget("text")] if isinstance(widget, shown) else []
    return found + [t for child in widget.winfo_children() for t in texts(child)]


class PlayerTest(unittest.TestCase):
    """What goes to the sound card: a new sound or a stop must not make the wave jump, which is heard as a click."""

    def setUp(self):
        quiet = mock.patch.object(studio.Player, "open", lambda player: None)
        quiet.start()
        self.addCleanup(quiet.stop)
        self.player = studio.Player()

    def test_a_new_sound_or_a_stop_fades_the_old_one_out_instead_of_cutting_it(self):
        for change in (lambda: self.player.play(np.zeros(RATE)), self.player.stop):
            self.player.play(np.full(RATE, 0.5))  # a note ringing at half volume
            before = self.player.mix(300)
            change()
            after = self.player.mix(2000)
            self.assertLess(np.abs(np.diff(np.concatenate([before, after]))).max(), 0.01)
            self.assertEqual(np.abs(after[1000:]).max(), 0)  # gone within 23 ms

    def test_a_loop_goes_round_and_a_sound_that_ended_is_dropped(self):
        self.player.play(np.arange(10) / 10, loop=True)
        np.testing.assert_allclose(self.player.mix(25), np.r_[np.arange(10), np.arange(10), np.arange(5)] / 10,
                                   atol=1e-6)
        self.player.stop()
        self.player.mix(2000)
        self.assertEqual(self.player.voices, [])
        self.player.play(np.full(5, 0.1))
        np.testing.assert_allclose(self.player.mix(8), [0.1] * 5 + [0] * 3, atol=1e-6)
        self.assertEqual(self.player.voices, [])


    def test_a_loop_fades_in_over_the_old_sound_once_and_not_in_every_round(self):
        self.player.play(np.full(RATE, 0.5))
        self.player.mix(300)
        self.player.play(np.full(5000, 0.5), loop=True)
        self.player.mix(2000)
        np.testing.assert_allclose(self.player.mix(12000), 0.5, atol=1e-6)

    def test_the_sound_is_the_same_however_the_sound_card_cuts_it(self):
        score = lambda: studio.Score([(i * 700, rng2.uniform(-0.6, 0.6, 9000), 9000, 0) for i in range(40)])
        rng2 = np.random.default_rng(2)
        whole = score()
        whole = whole.read(0, len(whole))
        for size in (256, 441, 1136):
            rng2 = np.random.default_rng(2)
            cut = score()
            parts = [cut.read(at, size) for at in range(0, len(cut), size)]
            np.testing.assert_allclose(np.concatenate(parts), whole, atol=1e-9, err_msg=str(size))


class ExeTest(unittest.TestCase):
    """The studio packed into one exe: its sounds are inside, what it writes goes to one folder next to it."""

    def places(self, exe):
        code = ("import sys; sys.frozen, sys.executable = True, sys.argv[1]; import studio; "
                "print(*(p.resolve() for p in (studio.SOUNDS, studio.GAME_SOUNDS, studio.RECENT, studio.AUTOSAVE, "
                "studio.preview.STAND_IN)), sep='\\n')")
        out = subprocess.run([sys.executable, "-X", "utf8", "-c", code, str(exe)], capture_output=True, text=True,
                             encoding="utf-8", cwd=Path(studio.__file__).parent)
        self.assertEqual(out.returncode, 0, out.stderr)
        return [Path(line) for line in out.stdout.splitlines()]

    def test_it_uses_its_own_sounds_until_there_is_a_sounds_folder_next_to_it(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp).resolve()
            data, inside = tmp / "BABFT Note Studio data", Path(studio.__file__).resolve().parent / "sounds"
            written = [data / "recent.json", data / "autosave"]
            self.assertEqual(self.places(tmp / "a.exe"), [inside, inside / N, *written, inside / N / "F#12.wav"])
            own = data / "sounds"
            own.mkdir(parents=True)
            self.assertEqual(self.places(tmp / "a.exe"), [own, own / N, *written, own / N / "F#12.wav"])


class StudioTest(unittest.TestCase):
    def setUp(self):
        self.root = tk.Tk()
        self.root.withdraw()
        self.addCleanup(self.root.destroy)
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.tmp = Path(tmp.name)
        (self.tmp / "sounds" / "drum").mkdir(parents=True)  # a second instrument
        spy = mock.patch.object(studio.Player, "play", autospec=True, side_effect=studio.Player.play)
        self.play_sound = spy.start()
        self.addCleanup(spy.stop)
        for target, name, value in ((studio.Player, "open", lambda player: None),  # no sound card in the tests
                                    (studio, "SOUNDS", self.tmp / "sounds"), (studio, "RECENT", self.tmp / "recent.json"),
                                    (studio, "AUTOSAVE", self.tmp / "autosave")):
            patched = mock.patch.object(target, name, value)
            patched.start()
            self.addCleanup(patched.stop)
        self.app = studio.Studio(self.root)
        self.addCleanup(self.app.lock.close)

    def another(self):
        """A second window, as if the program were started again."""
        root = tk.Tk()
        root.withdraw()
        self.addCleanup(root.destroy)
        app = studio.Studio(root)
        self.addCleanup(app.lock.close)
        return app

    def test_opening_the_sounds_folder_of_the_exe_first_copies_its_sounds_next_to_it(self):
        inside, own = self.tmp / "inside", self.tmp / "data" / "sounds"
        (inside / N).mkdir(parents=True)
        (inside / N / "F#12.wav").write_bytes(b"x")
        with mock.patch.object(studio, "SOUNDS", inside), mock.patch.object(studio, "GAME_SOUNDS", inside / N), \
                mock.patch.object(studio, "DATA", self.tmp / "data"), mock.patch.object(studio, "EXE", True), \
                mock.patch.object(studio.preview, "STAND_IN", None), mock.patch.object(studio.os, "startfile") as start:
            self.app.open_sounds()
            self.assertEqual(self.app.folder(N), own / N)
            self.assertEqual(self.app.folder("drum"), own / "drum")
            self.app.open_sounds()  # again: what the user put there stays
        self.assertEqual((own / N / "F#12.wav").read_bytes(), b"x")
        self.assertEqual([c.args for c in start.call_args_list], [(own,)] * 2)

    def test_reduce_notes_makes_every_note_or_the_selected_ones_one_block(self):
        a, b, c = (10, 40, N), (50, 45, N), (51, 45, N)
        self.app.start_document({a, b, c}, {}, "tune", counts={a: 2, b: 3})
        self.app.selection = {a}
        self.app.reduce_notes()
        self.assertEqual((self.app.doc.notes, self.app.doc.counts), ({a, b, c}, {b: 3}))
        self.app.selection = set()
        self.app.reduce_notes()
        self.assertEqual((self.app.doc.notes, self.app.doc.counts), ({a, b}, {}))
        self.assertIn("3 fewer", self.app.message.cget("text"))
        self.app.undo()
        self.assertEqual(self.app.doc.counts, {b: 3})

    def copies(self):
        return sorted(p.name for p in (self.tmp / "autosave").glob("*/*.nbs"))

    def at(self, column, key, state=0):
        return SimpleNamespace(x=self.app.x(column) + 2, y=self.app.y(key) + 2, state=state, delta=0,
                               x_root=0, y_root=0)

    def lane(self, column):
        return SimpleNamespace(x=self.app.x(column) + 2, y=self.app.ruler + 5, state=0, delta=0, x_root=0, y_root=0)

    def on_ruler(self, column):
        return SimpleNamespace(x=self.app.x(column) + 2, y=5, state=0, delta=0, x_root=0, y_root=0)

    def click(self, column, key):
        self.app.press(self.at(column, key))
        self.app.release(self.at(column, key))

    def drag(self, start, end):
        self.app.press(self.at(*start))
        self.app.motion(self.at(*end))
        self.app.release(self.at(*end))

    def drop(self, *paths):
        """Drop files on the window as Explorer does: WM_DROPFILES with a DROPFILES block of wide names."""
        names = "".join(f"{p}\0" for p in paths).encode("utf-16-le") + b"\0\0"
        kernel, user = ctypes.WinDLL("kernel32"), ctypes.WinDLL("user32")
        kernel.GlobalAlloc.restype = kernel.GlobalLock.restype = ctypes.c_void_p
        kernel.GlobalLock.argtypes = kernel.GlobalUnlock.argtypes = (ctypes.c_void_p,)
        user.PostMessageW.argtypes = (wintypes.HWND, wintypes.UINT, wintypes.WPARAM, wintypes.LPARAM)
        block = struct.pack("<IiiII", 20, 0, 0, 0, 1) + names  # pFiles, pt, fNC, fWide
        handle = kernel.GlobalAlloc(0x42, len(block))  # GHND; DragFinish frees it
        ctypes.memmove(kernel.GlobalLock(handle), block, len(block))
        kernel.GlobalUnlock(handle)
        self.assertTrue(user.PostMessageW(self.root.winfo_id(), 0x233, handle, 0))
        self.root.update()  # the window procedure takes the names
        self.app.look_for_drops()  # what the window does every 0.1 s

    def clock(self):
        """A hand-turned clock for playback: now[0] is the time."""
        now = [100.0]
        patched = mock.patch.object(studio, "time", SimpleNamespace(perf_counter=lambda: now[0]))
        patched.start()
        self.addCleanup(patched.stop)
        return now

    def played(self):
        """The sound that plays now (the ones before it fade out)."""
        return self.app.player.voices[-1]

    def played_frames(self):
        return len(self.played().audio)

    def test_every_column_is_one_tick_and_a_note_fills_exactly_its_column(self):
        self.click(27, 45)
        self.click(28, 45)
        self.assertEqual(self.app.doc.notes, {(27, 45, N), (28, 45, N)})
        left, right = sorted(self.app.canvas.coords(item) for item in self.app.canvas.find_withtag("note"))
        for column, box in ((27, left), (28, right)):
            self.assertGreaterEqual(box[0], self.app.x(column))
            self.assertLessEqual(box[2], self.app.x(column + 1))
        self.assertLess(left[2], right[0])

    def test_the_grid_starts_at_the_first_column_a_note_can_be_in(self):
        self.assertEqual((self.app.view, self.app.marker), (song.T_MIN, song.T_MIN))
        self.assertEqual(self.app.x(song.T_MIN), self.app.left)
        self.app.wheel(SimpleNamespace(x=200, y=200, state=0, delta=120))  # up: there is nothing before the start
        self.app.zoom(0.5)
        self.app.set_marker(0)
        self.assertEqual((self.app.view, self.app.marker), (song.T_MIN, song.T_MIN))

    def test_scrollbar_wheel_in_tk_9_sends_a_fraction_and_still_scrolls(self):
        self.app.scroll("scroll", "3.0", "units")
        self.assertGreater(self.app.view, song.T_MIN)

    def test_click_places_right_click_deletes_undo_restores(self):
        self.click(27, 45)
        self.app.erase_press(self.at(27, 45))
        self.app.erase_release(self.at(27, 45))
        self.assertEqual(self.app.doc.notes, set())
        self.app.undo()
        self.assertEqual(self.app.doc.notes, {(27, 45, N)})

    def test_box_select_copy_paste_drag_and_arrows(self):
        self.click(20, 45)
        self.click(40, 50)
        self.drag((5, 57), (60, 33))
        self.assertEqual(self.app.selection, {(20, 45, N), (40, 50, N)})
        self.app.copy()
        self.app.leave(None)  # the mouse went to the ruler to set the marker
        self.app.set_marker(200)
        self.app.paste()
        self.assertEqual(self.app.doc.notes, {(20, 45, N), (40, 50, N), (200, 45, N), (220, 50, N)})
        self.drag((200, 45), (210, 46))  # the pasted pair: 10 columns later, one note up
        self.assertEqual(self.app.doc.notes, {(20, 45, N), (40, 50, N), (210, 46, N), (230, 51, N)})
        self.app.nudge(1, 0)
        self.assertEqual(self.app.selection, {(211, 46, N), (231, 51, N)})
        self.app.delete()
        self.assertEqual(self.app.doc.notes, {(20, 45, N), (40, 50, N)})

    def test_paste_goes_to_the_mouse_when_it_is_over_the_grid(self):
        self.click(20, 45)
        self.app.copy()
        self.app.hover(self.at(33, 40))
        self.app.paste()
        self.assertIn((33, 45, N), self.app.doc.notes)  # the column follows the mouse, the pitch stays

    def test_right_click_on_an_empty_cell_offers_a_menu_that_can_paste_there(self):
        self.click(20, 45)
        self.app.copy()
        with mock.patch.object(tk.Menu, "tk_popup") as popup:
            self.app.erase_press(self.at(33, 40))
            self.app.erase_release(self.at(33, 40))
        popup.assert_called_once()
        self.app.cell_menu(33).invoke("Paste here")
        self.assertIn((33, 45, N), self.app.doc.notes)

    def test_middle_click_takes_the_instrument_of_a_note_and_middle_drag_pans(self):
        self.app.choose_number(2)
        self.click(20, 45)
        self.app.choose_number(1)
        self.app.pan_press(self.at(20, 45))
        self.app.pan_release(self.at(20, 45))
        self.assertEqual(self.app.instrument_var.get(), "drum")
        self.app.choose_number(1)
        start, end = self.at(40, 45), self.at(20, 45)
        self.app.pan_press(start)
        self.app.pan_motion(end)
        self.app.pan_release(end)
        self.assertEqual(self.app.instrument_var.get(), N)
        self.assertGreater(self.app.view, song.T_MIN)

    def test_invert_and_instrument_selection_stretch_and_squeeze(self):
        self.app.doc.change({(10, 45, N), (20, 46, N), (50, 47, "drum")})
        self.app.changed()
        self.app.selection = {(50, 47, "drum")}
        self.app.invert_selection()
        self.assertEqual(self.app.selection, {(10, 45, N), (20, 46, N)})
        self.app.stretch(2)
        self.assertEqual(self.app.selection, {(10, 45, N), (30, 46, N)})
        self.app.stretch(0.5)
        self.assertEqual(self.app.doc.notes, {(10, 45, N), (20, 46, N), (50, 47, "drum")})
        self.app.choose_number(2)
        self.app.select_instrument()
        self.assertEqual(self.app.selection, {(50, 47, "drum")})

    def test_speed_block_is_added_edited_moved_and_removed_in_its_lane(self):
        def use(event):
            self.app.press(event)
            self.app.release(event)

        with mock.patch.object(studio.simpledialog, "askinteger", side_effect=[200, 50, None]) as ask:
            use(self.lane(20))
            self.assertEqual(self.app.doc.speeds, {20: 200})
            use(self.lane(20))  # a click on the block edits it
            self.assertEqual(self.app.doc.speeds, {20: 50})
            use(self.lane(60))  # cancelled: nothing is added
            self.assertEqual(self.app.doc.speeds, {20: 50})
            self.app.press(self.lane(20))
            self.app.motion(self.lane(30))
            self.app.release(self.lane(30))
            self.assertEqual(self.app.doc.speeds, {30: 50})
            self.assertEqual(ask.call_count, 3, "dragging must not ask")
        self.app.set_marker(40)
        self.assertTrue(self.app.clock.cget("text").startswith("0:00.50"))  # 30 columns + 10 at half speed
        self.app.erase_press(self.lane(30))
        self.app.erase_release(self.lane(30))
        self.assertEqual(self.app.doc.speeds, {})
        self.app.undo()
        self.assertEqual(self.app.doc.speeds, {30: 50})

    def test_play_pause_stop_and_back_to_the_start(self):
        self.click(50, 45)
        self.click(300, 45)
        now = self.clock()
        self.app.set_marker(40)
        self.app.toggle_play()
        now[0] += 1.0
        self.app.toggle_play()  # pause: stays where it got to
        self.assertEqual((self.app.playing, self.app.marker), (None, 140))
        self.app.toggle_play()
        self.app.stop()  # stop: back to the start
        self.assertEqual((self.app.playing, self.app.marker, self.app.view), (None, song.T_MIN, song.T_MIN))
        self.app.set_marker(120)
        self.app.toggle_play()
        self.app.to_start()  # still playing, now from the start
        self.assertIsNotNone(self.app.playing)
        self.assertEqual(self.app.marker, song.T_MIN)
        self.app.stop()

    def test_holding_rewind_goes_back_at_the_songs_speed_and_sounds_the_notes_it_passes(self):
        for column in (100, 200, 400):
            self.click(column, 45)
        now = self.clock()
        self.app.set_marker(300)
        with mock.patch.object(self.app, "render", wraps=self.app.render) as render:
            self.app.hold(-1)
        self.assertEqual(sorted(t for t, *_ in render.call_args.args[0]), [1.0, 2.0])  # 200, then 100
        now[0] += 1.5
        self.app.follow()
        self.assertAlmostEqual(self.app.position(), 1.5)
        margin = 32 * self.app.scale / self.app.column_w
        self.assertAlmostEqual(self.app.view, 150 - self.app.visible() + margin, places=3)  # the page before, as in NBS
        self.app.let_go()
        self.assertEqual((self.app.playing, self.app.marker), (None, 150))  # stopped as it was, at the new place

    def test_while_playing_fast_forward_is_twice_as_fast_rewind_goes_back_and_it_plays_on(self):
        self.click(500, 45)
        now = self.clock()
        self.app.set_marker(100)
        self.app.toggle_play()
        now[0] += 1.0  # 2 s: column 200
        with mock.patch.object(self.app, "render", wraps=self.app.render) as render:
            self.app.hold(1)
        self.assertEqual([t for t, *_ in render.call_args.args[0]], [1.5])  # the 3 s up to the note take 1.5 s
        now[0] += 0.5
        self.app.let_go()
        self.assertAlmostEqual(self.app.position(), 3.0)
        self.assertEqual(self.app.playing.rate, 1)
        self.app.hold(-1)
        now[0] += 1.0
        self.app.let_go()
        self.assertAlmostEqual(self.app.position(), 2.0)
        self.assertEqual(self.app.playing.rate, 1)
        self.app.stop()

    def test_a_click_on_rewind_or_fast_forward_moves_as_long_as_it_was_held_even_if_the_sound_takes_long(self):
        self.click(500, 45)
        now = self.clock()
        self.app.set_marker(300)
        slow = self.app.render
        def render(*args):  # a long song: working out its sound holds up the window for 1.5 s
            now[0] += 1.5
            return slow(*args)
        with mock.patch.object(self.app, "render", side_effect=render), \
             mock.patch.object(self.app.player, "play", wraps=self.app.player.play) as play:
            self.app.hold(1, when=5000)
            self.assertAlmostEqual(self.app.position(), 4.5)  # the marker runs from the press, as in NBS
            self.assertAlmostEqual(len(play.call_args.args[0]) / studio.preview.RATE, self.app.playing.length - 1.5,
                                   places=3)  # and so does the sound: the 1.5 s it ran past are skipped
            self.app.let_go(when=5100)  # let go 0.1 s after the press, though the window hears it only now
            self.assertEqual((self.app.playing, self.app.marker), (None, 310))
            self.app.hold(-1, when=6000)
            self.app.let_go(when=6200)
        self.assertEqual(self.app.marker, 290)

    def test_notes_still_ringing_ring_on_when_fast_forward_is_pressed_and_let_go_and_the_grid_stays(self):
        self.click(515, 45)  # it sounds 0.15 s after playback starts at the marker
        self.click(2000, 50)  # the song goes on
        self.app.set_marker(500)
        ring = self.app.samples(N)[45]  # the note block rings 1.7 s

        def rung(seconds):  # the note block's sound, from this far into it (past the 10 ms the new sound fades in)
            at = round(seconds * RATE)
            return ring[at + RATE // 50:at + RATE // 10]

        now = self.clock()
        self.app.play()
        now[0] += 0.3
        self.app.hold(1)  # it has rung 0.15 s: it goes on from there, as in Note Block Studio
        np.testing.assert_allclose(self.played().audio[RATE // 50:RATE // 10], rung(0.15), atol=1e-6)
        now[0] += 0.2
        self.app.view = song.column_at(self.app.position(), {}) - 0.95 * self.app.visible()  # far right, as ⏩ takes it
        view = self.app.view
        self.app.let_go()  # 0.35 s now: ⏩ runs the song twice as fast, not the sounds
        np.testing.assert_allclose(self.played().audio[RATE // 50:RATE // 10], rung(0.35), atol=1e-6)
        self.assertEqual(self.app.view, view)  # and the grid does not jump

    def test_rewind_and_fast_forward_stop_at_either_end_of_the_song(self):
        self.click(500, 45)
        now = self.clock()
        self.app.set_marker(300)
        self.app.hold(-1)
        now[0] += 10
        self.app.let_go()
        self.assertEqual(self.app.marker, song.T_MIN)
        self.app.hold(1)
        now[0] += 10
        self.app.let_go()
        self.assertEqual(self.app.marker, 500)

    def test_autosave_keeps_a_copy_of_unsaved_changes_until_they_are_saved(self):
        self.app.autosave()
        self.assertEqual(self.copies(), [])  # nothing to lose yet
        self.click(20, 45)
        self.app.autosave()
        self.assertEqual(self.copies(), ["new song.nbs"])
        copy = next((self.tmp / "autosave").glob("*/*.nbs"))
        self.assertEqual(song.load(copy)[0], {(20, 45, N)})
        with mock.patch.object(studio.filedialog, "asksaveasfilename", return_value=str(self.tmp / "s.nbs")):
            self.app.save()
        self.app.autosave()
        self.assertEqual(self.copies(), [])

    def test_a_clean_close_leaves_no_copy_behind(self):
        self.click(20, 45)
        self.app.autosave()
        with mock.patch.object(studio.messagebox, "askyesnocancel", return_value=False), \
                mock.patch.object(self.root, "destroy"):  # "don't save"
            self.app.close()
        self.assertEqual(list((self.tmp / "autosave").glob("*/*")), [])

    def test_a_window_that_still_runs_is_not_taken_for_a_crash(self):
        self.click(20, 45)
        self.app.autosave()
        with mock.patch.object(studio.messagebox, "askyesno") as ask:
            self.another()
        ask.assert_not_called()

    def test_after_a_crash_the_next_window_offers_the_song_until_it_is_taken(self):
        self.click(20, 45)
        self.app.autosave()
        self.app.lock.close()  # the window went without closing properly
        with mock.patch.object(studio.messagebox, "askyesno", return_value=False) as ask:
            self.assertEqual(self.another().doc.notes, set())
        self.assertIn("new song", ask.call_args.args[1])
        with mock.patch.object(studio.messagebox, "askyesno", return_value=True):
            other = self.another()  # asked again, as in Note Block Studio
        self.assertEqual(other.doc.notes, {(20, 45, N)})
        self.assertTrue(other.doc.dirty)
        self.assertIsNone(other.path)  # saving asks where
        with mock.patch.object(studio.messagebox, "askyesno") as ask:
            self.another()
        ask.assert_not_called()  # taken: it is not offered twice

    def test_a_song_recovered_at_the_start_is_shown_before_a_file_given_to_open(self):
        tune = self.tmp / "tune.nbs"
        song.save(tune, {(50, 45, N)}, {})
        self.click(20, 45)
        self.app.autosave()
        self.app.lock.close()  # the window went without closing properly
        root = tk.Tk()
        root.withdraw()
        self.addCleanup(root.destroy)
        with mock.patch.object(studio.messagebox, "askyesno", return_value=True), \
             mock.patch.object(studio.messagebox, "askyesnocancel", side_effect=AssertionError("asked to throw it away")):
            app = studio.Studio(root, tune)
        self.addCleanup(app.lock.close)
        self.assertEqual(app.doc.notes, {(20, 45, N)})
        self.assertIn("tune.nbs", app.message.cget("text"))  # it says that file is not open yet

    def test_loop_goes_round_without_stopping_from_wherever_it_started(self):
        self.click(20, 45)
        self.click(40, 45)
        self.app.loop_var.set(True)
        now = self.clock()
        self.app.set_marker(30)
        self.app.toggle_play()
        self.assertTrue(self.played().loop)
        self.assertEqual(self.played_frames(), round(0.36 * studio.preview.RATE))  # columns 5..40 exactly
        self.assertAlmostEqual(self.app.position(), 0.30)
        now[0] += 0.15  # past the last note: round again from the start
        self.app.follow()
        self.assertAlmostEqual(self.app.position(), 0.09)
        self.assertIsNotNone(self.app.playing)
        self.app.stop()

    def test_a_section_dragged_on_the_ruler_is_what_plays_loops_and_gets_selected(self):
        for column in (20, 40, 60):
            self.click(column, 45)
        self.app.press(self.on_ruler(30))
        self.app.motion(self.on_ruler(50))
        self.app.release(self.on_ruler(50))
        self.assertEqual(self.app.section, (30, 51))
        self.app.select_section()
        self.assertEqual(self.app.selection, {(40, 45, N)})
        self.clock()
        self.app.toggle_play()  # the marker is outside: from the start of the section
        self.assertAlmostEqual(self.app.position(), 0.30)
        self.app.loop_var.set(True)
        self.app.replay()
        self.assertEqual(self.played_frames(), round(0.21 * studio.preview.RATE))
        self.app.stop()
        self.app.press(self.on_ruler(10))  # a click only moves the marker
        self.app.release(self.on_ruler(10))
        self.assertEqual((self.app.marker, self.app.section), (10, (30, 51)))
        with mock.patch.object(tk.Menu, "tk_popup") as popup:
            self.app.erase_press(self.on_ruler(40))
            self.app.erase_release(self.on_ruler(40))
        popup.assert_called_once()
        self.app.context.invoke("Remove the section")
        self.assertIsNone(self.app.section)

    def test_an_empty_section_loops_so_notes_can_be_written_into_it(self):
        self.app.section = (20, 40)
        self.app.loop_var.set(True)
        self.clock()
        self.app.toggle_play()
        self.assertIsNotNone(self.app.playing)
        calls = self.play_sound.call_count
        self.click(30, 45)
        self.assertGreater(self.play_sound.call_count, calls)
        self.app.stop()

    def test_edits_are_heard_at_once_and_a_mere_selection_leaves_the_sound_alone(self):
        self.click(500, 45)
        now = self.clock()
        self.app.toggle_play()
        now[0] += 1.0  # column 105
        calls = self.play_sound.call_count
        self.click(200, 50)
        self.assertGreater(self.play_sound.call_count, calls)  # rendered again
        self.assertAlmostEqual(self.app.position(), 1.05)  # and went on from the same place
        calls = self.play_sound.call_count
        self.drag((300, 57), (310, 50))  # a box selection changes nothing
        self.assertEqual(self.play_sound.call_count, calls)
        self.app.stop()

    def test_playback_runs_to_the_right_edge_and_then_shows_the_next_page_as_in_note_block_studio(self):
        self.click(5000, 45)
        now = self.clock()
        self.app.toggle_play()
        visible, margin = self.app.visible(), 32 * self.app.scale / self.app.column_w  # one NBS block
        now[0] += visible * 0.9 / 100  # most of the way across: the grid stands still
        self.app.follow()
        self.assertEqual(self.app.view, song.T_MIN)
        now[0] += visible * 0.1 / 100  # at the right edge: the next page, the playhead one block from its left
        self.app.follow()
        column = song.column_at(self.app.position(), {})
        self.assertAlmostEqual(self.app.view, column - margin, places=3)
        page = self.app.view
        now[0] += visible * 0.5 / 100
        self.app.follow()
        self.assertEqual(self.app.view, page)
        self.app.stop()

    def test_the_notes_the_playhead_just_passed_light_up(self):
        self.click(30, 45)
        now = self.clock()
        self.app.toggle_play()
        now[0] += 0.10
        self.app.follow()
        self.assertEqual(self.app.canvas.find_withtag("flash"), ())
        now[0] += 0.20  # 0.35 s: the note of column 30 has just sounded, so it is lit
        self.app.follow()
        self.assertEqual(len(self.app.canvas.find_withtag("flash")), 1)
        self.app.stop()

    def test_a_click_while_it_plays_lands_where_it_was_pressed(self):
        self.click(500, 45)
        now = self.clock()
        self.app.toggle_play()
        now[0] += 1.0
        self.app.follow()
        event = self.at(110, 50)
        self.app.press(event)
        now[0] += 0.3
        self.app.follow()  # the grid must not slide away under the pointer
        self.app.release(event)
        self.assertIn((110, 50, N), self.app.doc.notes)
        self.app.stop()

    def test_fast_forward_and_rewind_turn_pages_like_playback(self):
        self.click(5000, 45)
        now = self.clock()
        visible, margin = self.app.visible(), 32 * self.app.scale / self.app.column_w
        self.app.set_marker(round(3 * visible))  # off the page to the right
        self.app.hold(1)  # its page comes up at once, the playhead one block from the left
        column = song.column_at(self.app.position(), {})
        self.assertAlmostEqual(self.app.view, column - margin, places=3)
        now[0] += visible * 0.5 / 100
        self.app.follow()
        self.assertAlmostEqual(self.app.view, column - margin, places=3)  # half way across: it just runs
        self.app.let_go()
        page = self.app.view
        self.app.hold(-1)
        now[0] += visible * 0.5 / 100 + 2 * margin / 100
        self.app.follow()  # back past the left edge: the page before, the playhead one block from its right
        column = song.column_at(self.app.position(), {})
        self.assertAlmostEqual(self.app.view, column - visible + margin, places=3)
        self.assertLess(self.app.view, page)
        self.app.let_go()

    def test_a_note_clicked_again_or_erased_while_it_rings_goes_quiet(self):
        self.click(20, 45)  # a new note sounds
        ringing = self.app.player.voices[-1]
        self.click(20, 45)  # clicked again: quiet, not a second time
        self.assertTrue(ringing.step)
        self.assertEqual(self.app.player.voices, [ringing])
        self.click(20, 45)  # and again: it sounds
        ringing = self.app.player.voices[-1]
        self.click(30, 45)  # another note on the same row rings on with it
        self.assertFalse(ringing.step)
        for event in (self.app.erase_press, self.app.erase_release):  # right click: gone, and so is its sound
            event(self.at(20, 45))
        self.assertTrue(ringing.step)
        self.assertNotIn((20, 45, N), self.app.doc.notes)

    def test_a_game_sound_that_sounds_again_cuts_what_it_still_rang_but_a_note_block_rings_on(self):
        rate = studio.preview.RATE
        for instrument, both in (("drum", 0.5), (N, 0.75)):  # drum: the first one stopped at 0.5 s
            samples = {(instrument, 45): np.full(rate, 0.25), (instrument, 46): np.full(rate, 0.25)}
            audio = self.app.render([(0.0, 45, instrument), (0.5, 45, instrument), (0.2, 46, instrument)], samples)
            self.assertAlmostEqual(audio[round(0.3 * rate)], 0.5)
            self.assertAlmostEqual(audio[round(0.75 * rate)], both, msg=instrument)
            self.assertEqual(len(audio), round(1.5 * rate))

    def test_a_long_dense_song_starts_playing_and_fast_forwarding_at_once(self):
        notes = {(c, 33 + c % 25, N) for c in range(song.T_MIN, 30000, 2) for _ in range(1)}
        notes |= {(c, 33 + (c + 7) % 25, N) for c in range(song.T_MIN, 30000, 2)}
        self.app.start_document(notes, {}, "dense")  # 30 000 notes in 5 minutes, like Squid Game's Round and Round
        self.app.samples(N)  # the recordings are read once, the first time they are needed
        for action in (self.app.play, lambda: self.app.hold(1), self.app.let_go, self.app.stop):
            started = time.perf_counter()
            action()
            self.assertLess(time.perf_counter() - started, 0.3)  # its sound is worked out as it plays, as in NBS

    def test_many_notes_at_once_are_held_under_the_limit_and_a_lone_note_keeps_its_loudness(self):
        samples = {(N, k): np.full(RATE, 0.25) for k in range(33, 58)}
        lone = self.app.render([(0.0, 45, N)], samples)
        self.assertAlmostEqual(float(np.abs(lone[:RATE // 2]).max()), 0.25)
        chord = self.app.render([(0.5, k, N) for k in range(33, 53)] + [(0.0, 45, N)], samples)  # 20 notes: 5.25
        self.assertLessEqual(float(np.abs(chord[:]).max()), 0.9 + 1e-6)
        self.assertAlmostEqual(float(chord[RATE // 4]), 0.25, places=3)  # before the chord: as loud as alone

    def test_a_held_sound_rings_exactly_its_length_going_round_and_fading_out(self):
        audio = self.app.render([(0.0, 45, JET, 1.2)], {(JET, 45): np.full(RATE // 2, 0.25)})
        self.assertEqual(len(audio), round(1.2 * RATE))
        self.assertAlmostEqual(audio[round(0.9 * RATE)], 0.25)  # past the end of the 0.5 s recording: it goes round
        self.assertEqual(audio[-1], 0)  # the jet stops at once, but without a click

    def test_a_jet_has_a_length_dragged_at_its_end_built_with_a_normal_delay_and_heard(self):
        (self.tmp / "sounds" / JET).mkdir()
        self.app.reload_sounds()
        self.app.instrument_var.set(JET)
        self.click(300, 45)
        jet = (300, 45, JET)
        self.assertEqual(self.app.doc.lengths.get(jet, song.HOLD), 100)  # a new one: 1 s
        self.drag((400, 45), (500, 45))  # its end, 1 s on, dragged 1 s further
        self.assertEqual(self.app.doc.lengths, {jet: 200})
        self.assertEqual(self.app.doc.notes, {jet})
        self.assertEqual([tuple(d) for d in self.app.delays],
                         [(100, None, 100, [], False), (200, 0, 300, [(45, JET)], True)])
        self.assertIn("NORMAL", self.app.table())
        self.assertIn("1 game sound (the macro leaves it out for now)", self.app.info.cget("text"))
        with mock.patch.object(self.app, "render", wraps=self.app.render) as render:
            self.app.toggle_play()
        self.assertEqual([hold for *_, hold, _ in render.call_args.args[0]], [2.0])
        self.app.stop()
        self.app.selection = {jet}
        self.app.copy()
        self.app.paste(600)
        self.assertEqual(self.app.doc.lengths, {jet: 200, (600, 45, JET): 200})

    def test_a_ringing_jet_follows_its_new_length_and_a_double_note_its_new_count(self):
        now = self.clock()
        jet, double = (10, 45, JET), (10, 40, N)
        self.app.start_document({jet, double, (900, 50, N)}, {}, "t", lengths={jet: 1000}, counts={double: 3})
        self.app.toggle_play()
        now[0] += 2
        self.app.doc.change(lengths={jet: 300}, counts={})
        self.app.changed()
        ringing = [(k, hold) for t, k, i, hold, c in self.app.playing.events if t < 0]
        self.assertEqual(sorted(ringing, key=str), [(40, None), (45, 3.0)])

    def test_an_edit_while_it_plays_does_not_strike_the_column_under_the_marker_again(self):
        now = self.clock()
        self.app.start_document({(100, 45, N)}, {5: 10}, "t")  # at 10 % a column lasts 0.1 s
        self.app.set_marker(100)
        self.app.toggle_play()
        now[0] += 0.06
        self.app.doc.change(self.app.doc.notes | {(300, 50, N)})
        self.app.changed()
        self.assertEqual(sorted(k for t, k, *_ in self.app.playing.events), [45, 50])  # 45 rings on, struck once

    def test_a_double_note_shows_how_many_blocks_it_is_sounds_that_often_and_is_copied_so(self):
        self.app.start_document({(20, 45, N), (40, 46, N)}, {}, "t", counts={(20, 45, N): 2})
        self.app.zoom(100)  # as wide as it goes: room for the count
        self.assertIn("×2", [self.app.canvas.itemcget(i, "text") for i in self.app.canvas.find_all()
                             if self.app.canvas.type(i) == "text"])
        self.assertEqual([k for _, k, *_ in self.app.sounding(*self.app.events(0, 100)[:1], 0)], [45, 45, 46])
        self.assertEqual([d.keys for d in self.app.delays if d.keys][0], [(45, N), (45, N)])  # two blocks to connect
        self.app.selection = {(20, 45, N)}
        self.app.copy()
        self.app.paste(60)
        self.assertEqual(self.app.doc.counts, {(20, 45, N): 2, (60, 45, N): 2})

    def test_a_looping_section_that_fits_on_screen_holds_still(self):
        self.click(20, 45)
        self.app.section = (15, 40)
        self.app.loop_var.set(True)
        self.app.view = 300.0
        now = self.clock()
        self.app.toggle_play()
        self.assertEqual(self.app.view, 15)  # brought on screen once
        for _ in range(3):
            now[0] += 0.1
            self.app.follow()
            self.assertEqual(self.app.view, 15)
        self.app.stop()

    def test_follow_can_be_turned_off_to_work_elsewhere_while_it_plays(self):
        self.click(500, 45)
        self.app.follow_var.set(False)
        now = self.clock()
        self.app.toggle_play()
        now[0] += 3.0
        self.app.follow()
        self.assertEqual(self.app.view, song.T_MIN)
        self.app.stop()

    def test_right_click_on_the_row_label_does_not_delete_a_block_hidden_under_it(self):
        self.app.doc.change(speeds={20: 50})
        self.app.view = 20.5  # the block starts just left of the grid, under the "speed" label
        self.app.erase_press(SimpleNamespace(x=self.app.left - 5, y=self.app.ruler + 5, state=0, delta=0))
        self.assertEqual(self.app.doc.speeds, {20: 50})

    def test_space_plays_from_the_marker_and_stops(self):
        self.click(50, 45)
        self.app.toggle_play()
        self.assertTrue(self.app.playing)
        self.assertGreater(self.played_frames(), 0)
        self.app.toggle_play()
        self.assertFalse(self.app.playing)

    def test_a_midi_opens_through_the_import_window_like_in_note_block_studio(self):
        src = self.tmp / "a.mid"  # 1 tick = 10 ms; channel 2 is set to patch 34, a bass
        src.write_bytes(midi(tempo(0, 1_000_000), (0, b"\xc1\x21"), note(0, 60), note(10, 56, channel=1),
                             note(20, 36, channel=9)))

        def choose(top):
            window = self.app.importer
            self.assertEqual((sorted(window.parts), sorted(window.drums)), ([(0, 0), (1, 33)], [36]))
            shown = texts(top)
            for text in ("34", "Electric Bass (finger)", "Bass Drum 1"):
                self.assertIn(text, shown)
            instrument, octave = window.parts[(1, 33)]
            self.assertEqual((instrument.get(), window.drums[36][0].get()), (N, "Ignore"))  # what it did before
            self.assertEqual(window.choices, ["Ignore", N, "drum"])
            instrument.set("drum")
            window.defaults()
            self.assertEqual(instrument.get(), N)
            instrument.set("drum")
            octave.set("+1")
            window.drums[36][0].set(N)
            window.drums[36][1].set(song.timing.note_name(40))
            window.finish()

        with mock.patch.object(self.root, "wait_window", side_effect=choose):
            self.app.open(src)
        self.assertEqual(self.app.doc.notes, {(5, 39, N), (15, 47, "drum"), (25, 40, N)})
        with mock.patch.object(self.root, "wait_window", side_effect=lambda top: self.app.importer.cancel()):
            self.app.open(src)
        self.assertEqual(len(self.app.doc.notes), 3)  # cancelled: nothing opened

    def test_the_import_window_has_note_block_studios_options_and_uses_game_sounds_where_they_fit(self):
        (self.tmp / "sounds" / "door wooden").mkdir()
        src = self.tmp / "a.mid"  # a bass two octaves too low, a bass drum and a taiko drum (patch 117)
        src.write_bytes(midi(tempo(0, 1_000_000), (0, b"\xc1\x74"), note(0, 36), note(10, 40), note(20, 36, channel=9),
                             note(30, 60, channel=1)))
        seen = []

        def choose(top):  # asserts wait till it is closed: open() would show a failure in a message box
            window = self.app.importer
            seen.append(texts(top))
            seen.append([v.get() for v in window.parts[(0, 0)] + window.parts[(1, 116)] + window.drums[36]])
            seen.append((window.trim.get(), window.doubles.get(), window.clicks.get(), window.melody.get()))
            window.game.set(True)
            window.defaults()
            seen.append(window.parts[(1, 116)][0].get())
            window.doubles.set("keep")
            window.trim.set(False)
            window.clicks.set(True)
            window.melody.set(False)
            window.finish()

        with mock.patch.object(self.root, "wait_window", side_effect=choose), \
             mock.patch.object(studio.messagebox, "showerror", side_effect=AssertionError), \
             mock.patch.object(song, "load", wraps=song.load) as load:
            self.app.open(src)
        self.assertEqual(load.call_args.args[3:], ("keep", False, True, False, False))  # as picked
        shown, first, options, game = seen
        for text in ("Remove silent parts at beginning", "Game sounds where they fit (the macro leaves them out)", "Melody on top", "Reduce notes",
                     "Limit notes at once", "Merge",
                     "Move an octave", "Keep all", "Use default", "Cancel", "Import"):
            self.assertIn(text, shown)
        # the bass as it is (the whole song moves), the taiko drum a note block too, as the macro builds no game sounds
        # yet; the drum left out (no game sound is like a drum)
        self.assertEqual(first, [N, "0", N, "0", "Ignore", "F#12"])
        self.assertEqual(options, (True, "merge", False, True))
        self.assertEqual(game, "door wooden")  # when asked for
        self.assertEqual(self.app.doc.notes, {(5, 39, N), (15, 43, N), (35, 51, "door wooden")})  # silence kept; all two octaves up

    def test_the_import_window_shows_at_once_what_an_option_changes(self):
        src = self.tmp / "a.mid"  # two channels on the same note, then a chord of 14 (more than song.CHORD)
        chord = range(55, 69)
        src.write_bytes(midi(tempo(0, 1_000_000), note(0, 66), note(0, 66, channel=1),
                             *[note(100, p) for p in chord]))
        seen = []

        def choose(top):
            window = self.app.importer

            def result(variable=None, value=None):
                if variable is not None:
                    variable.set(value)
                top.update_idletasks()
                return window.outcome.cget("text")
            on = result()
            seen.append(result(window.melody, False))
            seen.append(result(window.doubles, "keep"))
            seen.append(result(window.clicks, True))
            seen.append(result(window.parts[(1, 0)][0], "Ignore"))
            seen.append(on)
            window.parts[(1, 0)][0].set(N)
            seen.append(result(window.reduce, True))
            window.cancel()

        with mock.patch.object(self.root, "wait_window", side_effect=choose):
            self.app.open(src)
        first, kept, fewer, ignored, on, reduced = seen
        self.assertNotEqual(on, first)  # Melody on top changes it too
        self.assertIn("13 notes", reduced)  # Reduce notes: the double is one block, beside the limited chord
        self.assertIn("15 notes", first)  # the double merged
        self.assertIn("too crowded: 1 place", first)
        self.assertIn("16 notes", kept)
        self.assertIn("14 notes", fewer)
        self.assertIn("too crowded: 0 places", fewer)
        self.assertIn("13 notes", ignored)

    def test_a_play_button_shows_a_stop_sign_while_its_sound_rings_and_a_click_on_it_stops_it(self):
        src = self.tmp / "a.mid"
        src.write_bytes(midi(tempo(0, 1_000_000), note(0, 60), note(20, 36, channel=9)))
        seen = []

        def choose(top):
            window = self.app.importer
            button = window.buttons[0][0]  # the piano's
            seen.append(button.cget("text"))
            for _ in range(3):  # plays, stops, plays
                button.invoke()
                seen.append(button.cget("text"))
            self.app.player.mix(10 * RATE)  # it rang out
            window.light()
            seen.append(button.cget("text"))
            window.cancel()

        with mock.patch.object(self.root, "wait_window", side_effect=choose):
            self.app.open(src)
        self.assertEqual(seen, ["▶", "■", "▶", "■", "▶"])

    def test_closing_the_import_window_while_its_sound_rings_leaves_no_error(self):
        src = self.tmp / "a.mid"
        src.write_bytes(midi(tempo(0, 1_000_000), note(0, 60)))
        self.root.tk.eval("proc bgerror {message} {lappend ::errors $message}")

        def choose(top):
            self.app.importer.buttons[0][0].invoke()  # ▶: it rings, the button is watched every 50 ms
            self.app.importer.cancel()

        with mock.patch.object(self.root, "wait_window", side_effect=choose):
            self.app.open(src)
        self.root.after(120, lambda: None)
        end = time.time() + 0.3
        while time.time() < end:
            self.root.update()
        self.assertFalse(self.root.tk.eval("info exists ::errors") == "1" and self.root.tk.eval("set ::errors"))

    def test_a_key_at_the_left_lights_up_while_the_sound_a_click_started_rings(self):
        self.app.redraw()
        unlit = self.app.canvas.itemcget("key45", "fill")
        self.app.press(SimpleNamespace(x=5, y=self.app.y(45) + 2, state=0, delta=0, x_root=0, y_root=0))
        self.assertEqual(self.app.canvas.itemcget("key45", "fill"), studio.RINGING)
        self.app.redraw()  # stays lit
        self.assertEqual(self.app.canvas.itemcget("key45", "fill"), studio.RINGING)
        self.app.player.mix(10 * RATE)  # it rang out
        self.app.light_keys()
        self.assertEqual(self.app.canvas.itemcget("key45", "fill"), unlit)

    def test_a_long_song_name_is_cut_short_and_does_not_widen_the_window(self):
        self.root.update_idletasks()
        width = self.root.winfo_reqwidth()
        self.app.message.config(text="Opened " + "Song_Of_Storms_-_from_quotThe_Legend_of_Zelda" * 8 + ".mid")
        self.app.info.config(text="2213 notes · " * 40)
        self.root.update_idletasks()
        self.assertEqual(self.root.winfo_reqwidth(), width)

    def test_the_loop_switch_shows_a_tick_box_so_it_is_seen(self):
        loop = next(w for w in self.app.play_button.master.winfo_children()
                    if isinstance(w, studio.ttk.Checkbutton) and w.cget("text") == "Loop")
        self.assertNotEqual(str(loop.cget("style")), "Toolbutton")  # Windows draws a Toolbutton as plain text

    def test_notes_on_a_branch_look_like_any_other_note(self):
        self.app.start_document({(20, 45, N), (22, 46, N)}, {}, "t")  # 0.02 s apart: a branch
        colours = {self.app.canvas.itemcget(i, "outline") for i in self.app.canvas.find_withtag("note")}
        self.assertEqual(colours, {"#1c1f26"})

    def test_the_summary_says_what_the_player_does_for_game_sounds_and_nothing_of_branches(self):
        self.app.start_document({(20, 45, N), (22, 46, N), (40, 45, "drum"), (60, 45, "drum")}, {}, "t")
        text = self.app.info.cget("text")
        self.assertIn("2 game sounds (the macro leaves them out for now)", text)
        for part in ("branch", "Fix", "push"):  # the macro's Make Song links them itself (v6, 19.12)
            self.assertNotIn(part, text)

    def test_the_import_window_opens_in_the_middle_not_in_the_corner(self):
        src = self.tmp / "a.mid"
        src.write_bytes(midi(tempo(0, 1_000_000), note(0, 60)))
        seen = []

        def look(top):
            top.update_idletasks()
            x, y = map(int, top.wm_geometry().split("+")[1:])  # where it was put; winfo_rootx is 0 until it is shown
            seen.extend((x + top.winfo_reqwidth() / 2, y + top.winfo_reqheight() / 2,
                         top.winfo_screenwidth() / 2, top.winfo_screenheight() / 2))
            self.app.importer.cancel()

        with mock.patch.object(self.root, "wait_window", side_effect=look):
            self.app.open(src)
        x, y, middle_x, middle_y = seen  # the studio is hidden in the tests, so the middle of the screen
        self.assertAlmostEqual(x, middle_x, delta=50)
        self.assertAlmostEqual(y, middle_y, delta=50)

    def test_only_the_note_block_changes_pitch_a_game_sound_is_the_same_on_every_row(self):
        note, drum = self.app.samples(N), self.app.samples("drum")
        self.assertFalse(np.array_equal(note[33], note[45]))  # another pitch (with no recordings, the same length)
        for key in (33, 40, 57):
            np.testing.assert_array_equal(drum[key], drum[45])

    def test_new_notes_get_the_chosen_instrument_and_keep_it_in_the_file(self):
        self.assertEqual(list(self.app.instrument_box.cget("values")), [N, "drum"])
        self.app.choose_number(2)
        self.click(20, 45)
        self.assertEqual(self.app.doc.notes, {(20, 45, "drum")})
        with mock.patch.object(studio.filedialog, "asksaveasfilename", return_value=str(self.tmp / "i.nbs")):
            self.assertTrue(self.app.save())
        self.assertEqual(song.load(self.tmp / "i.nbs")[0], {(20, 45, "drum")})
        self.app.choose_number(1)
        self.app.set_instrument()  # the selected note
        self.assertEqual(self.app.doc.notes, {(20, 45, N)})

    def test_opened_file_is_never_overwritten_without_asking(self):
        original = self.tmp / "tune.nbs"
        song.save(original, {(50, 45, N)}, {})
        before = original.read_bytes()
        self.app.open(original)
        self.click(100, 45)
        with mock.patch.object(studio.filedialog, "asksaveasfilename", return_value=str(self.tmp / "copy.nbs")) as ask:
            self.assertTrue(self.app.save())
        self.assertEqual(ask.call_args.kwargs["initialfile"], "tune (studio).nbs")
        self.assertEqual(original.read_bytes(), before)
        self.assertEqual(song.load(self.tmp / "copy.nbs")[0], {(50, 45, N), (100, 45, N)})
        self.assertFalse(self.app.doc.dirty)

    def test_recent_songs_and_audio_export(self):
        song.save(self.tmp / "tune.nbs", {(50, 45, N)}, {})
        self.app.open(self.tmp / "tune.nbs")
        self.app.fill_recent()
        self.assertEqual(self.app.recent_menu.entrycget(0, "label"), str(self.tmp / "tune.nbs"))
        with mock.patch.object(studio.filedialog, "asksaveasfilename", return_value=str(self.tmp / "out.wav")):
            self.app.export_audio()
        with wave.open(str(self.tmp / "out.wav")) as w:
            self.assertGreater(w.getnframes(), 0.45 * studio.preview.RATE)  # 0.45 s of silence, then the note

    def test_moving_the_mouse_does_not_wipe_the_open_report(self):
        song.save(self.tmp / "tune.nbs", {(50, 45, N)}, {})
        self.app.open(self.tmp / "tune.nbs")
        report = self.app.message.cget("text")
        self.assertIn("Opened", report)
        self.app.hover(self.at(10, 45))
        self.assertEqual(self.app.message.cget("text"), report)
        self.assertIn("0.10 s", self.app.where.cget("text"))

    def test_a_file_dragged_from_explorer_opens_like_file_open(self):
        tune, other = self.tmp / "tune.nbs", self.tmp / "zażółć.nbs"
        song.save(tune, {(50, 45, N)}, {})
        song.save(other, {(60, 45, N)}, {})
        self.drop(tune)
        self.assertEqual((self.app.name, self.app.doc.notes), ("tune", {(50, 45, N)}))
        self.click(100, 45)  # unsaved: it asks first, Cancel keeps the song
        with mock.patch.object(studio.messagebox, "askyesnocancel", return_value=None) as ask:
            self.drop(other, tune)
        ask.assert_called_once()
        self.assertEqual(self.app.name, "tune")
        with mock.patch.object(studio.messagebox, "askyesnocancel", return_value=False):  # "don't save"
            self.drop(other, tune)  # several: the first opens
        self.assertEqual((self.app.name, self.app.doc.notes), ("zażółć", {(60, 45, N)}))
        src = self.tmp / "a.mid"
        src.write_bytes(midi(tempo(0, 1_000_000), note(0, 60)))
        with mock.patch.object(self.root, "wait_window", side_effect=lambda top: self.app.importer.finish()) as wait:
            self.drop(src)
        wait.assert_called_once()  # through the import window
        self.assertEqual((self.app.name, self.app.doc.notes), ("a", {(5, 39, N)}))

    def test_a_file_given_on_the_command_line_opens(self):
        song.save(self.tmp / "tune.nbs", {(50, 45, N)}, {})
        root = tk.Tk()
        root.withdraw()
        self.addCleanup(root.destroy)
        made, real = [], studio.Studio
        with mock.patch.object(sys, "argv", ["studio.py", str(self.tmp / "tune.nbs")]), \
             mock.patch.object(studio.tk, "Tk", return_value=root), mock.patch.object(root, "mainloop"), \
             mock.patch.object(studio, "Studio", side_effect=lambda *a: made.append(real(*a))):
            studio.main()
        app = made[0]
        self.addCleanup(app.lock.close)
        self.assertEqual(app.doc.notes, {(50, 45, N)})

    def test_delay_table_shows_the_wiring(self):
        self.app.doc.change({(50, 45, N), (55, 45, N), (56, 45, "drum")})
        self.app.changed()
        rows = self.app.table().splitlines()
        self.assertEqual(len(rows), 4)
        self.assertIn("delay 1", rows[3])  # the third delay is started by the first, not the second
        self.assertIn("0.06", rows[3])
        self.assertIn("drum", rows[3])

    def test_a_file_dropped_while_the_import_window_is_open_waits(self):
        tune, src = self.tmp / "tune.nbs", self.tmp / "a.mid"
        song.save(tune, {(50, 45, N)}, {})
        src.write_bytes(midi(tempo(0, 1_000_000), note(0, 60)))
        self.click(20, 45)
        before = self.app.doc.notes

        def meanwhile(top):
            top.deiconify()
            top.update()
            top.grab_set()
            self.drop(tune)
            self.assertEqual(self.app.doc.notes, before)
            self.app.importer.cancel()

        with mock.patch.object(self.root, "wait_window", side_effect=meanwhile), \
             mock.patch.object(studio.messagebox, "showerror", side_effect=AssertionError), \
             mock.patch.object(studio.messagebox, "askyesnocancel", return_value=False):
            self.app.open(src)
            self.assertEqual(self.app.doc.notes, before)  # cancelled: nothing changed
            self.app.look_for_drops()  # now it is its turn
        self.assertEqual(self.app.doc.notes, {(50, 45, N)})

    def test_the_wheel_over_a_choice_in_the_import_window_does_not_change_it(self):
        src = self.tmp / "a.mid"
        src.write_bytes(midi(tempo(0, 1_000_000), note(0, 60)))
        seen = []

        def boxes(widget):
            return [widget] * isinstance(widget, ttk.Combobox) + [b for c in widget.winfo_children() for b in boxes(c)]

        def turn(top):
            top.update()
            for box in boxes(top):
                before = box.get()
                box.event_generate("<MouseWheel>", delta=120)
                box.event_generate("<MouseWheel>", delta=-120)
                box.event_generate("<MouseWheel>", delta=-120)
                top.update()
                seen.append((before, box.get()))
            self.app.importer.cancel()

        with mock.patch.object(self.root, "wait_window", side_effect=turn):
            self.app.open(src)
        self.assertTrue(seen)
        for before, after in seen:
            self.assertEqual(before, after)

    def test_autosave_goes_on_after_any_error(self):
        self.click(20, 45)
        self.root.after_cancel(self.app.autosave_id)
        with mock.patch.object(self.app, "autosave", side_effect=ValueError("x")), \
             mock.patch.object(self.root, "after", return_value="next") as after:
            self.app.autosave_tick()
        after.assert_called_once()
        self.app.autosave_id = None

    def test_a_click_that_shakes_a_little_does_not_move_the_note(self):
        self.click(20, 45)
        x, y = self.app.x(20) + 2, self.app.y(45) + self.app.row - 1  # the lowest pixels of the note
        self.app.press(SimpleNamespace(x=x, y=y, state=0, delta=0, x_root=0, y_root=0))
        self.app.motion(SimpleNamespace(x=x, y=y + 2, state=0, delta=0, x_root=0, y_root=0))
        self.app.release(SimpleNamespace(x=x, y=y + 2, state=0, delta=0, x_root=0, y_root=0))
        self.assertEqual(self.app.doc.notes, {(20, 45, N)})

    def test_a_click_under_the_grid_does_nothing(self):
        self.click(20, song.KEY_MIN)
        under = SimpleNamespace(x=self.app.x(30) + 2, y=self.app.y(song.KEY_MIN) + self.app.row + 150, state=0, delta=0,
                                x_root=0, y_root=0)
        self.app.press(under)
        self.app.release(under)
        under.x = self.app.x(20) + 2
        self.app.erase_press(under)
        self.assertEqual(self.app.doc.notes, {(20, song.KEY_MIN, N)})

    def test_a_song_opened_by_a_relative_path_is_remembered_by_its_full_one(self):
        self.app.remember("tune.nbs")
        self.assertEqual(self.app.recent(), [str(Path("tune.nbs").absolute())])

    def test_giving_a_double_note_another_instrument_keeps_its_blocks(self):
        self.app.start_document({(20, 45, N)}, {}, "t", counts={(20, 45, N): 3})
        self.app.selection = {(20, 45, N)}
        self.app.instrument_var.set("drum")
        self.app.set_instrument()
        self.assertEqual(self.app.doc.counts, {(20, 45, "drum"): 3})
        self.assertEqual(self.app.selection, {(20, 45, "drum")})

    def test_a_note_deleted_while_the_song_plays_goes_quiet(self):
        now = self.clock()
        self.app.start_document({(5, 45, N), (5, 40, N), (400, 50, N)}, {}, "t")
        self.app.toggle_play()
        now[0] += 0.5
        self.app.doc.change(self.app.doc.notes - {(5, 45, N)})
        self.app.changed()
        self.assertEqual([k for t, k, *_ in self.app.playing.events if t < 0], [40])  # the other one rings on

    def test_of_two_notes_in_one_cell_a_click_takes_the_one_on_top(self):
        for other in ("drum", "a", "b", "c", "d", "e"):  # the order of a set is different in every run
            self.app.start_document({(20, 45, N), (20, 45, other)}, {}, "t")
            self.assertEqual(self.app.note_at(self.app.x(20) + 2, self.app.y(45) + 2), list(self.app.doc.notes)[-1])

    def test_keys_pressed_while_a_mouse_button_is_held_do_no_harm(self):
        self.app.start_document({(20, 45, N), (900, 45, N)}, {}, "t")
        for key in (self.app.toggle_play, self.app.stop, self.app.escape):
            self.app.hold(1)
            key()
            self.app.let_go()
            self.assertIsNone(self.app.held)
            self.app.stop()
        self.app.doc.change(speeds={20: 50})
        self.app.undo()
        self.app.move_speed(20, 30)  # its drag goes on after Ctrl+Z took it away
        self.assertEqual(self.app.doc.speeds, {})

    def test_the_window_can_be_closed_while_the_import_of_a_file_from_the_command_line_waits(self):
        src = self.tmp / "a.mid"
        src.write_bytes(midi(tempo(0, 1_000_000), note(0, 60)))
        root = tk.Tk()
        root.withdraw()
        with mock.patch.object(studio.Studio, "ask_import", autospec=True, side_effect=lambda app, path: app.close()):
            studio.Studio(root, src)
        with self.assertRaises(tk.TclError):
            root.winfo_exists()

    def test_select_nothing_in_the_menu_does_not_stop_the_song(self):
        self.app.start_document({(20, 45, N), (900, 45, N)}, {}, "t")
        self.app.select_all()
        self.app.toggle_play()
        bar = self.root.nametowidget(self.root.cget("menu"))
        for menu in bar.winfo_children():
            for i in range((menu.index("end") if menu.index("end") is not None else -1) + 1):
                if menu.type(i) == "command" and menu.entrycget(i, "label") == "Select nothing":
                    menu.invoke(i)
        self.assertEqual(self.app.selection, set())
        self.assertTrue(self.app.playing)

    def test_the_summary_says_which_chain_of_the_macro_plays_the_song_as_shown(self):
        def summary(notes, speeds=None):
            self.app.start_document(notes, speeds or {}, "t")
            return self.app.info.cget("text")
        self.assertNotIn("gap", summary({(20, 45, N)}))  # one note has none
        self.assertIn("the macro builds it 1:1", summary({(20, 45, N), (25, 45, N)}))
        for close in (summary({(20, 45, N), (24, 45, N)}), summary({(20, 45, N), (21, 46, N)}, {10: 1000})):
            self.assertIn('in the macro choose "0.01 s notes"', close)
            self.assertNotIn("1:1", close)
        drums = summary({(20, 45, N), (40, 45, "drum"), (60, 45, "drum")})
        self.assertIn("2 game sounds (the macro leaves them out for now)", drums)
        self.assertNotIn("1:1", drums)

    def test_an_nbs_opens_the_same_whatever_song_was_shown_before(self):
        piano = self.tmp / "piano.nbs"
        song.save(piano, {(10, 45, "My Piano")}, {})
        self.app.start_document({(20, 45, "My Piano")}, {}, "other")  # a song with that sound, its folder gone
        self.app.open(piano)
        self.assertEqual(self.app.doc.notes, {(10, 45, N)})

    def test_saving_a_sound_whose_name_macro_3_1_cannot_read_says_so(self):
        self.app.start_document({(20, 45, N), (30, 45, "dzwon \u0141atwy"), (40, 45, "\u0436\u0443\u043a")}, {}, "t")
        with mock.patch.object(studio.filedialog, "asksaveasfilename", return_value=str(self.tmp / "s.nbs")):
            self.assertTrue(self.app.save())
        text = self.app.message.cget("text")
        self.assertIn("macro 3.1 cannot open it", text)
        self.assertIn("dzwon \u0141atwy", text)
        self.assertNotIn("\u0436\u0443\u043a", text)  # its bytes are all in cp1252: the macro reads it

    def test_warns_when_a_speed_up_puts_two_columns_on_one_game_tick(self):
        self.app.doc.change({(20, 45, N), (21, 46, N)}, {10: 1000})
        self.app.changed()
        self.assertIn("same 0.01 s", self.app.info.cget("text"))


if __name__ == "__main__":
    unittest.main()
