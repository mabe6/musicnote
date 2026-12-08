"""Kolejność wejścia makra z podstawioną myszą, klawiaturą i zegarem (nic nie trafia do systemu)."""
import os
import sys
import tempfile
import types
import unittest

import pynbs

events = []  # ("click", (x, y)) / ("down", key) / ("up", key) / ("key", key) / ("hold", s)

fake_keyboard = types.SimpleNamespace(
    press=lambda key: events.append(("down", key)),
    release=lambda key: events.append(("up", key)),
    press_and_release=lambda key: events.append(("key", key)),
    on_press_key=lambda *a: None,
    is_pressed=lambda key: False,
    unhook_all=lambda: None,
)
sys.modules["keyboard"] = fake_keyboard  # przed importem, żeby nie rejestrować globalnych F6/F7

import musicnote  # noqa: E402

FRAME = 1 / 30


class FakeClock:
    def __init__(self):
        self.now = 0.0

    def sleep(self, seconds):
        self.now += seconds

    def time(self):
        return self.now

    perf_counter = time


class MacroTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        musicnote.root.withdraw()
        # 2 t/s: tick 0 i 1 -> dwa delaye po 0,5 s, tick 3 -> 1,0 s
        song = pynbs.new_file(tempo=2.0)
        song.notes = [pynbs.Note(tick=0, layer=0, instrument=0, key=33), pynbs.Note(tick=0, layer=1, instrument=0, key=40),
                      pynbs.Note(tick=1, layer=0, instrument=0, key=33), pynbs.Note(tick=3, layer=0, instrument=0, key=33)]
        cls.path = os.path.join(tempfile.mkdtemp(), "t.nbs")
        song.save(cls.path)

    def setUp(self):
        musicnote.filedialog = types.SimpleNamespace(askopenfilename=lambda **k: self.path)
        musicnote.load_nbs()
        musicnote.delay_grid.update(top_left=(100, 100), top_right=(400, 100),
                                    bottom_right=(400, 200), bottom_left=(100, 200))
        musicnote.columns_override = 3
        musicnote.update_mapping()
        musicnote.note_positions["F#0"] = [(10, 500)]
        musicnote.note_positions["C#7"] = [(20, 500)]
        musicnote.delay_tool_pos = (900, 900)

        self.cursor = None
        self.pressed_at = None
        self.clock = FakeClock()
        musicnote.time = self.clock
        musicnote.to_absolute_coords = lambda x, y: (round(x), round(y))
        musicnote._send_input_mouse = self.mouse
        musicnote._tk_call_sync = lambda func: func()
        musicnote.current_tool = None
        musicnote.stop_event.clear()
        musicnote.pause_event.clear()
        musicnote.PROGRESS_PATH = os.path.join(tempfile.mkdtemp(), "progress.json")
        self.window = (7, "Roblox")
        musicnote.foreground_window = lambda: self.window
        musicnote.client_bounds = lambda hwnd: (0, 0, 800, 600)
        musicnote.get_cursor_pos = lambda: self.cursor or (500, 500)
        musicnote.COUNTDOWN_S = 0
        musicnote.guard = musicnote.make_guard(7)
        self.settings = musicnote._start_settings()
        events.clear()

    def mouse(self, x, y, flags):
        if flags & musicnote.MOUSEEVENTF_MOVE:
            self.cursor = (x, y)
        elif flags == musicnote.MOUSEEVENTF_LEFTDOWN:
            self.pressed_at = self.clock.now
            events.append(("click", self.cursor))
        else:
            events.append(("hold", self.clock.now - self.pressed_at))

    def inputs(self):
        return [e for e in events if e[0] != "hold"]

    def test_four_corners_give_one_position_per_delay(self):
        self.assertEqual([(round(x), round(y)) for x, y in musicnote.tick_positions],
                         [(150, 150), (250, 150), (350, 150)])

    def test_build_selects_with_ctrl_then_clicks_the_note(self):
        musicnote.play_song_thread(self.settings)
        c0, c1, c2 = (150, 150), (250, 150), (350, 150)
        self.assertEqual(self.inputs(), [
            ("key", "4"),
            ("click", c0), ("down", "ctrl"), ("click", c1), ("click", c2), ("up", "ctrl"), ("click", (10, 500)),
            ("click", c0), ("click", (20, 500)),
        ])

    def test_every_click_is_held_for_a_full_frame(self):
        musicnote.play_song_thread(self.settings)
        holds = [s for kind, s in events if kind == "hold"]
        self.assertTrue(holds)
        for hold in holds:
            self.assertGreaterEqual(hold, FRAME - 1e-9)

    def test_wait_after_note_grows_with_batch_size_and_connections(self):
        self.settings.update(base_s=1.0, per_delay_ms=100.0, per_100_conn_ms=1000.0)
        waits = []
        musicnote.guard.wait = lambda s: waits.append(s) if s >= 1.0 else None
        musicnote.play_song_thread(self.settings)
        self.assertAlmostEqual(waits[0], 1.0 + 3 * 0.1)             # 3 delaye, 0 połączeń
        self.assertAlmostEqual(waits[1], 1.0 + 1 * 0.1 + 3 * 0.01)  # 1 delay, 3 połączenia

    def test_delay_tool_selects_each_group_with_shift_and_pastes_its_value(self):
        pasted = []
        musicnote._tk_call_sync = lambda func: (func(), pasted.append(musicnote.root.clipboard_get()))
        musicnote.apply_delay_tool(self.settings)
        self.assertEqual(pasted, ["0.50", "1.00"])
        first = self.inputs()[:8]
        self.assertEqual(first, [("key", "6"), ("key", "6"), ("key", "6"), ("click", (150, 150)),
                                 ("down", "shift"), ("click", (250, 150)), ("up", "shift"),
                                 ("click", (900, 900))])

    def stop_after_clicks(self, count, action):
        """Run action() once the count-th click has happened."""
        original = self.mouse

        def mouse(x, y, flags):
            original(x, y, flags)
            if flags == musicnote.MOUSEEVENTF_LEFTUP and sum(e[0] == "click" for e in events) == count:
                action()
        musicnote._send_input_mouse = mouse

    def test_f7_during_selection_stops_without_another_click_and_releases_ctrl(self):
        self.stop_after_clicks(2, musicnote._on_f7)
        with self.assertRaises(musicnote.Interrupted):
            musicnote.play_song_thread(self.settings)
        self.assertEqual(sum(e[0] == "click" for e in events), 2)
        self.assertEqual(events[-1], ("up", "ctrl"))

    def test_f7_handler_never_releases_keys_under_the_running_click(self):
        # releasing Ctrl from the hotkey thread could turn the next click into a plain, connecting click
        musicnote._on_f7()
        self.assertEqual(events, [])

    def test_focus_loss_stops_the_run(self):
        self.stop_after_clicks(1, lambda: setattr(self, "window", (9, "Discord")))
        with self.assertRaisesRegex(musicnote.Interrupted, "focus"):
            musicnote.play_song_thread(self.settings)
        self.assertEqual(sum(e[0] == "click" for e in events), 1)

    def test_run_does_not_click_anything_before_the_job(self):
        seen = []
        musicnote._run_job("Test", lambda: seen.extend(events))
        self.assertEqual(seen, [])

    def test_run_does_not_start_unless_roblox_is_in_front(self):
        self.window = (9, "Discord")
        ran = []
        musicnote._run_job("Test", lambda: ran.append(1))
        self.assertEqual(ran, [])


    def read_log(self, run):
        path = os.path.join(tempfile.mkdtemp(), "musicnote.log")
        musicnote.LOG_PATH = path
        try:
            run()
        finally:
            musicnote.set_file_logging(False)
        if not os.path.exists(path):
            return None
        with open(path, encoding="utf-8") as handle:
            return handle.read()

    def test_log_has_one_line_per_batch_and_per_delay_group(self):
        self.settings["log"] = True

        def run():
            musicnote.play_song_thread(self.settings)
            musicnote.apply_delay_tool(self.settings)
        text = self.read_log(run)
        self.assertIn("batch 1/2 note=F#0 capture=1 delays=3 connections_before=0 song=0.50-2.00s", text)
        self.assertIn("batch 2/2 note=C#7 capture=1 delays=1 connections_before=3", text)
        self.assertIn("group 1/2 value=0.50 delays=2", text)

    def test_no_log_file_unless_enabled(self):
        self.assertIsNone(self.read_log(lambda: musicnote.play_song_thread(self.settings)))

    def test_find_heard_time_prints_the_batches(self):
        musicnote.heard_var.set("0.5")
        musicnote.find_heard_time()
        text = musicnote.output_text.get("1.0", "end")
        self.assertIn("cell 0 (tick 0)", text)
        self.assertIn("batch 1: F#0", text)
        self.assertIn("batch 2: C#7", text)


    def saved_build(self):
        import progress
        batches = musicnote.timing.plan_batches(musicnote.chain, musicnote.notes_by_tick)
        state = progress.saved(musicnote.PROGRESS_PATH, "build", progress.fingerprint(batches))
        return state and (state["done"], state["dirty"])

    def test_finished_build_is_saved(self):
        musicnote.play_song_thread(self.settings)
        self.assertEqual(self.saved_build(), (2, False))

    def test_stop_during_selection_is_saved_as_dirty(self):
        self.stop_after_clicks(2, musicnote._on_f7)
        with self.assertRaises(musicnote.Interrupted):
            musicnote.play_song_thread(self.settings)
        self.assertEqual(self.saved_build(), (0, True))

    def test_stop_right_after_the_note_click_counts_the_batch_as_done(self):
        self.stop_after_clicks(4, musicnote._on_f7)  # 3 delays + the note
        with self.assertRaises(musicnote.Interrupted):
            musicnote.play_song_thread(self.settings)
        self.assertEqual(self.saved_build(), (1, False))

    def test_resume_starts_at_the_chosen_batch(self):
        musicnote.play_song_thread(self.settings, start=2)
        self.assertEqual(self.inputs(), [("key", "4"), ("click", (150, 150)), ("click", (20, 500))])

    def test_f8_pauses_after_the_current_batch(self):
        self.stop_after_clicks(1, musicnote._on_f8)
        musicnote.play_song_thread(self.settings)
        self.assertEqual(sum(e[0] == "click" for e in events), 4)
        self.assertEqual(self.saved_build(), (1, False))

    def test_delay_tool_resumes_at_the_chosen_group(self):
        pasted = []
        musicnote._tk_call_sync = lambda func: (func(), pasted.append(musicnote.root.clipboard_get()))
        musicnote.apply_delay_tool(self.settings, start=2)
        self.assertEqual(pasted, ["1.00"])

    def test_asks_where_to_start_only_when_this_plan_was_started_before(self):
        asked = []
        musicnote._ask_start = lambda *args: asked.append(args) or 2
        batches = musicnote.timing.plan_batches(musicnote.chain, musicnote.notes_by_tick)
        self.assertEqual(musicnote.choose_start("build", batches, len(batches)), 1)
        self.assertEqual(asked, [])
        self.stop_after_clicks(4, musicnote._on_f7)
        with self.assertRaises(musicnote.Interrupted):
            musicnote.play_song_thread(self.settings)
        self.assertEqual(musicnote.choose_start("build", batches, len(batches)), 2)
        self.assertEqual(asked, [("build", 1, 2, False)])


    def test_shift_lock_stops_before_the_click(self):
        original = self.mouse

        def locked(x, y, flags):  # Shift Lock keeps the cursor in the middle of the screen
            original(x, y, flags)
            self.cursor = (400, 300)
        musicnote._send_input_mouse = locked
        with self.assertRaisesRegex(musicnote.Interrupted, "Shift Lock"):
            musicnote.play_song_thread(self.settings)
        self.assertEqual([e for e in events if e[0] == "click"], [])


    def test_both_buttons_run_from_click_to_the_last_input(self):
        class Now:  # the worker thread runs right away, in the test thread
            def __init__(self, target, daemon):
                self.start = target
        real_thread, musicnote.threading.Thread = musicnote.threading.Thread, Now
        try:
            musicnote.minimize_on_play_var.set(False)
            musicnote.output_text.delete("1.0", "end")
            musicnote.play_song()
            musicnote.run_set_delays()
            musicnote.root.update()
        finally:
            musicnote.threading.Thread = real_thread
        text = musicnote.output_text.get("1.0", "end")
        self.assertIn("Build done", text)
        self.assertIn("applied 1.00 to 1 delays", text)
        self.assertNotIn("Error", text)
        self.assertFalse(musicnote.is_building or musicnote.is_setting_delays)


if __name__ == "__main__":
    unittest.main()
