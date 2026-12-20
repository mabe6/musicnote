"""Makro z podstawioną myszą, klawiaturą i zegarem (nic nie trafia do systemu ani do %APPDATA%)."""
import os
import sys
import contextlib
import tempfile
import types
import unittest

import pynbs

events = []  # ("click", (x, y)) / ("down", key) / ("up", key) / ("key", key) / ("hold", s)
hooks = {"press": set(), "release": set()}

fake_keyboard = types.SimpleNamespace(
    press=lambda key: events.append(("down", key)),
    release=lambda key: events.append(("up", key)),
    press_and_release=lambda key: events.append(("key", key)),
    on_press_key=lambda key, handler: hooks["press"].add(key),
    on_release_key=lambda key, handler: hooks["release"].add(key),
    unhook_all=lambda: None,
)
sys.modules["keyboard"] = fake_keyboard  # przed importem, żeby nie rejestrować globalnych klawiszy
os.environ["MUSICNOTE_DATA"] = tempfile.mkdtemp()

import checkpoint  # noqa: E402
import musicnote  # noqa: E402
import timing  # noqa: E402

FRAME = 1 / 30
CELLS = [(150, 150), (250, 150), (350, 150)]
ROBLOX = (7, "Roblox")
# tool 4's Unbind block button and tool 6's Delay time field, in a window of 800 x 600 at (0, 0)
UNBIND, FIELD = [tuple(round(v) for v in point) for point in timing.tool_gui_points(800, 600)]
SELECTED_BG = "#9be29b"


class FakeClock:
    def __init__(self):
        self.now = 0.0

    def sleep(self, seconds):
        self.now += seconds

    def time(self):
        return self.now

    perf_counter = time


class Now:
    """Stand-in for threading.Thread: the worker runs right away, in the test thread."""

    def __init__(self, target, daemon):
        self.start = target


class FakeCanvas:
    def __init__(self):
        self.items = []
        self.fills = {}  # tag -> colour of the dot drawn with it
        self.radii = {}  # tag -> its radius

    def delete(self, *_):
        self.items = []
        self.fills = {}

    def itemconfig(self, tag, fill):
        self.fills[tag] = fill

    def coords(self, *_):
        pass

    def create_oval(self, x1, y1, x2, y2, **options):
        self.items.append(("oval", (x1 + x2) / 2, (y1 + y2) / 2))
        if "tags" in options:
            self.fills[options["tags"]] = options["fill"]
            self.radii[options["tags"]] = (x2 - x1) / 2

    def create_text(self, x, y, **options):
        self.items.append(("text", options["text"]))

    def bbox(self, *_):
        return None


class FakeOverlay:
    """Stand-in for the windows over the game."""

    def __init__(self):
        self.canvas = FakeCanvas()
        self.visible = False
        self.place = None

    def show(self, x, y, width, height, clickable=False):
        self.visible, self.place = True, (x, y, width, height)
        self.clickable = clickable

    def hide(self):
        self.visible = False

    def texts(self):
        return [item[1] for item in self.canvas.items if item[0] == "text"]


class MacroTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        musicnote.root.withdraw()
        # 2 t/s: tick 0 i 1 -> dwa delaye po 0,5 s, tick 3 -> 1,0 s
        song = pynbs.new_file(tempo=2.0)
        song.notes = [pynbs.Note(tick=0, layer=0, instrument=0, key=33),
                      pynbs.Note(tick=0, layer=1, instrument=0, key=40),
                      pynbs.Note(tick=1, layer=0, instrument=0, key=33),
                      pynbs.Note(tick=3, layer=0, instrument=0, key=33)]
        cls.path = os.path.join(tempfile.mkdtemp(), "t.nbs")
        song.save(cls.path)

    def setUp(self):
        musicnote.root.update()  # callbacks left by the previous test run now, not in this one
        musicnote.STATE_PATH = os.path.join(tempfile.mkdtemp(), "state.json")
        musicnote.saved = checkpoint.default_state()
        musicnote.clear_points()
        musicnote.target = None
        musicnote.target_slots = []
        musicnote.status_overlay = FakeOverlay()
        musicnote.points_overlay = FakeOverlay()
        musicnote.overlay_shown = False
        musicnote.status_text = ""
        musicnote.is_running = False
        musicnote.dirty_ack = None
        musicnote.colour_choice.clear()
        musicnote.open_tool_var.set(False)
        musicnote.chain_var.set("normal")
        musicnote.repeat_var.set(False)
        musicnote.notes_only_var.set(True)
        musicnote.edit_dots_var.set(False)
        musicnote.dot_size_var.set(2)
        musicnote.skew_x_var.set(0.0)
        musicnote.skew_y_var.set(0.0)
        musicnote.cols_var.set("3")
        musicnote.rows_var.set("")
        musicnote.stop_event.clear()
        musicnote.pause_event.clear()
        musicnote.filedialog = types.SimpleNamespace(askopenfilename=lambda **k: self.path)
        musicnote.load_nbs()
        musicnote.job_var.set("build")  # as after clicking Make Song
        musicnote.delay_grid.update(top_left=(100, 100), bottom_right=(400, 200))
        musicnote.update_mapping()
        musicnote.note_positions["F#0"] = [(10, 500)]
        musicnote.note_positions["C#7"] = [(20, 500)]
        musicnote.saved["window_bounds"] = [0, 0, 800, 600]

        self.cursor = None
        self.pressed_at = None
        self.window = ROBLOX
        self.bounds = (0, 0, 800, 600)
        self.clock = FakeClock()
        musicnote.time = self.clock
        musicnote.to_absolute_coords = lambda x, y: (round(x), round(y))
        musicnote.exact_pointer_motion = contextlib.nullcontext  # never touch the real mouse settings
        self.moves = []
        musicnote._send_input_mouse = self.mouse
        musicnote._tk_call_sync = lambda func: func()
        musicnote.foreground_window = lambda: self.window
        musicnote.client_bounds = lambda hwnd: self.bounds
        musicnote.get_cursor_pos = lambda: self.cursor or (500, 500)
        musicnote.current_tool = None
        musicnote.guard = musicnote.make_guard(7)
        self.settings = musicnote._start_settings()
        musicnote.root.update()
        musicnote.output_text.delete("1.0", "end")
        events.clear()

    # ---- helpers ----
    def mouse(self, x, y, flags):
        if flags & musicnote.MOUSEEVENTF_MOVE:
            self.moves.append("jump" if flags & musicnote.MOUSEEVENTF_ABSOLUTE else (x, y))
            self.cursor = (x, y) if flags & musicnote.MOUSEEVENTF_ABSOLUTE else (self.cursor[0] + x, self.cursor[1] + y)
        elif flags == musicnote.MOUSEEVENTF_LEFTDOWN:
            self.pressed_at = self.clock.now
            events.append(("click", self.cursor))
        else:
            events.append(("hold", self.clock.now - self.pressed_at))

    def inputs(self):
        return [e for e in events if e[0] != "hold"]

    def clicks(self):
        return [e[1] for e in events if e[0] == "click"]

    def output(self):
        musicnote.root.update()
        return musicnote.output_text.get("1.0", "end")

    def stop_after_clicks(self, count, action):
        original = self.mouse

        def mouse(x, y, flags):
            original(x, y, flags)
            if flags == musicnote.MOUSEEVENTF_LEFTUP and len(self.clicks()) == count:
                action()
        musicnote._send_input_mouse = mouse

    def press_f6(self):
        real = musicnote.threading.Thread
        musicnote.threading.Thread = Now
        try:
            musicnote.toggle_run(self.window)
            musicnote.root.update()
        finally:
            musicnote.threading.Thread = real

    def build_progress(self):
        state, problem = checkpoint.load_state(musicnote.STATE_PATH)
        self.assertIsNone(problem)
        entry = state["progress"].get("build")
        return entry and (entry["done"], entry["dirty"])

    # ---- build and Tool 6 ----
    def test_two_corners_give_one_position_per_delay(self):
        self.assertEqual([(round(x), round(y)) for x, y in musicnote.tick_positions], CELLS)

    def test_skew_moves_the_dots_at_once(self):
        musicnote.skew_x_var.set(0.1)
        self.assertEqual([(round(x), round(y)) for x, y in musicnote.tick_positions],
                         [(140, 150), (250, 150), (360, 150)])

    def test_mouse_moves_like_the_painter(self):
        musicnote.move_and_click_abs(150, 150)
        self.assertEqual(self.moves, ["jump", (-1, 0), (1, 0)])  # jump, then 1 px out and back
        self.assertEqual(self.clicks(), [(150, 150)])

    def test_with_the_tool_in_hand_the_build_presses_no_tool_key(self):
        musicnote.play_song_thread(self.settings)
        c0, c1, c2 = CELLS
        self.assertEqual(self.inputs(), [
            ("click", c0), ("down", "ctrl"), ("click", c1), ("click", c2), ("up", "ctrl"), ("click", (10, 500)),
            ("click", c0), ("click", (20, 500)),
        ])

    def test_open_tool_equips_it_and_puts_it_away(self):
        self.settings["open_tool"] = True
        musicnote.play_song_thread(self.settings)
        self.assertEqual(self.inputs()[0], ("key", "4"))
        self.assertEqual(self.inputs()[-1], ("key", "4"))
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
        self.assertAlmostEqual(waits[0], 1.0 + 3 * 0.1)
        self.assertAlmostEqual(waits[1], 1.0 + 1 * 0.1 + 3 * 0.01)

    def test_delay_tool_selects_each_group_with_shift_and_pastes_its_value(self):
        pasted = []
        musicnote._tk_call_sync = lambda func: (func(), pasted.append(musicnote.root.clipboard_get()))
        musicnote.apply_delay_tool(self.settings)
        self.assertEqual(pasted, ["0.50", "1.00"])
        self.assertIn(("click", FIELD), self.inputs())
        self.assertEqual(self.inputs()[:6], [("key", "6"), ("key", "6"), ("click", CELLS[0]),
                                             ("down", "shift"), ("click", CELLS[1]), ("up", "shift")])
        self.assertEqual(self.inputs()[-1], ("key", "6"))

    def record_long_waits(self):
        """Waits of 1 s and more show up between the clicks and keys."""
        musicnote.guard.wait = lambda s: events.append(("wait", round(s, 3))) if s >= 1.0 else None

    def test_the_delay_tool_waits_at_every_step_of_the_time_field_and_holds_ctrl_for_the_paste(self):
        self.settings.update(value_wait_s=1.0, per_delay_ms=100.0)
        self.record_long_waits()
        musicnote.apply_delay_tool(self.settings)
        self.assertEqual(self.inputs()[:17], [
            ("key", "6"), ("key", "6"), ("wait", 1.0),                 # the tool is in hand again
            ("click", CELLS[0]), ("down", "shift"), ("click", CELLS[1]), ("up", "shift"),
            ("wait", 1.2), ("click", FIELD), ("wait", 1.0),            # 2 delays selected: 100 ms more for each
            ("down", "ctrl"), ("key", "v"), ("up", "ctrl"), ("key", "enter"), ("wait", 1.2),
            ("key", "6"), ("key", "6")])

    def test_ctrl_is_down_for_whole_frames_before_v_or_the_game_types_the_letter(self):
        times = {}
        for name in ("press", "release", "press_and_release"):
            original = getattr(fake_keyboard, name)
            self.addCleanup(setattr, fake_keyboard, name, original)
            setattr(fake_keyboard, name, lambda key, name=name, original=original:
                    (times.setdefault((name, key), self.clock.now), original(key)))
        musicnote.apply_delay_tool(self.settings)
        self.assertGreaterEqual(times["press_and_release", "v"] - times["press", "ctrl"], 2 * FRAME - 1e-9)
        self.assertGreaterEqual(times["release", "ctrl"] - times["press_and_release", "v"], 2 * FRAME - 1e-9)

    def test_unbind_is_clicked_only_after_the_same_wait(self):
        self.settings.update(value_wait_s=1.0, per_delay_ms=100.0)
        self.record_long_waits()
        musicnote.fix_delay_thread(self.settings, [1, 2, 3])
        c0, c1, c2 = CELLS
        self.assertEqual(self.inputs()[:8], [("click", c0), ("down", "ctrl"), ("click", c1), ("click", c2), ("up", "ctrl"),
                                             ("wait", 1.3), ("click", UNBIND), ("wait", 1.3)])
        events.clear()
        self.settings.update(per_delay_ms=0.0)
        musicnote.clear_song_thread(self.settings)
        self.assertEqual(self.inputs()[:3], [("click", (10, 500)), ("wait", 1.0), ("click", UNBIND)])

    def test_tool_4_gets_the_time_to_open_too(self):
        self.settings.update(open_tool=True, tool6_open_s=3.0)
        self.record_long_waits()
        for job in (musicnote.play_song_thread, musicnote.clear_song_thread,
                    lambda settings: musicnote.fix_delay_thread(settings, [2])):
            events.clear()
            job(self.settings)
            self.assertEqual(self.inputs()[:2], [("key", "4"), ("wait", 3.0)])

    def test_the_tool_waits_are_the_ones_that_worked_in_game_also_after_the_version_that_raised_them(self):
        state = checkpoint.default_state()
        state["settings"].update(tool6_open_ms=2000, value_wait_ms=600, tool_open_ms=3000, field_wait_ms=1000)
        checkpoint.save_state(musicnote.STATE_PATH, state)
        musicnote.restore_state()
        self.assertEqual((musicnote.delay_tool_wait_var.get(), musicnote.value_field_wait_var.get()), (2000, 600))
        self.assertEqual((musicnote.DEFAULT_TOOL_WAIT_MS, musicnote.DEFAULT_FIELD_WAIT_MS), (2000, 600))

    def test_delay_tool_with_open_tool_equips_waits_and_puts_it_away(self):
        self.settings["open_tool"] = True
        musicnote.apply_delay_tool(self.settings)
        keys = [e for e in self.inputs() if e == ("key", "6")]
        self.assertEqual(len(keys), 1 + 2 * 4 + 1)

    # ---- buttons: select, then F6 ----
    def answer(self, value):
        self.questions = []

        def ask(title, message, **options):
            self.questions.append(message)
            return value
        musicnote.messagebox = types.SimpleNamespace(askyesno=ask, askyesnocancel=ask)

    def test_button_selects_the_job_and_waits_for_f6(self):
        musicnote.job_var.set("")
        musicnote.make_song_btn.invoke()
        musicnote.root.update()
        self.assertEqual(events, [])
        self.assertEqual(str(musicnote.make_song_btn.cget("bg")), SELECTED_BG)
        self.assertIn("Press F6 when ready", musicnote.status_text)
        musicnote.set_delays_btn.invoke()
        self.assertNotEqual(str(musicnote.make_song_btn.cget("bg")), SELECTED_BG)
        self.assertEqual(str(musicnote.set_delays_btn.cget("bg")), SELECTED_BG)
        self.press_f6()
        self.assertIn("applied 1.00 to 1 delays", self.output())

    def test_f6_without_a_selected_job_does_nothing(self):
        musicnote.job_var.set("")
        self.press_f6()
        self.assertEqual(events, [])
        self.assertIn("Make Song or Set Delays", musicnote.status_text)

    def test_f7_while_idle_unselects_the_job(self):
        musicnote.make_song_btn.invoke()
        musicnote._on_f7()
        musicnote.root.update()
        self.assertEqual(musicnote.job_var.get(), "")
        self.assertNotEqual(str(musicnote.make_song_btn.cget("bg")), SELECTED_BG)

    def test_button_says_what_is_missing_instead_of_selecting(self):
        musicnote.job_var.set("")
        musicnote.note_positions["C#7"] = []
        musicnote.make_song_btn.invoke()
        self.assertEqual(musicnote.job_var.get(), "")
        self.assertIn("C#7", musicnote.status_text)

    def test_half_built_song_asks_continue_or_from_the_start(self):
        self.stop_after_clicks(1, lambda: musicnote.toggle_run(self.window))
        self.press_f6()
        musicnote._send_input_mouse = self.mouse
        for reply, selected, done in ((None, "", 1), (True, "build", 1), (False, "build", None)):
            musicnote.job_var.set("")
            self.answer(reply)
            musicnote.make_song_btn.invoke()
            musicnote.root.update()
            self.assertIn("1/2", self.questions[0])
            progress = self.build_progress()  # starting again forgets the progress
            self.assertEqual((musicnote.job_var.get(), progress and progress[0]), (selected, done), reply)

    def test_built_song_is_built_again_only_after_a_yes(self):
        self.press_f6()
        self.answer(False)
        musicnote.job_var.set("")
        musicnote.make_song_btn.invoke()
        self.assertEqual(musicnote.job_var.get(), "")
        self.answer(True)
        musicnote.make_song_btn.invoke()
        musicnote.root.update()
        self.assertEqual((musicnote.job_var.get(), self.build_progress()), ("build", None))
        self.assertIn("clean grid", self.questions[0])

    def test_after_the_delays_nothing_stays_selected(self):
        musicnote.job_var.set("delays")
        self.press_f6()
        self.assertEqual(musicnote.job_var.get(), "")

    # ---- stopping ----
    def test_f7_during_selection_stops_without_another_click_and_releases_ctrl(self):
        self.stop_after_clicks(2, musicnote._on_f7)
        with self.assertRaises(musicnote.Interrupted):
            musicnote.play_song_thread(self.settings)
        self.assertEqual(len(self.clicks()), 2)
        self.assertEqual(events[-1], ("up", "ctrl"))
        self.assertEqual(self.build_progress(), (0, True))

    def test_f7_handler_never_releases_keys_under_the_running_click(self):
        musicnote._on_f7()
        self.assertEqual(events, [])

    def test_stop_right_after_the_note_click_counts_the_batch_as_done(self):
        self.stop_after_clicks(4, musicnote._on_f7)
        with self.assertRaises(musicnote.Interrupted):
            musicnote.play_song_thread(self.settings)
        self.assertEqual(self.build_progress(), (1, False))

    def test_focus_loss_stops_the_run(self):
        self.stop_after_clicks(1, lambda: setattr(self, "window", (9, "Discord")))
        with self.assertRaisesRegex(musicnote.Interrupted, "focus"):
            musicnote.play_song_thread(self.settings)
        self.assertEqual(len(self.clicks()), 1)

    def test_shift_lock_stops_before_the_click(self):
        original = self.mouse

        def locked(x, y, flags):
            original(x, y, flags)
            self.cursor = (400, 300)
        musicnote._send_input_mouse = locked
        with self.assertRaisesRegex(musicnote.Interrupted, "Shift Lock"):
            musicnote.play_song_thread(self.settings)
        self.assertEqual(self.clicks(), [])

    # ---- F5-F8 ----
    def test_hotkeys_are_registered_like_the_painter(self):
        self.assertEqual(hooks["release"], {"f5", "f6", "f8"})  # no auto-repeat while held
        self.assertEqual(hooks["press"], {"f7"})                # stop reacts at once

    def test_f6_outside_roblox_does_nothing(self):
        self.window = (9, "Discord")
        self.press_f6()
        self.assertEqual(events, [])
        self.assertIn("Roblox", self.output())

    def test_f6_builds_then_next_f6_sets_the_delays(self):
        self.press_f6()
        self.assertIn("Build done", self.output())
        self.assertEqual(musicnote.job_var.get(), "delays")
        self.press_f6()
        self.assertIn("applied 1.00 to 1 delays", self.output())
        self.assertNotIn("Error", self.output())
        self.assertFalse(musicnote.is_running)

    def test_f6_while_running_pauses_after_the_current_batch_and_resumes_there(self):
        self.stop_after_clicks(1, lambda: musicnote.toggle_run(self.window))
        self.press_f6()
        self.assertEqual(len(self.clicks()), 4)
        self.assertEqual(self.build_progress(), (1, False))
        events.clear()
        musicnote._send_input_mouse = self.mouse
        self.press_f6()
        self.assertEqual(self.inputs(), [("click", CELLS[0]), ("click", (20, 500))])

    def test_cut_off_batch_needs_a_second_f6(self):
        self.stop_after_clicks(2, musicnote._on_f7)
        self.press_f6()
        events.clear()
        musicnote._send_input_mouse = self.mouse
        self.press_f6()
        self.assertEqual(events, [])
        self.assertIn("selection", self.output())
        self.press_f6()
        self.assertEqual(len(self.clicks()), 6)

    def test_finished_song_is_not_built_again_by_accident(self):
        self.press_f6()
        musicnote.job_var.set("build")
        events.clear()
        self.press_f6()
        self.assertEqual(events, [])
        self.assertIn("already built", self.output())

    def test_missing_points_block_the_start(self):
        musicnote.note_positions["C#7"] = []
        self.press_f6()
        self.assertEqual(events, [])
        self.assertIn("C#7", self.output())

    def test_f5_walks_through_the_missing_points(self):
        musicnote.clear_points()
        for position in [(100, 100), (400, 200), (10, 500), (20, 500)]:
            musicnote.capture_point(position, ROBLOX)
        self.assertEqual([musicnote.delay_grid[c] for c in musicnote.CORNERS], [(100, 100), (400, 200)])
        self.assertEqual(musicnote.note_positions["F#0"], [(10, 500)])
        self.assertEqual(musicnote.note_positions["C#7"], [(20, 500)])
        self.assertIsNone(musicnote.next_missing())

    def test_clicking_a_set_point_lets_f5_set_it_again(self):
        musicnote.set_target(("note", "F#0"))
        musicnote.capture_point((33, 44), ROBLOX)
        self.assertEqual(musicnote.note_positions["F#0"], [(33, 44)])
        self.assertIsNone(musicnote.target)

    # ---- saved like the painter ----
    def test_points_song_and_progress_come_back_after_a_restart(self):
        self.press_f6()
        musicnote.expected_fps_var.set(60)
        musicnote.skew_x_var.set(0.02)
        musicnote.save_all()
        with open(musicnote.STATE_PATH, encoding="utf-8") as handle:
            on_disk = handle.read()
        musicnote.clear_points()
        musicnote.expected_fps_var.set(30)
        musicnote.skew_x_var.set(0.0)
        musicnote.cols_var.set("")
        musicnote.chain = []
        with open(musicnote.STATE_PATH, "w", encoding="utf-8") as handle:
            handle.write(on_disk)  # the lines above saved their own values, as the app would
        musicnote.restore_state()
        musicnote.root.update()
        self.assertEqual(musicnote.delay_grid["bottom_right"], (400, 200))
        self.assertEqual(musicnote.note_positions["C#7"], [(20, 500)])
        self.assertEqual(musicnote.cols_var.get(), "3")
        self.assertEqual(musicnote.skew_x_var.get(), 0.02)
        self.assertEqual(musicnote.expected_fps_var.get(), 60)
        self.assertEqual(len(musicnote.chain), 3)
        self.assertIn("done", musicnote.build_progress_var.get())  # both batches already built
        musicnote.expected_fps_var.set(30)

    def test_a_changed_setting_is_saved_without_starting_or_closing(self):
        musicnote.wait_base_var.set(250)
        musicnote.open_tool_var.set(True)
        musicnote.flush_save()
        state, problem = checkpoint.load_state(musicnote.STATE_PATH)
        self.assertIsNone(problem)
        self.assertEqual(state["settings"]["base_ms"], 250)
        self.assertTrue(state["settings"]["open_tool"])
        musicnote.wait_base_var.set(100)

    def test_waits_are_typed_in_milliseconds_and_used_in_seconds(self):
        musicnote.wait_base_var.set(250)
        musicnote.delay_tool_wait_var.set(1500)
        musicnote.value_field_wait_var.set(400)
        settings = musicnote._start_settings()
        self.assertEqual((settings["base_s"], settings["tool6_open_s"], settings["value_wait_s"]),
                         (0.25, 1.5, 0.4))
        musicnote.wait_base_var.set(100)
        musicnote.delay_tool_wait_var.set(2000)
        musicnote.value_field_wait_var.set(600)

    def test_default_wait_after_a_note_is_short(self):
        self.assertEqual(musicnote.DEFAULT_BASE_WAIT_MS, 100)

    def test_moved_roblox_window_shifts_the_points(self):
        musicnote.saved["window_bounds"] = [0, 0, 800, 600]
        self.bounds = (10, 20, 810, 620)
        self.press_f6()
        self.assertEqual(self.clicks()[0], (160, 170))
        self.assertEqual(musicnote.note_positions["F#0"], [(20, 520)])

    def test_tool_gui_points_follow_the_window_without_capturing(self):
        musicnote.saved["window_bounds"] = [0, 0, 800, 600]
        self.bounds = (10, 20, 810, 620)
        musicnote.job_var.set("delays")
        self.press_f6()
        self.assertIn((FIELD[0] + 10, FIELD[1] + 20), self.clicks())

    def test_resized_roblox_window_blocks_the_start(self):
        musicnote.saved["window_bounds"] = [0, 0, 800, 600]
        self.bounds = (0, 0, 1024, 768)
        self.press_f6()
        self.assertEqual(events, [])
        self.assertIn("size", self.output())

    # ---- fixing a captured point ----
    def test_clicking_a_full_note_and_cancelling_loses_nothing(self):
        musicnote.set_target(("note", "F#0"))
        musicnote.set_target(("note", "F#0"))
        self.assertIsNone(musicnote.target)
        self.assertEqual(musicnote.note_positions["F#0"], [(10, 500)])

    def test_the_x_next_to_a_note_resets_only_that_note(self):
        musicnote.refresh_labels()
        self.assertEqual(str(musicnote.clear_buttons["F#0"].cget("state")), "normal")
        self.assertEqual(str(musicnote.clear_buttons["G1"].cget("state")), "disabled")
        musicnote.clear_buttons["F#0"].invoke()
        self.assertEqual(musicnote.note_positions["F#0"], [])
        self.assertEqual(musicnote.note_positions["C#7"], [(20, 500)])
        state, _ = checkpoint.load_state(musicnote.STATE_PATH)
        self.assertNotIn("F#0", state["notes"])
        self.assertEqual(str(musicnote.clear_buttons["F#0"].cget("state")), "disabled")

    # ---- moving a single red dot by hand ----
    def drag(self, start, end):
        musicnote._dot_press(types.SimpleNamespace(x_root=start[0], y_root=start[1]))
        musicnote._dot_release(types.SimpleNamespace(x_root=end[0], y_root=end[1]))

    def test_a_dragged_dot_moves_only_that_delay_and_stays_after_a_restart(self):
        self.drag((251, 151), (262, 140))
        moved = [CELLS[0], (262, 140), CELLS[2]]
        self.assertEqual([tuple(map(round, p)) for p in musicnote.tick_positions], moved)
        musicnote.clear_points()
        musicnote.restore_state()
        self.assertEqual([tuple(map(round, p)) for p in musicnote.tick_positions], moved)

    def test_the_grabbed_dot_is_green_until_it_is_put_down(self):
        musicnote.edit_dots_btn.invoke()
        fills = lambda: musicnote.points_overlay.canvas.fills
        musicnote._dot_press(types.SimpleNamespace(x_root=250, y_root=150))
        self.assertEqual((fills()["dot0"], fills()["dot1"]), ("red", "lime"))
        musicnote._dot_release(types.SimpleNamespace(x_root=262, y_root=140))
        self.assertEqual(fills()["dot1"], "red")

    def test_the_dot_size_is_the_players_also_while_moving_them(self):
        musicnote.edit_dots_btn.invoke()
        self.assertEqual(musicnote.points_overlay.canvas.radii["dot0"], 2)
        musicnote.dot_size_var.set(4)
        self.assertEqual(musicnote.points_overlay.canvas.radii["dot0"], 4)
        musicnote.save_all()
        self.assertEqual(checkpoint.load_state(musicnote.STATE_PATH)[0]["settings"]["dot_size"], 4)

    def test_dragging_away_from_every_dot_changes_nothing(self):
        self.drag((200, 180), (10, 10))
        self.assertEqual([tuple(map(round, p)) for p in musicnote.tick_positions], CELLS)

    def test_new_corners_or_grid_size_forget_the_moved_dots(self):
        for change in (lambda: (musicnote.set_target(("corner", "top_left")),
                                musicnote.capture_point((100, 100), (1, "Notepad"))),
                       lambda: musicnote.cols_var.set("3")):
            self.drag((250, 150), (262, 140))
            change()
            self.assertEqual([tuple(map(round, p)) for p in musicnote.tick_positions], CELLS)

    def test_damaged_moved_dots_do_not_cost_the_saved_points(self):
        musicnote.save_all()
        state, _ = checkpoint.load_state(musicnote.STATE_PATH)
        state["settings"]["moved_dots"] = {"1": "nonsense"}
        checkpoint.save_state(musicnote.STATE_PATH, state)
        musicnote.restore_state()
        self.assertEqual([tuple(map(round, p)) for p in musicnote.tick_positions], CELLS)

    def test_the_checkbox_shows_clickable_dots_and_a_run_makes_them_click_through_again(self):
        musicnote.edit_dots_btn.invoke()
        overlay = musicnote.points_overlay
        self.assertTrue(overlay.visible and overlay.clickable)
        self.press_f6()
        self.assertFalse(musicnote.edit_dots_var.get())
        self.assertFalse(overlay.clickable)

    # ---- what the player sees ----
    def test_f8_shows_cells_and_named_note_points(self):
        musicnote.note_positions["F#0"] = [(10, 500), (30, 500)]
        musicnote.toggle_overlay()
        overlay = musicnote.points_overlay
        self.assertTrue(overlay.visible)
        for name in ("F#0 #1", "F#0 #2", "C#7", "Top Left", "Bottom Right", "Delay time field", "Unbind block"):
            self.assertIn(name, overlay.texts())
        x, y, width, height = overlay.place
        self.assertTrue(x <= 10 and y <= 100 and x + width >= 400 and y + height >= 500)
        musicnote.toggle_overlay()
        self.assertFalse(overlay.visible)

    def test_status_over_the_game_follows_the_run(self):
        shown = []
        original = musicnote.set_status
        musicnote.set_status = lambda text, sticky=False: (shown.append(text), original(text, sticky))
        try:
            self.press_f6()
        finally:
            musicnote.set_status = original
        self.assertTrue(any(t.startswith("Make Song  1/2") and "F7 stop" in t for t in shown), shown)
        self.assertTrue(shown[-1].startswith("Build done"), shown)
        self.assertTrue(musicnote.status_overlay.visible)

    def test_status_stays_clear_of_captured_points(self):
        width, height = musicnote.get_screen_size()
        musicnote.note_positions["F#0"] = [(width - 50, 40)]  # top right is taken
        musicnote.set_status("hello")
        x, y, w, h = musicnote.status_overlay.place
        self.assertFalse(x <= width - 50 <= x + w and y <= 40 <= y + h, (x, y))

    def test_progress_is_readable(self):
        self.assertIn("2 steps", musicnote.build_progress_var.get())
        self.stop_after_clicks(1, lambda: musicnote.toggle_run(self.window))
        self.press_f6()
        self.assertIn("1/2 done", musicnote.build_progress_var.get())
        musicnote._send_input_mouse = self.mouse
        self.press_f6()
        self.assertIn("done", musicnote.build_progress_var.get())
        self.assertNotIn("1/2", musicnote.build_progress_var.get())

    def test_loading_a_song_gives_a_short_summary_with_the_table_on_demand(self):
        musicnote.load_nbs()
        text = self.output()
        self.assertIn("Delay blocks needed: 3", text)
        self.assertIn("F#0, C#7", text)
        self.assertIn("build ~", text)
        self.assertNotIn("Delay |", text)
        musicnote.show_table()
        self.assertIn("Delay | Tick", self.output())
        self.assertIn("\n    1 |", self.output())

    # ---- log ----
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

    # ---- what the player is told ----
    def test_a_note_point_says_which_block_of_how_many_and_what_is_left(self):
        musicnote.required_counts["F#0"] = 2
        musicnote.note_positions["F#0"] = []
        musicnote.capture_point((1, 2), ROBLOX)
        self.assertIn("Saved F#0 block 1 of 2", musicnote.status_text)
        self.assertIn("Next F5: F#0 block 2 of 2", musicnote.status_text)
        self.assertIn("1 left", musicnote.status_text)

    def test_reset_all_notes_asks_then_forgets_every_note_but_nothing_else(self):
        self.answer(False)
        musicnote.reset_notes_btn.invoke()
        self.assertEqual(musicnote.note_positions["F#0"], [(10, 500)])
        self.assertIn("note", self.questions[0])
        self.answer(True)
        musicnote.reset_notes_btn.invoke()
        self.assertEqual([p for ps in musicnote.note_positions.values() for p in ps], [])
        self.assertEqual(musicnote.delay_grid["top_left"], (100, 100))
        state, _ = checkpoint.load_state(musicnote.STATE_PATH)
        self.assertEqual(state["notes"], {})

    def test_picked_point_buttons_change_colour_and_never_the_relief(self):
        # Tk sets the relief itself while the button is pressed: changing it too looked like a double click
        musicnote.set_target(("corner", "top_left"))
        button = musicnote.corner_buttons["top_left"]
        self.assertEqual(str(button.cget("bg")), musicnote.TARGET_BG)
        self.assertEqual(str(button.cget("relief")), "raised")
        musicnote.set_target(("note", "F#0"))
        self.assertEqual(str(musicnote.note_buttons["F#0"].cget("relief")), "raised")
        self.assertNotEqual(str(button.cget("bg")), musicnote.TARGET_BG)

    # ---- Make Song and Set Delays from a delay number ----
    def test_make_song_from_a_delay_number_connects_only_later_delays(self):
        musicnote.make_from_var.set(2)
        self.assertIn("1 step", musicnote.build_progress_var.get())
        self.press_f6()
        c0, c1, c2 = CELLS
        self.assertEqual(self.inputs(), [("click", c1), ("down", "ctrl"), ("click", c2), ("up", "ctrl"),
                                         ("click", (10, 500))])

    def test_delay_number_outside_the_chain_stops_make_song_too(self):
        musicnote.make_from_var.set(9)
        self.press_f6()
        self.assertEqual(events, [])
        self.assertIn("1 to 3", musicnote.status_text)

    # ---- Set Delays from a delay number ----
    def pasted_values(self):
        pasted = []
        musicnote._tk_call_sync = lambda func: (func(), pasted.append(musicnote.root.clipboard_get()))
        return pasted

    def test_set_delays_from_a_delay_number_leaves_earlier_delays_alone(self):
        pasted = self.pasted_values()
        musicnote.delays_from_var.set("3")
        self.assertIn("delays 3-3", musicnote.delays_progress_var.get())
        musicnote.job_var.set("delays")
        self.press_f6()
        self.assertEqual(pasted, ["1.00"])
        self.assertEqual([p for p in self.clicks() if p != FIELD], [CELLS[2]])

    def test_paused_set_delays_continues_and_counts_delays(self):
        pasted = self.pasted_values()
        musicnote.job_var.set("delays")
        self.assertIn("3 delays", musicnote.delays_progress_var.get())
        self.stop_after_clicks(1, lambda: musicnote.toggle_run(self.window))
        self.press_f6()
        self.assertEqual(pasted, ["0.50"])
        self.assertIn("2/3 delays set", musicnote.delays_progress_var.get())
        musicnote._send_input_mouse = self.mouse
        self.press_f6()
        self.assertEqual(pasted, ["0.50", "1.00"])
        self.assertIn("done", musicnote.delays_progress_var.get())

    def test_delay_number_outside_the_chain_is_refused(self):
        musicnote.job_var.set("delays")
        musicnote.delays_from_var.set("4")
        self.press_f6()
        self.assertEqual(events, [])
        self.assertIn("1 to 3", musicnote.status_text)

    # ---- Paint Delays (tool 3, every delay time has its own colour) ----
    def palette(self):
        """Screen positions (window of 800 x 600 at (0, 0)) of the colours of the test song's delay times."""
        cells = timing.time_colours([value for value, _ in timing.paint_groups(musicnote.chain)], musicnote.colour_choice)
        return [tuple(round(v) for v in p) for p in timing.palette_points(800, 600, cells)]

    def test_paint_delays_picks_each_times_colour_then_clicks_the_delays_of_that_time(self):
        half, one = self.palette()  # the test song has 0.5 s, 0.5 s and 1.0 s delays: two times, two colours
        self.assertNotEqual(half, one)
        musicnote.paint_delays_thread(self.settings)
        self.assertEqual(self.inputs(), [("click", half), ("click", CELLS[0]), ("click", CELLS[1]),
                                         ("click", one), ("click", CELLS[2])])

    def test_the_colour_window_lists_every_delay_time_with_its_colour(self):
        musicnote.show_colours()
        self.addCleanup(musicnote.colour_window.destroy)
        lines = musicnote.colour_list.get("1.0", "end").strip().splitlines()
        self.assertEqual([line.split() for line in lines], [["0.50", "s", "2", "delays"], ["1.00", "s", "1", "delay"]])
        cells = timing.time_colours([50, 100])
        for line, (row, number) in enumerate(cells):
            self.assertIn(f"c{line}", musicnote.colour_list.tag_names(f"{line + 1}.0"))   # the swatch in front of it
            self.assertEqual(musicnote.colour_list.tag_cget(f"c{line}", "background"), timing.PALETTE_COLOURS[row][number])

    def test_the_colour_list_follows_a_new_song(self):
        musicnote.show_colours()
        self.addCleanup(musicnote.colour_window.destroy)
        self.load_repeating(False)   # 32 delays of 0.50 s
        lines = musicnote.colour_list.get("1.0", "end").strip().splitlines()
        self.assertEqual([line.split() for line in lines], [["0.50", "s", "32", "delays"]])

    def test_the_colour_window_without_a_song_says_so(self):
        musicnote.chain = []
        musicnote.show_colours()
        self.addCleanup(musicnote.colour_window.destroy)
        self.assertIn("Load a song", musicnote.colour_list.get("1.0", "end"))

    def test_a_colour_picked_in_the_window_is_used_by_paint_delays_and_shown_in_the_list(self):
        musicnote.show_colours()
        self.addCleanup(musicnote.colour_window.destroy)
        musicnote.select_colour_time(1)          # the 1.00 s row
        musicnote.pick_palette_cell(0, 0)        # the first cell of the palette's top row
        self.assertEqual(musicnote.colour_choice, {100: (0, 0)})
        self.assertEqual(musicnote.colour_list.tag_cget("c1", "background"), timing.PALETTE_COLOURS[0][0])
        half, one = self.palette()
        self.assertEqual(one, tuple(round(v) for v in timing.palette_points(800, 600, [(0, 0)])[0]))
        musicnote.paint_delays_thread(self.settings)
        self.assertEqual(self.clicks()[3], one)

    def test_picked_colours_are_saved_and_a_damaged_save_is_ignored(self):
        musicnote.set_time_colour(100, 0, 0)
        musicnote.save_all()
        musicnote.colour_choice.clear()
        musicnote.restore_state()
        self.assertEqual(musicnote.colour_choice, {100: (0, 0)})
        musicnote.saved["settings"]["paint_colours"] = [[20, 6, 10], [None, 5, 10]]   # the old table of limits
        musicnote.checkpoint.save_state(musicnote.STATE_PATH, musicnote.saved)
        musicnote.restore_state()
        self.assertEqual(musicnote.colour_choice, {})
        musicnote.saved["settings"]["paint_colours"] = {"100": [9, 9], "x": [0, 0], "50": [0, 99]}  # off the palette
        musicnote.checkpoint.save_state(musicnote.STATE_PATH, musicnote.saved)
        musicnote.restore_state()
        self.assertEqual(musicnote.colour_choice, {})

    def test_a_new_colour_makes_the_painting_pending_again_and_default_colours_take_it_back(self):
        musicnote.job_var.set("paint")
        self.press_f6()
        self.assertIn("done", musicnote.paint_progress_var.get())
        musicnote.set_time_colour(50, 0, 0)
        self.assertIn("3 delays", musicnote.paint_progress_var.get())
        musicnote.reset_time_colours()
        self.assertEqual(musicnote.colour_choice, {})

    def test_colours_cannot_be_changed_during_a_run(self):
        musicnote.is_running = True
        self.assertFalse(musicnote.set_time_colour(50, 0, 0))
        self.assertEqual(musicnote.colour_choice, {})
    def test_the_colour_window_belongs_to_the_macro_window_so_it_stays_above_it(self):
        musicnote.always_on_top_var.set(True)
        musicnote.set_always_on_top()  # a topmost macro window hides every ordinary window opened after it
        musicnote.show_colours()
        self.addCleanup(musicnote.colour_window.destroy)
        self.assertEqual(str(musicnote.colour_window.transient()), str(musicnote.root))
        musicnote.show_colours()  # a second click brings the same window forward, it does not open another
        self.assertEqual(len([w for w in musicnote.root.winfo_children() if w.winfo_class() == "Toplevel"
                              and w.title() == "Delay colours"]), 1)
    def test_the_start_at_fields_and_the_advanced_box_show_only_with_advanced(self):
        advanced = [musicnote.advanced_frame, *musicnote.start_at_boxes]
        musicnote.advanced_var.set(False)
        musicnote.show_advanced()
        self.assertEqual([w.winfo_manager() for w in advanced], [""] * 3)
        musicnote.advanced_var.set(True)
        musicnote.show_advanced()
        self.assertEqual([w.winfo_manager() for w in advanced], ["grid"] * 3)

    def window_size(self):
        musicnote.root.update()
        return musicnote.root.winfo_width(), musicnote.root.winfo_height()

    def show_window(self):
        """A hidden window has no size of its own: show it unseen, without taking the focus (deiconify would)."""
        self.addCleanup(musicnote.root.withdraw)
        self.addCleanup(musicnote.root.attributes, "-alpha", 1.0)
        musicnote.root.attributes("-alpha", 0.0)
        musicnote.root.state("normal")

    def resize_by_hand(self, width, height):
        self.addCleanup(musicnote.root.geometry, "")
        musicnote.root.geometry(f"{width}x{height}+0+0")
        self.assertEqual(self.window_size(), (width, height))

    def set_advanced(self, shown):
        musicnote.advanced_var.set(shown)
        musicnote.show_advanced()

    def test_a_window_the_player_resized_still_grows_for_the_advanced_box_and_shrinks_back(self):
        self.addCleanup(self.set_advanced, False)
        self.set_advanced(False)
        self.show_window()
        musicnote.root.geometry("")
        width, height = self.window_size()
        self.resize_by_hand(width + 50, height + 30)
        self.set_advanced(True)
        grown = self.window_size()
        self.assertEqual(grown, (width + 50, height + 30 + musicnote.advanced_frame.winfo_reqheight() + 6))
        self.set_advanced(False)
        self.assertEqual(self.window_size(), (width + 50, height + 30))

    def test_a_window_the_player_resized_grows_for_the_songs_game_items(self):
        self.set_advanced(False)
        musicnote.compute_required_counts()   # the plain song of setUp: no items left from another test
        self.show_window()
        musicnote.root.geometry("")
        width, height = self.window_size()
        self.resize_by_hand(width + 50, height)
        self.studio_song()
        self.assertGreater(self.window_size()[1], height)
        self.assertGreaterEqual(musicnote.root.winfo_height(), musicnote.root.winfo_reqheight())
        musicnote.notes_only_var.set(True)
        musicnote.load_song(musicnote.saved["song_path"])   # no items: their place in the window goes too
        self.assertEqual(self.window_size(), (width + 50, height))

    def test_in_a_window_too_low_for_everything_only_the_log_gets_smaller(self):
        self.addCleanup(self.set_advanced, False)
        self.set_advanced(True)
        self.show_window()
        musicnote.root.geometry("")
        width, height = self.window_size()
        self.resize_by_hand(width, height - 80)
        self.assertEqual(musicnote.advanced_frame.winfo_height(), musicnote.advanced_frame.winfo_reqheight())

    def test_paint_delays_with_open_tool_equips_tool_3_and_puts_it_away(self):
        self.settings["open_tool"] = True
        musicnote.paint_delays_thread(self.settings)
        self.assertEqual(self.inputs()[0], ("key", "3"))
        self.assertEqual(self.inputs()[-1], ("key", "3"))

    def test_paint_delays_says_which_colour_means_which_time(self):
        musicnote.paint_delays_thread(self.settings)
        self.assertIn("colour 1: 0.50 s, 2 delays", self.output())
        self.assertIn("colour 2: 1.00 s, 1 delays", self.output())

    def test_paint_button_selects_the_job_and_f6_starts_it(self):
        musicnote.job_var.set("")
        musicnote.paint_btn.invoke()
        musicnote.root.update()
        self.assertEqual(events, [])
        self.assertEqual(str(musicnote.paint_btn.cget("bg")), SELECTED_BG)
        self.assertIn("Paint Delays selected", self.output())
        self.assertIn("click Less", self.output())  # the colour wheel instead of the palette would paint wrong colours
        self.assertIn("3 delays", musicnote.paint_progress_var.get())
        self.press_f6()
        self.assertEqual(len(self.clicks()), 5)
        self.assertIn("done", musicnote.paint_progress_var.get())

    def test_paused_paint_delays_continues_with_the_next_colour(self):
        half, one = self.palette()
        musicnote.job_var.set("paint")
        self.stop_after_clicks(1, lambda: musicnote.toggle_run(self.window))
        self.press_f6()
        self.assertEqual(self.clicks(), [half, CELLS[0], CELLS[1]])  # the colour group in progress is finished
        self.assertIn("2/3 delays painted", musicnote.paint_progress_var.get())
        musicnote._send_input_mouse = self.mouse
        events.clear()
        self.press_f6()
        self.assertEqual(self.clicks(), [one, CELLS[2]])

    # ---- Fix one delay ----
    def fix(self, number):
        musicnote.job_var.set("build")
        self.press_f6()
        events.clear()
        self.output()
        musicnote.output_text.delete("1.0", "end")
        musicnote.fix_delay_var.set(str(number))
        musicnote.fix_btn.invoke()
        self.assertEqual(events, [])  # only selected: F6 starts it
        self.press_f6()

    def test_fix_unbinds_the_delay_and_connects_chain_and_notes_again(self):
        self.fix(2)
        c0, c1, c2 = CELLS
        self.assertEqual(self.clicks(), [c1, UNBIND, c0, c1, c1, c2, c1, (10, 500)])
        self.assertEqual(musicnote.job_var.get(), "")
        self.assertIn("F#0", self.output())

    def test_fix_of_the_first_delay_reminds_about_the_start_button(self):
        self.fix(1)
        c0, c1, _ = CELLS
        self.assertEqual(self.clicks(), [c0, UNBIND, c0, c1, c0, (10, 500), c0, (20, 500)])
        self.assertIn("start button", self.output())

    def test_fix_takes_a_list_of_delays_and_ranges_and_selects_them_all_at_once(self):
        self.fix("2-3, 1")
        c0, c1, c2 = CELLS
        self.assertEqual(self.clicks(), [c0, c1, c2, UNBIND, c0, c1, c1, c2, c0, c1, c2, (10, 500), c0, (20, 500)])
        self.assertEqual(self.play_in_game([(0, 1), (1, 2)]), ({(0, 1), (1, 2)}, self.planned_notes()))
        self.assertIn("Delay 1-3 fixed", self.output())
        self.assertIn("start button", self.output())
        self.assertEqual(musicnote.job_var.get(), "")

    def test_fix_reads_the_list_as_players_type_it_and_as_the_log_writes_it(self):
        for text, numbers in (("2", [2]), ("1-3", [1, 2, 3]), ("3,1", [3, 1]), (" 1 - 2 , 3, ", [1, 2, 3]),
                              ("1 and 2-3", [1, 2, 3]), ("2,1-3,2", [2, 1, 3])):
            self.assertEqual(musicnote._delay_numbers(text), numbers, text)

    def test_fix_refuses_a_list_with_a_mistake_or_a_delay_the_song_does_not_have(self):
        for text in ("", "x", "0", "4", "1-4", "3-1", "1-", "-2", "1,x", "1-999999999999", "1.5"):
            musicnote.job_var.set("")
            musicnote.fix_delay_var.set(text)
            musicnote.fix_btn.invoke()
            self.assertEqual(musicnote.job_var.get(), "", text)
            self.assertIn("from 1 to 3", self.output(), text)
            musicnote.output_text.delete("1.0", "end")

    def test_fix_of_a_list_paused_or_cut_off_starts_the_whole_list_over(self):
        for stop, said in ((lambda: musicnote.toggle_run(self.window), "Paused"), (musicnote.stop_event.set, "press 4 twice")):
            musicnote._send_input_mouse = self.mouse
            musicnote.saved["progress"].clear()
            musicnote.job_var.set("build")
            self.press_f6()
            events.clear()
            musicnote.output_text.delete("1.0", "end")
            musicnote.fix_delay_var.set("1-3")
            musicnote.fix_btn.invoke()
            self.stop_after_clicks(5, stop)   # all 3 are unbound, the first link is half done
            self.press_f6()
            self.assertIn(said, self.output())
            self.assertEqual((musicnote.fix_delay_var.get(), musicnote.job_var.get()), ("1-3", "fix"))
            links, _ = self.play_in_game([(0, 1), (1, 2)], cleared=True)
            musicnote._send_input_mouse = self.mouse
            events.clear()
            self.press_f6()
            self.assertEqual(self.play_in_game(links), ({(0, 1), (1, 2)}, self.planned_notes()))

    def test_f8_on_a_grid_too_small_for_the_song_shows_its_dots_and_says_what_is_missing(self):
        musicnote.cols_var.set("2")
        musicnote.rows_var.set("1")   # the song has 3 delays
        musicnote.toggle_overlay()
        dots = [tag for tag in musicnote.points_overlay.canvas.fills if tag.startswith("dot")]
        self.assertEqual(dots, ["dot0", "dot1"])
        self.assertIsNone(musicnote.tick_positions)   # still nothing to build on
        self.assertTrue(musicnote.status_overlay.visible)
        for said in (" ".join(musicnote.status_overlay.texts()), self.output()):
            self.assertIn("2 x 1 = 2 places, the song needs 3 delays (2 rows of 2)", said)

    def test_f8_on_a_grid_that_fits_says_nothing(self):
        musicnote.toggle_overlay()
        self.assertFalse(musicnote.status_overlay.visible)

    # ---- Clear Song: Unbind block on every note ----
    def test_clear_song_clicks_every_used_note_then_unbind_block(self):
        musicnote.clear_btn.invoke()
        self.assertEqual(events, [])  # only selected: F6 starts it
        self.assertEqual(str(musicnote.clear_btn.cget("bg")), SELECTED_BG)
        self.press_f6()
        self.assertEqual(self.clicks(), [(10, 500), UNBIND, (20, 500), UNBIND])
        self.assertEqual(musicnote.job_var.get(), "")
        self.assertIn("Song cleared", self.output())

    def test_clear_song_waits_like_make_song_for_the_connections_it_removes(self):
        self.settings.update(base_s=1.0, per_delay_ms=100.0, per_100_conn_ms=1000.0, value_wait_s=0.0)
        waits = []
        musicnote.guard.wait = lambda s: waits.append(s) if s >= 1.0 else None
        musicnote.clear_song_thread(self.settings)
        # F#0 has 3 connections, C#7 has 1; 4 are in the build before the first Unbind, 1 before the second
        self.assertAlmostEqual(waits[0], 1.0 + 3 * 0.1 + 4 * 0.01)
        self.assertAlmostEqual(waits[1], 1.0 + 1 * 0.1 + 1 * 0.01)

    def test_after_clear_song_make_song_starts_from_nothing_without_asking(self):
        self.press_f6()  # the song is built
        self.assertEqual(self.build_progress(), (2, False))
        events.clear()
        musicnote.clear_btn.invoke()
        self.press_f6()
        self.assertIsNone(self.build_progress())

    def test_clear_song_cut_off_keeps_the_build_progress_and_says_what_to_do(self):
        self.press_f6()
        events.clear()
        musicnote._send_input_mouse = self.mouse
        musicnote.clear_btn.invoke()
        self.stop_after_clicks(1, musicnote.stop_event.set)
        self.press_f6()
        self.assertIn("press 4 twice", self.output())
        self.assertEqual(self.build_progress(), (2, False))

    def test_clear_song_paused_between_notes_can_simply_be_started_again(self):
        musicnote.clear_btn.invoke()
        self.stop_after_clicks(2, lambda: musicnote.toggle_run(self.window))
        self.press_f6()
        self.assertEqual(self.clicks(), [(10, 500), UNBIND])
        self.assertIn("safe to repeat", self.output())

    def test_clear_song_says_which_note_capture_is_missing(self):
        musicnote.note_positions["C#7"] = []
        musicnote.clear_btn.invoke()
        self.assertEqual(musicnote.job_var.get(), "")
        self.assertIn("C#7", musicnote.status_text)

    # ---- repeated fragments (option) ----
    def repeating_song(self):
        """32 ticks at 2 t/s: a 10-tick phrase (5 s) twice, 10 other ticks between (the second play starts 10 s later)."""
        phrase = [33, 40, 33, 33, 40, 40, 33, 40, 40, 33]
        other = [40, 40, 40, 33, 33, 33, 40, 33, 40, 40]
        song = pynbs.new_file(tempo=2.0)
        song.notes = [pynbs.Note(tick=t, layer=0, instrument=0, key=k)
                      for t, k in enumerate([33] + phrase + other + phrase + [33])]
        path = os.path.join(tempfile.mkdtemp(), "r.nbs")
        song.save(path)
        return path

    def load_repeating(self, folded):
        musicnote.repeat_var.set(folded)
        musicnote.load_song(self.repeating_song())

    def test_repeats_are_off_until_ticked(self):
        self.load_repeating(False)
        self.assertEqual(len(musicnote.chain), 32)
        self.assertNotIn("Repeats", self.output())

    def test_with_repeats_the_phrase_is_built_once_and_the_player_is_told_which_links_differ(self):
        self.load_repeating(True)
        text = self.output()
        self.assertEqual(len(musicnote.chain), 24)
        self.assertIn("Delay blocks needed: 24", text)
        self.assertIn("connections: 22\n", text)  # 32 notes, the second play's 10 are not connected again
        self.assertIn("Repeats: 8 delays saved (32 -> 24)", text)
        for line in ("delay 1 -> 2 and 15-24", "delay 12 -> 13 and 15-24", "delay 14-24 -> nothing"):
            self.assertIn(line, text)
        self.assertNotIn("delay 2 ->", text)

    def test_ticking_repeats_plans_the_loaded_song_again_and_unticking_brings_it_back(self):
        self.load_repeating(False)
        musicnote.repeat_btn.invoke()
        self.assertEqual(len(musicnote.chain), 24)
        musicnote.repeat_btn.invoke()
        self.assertEqual(len(musicnote.chain), 32)

    def test_repeats_cannot_be_ticked_during_a_run(self):
        self.load_repeating(False)
        musicnote.is_running = True
        musicnote.repeat_btn.invoke()
        musicnote.chain_btns["exact"].invoke()
        self.assertEqual((musicnote.chain_var.get(), musicnote.repeat_var.get(), len(musicnote.chain)), ("normal", False, 32))
        self.assertIn("Can't", self.output())

    def play_in_game(self, links, cleared=False):
        """What the recorded clicks do to a grid with these delay -> delay links, as the game does it: click a delay, then
        another block = connect them, or DISCONNECT them if they were; Ctrl adds delays; Unbind block empties the selected
        delays. cleared: the player clears a selection left at the end (4 twice)."""
        links, notes, selected, ctrl = set(links), set(), [], False
        cells = {tuple(round(v) for v in p): i for i, p in enumerate(musicnote.tick_positions)}
        blocks = {p: (name, i) for name, points in musicnote.note_positions.items() for i, p in enumerate(points)}
        for kind, what in self.inputs():
            if kind != "click":
                ctrl = {"down": True, "up": False}.get(kind, ctrl)
            elif what == UNBIND:
                links = {pair for pair in links if not set(pair) & set(selected)}
                notes = {pair for pair in notes if pair[0] not in selected}
                selected = []
            elif what in cells and (ctrl or not selected):
                selected.append(cells[what])
            else:
                target = links if what in cells else notes
                for cell in selected:
                    target ^= {(cell, cells.get(what, blocks.get(what)))}
                selected = []
        self.assertTrue(cleared or not selected)
        return links, notes

    def planned_notes(self):
        return {(cell, (b.note, b.slot)) for b in timing.plan_batches(musicnote.chain, musicnote.notes_by_tick)
                for cell in b.cells}

    def check_make_song(self):
        """The player chained all delays left to right (or left the repeated part loose): Make Song does the rest."""
        musicnote.update_mapping()
        count = len(musicnote.chain)
        for laid in ([(i, i + 1) for i in range(count - 1)], []):
            laid = laid or [(a, b) for a, b in timing.chain_edges(musicnote.chain) if b == a + 1]
            musicnote.saved["progress"].clear()
            events.clear()
            musicnote.play_song_thread(self.settings)
            links, notes = self.play_in_game(laid)
            self.assertEqual(links, set(timing.chain_edges(musicnote.chain)))
            self.assertEqual(notes, self.planned_notes())

    def test_make_song_links_the_repeats_itself_on_a_chain_laid_left_to_right(self):
        self.load_repeating(True)
        self.assertIn("Make Song links them for you", self.output())
        self.assertIn("pause while the repeated part plays", self.output())
        self.check_make_song()
        self.assertNotIn("run Fix", self.output())
        self.assertEqual(self.clicks().count(UNBIND), 1)   # all of them at once

    def test_make_song_links_notes_001_s_apart_itself(self):
        self.studio_song()
        for i, name in enumerate(n for n, need in musicnote.required_counts.items() if need):
            musicnote.note_positions[name] = [(10 + 10 * i, 500)]
        self.check_make_song()

    def test_make_song_on_a_straight_song_starts_with_the_notes(self):
        self.press_f6()
        self.assertNotIn(UNBIND, self.clicks())

    def test_make_song_stopped_while_linking_starts_the_links_over(self):
        self.load_repeating(True)
        musicnote.update_mapping()
        chained = [(i, i + 1) for i in range(len(musicnote.chain) - 1)]
        self.stop_after_clicks(16, musicnote.stop_event.set)   # two delays selected, not linked yet
        musicnote.job_var.set("build")
        self.press_f6()
        self.assertIn("press 4 twice", self.output())
        links, _ = self.play_in_game(chained, cleared=True)
        musicnote._send_input_mouse = self.mouse
        events.clear()
        musicnote.job_var.set("build")
        self.press_f6()
        links, notes = self.play_in_game(links)
        self.assertEqual((links, notes), (set(timing.chain_edges(musicnote.chain)), self.planned_notes()))

    def test_fix_of_a_delay_that_starts_the_phrase_connects_every_link_the_plan_has(self):
        self.load_repeating(True)
        self.fix(12)   # the last of the 10 other notes: starts the pause and all 10 delays of the phrase
        cells = [tuple(round(v) for v in point) for point in musicnote.tick_positions]
        self.assertEqual(self.clicks(), [cells[11], UNBIND, cells[10], cells[11], cells[11], cells[12]]
                         + [cells[j] for k in range(14, 24) for j in (11, k)] + [cells[11], (20, 500)])
        world = [pair for pair in timing.chain_edges(musicnote.chain)]
        self.assertEqual(self.play_in_game(world)[0], set(world))

    def test_fix_of_the_end_of_the_main_line_connects_nothing_after_it(self):
        self.load_repeating(True)
        self.fix(14)
        cells = [tuple(round(v) for v in point) for point in musicnote.tick_positions]
        self.assertEqual(self.clicks(), [cells[13], UNBIND, cells[12], cells[13], cells[13], (10, 500)])

    # ---- songs saved by the BABFT Note Studio: branches, game sounds, a jet ----
    def studio_song(self):
        """100 t/s (tick t plays at (t + 1) / 100 s): notes at 0.50, 0.55 and 0.56 s (the last two 0.01 s apart), a
        wooden door on two key rows at 1.00 s and a jet that sounds for 1 s from 3.00 s (its length in the fine pitch)."""
        song = pynbs.new_file(tempo=100.0)
        song.instruments = [pynbs.Instrument(16, "door wooden", ""), pynbs.Instrument(17, "random jetsound", "")]
        song.notes = [pynbs.Note(49, 0, 0, 45), pynbs.Note(54, 0, 0, 46), pynbs.Note(55, 0, 0, 47),
                      pynbs.Note(99, 0, 16, 45), pynbs.Note(99, 1, 16, 46), pynbs.Note(299, 0, 17, 45, pitch=100)]
        path = os.path.join(tempfile.mkdtemp(), "studio.nbs")
        song.save(path)
        musicnote.chain_var.set("exact")
        musicnote.notes_only_var.set(False)   # game sounds are switched off for the player, the code for them stays
        musicnote.load_song(path)
        musicnote.update_mapping()

    def test_a_studio_song_plays_every_note_at_its_time_and_the_log_says_what_to_link_and_switch(self):
        self.studio_song()
        self.assertEqual(timing.cell_times(musicnote.chain), [0.5, 0.55, 0.56, 1.0, 2.0, 3.0])
        text = self.output()
        for line in ("delay 1 -> 2-3", "delay 2 -> nothing", "normal mode (not Legacy): delay 6",
                     "Game items (3): door wooden F#12, door wooden G13, random jetsound F#12"):
            self.assertIn(line, text)

    def test_game_items_get_points_like_the_notes_and_make_song_connects_them(self):
        self.studio_song()
        items = ["door wooden F#12", "door wooden G13", "random jetsound F#12"]
        self.assertEqual([musicnote.required_counts[name] for name in items], [1, 1, 1])
        self.assertEqual([musicnote.note_buttons[name].cget("text") for name in items],
                         [f"{name}: 0/1" for name in items])
        musicnote.clear_points()
        points = [(100, 100), (400, 200), (10, 500), (20, 500), (30, 500), (40, 500), (50, 500), (60, 500)]
        for position in points:
            musicnote.capture_point(position, ROBLOX)
        self.assertIsNone(musicnote.next_missing())
        self.assertEqual([musicnote.note_positions[name] for name in items], [[(40, 500)], [(50, 500)], [(60, 500)]])
        musicnote.play_song_thread(self.settings)
        cells = [tuple(round(v) for v in point) for point in musicnote.tick_positions]
        clicks = self.clicks()
        for cell, item in ((3, (40, 500)), (3, (50, 500)), (5, (60, 500))):
            self.assertEqual(clicks[clicks.index(item) - 1], cells[cell])

    def test_game_sounds_are_always_left_out_for_now(self):
        self.studio_song()
        path = musicnote.saved["song_path"]
        state = checkpoint.default_state()
        state.update(song_path=path)
        state["settings"].update(notes_only=False, chain="exact")   # saved by a test version
        checkpoint.save_state(musicnote.STATE_PATH, state)
        musicnote.notes_only_var.set(True)   # as at every start
        musicnote.restore_state()
        musicnote.notes_only_btn.invoke()
        self.assertTrue(musicnote.notes_only_var.get())
        self.assertEqual(str(musicnote.notes_only_btn.cget("state")), "disabled")
        self.assertEqual(timing.cell_times(musicnote.chain), [0.5, 0.55, 0.56])   # no door, no jet, no delays for them
        self.assertEqual([n for n in musicnote.note_buttons if n not in musicnote.NOTE_NAMES], [])
        self.assertIn("Notes only: 3 game sound(s) left out", self.output())
        for not_said in ("Game items", "normal mode"):
            self.assertNotIn(not_said, self.output())

    def test_the_normal_chain_is_one_line_left_to_right_whatever_the_song_has(self):
        self.studio_song()   # notes 0.01 s apart and a jet: both branch
        musicnote.chain_btns["normal"].invoke()
        self.assertEqual(timing.cell_times(musicnote.chain), [0.5, 0.55, 0.6, 1.0])
        self.assertEqual({c.to for c in musicnote.chain}, {None})
        for said in ("Chain: Normal, one line left to right", "1 note(s) play up to 0.04 s late", 'pick "0.01 s notes"',
                     "1 jet(s) left out"):
            self.assertIn(said, self.output())
        for not_said in ("Make Song links them", "normal mode", "empty"):
            self.assertNotIn(not_said, self.output())
        for i, name in enumerate(n for n, need in musicnote.required_counts.items() if need):
            musicnote.note_positions[name] = [(10 + 10 * i, 500)]
        self.check_make_song()
        self.assertNotIn(UNBIND, self.clicks())
        musicnote.chain_btns["exact"].invoke()
        self.assertEqual(len(musicnote.chain), 6)
        self.assertIn("Chain: 0.01 s notes, every note at its exact time", self.output())
        for not_said in ("late", "Normal"):
            self.assertNotIn(not_said, self.output())

    def test_the_log_says_which_chain_is_picked_and_when_it_is_the_same_as_normal(self):
        self.load_repeating(False)
        normal = musicnote.chain
        self.assertIn("Chain: Normal, one line left to right, every note on time", self.output())
        musicnote.chain_btns["exact"].invoke()
        self.assertEqual(musicnote.chain, normal)
        self.assertIn("Chain: 0.01 s notes, but this song has none: the same as Normal", self.output())
        musicnote.load_song(self.save_notes((49, 45), (99, 46)))
        musicnote.repeat_btn.invoke()
        self.assertIn("Repeats: nothing repeats enough in this song to save delays", self.output())
        musicnote.load_song(self.repeating_song())
        self.assertIn("Repeats: 8 delays saved (32 -> 24)", self.output())

    def test_repeats_is_a_tick_of_its_own_for_both_chains(self):
        phrase = [(0, 40), (1, 41), (13, 42), (25, 43), (37, 44), (49, 45), (61, 46), (73, 47), (85, 48), (97, 49), (109, 50), (121, 51)]
        path = self.save_notes(*[(start + at, key) for start in (30, 1030, 2030) for at, key in phrase], (3030, 40))
        musicnote.load_song(path)
        for mode, second in (("normal", 0.05), ("exact", 0.01)):
            musicnote.repeat_var.set(False)
            musicnote.chain_btns[mode].invoke()
            times, plain = self.heard(), len(musicnote.chain)
            self.assertAlmostEqual(times[1][0] - times[0][0], second)
            musicnote.repeat_btn.invoke()
            self.assertEqual(musicnote.chain_var.get(), mode)
            self.assertLess(len(musicnote.chain), plain)
            self.assertEqual(self.heard(), times)
            for i, name in enumerate(n for n, need in musicnote.required_counts.items() if need):
                musicnote.note_positions[name] = [(10 + 10 * i, 500)]
            musicnote.cols_var.set("9")
            self.check_make_song()

    def heard(self):
        """[(second, keys)] of every play, following the links from delay 1."""
        out, todo, plays = {}, [(0, musicnote.chain[0].value_cs)], []
        for a, b in timing.chain_edges(musicnote.chain):
            out.setdefault(a, []).append(b)
        while todo:
            i, at = todo.pop()
            if musicnote.chain[i].tick is not None:
                plays.append((at / 100, musicnote.notes_by_tick[musicnote.chain[i].tick]))
            todo += [(j, at + musicnote.chain[j].value_cs) for j in out.get(i, ())]
        return sorted(plays)

    # ---- another chain option on a song that is built already ----
    def build(self, links):
        """Make Song on a grid with these links: the links it leaves."""
        musicnote.update_mapping()
        events.clear()
        musicnote.play_song_thread(self.settings)
        links, notes = self.play_in_game(links)
        used = {pair for pair in links if max(pair) < len(musicnote.chain)}   # spare delays may stand after the song
        self.assertEqual((used, notes), (set(timing.chain_edges(musicnote.chain)), self.planned_notes()))
        musicnote.root.update()   # the progress label
        return links

    def test_a_built_normal_chain_is_not_taken_for_a_built_exact_one(self):
        musicnote.load_song(self.save_notes((49, 40), (99, 41), (100, 42), (149, 43)))   # the same steps, other links
        for i, name in enumerate(n for n, need in musicnote.required_counts.items() if need):
            musicnote.note_positions[name] = [(10 + 10 * i, 500)]
        self.build([(0, 1), (1, 2), (2, 3)])
        self.assertIn("done", musicnote.build_progress_var.get())
        steps = timing.plan_batches(musicnote.chain, musicnote.notes_by_tick)
        musicnote.chain_btns["exact"].invoke()
        self.assertEqual(timing.plan_batches(musicnote.chain, musicnote.notes_by_tick), steps)
        self.assertNotIn("done", musicnote.build_progress_var.get())
        musicnote.chain_btns["normal"].invoke()
        self.assertIn("done", musicnote.build_progress_var.get())

    def test_another_option_after_clear_song_also_removes_the_links_of_the_old_one(self):
        self.load_repeating(True)
        links = self.build([(i, i + 1) for i in range(31)])   # 32 delays stand there, 24 are used
        musicnote.clear_song_thread(self.settings)
        musicnote.repeat_btn.invoke()
        links = self.build(links)
        self.assertEqual(links, {(i, i + 1) for i in range(31)})
        musicnote.clear_song_thread(self.settings)
        self.build(links)
        self.assertNotIn(UNBIND, self.clicks())   # nothing is left to undo

    def test_a_shorter_song_after_clear_song_starts_no_delay_past_its_end(self):
        self.load_repeating(True)
        links = self.build([(i, i + 1) for i in range(31)])   # the repeated part stands on delays 15-24
        musicnote.clear_song_thread(self.settings)
        musicnote.load_song(self.save_notes(*[(50 * i - 1, 40) for i in range(1, 14)]))
        links = self.build(links)
        self.assertLessEqual({(a, b) for a, b in links if a < 13 <= b}, {(12, 13)})

    def test_linking_cut_off_remembers_old_and_new_links(self):
        self.load_repeating(True)
        self.build([(i, i + 1) for i in range(31)])
        odd = set(musicnote.saved["linked"])
        self.assertLessEqual(set(timing.odd_delays(musicnote.chain)), odd)
        musicnote.clear_song_thread(self.settings)
        musicnote.repeat_btn.invoke()
        musicnote.update_mapping()
        events.clear()
        self.stop_after_clicks(5, musicnote._on_f7)
        with self.assertRaises(musicnote.Interrupted):
            musicnote.play_song_thread(self.settings)
        self.assertEqual(set(checkpoint.load_state(musicnote.STATE_PATH)[0]["linked"]), odd)

    def test_make_song_asks_for_a_clean_grid_when_something_else_was_built_before(self):
        self.load_repeating(False)
        for i, name in enumerate(n for n, need in musicnote.required_counts.items() if need):
            musicnote.note_positions[name] = [(10 + 10 * i, 500)]
        self.build([(i, i + 1) for i in range(31)])
        musicnote.repeat_btn.invoke()
        self.answer(False)
        musicnote.make_song_btn.invoke()
        self.assertIn("Clear Song", self.questions[0])
        self.assertEqual(musicnote.job_var.get(), "")
        self.answer(True)
        musicnote.make_song_btn.invoke()
        self.assertEqual((len(self.questions), musicnote.job_var.get()), (1, "build"))
        musicnote.make_song_btn.invoke()
        self.assertEqual(len(self.questions), 1)   # answered once

    def save_notes(self, *notes):
        song = pynbs.new_file(tempo=100.0)
        song.notes = [pynbs.Note(tick, 0, 0, key) for tick, key in notes]
        path = os.path.join(tempfile.mkdtemp(), "notes.nbs")
        song.save(path)
        return path

    def test_the_picked_chain_is_saved_and_repeats_of_an_older_version_stay_on(self):
        self.assertIn("chain", musicnote._saved_vars())
        self.assertIn("repeat", musicnote._saved_vars())
        for saved_settings, expected in (({}, ("normal", False)), ({"repeat": True}, ("normal", True)),
                                         ({"repeat": True, "chain": "exact"}, ("exact", True)), ({"chain": "?"}, ("normal", False)),
                                         ({"repeat": False, "chain": "repeats"}, ("exact", True))):   # one choice of three
            musicnote.chain_var.set("normal")
            musicnote.repeat_var.set(False)
            state = checkpoint.default_state()
            state["settings"].update(saved_settings)
            checkpoint.save_state(musicnote.STATE_PATH, state)
            musicnote.restore_state()
            self.assertEqual((musicnote.chain_var.get(), musicnote.repeat_var.get()), expected, saved_settings)

    def test_the_log_gives_only_the_reasons_this_song_has_empty_delays_for(self):
        musicnote.chain_var.set("exact")
        musicnote.notes_only_var.set(False)

        def load(*notes):   # (tick at 100 t/s, instrument: 0 = note block, 16 = jet)
            song = pynbs.new_file(tempo=100.0)
            song.instruments = [pynbs.Instrument(16, "random jetsound", "")]
            song.notes = [pynbs.Note(tick, 0, instrument, 45, pitch=100) for tick, instrument in notes]
            path = os.path.join(tempfile.mkdtemp(), "empty.nbs")
            song.save(path)
            musicnote.load_song(path)
            return next(line for line in self.output().splitlines() if line.startswith("Delay blocks needed"))
        self.assertNotIn("empty", load((49, 0), (99, 0)))
        self.assertIn("(1 empty: long gap)", load((49, 0), (1549, 0)))
        self.assertIn("(1 empty: start)", load((49, 0), (50, 0)))
        self.assertIn("(1 empty: jet)", load((49, 0), (299, 16)))
        self.assertIn("(3 empty: start, long gap, jet)", load((49, 0), (50, 0), (1549, 0), (1849, 16)))
        self.load_repeating(True)
        self.assertIn("(2 empty: repeats)", self.output())



    def test_item_points_come_back_after_a_restart(self):
        self.studio_song()
        musicnote.note_positions["door wooden G13"] = [(50, 500)]
        musicnote.save_all()
        musicnote.clear_points()
        musicnote.restore_state()
        self.assertEqual(musicnote.note_positions["door wooden G13"], [(50, 500)])

    def test_fix_on_a_song_not_built_here_asks_first(self):
        musicnote.fix_delay_var.set("2")
        self.answer(False)
        musicnote.fix_btn.invoke()
        self.assertEqual(musicnote.job_var.get(), "")
        self.assertIn("fully built", self.questions[0])
        self.answer(True)
        musicnote.fix_btn.invoke()
        self.assertEqual(musicnote.job_var.get(), "fix")


if __name__ == "__main__":
    unittest.main()
