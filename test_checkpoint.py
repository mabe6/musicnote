import os
import tempfile
import unittest

import checkpoint


class CheckpointTest(unittest.TestCase):
    def setUp(self):
        self.folder = os.path.join(tempfile.mkdtemp(), "data")
        self.path = os.path.join(self.folder, "state.json")

    def test_round_trip_is_atomic_and_creates_the_folder(self):
        state = checkpoint.default_state()
        state["corners"]["top_left"] = (10, 20)
        state["notes"]["F#0"] = [(1, 2), (3, 4)]
        state["progress"]["build"] = {"id": "a", "done": 3, "dirty": True}
        checkpoint.save_state(self.path, state)
        loaded, problem = checkpoint.load_state(self.path)
        self.assertIsNone(problem)
        self.assertEqual(loaded["corners"]["top_left"], [10, 20])
        self.assertEqual(loaded["notes"]["F#0"], [[1, 2], [3, 4]])
        self.assertEqual(loaded["progress"]["build"], {"id": "a", "done": 3, "dirty": True})
        self.assertEqual(os.listdir(self.folder), ["state.json"])

    def test_state_from_the_4_corner_version_keeps_its_points_and_drops_the_long_wait(self):
        os.makedirs(self.folder)
        with open(self.path, "w") as handle:
            handle.write('{"version": 1, "corners": {"top_left": [1, 2], "top_right": [9, 2], '
                         '"bottom_right": [9, 8], "bottom_left": [1, 8]}, "notes": {"F#0": [[3, 4]]}, '
                         '"settings": {"base_s": 1.0, "fps": 60, "nudge_px": 2.4}}')
        state, problem = checkpoint.load_state(self.path)
        self.assertIsNone(problem)
        self.assertEqual(state["corners"], {"top_left": [1, 2], "bottom_right": [9, 8]})
        self.assertEqual(state["notes"], {"F#0": [[3, 4]]})
        self.assertEqual(state["settings"], {"fps": 60, "nudge_px": 2.4})
        self.assertEqual(state["version"], 2)

    def test_the_relinked_delays_are_kept_and_a_damaged_list_is_refused(self):
        state = checkpoint.default_state()
        self.assertEqual(state["linked"], [])
        state["linked"] = [3, 7]
        checkpoint.save_state(self.path, state)
        self.assertEqual(checkpoint.load_state(self.path)[0]["linked"], [3, 7])
        for damaged in ("3", [-1], [1.5]):
            state["linked"] = damaged
            with self.assertRaises(ValueError):
                checkpoint.save_state(self.path, state)

    def test_waits_saved_in_seconds_become_milliseconds(self):
        os.makedirs(self.folder)
        with open(self.path, "w") as handle:
            handle.write('{"version": 2, "settings": {"base_s": 0.25, "tool6_open_s": 2.0, '
                         '"value_wait_s": 0.6, "fps": 60}}')
        state, problem = checkpoint.load_state(self.path)
        self.assertIsNone(problem)
        self.assertEqual(state["settings"],
                         {"fps": 60, "base_ms": 250, "tool6_open_ms": 2000, "value_wait_ms": 600})

    def test_missing_file_is_a_fresh_state(self):
        state, problem = checkpoint.load_state(self.path)
        self.assertIsNone(problem)
        self.assertEqual(state, checkpoint.default_state())

    def test_broken_or_wrong_file_is_reported(self):
        os.makedirs(self.folder)
        for text in ("{half", "[1]", '{"corners": {"top_left": "here"}}'):
            with open(self.path, "w") as handle:
                handle.write(text)
            state, problem = checkpoint.load_state(self.path)
            self.assertTrue(problem, text)
            self.assertEqual(state, checkpoint.default_state())

    def test_fingerprint_changes_with_the_plan(self):
        self.assertEqual(checkpoint.fingerprint([1, 2]), checkpoint.fingerprint([1, 2]))
        self.assertNotEqual(checkpoint.fingerprint([1, 2]), checkpoint.fingerprint([2, 1]))

    def test_moved_window_gives_the_shift_and_resized_window_is_refused(self):
        self.assertIsNone(checkpoint.moved([0, 0, 800, 600], (0, 0, 800, 600)))
        self.assertEqual(checkpoint.moved([0, 0, 800, 600], (10, -5, 810, 595)), (10, -5))
        with self.assertRaises(ValueError):
            checkpoint.moved([0, 0, 800, 600], (0, 0, 1024, 768))


if __name__ == "__main__":
    unittest.main()
