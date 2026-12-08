import os
import tempfile
import unittest

import progress


class ProgressTest(unittest.TestCase):
    def setUp(self):
        self.folder = tempfile.mkdtemp()
        self.path = os.path.join(self.folder, "progress.json")

    def test_round_trip_keeps_both_parts_and_leaves_no_temp_file(self):
        progress.update(self.path, "build", id="a", done=3, dirty=True)
        progress.update(self.path, "delays", id="b", done=1)
        self.assertEqual(progress.saved(self.path, "build", "a"), {"id": "a", "done": 3, "dirty": True})
        self.assertEqual(progress.saved(self.path, "delays", "b")["done"], 1)
        self.assertEqual(os.listdir(self.folder), ["progress.json"])

    def test_nothing_saved_or_another_song(self):
        self.assertIsNone(progress.saved(self.path, "build", "a"))
        progress.update(self.path, "build", id="a", done=3, dirty=False)
        self.assertIsNone(progress.saved(self.path, "build", "other"))

    def test_unreadable_file_is_reported_not_taken_as_no_progress(self):
        with open(self.path, "w") as handle:
            handle.write("{half")
        with self.assertRaises(ValueError):
            progress.saved(self.path, "build", "a")

    def test_fingerprint_changes_with_the_plan(self):
        self.assertEqual(progress.fingerprint([1, 2]), progress.fingerprint([1, 2]))
        self.assertNotEqual(progress.fingerprint([1, 2]), progress.fingerprint([2, 1]))


if __name__ == "__main__":
    unittest.main()
