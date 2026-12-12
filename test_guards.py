import threading
import unittest

from guards import Guard, Interrupted


class World:
    def __init__(self):
        self.window = 7
        self.rect = (0, 0, 800, 600)
        self.mouse = (400, 300)
        self.now = 0.0

    def sleep(self, seconds):
        self.now += seconds

    def guard(self, stop):
        return Guard(stop, window=7, foreground=lambda: (self.window, "Roblox"),
                     bounds=lambda hwnd: self.rect, cursor=lambda: self.mouse,
                     corners=((0, 0), (1919, 1079)), sleep=self.sleep, clock=lambda: self.now)


class GuardTest(unittest.TestCase):
    def setUp(self):
        self.world = World()
        self.stop = threading.Event()
        self.guard = self.world.guard(self.stop)

    def assert_interrupted(self, words):
        with self.assertRaisesRegex(Interrupted, words):
            self.guard.check()

    def test_all_fine(self):
        self.guard.wait(0.5)
        self.assertAlmostEqual(self.world.now, 0.5, places=5)

    def test_f7(self):
        self.stop.set()
        self.assert_interrupted("F7")

    def test_focus_lost(self):
        self.world.window = 8
        self.assert_interrupted("focus")

    def test_window_moved(self):
        self.world.rect = (10, 0, 810, 600)
        self.assert_interrupted("moved")

    def test_mouse_in_screen_corner(self):
        self.world.mouse = (0, 0)
        self.assert_interrupted("corner")

    def test_wait_notices_a_change_during_the_wait(self):
        def lose_focus_later(seconds):
            self.world.now += seconds
            if self.world.now > 1.0:
                self.world.window = 8
        self.guard.sleep = lose_focus_later
        with self.assertRaises(Interrupted):
            self.guard.wait(10.0)
        self.assertLess(self.world.now, 1.1)


if __name__ == "__main__":
    unittest.main()
