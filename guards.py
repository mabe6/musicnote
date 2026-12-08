"""Przerywalne czekanie ze strażnikami (jak DesktopBackend._check/_wait w malarzu), bez windll."""
import time


class Interrupted(Exception):
    """Przebieg musi stanąć teraz; treść jest dla gracza."""


class Guard:
    def __init__(self, stop, *, window, foreground, bounds, cursor, corners=(),
                 sleep=time.sleep, clock=time.perf_counter):
        self.stop = stop            # threading.Event (F7)
        self.window = window
        self.foreground = foreground
        self.bounds = bounds
        self.cursor = cursor
        self.corners = frozenset(corners)
        self.sleep = sleep
        self.clock = clock
        self.initial_bounds = bounds(window)

    def check(self):
        if self.stop.is_set():
            raise Interrupted("stopped with F7")
        if tuple(self.cursor()) in self.corners:
            raise Interrupted("the mouse was moved into a screen corner")
        if self.foreground()[0] != self.window:
            raise Interrupted("Roblox lost focus")
        try:
            now = self.bounds(self.window)
        except OSError as e:
            raise Interrupted("cannot read the Roblox window position") from e
        if now != self.initial_bounds:
            raise Interrupted("the Roblox window moved or was resized; capture the points again")

    def wait(self, seconds):
        deadline = self.clock() + seconds
        while True:
            self.check()
            left = deadline - self.clock()
            if left <= 1e-6:  # a smaller sleep may not move the clock at all
                return
            self.sleep(min(0.01, left))
