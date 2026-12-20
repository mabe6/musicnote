"""Note studio for Build A Boat, like Note Block Studio: one column is one game tick (0.01 s), the 25 rows are the
game's 25 notes.

Usage: py studio.py [song.mid | song.nbs]
"""
import ctypes
import gc
import json
import os
import shutil
import sys
import tempfile
import threading
import time
import tkinter as tk
from bisect import bisect_left, bisect_right
from collections import Counter
from datetime import datetime
from math import floor, inf
from pathlib import Path
from tkinter import filedialog, messagebox, simpledialog, ttk
from types import SimpleNamespace

import numpy as np

import song
import preview  # game samples and WAV rendering (../midi2nbs, put on the path by song.py)

HERE, EXE = Path(__file__).resolve().parent, getattr(sys, "frozen", False)  # EXE: packed by build_exe.py
DATA = Path(sys.executable).parent / "BABFT Note Studio data" if EXE else HERE  # what the program writes, next to it
# one folder per other instrument; the exe's are inside it (HERE, unpacked for one run) until open_sounds copies them out
SOUNDS = DATA / "sounds" if (DATA / "sounds").is_dir() else HERE / "sounds"
# the game's note block: in the exe with the others, else midi2nbs/sounds (preview.py uses them too)
GAME_SOUNDS = SOUNDS / song.NOTE if EXE else preview.HERE / "sounds"
preview.STAND_IN = GAME_SOUNDS / "F#12.wav"
RECENT = DATA / "recent.json"  # the songs opened lately
AUTOSAVE = DATA / "autosave"  # copies of unsaved songs, for after a crash
AUTOSAVE_EVERY = 60_000  # ms: once a minute, as in Note Block Studio
BLACK = {1, 3, 6, 8, 10}  # C#, D#, F#, G#, A#
NOTE_COLOURS = ("#4f9be8", "#57b87a", "#a77bf3", "#35b8b8", "#e072b4", "#c9b037", "#8a9bb5")  # one per instrument
SELECTED, SPEED, SECTION = "#f2a33c", "#e5e9f0", "#81a1c1"
RINGING = "#ebcb8b"  # a key at the left while the sound a click started on its row rings
SNAPS = ("1", "2", "5", "10", "25", "50")  # columns
COLUMN, NARROWEST, WIDEST = 22, 2, 48  # px per column: default and zoom limits
CONTROLS = """One column is one game tick: 0.01 s at 100 % speed. The grid starts at 0.05 s: nothing can play earlier.

Left click: add a note (on a key at the left: only hear it) · click a note that still rings: it goes quiet
Right click, or drag with it: delete · right click on an empty cell: menu
Middle click on a note: take its instrument · drag with the middle button: pan
Jet: drag the end of its bar to set how long it sounds (0.05-10 s; its own delay, in the normal mode)
Drag on empty space: select (Shift adds) · drag a selected note: move
Speed row: click to add or change a speed block, drag to move it, right click to delete
Time ruler: click to set the green play marker · drag to mark a section · right click: section menu
Wheel: scroll · Ctrl+wheel: zoom

Space: play / pause · Enter: stop · Home: back to the start · End: to the last note
⏪ ⏩ (hold them down): back or on at the song's speed, the notes passed sound; while playing ⏩ is twice as fast
Loop: repeats the section, else the song · unsaved changes are copied to the autosave folder every minute
Ctrl+C / X / V: copy, cut, paste (at the mouse, else at the marker)
Arrows: move the selected notes (Shift: 10 columns / an octave), else move the marker
Ctrl+A: select all · Ctrl+I: invert · Ctrl+E: select from the marker on · Esc: pause, select nothing
1-9: instrument · Ctrl+Shift+I: give it to the selected notes
Ctrl+T: speed block at the marker
Ctrl+Z / Y: undo, redo · Ctrl+N / O / S / Shift+S: new, open, save, save as
Drag a .mid or .nbs from Explorer onto the window: open it"""


def _not_cp1252(data):
    try:
        data.decode("cp1252")
    except UnicodeDecodeError:
        return True
    return False


HOOKS = []  # window procedures for dropped files: kept for good, a freed one crashes its window


def take_drops(hwnd):
    """Let Explorer drop files on the window hwnd (and its children). Returns the list each drop adds its paths
    to; Tk itself must not be called from here: a window procedure that calls into Tcl breaks tkinter's thread state."""
    from ctypes import wintypes as w
    comctl, shell = ctypes.WinDLL("comctl32"), ctypes.WinDLL("shell32")
    Proc = ctypes.WINFUNCTYPE(w.LPARAM, w.HWND, w.UINT, w.WPARAM, w.LPARAM, ctypes.c_size_t, ctypes.c_size_t)
    comctl.SetWindowSubclass.argtypes = (w.HWND, Proc, ctypes.c_size_t, ctypes.c_size_t)
    comctl.RemoveWindowSubclass.argtypes = (w.HWND, Proc, ctypes.c_size_t)
    comctl.DefSubclassProc.argtypes = (w.HWND, w.UINT, w.WPARAM, w.LPARAM)
    comctl.DefSubclassProc.restype = w.LPARAM
    shell.DragQueryFileW.argtypes = (w.HANDLE, w.UINT, w.LPWSTR, w.UINT)
    shell.DragFinish.argtypes = (w.HANDLE,)
    shell.DragAcceptFiles.argtypes = (w.HWND, w.BOOL)
    dropped = []

    def handle(hwnd, message, wparam, lparam, ident, data):
        if message == 0x233:  # WM_DROPFILES; wparam: the HDROP
            for i in range(shell.DragQueryFileW(wparam, 0xFFFFFFFF, None, 0)):
                path = ctypes.create_unicode_buffer(shell.DragQueryFileW(wparam, i, None, 0) + 1)
                shell.DragQueryFileW(wparam, i, path, len(path))
                dropped.append(path.value)
            shell.DragFinish(wparam)
            return 0
        if message == 0x82:  # WM_NCDESTROY
            comctl.RemoveWindowSubclass(hwnd, proc, 1)
        return comctl.DefSubclassProc(hwnd, message, wparam, lparam)

    proc = Proc(handle)
    HOOKS.append(proc)
    comctl.SetWindowSubclass(hwnd, proc, 1, 0)
    shell.DragAcceptFiles(hwnd, True)
    return dropped


def as_clock(seconds):
    cs = floor(seconds * 100 + 0.5)
    return f"{cs // 6000}:{cs // 100 % 60:02d}.{cs % 100:02d}"


def one_round(audio, frames):
    """Exactly this many frames: what still rings past the end sounds again at the start, as in a real loop."""
    out = np.zeros(frames)
    for start in range(0, len(audio), frames):
        part = audio[start:start + frames]
        out[:len(part)] += part
    return np.clip(out, -1, 1)


class Score:
    """A song's sound, worked out as it plays (Note Block Studio sounds each note as the marker gets to it), so playing,
    ⏩ and ⏪ start at once however long the song is. plan: [(start frame, sound, frames, frames faded at its end)].
    Many notes at once are held under LIMIT by a gain that drops as they come and rises back slowly; a lone note keeps
    its own loudness (before, the whole song was scaled by its loudest moment)."""
    LIMIT, BLOCK, RISE = 0.9, 512, 10 ** (0.1 / 20)  # the gain rises at most 0.1 dB a block: about 9 dB a second

    def __init__(self, plan, offset=0):
        self.plan, self.offset = sorted(plan, key=lambda p: p[0]), offset
        self.starts = [p[0] for p in self.plan]
        self.longest = max((p[2] for p in self.plan), default=0)
        self.frames = max((p[0] + p[2] for p in self.plan), default=0)
        self.gain, self.next = 1.0, None  # where the next read would start, and the gain its block began with

    def __len__(self):
        return max(0, self.frames - self.offset)

    def __array__(self, dtype=None, copy=None):
        return self.read(0, len(self)).astype(dtype or float)

    def __getitem__(self, key):
        """audio[a:] is the sound from a on (worked out when it plays); audio[a:b] and audio[i] are samples."""
        if isinstance(key, slice):
            start, stop, _ = key.indices(len(self))
            if key.stop is None and key.step is None:
                return Score(self.plan, self.offset + start)
            return self.read(start, max(0, stop - start))
        return self.read(key % len(self), 1)[0]

    def mixed(self, at, n):
        """The notes' samples summed, from frame at for n frames (of the whole song, not counting the offset)."""
        out, fade = np.zeros(n), round(Player.FADE * preview.RATE)
        ramp = np.linspace(1, 0, fade)
        for start, sound, length, tail in self.plan[bisect_left(self.starts, at - self.longest):
                                                     bisect_left(self.starts, at + n)]:
            a, b = max(at, start), min(at + n, start + length)
            if a >= b:
                continue
            part, body = sound[a - start:b - start], start + length - tail  # past body it fades: a cut does not click
            if tail and b > body:
                k = max(a, body)
                part = part.copy()
                part[k - a:] *= ramp[fade - tail + k - body:fade - tail + b - body]
            out[a - at:b - at] += part
        return out

    def read(self, at, n):
        """Frames at..at+n of the sound (from its offset), held under LIMIT. The gain goes by blocks counted from the
        sound's start, so it does not matter into what pieces the sound card cuts it."""
        n = max(0, min(n, len(self) - at))
        block, skip = self.BLOCK, at % self.BLOCK
        count = -(-(skip + n) // block)
        whole = self.mixed(self.offset + at - skip, count * block + block)  # one block more: the gain drops in time for it
        peaks = np.abs(whole).reshape(-1, block).max(axis=1)
        wanted = np.minimum(1.0, self.LIMIT / np.maximum(peaks, 1e-9))
        gain = self.gain if self.next == at else min(1.0, wanted[0])  # a jump: start afresh
        gains = []
        for k in range(count):
            gain = min(wanted[k], wanted[k + 1], gain * self.RISE)
            gains.append(gain)
        start = [self.gain if self.next == at else (gains[0] if gains else 1.0)] + gains
        steps = np.linspace(0, 1, block, endpoint=False)
        curve = (np.repeat(start[:-1], block) + np.repeat(np.diff(start), block) * np.tile(steps, count)) \
            if count else np.zeros(0)
        out = whole[:count * block] * curve
        self.gain, self.next = start[(skip + n) // block], at + n
        return out[skip:skip + n]


class Player:
    """One stream to the sound card that mixes what plays. A sound that is stopped or replaced fades out over
    FADE instead of being cut off mid-wave (what winsound did, and what clicked)."""
    FADE = 0.01  # s

    def __init__(self):
        self.voices, self.lock, self.stream, self.error = [], threading.Lock(), None, None

    def play(self, audio, loop=False, alone=True):
        """Start a sound; alone: what was playing fades out while this one fades in (a single note may ring on over
        others)."""
        audio = audio if isinstance(audio, Score) else np.array(audio, np.float32)
        voice = SimpleNamespace(audio=audio, at=0, loop=loop, gain=1.0, step=0.0, fade_in=0)
        with self.lock:
            if alone and self.voices:  # the notes both still ring go on without a dip or a bump
                voice.fade_in = round(self.FADE * preview.RATE)
            if alone:
                self.fade()
            if len(voice.audio):
                self.voices.append(voice)
        self.open()
        return voice

    def rings(self, voice):
        """True while this sound plays and is not fading out."""
        with self.lock:
            return any(v is voice for v in self.voices) and not voice.step

    def silence(self, voice):
        """Fade out this one sound, if it still plays; True if it did."""
        with self.lock:
            ringing = any(v is voice for v in self.voices) and not voice.step
            voice.step = voice.step or 1 / (self.FADE * preview.RATE)
        return ringing

    def stop(self):
        with self.lock:
            self.fade()

    def fade(self):
        for voice in self.voices:
            voice.step = voice.step or 1 / (self.FADE * preview.RATE)

    def mix(self, frames):
        """The next frames for the sound card."""
        out = np.zeros(frames, np.float32)
        with self.lock:
            for v in self.voices:
                at = v.at + np.arange(frames)
                if isinstance(v.audio, Score):
                    chunk = v.audio.read(v.at, frames).astype(np.float32)
                else:
                    chunk = v.audio[at % len(v.audio)] if v.loop else v.audio[at[at < len(v.audio)]]
                if v.fade_in:  # once, not in every round of a loop
                    ramp = np.linspace(0, 1, round(self.FADE * preview.RATE))[-v.fade_in:][:len(chunk)]
                    chunk[:len(ramp)] *= ramp
                    v.fade_in -= len(ramp)
                out[:len(chunk)] += chunk * np.clip(v.gain - v.step * np.arange(1, len(chunk) + 1), 0, 1)
                v.at, v.gain = (v.at + frames) % len(v.audio) if v.loop else v.at + frames, v.gain - v.step * frames
            self.voices = [v for v in self.voices if v.gain > 0 and (v.loop or v.at < len(v.audio))]
        return np.clip(out, -1, 1)

    def open(self):
        if self.stream or self.error:
            return
        try:
            import sounddevice
            self.stream = sounddevice.OutputStream(preview.RATE, channels=1, dtype="float32", latency="low",
                                                   callback=lambda out, frames, *_: out.__setitem__(
                                                       (slice(None), 0), self.mix(frames)))
            self.stream.start()
        except Exception as e:  # no sounddevice or no sound card: editing still works
            self.error = f"{e} (py -m pip install sounddevice)" if isinstance(e, ImportError) else str(e)

    def close(self):
        if self.stream:
            self.stop()
            time.sleep(2 * self.FADE)  # let the fade out reach the speakers
            self.stream.close()


class Studio:
    def __init__(self, root, path=None):
        self.root = root
        self.scale = root.winfo_fpixels("1i") / 96
        self.left, self.ruler, self.lane, self.row = (round(v * self.scale) for v in (58, 24, 20, 22))
        self.top = self.ruler + self.lane
        self.doc = song.Song()
        self.name, self.path = "new song", None  # path: where Save writes; never a file that was only opened
        self.selection, self.clipboard, self.delays, self.note_time = set(), {}, [], {}
        self.view, self.column_w, self.marker = song.T_MIN, COLUMN * self.scale, song.T_MIN  # view: first column shown
        self.section = None  # (first column, end column) marked on the ruler: what Play covers
        self.drag = self.erased = self.menu_at = self.pan = self.mouse = None
        self.playing = self.after_id = self.autosave_id = None
        self.held = None  # while ⏪ or ⏩ is down: whether the song was playing when it was pressed
        self.backed_up = None  # the notes and speeds last copied to the autosave folder
        self.names, self.sounds, self.player, self.importer = [song.NOTE], {}, Player(), None
        self.auditions = {}  # what a click sounded: {note, or (instrument, key) for a row name: its voice}
        self.lighting = None  # the next look at which keys still ring
        self.instrument_var = tk.StringVar(root, value=song.NOTE)
        self.snap_var = tk.StringVar(root, value="1")
        self.loop_var = tk.BooleanVar(root, value=False)
        self.follow_var = tk.BooleanVar(root, value=True)
        self.build_window()
        self.build_menu()
        self.drops = take_drops(root.winfo_id()) if sys.platform == "win32" else []
        self.root.after(100, self.look_for_drops)
        self.start_autosave()
        self.changed()
        self.show_sounds()
        self.recover()
        self.autosave_id = self.root.after(AUTOSAVE_EVERY, self.autosave_tick)
        if path and self.doc.dirty:  # a song recovered after a crash: it is not thrown away unseen
            self.message.config(text=f"Recovered {self.name}; {Path(path).name} is not opened yet (File → Open)")
        elif path:  # last: the window may be closed while the import window waits
            self.open(path)

    # ---------------------------------------------------------------- window

    def build_window(self):
        bar = ttk.Frame(self.root, padding=4)
        bar.pack(fill="x")

        def button(text, command, width=None):
            widget = ttk.Button(bar, text=text, command=command, takefocus=False, width=width)
            widget.pack(side="left", padx=1)
            return widget

        def gap():
            ttk.Separator(bar, orient="vertical").pack(side="left", fill="y", padx=6)

        def choice(label, variable, width, command):
            ttk.Label(bar, text=label).pack(side="left", padx=(0, 3))
            box = ttk.Combobox(bar, textvariable=variable, width=width, state="readonly")
            box.pack(side="left")
            box.bind("<<ComboboxSelected>>", lambda e: (self.canvas.focus_set(), command()))
            return box

        button("New", self.new, 5)
        button("Open…", self.open, 7)
        button("Save", self.save, 5)
        gap()
        self.rewind_button = button("⏪", None, 3)
        self.play_button = button("▶", self.toggle_play, 3)
        button("■", self.stop, 3)
        self.forward_button = button("⏩", None, 3)
        for widget, direction in ((self.rewind_button, -1), (self.forward_button, 1)):  # work while held, as in NBS
            widget.bind("<ButtonPress-1>", lambda e, direction=direction: self.hold(direction, e.time))
            widget.bind("<ButtonRelease-1>", lambda e: self.let_go(e.time))
        ttk.Checkbutton(bar, text="Loop", variable=self.loop_var, command=self.replay,  # a tick box: Windows
                        takefocus=False).pack(side="left", padx=(6, 1))  # draws a Toolbutton as plain text
        self.clock = ttk.Label(bar, width=17, anchor="center")
        self.clock.pack(side="left", padx=4)
        gap()
        button("↶", self.undo, 3)
        button("↷", self.redo, 3)
        gap()
        self.instrument_box = choice("Instrument:", self.instrument_var, 12, self.show_sounds)
        gap()
        choice("Snap:", self.snap_var, 3, self.redraw).config(values=SNAPS)
        gap()
        button("−", lambda: self.zoom(0.8), 3)
        button("+", lambda: self.zoom(1.25), 3)
        gap()
        button("Speed block", lambda: self.add_speed(self.marker), 12)
        button("Delay table", self.show_table, 11)

        height = self.top + self.row * (song.KEY_MAX - song.KEY_MIN + 1)
        self.canvas = tk.Canvas(self.root, width=round(1200 * self.scale), height=height, background="#2b303a",
                                highlightthickness=0)
        self.canvas.pack(fill="both", expand=True)
        self.scrollbar = ttk.Scrollbar(self.root, orient="horizontal", command=self.scroll)
        self.scrollbar.pack(fill="x")
        line = ttk.Frame(self.root, padding=(6, 2, 6, 0))
        line.pack(fill="x")
        self.where = ttk.Label(line)  # the cell under the mouse
        self.where.pack(side="right")
        self.info = ttk.Label(line, width=1)  # width 1: a long text is cut short, it does not widen the window
        self.info.pack(side="left", fill="x", expand=True)
        line = ttk.Frame(self.root, padding=(6, 0, 6, 4))
        line.pack(fill="x")
        self.sound_label = ttk.Label(line)
        self.sound_label.pack(side="right")
        self.message = ttk.Label(line, text="Help → Controls lists the mouse and keyboard controls.", width=1)
        self.message.pack(side="left", fill="x", expand=True)

        c = self.canvas
        for event, handler in (("<ButtonPress-1>", self.press), ("<B1-Motion>", self.motion),
                               ("<ButtonRelease-1>", self.release), ("<ButtonPress-3>", self.erase_press),
                               ("<B3-Motion>", self.erase_motion), ("<ButtonRelease-3>", self.erase_release),
                               ("<ButtonPress-2>", self.pan_press), ("<B2-Motion>", self.pan_motion),
                               ("<ButtonRelease-2>", self.pan_release), ("<Motion>", self.hover),
                               ("<Leave>", self.leave), ("<MouseWheel>", self.wheel)):
            c.bind(event, handler)
        c.bind("<Configure>", lambda e: self.redraw())

        keys = {"<space>": self.toggle_play, "<Return>": self.stop, "<KP_Enter>": self.stop,
                "<Home>": self.to_start, "<End>": self.to_end, "<Escape>": self.escape,
                "<Delete>": self.delete, "<BackSpace>": self.delete,
                "<Left>": lambda: self.nudge(-self.snap(), 0), "<Right>": lambda: self.nudge(self.snap(), 0),
                "<Shift-Left>": lambda: self.nudge(-10, 0), "<Shift-Right>": lambda: self.nudge(10, 0),
                "<Up>": lambda: self.nudge(0, 1), "<Down>": lambda: self.nudge(0, -1),
                "<Shift-Up>": lambda: self.nudge(0, 12), "<Shift-Down>": lambda: self.nudge(0, -12),
                "<Prior>": lambda: self.scroll("scroll", -1, "pages"), "<Next>": lambda: self.scroll("scroll", 1, "pages"),
                "<Control-plus>": lambda: self.zoom(1.25), "<Control-equal>": lambda: self.zoom(1.25),
                "<Control-KP_Add>": lambda: self.zoom(1.25), "<Control-minus>": lambda: self.zoom(0.8),
                "<Control-KP_Subtract>": lambda: self.zoom(0.8), "<Control-0>": self.reset_zoom,
                "<Control-Shift-S>": self.save_as, "<Control-Shift-I>": self.set_instrument}
        for letter, command in (("a", self.select_all), ("c", self.copy), ("x", self.cut), ("v", self.paste),
                                ("z", self.undo), ("y", self.redo), ("s", self.save), ("o", self.open),
                                ("n", self.new), ("e", self.select_from_marker), ("i", self.invert_selection),
                                ("t", lambda: self.add_speed(self.marker))):
            keys[f"<Control-{letter}>"] = keys[f"<Control-{letter.upper()}>"] = command
        for number in range(1, 10):
            keys[f"<Key-{number}>"] = lambda number=number: self.choose_number(number)
        for sequence, command in keys.items():
            self.root.bind(sequence, lambda e, run=command: run())
        self.root.protocol("WM_DELETE_WINDOW", self.close)
        c.focus_set()

    def build_menu(self):
        bar = tk.Menu(self.root)
        self.context = tk.Menu(self.root, tearoff=False)  # refilled for each right click

        def menu(title):
            added = tk.Menu(bar, tearoff=False)
            bar.add_cascade(label=title, menu=added)
            return added

        def fill(target, *items):  # (label, command, shortcut[, on/off variable])
            for item in items:
                if item is None:
                    target.add_separator()
                elif len(item) == 4:
                    target.add_checkbutton(label=item[0], command=item[1], accelerator=item[2], variable=item[3])
                else:
                    target.add_command(label=item[0], command=item[1], accelerator=item[2])

        file = menu("File")
        fill(file, ("New", self.new, "Ctrl+N"), ("Open…", self.open, "Ctrl+O"))
        self.recent_menu = tk.Menu(file, tearoff=False)
        file.add_cascade(label="Recent songs", menu=self.recent_menu)
        fill(file, ("Save", self.save, "Ctrl+S"), ("Save as…", self.save_as, "Ctrl+Shift+S"),
             ("Export audio (WAV)…", self.export_audio, ""), None, ("Exit", self.close, ""))
        fill(menu("Edit"), ("Undo", self.undo, "Ctrl+Z"), ("Redo", self.redo, "Ctrl+Y"), None,
             ("Cut", self.cut, "Ctrl+X"), ("Copy", self.copy, "Ctrl+C"), ("Paste", self.paste, "Ctrl+V"),
             ("Delete", self.delete, "Del"), None, ("Select all", self.select_all, "Ctrl+A"),
             ("Select nothing", lambda: self.select(lambda note: False), ""),
             ("Invert selection", self.invert_selection, "Ctrl+I"),
             ("Select from the marker on", self.select_from_marker, "Ctrl+E"),
             ("Select up to the marker", self.select_to_marker, ""),
             ("Select the notes of the chosen instrument", self.select_instrument, ""),
             ("Select the notes in the section", self.select_section, ""), None,
             ("Give the selection the chosen instrument", self.set_instrument, "Ctrl+Shift+I"),
             ("Stretch selection ×2", lambda: self.stretch(2), ""),
             ("Squeeze selection ×½", lambda: self.stretch(0.5), ""),
             ("Reduce notes (the same note at once: one block)", self.reduce_notes, ""))
        fill(menu("Play"), ("Play / pause", self.toggle_play, "Space"), ("Stop", self.stop, "Enter"),
             ("Back to the start", self.to_start, "Home"), None, ("Loop", self.replay, "", self.loop_var),
             ("Remove the section", self.remove_section, ""))
        fill(menu("Song"), ("Speed block at the marker…", lambda: self.add_speed(self.marker), "Ctrl+T"),
             ("Delay table", self.show_table, ""))
        fill(menu("View"), ("Zoom in", lambda: self.zoom(1.25), "Ctrl++"),
             ("Zoom out", lambda: self.zoom(0.8), "Ctrl+-"), ("Default zoom", self.reset_zoom, "Ctrl+0"), None,
             ("Follow playback", self.redraw, "", self.follow_var))
        fill(menu("Sounds"), ("Open the sounds folder", self.open_sounds, ""),
             ("Reload sounds", self.reload_sounds, ""))
        fill(menu("Help"), ("Controls", self.show_help, ""))
        self.root.config(menu=bar)
        self.fill_recent()

    def show_help(self):
        messagebox.showinfo("Controls", CONTROLS, parent=self.root)

    # ---------------------------------------------------------------- instruments and sounds

    def instruments(self, in_song=True):
        """The note block, the sound folders and (in_song) other instruments the song shown uses."""
        folders = sorted(f.name for f in SOUNDS.glob("*") if f.is_dir()) if SOUNDS.is_dir() else []
        names = [song.NOTE] + [f for f in folders if f not in (song.NOTE, song.TEMPO)]
        return names + sorted({i for _, _, i in self.doc.notes} - set(names)) * in_song

    def folder(self, instrument):
        return GAME_SOUNDS if instrument == song.NOTE else SOUNDS / instrument

    def samples(self, instrument):
        """{key: samples} of the instrument, or None if nothing can be decoded."""
        if instrument not in self.sounds:
            gc.disable()  # ffmpeg is read by helper threads: one must not free Tk objects (Tcl_AsyncDelete crash)
            try:
                samples = preview.load_samples(self.folder(instrument))
                if instrument != song.NOTE:  # in the game only the note block has a pitch: a sound is the same on every row
                    names = {n.lower(): k for k, n in enumerate(song.timing.NOTE_NAMES, song.timing.NOTE_MIN)}
                    own = [names[f.stem.lower()] for f in self.folder(instrument).glob("*") if f.stem.lower() in names]
                    samples = {k: samples[min(own or [45], key=lambda r: abs(r - k))] for k in samples}  # 45: stand-in
                self.sounds[instrument] = samples
            except Exception as e:  # no ffmpeg or no harp: editing still works
                self.sounds[instrument] = None
                self.message.config(text=f"No sound for {instrument}: {e}")
            finally:
                gc.enable()
        return self.sounds[instrument]

    def show_sounds(self):
        instrument, folder = self.instrument_var.get(), self.folder(self.instrument_var.get())
        names = {n.lower() for n in song.timing.NOTE_NAMES}
        own = sum(f.stem.lower() in names for f in folder.glob("*")) if folder.is_dir() else 0
        where = "midi2nbs\\sounds" if instrument == song.NOTE and not EXE else f"sounds\\{instrument}"
        self.sound_label.config(text=f"{instrument}: {own} recording(s) in {where}" if own else
                                     f"{instrument}: stand-in sound (put recordings in {where})")

    def audition(self, instrument, key, note=None):
        """Sound it; clicked again while it still rings, it goes quiet instead (a long game sound need not ring out)."""
        which = note or (instrument, key)
        if not (self.playing or not self.samples(instrument) or self.hush([which])):
            sound = self.samples(instrument)[key]
            if instrument in song.HELD:  # as long as it is set to (on the key at the left: the usual length)
                sound = np.asarray(self.render([(0.0, key, instrument, self.doc.lengths.get(note, song.HOLD) / 100)],
                                               {(instrument, key): sound}))
            self.auditions[which] = self.player.play(sound * 0.8, alone=False)  # quick clicks ring on together
        self.light_keys()

    def ringing(self):
        """What a click sounded that still rings: {note, or (instrument, key)}."""
        for which in [w for w, voice in self.auditions.items() if not self.player.rings(voice)]:
            del self.auditions[which]
        return set(self.auditions)

    def light_keys(self):
        """A key at the left is lit while the sound a click started on its row rings, and looked at again till then."""
        if self.lighting:
            self.root.after_cancel(self.lighting)
        lit = {which[1] for which in self.ringing()}
        for key in range(song.KEY_MIN, song.KEY_MAX + 1):
            self.canvas.itemconfig(f"key{key}", fill=RINGING if key in lit else
                                   "#3b4252" if (key + 21) % 12 in BLACK else "#e5e9f0")
        self.lighting = self.root.after(50, self.light_keys) if lit else None

    def hush(self, notes):
        """Silence what a click sounded for these; True if any still rang."""
        return any([self.player.silence(self.auditions.pop(n)) for n in notes if n in self.auditions])

    def open_sounds(self):
        global SOUNDS, GAME_SOUNDS
        own = DATA / "sounds"
        if EXE and SOUNDS != own:
            try:
                shutil.copytree(SOUNDS, own)
            except OSError as e:
                self.message.config(text=f"Cannot make the sounds folder: {e}")
                return
            SOUNDS, GAME_SOUNDS = own, own / song.NOTE
            preview.STAND_IN = GAME_SOUNDS / "F#12.wav"
        SOUNDS.mkdir(exist_ok=True)
        os.startfile(SOUNDS)

    def reload_sounds(self):
        self.stop_sound()
        self.sounds.clear()
        self.changed()
        self.show_sounds()

    def choose_number(self, number):
        names = self.instruments()
        if number <= len(names):
            self.instrument_var.set(names[number - 1])
            self.show_sounds()

    def set_instrument(self):
        if self.selection:
            chosen = self.instrument_var.get()
            changed = {(c, k, i): (c, k, chosen) for c, k, i in self.selection}
            self.doc.replace(changed)
            self.selection = set(changed.values())
            self.changed()

    # ---------------------------------------------------------------- coordinates

    def width(self):
        width = self.canvas.winfo_width()
        return width if width > 1 else int(str(self.canvas.cget("width")))  # not shown yet

    def x(self, column):
        return self.left + (column - self.view) * self.column_w

    def column(self, x):
        """The column under a pixel."""
        return floor(self.view + (x - self.left) / self.column_w)

    def snap(self):
        return int(self.snap_var.get())

    def cell(self, x):
        """Where a click at x puts a note: the snapped column, never before the shortest first delay."""
        return max(song.T_MIN, self.column(x) // self.snap() * self.snap())

    def snapped(self, dx):
        """A drag distance in pixels as whole columns, in snap steps."""
        return round(dx / self.column_w / self.snap()) * self.snap()

    def y(self, key):
        return self.top + (song.KEY_MAX - key) * self.row

    def key(self, y):
        return max(song.KEY_MIN, min(song.KEY_MAX, song.KEY_MAX - int((y - self.top) // self.row)))

    def end(self, note, lengths=None):
        """The column a note's bar ends at: the next one, or where a held sound (jet) stops."""
        column, _, instrument = note
        if instrument not in song.HELD:
            return column + 1
        speeds = self.doc.speeds
        length = (self.doc.lengths if lengths is None else lengths).get(note, song.HOLD)
        return max(column + 1, song.column_at((song.time_of(column, speeds) + length) / 100, speeds))

    def note_at(self, x, y):
        if x < self.left or y < self.top:
            return None
        key, pad = self.key(y), max(0.0, (6 - self.column_w) / 2)  # narrow columns: an easier target
        hits = [(abs(x - self.x(c) - self.column_w / 2), c, k, i) for c, k, i in self.doc.notes
                if k == key and self.x(c) - pad <= x < self.x(self.end((c, k, i))) + pad]
        return min(reversed(hits), key=lambda h: h[0])[1:] if hits else None  # of two in a cell the one drawn last

    def end_at(self, x, y):
        """The held note (jet) whose bar ends under the mouse: dragging there sets its length."""
        if x < self.left or y < self.top:
            return None
        key = self.key(y)
        return next((n for n in self.doc.notes if n[2] in song.HELD and n[1] == key
                     and abs(x - self.x(self.end(n))) <= 5 * self.scale), None)

    def block_width(self, percent):
        return max(self.column_w, (len(str(percent)) + 1) * 7 * self.scale + 6)

    def block_at(self, x):
        for column, percent in sorted(self.doc.speeds.items(), reverse=True):
            if self.x(column) <= x < self.x(column) + self.block_width(percent):
                return column
        return None

    def visible(self):
        return max(1.0, (self.width() - self.left) / self.column_w)

    def last_column(self):
        return max((c for c, _, _ in self.doc.notes), default=song.T_MIN)

    def total(self):
        return max(self.last_column() + self.visible(), song.T_MIN + 2 * self.visible())

    # ---------------------------------------------------------------- drawing

    def redraw(self):
        c, width, w = self.canvas, self.width(), self.column_w
        bottom = self.y(song.KEY_MIN) + self.row
        first, last = int(self.view), int(self.view + self.visible()) + 1
        speeds = self.doc.speeds
        c.delete("all")
        for key in range(song.KEY_MIN, song.KEY_MAX + 1):
            black = (key + 21) % 12 in BLACK
            c.create_rectangle(self.left, self.y(key), width, self.y(key) + self.row,
                               fill="#252a32" if black else "#2e3440", outline="#22262e")
            if self.section:  # the marked stretch is a shade lighter
                c.create_rectangle(self.x(self.section[0]), self.y(key), self.x(self.section[1]), self.y(key) + self.row,
                                   fill="#303a4d" if black else "#3a465c", outline="#22262e")
        every = next(n for n in (1, 5, 10, 50, 100) if n * w >= 5 or n == 100)
        for column in range(first - first % every, last + 1, every):
            colour = ("#6b7488" if column % 100 == 0 else "#4c566a" if column % 10 == 0 else
                      "#40495a" if column % 5 == 0 else "#353b47")
            c.create_line(self.x(column), self.top, self.x(column), bottom, fill=colour)

        c.create_rectangle(self.left, self.ruler, width, self.top, fill="#22262e", width=0)  # the speed row
        label = next(n for n in (5, 10, 20, 50, 100, 200, 500, 1000) if n * w >= 48 * self.scale or n == 1000)
        for column in range(first - first % label, last + 1, label):
            if self.x(column) >= self.left:
                c.create_line(self.x(column), 0, self.x(column), self.ruler, fill="#6b7488")
                c.create_text(self.x(column) + 3, self.ruler / 2, anchor="w", fill="#d8dee9", font=("Segoe UI", 8),
                              text=f"{song.time_of(column, speeds) / 100:.2f}")
        if self.section:
            c.create_rectangle(self.x(self.section[0]), self.ruler - 5, self.x(self.section[1]), self.ruler,
                               fill=SECTION, width=0, tags="section")
        moving = self.drag if self.drag and self.drag[0] == "speed" else None
        for column, percent in speeds.items():
            if moving and column == moving[1]:
                column = moving[3]
            x = self.x(column)
            if x > width or x + self.block_width(percent) < self.left:
                continue
            c.create_line(x, self.top, x, bottom, fill=SPEED, dash=(4, 3))
            c.create_rectangle(x, self.ruler + 2, x + self.block_width(percent), self.top - 2, fill=SPEED, width=0)
            c.create_text(x + 3, self.ruler + self.lane / 2, anchor="w", text=f"{percent}%", font=("Segoe UI", 8),
                          fill="#1c1f26")

        shift_t, shift_k = self.drag[3] if self.drag and self.drag[0] == "move" else (0, 0)
        colours = {name: NOTE_COLOURS[n % len(NOTE_COLOURS)] for n, name in enumerate(self.names)}
        lengths, counts = self.doc.lengths, self.doc.counts
        if self.drag and self.drag[0] == "length":
            lengths[self.drag[1]] = self.drag[2]
        for note in self.doc.notes:
            column, key, instrument = note
            selected = note in self.selection
            if selected:
                column, key = column + shift_t, key + shift_k
            x, y = self.x(column), self.y(key)
            end = self.x(self.end(note, lengths) + (shift_t if selected else 0))
            if end < self.left or x > width or (self.erased and note in self.erased):
                continue
            fill = SELECTED if selected else colours.get(instrument, NOTE_COLOURS[0])
            if instrument in song.HELD:  # how long it sounds: a bar, its end can be dragged
                c.create_rectangle(x, y + self.row * 0.3, end, y + self.row * 0.7 - 1, fill=fill, width=0, tags="note")
                c.create_rectangle(end - 3, y + 2, end, y + self.row - 3, fill=fill, width=0, tags="note")
            if w > 4:
                c.create_rectangle(x + 1, y + 1, x + w - 1, y + self.row - 2, fill=fill, tags="note",
                                   outline="#1c1f26")
            else:  # zoomed far out: plain bars
                c.create_rectangle(x, y + 2, x + max(3, w), y + self.row - 2, fill=fill, width=0, tags="note")
            if w >= 20 * self.scale:
                c.create_text(x + w / 2, y + self.row / 2, text=song.timing.note_name(key), font=("Segoe UI", 7))
            if counts.get(note, 1) > 1 and w >= 10 * self.scale:  # shortcut: zoomed further out it is not shown
                c.create_text(x + w - 1, y, anchor="ne", text=f"×{counts[note]}", font=("Segoe UI", 7, "bold"))

        c.create_line(self.x(self.marker), 0, self.x(self.marker), bottom, fill="#a3d977", width=2)
        c.create_line(-10, 0, -10, bottom, fill="#ff5c5c", width=2, tags="playhead")
        c.create_rectangle(-10, -10, -10, -10, outline="#eceff4", tags="ghost")
        c.create_rectangle(0, 0, self.left, bottom, fill="#1c1f26", width=0)  # covers what is scrolled left
        for text, y in (("time (s)", self.ruler / 2), ("speed", self.ruler + self.lane / 2)):
            c.create_text(6, y, anchor="w", text=text, fill="#d8dee9", font=("Segoe UI", 8))
        for key in range(song.KEY_MIN, song.KEY_MAX + 1):
            black = (key + 21) % 12 in BLACK
            c.create_rectangle(0, self.y(key), self.left - 2, self.y(key) + self.row, outline="#1c1f26",
                               tags=f"key{key}")  # its colour: light_keys
            c.create_text(6, self.y(key) + self.row / 2, anchor="w", text=song.timing.note_name(key),
                          fill="#e5e9f0" if black else "#1c1f26", font=("Segoe UI", 8))
        span = self.total() - song.T_MIN
        self.scrollbar.set((self.view - song.T_MIN) / span,
                           min(1.0, (self.view - song.T_MIN + self.visible()) / span))
        self.light_keys()
        self.show_mouse()
        self.show_clock()

    def show_mouse(self):
        """Outline and name the cell under the mouse."""
        if self.mouse is None or self.drag:
            self.canvas.coords("ghost", -10, -10, -10, -10)
            self.where.config(text="")
            return
        column, key = self.cell(self.mouse[0]), self.key(self.mouse[1])
        x, y = self.x(column), self.y(key)
        self.canvas.coords("ghost", x, y, x + max(2, self.column_w), y + self.row - 1)
        self.where.config(text=f"column {column} · {song.time_of(column, self.doc.speeds) / 100:.2f} s · "
                               f"{song.timing.note_name(key)}")

    def show_clock(self):
        speeds = self.doc.speeds
        now = self.position() if self.playing else song.time_of(self.marker, speeds) / 100
        self.clock.config(text=f"{as_clock(now)} / {as_clock(song.time_of(self.last_column(), speeds) / 100)}")

    def changed(self):
        """Call after any change of the notes or speed blocks: replan the delays and redraw."""
        notes, speeds = self.doc.notes, self.doc.speeds
        self.selection &= notes
        self.note_time = {column: song.time_of(column, speeds) for column in {n[0] for n in notes}}
        lengths, counts = self.doc.lengths, self.doc.counts
        game = [(self.note_time[c], (k, i)) for c, k, i in notes if i not in song.HELD
                for _ in range(counts.get((c, k, i), 1))]
        held = [(self.note_time[c], lengths.get((c, k, i), song.HOLD), (k, i)) for c, k, i in notes if i in song.HELD]
        self.delays = song.plan(game, held) if notes else []
        self.names = self.instruments()
        self.instrument_box.config(values=self.names)
        self.redraw()
        self.root.title(f"{'● ' if self.doc.dirty else ''}{self.name} - BABFT Note Studio")
        self.info.config(text=self.summary())
        if self.playing and (self.playing.notes, self.playing.speeds, self.playing.lengths, self.playing.counts) != \
                (notes, speeds, lengths, counts):
            self.replay()  # an edit is heard at once, as in Note Block Studio

    def summary(self):
        if not self.delays:
            return "Empty song: click in the grid to add notes"
        times = sorted(set(self.note_time.values()))
        gap = min((b - a for a, b in zip(times, times[1:])), default=0)
        shared = len(self.note_time) - len(times)
        extra = sum(self.doc.counts.values()) - len(self.doc.counts)
        parts = [f"{len(self.doc.notes)} notes" + (f" ({extra} double: one more block each)" if extra else ""),
                 f"{len(self.delays)} delays"]
        if len(times) > 1:
            parts.append(f"shortest gap {gap * 10} ms")
        if shared:
            parts.append(f"{shared} column(s) land on the same 0.01 s as another (speed over 100 %): one more delay each")
        sounds = sum(i != song.NOTE for _, _, i in self.doc.notes)
        if sounds:
            parts.append(f"{sounds} game sound{'s' * (sounds > 1)} (the macro leaves {'them' if sounds > 1 else 'it'} out "
                         f"for now)")
        # what musicnote 3.1 does with the saved file: its other choice, Normal, plays closer notes 0.05 s apart
        if shared or 0 < gap < song.GAP_MIN:
            parts.append('in the macro choose "0.01 s notes"')
        elif not sounds:
            parts.append("the macro builds it 1:1")
        return " · ".join(parts)

    # ---------------------------------------------------------------- mouse

    def under_grid(self, e):
        return e.y >= self.y(song.KEY_MIN) + self.row

    def press(self, e):
        self.canvas.focus_set()
        if self.under_grid(e):
            return
        if e.x < self.left:
            if e.y >= self.top:
                self.audition(self.instrument_var.get(), self.key(e.y))
            return
        if e.y < self.ruler:  # (kind, where pressed, dragged yet): a click sets the marker, a drag a section
            self.drag = ("ruler", e.x, False)
            return
        if e.y < self.top:  # the speed row: (kind, the block there or None, where pressed, its new column)
            block = self.block_at(e.x)
            self.drag = ("speed", block, e.x, self.cell(e.x) if block is None else block)
            return
        end = self.end_at(e.x, e.y)
        if end:  # (kind, the note, its new length)
            self.drag = ("length", end, self.doc.lengths.get(end, song.HOLD))
            return
        hit, shift = self.note_at(e.x, e.y), e.state & 1
        if hit:
            if shift:
                self.selection ^= {hit}
            elif hit not in self.selection:
                self.selection = {hit}
            self.audition(hit[2], hit[1], hit)
            self.drag = ("move", e.x, e.y, (0, 0))
        else:
            if not shift:
                self.selection = set()
            self.drag = ("box", e.x, e.y, (e.x, e.y))
        self.redraw()

    def motion(self, e):
        if not self.drag:
            return
        self.track(e)
        kind = self.drag[0]
        if kind == "ruler":
            _, x0, dragged = self.drag
            if dragged or abs(e.x - x0) >= 4:
                start, end = sorted((self.marker_at(x0), self.marker_at(e.x)))
                self.section, self.drag = (start, end + self.snap()), (kind, x0, True)
                self.redraw()
        elif kind == "speed":
            _, block, x0, _ = self.drag
            if block is not None:
                self.drag = (kind, block, x0, max(song.T_MIN, block + self.snapped(e.x - x0)))
                self.redraw()
        elif kind == "move":
            _, x0, y0, shift = self.drag
            if shift == (0, 0) and abs(e.x - x0) < 4 and abs(e.y - y0) < 4:  # a click may shake
                return
            self.drag = (kind, x0, y0, (self.snapped(e.x - x0), self.key(e.y) - self.key(y0)))
            self.redraw()
        elif kind == "length":
            _, note, _ = self.drag
            speeds = self.doc.speeds
            end = note[0] + max(1, self.snapped(e.x - self.x(note[0])))
            length = song.time_of(end, speeds) - song.time_of(note[0], speeds)
            self.drag = (kind, note, max(song.GAP_MIN, min(song.DELAY_MAX, length)))  # what a delay can be set to
            self.redraw()
        else:
            _, x0, y0, _ = self.drag
            self.drag = (kind, x0, y0, (e.x, e.y))
            self.canvas.delete("box")
            self.canvas.create_rectangle(x0, y0, e.x, e.y, outline="#e5e9f0", dash=(3, 3), tags="box")

    def release(self, e):
        if not self.drag:
            return
        drag, self.drag = self.drag, None
        if drag[0] == "ruler":
            if drag[2]:  # a new section
                self.replay()
                return
            playing = bool(self.playing)
            self.set_marker(self.marker_at(e.x))
            if playing:  # go on from the new place
                self.play()
            return
        if drag[0] == "speed":
            _, block, x0, column = drag
            if block is not None and column != block:
                self.move_speed(block, column)
            elif abs(e.x - x0) < 4:  # a click: a new block, or change the one there
                self.add_speed(column)
            return
        if drag[0] == "length":
            self.doc.change(lengths={**self.doc.lengths, drag[1]: drag[2]})
        elif drag[0] == "move":
            if drag[3] != (0, 0):
                self.selection = self.doc.move(self.selection, *drag[3])
        else:
            _, x0, y0, _ = drag
            if abs(e.x - x0) < 4 and abs(e.y - y0) < 4:  # a click on an empty cell adds a note
                note = (self.cell(x0), self.key(y0), self.instrument_var.get())
                self.doc.change(self.doc.notes | {note})
                self.selection = {note}
                self.audition(note[2], note[1], note)
            else:
                left, right = sorted((x0, e.x))
                high, low = sorted((self.key(y0), self.key(e.y)), reverse=True)
                self.selection |= {(c, k, i) for c, k, i in self.doc.notes
                                   if low <= k <= high and self.x(c) <= right and self.x(c + 1) >= left}
        self.changed()

    def erase_press(self, e):
        self.canvas.focus_set()
        self.erased = self.menu_at = None
        if e.x < self.left or self.under_grid(e):  # the labels: whatever is scrolled under them stays
            return
        if e.y < self.ruler:
            if self.section:
                self.ruler_menu().tk_popup(e.x_root, e.y_root)
            return
        if e.y < self.top:
            block = self.block_at(e.x)
            if block is not None:
                self.remove_speed(block)
            return
        self.erased = set()
        if not self.note_at(e.x, e.y):
            self.menu_at = (e.x, e.y)  # a click here opens the menu; a drag from here still deletes
        self.erase_motion(e)

    def erase_motion(self, e):
        hit = self.note_at(e.x, e.y)
        if self.erased is not None and hit and hit not in self.erased:
            self.erased.add(hit)
            self.redraw()

    def erase_release(self, e):
        erased, at = self.erased, self.menu_at
        self.erased = self.menu_at = None
        if erased:
            self.hush(erased)
            self.doc.change(self.doc.notes - erased)  # one undo step for the whole stroke
        self.changed()
        if at and not erased and abs(e.x - at[0]) < 4 and abs(e.y - at[1]) < 4:
            self.cell_menu(self.cell(e.x)).tk_popup(e.x_root, e.y_root)

    def fill_context(self, *items):
        """The right-click menu with these (label, command, enabled) entries."""
        self.context.delete(0, "end")
        for item in items:
            if item is None:
                self.context.add_separator()
            else:
                label, command, enabled = item
                self.context.add_command(label=label, command=command, state="normal" if enabled else "disabled")
        return self.context

    def cell_menu(self, column):
        chosen = bool(self.selection)
        return self.fill_context(
            ("Paste here", lambda: self.paste(column), bool(self.clipboard)), ("Copy", self.copy, chosen),
            ("Cut", self.cut, chosen), ("Delete selected", self.delete, chosen), None,
            ("Select all", self.select_all, True),
            ("Select from here on", lambda: self.select(lambda note: note[0] >= column), True),
            ("Select up to here", lambda: self.select(lambda note: note[0] <= column), True))

    def ruler_menu(self):
        return self.fill_context(("Select the notes in the section", self.select_section, True),
                                 ("Remove the section", self.remove_section, True))

    def pan_press(self, e):
        self.pan = (e.x, e.y, self.view)

    def pan_motion(self, e):
        if self.pan:
            x, _, view = self.pan
            self.view = max(song.T_MIN, view - (e.x - x) / self.column_w)
            self.redraw()

    def pan_release(self, e):
        """A click on a note takes its instrument, like Note Block Studio's middle click."""
        if self.pan and abs(e.x - self.pan[0]) < 4 and abs(e.y - self.pan[1]) < 4:
            hit = self.note_at(e.x, e.y)
            if hit:
                self.instrument_var.set(hit[2])
                self.show_sounds()
                self.audition(hit[2], hit[1])
        self.pan = None

    def track(self, e):
        """Remember where the mouse is while it is over the grid (paste goes there)."""
        self.mouse = (e.x, e.y) if e.x >= self.left and e.y >= self.top else None

    def hover(self, e):
        self.track(e)
        self.canvas.config(cursor="hand2" if self.ruler <= e.y < self.top and e.x >= self.left else
                           "sb_h_double_arrow" if self.end_at(e.x, e.y) else "")
        self.show_mouse()

    def leave(self, e):
        self.mouse = None
        self.show_mouse()

    def wheel(self, e):
        if e.state & 4:  # Ctrl: zoom around the mouse
            self.zoom(1.25 if e.delta > 0 else 0.8, e.x)
        else:
            self.view = max(song.T_MIN, self.view - e.delta / 120 * self.visible() * 0.15)
            self.redraw()

    def zoom(self, factor, x=None):
        x = (self.left + self.width()) / 2 if x is None else x
        at = self.view + (x - self.left) / self.column_w
        self.column_w = max(NARROWEST * self.scale, min(WIDEST * self.scale, self.column_w * factor))
        self.view = max(song.T_MIN, at - (x - self.left) / self.column_w)
        self.redraw()

    def reset_zoom(self):
        self.zoom(COLUMN * self.scale / self.column_w)

    def scroll(self, action, amount, unit=None):
        if action == "moveto":
            self.view = song.T_MIN + float(amount) * (self.total() - song.T_MIN)
        else:  # Tk 9 sends the wheel over the scrollbar as a fraction: "3.0"
            self.view += float(amount) * self.visible() * (0.9 if unit == "pages" else 0.1)
        self.view = max(song.T_MIN, min(self.view, self.total() - self.visible()))
        self.redraw()

    # ---------------------------------------------------------------- editing

    def marker_at(self, x):
        return max(song.T_MIN, self.column(max(x, self.left)) // self.snap() * self.snap())

    def set_marker(self, column, reveal=False):
        self.marker = max(song.T_MIN, column)
        if reveal and not self.view <= self.marker <= self.view + 0.9 * self.visible():
            self.view = max(song.T_MIN, self.marker - 0.1 * self.visible())
        self.redraw()

    def nudge(self, dt, dk):
        if self.selection:
            self.selection = self.doc.move(self.selection, dt, dk)
            self.changed()
        elif dt:
            self.set_marker(self.marker + dt, reveal=True)

    def delete(self):
        self.hush(self.selection)
        self.doc.change(self.doc.notes - self.selection)
        self.changed()

    def select(self, wanted):
        self.selection = {note for note in self.doc.notes if wanted(note)}
        self.redraw()

    def select_all(self):
        self.select(lambda note: True)

    def invert_selection(self):
        before = self.selection
        self.select(lambda note: note not in before)

    def select_from_marker(self):
        self.select(lambda note: note[0] >= self.marker)

    def select_to_marker(self):
        self.select(lambda note: note[0] <= self.marker)

    def select_instrument(self):
        chosen = self.instrument_var.get()
        self.select(lambda note: note[2] == chosen)

    def select_section(self):
        if self.section:
            start, end = self.section
            self.select(lambda note: start <= note[0] < end)

    def stretch(self, factor):
        """Spread the selected notes apart (2) or pull them together (0.5), counting from the first."""
        if self.selection:
            first = min(c for c, _, _ in self.selection)
            moved = {(c, k, i): (first + int((c - first) * factor), k, i) for c, k, i in self.selection}
            self.doc.replace(moved)
            self.selection = set(moved.values())
            self.changed()

    def reduce_notes(self):
        """One block for each of the selected notes (or all), and none that strikes again at once (song.reduced)."""
        doc, chosen = self.doc, self.selection or self.doc.notes
        gone = chosen - song.reduced(chosen, doc.speeds)
        counts = {n: v for n, v in doc.counts.items() if n not in chosen}
        fewer = len(gone) + sum(v - 1 for n, v in doc.counts.items() if n in chosen)
        doc.change(doc.notes - gone, counts=counts)
        self.selection = self.selection - gone
        self.changed()
        self.message.config(text=f"Reduce notes: {fewer} fewer")

    def copy(self):
        if self.selection:
            first, lengths, counts = min(c for c, _, _ in self.selection), self.doc.lengths, self.doc.counts
            self.clipboard = {(c - first, k, i): (lengths.get((c, k, i), song.HOLD), counts.get((c, k, i), 1))
                              for c, k, i in self.selection}

    def cut(self):
        self.copy()
        self.delete()

    def paste(self, at=None):
        if not self.clipboard:
            return
        if at is None:
            at = self.cell(self.mouse[0]) if self.mouse else self.marker
        pasted = {(at + c, k, i): both for (c, k, i), both in self.clipboard.items()}
        self.doc.change(self.doc.notes | pasted.keys(),
                        lengths={**self.doc.lengths, **{n: v[0] for n, v in pasted.items()}},
                        counts={**self.doc.counts, **{n: v[1] for n, v in pasted.items()}})
        self.selection = set(pasted)
        self.changed()

    def undo(self):
        self.doc.undo()
        self.changed()

    def redo(self):
        self.doc.redo()
        self.changed()

    def escape(self):
        self.pause()
        self.selection = set()
        self.redraw()

    def add_speed(self, column):
        """Ask for the speed of a block at this column: a new one, or a change of the one there."""
        column = max(song.T_MIN, column)
        speeds = self.doc.speeds
        current = next((p for c, p in sorted(speeds.items(), reverse=True) if c <= column), 100)
        percent = simpledialog.askinteger(
            "Speed block", f"Speed from column {column} on, in % (100 = one column is 0.01 s):", parent=self.root,
            initialvalue=current, minvalue=song.SPEED_MIN, maxvalue=song.SPEED_MAX)
        if percent is not None:
            self.doc.change(speeds={**speeds, column: percent})
        self.changed()

    def move_speed(self, block, column):
        speeds = self.doc.speeds
        if block not in speeds:  # Ctrl+Z during the drag
            return
        speeds[column] = speeds.pop(block)
        self.doc.change(speeds=speeds)
        self.changed()

    def remove_speed(self, column):
        self.doc.change(speeds={c: p for c, p in self.doc.speeds.items() if c != column})
        self.changed()

    # ---------------------------------------------------------------- playing

    def toggle_play(self):
        if self.playing:
            self.pause()
        else:
            self.play()

    def events(self, first, end):
        """What sounds in the columns first..end-1: [(second, column, key, instrument)] in time order, and samples."""
        speeds = self.doc.speeds
        ahead = sorted((song.time_of(c, speeds) / 100, c, k, i) for c, k, i in self.doc.notes if first <= c < end)
        samples = {(i, k): self.samples(i)[k] for _, _, k, i in ahead if self.samples(i)}
        return [note for note in ahead if (note[3], note[2]) in samples], samples

    def sounding(self, ahead, base, rate=1):
        """render's events for events() notes, in seconds from base at this rate; a held sound (jet) with its length;
        last the column, by which tails knows the note."""
        lengths, counts = self.doc.lengths, self.doc.counts
        return [((t - base) / rate, k, i,
                 lengths.get((c, k, i), song.HOLD) / 100 / abs(rate) if i in song.HELD else None, c)
                for t, c, k, i in ahead for _ in range(counts.get((c, k, i), 1))]

    def render(self, events, samples):
        """[(second, key, instrument[, seconds held])] -> audio; no events, no sound. A note block rings to its end even
        when it sounds again (the user's choice, 17.12); a game sound that sounds again cuts what it still rang (one
        block per instrument and row). A held sound (jet) sounds exactly as long as it is held, going round its
        recording, and then stops."""
        rate, fade, last, plan = preview.RATE, round(Player.FADE * preview.RATE), {}, []
        for t, k, i, *hold in sorted(events, key=lambda e: e[0], reverse=True):  # the last first
            sound, start, held = samples[(i, k)], round(t * rate), bool(hold) and hold[0] is not None
            if held:  # shortcut: going round the recording is a guess (it ends mid-wave); check against the game
                sound = np.resize(sound, round(hold[0] * rate))
            if start < 0:  # it sounded before: what is left of it (tails)
                sound, start = sound[-start:], 0
            length = max(0, min(len(sound), last.get((i, k), inf) - start))
            tail = 0 if length == len(sound) and not held else min(fade, length)  # a cut fades, so it does not click
            plan.append((start, sound, length, tail))
            if i != song.NOTE:
                last[(i, k)] = start
        return Score(plan)

    def tails(self):
        """What the playback that stops now still rings, for the next one to go on with, as in Note Block Studio where
        a note rings on whatever the marker does: render events at minus the seconds each has sounded. A note deleted
        meanwhile goes quiet, a jet whose length changed rings to its new end."""
        p = self.playing
        if not p or p.loop:
            return []
        now = time.perf_counter() - p.started
        # nothing rings longer than 10 s (the longest jet; the longest recording, the minigun, is 8.5 s)
        lengths, counts, out, seen = self.doc.lengths, self.doc.counts, [], Counter()
        for t, k, i, hold, c in p.events:
            note = c, k, i
            if now - song.DELAY_MAX / 100 < t <= now and note in self.doc.notes:
                seen[note] += 1
                if seen[note] <= counts.get(note, 1):  # a double note made smaller rings with fewer blocks
                    if i in song.HELD:  # a jet goes on to its new end
                        hold = lengths.get(note, song.HOLD) / 100 / abs(p.rate)
                    out.append((t - now, k, i, hold, c))
        return out

    def start_sound(self, audio, loop=False):
        self.player.play(audio, loop)
        if self.player.error:
            self.message.config(text=f"No sound: {self.player.error}")

    def play(self, again=False):
        """Play the section (else the song) from the marker, or from its start if the marker is outside. With Loop
        on, it goes round and round. again: it played on to here, so the notes of the marker's column that still
        ring are not struck a second time."""
        first, end = self.section or (song.T_MIN, self.last_column() + 1)
        start = self.marker if first <= self.marker < end else first
        loop, speeds = self.loop_var.get(), self.doc.speeds
        tails = [] if loop else self.tails()  # a loop's sound is one round, from its start
        self.stop_sound()
        ahead, samples = self.events(first if loop else start, end)
        if again:
            rang = {(c, k, i) for _, k, i, _, c in tails}
            ahead = [n for n in ahead if n[1] != start or n[1:] not in rang]
        if not ahead and not tails and not (loop and self.section):  # an empty marked section still loops, to write into it
            return
        base = song.time_of(first if loop else start, speeds) / 100  # the second the sound file starts at
        events = self.sounding(ahead, base) + tails
        samples.update({(i, k): self.samples(i)[k] for _, k, i, *_ in tails})
        audio = self.render(events, samples)
        offset = 0.0
        if loop:  # one round, exactly as long as the song or section, starting where the marker is
            offset = song.time_of(start, speeds) / 100 - base
            frames = round((song.time_of(end, speeds) / 100 - base) * preview.RATE)
            audio = np.roll(one_round(audio, max(frames, preview.RATE // 100)), -round(offset * preview.RATE))
        self.start_sound(audio, loop)
        self.playing = SimpleNamespace(base=base, offset=offset, rate=1, started=time.perf_counter(), loop=loop,
                                       scrub=False, length=len(audio) / preview.RATE, low=-inf, high=inf, events=events,
                                       notes=self.doc.notes, speeds=speeds, lengths=self.doc.lengths,
                                       counts=self.doc.counts, ahead=ahead,
                                       span=(first, end))
        self.play_button.config(text="⏸")
        self.follow()

    def hold(self, direction, when=None):
        """⏪ (-1) or ⏩ (1) pressed, as in Note Block Studio: until it is let go the marker runs at the song's own
        speed and the notes it passes sound; while the song plays, ⏩ runs twice as fast and ⏪ back at its speed.
        `when` is the press's own time in ms (Tk's event.time)."""
        if self.held is not None:
            return
        pressed = time.perf_counter()  # the marker runs from the press, not from when the sound is worked out
        speeds, playing = self.doc.speeds, bool(self.playing)
        base = self.position() if playing else song.time_of(self.marker, speeds) / 100
        tails = self.tails()
        self.stop_sound()
        self.held = playing
        rate = (2 if playing else 1) if direction > 0 else -1
        every, samples = self.events(song.T_MIN, inf)
        samples.update({(i, k): self.samples(i)[k] for _, k, i, *_ in tails})
        events = self.sounding([n for n in every if (n[0] >= base) == (rate > 0)], base, rate) + tails
        audio = self.render(events, samples)
        self.start_sound(audio[round((time.perf_counter() - pressed) * preview.RATE):])  # skip what it ran past meanwhile
        end = self.last_column()
        self.playing = SimpleNamespace(base=base, offset=0.0, rate=rate, started=pressed, pressed=when, loop=False,
                                       scrub=True, length=len(audio) / preview.RATE, events=events,
                                       low=song.time_of(song.T_MIN, speeds) / 100,  # it stops at either end
                                       high=max(base, song.time_of(end, speeds) / 100),
                                       notes=self.doc.notes, speeds=speeds, lengths=self.doc.lengths,
                                       counts=self.doc.counts, ahead=every,
                                       span=(song.T_MIN, end + 1))
        self.play_button.config(text="⏸" if playing else "▶")
        self.follow()

    def let_go(self, when=None):
        """⏪ or ⏩ let go: the marker stays where it got to; if the song was playing, it plays on from there."""
        if self.held is None:
            return
        playing, self.held, p = self.held, None, self.playing
        if not p or not p.scrub:  # a key stopped it meanwhile
            return
        if when is not None and p.pressed is not None:  # the window may hear of the let-go late: it went as long as held
            p.started = time.perf_counter() - (when - p.pressed) / 1000
        self.marker = max(song.T_MIN, floor(song.column_at(self.position(), p.speeds) + 1e-6))  # the grid stays, as in NBS
        if playing:
            self.play()
        else:
            self.stop_sound()
            self.redraw()

    def replay(self):
        """Render again and go on from the same place: after an edit or a change of the loop or section."""
        if self.playing and self.held is None:
            self.marker = max(song.T_MIN, floor(song.column_at(self.position(), self.playing.speeds) + 1e-6))
            self.play(again=True)

    def position(self):
        """The second of the song that playback has reached."""
        p = self.playing
        elapsed = p.offset + time.perf_counter() - p.started
        if p.loop:
            elapsed %= p.length
        return max(p.low, min(p.high, p.base + p.rate * elapsed))

    def follow(self):
        p, now = self.playing, self.position()
        if not p.loop and not p.scrub and now >= p.base + p.length:
            self.stop_sound()
            return
        column, visible = song.column_at(now, p.speeds), self.visible()
        pressed = self.drag or self.pan or self.erased is not None
        if self.follow_var.get() and not pressed:  # the grid never slides away under a pressed button
            first, end = p.span
            margin = min(visible / 4, 32 * self.scale / self.column_w)  # one Note Block Studio block
            if p.loop and end - first <= visible:  # a whole round fits: hold it still, to edit while it loops
                view = min(max(self.view, end - visible), first)
            elif p.rate > 0 and not self.view <= column < self.view + visible - margin:
                view = column - margin  # page by page, as in Note Block Studio: the next page
            elif p.rate < 0 and not self.view + margin <= column <= self.view + visible:
                view = column - visible + margin  # going back: the page before
            else:
                view = self.view
            if max(song.T_MIN, view) != self.view:
                self.view = max(song.T_MIN, view)
                self.redraw()
        self.canvas.coords("playhead", self.x(column), 0, self.x(column), self.y(song.KEY_MIN) + self.row)
        self.canvas.delete("flash")  # light up the notes of the last 0.12 s, like Note Block Studio
        lo, hi = sorted((now - 0.12 * p.rate, now))
        for _, c, key, _ in p.ahead[bisect_left(p.ahead, (lo,)):bisect_right(p.ahead, (hi, inf))]:
            x, y = self.x(c), self.y(key)
            if x >= self.left:  # not over the key names
                self.canvas.create_rectangle(x, y, x + max(2, self.column_w), y + self.row - 1, outline="#ffffff",
                                             width=2, tags="flash")
        self.show_clock()
        self.after_id = self.root.after(15, self.follow)  # Windows rounds up to its 15.6 ms ticks

    def pause(self):
        """Stop and keep the place: the marker goes where playback got to."""
        if not self.playing:
            return
        column = floor(song.column_at(self.position(), self.playing.speeds) + 1e-6)
        self.stop_sound()
        self.set_marker(column, reveal=True)

    def stop(self):
        """Stop and go back to the start of the song."""
        self.stop_sound()
        self.view = song.T_MIN
        self.set_marker(song.T_MIN)

    def remove_section(self):
        self.section = None
        self.redraw()
        self.replay()

    def to_start(self):
        was_playing = bool(self.playing)
        self.stop()
        if was_playing:
            self.play()

    def to_end(self):
        self.set_marker(self.last_column(), reveal=True)

    def stop_sound(self):
        if not self.playing:
            return
        self.player.stop()
        if self.after_id:
            self.root.after_cancel(self.after_id)
        self.playing = self.after_id = None
        self.play_button.config(text="▶")
        self.canvas.delete("flash")
        self.canvas.coords("playhead", -10, 0, -10, self.y(song.KEY_MIN) + self.row)
        self.show_clock()

    # ---------------------------------------------------------------- files

    def discard_ok(self):
        if not self.doc.dirty:
            return True
        answer = messagebox.askyesnocancel("Unsaved changes", f"Save the changes to {self.name}?")
        return False if answer is None else (not answer or self.save())

    def start_document(self, notes, speeds, name, lengths=None, counts=None):
        self.stop_sound()
        self.doc, self.name, self.path = song.Song(notes, speeds, lengths, counts), name, None
        self.selection, self.section, self.view, self.marker = set(), None, song.T_MIN, song.T_MIN
        if self.instrument_var.get() not in self.instruments():
            self.instrument_var.set(song.NOTE)
        self.changed()
        self.show_sounds()
        self.root.after_idle(lambda: [self.player.open()] + [self.samples(i) for i in {i for _, _, i in self.doc.notes}])
        # ^ the sound card and the song's sounds get ready now, not on the first ▶ or ⏩

    def new(self):
        if self.discard_ok():
            self.start_document((), {}, "new song")

    def open(self, path=None):
        if not self.discard_ok():
            return
        path = path or filedialog.askopenfilename(filetypes=[("Songs", "*.nbs *.mid *.midi"), ("All files", "*.*")])
        if not path:
            return
        try:
            choice = self.ask_import(path) if Path(path).suffix.lower() in (".mid", ".midi") else ({}, {})
            if choice is None:
                return
            notes, speeds, report, lengths, counts = song.load(path, *choice, instruments=self.instruments(in_song=False))
        except Exception as e:
            messagebox.showerror("Cannot open", f"{path}\n\n{e!r}")
            return
        self.start_document(notes, speeds, Path(path).stem, lengths, counts)
        self.remember(path)
        self.message.config(text=f"Opened {Path(path).name}" + "".join(f" · {line}" for line in report))

    def look_for_drops(self):
        """A file dragged from Explorer onto the window opens as with File → Open (the first, if there are several)."""
        if self.drops and not self.root.tk.call("grab", "current", self.root):  # else a question or the import window waits
            path = self.drops[0]
            self.drops.clear()
            self.root.focus_force()  # Explorer is in front: the question or import window comes up over the studio
            self.open(path)
        self.root.after(100, self.look_for_drops)

    def ask_import(self, path):
        """Note Block Studio's MIDI import window: ({(channel, patch): (instrument, octaves)}, {drum note:
        (instrument, key)}, what a double note becomes), or None if cancelled."""
        self.stop_sound()
        importer = self.importer = ImportWindow(self, path)
        self.root.wait_window(importer.top)
        return importer.result

    def save(self, ask=False):
        path = self.path
        if ask or not path:
            stem = self.name if self.name.endswith("(studio)") else f"{self.name} (studio)"
            path = filedialog.asksaveasfilename(initialfile=f"{stem}.nbs", defaultextension=".nbs",
                                                filetypes=[("Note Block Studio", "*.nbs")])
            if not path:
                return False
        try:
            song.save(path, self.doc.notes, self.doc.speeds, self.doc.lengths, self.doc.counts)
        except Exception as e:
            messagebox.showerror("Not saved", f"{path}\n\n{e}")
            return False
        self.path, self.name = Path(path), Path(path).stem
        self.doc.mark_saved()
        self.remember(path)
        self.changed()
        # pynbs, the macro's reader, takes the UTF-8 of a name as cp1252 and refuses a byte that is nothing there
        unreadable = sorted({i for _, _, i in self.doc.notes if _not_cp1252(i.encode("utf-8"))})
        self.message.config(text=f"Saved {self.path}" + (
            f". The music macro 3.1 cannot open it: rename the sound folder {', '.join(unreadable)} to plain letters"
            if unreadable else ""))
        return True

    def save_as(self):
        return self.save(ask=True)

    def export_audio(self):
        """The whole song as a WAV file, with the sounds it plays with here."""
        path = filedialog.asksaveasfilename(initialfile=f"{self.name}.wav", defaultextension=".wav",
                                            filetypes=[("Audio", "*.wav")])
        if not path:
            return
        ahead, samples = self.events(song.T_MIN, inf)
        if not ahead:
            self.message.config(text="Nothing to export: no notes with a sound")
            return
        begins = song.time_of(song.T_MIN, self.doc.speeds) / 100
        try:
            preview.write_wav(path, np.asarray(self.render(self.sounding(ahead, begins), samples)))
        except OSError as e:
            messagebox.showerror("Not exported", f"{path}\n\n{e}")
            return
        self.message.config(text=f"Exported {Path(path)}")

    def recent(self):
        try:
            return [str(p) for p in json.loads(RECENT.read_text(encoding="utf-8"))]
        except (OSError, ValueError, TypeError):
            return []

    def remember(self, path):
        path = str(Path(path).absolute())
        paths = [path] + [p for p in self.recent() if p != path]
        try:
            RECENT.write_text(json.dumps(paths[:8]), encoding="utf-8")
        except OSError:  # a read-only folder: no list, everything else works
            pass
        self.fill_recent()

    def fill_recent(self):
        self.recent_menu.delete(0, "end")
        for path in self.recent():
            self.recent_menu.add_command(label=path, command=lambda path=path: self.open(path))

    # ---------------------------------------------------------------- autosave

    def start_autosave(self):
        """A folder of this window's own, locked while it runs: what is left in an unlocked one came from a crash."""
        self.backup_dir = self.lock = None
        try:
            AUTOSAVE.mkdir(parents=True, exist_ok=True)
            self.backup_dir = Path(tempfile.mkdtemp(prefix=f"{datetime.now():%Y-%m-%d %H-%M} ", dir=AUTOSAVE))
            self.lock = open(self.backup_dir / "lock", "w")  # Windows will not delete a file that is open
        except OSError as e:  # a read-only folder: no autosave, everything else works
            self.message.config(text=f"No autosave: {e}")

    def autosave(self):
        """Copy unsaved changes to this window's autosave folder; once they are saved, or there are none, it goes."""
        if not self.backup_dir:
            return
        state = self.doc.notes, self.doc.speeds, self.doc.lengths, self.doc.counts
        copy = self.backup_dir / f"{self.name}.nbs"
        if not (self.doc.dirty and self.doc.notes):
            copy = self.backed_up = None
        elif state != self.backed_up or not copy.exists():
            song.save(copy, *state)
            self.backed_up = state
        for old in self.backup_dir.glob("*.nbs"):
            if old != copy:
                old.unlink()

    def autosave_tick(self):
        try:
            self.autosave()
        except Exception as e:  # a full disk or anything else: the editing and the next autosave go on
            self.message.config(text=f"Autosave failed: {e}")
        self.autosave_id = self.root.after(AUTOSAVE_EVERY, self.autosave_tick)

    def recover(self):
        """After a crash: offer the newest song a window left in its autosave folder. "No" asks again next time,
        as in Note Block Studio."""
        if not self.backup_dir:
            return
        left = []
        for folder in AUTOSAVE.iterdir():
            if folder == self.backup_dir or not folder.is_dir():
                continue
            try:
                (folder / "lock").unlink(missing_ok=True)
            except OSError:  # its window still runs
                continue
            copies = list(folder.glob("*.nbs"))
            if copies:
                left += copies
            else:  # it closed with nothing unsaved
                shutil.rmtree(folder, ignore_errors=True)
        if not left:
            return
        newest = max(left, key=lambda p: p.stat().st_mtime)
        when = datetime.fromtimestamp(newest.stat().st_mtime)
        if not messagebox.askyesno(
                "Recover", f"BABFT Note Studio closed unexpectedly while you were working on “{newest.stem}” "
                           f"(autosaved {when:%d.%m %H:%M}).\n\nOpen it now?\n\n(No: you will be asked again the next "
                           f"time.)", parent=self.root):
            return
        try:
            notes, speeds, _, lengths, counts = song.load(newest)
        except Exception as e:
            self.message.config(text=f"Cannot recover {newest}: {e!r}")
            return
        self.start_document(notes, speeds, newest.stem, lengths, counts)
        self.doc.mark_unsaved()
        self.autosave()  # this window keeps it safe from now on
        shutil.rmtree(newest.parent, ignore_errors=True)
        self.changed()
        self.message.config(text=f"Recovered {newest.stem}: save it to keep it")

    # ---------------------------------------------------------------- the delays

    def table(self):
        """The delays to build, one per line: number, value, what starts it, when it fires, its notes."""
        lines = ["delay  value (s)  started by    at (s)  notes"]
        for i, d in enumerate(self.delays):
            by = "start button" if d.parent is None else f"delay {d.parent + 1}"
            names = " ".join(song.timing.note_name(k) + ("" if who == song.NOTE else f"[{who}]")
                             for k, who in d.keys) or "-"
            mark = ("  <- NORMAL mode, not Legacy (jet: on for its value)" if d.normal else
                    "  <- branch" if i and d.parent != i - 1 else "")
            lines.append(f"{i + 1:5d}  {d.value / 100:9.2f}  {by:<12}  {d.time / 100:6.2f}  {names}{mark}")
        return "\n".join(lines)

    def show_table(self):
        window = tk.Toplevel(self.root)
        window.title(f"Delay table - {self.name} - set the music delays to Legacy (the jet ones: normal)")
        text = tk.Text(window, width=90, height=32, font=("Consolas", 10))
        bar = ttk.Scrollbar(window, command=text.yview)
        text.config(yscrollcommand=bar.set)
        bar.pack(side="right", fill="y")
        text.pack(fill="both", expand=True)
        text.insert("1.0", self.table() if self.delays else "Empty song")
        text.config(state="disabled")

    def close(self):
        if self.discard_ok():
            self.stop_sound()
            if self.autosave_id:
                self.root.after_cancel(self.autosave_id)
            if self.lock:
                self.lock.close()
                shutil.rmtree(self.backup_dir, ignore_errors=True)  # a clean exit: nothing to recover
            self.root.destroy()
            self.player.close()


class ImportWindow:
    """Note Block Studio's MIDI import window: its options on top, then what each MIDI instrument (channel and patch)
    and each drum becomes. It starts with song.suggest: each part on the note block, moved to the octave where it fits,
    or the game sound that suits a tuneless instrument; drums left out (no game sound is like a drum). The line under
    the options shows at once what the import gives with what is chosen."""
    IGNORE, MIDDLE = "Ignore", 45  # F#12
    OCTAVES = ("-3", "-2", "-1", "0", "+1", "+2", "+3")

    def __init__(self, app, path):
        self.app, self.path, self.result, self.pending = app, path, None, None
        parts, drums = song.midi_parts(path)
        self.choices = [self.IGNORE] + app.instruments()
        self.keys = {song.timing.note_name(k): k for k in range(song.KEY_MAX, song.KEY_MIN - 1, -1)}
        self.top = top = tk.Toplevel(app.root)
        top.title(f"MIDI import: {Path(path).name}")
        top.transient(app.root)
        top.bind("<Map>", lambda e: e.widget is top and top.grab_set())  # the main window waits while it is open
        self.game, self.trim, self.clicks, self.melody, self.reduce = (
            tk.BooleanVar(top, v) for v in (False, True, False, True, False))  # the macro 3.1 leaves game sounds out
        self.doubles = tk.StringVar(top, "merge")
        options = ttk.Frame(top, padding=(10, 8, 10, 4))
        options.pack(fill="x")
        for row, (text, variable, command) in enumerate((("Remove silent parts at beginning", self.trim, None),
                                                         ("Game sounds where they fit (the macro leaves them out)", self.game, self.defaults),
                                                         ("Melody on top", self.melody, None),
                                                         ("Reduce notes", self.reduce, None),
                                                         ("Limit notes at once", self.clicks, None))):
            ttk.Checkbutton(options, text=text, variable=variable, command=command).grid(row=row, column=0, sticky="w")
        ttk.Label(options, text="Same key at the same time:").grid(row=0, column=1, sticky="w", padx=(30, 0))
        for row, (text, value) in enumerate((("Merge", "merge"), ("Move an octave", "spread"), ("Keep all", "keep")), 1):
            ttk.Radiobutton(options, text=text, variable=self.doubles, value=value).grid(
                row=row, column=1, sticky="w", padx=(40, 0))
        self.outcome = ttk.Label(top, padding=(10, 2, 10, 6), font=("Segoe UI", 9, "bold"))
        self.outcome.pack(fill="x")
        for variable in (self.trim, self.clicks, self.melody, self.reduce, self.doubles):
            variable.trace_add("write", self.changed)
        self.tabs = ttk.Notebook(top)
        self.tabs.pack(fill="both", expand=True, padx=8)
        self.canvases, self.buttons, self.looking = [], [], None  # buttons: (▶, instrument, octave or key)
        self.parts = self.table("Instruments", ("Channel", "Patch", "Patch name", "Notes", "Instrument", "Octave"),
                                [((ch, patch), (ch + 1, patch + 1, song.GM[patch], n))
                                 for (ch, patch), n in sorted(parts.items())], self.OCTAVES)
        self.drums = self.table("Percussion", ("Note", "Name", "Notes", "Instrument", "Key"),
                                [(drum, (drum, song.DRUM_NAMES.get(drum, "Unknown"), n))
                                 for drum, n in sorted(drums.items())], list(self.keys))
        bar = ttk.Frame(top, padding=8)
        bar.pack(fill="x")
        for text, command in (("Import", self.finish), ("Cancel", self.cancel), ("Use default", self.use_default)):
            ttk.Button(bar, text=text, command=command).pack(side="right", padx=(6, 0))
        top.bind("<Return>", lambda e: self.finish())
        top.bind("<Escape>", lambda e: self.cancel())
        top.bind("<MouseWheel>", lambda e: self.canvases[self.tabs.index("current")].yview_scroll(
            -1 if e.delta > 0 else 1, "units"))
        top.unbind_class("TCombobox", "<MouseWheel>")  # the wheel scrolls the list, not the choice under it
        top.protocol("WM_DELETE_WINDOW", self.cancel)
        self.defaults()
        top.tk.call("tk::PlaceWindow", top, "widget", app.root)  # Tk's own: over the studio, or mid-screen if hidden

    def table(self, title, headers, rows, values):
        """A tab with one row per (id, cells): the cells, then a choice of instrument and of octave or key, and ▶."""
        outer = ttk.Frame(self.tabs, padding=4)
        self.tabs.add(outer, text=f"{title} ({len(rows)})")
        canvas = tk.Canvas(outer, highlightthickness=0)
        bar = ttk.Scrollbar(outer, orient="vertical", command=canvas.yview)
        canvas.config(yscrollcommand=bar.set)
        bar.pack(side="right", fill="y")
        canvas.pack(side="left", fill="both", expand=True)
        frame = ttk.Frame(canvas)
        canvas.create_window(0, 0, window=frame, anchor="nw")
        frame.bind("<Configure>", lambda e: canvas.config(scrollregion=canvas.bbox("all"), width=e.width,
                                                          height=min(e.height, round(400 * self.app.scale))))
        self.canvases.append(canvas)
        for column, text in enumerate(headers):
            ttk.Label(frame, text=text, font=("Segoe UI", 9, "bold")).grid(row=0, column=column, sticky="w", padx=4)
        chosen = {}
        for row, (ident, cells) in enumerate(rows, 1):
            for column, text in enumerate(cells):
                ttk.Label(frame, text=str(text)).grid(row=row, column=column, sticky="w", padx=4)
            instrument, other = tk.StringVar(self.top), tk.StringVar(self.top)
            for variable in (instrument, other):
                variable.trace_add("write", self.changed)
            for offset, (variable, options, width) in enumerate(((instrument, self.choices, 14), (other, values, 6))):
                ttk.Combobox(frame, textvariable=variable, values=options, width=width, state="readonly").grid(
                    row=row, column=len(cells) + offset, padx=4, pady=1)
            button = ttk.Button(frame, text="▶", width=3, command=lambda i=instrument, o=other: self.listen(i, o))
            button.grid(row=row, column=len(cells) + 2, padx=4)
            self.buttons.append((button, instrument, other))
            chosen[ident] = instrument, other
        return chosen

    def listen(self, instrument, other):
        if instrument.get() != self.IGNORE:
            self.app.audition(instrument.get(), self.keys.get(other.get(), self.MIDDLE))
        self.light()

    def light(self):
        """■ on a ▶ whose sound still rings (a click on it stops it), ▶ again once it ends."""
        if self.looking:
            self.top.after_cancel(self.looking)
        self.looking = None
        if not self.top.winfo_exists():
            return
        rings = self.app.ringing()
        for button, instrument, other in self.buttons:
            button.config(text="■" if (instrument.get(), self.keys.get(other.get(), self.MIDDLE)) in rings else "▶")
        if rings:
            self.looking = self.top.after(50, self.light)

    def defaults(self):
        """The automatic choice for the table, with or without game sounds (song.suggest)."""
        parts, drums = song.suggest(self.path, self.choices, self.game.get())
        for ident, (instrument, octave) in self.parts.items():
            sound, octaves = parts[ident]
            instrument.set(sound or self.IGNORE)
            octave.set(f"{octaves:+d}" if octaves else "0")
        for ident, (instrument, key) in self.drums.items():
            sound, row = drums[ident]
            instrument.set(sound or self.IGNORE)
            key.set(song.timing.note_name(row))

    def use_default(self):
        for variable, value in ((self.game, False), (self.trim, True), (self.clicks, False), (self.melody, True),
                                (self.reduce, False),
                                (self.doubles, "merge")):
            variable.set(value)
        self.defaults()

    def choice(self):
        """song.load's arguments for what is chosen: parts, drums, doubles, trim, clicks, melody, reduce."""
        def picked(table, number):
            return {ident: (None if instrument.get() == self.IGNORE else instrument.get(), number(other.get()))
                    for ident, (instrument, other) in table.items()}
        return (picked(self.parts, int), picked(self.drums, self.keys.get), self.doubles.get(), self.trim.get(),
                self.clicks.get(), self.melody.get(), self.reduce.get())

    def changed(self, *_):
        if self.pending is None:  # once, after all of a change (Use default sets every row)
            self.pending = self.top.after_idle(self.show_outcome)

    def show_outcome(self):
        self.pending = None
        try:
            notes, speeds, _, _, counts = song.load(self.path, *self.choice())
        except Exception as e:  # a row half set; the import itself shows it
            self.outcome.config(text=f"After import: {e!r}")
            return
        places = song.click_places(notes, speeds, counts)[0]
        end = song.time_of(max(c for c, _, _ in notes), speeds) / 100 if notes else 0
        self.outcome.config(text=f"After import: {len(notes) + sum(counts.values()) - len(counts)} notes · too "
                                 f"crowded: {places} place{'s' * (places != 1)} · length {int(end // 60)}:{end % 60:04.1f}")

    def finish(self):
        self.result = self.choice()
        self.close()

    def cancel(self):
        self.close()

    def close(self):
        for job in (self.pending, self.looking):
            if job:
                self.top.after_cancel(job)
        self.top.destroy()


def main():
    try:
        ctypes.windll.shcore.SetProcessDpiAwareness(1)  # sharp text on scaled screens
    except (AttributeError, OSError):
        pass
    root = tk.Tk()
    Studio(root, sys.argv[1] if len(sys.argv) > 1 else None)
    root.mainloop()


if __name__ == "__main__":
    main()
