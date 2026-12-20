"""Makro NBS do Build A Boat For Treasure: łączy bloki nut z delayami (narzędzie 4),
ustawia czasy delayów (narzędzie 6) i naprawia pojedynczy delay. Logika czasów i siatki jest w timing.py.
F5 łapie punkt, F6 start / pauza, F7 stop / anuluj, F8 punkty. Ruch myszy i zapis jak w malarzu.
"""
import pynbs
import logging
import os
import re
from contextlib import contextmanager
from logging.handlers import RotatingFileHandler
import tkinter as tk
from tkinter import filedialog, messagebox, scrolledtext
import ctypes
from ctypes import wintypes
import threading
import keyboard
import math
import time

import checkpoint
import timing
from overlay import Overlay
from guards import Guard, Interrupted
# SendInput mouse flags
MOUSEEVENTF_MOVE = 0x0001
MOUSEEVENTF_LEFTDOWN = 0x0002
MOUSEEVENTF_LEFTUP = 0x0004
MOUSEEVENTF_ABSOLUTE = 0x8000
MOUSEEVENTF_VIRTUALDESK = 0x4000
MOUSEEVENTF_MOVE_NOCOALESCE = 0x2000

# ---------------- Music constants ----------------
NOTE_NAMES = timing.NOTE_NAMES

# ---------------- Globals ----------------
# Note positions and required counts
note_positions = {note: [] for note in NOTE_NAMES}   # captured positions per note name
required_counts = {note: 0 for note in NOTE_NAMES}

# Delay grid: two outer corners of the whole delay grid (top left, bottom right), captured with F5
CORNERS = checkpoint.CORNERS
delay_grid = {corner: None for corner in CORNERS}

# Delay cells in grid order (timing.Cell: value_cs, tick, to; tick None = filler for a gap > 10 s or a repeat pause)
chain = []

is_running = False  # True while a Make Song / Set Delays run is active
target = None       # ("corner"|"note", name) picked by a button for the next F5
dirty_ack = None    # cut-off batch the user was already warned about

# Input steps in frames (frame = 1 / "Lowest expected FPS"). The game takes input once per
# frame; the painter measured that a click held shorter than ~33 ms drops the NEXT click.
WIGGLE_FRAMES = 1   # after each 1 px move, so the game sees the cursor on the target
HOLD_FRAMES = 1     # mouse button held down
KEY_FRAMES = 2      # after a tool key, Ctrl/Shift press or release, paste, Enter
# Set from the GUI in the Tk thread right before a run starts (threads never read Tk vars).
frame_s = 1 / 30
# ms after each note click; the old music+++ default (per delay / per connection terms come on top)
DEFAULT_BASE_WAIT_MS = 100
# ms: a tool opening / each step at the Delay time field and at Unbind block
DEFAULT_TOOL_WAIT_MS, DEFAULT_FIELD_WAIT_MS = 2000, 600
TARGET_BG = "#ffe08a"     # a point button waiting for F5
SELECTED_BG = "#9be29b"   # the selected job
save_id = None        # pending save of changed settings

stop_event = threading.Event()  # F7: stop now
pause_event = threading.Event()  # F6: stop after the current batch / delay value
guard = None          # Guard of the running job: every wait and click goes through it

# Active hotbar tool (1-9). Tracked so equip_tool() only presses a key when the tool actually changes.
current_tool = None

# Windows over the game (created with the GUI)
points_overlay = None   # F8: delay dots and captured points
status_overlay = None   # what the macro is doing, so the player need not leave Roblox
overlay_shown = False
status_text = ""
status_hide_id = None
STATUS_MS = 15000       # a message that is not about a running job goes away after this
target_slots = []       # captures of the picked note the next F5s will set
JOB_TITLES = {"build": "Make Song", "delays": "Set Delays", "paint": "Paint Delays", "fix": "Fix delay",
              "clear": "Clear Song"}
# tick -> NBS keys 33..57 (note blocks) and names of game items ("door wooden F#12"); a jet alone under (tick, n)
notes_by_tick = {}
grid_problem = None     # why the dots can't be placed
shown_dots = []         # the dots F8 draws: tick_positions, or the places of a grid too small for the song
tick_positions = None   # screen position of every delay cell, or None
GRAB_PX = 8             # how close to a dot a press must be
# delay cell index -> (dx, dy) from its computed grid spot, set by dragging the dot
# shortcut: kept by delay number; with Columns empty a song of another length moves the grid under them
dot_moves = {}
grabbed_dot = None      # cell index under the pressed mouse button

# ---------------- Saved state and optional log file (as the painter: under %APPDATA%) ----------------
DATA_DIR = os.environ.get("MUSICNOTE_DATA") or os.path.join(
    os.environ.get("APPDATA") or os.path.expanduser("~"), "BABFT Music Macro")
STATE_PATH = os.path.join(DATA_DIR, "state.json")
LOG_PATH = os.path.join(DATA_DIR, "musicnote.log")
saved = checkpoint.default_state()
state_lock = threading.Lock()  # the worker saves progress while the Tk thread saves the rest
log = logging.getLogger("musicnote")
log.setLevel(logging.INFO)
log.propagate = False
_log_handler = None
song_name = ""

def set_file_logging(enabled):
    """Turn the rotating log file on or off (as in the painter's logging_config)."""
    global _log_handler
    if _log_handler is not None:
        log.removeHandler(_log_handler)
        _log_handler.close()
        _log_handler = None
    if enabled:
        os.makedirs(os.path.dirname(LOG_PATH), exist_ok=True)
        _log_handler = RotatingFileHandler(LOG_PATH, maxBytes=5 * 1024 * 1024, backupCount=2,
                                           encoding="utf-8")
        _log_handler.setFormatter(logging.Formatter("%(asctime)s.%(msecs)03d | %(message)s",
                                                    datefmt="%Y-%m-%d %H:%M:%S"))
        log.addHandler(_log_handler)

# ---------------- Helpers ----------------
def _release_stuck_keys():
    """Release modifier keys that may have been left held after an interrupted operation."""
    for key in ('shift', 'ctrl', 'alt'):
        try:
            keyboard.release(key)
        except Exception:
            pass

def _warn_if_run_active(action_desc):
    """Block edits that would mutate globals a running Make Song / Set Delays
    pass is currently reading (song data, grid, tick positions, capture
    points). Returns True (and logs a message) if a run is active, so the
    caller can bail out without making the change.
    """
    if is_running:
        output_text.insert(tk.END, f"Can't {action_desc} while a run is going. Wait for it to finish (or press F7) first.\n")
        output_text.see(tk.END)
        return True
    return False

def _tk_call_sync(func, timeout=2.0):
    """Run func() on the Tk main thread via root.after and block the calling
    thread until it's finished. Needed for Tk-only operations (like clipboard
    access) that a background thread must never touch directly, but whose
    result the caller needs before it can safely continue (e.g. a paste that
    happens immediately after)."""
    done = threading.Event()
    def _wrapper():
        try:
            func()
        finally:
            done.set()
    root.after(0, _wrapper)
    if not done.wait(timeout):
        raise Interrupted("the app window did not respond (clipboard)")

def _status(text, sticky=False):
    """set_status from any thread."""
    root.after(0, set_status, text, sticky)

def _log(msg):
    """Show a line in the output box; safe from any thread."""
    root.after(0, lambda: (output_text.insert(tk.END, msg), output_text.see(tk.END)))

def equip_tool(n):
    """Press hotbar key n only if it isn't already the active tool.
    Reset current_tool to None at the start of every run so the key is really pressed.
    """
    global current_tool
    if current_tool == n:
        return
    _press(str(n))
    current_tool = n

def _press(key):
    """Press and release a key, then give the game KEY_FRAMES frames to take it."""
    guard.check()
    keyboard.press_and_release(key)
    guard.wait(KEY_FRAMES * frame_s)

def _paste():
    """Ctrl+V with Ctrl down for whole frames around V: sent all at once, the game can miss Ctrl and type the letter."""
    guard.check()
    keyboard.press('ctrl')
    try:
        guard.wait(KEY_FRAMES * frame_s)
        _press('v')
    finally:
        keyboard.release('ctrl')  # also when the guard stops the run
    guard.wait(KEY_FRAMES * frame_s)

def foreground_window():
    user32 = ctypes.windll.user32
    user32.GetForegroundWindow.restype = wintypes.HWND
    hwnd = user32.GetForegroundWindow()
    title = ctypes.create_unicode_buffer(512)
    user32.GetWindowTextW(wintypes.HWND(hwnd), title, len(title))
    return int(hwnd or 0), title.value

def client_bounds(hwnd):
    """Client edges of a window in screen coordinates (as in the painter's windows.py)."""
    user32 = ctypes.windll.user32
    rect = wintypes.RECT()
    origin = wintypes.POINT(0, 0)
    if not (user32.GetClientRect(wintypes.HWND(hwnd), ctypes.byref(rect))
            and user32.ClientToScreen(wintypes.HWND(hwnd), ctypes.byref(origin))):
        raise ctypes.WinError()
    return origin.x, origin.y, origin.x + rect.right, origin.y + rect.bottom

def make_guard(hwnd):
    width, height = get_screen_size()
    return Guard(stop_event, window=hwnd, foreground=foreground_window, bounds=client_bounds,
                 cursor=get_cursor_pos, sleep=time.sleep, clock=time.perf_counter,
                 corners=((0, 0), (width - 1, 0), (0, height - 1), (width - 1, height - 1)))

def get_cursor_pos():
    pt = wintypes.POINT()
    ctypes.windll.user32.GetCursorPos(ctypes.byref(pt))
    return pt.x, pt.y

def get_screen_size():
    sx = ctypes.windll.user32.GetSystemMetrics(0)
    sy = ctypes.windll.user32.GetSystemMetrics(1)
    return sx, sy

def to_absolute_coords(x, y):
    metric = ctypes.windll.user32.GetSystemMetrics  # 76..79: the whole virtual desktop
    return (timing.absolute_coordinate(x, metric(76), max(2, metric(78))),
            timing.absolute_coordinate(y, metric(77), max(2, metric(79))))

def enable_dpi_awareness():
    """Work in physical pixels, so the cursor reads back exactly where it was sent. Before Tk."""
    try:
        ctypes.windll.user32.SetProcessDpiAwarenessContext(ctypes.c_void_p(-4))
    except AttributeError:
        ctypes.windll.user32.SetProcessDPIAware()

SPI_GETMOUSE, SPI_SETMOUSE = 0x0003, 0x0004
SPI_GETMOUSESPEED, SPI_SETMOUSESPEED = 0x0070, 0x0071

@contextmanager
def exact_pointer_motion():
    """Pointer acceleration off for the run, so 1 px of input is 1 px on screen (as the painter)."""
    user32 = ctypes.windll.user32
    old_mouse = (ctypes.c_int * 3)()
    old_speed = ctypes.c_int()
    got_mouse = user32.SystemParametersInfoW(SPI_GETMOUSE, 0, old_mouse, 0)
    got_speed = user32.SystemParametersInfoW(SPI_GETMOUSESPEED, 0, ctypes.byref(old_speed), 0)
    try:
        if got_mouse:
            user32.SystemParametersInfoW(SPI_SETMOUSE, 0, (ctypes.c_int * 3)(0, 0, 0), 0)
        if got_speed:
            user32.SystemParametersInfoW(SPI_SETMOUSESPEED, 0, ctypes.c_void_p(10), 0)
        yield
    finally:
        if got_mouse:
            user32.SystemParametersInfoW(SPI_SETMOUSE, 0, old_mouse, 0)
        if got_speed:
            user32.SystemParametersInfoW(SPI_SETMOUSESPEED, 0, ctypes.c_void_p(old_speed.value), 0)

# ---------------- Layout helpers ----------------
def compute_best_columns(width, height, ticks):
    if ticks <= 0:
        return 1
    max_test = min(ticks, 2000)
    best = 1
    best_score = float("inf")
    for cols in range(1, max_test + 1):
        rows = math.ceil(ticks / cols)
        cell_ratio = (width / cols) / (height / max(rows, 1))
        score = abs(cell_ratio - 1.0)
        if ticks % cols == 0:
            score *= 0.5
        score += 0.00001 * cols
        if score < best_score:
            best_score = score
            best = cols
    return best

# ---------------- Required counts ----------------
def compute_required_counts():
    global required_counts
    req = {}
    for keys in notes_by_tick.values():
        counter = {}
        for key in keys:
            name = timing.note_name(key)
            counter[name] = counter.get(name, 0) + 1
        for name, c in counter.items():
            if c > req.get(name, 0):
                req[name] = c
    required_counts = {**{note: req.pop(note, 0) for note in NOTE_NAMES}, **dict(sorted(req.items()))}  # items last
    for name in required_counts:
        note_positions.setdefault(name, [])
    show_item_buttons()
    refresh_labels()

# ---------------- Mapping / caching (NEW) ----------------
def _count(var):
    """A Cols / Rows field: a positive number, or None for automatic."""
    try:
        value = int(var.get())
    except (ValueError, tk.TclError):
        return None
    return value if value > 0 else None

def _number(var):
    try:
        return float(var.get())
    except (ValueError, tk.TclError):
        return 0.0  # half typed

def update_mapping():
    """Compute the screen position of every delay cell from the two grid corners and the skew."""
    global tick_positions, grid_problem, shown_dots

    tick_positions = None
    grid_problem = None
    shown_dots = []
    top_left, bottom_right = delay_grid["top_left"], delay_grid["bottom_right"]
    if top_left is None or bottom_right is None or not chain:
        return

    width = max(1, abs(bottom_right[0] - top_left[0]))
    height = max(1, abs(bottom_right[1] - top_left[1]))
    count = len(chain)
    rows = _count(rows_var)
    cols = _count(cols_var) or (math.ceil(count / rows) if rows else compute_best_columns(width, height, count))
    rows = rows or math.ceil(count / cols)
    places = cols * rows
    if count > places:
        grid_problem = (f"{cols} x {rows} = {places} places, the song needs {count} delays "
                        f"({math.ceil(count / cols)} rows of {cols})")
    positions = timing.grid_points(top_left, bottom_right, cols, rows, min(count, places),
                                   _number(skew_x_var), _number(skew_y_var))
    for i, (dx, dy) in dot_moves.items():
        if i < len(positions):
            positions[i] = (positions[i][0] + dx, positions[i][1] + dy)
    shown_dots = positions
    if not grid_problem:
        tick_positions = positions

# ---------------- NBS loader ----------------
def load_nbs():
    if _warn_if_run_active("load a new song"):
        return
    file_path = filedialog.askopenfilename(filetypes=[("NBS files", "*.nbs")])
    if file_path:
        load_song(file_path)

def load_song(file_path):
    global chain, song_name, planned

    try:
        mode, repeat = options = chain_var.get(), repeat_var.get()
        song = pynbs.read(file_path)
        tempo = float(song.header.tempo)
        custom = {16 + i: getattr(inst, 'name', '') for i, inst in enumerate(song.instruments)}
        changer_ids = {i for i, name in custom.items() if name == 'Tempo Changer'}
        tempo_changes = {n.tick: n.pitch / 15.0 for n in song.notes if n.instrument in changer_ids}
        keys_by_tick, held, skipped, left_out, jets_out = {}, {}, 0, 0, 0
        for n in song.notes:
            if n.instrument in changer_ids:
                continue
            item = custom.get(n.instrument)  # a game sound (the studio's custom instrument): one item per key row
            if item and notes_only_var.get():
                left_out += 1
                continue
            if not timing.NOTE_MIN <= n.key <= timing.NOTE_MAX:
                skipped += 1
                continue
            if item in timing.HELD and mode == "normal":  # a jet needs a delay beside the line
                jets_out += 1
                continue
            name = f"{item} {timing.note_name(n.key)}" if item else n.key
            if item in timing.HELD:  # the jet sounds while its delay is on: a delay of its own, length in fine pitch
                key = (n.tick, len(held))
                held[key] = n.pitch if timing.DELAY_MIN_CS <= n.pitch <= timing.DELAY_MAX_CS else timing.HOLD_CS
                keys_by_tick[key] = [name]
            else:
                keys_by_tick.setdefault(n.tick, []).append(name)
        new_chain = timing.plan_chain(keys_by_tick, tempo, tempo_changes, held, mode == "normal")
        late = [cs for cs in timing.late_cs(new_chain, tempo, tempo_changes) if cs] if mode == "normal" else []
        straight, branches = len(new_chain), any(c.to is not None for c in new_chain)
        why_empty = _why_empty(new_chain)
        if repeat:
            new_chain = timing.fold_repeats(new_chain, keys_by_tick)
    except Exception as e:
        output_text.insert(tk.END, f"Failed to load NBS file: {e}\n")
        output_text.see(tk.END)
        return

    notes_by_tick.clear()
    notes_by_tick.update(keys_by_tick)
    chain, planned = new_chain, options
    song_name = os.path.basename(file_path)

    compute_required_counts()

    fillers = sum(c.tick is None for c in chain)
    if len(chain) < straight:
        why_empty.append("repeats")
    used = [n if c == 1 else f"{n}x{c}" for n, c in required_counts.items() if c and n in NOTE_NAMES]
    items = [n if c == 1 else f"{n}x{c}" for n, c in required_counts.items() if c and n not in NOTE_NAMES]
    output_text.delete(1.0, tk.END)
    output_text.insert(tk.END, f"Loaded: {song_name}  |  tempo {tempo:g} t/s, {len(tempo_changes)} tempo change(s)\n")
    output_text.insert(tk.END, f"Delay blocks needed: {len(chain)}"
                               f"{f" ({fillers} empty: {', '.join(why_empty)})" if fillers else ''}"
                               f"  |  connections: {sum(len(b.cells) for b in timing.plan_batches(chain, notes_by_tick))}\n")
    if len(chain) < straight:
        output_text.insert(tk.END, f"Repeats: {straight - len(chain)} delays saved ({straight} -> {len(chain)}). "
                                   "Its long delays are the pause while the repeated part plays from the end of the grid; "
                                   "untick Repeats before building if you do not want them.\n")
    elif repeat:
        output_text.insert(tk.END, "Repeats: nothing repeats enough in this song to save delays\n")
    line = all(c.to is None for c in chain)
    if mode == "normal":
        output_text.insert(tk.END, f"Chain: Normal, {'one line left to right, ' if line else ''}" + (
            f"{len(late)} note(s) play up to {max(late) / 100:.2f} s late (too close to the one before); "
            f'pick "{CHAINS["exact"]}" for exact times\n' if late else "every note on time\n"))
    else:
        output_text.insert(tk.END, f"Chain: {CHAINS[mode]}, " + (
            "every note at its exact time\n" if branches else "but this song has none: the same as Normal\n"))
    if not line:
        output_text.insert(tk.END, "Chain the delays left to right as always. These work differently, "
                                   "Make Song links them for you:\n")
        for text in _link_lines():
            output_text.insert(tk.END, f"  {text}\n")
    jets = timing.held_cells(chain)
    if jets:
        output_text.insert(tk.END, f"Jets sound while their delay is on: set these to the normal mode (not Legacy): "
                                   f"delay {_numbers(jets)}\n")
    output_text.insert(tk.END, f"Notes used ({len(used)}): {', '.join(used)}\n")
    if items:
        output_text.insert(tk.END, f"Game items ({len(items)}): {', '.join(items)}\n")
    if jets_out:
        output_text.insert(tk.END, f"Normal chain: {jets_out} jet(s) left out\n")
    if left_out:
        output_text.insert(tk.END, f"Notes only: {left_out} game sound(s) left out\n")
    if skipped:
        output_text.insert(tk.END, f"Skipped {skipped} note(s) outside F#0..F#24\n")
    output_text.insert(tk.END, f"Estimated: build ~{_estimate('build', timing.plan_batches(chain, notes_by_tick)) + _link_estimate(1):.0f} s, "
                               f"set delays ~{_estimate('delays', timing.tool6_groups(chain)):.0f} s\n")

    update_mapping()
    root.after(0, draw_points)
    job_var.set("")  # F6 does nothing until a job button is clicked for this song
    saved["song_path"] = file_path
    refresh_next()
    refresh_colour_window()  # the delay times listed there are the new song's
    save_all()

def _why_empty(plain):
    """Why the chain (before Repeats) has delays without a note: ['start', 'long gap', 'jet'], only those it has."""
    empty = {i for i, cell in enumerate(plain) if cell.tick is None}
    jets = {a for a, b in timing.chain_edges(plain) if isinstance(plain[b].tick, tuple)}
    return [why for why, cells in (("start", empty & {0}), ("long gap", empty - jets - {0}),
                                   ("jet", empty & jets - {0})) if cells]

def _numbers(cells):
    """'2 and 15-24': delay numbers of these cells, runs of consecutive ones as a range."""
    parts, cells = [], sorted(cells)
    while cells:
        end = 0
        while end + 1 < len(cells) and cells[end + 1] == cells[end] + 1:
            end += 1
        parts.append(str(cells[0] + 1) if end == 0 else f"{cells[0] + 1}-{cells[end] + 1}")
        cells = cells[end + 1:]
    return " and ".join(parts)

def _delay_numbers(text):
    """[1, 2, 3, 7] from '1-3, 7' (or '1-3 and 7', as the log writes it). ValueError: not a list of the song's delays."""
    numbers = {}
    for part in re.sub(r"\s*-\s*", "-", text.replace("and", ",").replace(",", " ")).split():
        match = re.fullmatch(r"(\d+)(?:-(\d+))?", part)
        first, last = (int(match[1]), int(match[2] or match[1])) if match else (0, 0)
        if not 1 <= first <= last <= len(chain):
            raise ValueError(part)
        numbers.update(dict.fromkeys(range(first, last + 1)))
    if not numbers:
        raise ValueError("no delay number")
    return list(numbers)

def _link_lines():
    """Where the plan's links differ from a straight line: delays that start more than the next one, and the runs of
    delays that start nothing (the end of the main line and the repeated phrases)."""
    lines, i = [], 0
    while i < len(chain):
        cell = chain[i]
        if cell.to == ():
            end = i
            while end + 1 < len(chain) and chain[end + 1].to == ():
                end += 1
            lines.append(f"delay {_numbers(range(i, end + 1))} -> nothing")
            i = end
        elif cell.to is not None:
            lines.append(f"delay {i + 1} -> {_numbers(cell.to)}")
        i += 1
    return lines

def show_table():
    """Every delay cell with its time and notes (for checking by hand)."""
    if not chain:
        _log("Load a song first.\n")
        return
    lines = ["Delay | Tick | Time (s) | Notes", "-" * 60]
    for i, cell in enumerate(chain):
        names = ", ".join(timing.note_name(k) for k in notes_by_tick.get(cell.tick, []))
        jet = isinstance(cell.tick, tuple)
        tick = "-" if cell.tick is None else str(cell.tick[0] if jet else cell.tick)
        link = "" if cell.to is None else f"  -> {_numbers(cell.to) or 'nothing'}"
        mode = "  (normal mode, not Legacy)" if jet else ""
        lines.append(f"{i + 1:5d} | {tick:>4} | {cell.value_cs / 100:8.2f} | {names or '<empty>'}{link}{mode}")
    output_text.insert(tk.END, "\n".join(lines) + "\n")
    output_text.see(tk.END)

# ---------------- Capture (F5) ----------------
def next_missing():
    for corner in CORNERS:
        if delay_grid[corner] is None:
            return ("corner", corner)
    for note in required_counts:  # the notes, then the game items
        if len(note_positions[note]) < required_counts[note]:
            return ("note", note)
    return None

def _need(note):
    return max(1, required_counts[note])

def _points_left():
    """Corners and note blocks still to capture."""
    return (sum(point is None for point in delay_grid.values())
            + sum(max(0, required_counts.get(note, 0) - len(points)) for note, points in note_positions.items()))

def describe(what):
    kind, name = what
    if kind == "corner":
        return f"{name.replace('_', ' ').title()} corner"
    slot = target_slots[0] if what == target and target_slots else len(note_positions[name])
    need = max(_need(name), slot + 1)
    return f"{name} block {slot + 1} of {need}" if need > 1 else f"{name} block"

def set_target(what):
    """Pick the point the next F5 sets (picking it again cancels). Nothing is deleted."""
    global target, target_slots
    if _warn_if_run_active("recapture a point"):
        return
    if target == what:
        target, target_slots = None, []
    else:
        kind, name = what
        slots = []
        if kind == "note":
            have = len(note_positions[name])
            slots = list(range(have if have < _need(name) else 0, _need(name)))  # full: replace all
        target, target_slots = what, slots
        _log(f"Point at the {describe(what)} in Roblox and press F5.\n")
        set_status(f"Next F5: {describe(what)}")
    refresh_labels()

def points_changed():
    update_mapping()
    draw_points()
    save_all()
    refresh_labels()

def clear_point(what):
    """Forget one point (the X next to a note)."""
    global target
    if _warn_if_run_active("clear a point"):
        return
    kind, name = what
    if kind == "corner":
        delay_grid[name] = None
        forget_moved_dots()
    else:
        note_positions[name] = []
    target = None
    points_changed()
    _log(f"Cleared {name}.\n")

def reset_notes():
    """Reset all notes button: forget every note position (the grid corners stay)."""
    global target
    if _warn_if_run_active("reset the notes"):
        return
    if not messagebox.askyesno("Reset all notes", "Forget the captured position of every note block?",
                               default="no", parent=root):
        return
    for note in note_positions:
        note_positions[note] = []
    target = None
    points_changed()
    _log("All note points reset.\n")

def follow_window(hwnd):
    """Keep the points on the game when the Roblox window moved; ValueError when it was resized."""
    bounds = list(client_bounds(hwnd))
    shift = checkpoint.moved(saved["window_bounds"], bounds)
    saved["window_bounds"] = bounds
    if not shift:
        return
    dx, dy = shift

    def shifted(point):
        return point and (point[0] + dx, point[1] + dy)

    for corner in CORNERS:
        delay_grid[corner] = shifted(delay_grid[corner])
    for note, points in note_positions.items():
        note_positions[note] = [shifted(point) for point in points]
    _log(f"The Roblox window moved: points shifted by {dx:+d}, {dy:+d} px.\n")
    points_changed()

def capture_point(position, window):
    """F5: save the cursor position as the picked point, or as the next missing one."""
    global target, target_slots
    if _warn_if_run_active("capture a point"):
        return
    what = target or next_missing()
    if what is None:
        _log("All points are set. Click a button to set one again.\n")
        set_status("All points are set")
        return
    hwnd, title = window
    if "roblox" in title.lower():
        try:
            follow_window(hwnd)
        except ValueError as e:
            _log(f"Not captured: {e}\n")
            set_status(f"Not captured: {e}")
            return
    kind, name = what
    label = describe(what)
    position = (int(position[0]), int(position[1]))
    if kind == "note":
        slot = target_slots[0] if target and target_slots else len(note_positions[name])
        note_positions[name][slot:slot + 1] = [position]
        if target:
            target_slots = target_slots[1:]
            if not target_slots:
                target = None
    else:
        delay_grid[name] = position
        forget_moved_dots()
        target = None
    points_changed()
    following = target or next_missing()
    _log(f"Saved {label} at {position}.\n")
    set_status(f"Saved {label}\n" + (f"Next F5: {describe(following)}  ·  {_points_left()} left"
                                     if following else "All points set"))

def clear_points():
    global target
    for corner in CORNERS:
        delay_grid[corner] = None
    for note in note_positions:
        note_positions[note] = []
    dot_moves.clear()
    target = None
    saved["window_bounds"] = None

def refresh_labels():
    """Button texts and the "next F5" line."""
    for note, btn in note_buttons.items():
        have, need = len(note_positions[note]), required_counts[note]
        btn.config(text=f"{note}: {have}/{need}" if need else f"{note}: {have}",
                   bg=TARGET_BG if target == ("note", note) else button_bg)
        clear_buttons[note].config(state="normal" if have else "disabled")
    points = [(("corner", c), corner_buttons[c], c.replace("_", " ").title(), delay_grid[c]) for c in CORNERS]
    for what, btn, title, point in points:
        btn.config(text=f"{title}: ({point[0]},{point[1]})" if point else title,
                   bg=TARGET_BG if target == what else button_bg)
    what = target or next_missing()
    job = job_var.get()
    for part, button in (("build", make_song_btn), ("delays", set_delays_btn), ("paint", paint_btn), ("fix", fix_btn),
                         ("clear", clear_btn)):
        button.config(bg=SELECTED_BG if job == part else button_bg)
    if grid_problem:
        line = f"Grid: {grid_problem}"
    elif job:
        line = f"{JOB_TITLES[job]} selected: press F6 in Roblox when ready"
    elif what:
        line = f"Next F5: {describe(what)}"
    else:
        line = "All points set: click Make Song, Set Delays or Paint Delays, then F6"
    hint_var.set("F5 save the point under the mouse · F6 start / pause · F7 stop · F8 show points\n" + line)

@contextmanager
def window_follows():
    """Resize the window by what the change inside needs: Tk stops doing that once the player has resized it. Then move
    it up if its bottom would be below the screen."""
    root.update_idletasks()
    width, height, needed = root.winfo_width(), root.winfo_height(), root.winfo_reqheight()
    by_hand = height > 1 and (width, height) != (root.winfo_reqwidth(), needed)   # 1: not laid out yet
    yield
    root.update_idletasks()
    if root.winfo_reqheight() == needed or root.state() == "zoomed":
        return
    area = wintypes.RECT()   # shortcut: the main screen without its taskbar, ask for the window's own when one is missed
    ctypes.windll.user32.SystemParametersInfoW(0x0030, 0, ctypes.byref(area), 0)  # SPI_GETWORKAREA
    title_bar = root.winfo_rooty() - root.winfo_y()
    room = area.bottom - area.top - title_bar
    new_height = root.winfo_reqheight()
    if by_hand:
        new_height = min(max(new_height, height + new_height - needed), room)   # too low: the log gives up its space
        root.geometry(f"{max(width, root.winfo_reqwidth())}x{new_height}")
    if root.winfo_y() > area.bottom - title_bar - new_height:
        root.geometry(f"+{root.winfo_x()}+{max(area.top, area.bottom - title_bar - new_height)}")

def show_item_buttons():
    """One point button per game item of the loaded song (a game sound on one key row), as for the notes."""
    with window_follows():
        _make_item_buttons()
        if len(note_buttons) > len(NOTE_NAMES):
            frame_items.pack(padx=6, pady=(0, 4))
        else:
            frame_items.pack_forget()  # an emptied frame would keep its old size

def _make_item_buttons():
    for name in [n for n in note_buttons if n not in NOTE_NAMES]:
        note_buttons.pop(name).master.destroy()
        clear_buttons.pop(name)
    for i, name in enumerate(n for n in required_counts if n not in NOTE_NAMES):
        cell = tk.Frame(frame_items)
        cell.grid(row=i // 4, column=i % 4, padx=3, pady=1)
        note_buttons[name] = tk.Button(cell, text=name, width=24, command=lambda n=name: set_target(("note", n)))
        note_buttons[name].pack(side="left")
        clear_buttons[name] = tk.Button(cell, text="✕", width=2, command=lambda n=name: clear_point(("note", n)))
        clear_buttons[name].pack(side="left")

def tool_gui_points():
    """Screen positions of tool 4's Unbind block button and tool 6's Delay time field, worked out
    from the Roblox window; (None, None) until the window is known (first F5 or F6)."""
    bounds = saved["window_bounds"]
    if not bounds:
        return None, None
    left, top, right, bottom = bounds
    return tuple((round(left + x), round(top + y)) for x, y in timing.tool_gui_points(right - left, bottom - top))

def paint_cells():
    """Palette cell (row, number) of every paint group of the song: the player's choice, else the automatic one."""
    return timing.time_colours([value for value, _ in timing.paint_groups(chain)], colour_choice)

def palette_points():
    """Screen positions of the palette colour of every paint group (tool 3), worked out from the Roblox window."""
    left, top, right, bottom = saved["window_bounds"]
    return [(round(left + x), round(top + y))
            for x, y in timing.palette_points(right - left, bottom - top, paint_cells())]

# ---------------- Paint colours: every delay time has its own colour ----------------
colour_choice = {}   # {delay time in cs: (palette row, number)} chosen by the player; the other times are automatic
colour_window = None
colour_list = None   # the Text of the window: one line per delay time of the song
colour_selected = 0  # the line a click on the palette gives its colour to

def valid_colour_choice(choice):
    """True for a {time: [row, number]} dict whose cells all lie on the palette (a saved file may be damaged)."""
    return isinstance(choice, dict) and all(
        str(time).isdigit() and isinstance(cell, list) and len(cell) == 2 and all(isinstance(v, int) for v in cell)
        and 0 <= cell[0] < len(timing.PALETTE_COLOURS) and 0 <= cell[1] < len(timing.PALETTE_COLOURS[cell[0]])
        for time, cell in choice.items())

def set_time_colour(value_cs, row, number):
    """Give the delays of this time another palette colour. False when a run is going."""
    if _warn_if_run_active("change the colours"):
        return False
    colour_choice[value_cs] = (row, number)
    _colours_changed()
    return True

def reset_time_colours():
    if _warn_if_run_active("change the colours"):
        return
    colour_choice.clear()
    _colours_changed()

def _colours_changed():
    schedule_save()
    refresh_progress()  # new colours: the painting is pending again
    refresh_colour_window()

def select_colour_time(index):
    global colour_selected
    colour_selected = index
    refresh_colour_window()

def pick_palette_cell(row, number):
    groups = timing.paint_groups(chain)
    if colour_selected < len(groups):
        set_time_colour(groups[colour_selected][0], row, number)

def refresh_colour_window():
    """List the delay times of the loaded song, each with the colour Paint Delays gives it."""
    if colour_window is None or not colour_window.winfo_exists():
        return
    groups = timing.paint_groups(chain)
    selected = min(colour_selected, max(0, len(groups) - 1))
    colour_list.config(state="normal")
    colour_list.delete("1.0", "end")
    for n, ((value, cells), (row, number)) in enumerate(zip(groups, paint_cells())):
        colour_list.tag_config(f"c{n}", background=timing.PALETTE_COLOURS[row][number])
        colour_list.insert("end", "       ", f"c{n}")  # the swatch
        colour_list.insert("end", f"   {value / 100:.2f} s   {len(cells)} delay{'' if len(cells) == 1 else 's'}\n",
                           "selected" if n == selected else "")
    colour_list.tag_config("selected", background="#cfe3ff")
    if not groups:
        colour_list.insert("end", "Load a song to see its delay times here.")
    colour_list.config(state="disabled")

def show_colours():
    """Window with the delay times of the song, the colour each gets when painted, and the palette to change one."""
    global colour_window, colour_list
    if colour_window is not None and colour_window.winfo_exists():
        colour_window.lift()
        return
    colour_window = window = tk.Toplevel(root)
    window.title("Delay colours")
    window.transient(root)  # an owned window stays above the macro window, also when that one is always on top
    window.geometry(f"+{root.winfo_rootx() + 30}+{root.winfo_rooty() + 30}")
    tk.Label(window, justify="left", text="Paint Delays gives every delay time its own colour, picked to look as "
             "different as possible\n(fast = red ... slow = violet). To change one: click its line, then a colour "
             "in the palette.").pack(anchor="w", padx=8, pady=6)
    body = tk.Frame(window)
    body.pack(fill="both", expand=True, padx=8, pady=(0, 4))
    colour_list = tk.Text(body, width=34, height=16, state="disabled", cursor="arrow")
    scroll = tk.Scrollbar(body, command=colour_list.yview)
    colour_list.config(yscrollcommand=scroll.set)
    scroll.pack(side="left", fill="y")
    colour_list.pack(side="left", fill="both", expand=True)
    colour_list.bind("<Button-1>", lambda e: select_colour_time(int(colour_list.index(f"@{e.x},{e.y}").split(".")[0]) - 1)
                     or "break")
    canvas = tk.Canvas(body, width=330, height=290, highlightthickness=0)
    canvas.pack(side="left", padx=(12, 0))
    for row, colours in enumerate(timing.PALETTE_COLOURS):
        for number, colour in enumerate(colours):
            x = 165 + (number - (len(colours) - 1) / 2) * 24.0
            y = 22 + row * 20.6 * 0.95
            item = canvas.create_oval(x - 11, y - 9, x + 11, y + 9, fill=colour, outline="#444")
            canvas.tag_bind(item, "<Button-1>", lambda e, r=row, n=number: pick_palette_cell(r, n))
    tk.Button(window, text="Default colours", command=reset_time_colours).pack(pady=6)
    refresh_colour_window()
# ---------------- Progress and time left ----------------
def _estimate(part, todo):
    """Seconds the batches (build), colour groups (paint) or value groups (delays) in `todo` take with the current settings."""
    frame = 1 / max(1.0, _number(expected_fps_var))
    if part == "paint":
        return timing.paint_seconds(todo, frame)
    if part == "build":
        return timing.build_seconds(todo, frame, _number(wait_base_var) / 1000, _number(wait_per_delay_var) / 1000,
                                    _number(wait_per_100_conn_var) / 100000)
    return timing.delay_seconds(todo, frame, _number(value_field_wait_var) / 1000, _number(wait_per_delay_var) / 1000)

def _cells_to_link(first):
    """Delays Make Song from number `first` unbinds and links before the notes: those that are not one straight line, and
    those that were not in what the macro built here before (a grid laid again does not mind)."""
    return sorted(set(timing.odd_delays(chain, first - 1)) | {i for i in saved["linked"] if first - 1 <= i < len(chain)})

def _link_estimate(first):
    """Seconds Make Song from delay number `first` takes for those links."""
    odd = _cells_to_link(first)
    if not odd:
        return 0
    counts = [len(odd)] + [len(sources) for sources, _ in timing.link_groups(chain, odd)]
    return timing.link_seconds(counts, 1 / max(1.0, _number(expected_fps_var)),
                               _number(wait_base_var) / 1000, _number(wait_per_delay_var) / 1000,
                               _number(value_field_wait_var) / 1000)

def _delays_plan(first):
    """Set Delays from delay number `first`: value groups, plan id and how many groups are set."""
    plan_id = checkpoint.fingerprint((chain, first))
    entry = saved["progress"].get("delays")
    done = entry["done"] if entry and entry["id"] == plan_id else 0
    return timing.tool6_groups(chain, first - 1), plan_id, done

def _paint_plan():
    """Paint Delays: colour groups, plan id and how many groups are painted."""
    plan_id = checkpoint.fingerprint((chain, "paint", paint_cells()))
    entry = saved["progress"].get("paint")
    return timing.paint_groups(chain), plan_id, (entry["done"] if entry and entry["id"] == plan_id else 0)

def _build_plan(first):
    """Make Song from delay number `first`: steps (batches), plan id and how many steps are connected."""
    batches = timing.plan_batches(chain, notes_by_tick, first - 1)
    # the same steps with other links are another build; a straight line keeps the id that older versions saved
    links = [cell.to for cell in chain]
    plan_id = checkpoint.fingerprint((batches, links) if any(to is not None for to in links) else batches)
    entry = saved["progress"].get("build")
    return batches, plan_id, (entry["done"] if entry and entry["id"] == plan_id else 0)

def refresh_progress(*_):
    if not chain:
        for var in (build_progress_var, delays_progress_var, paint_progress_var):
            var.set("load a song first")
        return
    groups, _, done = _paint_plan()
    if done >= len(groups):
        paint_progress_var.set("done ✓")
    elif done:
        paint_progress_var.set(f"{sum(len(cells) for _, cells in groups[:done])}/{len(chain)} delays painted  ·  "
                               f"~{_estimate('paint', groups[done:]):.0f} s left")
    else:
        paint_progress_var.set(f"{len(chain)} delays  ·  ~{_estimate('paint', groups):.0f} s")
    try:
        first = make_from_var.get()
    except tk.TclError:
        pass  # half typed
    else:
        if not 1 <= first <= len(chain):
            build_progress_var.set(f"type a delay from 1 to {len(chain)}")
        else:
            batches, _, done = _build_plan(first)
            if done >= len(batches):
                build_progress_var.set(f"done ✓ ({len(batches)}/{len(batches)})")
            elif done:
                build_progress_var.set(f"{done}/{len(batches)} done  ·  ~{_estimate('build', batches[done:]):.0f} s left")
            else:
                build_progress_var.set(f"{len(batches)} {'step' if len(batches) == 1 else 'steps'}  ·  "
                                       f"~{_estimate('build', batches) + _link_estimate(first):.0f} s")

    try:
        first = delays_from_var.get()
    except tk.TclError:
        return
    if not 1 <= first <= len(chain):
        delays_progress_var.set(f"type a delay from 1 to {len(chain)}")
        return
    groups, _, done = _delays_plan(first)
    count = len(chain) - first + 1
    if done >= len(groups):
        delays_progress_var.set("done ✓")
        return
    seconds = _estimate("delays", groups[done:])
    if done:
        have = sum(len(cells) for _, cells in groups[:done])
        delays_progress_var.set(f"{have}/{count} delays set  ·  ~{seconds:.0f} s left")
    else:
        what = f"{count} delays" if first == 1 else f"delays {first}-{len(chain)}"
        delays_progress_var.set(f"{what}  ·  ~{seconds:.0f} s")

def _reset_build_progress():
    global dirty_ack
    with state_lock:
        saved["progress"].pop("build", None)
    dirty_ack = None
    save_all()
    refresh_progress()

def _build_finished():
    batches, _, done = _build_plan(1)
    return done >= len(batches)

def _ask_where_to_build():
    """A song that was built (partly) before: continue or start again? False = cancelled."""
    first = make_from_var.get()
    batches, _, done = _build_plan(first)
    total = len(batches)
    if done <= 0:
        entry = saved["progress"].get("build")
        if entry and entry["done"]:  # another song, chain option or first delay
            if not messagebox.askyesno(
                    "Make Song", "Something else was built here before (another song, or other Chain / Repeats options).\n\n"
                    "Is the grid clean now: did you run Clear Song, or is it a new grid? Connecting a pair that is already "
                    "connected REMOVES it.", default="no", parent=root):
                return False
            _reset_build_progress()
        return True
    warning = "Only on a clean grid: connecting a pair that is already connected REMOVES it."
    if done < total:
        answer = messagebox.askyesnocancel(
            "Make Song", f"{done}/{total} steps are connected.\n\nYes: continue\n"
            f"No: start again from delay {first}. {warning}", parent=root)
        if answer is None:
            return False
        if answer:
            return True
    elif not messagebox.askyesno("Make Song", f"This song is already built from delay {first}.\n\nBuild it "
                                 f"again? {warning}", default="no", parent=root):
        return False
    _reset_build_progress()
    return True

# ---------------- Saved state ----------------
def _saved_vars():
    return {"fps": expected_fps_var, "base_ms": wait_base_var,
            "per_delay_ms": wait_per_delay_var, "per_100_conn_ms": wait_per_100_conn_var,
            "tool6_open_ms": delay_tool_wait_var, "value_wait_ms": value_field_wait_var,
            "skew_x": skew_x_var, "skew_y": skew_y_var, "open_tool": open_tool_var, "chain": chain_var, "repeat": repeat_var,
            "always_on_top": always_on_top_var, "log": log_enabled_var, "advanced": advanced_var,
            "dot_size": dot_size_var}

def schedule_save(*_):
    """A setting changed: save it shortly (as the painter, not only at the next run or close)."""
    global save_id
    if save_id is None:
        save_id = root.after(500, flush_save)

def flush_save():
    global save_id
    if save_id is not None:
        root.after_cancel(save_id)
        save_id = None
    save_all()

def save_all():
    """Write points, settings and progress to state.json (Tk thread)."""
    settings = {"paint_colours": {str(time): list(cell) for time, cell in colour_choice.items()},
                "moved_dots": {str(i): list(move) for i, move in dot_moves.items()}}
    for name, var in _saved_vars().items():
        try:
            settings[name] = var.get()
        except tk.TclError:
            pass  # half-typed number: keep the saved one
    try:
        with state_lock:
            saved["corners"] = dict(delay_grid)
            saved["notes"] = {note: list(p) for note, p in note_positions.items() if p}
            saved["cols"], saved["rows"] = _count(cols_var), _count(rows_var)
            saved["settings"].update(settings)
            checkpoint.save_state(STATE_PATH, saved)
    except (OSError, ValueError) as e:
        _log(f"Could not save: {e}\n")

def record_progress(part, done, plan_id, dirty=False):
    """Save how far a job got (worker thread). A failed write stops the run."""
    with state_lock:
        saved["progress"][part] = {"id": plan_id, "done": done, "dirty": dirty}
        checkpoint.save_state(STATE_PATH, saved)
    root.after(0, refresh_progress)

def refresh_next():
    """A newly loaded song starts at delay 1; its saved progress shows in the labels."""
    make_from_var.set(1)
    delays_from_var.set(1)
    refresh_progress()

def restore_state():
    """Bring back what the last session saved (at startup)."""
    global saved
    saved, problem = checkpoint.load_state(STATE_PATH)
    bounds = saved["window_bounds"]
    clear_points()
    saved["window_bounds"] = bounds
    for corner, point in saved["corners"].items():
        delay_grid[corner] = point and tuple(point)
    for note, points in saved["notes"].items():  # a note, or a game item of some song
        note_positions[note] = [tuple(p) for p in points]
    cols_var.set(str(saved["cols"] or ""))
    rows_var.set(str(saved["rows"] or ""))
    for name, var in _saved_vars().items():
        if name in saved["settings"]:
            var.set(saved["settings"][name])
    if chain_var.get() == "repeats":  # the first v3.1 had one choice of three
        chain_var.set("exact")
        repeat_var.set(True)
    if chain_var.get() not in CHAINS:
        chain_var.set("normal")
    saved_colours = saved["settings"].get("paint_colours")  # a damaged one must not cost the saved points
    colour_choice.clear()
    if valid_colour_choice(saved_colours):
        colour_choice.update({int(time): tuple(cell) for time, cell in saved_colours.items()})
    try:  # after cols / rows: setting those forgets the moved dots
        dot_moves.update({int(i): (int(dx), int(dy))
                          for i, (dx, dy) in saved["settings"].get("moved_dots", {}).items()})
    except (AttributeError, TypeError, ValueError, OverflowError):
        pass  # damaged: the dots stay on the grid
    set_always_on_top()
    show_advanced()
    if saved["song_path"]:
        load_song(saved["song_path"])
    update_mapping()
    refresh_labels()
    refresh_progress()
    if problem:
        _log(f"{problem}\nSaved points and progress could not be read. Building again on a "
             "connected grid REMOVES connections.\n")

# ---------------- Overlay ----------------
def dot_radius():
    return min(max(int(_number(dot_size_var)) or 2, 1), 10)  # half typed -> 2

def draw_points():
    """F8: every delay dot and every captured point with its name, over the game."""
    if not overlay_shown:
        return
    marks = [(*delay_grid[corner], label, "cyan")
             for corner, label in (("top_left", "Top Left"), ("bottom_right", "Bottom Right")) if delay_grid[corner]]
    for note, points in note_positions.items():
        marks += [(x, y, f"{note} #{i + 1}" if len(points) > 1 else note, "yellow")
                  for i, (x, y) in enumerate(points)]
    for point, label in zip(tool_gui_points(), ("Unbind block", "Delay time field")):
        if point:
            marks.append((*point, label, "cyan"))
    dots = shown_dots
    xs = [x for x, _ in dots] + [mark[0] for mark in marks]
    ys = [y for _, y in dots] + [mark[1] for mark in marks]
    if not xs:
        points_overlay.hide()
        return
    left, top = int(min(xs)) - 12, int(min(ys)) - 22
    width, height = int(max(xs)) + 120 - left, int(max(ys)) + 12 - top

    canvas = points_overlay.canvas
    canvas.delete("all")
    editing = edit_dots_var.get()
    r = dot_radius()
    for i, (x, y) in enumerate(dots):
        canvas.create_oval(x - left - r, y - top - r, x - left + r, y - top + r, fill="red", outline="",
                           tags=f"dot{i}")
    for x, y, label, colour in marks:
        canvas.create_oval(x - left - 4, y - top - 4, x - left + 4, y - top + 4, outline=colour, width=2)
        for dx, fill in ((1, "black"), (0, colour)):
            canvas.create_text(x - left + 6 + dx, y - top - 10 + dx, text=label, anchor="w", fill=fill,
                               font=("Segoe UI", 9, "bold"))
    points_overlay.show(left, top, width, height, clickable=editing)

def forget_moved_dots():
    if dot_moves:
        _log(f"{len(dot_moves)} moved dot(s) put back on the grid.\n")
        dot_moves.clear()

def toggle_dot_editing():
    """The checkbox: red dots can be dragged while it is ticked."""
    if is_running:  # clickable dots would swallow the macro's own clicks
        edit_dots_var.set(False)
        _warn_if_run_active("move dots")
        return
    if edit_dots_var.get():
        _log("Drag a red dot onto its delay block. Untick the box when you are done.\n")
        if not overlay_shown:
            toggle_overlay()
            return
    draw_points()

def _dot_press(event):
    global grabbed_dot
    grabbed_dot = None
    if tick_positions:  # events only come while the checkbox made the overlay clickable
        def away(i):
            return math.dist(tick_positions[i], (event.x_root, event.y_root))
        nearest = min(range(len(tick_positions)), key=away)
        if away(nearest) <= GRAB_PX:
            grabbed_dot = nearest
            points_overlay.canvas.itemconfig(f"dot{nearest}", fill="lime")  # brighter than the grass

def _dot_drag(event):
    if grabbed_dot is not None:
        r = dot_radius()
        points_overlay.canvas.coords(f"dot{grabbed_dot}", event.x - r, event.y - r, event.x + r, event.y + r)

def _dot_release(event):
    global grabbed_dot
    i, grabbed_dot = grabbed_dot, None
    if i is None or _warn_if_run_active("move dots"):
        return
    x, y = tick_positions[i]
    dx, dy = dot_moves.get(i, (0, 0))
    dot_moves[i] = (dx + round(event.x_root - x), dy + round(event.y_root - y))
    points_changed()
    _log(f"Moved the dot of delay {i + 1}.\n")

def toggle_overlay():
    global overlay_shown
    overlay_shown = not overlay_shown
    if overlay_shown:
        draw_points()
        show_grid_btn.config(text="Hide Points (F8)")
        for warning in _grid_preflight_warnings():  # why delay dots are missing
            set_status(warning.strip())
            _log(f"{warning}\n")
    else:
        points_overlay.hide()
        show_grid_btn.config(text="Show Points (F8)")

def _status_place(width, height):
    """A screen corner that covers no captured point."""
    screen_w, screen_h = get_screen_size()
    points = [p for p in delay_grid.values() if p] + [p for ps in note_positions.values() for p in ps]
    points += [p for p in tool_gui_points() if p] + list(tick_positions or [])
    corners = [(screen_w - width - 16, 40), (16, 40),
               (screen_w - width - 16, screen_h - height - 60), (16, screen_h - height - 60)]
    for x, y in corners:
        if not any(x <= px <= x + width and y <= py <= y + height for px, py in points):
            return x, y
    return corners[0]

def set_status(text, sticky=False):
    """A message over the game (Tk thread). sticky: stays while the job runs."""
    global status_text, status_hide_id
    status_text = text
    if status_hide_id is not None:
        root.after_cancel(status_hide_id)
        status_hide_id = None
    canvas = status_overlay.canvas
    canvas.delete("all")
    for offset, fill in ((1, "black"), (0, "#78f5b6")):
        canvas.create_text(10 + offset, 8 + offset, anchor="nw", text=text, fill=fill,
                           font=("Segoe UI", 11, "bold"))
    box = canvas.bbox("all")
    width, height = (box[2] + 10, box[3] + 8) if box else (420, 60)
    status_overlay.show(*_status_place(width, height), width, height)
    if not sticky:
        status_hide_id = root.after(STATUS_MS, status_overlay.hide)

def on_grid_size_change(*_):
    """Columns or Rows edited: another grid, so the dragged dots no longer belong to it."""
    forget_moved_dots()
    on_grid_change()

def on_grid_change(*_):
    """Cols, Rows or Skew edited: move the dots at once and save."""
    update_mapping()
    draw_points()
    refresh_labels()
    schedule_save()

# ---------------- SendInput wrapper (mouse) ----------------
class MOUSEINPUT(ctypes.Structure):
    _fields_ = [
        ("dx", ctypes.c_long),
        ("dy", ctypes.c_long),
        ("mouseData", ctypes.c_ulong),
        ("dwFlags", ctypes.c_ulong),
        ("time", ctypes.c_ulong),
        ("dwExtraInfo", ctypes.c_void_p)
    ]

class INPUT(ctypes.Structure):
    class _I(ctypes.Union):
        _fields_ = [("mi", MOUSEINPUT)]
    _anonymous_ = ("i",)
    _fields_ = [("type", ctypes.c_ulong), ("i", _I)]

SendInput = ctypes.windll.user32.SendInput

def _send_input_mouse(ax, ay, flags):
    inp = INPUT()
    inp.type = 0  # INPUT_MOUSE
    inp.mi.dx = int(ax)
    inp.mi.dy = int(ay)
    inp.mi.mouseData = 0
    inp.mi.dwFlags = int(flags)
    inp.mi.time = 0
    inp.mi.dwExtraInfo = None
    SendInput(1, ctypes.byref(inp), ctypes.sizeof(inp))

def move_and_click_abs(x, y):
    """Move like the painter, then click: jump onto the target, then 1 px out and back as two
    relative moves, so the game notices the mouse there. Each step lasts a whole frame (1 / FPS).
    """
    x, y = int(round(x)), int(round(y))
    guard.check()
    _send_input_mouse(*to_absolute_coords(x, y),
                      MOUSEEVENTF_MOVE | MOUSEEVENTF_ABSOLUTE | MOUSEEVENTF_VIRTUALDESK)
    for dx in (-1, 1):
        guard.check()
        _send_input_mouse(dx, 0, MOUSEEVENTF_MOVE | MOUSEEVENTF_MOVE_NOCOALESCE)
        guard.wait(WIGGLE_FRAMES * frame_s)  # ends with a check, right before the press
    # Shift Lock (and anything else that holds the cursor) shows as a cursor off its target.
    # shortcut: only seen at the next move, not while waiting
    at = tuple(guard.cursor())
    if at != (x, y):
        raise Interrupted(f"the cursor is at {at}, not at {(x, y)}; is Shift Lock on? "
                          "(Roblox Settings -> Shift Lock Switch: Off)")
    _send_input_mouse(0, 0, MOUSEEVENTF_LEFTDOWN)
    try:
        time.sleep(HOLD_FRAMES * frame_s)
    finally:
        _send_input_mouse(0, 0, MOUSEEVENTF_LEFTUP)


# ---------------- Delay tool automation ----------------

def _put_tool_away(settings, key):
    if settings["open_tool"]:
        _press(key)  # the macro equipped it, so the next start can equip it again

def _hold_key_and_click(key, points):
    """Click every point with `key` held down (Ctrl / Shift multi-select)."""
    guard.check()
    keyboard.press(key)
    try:
        guard.wait(KEY_FRAMES * frame_s)
        for x, y in points:
            move_and_click_abs(x, y)
    finally:
        keyboard.release(key)  # also when the guard stops the run
    guard.wait(KEY_FRAMES * frame_s)


def apply_delay_tool(settings, first=1):
    """Use the in-game delay tool (slot 6, its Delay time field) to set the time of every delay from
    number `first` to the end: one pass per value (timing.tool6_groups), Shift-click to select,
    paste the value.
    """
    global current_tool

    if not chain or tick_positions is None:
        _log("No delay cells or positions; delay tool step skipped.\n")
        return

    delay_field = tool_gui_points()[1]
    set_file_logging(settings["log"])
    if settings["open_tool"]:
        current_tool = None
        equip_tool(6)
        guard.wait(settings["tool6_open_s"])

    groups, plan_id, done = _delays_plan(first)
    if done >= len(groups):
        done = 0  # setting a value again is harmless
    count = len(chain) - first + 1
    have = sum(len(cells) for _, cells in groups[:done])
    _log(f"Delay tool: setting delays {first}-{len(chain)} ({len(groups)} different value(s)).\n")
    log.info("set delays: song=%s delays=%d first=%d values=%d settings=%s",
             song_name, len(chain), first, len(groups), settings)

    for n, (value_cs, cells) in enumerate(groups, 1):
        if n <= done:
            continue
        if pause_event.is_set():
            _put_tool_away(settings, '6')
            _status(f"Paused {have}/{count} delays  ·  F6 resumes")
            _log(f"Paused with {have}/{count} delays set. Press F6 in Roblox to resume.\n")
            return
        left = timing.delay_seconds(groups[n - 1:], frame_s, settings["value_wait_s"], settings["per_delay_ms"] / 1000)
        _status(f"Set Delays  {have}/{count} delays  ·  ~{left:.0f} s left\nF6 pause  ·  F7 stop", sticky=True)
        started = time.perf_counter()
        # Press 6 twice to deselect the previous delays and re-arm the tool
        _press('6')
        _press('6')
        guard.wait(settings["value_wait_s"])

        move_and_click_abs(*tick_positions[cells[0]])
        if len(cells) > 1:
            _hold_key_and_click('shift', [tick_positions[i] for i in cells[1:]])

        # Focus the Delay time field, paste value, press Enter. A step the game has not taken yet costs the value: the delays
        # then keep the game's own 1 s.
        guard.wait(_field_wait(settings, len(cells)))
        move_and_click_abs(*delay_field)
        guard.wait(settings["value_wait_s"])

        value_str = f"{value_cs / 100:.2f}"

        # Clipboard access must go through the main thread (Tk requirement), and it has to
        # FINISH before the paste right below, so this is a blocking dispatch.
        def _set_clipboard(v=value_str):
            root.clipboard_clear()
            root.clipboard_append(v)
        _tk_call_sync(_set_clipboard)

        _paste()
        _press('enter')
        guard.wait(_field_wait(settings, len(cells)))
        # press 6 twice to save and deselect
        _press('6')
        _press('6')

        record_progress("delays", n, plan_id)
        have += len(cells)
        _log(f"Delay tool: applied {value_str} to {len(cells)} delays.\n")
        log.info("group %d/%d value=%s delays=%d first_cell=%d total=%.2fs",
                 n, len(groups), value_str, len(cells), cells[0], time.perf_counter() - started)

    _put_tool_away(settings, '6')
    _status("Delays set")
    root.after(0, job_var.set, "")
    _log("Delays set.\n")


def paint_delays_thread(settings, _first=1):
    """Paint every delay with tool 3 (the palette must be open): one pass per delay time (timing.paint_groups), the
    colour that time gets (timing.time_colours) clicked in the palette, then every delay of that time.
    Always from delay 1; progress is kept per colour.
    """
    global current_tool

    set_file_logging(settings["log"])
    if settings["open_tool"]:
        current_tool = None
        equip_tool(3)
        guard.wait(settings["tool6_open_s"])  # the palette opens like tool 6's window
    colours = palette_points()
    groups, plan_id, done = _paint_plan()
    if done >= len(groups):
        done = 0  # painting again is harmless
    have = sum(len(cells) for _, cells in groups[:done])
    legend = "".join(f"  colour {n}: {value / 100:.2f} s, {len(cells)} delays\n" for n, (value, cells) in enumerate(groups, 1))
    _log(f"Paint Delays: every delay time has its own colour (list in Colours...):\n{legend}")
    log.info("paint delays: song=%s delays=%d groups=%d settings=%s", song_name, len(chain), len(groups), settings)

    for n, (_, cells) in enumerate(groups, 1):
        if n <= done:
            continue
        if pause_event.is_set():
            _put_tool_away(settings, '3')
            _status(f"Paused {have}/{len(chain)} delays  ·  F6 resumes")
            _log(f"Paused with {have}/{len(chain)} delays painted. Press F6 in Roblox to resume.\n")
            return
        left = timing.paint_seconds(groups[n - 1:], frame_s)
        _status(f"Paint Delays  {have}/{len(chain)} delays  ·  ~{left:.0f} s left\nF6 pause  ·  F7 stop", sticky=True)
        move_and_click_abs(*colours[n - 1])
        guard.wait(KEY_FRAMES * frame_s)
        for cell in cells:
            move_and_click_abs(*tick_positions[cell])
        record_progress("paint", n, plan_id)
        have += len(cells)
    _put_tool_away(settings, '3')
    _status("Delays painted")
    root.after(0, job_var.set, "")
    _log("Delays painted.\n")


# ---------------- Play logic ----------------
def _relink_steps(cells):
    """[(delays to select, where to click)]: Unbind block on all these delays at once (their notes go too), then every chain
    link of theirs; delays that start the same one are selected together."""
    return [(cells, tool_gui_points()[0])] + [(sources, tick_positions[b]) for sources, b in timing.link_groups(chain, cells)]

def _field_wait(settings, count):
    """Seconds before and after a click in the tools' panels with this many delays selected (the server's lag grows)."""
    return settings["value_wait_s"] + count * settings["per_delay_ms"] / 1000

def _select_and_click(cells, target, wait_s=0):
    """Tool 4: click the first delay, Ctrl-click the rest, release Ctrl, wait, click the target."""
    move_and_click_abs(*tick_positions[cells[0]])
    if len(cells) > 1:
        _hold_key_and_click('ctrl', [tick_positions[i] for i in cells[1:]])
    if wait_s:
        guard.wait(wait_s)
    move_and_click_abs(*target)

def _run_steps(steps, title, settings, connections):
    """Click through [(delays, target)]. Starting over is safe, as the first step unbinds. False = paused."""
    linked = steps[0][0]
    _remember_links(linked, done=False)
    for n, (cells, target) in enumerate(steps, 1):
        if pause_event.is_set():
            _put_tool_away(settings, '4')
            _status(f"Paused: {title}  {n - 1}/{len(steps)}  ·  F6 starts it over")
            _log(f"Paused: {title}. Press F6 in Roblox to start it over: it is safe to repeat.\n")
            return False
        _status(f"{title}  {n}/{len(steps)}\nF6 pause  ·  F7 stop", sticky=True)
        try:
            if n == 1:  # Unbind block: its button must be there, and the game done, before anything is linked again
                _select_and_click(cells, target, _field_wait(settings, len(cells)))
                guard.wait(_field_wait(settings, len(cells)))
            else:
                _select_and_click(cells, target)
            guard.wait(timing.wait_after_note(settings["base_s"], settings["per_delay_ms"] / 1000,
                                              settings["per_100_conn_ms"] / 100000, len(cells), connections))
        except Interrupted:
            _log(f"{title} was cut off: clear the selection in game (press 4 twice), then start it again "
                 "(safe to repeat).\n")
            raise
    _remember_links(linked, done=True)
    return True

def _remember_links(cells, done):
    """Save which delays have other links than a left to right chain, on both ends of the link (the delay it starts may
    stand past the end of the next, shorter plan): Make Song undoes them when the plan changes.
    Until these cells are done, both their old and new links may stand there."""
    with state_lock:
        left = set(saved["linked"]) - (set(cells) if done else set())
        odd = set(timing.odd_delays(chain)) & set(cells)
        saved["linked"] = sorted(left | odd | {a for a, b in timing.chain_edges(chain) if b in odd})
        checkpoint.save_state(STATE_PATH, saved)


def play_song_thread(settings, first=1):
    """Runs the Make Song build from delay number `first`, one batch (note, capture slot) at a time:
    click the batch's first delay, Ctrl-click the rest, release Ctrl, click the note, wait for the lag.
    Started by toggle_run(), which checked the note captures.
    """
    global current_tool

    current_tool = None  # force real re-equip at start of every new build, ignore stale cache
    batches, plan_id, done = _build_plan(first)
    times = timing.cell_times(chain)
    set_file_logging(settings["log"])
    log.info("make song: song=%s delays=%d batches=%d settings=%s", song_name, len(chain), len(batches), settings)
    if settings["open_tool"]:
        equip_tool(4)
        guard.wait(settings["tool6_open_s"])
    # first the links of repeats and of notes under 0.05 s apart (also of the plan built before), while no note is connected yet: Unbind removes notes too
    odd = _cells_to_link(first) if done == 0 else []
    if odd:
        _log(f"Linking delays (not one straight line now, or before): {_numbers(odd)}\n")
        log.info("link delays: %s", _numbers(odd))
        if not _run_steps(_relink_steps(odd), "Make Song: linking delays", settings, 0):
            return

    for n, batch in enumerate(batches, 1):
        if n <= done:
            continue
        if pause_event.is_set():
            _put_tool_away(settings, '4')
            _status(f"Paused {n - 1}/{len(batches)}  ·  F6 resumes")
            _log(f"Paused before batch {n}/{len(batches)}. Press F6 in Roblox to resume.\n")
            return
        left = timing.build_seconds(batches[n - 1:], frame_s, settings["base_s"],
                                    settings["per_delay_ms"] / 1000, settings["per_100_conn_ms"] / 100000)
        _status(f"Make Song  {n}/{len(batches)}  ·  ~{left:.0f} s left\nF6 pause  ·  F7 stop", sticky=True)
        started = time.perf_counter()
        _log(f"[{n}/{len(batches)}] {batch.note} #{batch.slot + 1}: {len(batch.cells)} delay(s), "
             f"{batch.connections_before} connection(s) already in the build\n")
        record_progress("build", n - 1, plan_id, dirty=True)
        try:
            _select_and_click(batch.cells, note_positions[batch.note][batch.slot])
        except Interrupted:
            _log(f"Batch {n} was cut off: its delays may still be selected. Clear the selection "
                 "in game (press 4 twice) before clicking any delay with tool 4.\n")
            raise
        record_progress("build", n, plan_id)  # the note is clicked
        selected = time.perf_counter() - started
        wait_s = timing.wait_after_note(
            settings["base_s"], settings["per_delay_ms"] / 1000, settings["per_100_conn_ms"] / 100000,
            len(batch.cells), batch.connections_before)
        log.info("batch %d/%d note=%s capture=%d delays=%d connections_before=%d song=%.2f-%.2fs "
                 "select=%.2fs wait=%.2fs", n, len(batches), batch.note, batch.slot + 1, len(batch.cells),
                 batch.connections_before, times[batch.cells[0]], times[batch.cells[-1]], selected, wait_s)
        guard.wait(wait_s)

    _put_tool_away(settings, '4')
    root.after(0, job_var.set, "delays")
    _status("Build done\nTake tool 6, press F6 to set the delays")
    _log("Build done. Set Delays is selected: take tool 6 and press F6.\n")


def clear_song_thread(settings, _first=1):
    """Take every connection off every note with tool 4: click the note, then Unbind block, which removes all of
    that note's links to delays (the delay chain stays). Safe to run again: a note with nothing left is just unbound.
    """
    global current_tool

    current_tool = None
    set_file_logging(settings["log"])
    notes = {}  # (note, capture slot) -> how many delays are connected to it
    for batch in timing.plan_batches(chain, notes_by_tick):
        notes[(batch.note, batch.slot)] = len(batch.cells)
    left = sum(notes.values())
    unbind = tool_gui_points()[0]
    log.info("clear song: song=%s notes=%d connections=%d settings=%s", song_name, len(notes), left, settings)
    if settings["open_tool"]:
        equip_tool(4)
        guard.wait(settings["tool6_open_s"])
    for n, ((note, slot), count) in enumerate(notes.items(), 1):
        if pause_event.is_set():
            _put_tool_away(settings, '4')
            _status(f"Paused {n - 1}/{len(notes)}  ·  F6 starts again")
            _log(f"Paused before note {n}/{len(notes)}. Press F6 to start Clear Song again: it is safe to repeat.\n")
            return
        _status(f"Clear Song  {n}/{len(notes)}\nF6 pause  ·  F7 stop", sticky=True)
        _log(f"[{n}/{len(notes)}] {note} #{slot + 1}: {count} connection(s)\n")
        try:
            move_and_click_abs(*note_positions[note][slot])
            guard.wait(_field_wait(settings, count))
            move_and_click_abs(*unbind)
        except Interrupted:
            _log("Clear Song was cut off: clear the selection in game (press 4 twice), then run it again "
                 "(safe to repeat).\n")
            raise
        guard.wait(timing.wait_after_note(settings["base_s"], settings["per_delay_ms"] / 1000,
                                          settings["per_100_conn_ms"] / 100000, count, left))
        left -= count
    _put_tool_away(settings, '4')
    root.after(0, _reset_build_progress)
    root.after(0, job_var.set, "")
    _status("Song cleared")
    _log("Song cleared: every note is disconnected. Make Song builds it again on this clean grid.\n")


def fix_delay_thread(settings, numbers):
    """Repair these delays with tool 4: select them all, Unbind block removes their notes and chain links, then connect the
    chain and the notes again, many at once. Running it again is safe: it unbinds first.
    """
    global current_tool

    current_tool = None
    set_file_logging(settings["log"])
    cells = sorted(number - 1 for number in numbers)
    batches = timing.plan_batches(chain, notes_by_tick)
    steps = _relink_steps(cells)
    names = []
    for batch in batches:
        hit = sorted(set(cells) & set(batch.cells))
        if hit:
            steps.append((hit, note_positions[batch.note][batch.slot]))
            names.append(batch.note)
    which = _numbers(cells)
    _log(f"Fixing delay {which}: Unbind block, then the chain and the notes: {', '.join(names) or 'none'}\n")
    log.info("fix: song=%s delays=%s notes=%s settings=%s", song_name, which, names, settings)
    if settings["open_tool"]:
        equip_tool(4)
        guard.wait(settings["tool6_open_s"])
    if not _run_steps(steps, "Fix delay", settings, sum(len(b.cells) for b in batches)):
        return
    _put_tool_away(settings, '4')
    root.after(0, job_var.set, "")
    reminder = "\nConnect the start button to delay 1 again by hand" if 0 in cells else ""
    _status(f"Delay {which} fixed{reminder}")
    _log(f"Delay {which} fixed.{reminder}\n")


def _run_job(hwnd, job, open_tool):
    """Run job() under a Guard bound to the Roblox window (worker thread)."""
    global guard
    try:
        guard = make_guard(hwnd)
        with exact_pointer_motion():
            job()
    except Interrupted as e:
        log.info("STOPPED: %s", e)
        _status(f"STOPPED: {e}")
        _log(f"STOPPED: {e}.\n" + ("Put the tool away before the next start.\n" if open_tool else ""))
    except Exception as e:
        log.exception("run stopped by an error")
        _status("Error, run stopped (see the app)")
        _log(f"Error, run stopped: {e!r}\n")

def _grid_preflight_warnings():
    """Shared grid-related checks used by both Make Song and Set Delays.
    Returns a list of warning strings (empty if everything's fine).
    """
    warnings = []

    if None in delay_grid.values():
        warnings.append("  ✗ Delay grid corners not set (Top Left and Bottom Right)")
    elif tick_positions is None and chain:
        warnings.append(f"  ✗ Grid: {grid_problem} (check Cols / Rows)")
    return warnings


def _start_settings():
    """Read and check the timing numbers in the Tk thread and set frame_s for the run.
    Raises ValueError with a message for the player."""
    global frame_s
    try:
        s = {
            "fps": float(expected_fps_var.get()),
            "base_s": float(wait_base_var.get()) / 1000,
            "per_delay_ms": float(wait_per_delay_var.get()),
            "per_100_conn_ms": float(wait_per_100_conn_var.get()),
            "tool6_open_s": float(delay_tool_wait_var.get()) / 1000,
            "value_wait_s": float(value_field_wait_var.get()) / 1000,
        }
    except (tk.TclError, ValueError):
        raise ValueError("Timing settings must be numbers") from None
    if s["fps"] <= 0 or min(s.values()) < 0:
        raise ValueError("FPS must be above 0 and every wait 0 or more")
    frame_s = 1 / s["fps"]
    s["log"] = bool(log_enabled_var.get())
    s["open_tool"] = bool(open_tool_var.get())
    return s


def _problems(job):
    """What stops a job: (warnings, settings, delay number to start from; for Fix the list of delays)."""
    warnings = [] if chain else ["  ✗ No NBS file loaded (or file has no notes)"]
    warnings.extend(_grid_preflight_warnings())
    settings = start = None
    try:
        settings = _start_settings()
    except ValueError as e:
        warnings.append(f"  ✗ {e}")
    try:
        start = (1 if job in ("paint", "clear") else _delay_numbers(fix_delay_var.get()) if job == "fix"
                 else int({"build": make_from_var, "delays": delays_from_var}[job].get()))
    except (ValueError, tk.TclError):
        pass
    number_ok = start is not None and (job == "fix" or 1 <= start <= len(chain))
    if chain and not number_ok:
        warnings.append(f"  ✗ Type a delay number from 1 to {len(chain)}"
                        + (", or several: 1-100,102,103" if job == "fix" else ""))
    if job in ("build", "clear"):
        missing = [f"{note} (have {len(note_positions[note])}/{need})"
                   for note, need in required_counts.items() if len(note_positions[note]) < need]
    elif job == "fix" and number_ok:
        missing = [f"{b.note} block {b.slot + 1}" for b in timing.plan_batches(chain, notes_by_tick)
                   if len(note_positions[b.note]) <= b.slot and not {i - 1 for i in start}.isdisjoint(b.cells)]
    else:
        missing = []
    if missing:
        warnings.append(f"  ✗ Missing note captures: {', '.join(missing)}")
    return warnings, settings, start

def _show_problems(warnings):
    _log("\nCannot start, fix these first:\n" + "\n".join(warnings) + "\n")
    set_status("Not ready:\n" + warnings[0].strip())

def select_job(job):
    """Make Song / Set Delays button: select the job. F6 in Roblox starts it."""
    if is_running:
        _log("A run is already going (F6 pauses, F7 stops).\n")
        return
    warnings = _problems(job)[0]
    if warnings:
        job_var.set("")
        _show_problems(warnings)
        return
    if job == "build" and not _ask_where_to_build():
        job_var.set("")
        return
    # on a half-built song, continuing Make Song afterwards would REMOVE what Fix connected
    if job == "fix" and not _build_finished() and not messagebox.askyesno(
            "Fix delay", "Make Song has not finished in this app.\n\nIs the song fully built in the game? "
            "(Fix on a half-built song, then continuing Make Song, would remove connections.)",
            default="no", parent=root):
        job_var.set("")
        return
    job_var.set(job)
    set_status(f"{JOB_TITLES[job]} ready\nPress F6 when ready  ·  F7 cancels", sticky=True)
    _log(f"{JOB_TITLES[job]} selected. Press F6 in Roblox when ready.\n")
    if job == "paint":
        _log("Hold tool 3 with the colour palette open (hexagons); if you see the colour wheel, click Less first.\n")

def toggle_run(window):
    """F6: start the selected job; while a run is going, pause it."""
    global is_running, dirty_ack
    if is_running:
        pause_event.set()
        set_status("Pausing after this step...", sticky=True)
        _log("F6: pausing after the current batch / delay value.\n")
        return
    job_name = job_var.get()
    if not job_name:
        _log("Click Make Song or Set Delays first.\n")
        set_status("Click Make Song or Set Delays first")
        return
    hwnd, title = window
    if "roblox" not in title.lower():
        _log("Not started: Roblox was not the active window.\n")
        set_status("Not started: Roblox was not the active window")
        return
    warnings, settings, start = _problems(job_name)
    if not warnings:
        try:
            follow_window(hwnd)
        except ValueError as e:
            warnings.append(f"  ✗ {e}")
    if warnings:
        _show_problems(warnings)
        return

    if job_name == "build":
        batches, plan_id, done = _build_plan(start)
        if done >= len(batches):
            _log("This song is already built. Click Make Song to build it again on a clean grid.\n")
            set_status("Already built  ·  click Make Song to build again")
            return
        entry = saved["progress"].get("build")
        if entry and entry.get("dirty") and entry["id"] == plan_id:
            cut_off = (entry["id"], entry["done"])
            if dirty_ack != cut_off:
                dirty_ack = cut_off
                _log(f"Batch {entry['done'] + 1} was cut off: clear the selection in game (press 4 twice) "
                     "FIRST, then start again.\n")
                set_status(f"Batch {entry['done'] + 1} was cut off:\nclear the selection in game, then start again")
                return
        job = play_song_thread
    else:
        job = {"delays": apply_delay_tool, "paint": paint_delays_thread,
               "clear": clear_song_thread}.get(job_name, fix_delay_thread)

    dirty_ack = None
    is_running = True  # set here, so a second F6 pauses instead of starting twice
    edit_dots_var.set(False)
    draw_points()  # click-through again: clickable dots would swallow the macro's clicks
    stop_event.clear()
    pause_event.clear()
    save_all()

    def _worker():
        global is_running
        try:
            _run_job(hwnd, lambda: job(settings, start), settings["open_tool"])
        finally:
            is_running = False

    threading.Thread(target=_worker, daemon=True).start()

# ---------------- GUI ----------------
enable_dpi_awareness()
root = tk.Tk()
root.title("Music macro v3.1")

def _box(title):
    """A titled group of the window."""
    box = tk.LabelFrame(root, text=title)
    box.grid(sticky="ew", padx=6, pady=3)
    return box

def _row(parent):
    frame = tk.Frame(parent)
    frame.pack(fill="x", padx=4, pady=2)
    return frame

def _spin(parent, label, var, to, increment, from_=0, width=6, **options):
    tk.Label(parent, text=label).pack(side="left", padx=(8, 0))
    tk.Spinbox(parent, from_=from_, to=to, increment=increment, width=width, textvariable=var,
               **options).pack(side="left", padx=4)

# Values the window edits (the saved ones are listed in _saved_vars)
cols_var = tk.StringVar()
rows_var = tk.StringVar()
skew_x_var = tk.DoubleVar(value=0.0)
skew_y_var = tk.DoubleVar(value=0.0)
expected_fps_var = tk.IntVar(value=30)      # lowest expected in-game FPS: 1 frame = 1/FPS
open_tool_var = tk.BooleanVar(value=False)  # off: the player already holds tool 3 / 4 / 6
# normal = notes under 0.05 s apart are moved to 0.05 s (no branches, no jets); exact = they branch and play on time
CHAINS = {"normal": "Normal", "exact": "0.01 s notes"}
chain_var = tk.StringVar(value="normal")
repeat_var = tk.BooleanVar(value=False)   # with either chain: a repeated phrase is built once and started from each place
planned = ("normal", False)   # the two options the loaded song's chain was planned with
# the song is planned without its game sounds (items, jets). shortcut: always on and not saved, until they are tested in game
notes_only_var = tk.BooleanVar(value=True)
log_enabled_var = tk.BooleanVar(value=False)
always_on_top_var = tk.BooleanVar(value=False)
advanced_var = tk.BooleanVar(value=False)
wait_base_var = tk.IntVar(value=DEFAULT_BASE_WAIT_MS)  # ms
wait_per_delay_var = tk.DoubleVar(value=3.0)             # ms per delay in the batch (server lag)
wait_per_100_conn_var = tk.DoubleVar(value=10.0)         # ms per 100 connections built (client lag)
delay_tool_wait_var = tk.IntVar(value=DEFAULT_TOOL_WAIT_MS)     # ms: a tool opening (3 / 4 / 6)
value_field_wait_var = tk.IntVar(value=DEFAULT_FIELD_WAIT_MS)   # ms: each step at tool 6's time field and tool 4's Unbind
fix_delay_var = tk.StringVar()
job_var = tk.StringVar(value="")  # selected by a job button; F6 starts it
make_from_var = tk.IntVar(value=1)    # Make Song starts at this delay number
delays_from_var = tk.IntVar(value=1)  # Set Delays starts at this delay number
build_progress_var = tk.StringVar()
delays_progress_var = tk.StringVar()
paint_progress_var = tk.StringVar()

def set_always_on_top():
    root.attributes("-topmost", bool(always_on_top_var.get()))

def show_advanced():
    with window_follows():
        for box in (advanced_frame, *start_at_boxes):
            box.grid() if advanced_var.get() else box.grid_remove()

def plan_option_picked():
    """Another chain, or Repeats on / off: the loaded song is planned again."""
    if _warn_if_run_active("change the chain"):
        chain_var.set(planned[0])
        repeat_var.set(planned[1])
    elif saved["song_path"]:
        load_song(saved["song_path"])

hint_var = tk.StringVar()
tk.Label(root, textvariable=hint_var, anchor="w", justify="left").grid(sticky="ew", padx=6, pady=(6, 0))

# Song and run: load the song, then the three jobs and how far each one got
run_box = _box("Song and run")
tk.Button(run_box, text="Load NBS", width=14, command=load_nbs).grid(row=0, column=0, padx=2, pady=2)
plan_options = tk.Frame(run_box)
plan_options.grid(row=0, column=1, columnspan=2, sticky="w", padx=8)
tk.Label(plan_options, text="Chain:").grid(row=0, column=0)
chain_btns = {}
for mode, what in (("normal", " (left to right)"), ("exact", " (exact)")):
    chain_btns[mode] = tk.Radiobutton(plan_options, text=CHAINS[mode] + what, variable=chain_var, value=mode,
                                      command=plan_option_picked)
    chain_btns[mode].grid(row=0, column=len(chain_btns), padx=(0, 6))
repeat_btn = tk.Checkbutton(plan_options, text="Repeats (fewer delays)", variable=repeat_var, command=plan_option_picked)
repeat_btn.grid(row=0, column=3, padx=(12, 0))
notes_only_btn = tk.Checkbutton(plan_options, text="Notes only (game sounds are not supported yet)", variable=notes_only_var,
                                state="disabled")
notes_only_btn.grid(row=1, column=0, columnspan=4, sticky="w")
buttons = []
start_at_boxes = []  # "start at delay" fields: Advanced only
for line, (part, title, progress_var, from_var) in enumerate((("build", "Make Song", build_progress_var, make_from_var),
                                                             ("delays", "Set Delays", delays_progress_var, delays_from_var),
                                                             ("paint", "Paint Delays", paint_progress_var, None)), 1):
    button = tk.Button(run_box, text=title, width=14, command=lambda p=part: select_job(p))
    button.grid(row=line, column=0, padx=2, pady=2)
    buttons.append(button)
    tk.Label(run_box, textvariable=progress_var, width=30, anchor="w").grid(row=line, column=1, padx=8)
    if from_var is not None:
        box = tk.Frame(run_box)
        box.grid(row=line, column=2, sticky="w")
        _spin(box, "start at delay", from_var, 100000, 1, from_=1)
        start_at_boxes.append(box)
make_song_btn, set_delays_btn, paint_btn = buttons
tk.Button(run_box, text="Colours...", command=show_colours).grid(row=3, column=2, padx=2, sticky="w")
button_bg = make_song_btn.cget("bg")

output_text = scrolledtext.ScrolledText(root, width=90, height=8, wrap="word")
output_text.grid(sticky="nsew", padx=6, pady=4)
root.columnconfigure(0, weight=1)
root.rowconfigure(output_text.grid_info()["row"], weight=1)  # only the log takes or gives up space

# Points: the two grid corners, the grid size, and one button per note
points_box = _box("Points: click a button, put the mouse on that spot in the game, press F5")
corners_row = _row(points_box)
corner_buttons = {}
for corner in CORNERS:
    corner_buttons[corner] = tk.Button(corners_row, width=22, command=lambda c=corner: set_target(("corner", c)))
    corner_buttons[corner].pack(side="left", padx=2)
grid_row = _row(points_box)
for label, var in (("Columns", cols_var), ("Rows", rows_var)):
    tk.Label(grid_row, text=label).pack(side="left", padx=(8, 0))
    tk.Entry(grid_row, textvariable=var, width=5).pack(side="left", padx=4)
for label, var in (("Skew X", skew_x_var), ("Skew Y", skew_y_var)):
    _spin(grid_row, label, var, 0.5, 0.01, from_=-0.5, format="%.2f")
show_grid_btn = tk.Button(grid_row, text="Show Points (F8)", width=16, command=toggle_overlay)
show_grid_btn.pack(side="left", padx=8)
frame_notes = tk.Frame(points_box)
frame_notes.pack(padx=6, pady=(2, 4))
note_buttons = {}
clear_buttons = {}  # the X next to each note: reset only that note
for i, note in enumerate(NOTE_NAMES):
    cell = tk.Frame(frame_notes)
    cell.grid(row=i // 7, column=i % 7, padx=3, pady=1)
    note_buttons[note] = tk.Button(cell, text=note, width=9, command=lambda n=note: set_target(("note", n)))
    note_buttons[note].pack(side="left")
    clear_buttons[note] = tk.Button(cell, text="✕", width=2, command=lambda n=note: clear_point(("note", n)))
    clear_buttons[note].pack(side="left")
reset_notes_btn = tk.Button(frame_notes, text="Reset all notes", command=reset_notes)
reset_notes_btn.grid(row=3, column=4, columnspan=3, sticky="ew", padx=3, pady=1)  # the free cells after F#24
frame_items = tk.Frame(points_box)  # the song's game items (show_item_buttons)

# Settings
settings_box = _box("Settings")
options_row = _row(settings_box)
_spin(options_row, "Lowest FPS in game", expected_fps_var, 240, 5, from_=5, width=5)
tk.Checkbutton(options_row, text="Press tool key (3 / 4 / 6) at start", variable=open_tool_var).pack(side="left", padx=(12, 0))
tk.Checkbutton(options_row, text="Always on top", variable=always_on_top_var,
               command=set_always_on_top).pack(side="left", padx=(8, 0))
tk.Checkbutton(options_row, text="Save log file", variable=log_enabled_var).pack(side="left", padx=(8, 0))
tk.Checkbutton(options_row, text="Advanced options", variable=advanced_var,
               command=show_advanced).pack(side="left", padx=(8, 0))

# Advanced: waits, and repairing a delay
advanced_frame = _box("Advanced")  # show_advanced
waits_box = tk.LabelFrame(advanced_frame, text="Make Song: wait after each note click = base + per delay + per 100 connections")
waits_box.pack(fill="x", padx=4, pady=2)
_spin(waits_box, "Base (ms)", wait_base_var, 30000, 10)
_spin(waits_box, "+ per delay in the batch (ms)", wait_per_delay_var, 100, 0.5)
_spin(waits_box, "+ per 100 built connections (ms)", wait_per_100_conn_var, 1000, 1, width=5)
tool_box = tk.LabelFrame(advanced_frame, text="Set Delays (tool 6) and Unbind block (tool 4)")
tool_box.pack(fill="x", padx=4, pady=2)
_spin(tool_box, "Wait for a tool to open (ms)", delay_tool_wait_var, 10000, 100)
_spin(tool_box, "Wait at each time field / Unbind step (ms)", value_field_wait_var, 10000, 10)
repair_box = tk.LabelFrame(advanced_frame, text="Repair")
repair_box.pack(fill="x", padx=4, pady=2)
fix_row = _row(repair_box)
tk.Label(fix_row, text="Delays").pack(side="left", padx=(8, 0))
fix_entry = tk.Entry(fix_row, textvariable=fix_delay_var, width=24)
fix_entry.pack(side="left", padx=4)
fix_entry.bind("<Return>", lambda e: select_job("fix"))
fix_btn = tk.Button(fix_row, text="Fix delay", width=10, command=lambda: select_job("fix"))
fix_btn.pack(side="left", padx=2)
tk.Label(fix_row, text="e.g. 1-100,102,103: builds their links again", fg="gray40").pack(side="left", padx=8)
clear_row = _row(repair_box)
clear_btn = tk.Button(clear_row, text="Clear Song", width=10, command=lambda: select_job("clear"))
clear_btn.pack(side="left", padx=(8, 2))
tk.Label(clear_row, text="unbinds every note from its delays (the delays stay)", fg="gray40").pack(side="left", padx=8)
tk.Button(clear_row, text="Show delay table", command=show_table).pack(side="right", padx=4)

edit_dots_var = tk.BooleanVar(value=False)  # not saved: every start is click-through
edit_row = _row(points_box)
edit_dots_btn = tk.Checkbutton(edit_row, text="Move red dots with the mouse", variable=edit_dots_var,
                               command=toggle_dot_editing)
edit_dots_btn.pack(side="left", padx=(8, 0))
dot_size_var = tk.IntVar(value=2)  # radius of the red dots, px
_spin(edit_row, "Dot size", dot_size_var, 10, 1, from_=1, width=3)
tk.Label(edit_row, text="drag a dot onto its block; setting a corner again resets them",
         fg="gray40").pack(side="left", padx=8)
edit_row.pack_configure(before=frame_notes)

points_overlay = Overlay(root)
for _event, _handler in (("<ButtonPress-1>", _dot_press), ("<B1-Motion>", _dot_drag),
                         ("<ButtonRelease-1>", _dot_release)):
    points_overlay.canvas.bind(_event, _handler)
status_overlay = Overlay(root)


def on_close():
    """Cleanly close the app and unhook global keyboard listeners."""
    stop_event.set()
    flush_save()
    _release_stuck_keys()  # the worker thread dies with the app, maybe while holding a key
    try:
        keyboard.unhook_all()
    except Exception:
        pass
    root.destroy()

root.protocol("WM_DELETE_WINDOW", on_close)

# ---------------- Register keyboard handlers ----------------

# Like the painter: F5/F6/F8 act when released (no auto-repeat), F7 as soon as it is pressed.
# The callbacks run on the keyboard thread; the work is done on the Tk thread.
def _on_f5(e=None):
    root.after(0, capture_point, get_cursor_pos(), foreground_window())

def _on_f6(e=None):
    root.after(0, toggle_run, foreground_window())

def _cancel_pending(was_running):
    """F7: drop a picked point; while idle also unselect the job."""
    global target
    target = None
    if not was_running and job_var.get():
        job_var.set("")
        set_status("Cancelled")
    refresh_labels()

def _on_f7(e=None):
    # Only set the flag: releasing Ctrl/Shift here, under a running click, could turn it into a
    # plain connecting click. The worker releases its own keys when the guard stops it.
    global current_tool
    stop_event.set()
    current_tool = None
    root.after(0, _cancel_pending, is_running)
    _log("F7 pressed, stopping.\n")

def _toggle_grid_hotkey():
    if not is_running:  # a new overlay window could take the focus away from Roblox
        toggle_overlay()

def _on_f8(e=None):
    root.after(0, _toggle_grid_hotkey)

keyboard.on_release_key("f5", _on_f5)
keyboard.on_release_key("f6", _on_f6)
keyboard.on_press_key("f7", _on_f7)
keyboard.on_release_key("f8", _on_f8)

for var in (cols_var, rows_var):
    var.trace_add("write", on_grid_size_change)
dot_size_var.trace_add("write", lambda *_: draw_points())
for var in (skew_x_var, skew_y_var):
    var.trace_add("write", on_grid_change)
for var in _saved_vars().values():
    var.trace_add("write", schedule_save)
job_var.trace_add("write", lambda *_: refresh_labels())
for var in (make_from_var, delays_from_var, expected_fps_var, wait_base_var, wait_per_delay_var,
            wait_per_100_conn_var, value_field_wait_var):
    var.trace_add("write", refresh_progress)
refresh_labels()
refresh_progress()
show_advanced()

if __name__ == "__main__":
    restore_state()
    root.mainloop()
