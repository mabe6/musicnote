# nbs_overlay_clicker_fixed.py
# Optimized + fixes for: heavy-grid lag (e.g. 76x56) and clicking while overlay hidden
# - Precomputes tick screen coordinates (homography + skew) once when grid/settings change
# - Caches tick_positions so play loop does O(1) lookups when clicking delay cells
# - Redraws overlay only when parameters actually change (overlay_dirty flag)
# - Overlay can be hidden but mapping remains available for playback
# - Minor micro-optimizations in update loop to avoid repeated expensive work
#
# PATCH NOTES (previous revision):
# - Fixed F6 arbiter: capture_delay_tool_pos() now shares capturing_grid_corner
#   with capture_grid_corner() so only one F6 request can be pending at a time.
#   The flag is set SYNCHRONOUSLY in the calling thread before the capture
#   thread starts, closing a race condition where clicking two corner/delay
#   buttons back-to-back could start two overlapping F6 waits that both
#   captured the same press. F6 waits also time out after 20s and reset
#   themselves automatically (no manual "Cancel" button needed).
# - Delay tool (Tool 6) timing: named constants (DELAY_TOOL_SELECT_GAP,
#   DELAY_TOOL_UI_FOCUS_WAIT, DELAY_TOOL_APPLY_GAP), fixed (not UI-adjustable,
#   since these are rarely tuned).
# - play_song_thread(): final per-slot wait after connecting a note is a flat
#   move_to_delay_var ms wait (doesn't scale with per_note_penalty_var).
# - "Tool 6 UI open delay (s)" control hidden from the UI (kept internally
#   with its original default).
# - Restored bottom UI section: Minimize on play, Set Delays button, Play
#   Song button, Always on top checkbox, and the on_close/WM_DELETE_WINDOW
#   handler.
#
# PATCH NOTES (this revision):
# - Double-click / re-click race on Make Song and Set Delays: is_building /
#   is_setting_delays are now set SYNCHRONOUSLY in play_song()/run_set_delays()
#   before the 5s countdown thread even starts (previously they were only set
#   once the countdown finished), so a second click during the countdown can
#   no longer sneak past the guard and start a second overlapping run. Same
#   race shape as the earlier F6 fix.
# - Mid-run mutation guard (_warn_if_run_active): loading a new song,
#   resetting note captures, recapturing a grid corner or the Delay Timer UI,
#   and changing Cols/Rows/Skew are now all blocked while Make Song or Set
#   Delays is actively running, since they mutate globals a running
#   background thread is reading (song data, grid, tick positions).
# - Overlay geometry drift: recapturing a grid corner while the overlay is
#   shown now fully recreates the overlay window (repositions + resizes it),
#   instead of only redrawing dots inside the old window rect.
# - Cross-thread Tkinter calls: play_song_thread() and apply_delay_tool() now
#   route ALL output_text.insert() calls through root.after(0, ...) via a
#   small _log() helper, instead of calling the Tk widget directly from a
#   background thread. compute_required_counts() also now updates note
#   button labels via root.after(0, ...), since it's called from
#   play_song_thread(). Clipboard access in apply_delay_tool() now goes
#   through a blocking _tk_call_sync() dispatch to the main thread (has to
#   finish before the paste that immediately follows it).
# - First delay block off-by-one: apply_delay_tool() now computes the first
#   delay block's gap the same way the load_nbs() preview table does
#   (tick + 1, not tick), so the number shown when a song loads matches what
#   actually gets typed into the in-game delay tool.
# - Renamed "tempo tool" / "Tempo UI" terminology (which only ever referred
#   to the in-game Tool 6 / Delay Timer UI, not the song's actual tempo) to
#   "delay tool" / "Delay Timer UI" throughout, since "tempo" only means
#   anything in the NBS/BPM sense. Also applied the earlier label renames:
#   "Dot:" -> "Overlay dot size (px):", "Tempo round:" -> "Delay rounding:",
#   "Capture Tempo UI" -> "Capture Delay Timer UI".
# - load_nbs() now catches a bad/corrupt .nbs file instead of throwing an
#   unhandled exception.

import pynbs
import bisect
import os
import tkinter as tk
from tkinter import filedialog, scrolledtext
import ctypes
from ctypes import wintypes
import threading
import keyboard
import math
import numpy as np
import time
import random
# ---------------- Windows constants ----------------
GWL_EXSTYLE = -20
WS_EX_LAYERED     = 0x00080000
WS_EX_TRANSPARENT = 0x00000020
WS_EX_TOOLWINDOW  = 0x00000080

# SendInput mouse flags
MOUSEEVENTF_MOVE = 0x0001
MOUSEEVENTF_LEFTDOWN = 0x0002
MOUSEEVENTF_LEFTUP = 0x0004
MOUSEEVENTF_ABSOLUTE = 0x8000

# ---------------- Music constants ----------------
NOTE_NAMES = [
    "F#0", "G1", "G#2", "A3", "A#4", "B5",
    "C6", "C#7", "D8", "D#9", "E10", "F11",
    "F#12", "G13", "G#14", "A15", "A#16", "B17",
    "C18", "C#19", "D20", "D#21", "E22", "F23", "F#24"
]
NOTE_MIN = 33
NOTE_MAX = 57

# ---------------- Globals ----------------
# Note positions and required counts
note_positions = {note: [] for note in NOTE_NAMES}   # captured positions per note name
required_counts = {note: 0 for note in NOTE_NAMES}

# Delay grid configuration
delay_grid = {"top_left": None, "bottom_right": None}

# Active (non-empty) ticks compression mapping:
# - active_ticks: list of original tick indices that contain at least one note
# - active_tick_index: maps original tick -> compressed index in active_ticks
active_ticks = []
active_tick_index = {}

is_building = False  # True while a Make Song run (countdown + play_song_thread) is active
is_setting_delays = False  # True while a Set Delays run (countdown + apply_delay_tool) is active

# Delay tool support (the in-game Tool 6 / Delay Timer UI)
# - delay_tool_pos: screen position of the in-game Delay Timer UI (input/apply)
delay_tool_pos = None

# Fixed (non-UI) timing constants for the Tool 6 (delay tool) automation.
# These are rarely tuned, so they're kept as plain constants rather than
# cluttering the control panel with Spinboxes.
DELAY_TOOL_SELECT_GAP = 0.06     # between each delay-block click while multi-selecting
DELAY_TOOL_UI_FOCUS_WAIT = 0.6   # before clicking the Delay Timer UI field
DELAY_TOOL_APPLY_GAP = 0.08      # after paste+enter, before pressing 6 to save/deselect
SELECT_CLICK_GAP = 0.015    # gap between clicks while selecting delay ticks / clicking the note (Make Song)

# Active hotbar tool (1-9). Tracked so equip_tool() only presses a key when the tool actually changes.
current_tool = None

# Armed note (single): name of the note currently armed, or None
armed_note = None

# Lock to protect armed_note and note_positions changes
armed_lock = threading.Lock()

# Flag used to indicate we're currently waiting for a grid corner (so armed handler ignores F6)
# Shared by capture_grid_corner() AND capture_delay_tool_pos() so only one
# F6 capture request can be "in flight" at any given time.
capturing_grid_corner = False

# Overlay-related globals
overlay_window = None
overlay_canvas = None
overlay_transparent_supported = False
song_ticks = 0
overlay_shown = False
columns_override = None
rows_override = None
notes_by_tick = {}
tempo = 0.0
tempo_changes = {}  # tick -> t/s; built from "Tempo Changer" custom instrument notes
tempo_change_ticks_sorted = []  # sorted(tempo_changes.keys()), rebuilt on load, for fast range queries
stop_play = False
last_overlay_mapping = None
# Precomputed tick absolute positions (len = song_ticks) or None
tick_positions = None
# Dirty flag: set True when mapping/visuals need redraw
overlay_dirty = True
# Keep last-drawn params to avoid redrawing unchanged overlay
_last_drawn_params = None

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
    if is_building or is_setting_delays:
        output_text.insert(tk.END, f"Can't {action_desc} while Make Song / Set Delays is running. Wait for it to finish (or press F7) first.\n")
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
    done.wait(timeout)

def _interruptible_sleep(seconds, chunk=0.05):
    """Sleep in small increments, returning EARLY if stop_play (F7) gets set
    partway through. Used for the longer waits inside the automation loops
    (Tool 6 UI open delay, Delay Timer UI focus wait, post-connect wait) so
    F7 actually takes effect within a fraction of a second instead of the
    thread finishing whatever multi-second sleep it happened to be in.
    """
    end = time.time() + max(0.0, seconds)
    while time.time() < end:
        if stop_play:
            return
        time.sleep(min(chunk, max(0.0, end - time.time())))

def equip_tool(n):
    """Press hotbar key n only if it isn't already the active tool.
    Resets current_tool to None on F7 stop so the next call always re-equips.
    """
    global current_tool
    if current_tool == n:
        return
    try:
        keyboard.press_and_release(str(n))
        time.sleep(0.05)
        current_tool = n
    except Exception:
        pass

def get_cursor_pos():
    pt = wintypes.POINT()
    ctypes.windll.user32.GetCursorPos(ctypes.byref(pt))
    return pt.x, pt.y

def key_to_note_name(key):
    if NOTE_MIN <= key <= NOTE_MAX:
        return NOTE_NAMES[key - NOTE_MIN]
    return f"Unknown({key})"

def instrument_to_name(inst):
    return {0:"Piano",1:"Bass Drum",2:"Snare Drum",3:"Click",
            4:"Guitar",5:"Flute",6:"Bell",7:"Chime",
            8:"Xylophone",9:"Iron Xylophone",10:"Cow Bell",
            11:"Didgeridoo",12:"Bit",13:"Banjo",14:"Pling"}.get(inst, f"Unknown({inst})")

def get_tempo_at(tick):
    """Return effective tempo in t/s at the given tick.
    Falls back to base header tempo if no Tempo Changer notes exist before this tick.
    """
    if not tempo_changes:
        return tempo
    current = tempo
    for t in sorted(tempo_changes):
        if t <= tick:
            current = tempo_changes[t]
        else:
            break
    return current if current > 0 else tempo

def _delay_across_range(start_excl, end_incl):
    """Seconds elapsed across ticks (start_excl+1 .. end_incl) inclusive,
    correctly splitting the range at any Tempo Changer point that falls
    inside it. Needed because active_ticks only tracks ticks with real
    notes -- a tempo-change note sitting on an EMPTY tick in between two
    real notes still has to change the price of part of that gap, not the
    whole gap. Uses bisect over tempo_change_ticks_sorted so the cost is
    proportional to the number of tempo changes actually inside this range,
    not the number of ticks in it (matters for songs with lots of them).
    start_excl=-1 means "from the very start of the song".
    """
    if end_incl < start_excl + 1:
        return 0.0
    cursor = start_excl + 1
    current_bpm = get_tempo_at(cursor)
    total = 0.0
    idx = bisect.bisect_right(tempo_change_ticks_sorted, cursor)
    while idx < len(tempo_change_ticks_sorted) and tempo_change_ticks_sorted[idx] <= end_incl:
        cp = tempo_change_ticks_sorted[idx]
        length = cp - cursor
        if length > 0:
            total += (length / current_bpm) if current_bpm > 0 else (length / tempo if tempo > 0 else 0.0)
        cursor = cp
        new_bpm = tempo_changes.get(cp, current_bpm)
        current_bpm = new_bpm if new_bpm > 0 else current_bpm
        idx += 1
    length = end_incl - cursor + 1
    if length > 0:
        total += (length / current_bpm) if current_bpm > 0 else (length / tempo if tempo > 0 else 0.0)
    return total

def quantize_delay_to_step(value, step=0.01, minimum=0.05):
    """Quantize a delay (seconds) to the given step using current round mode.

    - step: game resolution (0.01 seconds)
    - minimum: smallest allowed value in game (0.05 seconds)
    Mode is controlled by round_mode_var ("up" or "down").
    """
    # Non-positive delays don't need a block
    if value <= 0:
        return 0.0
    try:
        mode = round_mode_var.get()
    except Exception:
        mode = "down"
    if step <= 0:
        q_val = value
    else:
        ratio = value / step
        if mode == "up":
            q = math.ceil(ratio)
        else:
            q = math.floor(ratio)
        q_val = q * step
    # Enforce minimum if any delay is needed
    if 0.0 < q_val < minimum:
        q_val = minimum
    return max(0.0, q_val)

def make_window_clickthrough(tk_window):
    try:
        hwnd = wintypes.HWND(ctypes.windll.user32.GetParent(tk_window.winfo_id()))
        if not hwnd:
            hwnd = wintypes.HWND(tk_window.winfo_id())
        ex_style = ctypes.windll.user32.GetWindowLongW(hwnd, GWL_EXSTYLE)
        new_style = ex_style | WS_EX_LAYERED | WS_EX_TRANSPARENT | WS_EX_TOOLWINDOW
        ctypes.windll.user32.SetWindowLongW(hwnd, GWL_EXSTYLE, new_style)
    except Exception:
        pass

def get_screen_size():
    sx = ctypes.windll.user32.GetSystemMetrics(0)
    sy = ctypes.windll.user32.GetSystemMetrics(1)
    return sx, sy

def to_absolute_coords(x, y):
    sx, sy = get_screen_size()
    if sx <= 1 or sy <= 1:
        return 0, 0
    ax = int(round(x * 65535.0 / (sx - 1)))
    ay = int(round(y * 65535.0 / (sy - 1)))
    return ax, ay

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

def compute_best_rows(width, height, ticks):
    if ticks <= 0:
        return 1
    max_test = min(ticks, 2000)
    best = 1
    best_score = float("inf")
    for rows in range(1, max_test + 1):
        cols = math.ceil(ticks / rows)
        cell_ratio = (width / max(cols,1)) / (height / rows)
        score = abs(cell_ratio - 1.0)
        if ticks % rows == 0:
            score *= 0.5
        score += 0.00001 * rows
        if score < best_score:
            best_score = score
            best = rows
    return best

# ---------------- Homography ----------------
def compute_homography(src_pts, dst_pts):
    A = []
    b = []
    for (x, y), (xp, yp) in zip(src_pts, dst_pts):
        A.append([x, y, 1, 0, 0, 0, -x * xp, -y * xp])
        b.append(xp)
        A.append([0, 0, 0, x, y, 1, -x * yp, -y * yp])
        b.append(yp)
    A = np.array(A, dtype=np.float64)
    b = np.array(b, dtype=np.float64)
    try:
        h = np.linalg.solve(A, b)
    except np.linalg.LinAlgError:
        return np.eye(3, dtype=np.float64)
    H = np.array([[h[0], h[1], h[2]],
                  [h[3], h[4], h[5]],
                  [h[6], h[7], 1.0]], dtype=np.float64)
    return H

def apply_homography(H, x, y):
    vec = np.array([x, y, 1.0], dtype=np.float64)
    tp = H.dot(vec)
    if abs(tp[2]) < 1e-9:
        return float(tp[0]), float(tp[1])
    return float(tp[0] / tp[2]), float(tp[1] / tp[2])

# ---------------- Required counts ----------------
def compute_required_counts():
    global required_counts
    req = {note: 0 for note in NOTE_NAMES}
    for t in range(song_ticks):
        counter = {}
        for n in notes_by_tick.get(t, []):
            name = key_to_note_name(n.key)
            counter[name] = counter.get(name, 0) + 1
        for name, c in counter.items():
            if c > req.get(name, 0):
                req[name] = c
    required_counts = req

    # Pushed through root.after() rather than configured directly, since this
    # function is also called from play_song_thread() on a background thread.
    def _update_buttons():
        try:
            for note, btn in note_buttons.items():
                have = len(note_positions.get(note, []))
                need = required_counts.get(note, 0)
                if need > 0:
                    btn.config(text=f"{note}: {have}/{need}")
                else:
                    btn.config(text=f"{note}: {have}")
        except Exception:
            pass

    root.after(0, _update_buttons)

# ---------------- Mapping / caching (NEW) ----------------
def update_mapping():
    """Compute and cache the overlay homography, grid metrics and absolute tick positions.
    Uses *compressed* tick indices: only ticks that actually contain notes (active_ticks)
    receive delay cells / red dots. This makes the grid smaller and faster.
    """
    global last_overlay_mapping, tick_positions, overlay_dirty, active_ticks

    tl = delay_grid.get("top_left"); br = delay_grid.get("bottom_right")
    # If we have no grid or no song or no active ticks, clear mapping
    if not tl or not br or song_ticks <= 0 or not active_ticks:
        last_overlay_mapping = None
        tick_positions = None
        overlay_dirty = True
        return

    # Number of delay cells = number of non-empty ticks
    effective_ticks = len(active_ticks)

    x1, y1 = tl; x2, y2 = br
    if x2 < x1: x1, x2 = x2, x1
    if y2 < y1: y1, y2 = y2, y1
    width = max(1, x2 - x1); height = max(1, y2 - y1)

    # Use compressed tick count for grid shape instead of full song_ticks
    cols = columns_override if columns_override is not None else compute_best_columns(width, height, effective_ticks)
    rows = rows_override if rows_override is not None else compute_best_rows(width, height, effective_ticks)

    # Build homography from local overlay coords to screen-space quad
    tl_local = (0.0, 0.0)
    tr_local = (float(width), 0.0)
    br_local = (float(width), float(height))
    bl_local = (0.0, float(height))
    src_rect = [tl_local, tr_local, br_local, bl_local]
    dst_quad = [ (tl[0] - x1, tl[1] - y1), (br[0] - x1, tl[1] - y1), (br[0] - x1, br[1] - y1), (tl[0] - x1, br[1] - y1) ]
    H = compute_homography(src_rect, dst_quad)

    # get origin screen coordinates (top-left of bounding rect)
    origin_x = x1; origin_y = y1
    cell_w = width / max(cols,1)
    cell_h = height / max(rows,1)

    # Read skew once
    try:
        skew_x = float(skew_x_var.get())
        skew_y = float(skew_y_var.get())
    except Exception:
        skew_x = 0.0; skew_y = 0.0

    # One absolute screen position per *active* tick (non-empty)
    positions = [None] * effective_ticks
    sx_screen, sy_screen = get_screen_size()
    center_x = width / 2.0
    center_y = height / 2.0

    # Place only active (non-empty) ticks into the grid sequentially
    for i, tick in enumerate(active_ticks):
        col = i % cols
        row = i // cols
        sx = (col + 0.5) * cell_w
        sy = (row + 0.5) * cell_h
        x_local, y_local = apply_homography(H, sx, sy)

        # Apply pixel-based skew (same logic as overlay)
        if center_x != 0:
            dx = (x_local - center_x) / center_x
        else:
            dx = 0.0
        if center_y != 0:
            dy = (y_local - center_y) / center_y
        else:
            dy = 0.0
        x_local = x_local + dx * skew_x * center_x
        y_local = y_local + dy * skew_y * center_y

        abs_x = origin_x + x_local
        abs_y = origin_y + y_local

        # clamp to primary screen
        abs_x = max(0.0, min(abs_x, sx_screen - 1.0))
        abs_y = max(0.0, min(abs_y, sy_screen - 1.0))
        positions[i] = (abs_x, abs_y)

    last_overlay_mapping = {
        'H': H,
        'cols': cols,
        'rows': rows,
        'cell_w': cell_w,
        'cell_h': cell_h,
        'origin_x': origin_x,
        'origin_y': origin_y,
        'width': width,
        'height': height,
        'min_x': x1,
        'min_y': y1,
        'count': effective_ticks,
    }
    tick_positions = positions
    overlay_dirty = True

# ---------------- NBS loader ----------------
def load_nbs():
    global song_ticks, notes_by_tick, tempo, active_ticks, active_tick_index

    if _warn_if_run_active("load a new song"):
        return

    file_path = filedialog.askopenfilename(filetypes=[("NBS files", "*.nbs")])
    if not file_path:
        return

    try:
        song = pynbs.read(file_path)
    except Exception as e:
        output_text.insert(tk.END, f"Failed to load NBS file: {e}\n")
        output_text.see(tk.END)
        return

    try:
        tempo = float(song.header.tempo)
    except Exception:
        tempo = 0.0
    try:
        header_length = int(song.header.song_length)
    except Exception:
        header_length = 0

    notes_by_tick.clear()
    max_tick = 0

    global tempo_changes, tempo_change_ticks_sorted
    tempo_changes = {}
    tempo_changer_ids = set()
    try:
        for idx, inst in enumerate(song.instruments):
            if getattr(inst, 'name', '') == 'Tempo Changer':
                tempo_changer_ids.add(16 + idx)
        for n in song.notes:
            if n.instrument in tempo_changer_ids:
                tempo_changes[n.tick] = n.pitch / 15.0
    except Exception as e:
        output_text.insert(tk.END, f"Tempo Changer scan skipped: {e}\n")
    tempo_change_ticks_sorted = sorted(tempo_changes.keys())

    for n in song.notes:
        if NOTE_MIN <= n.key <= NOTE_MAX:
            if n.instrument not in tempo_changer_ids:  # skip Tempo Changer notes
                notes_by_tick.setdefault(n.tick, []).append(n)
                if n.tick > max_tick:
                    max_tick = n.tick

    song_ticks = max(header_length, max_tick + 1)

    active_ticks = [t for t in range(song_ticks) if notes_by_tick.get(t)]
    active_tick_index = {t: i for i, t in enumerate(active_ticks)}

    output_text.delete(1.0, tk.END)
    output_text.insert(tk.END, f"Loaded: {os.path.basename(file_path)}\n")
    output_text.insert(tk.END, f"Header ticks: {header_length}, derived ticks: {song_ticks}\n")
    output_text.insert(tk.END, f"Total raw ticks: {song_ticks}  |  Empty ticks compressed away: {song_ticks - len(active_ticks)}\n")
    output_text.insert(tk.END, f">>> DELAY BLOCKS NEEDED: {len(active_ticks)} <<<\n")
    output_text.insert(tk.END, "Tick | Delay(s) | Notes\n")
    output_text.insert(tk.END, "-" * 60 + "\n")

    last_active_tick = -1
    for tick in range(song_ticks):
        notes_in_tick = notes_by_tick.get(tick, [])
        if notes_in_tick:
            # Splits at any Tempo Changer point inside this gap, so a tempo
            # change sitting on an empty tick between two notes is priced
            # correctly instead of the whole gap using one end's tempo.
            delay_sec = _delay_across_range(last_active_tick, tick)
            notes_str = ", ".join([
                f"(L{n.layer}, {instrument_to_name(n.instrument)}, {key_to_note_name(n.key)})"
                for n in notes_in_tick
            ])
            output_text.insert(tk.END, f"{tick:3d} | {delay_sec:7.4f} | {notes_str}\n")
            last_active_tick = tick
        else:
            output_text.insert(tk.END, f"{tick:3d} |  0.0000 | <empty — added to next>\n")

    output_text.insert(tk.END, "-" * 60 + "\n")

    if tempo_changes:
        output_text.insert(tk.END, f"\nTempo Changer: {len(tempo_changes)} change(s) detected.\n")
        for t, ts in sorted(tempo_changes.items()):
            output_text.insert(tk.END, f"  tick {t}: {ts*15:.0f} BPM ({ts:.4f} t/s)\n")

    compute_required_counts()

    update_mapping()
    root.after(0, update_or_create_overlay)

# ---------------- Capture handlers ----------------
def capture_note_position(note):
    """
    Toggle armed state for a note.
    - If note was not armed: arm it (disarm any previous), update label to 'Armed ...'
    - If note was armed: disarm it and update label back to have/need
    Press F6 to capture while the note is armed.
    """
    global armed_note
    prev = None
    with armed_lock:
        if armed_note == note:
            # disarm
            armed_note = None
            prev = None
        else:
            prev = armed_note
            armed_note = note

    # update UI for previous (disarm) and current (armed or normal)
    def _update_labels():
        # previous note (if exists) -> set normal label
        if prev and prev in note_buttons:
            have_prev = len(note_positions.get(prev, []))
            need_prev = required_counts.get(prev, 0)
            if need_prev > 0:
                note_buttons[prev].config(text=f"{prev}: {have_prev}/{need_prev}")
            else:
                note_buttons[prev].config(text=f"{prev}: {have_prev}")

        # current note
        have = len(note_positions.get(note, []))
        need = required_counts.get(note, 0)
        # If we just armed it:
        with armed_lock:
            is_armed = (armed_note == note)
        if is_armed:
            if need > 0:
                note_buttons[note].config(text=f"{note}: Armed {have}/{need}")
            else:
                note_buttons[note].config(text=f"{note}: Armed {have}")
            output_text.insert(tk.END, f"{note} armed. Press F6 to capture positions; click note to cancel.\n")
        else:
            if need > 0:
                note_buttons[note].config(text=f"{note}: {have}/{need}")
            else:
                note_buttons[note].config(text=f"{note}: {have}")
            output_text.insert(tk.END, f"{note} disarmed.\n")

    root.after(0, _update_labels)


def _wait_for_f6(timeout=20.0):
    """Poll for an F6 press with a timeout so a forgotten capture can't stay
    stuck forever. Returns True if F6 was pressed, False on timeout.
    Waits for key release too, so a held key doesn't fire twice.
    """
    start = time.time()
    while time.time() - start < timeout:
        try:
            if keyboard.is_pressed("f6"):
                while keyboard.is_pressed("f6"):
                    time.sleep(0.01)
                return True
        except Exception:
            pass
        time.sleep(0.02)
    return False


def capture_grid_corner(corner):
    global capturing_grid_corner

    if _warn_if_run_active("recapture a grid corner"):
        return

    # Don't allow multiple simultaneous F6 waits.
    # NOTE: the flag is set synchronously here, in the calling (main) thread,
    # BEFORE the background thread is started. This closes a race condition
    # where clicking two corner buttons back-to-back (before the spawned
    # thread had a chance to run its first line) could pass this check twice
    # and start two overlapping F6 waits -- which then both captured the
    # same F6 press and silently wrote the same point into both corners.
    if capturing_grid_corner:
        output_text.insert(tk.END, "Already waiting for F6 to capture a grid corner.\n")
        output_text.see(tk.END)
        return
    capturing_grid_corner = True
    btn = corner_buttons[corner]
    btn.config(text=f"{corner.replace('_',' ').title()}: Waiting...")

    def wait_f6():
        global capturing_grid_corner
        try:
            got = _wait_for_f6(timeout=20.0)
            if not got:
                root.after(0, lambda: btn.config(text=f"{corner.replace('_',' ').title()}: Timed out"))
                root.after(0, lambda: output_text.insert(tk.END, f"{corner} capture timed out after 20s — click the button to try again.\n"))
                return
            x, y = get_cursor_pos()
            delay_grid[corner] = (x, y)
            root.after(
                0,
                lambda: btn.config(
                    text=f"{corner.replace('_',' ').title()}: ({x},{y})"
                )
            )
            # Mapping changed -> recompute it, then fully RECREATE the overlay
            # window (not just redraw its dots) so the window itself catches
            # up to the new corner. update_overlay() alone only redraws dots
            # inside the OLD window rect, which used to leave the visible
            # grid drifted from the real corners until Hide/Show Grid was
            # toggled to force a fresh create_overlay().
            update_mapping()
            root.after(0, _refresh_overlay_for_grid_change)
        finally:
            capturing_grid_corner = False
    threading.Thread(target=wait_f6, daemon=True).start()

def _f6_global_handler(evt):
    global armed_note  # must be first line

    if capturing_grid_corner:  # don't interfere if corner/delay-tool capture active
        return

    with armed_lock:
        note = armed_note  # safe to read/write

    if not note:
        return

    x, y = get_cursor_pos()
    with armed_lock:
        positions = note_positions.setdefault(note, [])
        need = required_counts.get(note, 0)
        have = len(positions)

        if need > 0 and have >= need:
            armed_note = None  # auto-disarm
            root.after(0, lambda: note_buttons[note].config(text=f"{note}: {have}/{need}"))
            root.after(0, lambda: output_text.insert(tk.END, f"Note {note} already has required captures ({have}). Auto-disarmed.\n"))
            return

        positions.append((x, y))
        have += 1

    # Update UI back in the main thread
    def _ui_updates(x=x, y=y, note=note, have=have, need=need):
        global armed_note  # Move this to the top of the function
        
        # If limit reached -> disarm and show normal label
        if need > 0 and have >= need:
            # Limit reached
            try:
                note_buttons[note].config(text=f"{note}: {have}/{need}")
            except Exception:
                pass
            output_text.insert(tk.END, f"Captured {note} at ({x},{y}) — total {have}. Reached required captures; auto-disarmed.\n")
            # Ensure armed state is reset
            with armed_lock:
                if armed_note == note:
                    armed_note = None
        else:
            # Still armed (or no limit)
            try:
                if need > 0:
                    note_buttons[note].config(text=f"{note}: Armed {have}/{need}")
                else:
                    note_buttons[note].config(text=f"{note}: Armed {have}")
            except Exception:
                pass
            output_text.insert(tk.END, f"Captured {note} at ({x},{y}) - total {have}\n")

    root.after(0, _ui_updates)

# ---------------- Overlay ----------------
def create_overlay(preview=False):
    global overlay_window, overlay_canvas, overlay_transparent_supported, _last_drawn_params
    tl = delay_grid.get("top_left"); br = delay_grid.get("bottom_right")
    if not tl or not br or song_ticks <= 0:
        destroy_overlay(); return

    pts = [p for p in delay_grid.values() if p]
    xs = [p[0] for p in pts]; ys = [p[1] for p in pts]
    min_x, max_x = int(min(xs)), int(max(xs))
    min_y, max_y = int(min(ys)), int(max(ys))
    width = max(1, max_x - min_x); height = max(1, max_y - min_y)

    try:
        if overlay_window is not None:
            overlay_window.destroy()
    except Exception:
        pass

    overlay_window = tk.Toplevel(root)
    overlay_window.overrideredirect(True)
    overlay_window.attributes("-topmost", True)
    overlay_window.geometry(f"{width}x{height}+{min_x}+{min_y}")

    transparent_color = "magenta"
    overlay_canvas = tk.Canvas(overlay_window, width=width, height=height, bg=transparent_color, highlightthickness=0)
    overlay_canvas.pack(fill="both", expand=True)

    overlay_transparent_supported = False
    if not preview:
        try:
            overlay_window.attributes("-transparentcolor", transparent_color)
            overlay_transparent_supported = True
        except Exception:
            overlay_transparent_supported = False

    if not overlay_transparent_supported:
        try:
            overlay_window.attributes("-alpha", 0.35)
        except Exception:
            pass

    root.after(50, lambda: make_window_clickthrough(overlay_window))

    try:
        overlay_window.lift(); overlay_window.update_idletasks()
    except Exception:
        pass

    # force overlay redraw next time
    global overlay_dirty
    overlay_dirty = True
    _last_drawn_params = None
    update_overlay()

    # Respect always-on-top preference for the newly created overlay window
    try:
        overlay_window.attributes("-topmost", bool(always_on_top_var.get()))
    except Exception:
        pass

def destroy_overlay():
    global overlay_window, overlay_canvas, _last_drawn_params
    try:
        if overlay_window is not None:
            overlay_window.destroy()
    except Exception:
        pass
    overlay_window = None
    overlay_canvas = None
    _last_drawn_params = None

def update_overlay():
    """Redraw overlay only when mapping or visual parameters changed.
    Uses tick_positions precomputed by update_mapping() if available.
    """
    global _last_drawn_params, overlay_dirty
    if overlay_canvas is None:
        return
    if last_overlay_mapping is None:
        return

    # collect current visual params to detect change
    try:
        user_dot_size = int(dot_size_var.get())
        if user_dot_size < 1:
            user_dot_size = None
    except Exception:
        user_dot_size = None

    try:
        skew_x = float(skew_x_var.get())
        skew_y = float(skew_y_var.get())
    except Exception:
        skew_x = 0.0; skew_y = 0.0

    params = (
        last_overlay_mapping['cols'], last_overlay_mapping['rows'],
        last_overlay_mapping['width'], last_overlay_mapping['height'],
        user_dot_size, skew_x, skew_y, overlay_transparent_supported
    )

    # If nothing changed and overlay is not marked dirty, skip redraw
    if not overlay_dirty and params == _last_drawn_params:
        return

    _last_drawn_params = params

    width = last_overlay_mapping['width']
    height = last_overlay_mapping['height']
    min_x = last_overlay_mapping['min_x']
    min_y = last_overlay_mapping['min_y']

    overlay_canvas.delete("all")

    min_dim = min(last_overlay_mapping['cell_w'], last_overlay_mapping['cell_h'])
    if user_dot_size is not None:
        dot_r = user_dot_size
    else:
        dot_r = 1 if min_dim < 8 else 2 if min_dim < 20 else 3

    color = "red" if overlay_transparent_supported else "white"

    # if we have precomputed positions, draw them relative to overlay
    if tick_positions is not None:
        # draw only visible ticks within overlay bounds
        for i, (abs_x, abs_y) in enumerate(tick_positions):
            x_local = abs_x - min_x
            y_local = abs_y - min_y
            if not (math.isfinite(x_local) and math.isfinite(y_local)):
                continue
            if x_local < -dot_r or x_local > width + dot_r or y_local < -dot_r or y_local > height + dot_r:
                continue
            x1 = int(round(x_local - dot_r)); y1 = int(round(y_local - dot_r))
            x2 = int(round(x_local + dot_r)); y2 = int(round(y_local + dot_r))
            # create simple oval; avoid extra options
            overlay_canvas.create_oval(x1, y1, x2, y2, fill=color, outline="")
    else:
        # fallback: draw by computing coords on the fly (rare)
        cols = last_overlay_mapping['cols']; rows = last_overlay_mapping['rows']
        cell_w = last_overlay_mapping['cell_w']; cell_h = last_overlay_mapping['cell_h']
        H = last_overlay_mapping['H']
        origin_x = last_overlay_mapping['origin_x']; origin_y = last_overlay_mapping['origin_y']
        for i in range(song_ticks):
            col = i % cols
            row = i // cols
            sx = (col + 0.5) * cell_w
            sy = (row + 0.5) * cell_h
            x_local, y_local = apply_homography(H, sx, sy)
            # pixel-based skew
            center_x = width / 2.0; center_y = height / 2.0
            dx = (x_local - center_x) / center_x if center_x != 0 else 0.0
            dy = (y_local - center_y) / center_y if center_y != 0 else 0.0
            try:
                skew_x = float(skew_x_var.get()); skew_y = float(skew_y_var.get())
            except Exception:
                skew_x = 0.0; skew_y = 0.0
            x_local = x_local + dx * skew_x * center_x
            y_local = y_local + dy * skew_y * center_y
            x1 = int(round(x_local - dot_r)); y1 = int(round(y_local - dot_r))
            x2 = int(round(x_local + dot_r)); y2 = int(round(y_local + dot_r))
            overlay_canvas.create_oval(x1, y1, x2, y2, fill=color, outline="")

    overlay_dirty = False

# update overlay periodically if shown
def update_or_create_overlay():
    if overlay_shown:
        if overlay_window is None:
            create_overlay()
        else:
            update_overlay()

def _refresh_overlay_for_grid_change():
    """Like update_or_create_overlay(), but always fully recreates the
    window when the overlay is shown, rather than just redrawing dots.
    Used after a grid corner changes, since that moves/resizes the window
    itself (not just the dot layout inside it)."""
    if overlay_shown:
        create_overlay(preview=False)

# ---------------- Overlay controls ----------------
def set_columns_from_entry():
    global columns_override
    if _warn_if_run_active("change Cols"):
        return
    val = cols_entry.get().strip()
    if val == "":
        columns_override = None
    else:
        try:
            c = int(val)
            if c < 1:
                c = None
            columns_override = c
        except Exception:
            columns_override = None
    # mapping changed
    update_mapping()
    update_or_create_overlay()

def set_rows_from_entry():
    global rows_override
    if _warn_if_run_active("change Rows"):
        return
    val = rows_entry.get().strip()
    if val == "":
        rows_override = None
    else:
        try:
            r = int(val)
            if r < 1:
                r = None
            rows_override = r
        except Exception:
            rows_override = None
    update_mapping()
    update_or_create_overlay()

def apply_grid_settings():
    set_columns_from_entry(); set_rows_from_entry()
    try: overlay_status_var.set("Overlay: updated grid")
    except Exception: pass

def toggle_overlay():
    global overlay_shown
    overlay_shown = not overlay_shown
    if overlay_shown:
        create_overlay(preview=False)
        show_grid_btn.config(text="Hide Grid")
        try: overlay_status_var.set("Overlay: shown")
        except Exception: pass
    else:
        destroy_overlay()
        show_grid_btn.config(text="Show Grid")
        try: overlay_status_var.set("Overlay: hidden")
        except Exception: pass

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

def move_and_click_abs(x, y, pause_before_click=0.006):
    """Teleport to (x,y), do one small relative nudge to force a non-zero
    mouse delta, wait one frame (based on user's expected FPS), then click.
    """
    try:
        ax, ay = to_absolute_coords(x, y)
        _send_input_mouse(ax, ay, MOUSEEVENTF_MOVE | MOUSEEVENTF_ABSOLUTE)

        try:
            amp = float(wiggle_amp_var.get())
            if amp <= 0:
                amp = 1.0
        except Exception:
            amp = 1.0

        nudge_x = x + amp
        nax, nay = to_absolute_coords(nudge_x, y)
        _send_input_mouse(nax, nay, MOUSEEVENTF_MOVE | MOUSEEVENTF_ABSOLUTE)
        time.sleep(0.003)
        nudge_x2 = x - amp
        nax2, nay2 = to_absolute_coords(nudge_x2, y)
        _send_input_mouse(nax2, nay2, MOUSEEVENTF_MOVE | MOUSEEVENTF_ABSOLUTE)

        # Wait one frame based on the user's own lowest expected FPS.
        # Lower FPS = longer frame time = more wait needed for the game
        # to actually process the new cursor position before we click.
        try:
            fps = float(expected_fps_var.get())
            if fps <= 0:
                fps = 30.0
        except Exception:
            fps = 30.0
        frame_time = 1.0 / fps

        time.sleep(max(pause_before_click, frame_time))

        ax, ay = to_absolute_coords(x, y)
        _send_input_mouse(ax, ay, MOUSEEVENTF_MOVE | MOUSEEVENTF_ABSOLUTE)
        time.sleep(0.004)

        _send_input_mouse(0, 0, MOUSEEVENTF_LEFTDOWN)
        time.sleep(0.010)
        _send_input_mouse(0, 0, MOUSEEVENTF_LEFTUP)
        time.sleep(0.004)
    except Exception:
        try:
            ctypes.windll.user32.SetCursorPos(int(round(x + 1)), int(round(y)))
            fps = 30.0
            try:
                fps = float(expected_fps_var.get())
                if fps <= 0: fps = 30.0
            except Exception:
                pass
            time.sleep(1.0 / fps)
            ctypes.windll.user32.SetCursorPos(int(round(x)), int(round(y)))
            ctypes.windll.user32.mouse_event(MOUSEEVENTF_LEFTDOWN, 0, 0, 0, 0)
            ctypes.windll.user32.mouse_event(MOUSEEVENTF_LEFTUP, 0, 0, 0, 0)
        except Exception:
            pass


# ---------------- Delay tool automation ----------------

def apply_delay_tool():
    """Use the in-game delay tool (slot 6 / Delay Timer UI) to set delay
    times on all delay blocks.

    For each non-empty tick (active tick), we compute the total time since
    the previous active tick via _delay_across_range() -- which correctly
    splits the gap at any Tempo Changer point sitting on an empty tick in
    between -- then quantize it to game resolution (0.01, min 0.05), group
    equal values and apply them using the captured delay_tool_pos.
    """
    global tempo, active_ticks, tick_positions, delay_tool_pos, stop_play

    def _log(msg):
        root.after(0, lambda m=msg: output_text.insert(tk.END, m))

    if tempo <= 0:
        _log("Song tempo is 0 or unknown — can't compute delay values.\n")
        return
    if not active_ticks or tick_positions is None:
        _log("No active ticks or tick positions; delay tool step skipped.\n")
        return
    if delay_tool_pos is None:
        _log("Delay Timer UI position not captured; delay tool step skipped.\n")
        return

    # Equip tool 6 via equip_tool so we only press the key if needed
    equip_tool(6)
    try:
        wait_s = float(delay_tool_wait_var.get())
    except Exception:
        wait_s = 2.0
    _interruptible_sleep(wait_s)
    if stop_play:
        _log("Delay tool aborted by user.\n")
        return

    # Compute continuous delay (seconds) between each active tick and the
    # previous one, using the same _delay_across_range() the load-time
    # preview uses. That splits at any Tempo Changer point that lands on an
    # EMPTY tick inside the gap, so it prices each part of the gap at the
    # tempo that was actually in effect there -- not the whole gap at one
    # tempo. This also naturally gives the first delay block the same
    # "count from tick -1" convention as the preview (no special-casing
    # idx == 0 needed anymore).
    delays = []  # same length as active_ticks
    if not active_ticks:
        return

    prev_tick = -1
    for tick in active_ticks:
        delay_sec = _delay_across_range(prev_tick, tick)
        delays.append(delay_sec)
        prev_tick = tick

    # Quantize each delay to game resolution and group by value
    groups = {}
    for idx, d in enumerate(delays):
        q = quantize_delay_to_step(d)
        if q <= 0.0:
            continue
        groups.setdefault(q, []).append(idx)

    if not groups:
        _log("No positive delays after quantization; nothing to apply.\n")
        return

    # Fast-path: if every delay block has the same quantized value, one pass covers all
    if len(groups) == 1:
        _log("Delay tool: all delays identical — single-pass apply.\n")
    else:
        _log(f"Delay tool: {len(groups)} delay groups to apply.\n")

    # Sort groups by the screen position of their first block (top-left to bottom-right)
    # to minimise total mouse travel distance across the whole delay-tool phase.
    def _group_sort_key(item):
        delay_value, indices = item
        if not indices or tick_positions is None:
            return (0.0, 0.0)
        try:
            x, y = tick_positions[indices[0]]
            return (y, x)
        except Exception:
            return (0.0, 0.0)

    sorted_groups = sorted(groups.items(), key=_group_sort_key)

    for delay_value, indices in sorted_groups:
        if stop_play:
            _log("Delay tool aborted by user.\n")
            return

        # Re-equip tool 6 twice to deselect previous group and re-arm tool
        try:
            keyboard.press_and_release('6')
            time.sleep(0.03)
            keyboard.press_and_release('6')
            time.sleep(0.03)
        except Exception:
            pass

        # Multi-select the delay blocks for this group:
        # - first click without Shift to start selection
        # - remaining clicks with Shift held to extend selection
        if indices:
            sorted_indices = sorted(indices)
        else:
            sorted_indices = []

        if not sorted_indices:
            continue

        # First delay: normal click
        first_i = sorted_indices[0]
        try:
            x0, y0 = tick_positions[first_i]
        except Exception:
            x0 = y0 = None
        if x0 is not None:
            move_and_click_abs(x0, y0, pause_before_click=0.004)
            time.sleep(DELAY_TOOL_SELECT_GAP)

        # Remaining delays: Shift-click to add to selection
        rest_indices = sorted_indices[1:]
        if rest_indices:
            try:
                keyboard.press('shift')
                for i in rest_indices:
                    if stop_play:
                        break
                    try:
                        x, y = tick_positions[i]
                    except Exception:
                        continue
                    move_and_click_abs(x, y, pause_before_click=0.004)
                    time.sleep(DELAY_TOOL_SELECT_GAP)
            finally:
                # Always release shift — even if stop_play fired or an exception occurred
                try:
                    keyboard.release('shift')
                except Exception:
                    pass

        if stop_play:
            _log("Delay tool aborted by user during selection.\n")
            return

        # Focus the Delay Timer UI, paste value, press Enter
        x_ui, y_ui = delay_tool_pos
        _interruptible_sleep(DELAY_TOOL_UI_FOCUS_WAIT)
        if stop_play:
            _log("Delay tool aborted by user.\n")
            return
        move_and_click_abs(x_ui, y_ui, pause_before_click=0.005)

        value_str = f"{delay_value:.2f}"

        # Clipboard access must go through the main thread (Tk requirement),
        # and it has to FINISH before ctrl+v fires right below -- so this is
        # a blocking dispatch (_tk_call_sync), not a fire-and-forget
        # root.after(), which could otherwise race the paste against an
        # empty/stale clipboard.
        def _set_clipboard(v=value_str):
            root.clipboard_clear()
            root.clipboard_append(v)
        _tk_call_sync(_set_clipboard)

        try:
            keyboard.press_and_release('ctrl+v')
            time.sleep(0.03)
            keyboard.press_and_release('enter')
        except Exception:
            pass

        # Small pause, then press 6 twice to save and deselect
        time.sleep(DELAY_TOOL_APPLY_GAP)
        try:
            keyboard.press_and_release('6')
            time.sleep(0.03)
            keyboard.press_and_release('6')
        except Exception:
            pass

        _log(f"Delay tool: applied {value_str} to {len(indices)} delays.\n")


# ---------------- Play logic ----------------
def play_song_thread():
    """Runs the Make Song build. Guarded / flagged by play_song(), which sets
    is_building=True synchronously before this is ever called and clears it
    once the whole countdown+build sequence is done -- this function itself
    no longer manages that flag.
    """
    global song_ticks, notes_by_tick, note_positions, tempo, stop_play, active_ticks, current_tool

    def _log(msg):
        root.after(0, lambda m=msg: output_text.insert(tk.END, m))

    current_tool = None  # force real re-equip at start of every new build, ignore stale cache

    if song_ticks <= 0:
        _log("No song loaded.\n"); return

    compute_required_counts()

    if not active_ticks:
        _log("No non-empty ticks after compression. Nothing to build.\n")
        return

    stop_play = False
    equip_tool(4)

    note_to_delays = {}

    for i, tick in enumerate(active_ticks):
        notes_in_tick = notes_by_tick.get(tick, [])
        slot_counter = {}
        for n in notes_in_tick:
            name = key_to_note_name(n.key)
            slot = slot_counter.get(name, 0)
            slot_counter[name] = slot + 1
            note_to_delays.setdefault(name, []).append((i, slot))

    for note, entries in note_to_delays.items():
        max_slot = max(slot for _, slot in entries)
        needed = max_slot + 1
        while len(note_positions.get(note, [])) < needed:
            _log(f"Waiting for {needed - len(note_positions.get(note, []))} capture(s) for {note}... Press F6.\n")
            waited = 0.0
            while len(note_positions.get(note, [])) < needed and waited < 10.0:
                if stop_play: break
                time.sleep(0.1); waited += 0.1
            if stop_play: break
            if len(note_positions.get(note, [])) < needed:
                _log(f"Insufficient captures for {note}; will skip missing.\n")
                break
        if stop_play: break

    if stop_play:
        _log("Stopped before build started.\n")
        return

    # Process notes with the most connections first — while the game/PC
    # is freshest — rather than saving the heaviest, laggiest batches for last.
    sorted_notes = sorted(note_to_delays.items(), key=lambda item: len(item[1]), reverse=True)

    for note, entries in sorted_notes:
        if stop_play:
            _log("Stopped.\n"); break

        positions = note_positions.get(note, [])

        slots = {}
        for (tick_idx, slot) in entries:
            slots.setdefault(slot, []).append(tick_idx)

        _log(f"Building {note}: {len(entries)} connection(s) across {len(slots)} capture(s).\n")

        for slot, tick_indices in slots.items():
            if stop_play: break

            if slot >= len(positions):
                _log(f"  Missing capture slot {slot} for {note}, skipping.\n")
                continue

            note_x, note_y = positions[slot]
            equip_tool(4)

            if not tick_indices:
                continue

            first_idx = tick_indices[0]
            tp = tick_positions[first_idx] if tick_positions and first_idx < len(tick_positions) else None
            if tp is None:
                _log(f"  No position for tick index {first_idx}, skipping.\n")
                continue

            move_and_click_abs(tp[0], tp[1])
            time.sleep(SELECT_CLICK_GAP)

            rest = tick_indices[1:]
            if rest:
                try:
                    keyboard.press('ctrl')
                    for tick_idx in rest:
                        if stop_play: break
                        tp = tick_positions[tick_idx] if tick_positions and tick_idx < len(tick_positions) else None
                        if tp is None:
                            continue
                        move_and_click_abs(tp[0], tp[1])
                        time.sleep(SELECT_CLICK_GAP)
                finally:
                    try:
                        keyboard.release('ctrl')
                    except Exception:
                        pass

            if stop_play: break

            time.sleep(SELECT_CLICK_GAP)
            move_and_click_abs(note_x, note_y)

            # Flat wait after connecting this slot's note (doesn't scale with
            # number of delay-ticks connected).
            try:
                base_ms = float(move_to_delay_var.get())
            except Exception:
                base_ms = 200.0
            _interruptible_sleep(base_ms / 1000.0)
            if stop_play:
                break

    _log("Build done. Use 'Set Delays' to apply timing.\n")


def _grid_preflight_warnings():
    """Shared grid-related checks used by both Make Song and Set Delays.
    Returns a list of warning strings (empty if everything's fine).
    """
    warnings = []

    if not delay_grid.get("top_left") or not delay_grid.get("bottom_right"):
        warnings.append("  ✗ Delay grid corners not set (Top Left / Bottom Right)")
        return warnings  # no point checking cols/rows without corners

    if last_overlay_mapping is None or tick_positions is None:
        warnings.append("  ✗ Grid mapping not computed — set corners again or click Apply Grid")
        return warnings

    cols = last_overlay_mapping.get('cols', 0)
    rows = last_overlay_mapping.get('rows', 0)
    needed = len(active_ticks)

    if cols <= 0 or rows <= 0:
        warnings.append("  ✗ Invalid grid size (cols/rows must be at least 1)")
    elif cols * rows < needed:
        warnings.append(
            f"  ✗ Grid too small: {cols}x{rows} = {cols*rows} cells, but {needed} delay block(s) are needed. "
            f"Clear Cols/Rows overrides or increase them."
        )

    return warnings


def play_song():
    global stop_play, is_building

    if is_building:
        output_text.insert(tk.END, "Still finishing previous run — please wait a moment before restarting.\n")
        return

    if is_setting_delays:
        output_text.insert(tk.END, "Set Delays is currently running — please wait for it to finish first.\n")
        return

    # ---------------- Pre-flight checks ----------------
    warnings = []

    if song_ticks <= 0 or not active_ticks:
        warnings.append("  ✗ No NBS file loaded (or file has no notes)")

    warnings.extend(_grid_preflight_warnings())

    # Check that every note the song needs has at least one captured position
    missing_notes = []
    for note, need in required_counts.items():
        if need > 0 and len(note_positions.get(note, [])) < need:
            missing_notes.append(f"{note} (have {len(note_positions.get(note,[]))}/{need})")
    if missing_notes:
        warnings.append(f"  ✗ Missing note captures: {', '.join(missing_notes)}")

    if warnings:
        output_text.insert(tk.END, "\n⚠ Cannot start — fix these issues first:\n")
        for w in warnings:
            output_text.insert(tk.END, w + "\n")
        output_text.insert(tk.END, "\n")
        output_text.see(tk.END)
        return

    # Set the guard flag SYNCHRONOUSLY, in this main-thread call, before any
    # thread (countdown or build) starts. This is what actually blocks a
    # second click during the 5s countdown -- setting it later (once the
    # countdown finished, as before) left a window where a rapid second
    # click could sneak past the "if is_building" check above and start a
    # second, overlapping run.
    is_building = True

    # ---------------- Minimize if option checked ----------------
    if minimize_on_play_var.get():
        try:
            root.iconify()
        except Exception:
            pass

    stop_play = False

    # ---------------- Live countdown in output (runs in thread) ----------------
    def _countdown_then_play():
        global is_building
        try:
            if stop_play:
                root.after(0, lambda: output_text.insert(tk.END, "Cancelled before start.\n"))
                return
            if tick_positions and len(tick_positions) > 0:
                x, y = tick_positions[0]
                move_and_click_abs(x, y)
                time.sleep(0.1)

            for remaining in range(5, 0, -1):
                if stop_play:
                    root.after(0, lambda: output_text.insert(tk.END, "Countdown cancelled.\n"))
                    root.after(0, lambda: output_text.see(tk.END))
                    return
                msg = f"Starting in {remaining}...  (press F7 to cancel)\n"
                root.after(0, lambda m=msg: (output_text.insert(tk.END, m), output_text.see(tk.END)))
                time.sleep(1.0)
            if not stop_play:
                root.after(0, lambda: (output_text.insert(tk.END, "GO!\n"), output_text.see(tk.END)))
                play_song_thread()
        finally:
            is_building = False

    threading.Thread(target=_countdown_then_play, daemon=True).start()

# ---------------- GUI construction (compact) ----------------
root = tk.Tk()
root.title("Music macro v2.1")
# adjusted default window: a bit narrower, a bit taller
root.geometry("700x570")

# Output area (smaller)
output_text = scrolledtext.ScrolledText(root, width=100, height=12)
output_text.pack(padx=6, pady=6)

# Scrollable note capture area (compact)
notes_container = tk.Frame(root)
notes_container.pack(fill="x", padx=6)

canvas_notes = tk.Canvas(notes_container, height=140)
scrollbar_notes = tk.Scrollbar(notes_container, orient="vertical", command=canvas_notes.yview)
canvas_notes.configure(yscrollcommand=scrollbar_notes.set)
scrollbar_notes.pack(side="right", fill="y")
canvas_notes.pack(side="left", fill="both", expand=True)

frame_notes = tk.Frame(canvas_notes)
canvas_notes.create_window((0,0), window=frame_notes, anchor='nw')

def _on_frame_config(event):
    canvas_notes.configure(scrollregion=canvas_notes.bbox("all"))
frame_notes.bind("<Configure>", _on_frame_config)

# allow mousewheel scrolling on note area
def _on_mousewheel_notes(event):
    canvas_notes.yview_scroll(int(-1*(event.delta/120)), "units")
canvas_notes.bind_all("<MouseWheel>", _on_mousewheel_notes)

note_buttons = {}
for i, note in enumerate(NOTE_NAMES):
    b = tk.Button(frame_notes, text=note, width=10, command=lambda n=note: capture_note_position(n))
    b.grid(row=i//6, column=i%6, padx=2, pady=2)
    note_buttons[note] = b

# Corner capture buttons in a compact row
corner_frame = tk.Frame(root)
corner_frame.pack(fill="x", padx=6, pady=(4,0))
corner_buttons = {}
for corner in ["top_left","bottom_right"]:
    btn = tk.Button(corner_frame, text=corner.replace("_"," ").title(), width=14, command=lambda c=corner: capture_grid_corner(c))
    btn.pack(side="left", padx=6)
    corner_buttons[corner] = btn

# Row 2: mouse nudge + FPS controls
ctrl3 = tk.Frame(root)
ctrl3.pack(fill="x", padx=6)


wiggle_amp_var = tk.DoubleVar(value=2.4)  # pixels — nudge distance before click
expected_fps_var = tk.IntVar(value=30)    # user's lowest expected in-game FPS

tk.Label(ctrl3, text="Mouse nudge (px):").pack(side="left")
wiggle_amp_spin = tk.Spinbox(ctrl3, from_=1.0, to=20.0, increment=0.5, width=5, textvariable=wiggle_amp_var)
wiggle_amp_spin.pack(side="left", padx=4)

tk.Label(ctrl3, text="Lowest expected FPS:").pack(side="left", padx=(8,0))
fps_spin = tk.Spinbox(ctrl3, from_=5, to=240, increment=5, width=5, textvariable=expected_fps_var)
fps_spin.pack(side="left", padx=4)

# Controls row (compact)
controls = tk.Frame(root)
controls.pack(pady=6, fill="x", padx=6)

load_btn = tk.Button(controls, text="Load NBS", width=10, command=load_nbs)
load_btn.pack(side="left", padx=4)

show_grid_btn = tk.Button(controls, text="Show Grid", width=10, command=toggle_overlay)
show_grid_btn.pack(side="left", padx=4)

# Reset Notes button (new)
def reset_note_captures():
    global note_positions
    if _warn_if_run_active("reset note captures"):
        return
    note_positions = {note: [] for note in NOTE_NAMES}
    compute_required_counts()
    output_text.insert(tk.END, "All note captures reset.\n")

reset_notes_btn = tk.Button(controls, text="Reset Notes", width=10, command=reset_note_captures)
reset_notes_btn.pack(side="left", padx=4)

# grid settings compact
cols_entry = tk.Entry(controls, width=4)
rows_entry = tk.Entry(controls, width=4)

tk.Label(controls, text="Cols:").pack(side="left", padx=(8,0))
cols_entry.pack(side="left", padx=2)
cols_entry.bind("<Return>", lambda e: set_columns_from_entry())

tk.Label(controls, text="Rows:").pack(side="left", padx=(6,0))
rows_entry.pack(side="left", padx=2)
rows_entry.bind("<Return>", lambda e: set_rows_from_entry())

apply_grid_btn = tk.Button(controls, text="Apply Grid", width=10, command=apply_grid_settings)
apply_grid_btn.pack(side="left", padx=6)

# dot size + movement controls (compact)
dot_size_var = tk.IntVar(value=2)

# NEW: timing settings (ms)
move_to_delay_var      = tk.DoubleVar(value=100.0)  # base ms after clicking a note to finalize connection
per_note_penalty_var   = tk.DoubleVar(value=50.0)   # UNUSED (kept only so nothing else breaks if referenced)

# Wait before the in-game Delay Timer UI is used (seconds).
# This gives the game time to show the Tool 6 window. Hidden from the UI
# (see below) since it's rarely tuned — kept as a fixed internal default.
delay_tool_wait_var = tk.DoubleVar(value=2.0)

# place smaller control widgets
# Row 1: dot + timing
ctrl2 = tk.Frame(root)
ctrl2.pack(fill="x", padx=6)

tk.Label(ctrl2, text="Overlay dot size (px):").pack(side="left")
dot_size_spin = tk.Spinbox(ctrl2, from_=1, to=8, width=3, textvariable=dot_size_var)
dot_size_spin.pack(side="left", padx=4)

tk.Label(ctrl2, text="Wait after connecting (ms):").pack(side="left", padx=(8,0))
move_to_delay_spin = tk.Spinbox(ctrl2, from_=0.0, to=2000.0, increment=10.0, width=6, textvariable=move_to_delay_var)
move_to_delay_spin.pack(side="left", padx=4)

#tk.Label(ctrl2, text="+ms/note:").pack(side="left", padx=(6,0))
#per_note_spin = tk.Spinbox(ctrl2, from_=0.0, to=500.0, increment=5.0, width=5, textvariable=per_note_penalty_var)
#per_note_spin.pack(side="left", padx=4)

# Hidden control — kept as fixed internal value (delay_tool_wait_var default
# above), no longer user-adjustable in the panel.
delay_wait_label = tk.Label(ctrl2, text="Tool 6 UI open delay (s):")
delay_wait_spin = tk.Spinbox(ctrl2, from_=0.0, to=10.0, increment=0.5, width=5, textvariable=delay_tool_wait_var)
# delay_wait_label.pack(side="left", padx=(8,0))
# delay_wait_spin.pack(side="left", padx=4)

# Skew controls (small)
skew_frame = tk.Frame(root)
skew_frame.pack(fill="x", padx=6, pady=(6,4))

# Use DoubleVar to hold numeric values; entries display formatted 0.00 and buttons adjust by 0.01
skew_x_var = tk.DoubleVar(value=0.0)
skew_y_var = tk.DoubleVar(value=0.0)

tk.Label(skew_frame, text="Skew X").pack(side="left")
skew_x_entry = tk.Entry(skew_frame, width=8)
skew_x_entry.pack(side="left", padx=6)
skew_x_entry.insert(0, "0.00")

def apply_skew_x(e=None):
    if _warn_if_run_active("change Skew X"):
        return
    try:
        v = float(skew_x_entry.get())
    except Exception:
        v = 0.0
    skew_x_var.set(v)
    skew_x_entry.delete(0, tk.END)
    skew_x_entry.insert(0, f"{v:.2f}")
    # mapping changed
    update_mapping()
    update_or_create_overlay()

skew_x_entry.bind("<Return>", apply_skew_x)

# +/- buttons for Skew X
def _inc_skew_x():
    if _warn_if_run_active("change Skew X"):
        return
    v = round(skew_x_var.get() + 0.01, 2)
    skew_x_var.set(v)
    skew_x_entry.delete(0, tk.END); skew_x_entry.insert(0, f"{v:.2f}")
    update_mapping(); update_or_create_overlay()

def _dec_skew_x():
    if _warn_if_run_active("change Skew X"):
        return
    v = round(skew_x_var.get() - 0.01, 2)
    skew_x_var.set(v)
    skew_x_entry.delete(0, tk.END); skew_x_entry.insert(0, f"{v:.2f}")
    update_mapping(); update_or_create_overlay()

tk.Button(skew_frame, text="+0.01", width=5, command=_inc_skew_x).pack(side="left", padx=2)
tk.Button(skew_frame, text="-0.01", width=5, command=_dec_skew_x).pack(side="left", padx=2)

tk.Label(skew_frame, text="Skew Y").pack(side="left", padx=(8,0))
skew_y_entry = tk.Entry(skew_frame, width=8)
skew_y_entry.pack(side="left", padx=6)
skew_y_entry.insert(0, "0.00")

def apply_skew_y(e=None):
    if _warn_if_run_active("change Skew Y"):
        return
    try:
        v = float(skew_y_entry.get())
    except Exception:
        v = 0.0
    skew_y_var.set(v)
    skew_y_entry.delete(0, tk.END)
    skew_y_entry.insert(0, f"{v:.2f}")
    update_mapping(); update_or_create_overlay()

skew_y_entry.bind("<Return>", apply_skew_y)

# +/- buttons for Skew Y
def _inc_skew_y():
    if _warn_if_run_active("change Skew Y"):
        return
    v = round(skew_y_var.get() + 0.01, 2)
    skew_y_var.set(v)
    skew_y_entry.delete(0, tk.END); skew_y_entry.insert(0, f"{v:.2f}")
    update_mapping(); update_or_create_overlay()

def _dec_skew_y():
    if _warn_if_run_active("change Skew Y"):
        return
    v = round(skew_y_var.get() - 0.01, 2)
    skew_y_var.set(v)
    skew_y_entry.delete(0, tk.END); skew_y_entry.insert(0, f"{v:.2f}")
    update_mapping(); update_or_create_overlay()

tk.Button(skew_frame, text="+0.01", width=5, command=_inc_skew_y).pack(side="left", padx=2)
tk.Button(skew_frame, text="-0.01", width=5, command=_dec_skew_y).pack(side="left", padx=2)

def _reset_skew():
    if _warn_if_run_active("reset skew"):
        return
    skew_x_var.set(0.0); skew_y_var.set(0.0)
    skew_x_entry.delete(0, tk.END); skew_x_entry.insert(0, "0.00")
    skew_y_entry.delete(0, tk.END); skew_y_entry.insert(0, "0.00")
    update_mapping(); update_or_create_overlay()

reset_skew_btn = tk.Button(skew_frame, text="Reset Skew", command=_reset_skew)
reset_skew_btn.pack(side="left", padx=6)

# Delay tool controls: capture the Delay Timer UI position + rounding mode
delay_tool_frame = tk.Frame(root)
delay_tool_frame.pack(fill="x", padx=6, pady=(4,4))

delay_tool_btn = tk.Button(delay_tool_frame, text="Capture Delay Timer UI", width=20)
delay_tool_btn.pack(side="left", padx=4)

def capture_delay_tool_pos():
    """Capture screen position of the in-game Delay Timer UI (via F6).
    Shares the same capturing_grid_corner arbiter flag as capture_grid_corner()
    so only one F6 capture request is ever pending at once. Flag is set
    synchronously here (not inside the thread) to avoid the same race
    condition described in capture_grid_corner().
    """
    global capturing_grid_corner

    if _warn_if_run_active("recapture the Delay Timer UI position"):
        return

    if capturing_grid_corner:
        output_text.insert(tk.END, "Already waiting for F6 to capture something else.\n")
        return
    capturing_grid_corner = True
    delay_tool_btn.config(text="Delay Timer UI: Waiting...")

    def wait_f6():
        global delay_tool_pos, capturing_grid_corner
        try:
            got = _wait_for_f6(timeout=20.0)
            if not got:
                root.after(0, lambda: delay_tool_btn.config(text="Delay Timer UI: Timed out"))
                root.after(0, lambda: output_text.insert(tk.END, "Delay Timer UI capture timed out after 20s — click the button to try again.\n"))
                return
            x, y = get_cursor_pos()
            delay_tool_pos = (x, y)
            root.after(0, lambda: delay_tool_btn.config(text=f"Delay Timer UI: ({x},{y})"))
        finally:
            capturing_grid_corner = False

    threading.Thread(target=wait_f6, daemon=True).start()

delay_tool_btn.config(command=capture_delay_tool_pos)

# Round mode: down (faster) or up (longer) when snapping to game step (e.g. 0.05)
round_mode_var = tk.StringVar(value="down")

tk.Label(delay_tool_frame, text="Delay rounding:").pack(side="left", padx=(8,0))
tk.Radiobutton(delay_tool_frame, text="Down (faster)", variable=round_mode_var, value="down").pack(side="left", padx=2)
tk.Radiobutton(delay_tool_frame, text="Up (slower)", variable=round_mode_var, value="up").pack(side="left", padx=2)

overlay_status_var = tk.StringVar(value="Overlay: hidden")
status_label = tk.Label(root, textvariable=overlay_status_var)
status_label.pack(side="left", padx=6)

def run_set_delays():
    global stop_play, is_setting_delays

    if is_building:
        output_text.insert(tk.END, "Make Song is currently running — please wait for it to finish first.\n")
        return

    if is_setting_delays:
        output_text.insert(tk.END, "Already running — ignoring duplicate Set Delays click.\n")
        return

    # ---------------- Pre-flight checks ----------------
    warnings = _grid_preflight_warnings()

    if delay_tool_pos is None:
        warnings.append(
            "  ⚠ Delay Timer UI position not captured — the script would equip Tool 6 "
            "but there'd be no captured UI to paste the number into, so it will "
            "silently do nothing. Capture it first."
        )

    if warnings:
        output_text.insert(tk.END, "\n⚠ Cannot set delays — fix these issues first:\n")
        for w in warnings:
            output_text.insert(tk.END, w + "\n")
        output_text.insert(tk.END, "\n")
        output_text.see(tk.END)
        return

    # Set the guard flag SYNCHRONOUSLY before the countdown thread starts —
    # same fix as play_song() above, and for the same reason (a second click
    # during the 5s countdown must not be able to start a second run).
    is_setting_delays = True

    stop_play = False

    if minimize_on_play_var.get():
        try:
            root.iconify()
        except Exception:
            pass

    def _countdown_then_delays():
        global is_setting_delays
        try:
            if stop_play:
                root.after(0, lambda: output_text.insert(tk.END, "Cancelled before start.\n"))
                return
            if tick_positions and len(tick_positions) > 0:
                x, y = tick_positions[0]
                move_and_click_abs(x, y)
                time.sleep(0.1)

            for remaining in range(5, 0, -1):
                if stop_play:
                    root.after(0, lambda: output_text.insert(tk.END, "Countdown cancelled.\n"))
                    return
                msg = f"Set Delays in {remaining}...  (press F7 to cancel)\n"
                root.after(0, lambda m=msg: (output_text.insert(tk.END, m), output_text.see(tk.END)))
                time.sleep(1.0)
            if not stop_play:
                equip_tool(6)
                root.after(0, lambda: (output_text.insert(tk.END, "Setting delays now!\n"), output_text.see(tk.END)))
                try:
                    apply_delay_tool()
                except Exception as e:
                    root.after(0, lambda err=e: output_text.insert(tk.END, f"Delay tool error: {err}\n"))
        finally:
            is_setting_delays = False

    threading.Thread(target=_countdown_then_delays, daemon=True).start()

# ---------------- Bottom action row: Minimize / Set Delays / Play / Always-on-top ----------------
minimize_on_play_var = tk.BooleanVar(value=True)
tk.Checkbutton(root, text="Minimize on play", variable=minimize_on_play_var).pack(side="right", padx=4)

set_delays_btn = tk.Button(root, text="Set Delays", width=12, command=run_set_delays)
set_delays_btn.pack(side="right", padx=4, pady=6)

play_button = tk.Button(root, text="Make Song", width=12, command=play_song)
play_button.pack(side="right", padx=8, pady=6)

# Always on top flag for main window and overlay
always_on_top_var = tk.BooleanVar(value=False)

def set_always_on_top():
    val = bool(always_on_top_var.get())
    try:
        root.attributes("-topmost", val)
    except Exception:
        pass
    try:
        if overlay_window is not None:
            overlay_window.attributes("-topmost", val)
    except Exception:
        pass

always_chk = tk.Checkbutton(
    skew_frame,
    text="Always on top",
    variable=always_on_top_var,
    onvalue=True,
    offvalue=False,
    command=set_always_on_top
)
always_chk.pack(side="left", padx=(8,4))

# Safe initial application at startup (overlay_window is None at this point,
# but set_always_on_top() guards against that internally).
try:
    set_always_on_top()
except Exception:
    pass


def on_close():
    """Cleanly close the app and unhook global keyboard listeners."""
    try:
        keyboard.unhook_all()
    except Exception:
        pass
    try:
        root.destroy()
    except Exception:
        pass

root.protocol("WM_DELETE_WINDOW", on_close)

# ---------------- Register keyboard handlers ----------------
# Register F6 handler for capturing note positions
keyboard.on_press_key("f6", _f6_global_handler)

# Register F7 handler for stopping playback (fixed)
def _on_f7(e=None):
    global stop_play, current_tool
    stop_play = True
    current_tool = None  # force re-equip on next run
    # Release any modifier keys that may be stuck mid shift-click loop
    _release_stuck_keys()
    try:
        root.after(0, lambda: output_text.insert(tk.END, "F7 pressed — stopping playback.\n"))
    except Exception:
        pass

keyboard.on_press_key("f7", _on_f7)

# ---------------- Start periodic refresh and mainloop ----------------
def periodic_refresh():
    # update overlay if enabled (but only redraw when needed)
    try:
        if overlay_shown and overlay_window is not None:
            update_overlay()
    except Exception:
        pass

    # update note button labels (armed / counts) - lightweight
    try:
        with armed_lock:
            armed = armed_note
        for note, btn in note_buttons.items():
            have = len(note_positions.get(note, []))
            need = required_counts.get(note, 0)
            if note == armed:
                # show Armed label if this note is armed
                if need > 0:
                    btn.config(text=f"{note}: Armed {have}/{need}")
                else:
                    btn.config(text=f"{note}: Armed {have}")
            else:
                if need > 0:
                    btn.config(text=f"{note}: {have}/{need}")
                else:
                    btn.config(text=f"{note}: {have}")
    except Exception:
        pass

    # schedule next refresh
    root.after(200, periodic_refresh)

if __name__ == "__main__":
    # Start the periodic refresh loop
    root.after(200, periodic_refresh)

    # Start the GUI main loop
    root.mainloop()