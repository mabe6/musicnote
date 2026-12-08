"""Makro NBS do Build A Boat For Treasure: łączy bloki nut z delayami (narzędzie 4)
i ustawia czasy delayów (narzędzie 6). Logika czasów i siatki jest w timing.py.
"""
import pynbs
import logging
import os
import sys
from logging.handlers import RotatingFileHandler
import tkinter as tk
from tkinter import filedialog, messagebox, scrolledtext, simpledialog
import ctypes
from ctypes import wintypes
import threading
import keyboard
import math
import time

import progress
import timing
from guards import Guard, Interrupted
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
MOUSEEVENTF_VIRTUALDESK = 0x4000

# ---------------- Music constants ----------------
NOTE_NAMES = timing.NOTE_NAMES

# ---------------- Globals ----------------
# Note positions and required counts
note_positions = {note: [] for note in NOTE_NAMES}   # captured positions per note name
required_counts = {note: 0 for note in NOTE_NAMES}

# Delay grid: outer corners of the whole delay grid, captured with F6 (TL, TR, BR, BL order)
CORNERS = ("top_left", "top_right", "bottom_right", "bottom_left")
delay_grid = {corner: None for corner in CORNERS}

# Delay cells in grid order (timing.Cell: value_cs, tick; tick None = filler for a gap > 10 s)
chain = []

is_building = False  # True while a Make Song run (countdown + play_song_thread) is active
is_setting_delays = False  # True while a Set Delays run (countdown + apply_delay_tool) is active

# Delay tool support (the in-game Tool 6 / Delay Timer UI)
# - delay_tool_pos: screen position of the in-game Delay Timer UI (input/apply)
delay_tool_pos = None

# Input steps in frames (frame = 1 / "Lowest expected FPS"). The game takes input once per
# frame; the painter measured that a click held shorter than ~33 ms drops the NEXT click.
WIGGLE_FRAMES = 1   # after each cursor move, so the game sees the cursor on the target
HOLD_FRAMES = 1     # mouse button held down
KEY_FRAMES = 2      # after a tool key, Ctrl/Shift press or release, paste, Enter
# Set from the GUI in the Tk thread right before a run starts (threads never read Tk vars).
frame_s = 1 / 30
nudge_px = 2.4

COUNTDOWN_S = 5       # time to switch to Roblox before a run starts
stop_event = threading.Event()  # F7: stop now
pause_event = threading.Event()  # F8: stop after the current batch / delay group
guard = None          # Guard of the running job: every wait and click goes through it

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
overlay_shown = False
columns_override = None
rows_override = None
notes_by_tick = {}  # tick -> list of NBS keys (only 33..57, no Tempo Changer)
last_overlay_mapping = None
# Screen position of every delay cell (len = len(chain)) or None
tick_positions = None
# Dirty flag: set True when mapping/visuals need redraw
overlay_dirty = True
# Keep last-drawn params to avoid redrawing unchanged overlay
_last_drawn_params = None

# ---------------- Optional log file ----------------
APP_DIR = os.path.dirname(sys.executable if getattr(sys, "frozen", False) else os.path.abspath(__file__))
LOG_PATH = os.path.join(APP_DIR, "musicnote.log")
PROGRESS_PATH = os.path.join(APP_DIR, "progress.json")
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
    if not done.wait(timeout):
        raise Interrupted("the app window did not respond (clipboard)")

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
    metric = ctypes.windll.user32.GetSystemMetrics  # 76..79: the whole virtual desktop
    return (timing.absolute_coordinate(x, metric(76), max(2, metric(78))),
            timing.absolute_coordinate(y, metric(77), max(2, metric(79))))

def enable_dpi_awareness():
    """Work in physical pixels, so the cursor reads back exactly where it was sent. Before Tk."""
    try:
        ctypes.windll.user32.SetProcessDpiAwarenessContext(ctypes.c_void_p(-4))
    except AttributeError:
        ctypes.windll.user32.SetProcessDPIAware()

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
    req = {note: 0 for note in NOTE_NAMES}
    for keys in notes_by_tick.values():
        counter = {}
        for key in keys:
            name = timing.note_name(key)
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
    """Compute the screen position of every delay cell from the 4 grid corners (rows left to right)."""
    global last_overlay_mapping, tick_positions, overlay_dirty

    last_overlay_mapping = None
    tick_positions = None
    overlay_dirty = True
    quad = [delay_grid[c] for c in CORNERS]
    if None in quad or not chain:
        return

    xs = [p[0] for p in quad]; ys = [p[1] for p in quad]
    width = max(1, max(xs) - min(xs)); height = max(1, max(ys) - min(ys))
    count = len(chain)
    if columns_override:
        cols = columns_override
    elif rows_override:
        cols = math.ceil(count / rows_override)
    else:
        cols = compute_best_columns(width, height, count)
    rows = rows_override or math.ceil(count / cols)
    try:
        positions = timing.grid_points(quad, cols, rows, count)
    except ValueError as e:
        # may run on the F6 capture thread, so the message goes through root.after
        root.after(0, lambda m=str(e): (output_text.insert(tk.END, f"Grid: {m}\n"), output_text.see(tk.END)))
        return

    last_overlay_mapping = {
        'cols': cols,
        'rows': rows,
        'cell_w': width / cols,
        'cell_h': height / rows,
        'width': width,
        'height': height,
        'min_x': min(xs),
        'min_y': min(ys),
        'count': count,
    }
    tick_positions = positions

# ---------------- NBS loader ----------------
def load_nbs():
    global chain, song_name

    if _warn_if_run_active("load a new song"):
        return

    file_path = filedialog.askopenfilename(filetypes=[("NBS files", "*.nbs")])
    if not file_path:
        return

    try:
        song = pynbs.read(file_path)
        tempo = float(song.header.tempo)
        changer_ids = {16 + i for i, inst in enumerate(song.instruments)
                       if getattr(inst, 'name', '') == 'Tempo Changer'}
        tempo_changes = {n.tick: n.pitch / 15.0 for n in song.notes if n.instrument in changer_ids}
        keys_by_tick, skipped = {}, 0
        for n in song.notes:
            if n.instrument in changer_ids:
                continue
            if timing.NOTE_MIN <= n.key <= timing.NOTE_MAX:
                keys_by_tick.setdefault(n.tick, []).append(n.key)
            else:
                skipped += 1
        new_chain = timing.plan_chain(keys_by_tick, tempo, tempo_changes)
    except Exception as e:
        output_text.insert(tk.END, f"Failed to load NBS file: {e}\n")
        output_text.see(tk.END)
        return

    notes_by_tick.clear()
    notes_by_tick.update(keys_by_tick)
    chain = new_chain
    song_name = os.path.basename(file_path)

    fillers = sum(c.tick is None for c in chain)
    output_text.delete(1.0, tk.END)
    output_text.insert(tk.END, f"Loaded: {os.path.basename(file_path)}  |  tempo {tempo:g} t/s, "
                               f"{len(tempo_changes)} tempo change(s)\n")
    output_text.insert(tk.END, f"Connections: {sum(len(k) for k in notes_by_tick.values())}"
                               f"  |  skipped {skipped} note(s) outside F#0..F#24\n")
    output_text.insert(tk.END, f">>> DELAY BLOCKS NEEDED: {len(chain)} <<<"
                               f"{f'  ({fillers} empty, for gaps over 10 s)' if fillers else ''}\n")
    output_text.insert(tk.END, f"Tool 6 groups: {len(timing.tool6_groups(chain))}\n")
    output_text.insert(tk.END, "Cell | Tick | Delay(s) | Notes\n")
    output_text.insert(tk.END, "-" * 60 + "\n")
    for i, cell in enumerate(chain):
        notes_str = ", ".join(timing.note_name(k) for k in notes_by_tick.get(cell.tick, []))
        tick_str = "-" if cell.tick is None else str(cell.tick)
        output_text.insert(tk.END, f"{i:4d} | {tick_str:>4} | {cell.value_cs / 100:8.2f} | {notes_str or '<empty>'}\n")
    output_text.insert(tk.END, "-" * 60 + "\n")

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
    if None in delay_grid.values() or not chain:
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
    if last_overlay_mapping is None or tick_positions is None:
        return

    # collect current visual params to detect change
    try:
        user_dot_size = int(dot_size_var.get())
        if user_dot_size < 1:
            user_dot_size = None
    except Exception:
        user_dot_size = None

    params = (
        last_overlay_mapping['cols'], last_overlay_mapping['rows'],
        last_overlay_mapping['width'], last_overlay_mapping['height'],
        user_dot_size, overlay_transparent_supported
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

    # draw only cells within overlay bounds, relative to the overlay window
    for abs_x, abs_y in tick_positions:
        x_local = abs_x - min_x
        y_local = abs_y - min_y
        if x_local < -dot_r or x_local > width + dot_r or y_local < -dot_r or y_local > height + dot_r:
            continue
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

def move_and_click_abs(x, y):
    """Jump next to the target and onto it (the game needs a non-zero mouse delta to notice it),
    then click. Every step lasts whole frames (1 / FPS) so the game takes it in its input step.
    """
    x, y = int(round(x)), int(round(y))
    for px in (int(round(x + nudge_px)), x):
        guard.check()
        ax, ay = to_absolute_coords(px, y)
        _send_input_mouse(ax, ay, MOUSEEVENTF_MOVE | MOUSEEVENTF_ABSOLUTE | MOUSEEVENTF_VIRTUALDESK)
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


def apply_delay_tool(settings, start=1):
    """Use the in-game delay tool (slot 6 / Delay Timer UI) to set delay times on all delay
    blocks: one pass per value (timing.tool6_groups), Shift-click to select, paste the value.
    """
    global current_tool

    if not chain or tick_positions is None:
        _log("No delay cells or positions; delay tool step skipped.\n")
        return
    if delay_tool_pos is None:
        _log("Delay Timer UI position not captured; delay tool step skipped.\n")
        return

    set_file_logging(settings["log"])
    current_tool = None
    equip_tool(6)
    guard.wait(settings["tool6_open_s"])

    groups = timing.tool6_groups(chain)
    _log(f"Delay tool: {len(groups)} delay group(s) to apply.\n")
    log.info("set delays: song=%s delays=%d groups=%d settings=%s", song_name, len(chain), len(groups), settings)

    plan_id = progress.fingerprint(chain)
    for n, (value_cs, cells) in enumerate(groups, 1):
        if n < start:
            continue
        if pause_event.is_set():
            _log(f"Paused before delay group {n}/{len(groups)}. Press Set Delays to resume.\n")
            return
        started = time.perf_counter()
        # Press 6 twice to deselect the previous group and re-arm the tool
        _press('6')
        _press('6')

        move_and_click_abs(*tick_positions[cells[0]])
        if len(cells) > 1:
            _hold_key_and_click('shift', [tick_positions[i] for i in cells[1:]])

        # Focus the Delay Timer UI, paste value, press Enter
        guard.wait(settings["value_wait_s"])
        move_and_click_abs(*delay_tool_pos)

        value_str = f"{value_cs / 100:.2f}"

        # Clipboard access must go through the main thread (Tk requirement), and it has to
        # FINISH before ctrl+v fires right below, so this is a blocking dispatch.
        def _set_clipboard(v=value_str):
            root.clipboard_clear()
            root.clipboard_append(v)
        _tk_call_sync(_set_clipboard)

        _press('ctrl+v')
        _press('enter')
        # press 6 twice to save and deselect
        _press('6')
        _press('6')

        progress.update(PROGRESS_PATH, "delays", id=plan_id, done=n)
        _log(f"Delay tool: applied {value_str} to {len(cells)} delays.\n")
        log.info("group %d/%d value=%s delays=%d first_cell=%d total=%.2fs",
                 n, len(groups), value_str, len(cells), cells[0], time.perf_counter() - started)


# ---------------- Play logic ----------------
def play_song_thread(settings, start=1):
    """Runs the Make Song build, one batch (note, capture slot) at a time: click the batch's
    first delay, Ctrl-click the rest, release Ctrl, click the note, wait for the lag.
    Guarded / flagged by play_song(), which sets is_building and checked the note captures.
    """
    global current_tool

    current_tool = None  # force real re-equip at start of every new build, ignore stale cache
    batches = timing.plan_batches(chain, notes_by_tick)
    times = timing.cell_times(chain)
    set_file_logging(settings["log"])
    log.info("make song: song=%s delays=%d batches=%d settings=%s", song_name, len(chain), len(batches), settings)
    equip_tool(4)
    plan_id = progress.fingerprint(batches)

    for n, batch in enumerate(batches, 1):
        if n < start:
            continue
        if pause_event.is_set():
            _log(f"Paused before batch {n}/{len(batches)}. Press Make Song to resume.\n")
            return
        started = time.perf_counter()
        _log(f"[{n}/{len(batches)}] {batch.note} #{batch.slot + 1}: {len(batch.cells)} delay(s), "
             f"{batch.connections_before} connection(s) already in the build\n")
        progress.update(PROGRESS_PATH, "build", id=plan_id, done=n - 1, dirty=True)
        try:
            move_and_click_abs(*tick_positions[batch.cells[0]])
            if len(batch.cells) > 1:
                _hold_key_and_click('ctrl', [tick_positions[i] for i in batch.cells[1:]])
            move_and_click_abs(*note_positions[batch.note][batch.slot])
        except Interrupted:
            _log(f"Batch {n} was cut off: its delays may still be selected. Clear the selection "
                 "in game before clicking any delay with tool 4.\n")
            raise
        progress.update(PROGRESS_PATH, "build", id=plan_id, done=n, dirty=False)  # the note is clicked
        selected = time.perf_counter() - started
        wait_s = timing.wait_after_note(
            settings["base_s"], settings["per_delay_ms"] / 1000, settings["per_100_conn_ms"] / 100000,
            len(batch.cells), batch.connections_before)
        log.info("batch %d/%d note=%s capture=%d delays=%d connections_before=%d song=%.2f-%.2fs "
                 "select=%.2fs wait=%.2fs", n, len(batches), batch.note, batch.slot + 1, len(batch.cells),
                 batch.connections_before, times[batch.cells[0]], times[batch.cells[-1]], selected, wait_s)
        guard.wait(wait_s)

    _log("Build done. Use 'Set Delays' to apply timing.\n")


def _run_job(label, job):
    """Count down, make sure Roblox is in front, then run job() under a Guard (worker thread).
    Nothing is clicked before job(): a stray click with tool 4 could connect or disconnect."""
    global guard
    for remaining in range(COUNTDOWN_S, 0, -1):
        _log(f"{label} in {remaining}...  switch to Roblox, tool NOT in hand  (F7 cancels)\n")
        if stop_event.wait(1.0):
            break
    if stop_event.is_set():
        _log("Cancelled before start.\n")
        return
    hwnd, title = foreground_window()
    if "roblox" not in title.lower():
        _log("Not started: Roblox was not the active window after the countdown.\n")
        return
    try:
        guard = make_guard(hwnd)
        job()
    except Interrupted as e:
        log.info("STOPPED: %s", e)
        _log(f"STOPPED: {e}.\n")
    except Exception as e:
        log.exception("run stopped by an error")
        _log(f"Error, run stopped: {e!r}\n")

def _grid_preflight_warnings():
    """Shared grid-related checks used by both Make Song and Set Delays.
    Returns a list of warning strings (empty if everything's fine).
    """
    warnings = []

    if None in delay_grid.values():
        warnings.append("  ✗ Delay grid corners not set (all 4: Top Left, Top Right, Bottom Right, Bottom Left)")
    elif last_overlay_mapping is None or tick_positions is None:
        warnings.append("  ✗ Grid mapping not computed — check the 'Grid:' message above "
                        "(corner order, or Cols/Rows too small for the delay count)")
    return warnings


def _start_settings():
    """Read and check the timing numbers in the Tk thread and set frame_s / nudge_px for the run.
    Raises ValueError with a message for the player."""
    global frame_s, nudge_px
    try:
        s = {
            "fps": float(expected_fps_var.get()),
            "nudge_px": float(wiggle_amp_var.get()),
            "base_s": float(wait_base_var.get()),
            "per_delay_ms": float(wait_per_delay_var.get()),
            "per_100_conn_ms": float(wait_per_100_conn_var.get()),
            "tool6_open_s": float(delay_tool_wait_var.get()),
            "value_wait_s": float(value_field_wait_var.get()),
        }
    except (tk.TclError, ValueError):
        raise ValueError("Timing settings must be numbers") from None
    if s["fps"] <= 0 or min(s.values()) < 0:
        raise ValueError("FPS must be above 0 and every wait 0 or more")
    frame_s = 1 / s["fps"]
    nudge_px = max(1.0, s["nudge_px"])
    s["log"] = bool(log_enabled_var.get())
    return s


def find_heard_time():
    """Show which delay plays at the typed second and which batches connect its notes."""
    try:
        seconds = float(heard_var.get().replace(",", "."))
    except ValueError:
        seconds = None
    if seconds is None or not chain:
        output_text.insert(tk.END, "Load a song and type a time in seconds (e.g. 85).\n")
    else:
        cell, hits = timing.find_heard(chain, timing.plan_batches(chain, notes_by_tick), seconds)
        tick = chain[cell].tick
        output_text.insert(tk.END, f"At {seconds:g} s: cell {cell} (tick {'-' if tick is None else tick}), "
                                   f"plays at {timing.cell_times(chain)[cell]:.2f} s\n")
        for n, batch in hits:
            output_text.insert(tk.END, f"  batch {n}: {batch.note} #{batch.slot + 1} "
                                       f"({len(batch.cells)} delays, {batch.connections_before} connections before)\n")
    output_text.see(tk.END)


def _ask_start(part, done, total, dirty):
    """Ask where to continue a plan that was started before; None = cancel. Main thread only."""
    if part == "delays":
        return simpledialog.askinteger(
            "Resume Set Delays", f"{done} of {total} delay groups were set.\nStart at group:",
            initialvalue=done + 1, minvalue=1, maxvalue=total, parent=root)
    if done >= total:
        again = messagebox.askyesno(
            "Already built", "This song was already built completely.\nBuilding again on the same "
            "grid REMOVES connections.\n\nBuild from batch 1?", default="no", parent=root)
        return 1 if again else None
    warning = ("\n\nBatch %d was cut off: clear the selection in game FIRST, or its delays "
               "get connected wrongly." % (done + 1)) if dirty else ""
    return simpledialog.askinteger(
        "Resume Make Song", f"{done} of {total} batches are connected.{warning}\n\n"
        "Starting at a batch that is already connected removes it.\nStart at batch:",
        initialvalue=done + 1, minvalue=1, maxvalue=total, parent=root)


def choose_start(part, plan, total):
    """First batch / delay group for this run, or None to cancel."""
    try:
        state = progress.saved(PROGRESS_PATH, part, progress.fingerprint(plan))
    except (OSError, ValueError) as e:
        if not messagebox.askyesno("Saved progress unreadable", f"{e}\n\nStart from the beginning?",
                                   default="no", parent=root):
            return None
        return 1
    if not state or (state["done"] == 0 and not state.get("dirty")):
        return 1
    if part == "delays" and state["done"] >= total:
        return 1  # setting a value again is harmless
    return _ask_start(part, state["done"], total, bool(state.get("dirty")))


def play_song():
    global is_building

    if is_building:
        output_text.insert(tk.END, "Still finishing previous run — please wait a moment before restarting.\n")
        return

    if is_setting_delays:
        output_text.insert(tk.END, "Set Delays is currently running — please wait for it to finish first.\n")
        return

    # ---------------- Pre-flight checks ----------------
    warnings = []

    if not chain:
        warnings.append("  ✗ No NBS file loaded (or file has no notes)")

    warnings.extend(_grid_preflight_warnings())
    try:
        settings = _start_settings()
    except ValueError as e:
        warnings.append(f"  ✗ {e}")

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
    batches = timing.plan_batches(chain, notes_by_tick)
    start = choose_start("build", batches, len(batches))
    if start is None:
        return

    is_building = True

    # ---------------- Minimize if option checked ----------------
    if minimize_on_play_var.get():
        try:
            root.iconify()
        except Exception:
            pass

    stop_event.clear()
    pause_event.clear()

    def _worker():
        global is_building
        try:
            _run_job("Make Song", lambda: play_song_thread(settings, start))
        finally:
            is_building = False

    threading.Thread(target=_worker, daemon=True).start()
# ---------------- GUI construction (compact) ----------------
enable_dpi_awareness()
root = tk.Tk()
root.title("Music macro v2.1")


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
for corner in CORNERS:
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

tk.Label(ctrl3, text="Lowest expected FPS (1 frame = 1/FPS):").pack(side="left", padx=(8,0))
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

# Timing (defaults with margin: fewer mistakes matter more than speed)
# Wait after each note click = base + per delay in the batch + per 100 connections already built
wait_base_var = tk.DoubleVar(value=1.0)           # s
wait_per_delay_var = tk.DoubleVar(value=3.0)      # ms per delay in the batch (server lag)
wait_per_100_conn_var = tk.DoubleVar(value=10.0)  # ms per 100 connections in the build (client lag)
delay_tool_wait_var = tk.DoubleVar(value=2.0)     # s: Tool 6 window opening
value_field_wait_var = tk.DoubleVar(value=0.6)    # s: before clicking the Tool 6 value field

def _spin(parent, label, var, to, increment, padx=(8, 0)):
    tk.Label(parent, text=label).pack(side="left", padx=padx)
    tk.Spinbox(parent, from_=0, to=to, increment=increment, width=6, textvariable=var).pack(side="left", padx=4)

# Row 1: dot size + wait after a note click
ctrl2 = tk.Frame(root)
ctrl2.pack(fill="x", padx=6)

tk.Label(ctrl2, text="Overlay dot size (px):").pack(side="left")
dot_size_spin = tk.Spinbox(ctrl2, from_=1, to=8, width=3, textvariable=dot_size_var)
dot_size_spin.pack(side="left", padx=4)

_spin(ctrl2, "Wait after note: base (s)", wait_base_var, 30, 0.1)
_spin(ctrl2, "+ ms/delay", wait_per_delay_var, 100, 0.5, padx=(4, 0))
_spin(ctrl2, "+ ms/100 connections", wait_per_100_conn_var, 1000, 1, padx=(4, 0))

# Options row (always on top checkbox is added below)
options_frame = tk.Frame(root)
options_frame.pack(fill="x", padx=6, pady=(6,4))

# Log file + "which batch made the mistake I heard"
log_enabled_var = tk.BooleanVar(value=False)
heard_var = tk.StringVar()
tk.Checkbutton(options_frame, text="Write log file", variable=log_enabled_var).pack(side="left", padx=(4, 8))
tk.Label(options_frame, text="Mistake heard at (s)").pack(side="left")
heard_entry = tk.Entry(options_frame, textvariable=heard_var, width=7)
heard_entry.pack(side="left", padx=4)
heard_entry.bind("<Return>", lambda e: find_heard_time())
tk.Button(options_frame, text="Find", command=find_heard_time).pack(side="left")

# Delay tool controls: capture the Delay Timer UI position + Tool 6 waits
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

_spin(delay_tool_frame, "Tool 6 open (s)", delay_tool_wait_var, 10, 0.5)
_spin(delay_tool_frame, "Before value field (s)", value_field_wait_var, 10, 0.1)

overlay_status_var = tk.StringVar(value="Overlay: hidden")
status_label = tk.Label(root, textvariable=overlay_status_var)
status_label.pack(side="left", padx=6)

def run_set_delays():
    global is_setting_delays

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

    try:
        settings = _start_settings()
    except ValueError as e:
        warnings.append(f"  ✗ {e}")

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
    start = choose_start("delays", chain, len(timing.tool6_groups(chain)))
    if start is None:
        return
    is_setting_delays = True

    stop_event.clear()
    pause_event.clear()

    if minimize_on_play_var.get():
        try:
            root.iconify()
        except Exception:
            pass

    def _worker():
        global is_setting_delays
        try:
            _run_job("Set Delays", lambda: apply_delay_tool(settings, start))
        finally:
            is_setting_delays = False

    threading.Thread(target=_worker, daemon=True).start()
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
    options_frame,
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
    stop_event.set()
    _release_stuck_keys()  # the worker thread dies with the app, maybe while holding a key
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
    # Only set the flag: releasing Ctrl/Shift here, under a running click, could turn it into a
    # plain connecting click. The worker releases its own keys when the guard stops it.
    global current_tool
    stop_event.set()
    current_tool = None
    _log("F7 pressed, stopping.\n")
keyboard.on_press_key("f7", _on_f7)

def _on_f8(e=None):
    pause_event.set()
    _log("F8 pressed, pausing after the current batch / delay group.\n")

keyboard.on_press_key("f8", _on_f8)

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
