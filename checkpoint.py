"""Zapisany stan (punkty, siatka, piosenka, ustawienia, postęp), jak checkpoint.py w malarzu."""
import hashlib
import json
import os
import tempfile

CORNERS = ("top_left", "bottom_right")


def default_state():
    return {
        "version": 2,
        "corners": {name: None for name in CORNERS},
        "notes": {},           # note name -> [[x, y], ...]
        # Roblox client area [left, top, right, bottom] when the points were captured:
        # a moved window shifts them, a resized one needs them captured again.
        "window_bounds": None,
        "cols": None,
        "rows": None,
        "song_path": None,
        "settings": {},        # GUI values by name
        "progress": {},        # "build" / "delays" -> {"id", "done", "dirty"}
        "linked": [],          # delays (from 0) the macro gave other links than a chain laid left to right has
    }


def fingerprint(plan):
    """Odróżnia plany: inna piosenka albo inny łańcuch = nie wolno wznawiać."""
    return hashlib.sha1(repr(plan).encode("utf-8")).hexdigest()


def moved(saved_bounds, bounds):
    """(dx, dy) when the window moved since the capture, None when it did not."""
    if saved_bounds is None or list(saved_bounds) == list(bounds):
        return None
    left, top, right, bottom = saved_bounds
    old, new = (right - left, bottom - top), (bounds[2] - bounds[0], bounds[3] - bounds[1])
    if old != new:
        raise ValueError(f"the Roblox window changed size since the points were captured "
                         f"({old[0]}x{old[1]} -> {new[0]}x{new[1]}). Restore its size, "
                         "or capture the points again.")
    return bounds[0] - left, bounds[1] - top


def _ints(value, length):
    return (isinstance(value, list) and len(value) == length
            and all(type(item) is int for item in value))


def _validate(raw):
    if not isinstance(raw, dict):
        raise ValueError("the saved state is not a JSON object")
    state = default_state()
    state.update({key: raw[key] for key in state if key in raw and key != "version"})
    if isinstance(state["corners"], dict):  # the 4-corner version: keep the two that are still used
        state["corners"] = {name: state["corners"].get(name) for name in CORNERS}
    if raw.get("version") != 2 and isinstance(state["settings"], dict):
        # version 1 waited 1 s after every note; that saved value must not override the new default
        state["settings"] = {k: v for k, v in state["settings"].items() if k != "base_s"}
    if isinstance(state["settings"], dict):  # waits used to be saved in seconds
        for old, new in (("base_s", "base_ms"), ("tool6_open_s", "tool6_open_ms"),
                         ("value_wait_s", "value_wait_ms")):
            if type(state["settings"].get(old)) in (int, float):
                state["settings"][new] = round(state["settings"].pop(old) * 1000)
    corners, notes, progress = state["corners"], state["notes"], state["progress"]
    checks = {
        "corners": isinstance(corners, dict)
        and all(point is None or _ints(point, 2) for point in corners.values()),
        "notes": isinstance(notes, dict)
        and all(isinstance(points, list) and all(_ints(point, 2) for point in points)
                for points in notes.values()),
        "window_bounds": state["window_bounds"] is None or _ints(state["window_bounds"], 4),
        "cols": state["cols"] is None or (type(state["cols"]) is int and state["cols"] > 0),
        "rows": state["rows"] is None or (type(state["rows"]) is int and state["rows"] > 0),
        "song_path": state["song_path"] is None or isinstance(state["song_path"], str),
        "settings": isinstance(state["settings"], dict),
        "linked": isinstance(state["linked"], list) and all(type(i) is int and i >= 0 for i in state["linked"]),
        "progress": isinstance(progress, dict)
        and all(isinstance(entry, dict) and isinstance(entry.get("id"), str)
                and type(entry.get("done")) is int and entry["done"] >= 0
                for entry in progress.values()),
    }
    bad = [name for name, ok in checks.items() if not ok]
    if bad:
        raise ValueError("invalid " + ", ".join(bad))
    return state


def load_state(path):
    """The saved state, or a fresh one plus a message if the file is unusable."""
    if not os.path.exists(path):
        return default_state(), None
    try:
        with open(path, encoding="utf-8") as handle:
            return _validate(json.load(handle)), None
    except (OSError, TypeError, ValueError) as error:
        return default_state(), f"checkpoint recovery: {error}"


def save_state(path, state):
    """Write the state atomically (a crash never leaves half a file)."""
    validated = _validate(json.loads(json.dumps(state)))  # tuples become lists
    folder = os.path.dirname(path) or "."
    os.makedirs(folder, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=".state.", suffix=".tmp", dir=folder)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(validated, handle, indent=2)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    except BaseException:
        try:
            os.unlink(temporary)
        except FileNotFoundError:
            pass
        raise
