"""Zapis postępu budowy i narzędzia 6 (atomowo, jak checkpoint.save_state w malarzu)."""
import hashlib
import json
import os
import tempfile


def fingerprint(plan):
    """Odróżnia plany: inna piosenka albo inny łańcuch = nie wolno wznawiać."""
    return hashlib.sha1(repr(plan).encode("utf-8")).hexdigest()


def _load(path):
    if not os.path.exists(path):
        return {}
    with open(path, encoding="utf-8") as handle:
        state = json.load(handle)  # JSONDecodeError is a ValueError
    if not isinstance(state, dict):
        raise ValueError(f"{path} does not hold saved progress")
    return state


def saved(path, part, plan_id):
    """Zapis części "build"/"delays" dla tego planu albo None. Zepsuty plik = ValueError."""
    entry = _load(path).get(part)
    return entry if isinstance(entry, dict) and entry.get("id") == plan_id else None


def update(path, part, **entry):
    try:
        state = _load(path)
    except ValueError:
        state = {}  # a broken file is replaced by the run that is happening now
    state[part] = entry
    fd, temporary = tempfile.mkstemp(prefix=".progress.", suffix=".tmp", dir=os.path.dirname(path) or ".")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(state, handle)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    except BaseException:
        os.unlink(temporary)
        raise
