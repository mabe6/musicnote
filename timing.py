"""Czysta logika makra (bez windll/keyboard/tk): łańcuch delayów, partie budowy, grupy narzędzia 6.

Czasy delayów trzymamy w setnych sekundy (int), bo gra ma krok 0,01 s i tak unikamy błędów floatów.
"""
import bisect
import math
from collections import namedtuple

NOTE_NAMES = [
    "F#0", "G1", "G#2", "A3", "A#4", "B5",
    "C6", "C#7", "D8", "D#9", "E10", "F11",
    "F#12", "G13", "G#14", "A15", "A#16", "B17",
    "C18", "C#19", "D20", "D#21", "E22", "F23", "F#24",
]
NOTE_MIN = 33
NOTE_MAX = 57
DELAY_MIN_CS = 5      # 0,05 s — limit gry
DELAY_MAX_CS = 1000   # 10 s — limit gry

Cell = namedtuple("Cell", "value_cs tick")  # tick None = pusty delay wstawiony przy przerwie > 10 s
Batch = namedtuple("Batch", "note slot cells connections_before")


def note_name(key):
    return NOTE_NAMES[key - NOTE_MIN] if NOTE_MIN <= key <= NOTE_MAX else f"Unknown({key})"


def song_time(tick, tempo, tempo_changes):
    """Sekundy od początku piosenki do początku ticka (zmiana tempa działa od swojego ticka)."""
    if tempo <= 0:
        raise ValueError("tempo musi być > 0")
    changes = sorted((t, v) for t, v in tempo_changes.items() if v > 0 and t < tick)
    total, cursor, current = 0.0, 0, tempo
    for t, v in changes:
        total += (t - cursor) / current
        cursor, current = t, v
    return total + (tick - cursor) / current


def plan_chain(notes_by_tick, tempo, tempo_changes):
    """Komórki łańcucha w kolejności siatki. Zaokrągla czas od początku piosenki, nie każdy delay osobno.

    Delay ticka t kończy się w song_time(t + 1) (tak jak dotąd: pierwszy delay liczy też tick 0).
    """
    cells, prev = [], 0
    for tick in sorted(t for t, keys in notes_by_tick.items() if keys):
        target = math.floor(song_time(tick + 1, tempo, tempo_changes) * 100 + 0.5)
        gap = target - prev
        if gap < DELAY_MIN_CS:
            cells.append(Cell(DELAY_MIN_CS, tick))  # nadwyżkę odrobią następne delaye
            prev += DELAY_MIN_CS
            continue
        parts = math.ceil(gap / DELAY_MAX_CS)
        for i in range(parts):
            value = gap * (i + 1) // parts - gap * i // parts
            cells.append(Cell(value, tick if i == parts - 1 else None))
        prev = target
    return cells


def plan_batches(chain, notes_by_tick):
    """Partie (nuta, pozycja): komórki do zaznaczenia z Ctrl przed jednym klikiem w nutę.

    Kolejność jak w music+++: nuty z największą liczbą połączeń najpierw, potem pozycje rosnąco.
    """
    by_note = {}
    for cell_index, cell in enumerate(chain):
        if cell.tick is None:
            continue
        slots = {}
        for key in notes_by_tick[cell.tick]:
            name = note_name(key)
            slot = slots.get(name, 0)
            slots[name] = slot + 1
            by_note.setdefault(name, {}).setdefault(slot, []).append(cell_index)
    order = sorted(by_note.items(), key=lambda item: -sum(len(c) for c in item[1].values()))
    batches, done = [], 0
    for name, slots in order:
        for slot in sorted(slots):
            batches.append(Batch(name, slot, slots[slot], done))
            done += len(slots[slot])
    return batches


def tool6_groups(chain):
    """[(wartość_cs, [komórki])], grupy w kolejności pierwszej komórki (czyli od lewego górnego rogu)."""
    groups = {}
    for i, cell in enumerate(chain):
        groups.setdefault(cell.value_cs, []).append(i)
    return list(groups.items())


def cell_times(chain):
    """Sekunda od startu w grze, w której gra każda komórka."""
    times, total = [], 0
    for cell in chain:
        total += cell.value_cs
        times.append(total / 100)
    return times


def cell_at_time(chain, seconds):
    """Komórka grająca najbliżej podanego czasu w grze (np. usłyszany błąd w 85 s)."""
    times = cell_times(chain)
    i = bisect.bisect_left(times, seconds)
    if i == len(times):
        return i - 1
    if i > 0 and seconds - times[i - 1] <= times[i] - seconds:
        return i - 1
    return i


def find_heard(chain, batches, seconds):
    """(komórka, [(numer partii od 1, partia)]) dla błędu usłyszanego w danej sekundzie."""
    cell = cell_at_time(chain, seconds)
    return cell, [(n, b) for n, b in enumerate(batches, 1) if cell in b.cells]

def absolute_coordinate(pixel, origin, size):
    """Wartość SendInput (0..65535), którą Windows zamienia z powrotem na dokładnie ten piksel."""
    return max(0, min(65535, ((int(pixel) - origin) * 65536 + size - 1) // size))


def _homography(quad):
    """Mapa z kwadratu jednostkowego na 4 rogi ekranu (jak geometry._homography w malarzu)."""
    matrix, values = [], []
    for (u, v), (x, y) in zip(((0, 0), (1, 0), (1, 1), (0, 1)), quad):
        matrix += [[u, v, 1, 0, 0, 0, -u * x, -v * x], [0, 0, 0, u, v, 1, -u * y, -v * y]]
        values += [x, y]
    for pivot in range(8):
        row = max(range(pivot, 8), key=lambda r: abs(matrix[r][pivot]))
        if abs(matrix[row][pivot]) < 1e-10:
            raise ValueError("rogi nie wyznaczają siatki")
        matrix[pivot], matrix[row] = matrix[row], matrix[pivot]
        values[pivot], values[row] = values[row], values[pivot]
        divisor = matrix[pivot][pivot]
        matrix[pivot] = [m / divisor for m in matrix[pivot]]
        values[pivot] /= divisor
        for r in range(8):
            factor = matrix[r][pivot]
            if r != pivot and factor:
                matrix[r] = [a - factor * b for a, b in zip(matrix[r], matrix[pivot])]
                values[r] -= factor * values[pivot]
    return values


def grid_points(quad, columns, rows, count):
    """Środki pierwszych `count` komórek, rzędami od lewej do prawej.

    `quad` to zewnętrzne rogi siatki w kolejności TL, TR, BR, BL; środki leżą pół komórki do środka.
    """
    if columns <= 0 or rows <= 0 or count > columns * rows:
        raise ValueError(f"siatka {columns}x{rows} nie mieści {count} delayów")
    turns = [(quad[(i + 1) % 4][0] - quad[i][0]) * (quad[(i + 2) % 4][1] - quad[(i + 1) % 4][1])
             - (quad[(i + 1) % 4][1] - quad[i][1]) * (quad[(i + 2) % 4][0] - quad[(i + 1) % 4][0])
             for i in range(4)]
    if not (all(t > 0 for t in turns) or all(t < 0 for t in turns)):
        raise ValueError("rogi muszą tworzyć wypukły czworokąt w kolejności TL, TR, BR, BL")
    h = _homography(quad)
    points = []
    for i in range(count):
        u, v = (i % columns + 0.5) / columns, (i // columns + 0.5) / rows
        d = h[6] * u + h[7] * v + 1
        points.append(((h[0] * u + h[1] * v + h[2]) / d, (h[3] * u + h[4] * v + h[5]) / d))
    return points


def wait_after_note(base_s, per_cell_s, per_connection_s, cells_in_batch, connections_before):
    """Czekanie po kliku w nutę: baza + a × delaye w partii + b × połączenia już w budowie."""
    return base_s + per_cell_s * cells_in_batch + per_connection_s * connections_before
