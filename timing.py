"""Czysta logika makra (bez windll/keyboard/tk): łańcuch delayów, partie budowy, grupy narzędzia 6.

Czasy delayów trzymamy w setnych sekundy (int), bo gra ma krok 0,01 s i tak unikamy błędów floatów.
"""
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


def plan_batches(chain, notes_by_tick, first_cell=0):
    """Partie (nuta, pozycja): komórki do zaznaczenia z Ctrl przed jednym klikiem w nutę.

    Kolejność jak w music+++: nuty z największą liczbą połączeń najpierw, potem pozycje rosnąco.
    Od first_cell: wcześniejsze delaye są już zbudowane (ich połączenia liczą się do lagu).
    """
    by_note, built = {}, 0
    for cell_index, cell in enumerate(chain):
        if cell.tick is None:
            continue
        if cell_index < first_cell:
            built += len(notes_by_tick[cell.tick])
            continue
        slots = {}
        for key in notes_by_tick[cell.tick]:
            name = note_name(key)
            slot = slots.get(name, 0)
            slots[name] = slot + 1
            by_note.setdefault(name, {}).setdefault(slot, []).append(cell_index)
    order = sorted(by_note.items(), key=lambda item: -sum(len(c) for c in item[1].values()))
    batches, done = [], built
    for name, slots in order:
        for slot in sorted(slots):
            batches.append(Batch(name, slot, slots[slot], done))
            done += len(slots[slot])
    return batches


def tool6_groups(chain, first_cell=0):
    """[(wartość_cs, [komórki])] od komórki first_cell, grupy w kolejności pierwszej komórki."""
    groups = {}
    for i, cell in enumerate(chain[first_cell:], first_cell):
        groups.setdefault(cell.value_cs, []).append(i)
    return list(groups.items())


def cell_times(chain):
    """Sekunda od startu w grze, w której gra każda komórka."""
    times, total = [], 0
    for cell in chain:
        total += cell.value_cs
        times.append(total / 100)
    return times


def absolute_coordinate(pixel, origin, size):
    """Wartość SendInput (0..65535), którą Windows zamienia z powrotem na dokładnie ten piksel."""
    return max(0, min(65535, ((int(pixel) - origin) * 65536 + size - 1) // size))


def grid_points(top_left, bottom_right, columns, rows, count, skew_x=0.0, skew_y=0.0):
    """Środki pierwszych `count` komórek, rzędami od lewej do prawej (jak w music+++).

    Dwa rogi to zewnętrzne rogi całej siatki; skew rozciąga kropki od środka (0.01 = 1 %).
    """
    if columns <= 0 or rows <= 0 or count > columns * rows:
        raise ValueError(f"siatka {columns}x{rows} nie mieści {count} delayów")
    left, right = sorted((top_left[0], bottom_right[0]))
    top, bottom = sorted((top_left[1], bottom_right[1]))
    centre_x, centre_y = (left + right) / 2, (top + bottom) / 2
    cell_w, cell_h = (right - left) / columns, (bottom - top) / rows
    return [(centre_x + (left + (i % columns + 0.5) * cell_w - centre_x) * (1 + skew_x),
             centre_y + (top + (i // columns + 0.5) * cell_h - centre_y) * (1 + skew_y))
            for i in range(count)]


TOPBAR_INSET = 58  # px: pasek Roblox u góry okna; GUI gry liczy skale od reszty okna (wyszło z pomiarów)


def tool_gui_points(width, height):
    """Środki (px od lewego górnego rogu okna gry) przycisku "Unbind block" narzędzia 4 i pola "Delay time"
    narzędzia 6 dla okna o danym rozmiarze.

    Zasada (pomiar na 8 rozmiarach okna 800-1920 x 599-1009, zawsze w prostokącie z pomiaru): GUI gry zajmuje okno
    bez paska u góry (wysokość H - 58). Przycisk (Select all i Unbind block to ten sam): od x = 2 px, szeroki na
    15 % okna, od 10 % do 18 % tej wysokości. Panel właściwości zaczyna się na 20 % tej wysokości i ma stały rozmiar,
    więc pole "Delay time" jest 170 px niżej, a jego środek w poziomie to 148 px.
    """
    area = height - TOPBAR_INSET
    return (2 + 0.075 * width, TOPBAR_INSET + 0.14 * area), (148.0, TOPBAR_INSET + 0.2 * area + 170)


# Komórki palety narzędzia 3 (rząd, numer w rzędzie) od czerwonego (najszybszy delay) do purpury (najwolniejszy).
PALETTE_LADDER = ((6, 10), (6, 0), (6, 1), (3, 3), (2, 3), (2, 6), (2, 7), (3, 8), (5, 10))
PALETTE_NAMES = ("red", "orange", "yellow", "green", "cyan", "blue", "dark blue", "violet", "purple")


def palette_size(width, height):
    """Bok kwadratowego panelu palety narzędzia 3 (okno gry width x height); zmierzone na 17 rozmiarach okna."""
    return max(266.0, min(0.2 * width + 16.2, 0.4 * height - 7))


def palette_points(width, height):
    """Środki komórek PALETTE_LADDER (px od lewego górnego rogu okna gry).

    Panel stoi przy lewej krawędzi, jego środek pionowy to 0,6 H - 57,5; siatka sześciokątna ma 13 rzędów po 7..13..7
    komórek, wyśrodkowanych poziomo. Wymiary siatki zmierzone przy boku 397 px (okno 1920 x 1009), reszta proporcjonalnie.
    """
    size = palette_size(width, height)
    scale = size / 397
    top = 0.6 * height - 57.5 - (size - 1) / 2
    points = []
    for row, number in PALETTE_LADDER:
        count = 13 - abs(row - 6)
        points.append((scale * (198 + (number - (count - 1) / 2) * 27.4), top + scale * (48.3 + 20.6 * row)))
    return points


def speed_class(value_cs, low_cs, high_cs, classes):
    """Klasa prędkości 0..classes-1 w skali logarytmicznej czasu: 0 = najkrótszy delay piosenki."""
    if high_cs <= low_cs:
        return 0
    return int(math.log(value_cs / low_cs) / math.log(high_cs / low_cs) * (classes - 1) + 0.5)


def paint_groups(chain):
    """[(klasa, [komórki])] od najszybszej klasy; klasy liczone z całego łańcucha, więc nie zmieniają się przy wznawianiu."""
    values = [cell.value_cs for cell in chain]
    low, high = min(values), max(values)
    groups = {}
    for i, value in enumerate(values):
        groups.setdefault(speed_class(value, low, high, len(PALETTE_LADDER)), []).append(i)
    return sorted(groups.items())


def paint_seconds(groups, frame_s):
    """Grupa koloru: klik w paletę i w każdy delay po 3 klatki, plus 2 klatki czekania po kliku w paletę."""
    return sum((len(cells) + 1) * 3 * frame_s + 2 * frame_s for _, cells in groups)


def wait_after_note(base_s, per_cell_s, per_connection_s, cells_in_batch, connections_before):
    """Czekanie po kliku w nutę: baza + a × delaye w partii + b × połączenia już w budowie."""
    return base_s + per_cell_s * cells_in_batch + per_connection_s * connections_before


def build_seconds(batches, frame_s, base_s, per_cell_s, per_connection_s):
    """Przewidywany czas budowy: klik = 3 klatki, Ctrl (wciśnij i puść) = 4, plus czekanie po nucie."""
    return sum((len(b.cells) + 1) * 3 * frame_s + (4 * frame_s if len(b.cells) > 1 else 0)
               + wait_after_note(base_s, per_cell_s, per_connection_s, len(b.cells), b.connections_before)
               for b in batches)


def delay_seconds(groups, frame_s, value_wait_s):
    """Grupa narzędzia 6: 6 klawiszy po 2 klatki, czekanie przed polem, kliki w delaye i pole, Shift."""
    return sum(12 * frame_s + value_wait_s + (len(cells) + 1) * 3 * frame_s
               + (4 * frame_s if len(cells) > 1 else 0) for _, cells in groups)
