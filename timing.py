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

# tick None = pusty delay (przerwa > 10 s, start, początek jetu albo przerwa na powtórzony fragment), (tick, n) = jet;
# to = numery delayów, które ten delay odpala; None = tylko następny w siatce (zwykły łańcuch)
Cell = namedtuple("Cell", "value_cs tick to", defaults=(None,))
Batch = namedtuple("Batch", "note slot cells connections_before")


def note_name(key):
    """Name of a note block's key; a game item is already named ("door wooden F#12")."""
    if isinstance(key, str):
        return key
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


HELD = {"random jetsound"}   # game items that sound while their delay is on (the studio's song.HELD)
HOLD_CS = 100                 # a jet's length when the file has none (the studio's song.HOLD)


def _at(tick, tempo, tempo_changes):
    """Czas nuty ticka w setnych s: koniec ticka, zaokrąglony od początku piosenki."""
    return math.floor(song_time(tick + 1, tempo, tempo_changes) * 100 + 0.5)


def plan_chain(notes_by_tick, tempo, tempo_changes, held=None, straight=False):
    """Komórki łańcucha w kolejności siatki, tak jak buduje je studio (babft_note_studio song.plan).

    Czas nuty ticka t = song_time(t + 1), zaokrąglony od początku piosenki (pierwszy delay liczy też tick 0). Każdy delay
    odpala ostatni delay, który kończy się co najmniej 0,05 s przed nim: dalsze nuty dają zwykły prosty łańcuch, a nuty
    bliżej siebie wiszą na jednym wcześniejszym delayu (dwa delaye odpalone razem, z wartościami różnymi o 0,01 s, grają
    co 0,01 s). Każda nuta przechodzi więc przez tyle delayów, ile nuta odpalona razem z nią, i nigdy nie przez mniej niż
    wcześniejsza: narzut gry (ok. 3 ms na delay) nie zmienia kolejności nut. Przerwa > 10 s: puste delaye po drodze.
    held = {klucz: długość w setnych s}: jet (klucz (tick, n) w notes_by_tick) gra, dopóki jego delay jest włączony,
    więc ma własny delay w trybie normalnym (nie Legacy) o wartości = długość, odpalany przez delay łańcucha w chwili
    czas − długość (pusty, jeśli tam nie ma nuty). Za długi jet na początku = piosenka startuje później po przycisku.
    Siatka trzyma razem delaye, które odpalają się po kolei, więc mało łączy różni się od prostej linii (Cell.to).
    straight (bez jetów): zawsze jedna prosta linia; nuty bliżej niż 0,05 s grają co 0,05 s, a nadwyżkę odrabiają
    następne przerwy.
    """
    held = held or {}

    def at(key):
        return _at(key if key not in held else key[0], tempo, tempo_changes)

    ticks, last = {}, -DELAY_MIN_CS  # time -> ticks that play then
    for key in sorted(key for key, keys in notes_by_tick.items() if keys and key not in held):
        last = max(at(key), last + DELAY_MIN_CS) if straight else at(key)
        ticks.setdefault(last, []).append(key)
    jets = [(key, at(key), held[key]) for key in sorted(held, key=lambda key: (at(key), key))]
    return _connect(ticks, jets)


def _connect(ticks, jets):
    """Łańcuch dla {czas w setnych s: ticki} (bez ticków = pusty delay w tej chwili) i jetów [(klucz, czas, długość)]."""
    for _, time, length in jets:
        ticks.setdefault(time - length, [])
    if not ticks:
        return []
    onsets = sorted(ticks)
    cells, parents, times, by_time = [], [], [], []  # by_time: (time, cell), sorted

    def add(value, parent, tick, time, chain=True):
        cells.append(Cell(value, tick))
        parents.append(parent)
        times.append(time)
        if chain:  # a jet starts nothing
            bisect.insort(by_time, (time, len(cells) - 1))

    lead = max(0, DELAY_MIN_CS - onsets[0])
    if len(ticks[onsets[0]]) > 1 or len(onsets) > 1 and onsets[1] - onsets[0] < DELAY_MIN_CS:
        lead = max(lead, 2 * DELAY_MIN_CS - onsets[0])  # only one delay hangs off the start button
        add(DELAY_MIN_CS, None, None, DELAY_MIN_CS)
    last = {}  # onset -> its delay
    for onset in onsets:
        target = onset + lead
        for tick in sorted(ticks[onset]) or [None]:
            i = bisect.bisect_right(by_time, (target - DELAY_MIN_CS, math.inf)) - 1
            parent = by_time[i][1] if i >= 0 else None
            base = 0 if parent is None else times[parent]
            parts = math.ceil((target - base) / DELAY_MAX_CS)
            for n in range(1, parts + 1):
                time = base + (target - base) * n // parts
                add(time - (0 if parent is None else times[parent]), parent, tick if n == parts else None, time)
                parent = len(cells) - 1
            last[onset] = parent
    for key, time, length in jets:
        add(length, last[time - length], key, time + lead, chain=False)
    return _grid_order(cells, parents)


def _grid_order(cells, parents):
    """Delaye po kolei w siatce: każdy z dzieci odpalanych przez delay zaczyna ciąg zaraz po nim (najkrótszy najpierw,
    więc siatka zostaje mniej więcej w kolejności czasu). Łącze różne od prostej linii ma tylko delay, który odpala
    więcej niż jeden albo kończy ciąg; to = numery odpalanych w nowej kolejności."""
    children, size = [[] for _ in cells], [1] * len(cells)
    for i in range(len(cells) - 1, 0, -1):  # a parent always comes before its children
        children[parents[i]].append(i)
        size[parents[i]] += size[i]
    order, stack = [], [0]
    while stack:
        i = stack.pop()
        order.append(i)
        stack.extend(sorted(children[i], key=lambda c: (-size[c], -c)))  # the smallest is taken next
    where = {old: new for new, old in enumerate(order)}
    chain = []
    for new, old in enumerate(order):
        kids = sorted(where[c] for c in children[old])
        straight = [new + 1] if new + 1 < len(order) else []
        chain.append(cells[old]._replace(to=None if kids == straight else tuple(kids)))
    return chain


def late_cs(chain, tempo, tempo_changes):
    """O ile setnych s później niż w piosence, licząc od pierwszej nuty, gra każdy delay z nutami (plan_chain straight)."""
    late = [round(time * 100) - _at(cell.tick, tempo, tempo_changes)
            for time, cell in zip(cell_times(chain), chain) if cell.tick is not None]
    return [cs - late[0] for cs in late]


def held_cells(chain):
    """Delaye jetów (klucz (tick, n)): w trybie normalnym, nie Legacy."""
    return [i for i, cell in enumerate(chain) if isinstance(cell.tick, tuple)]


REPEAT_MIN = 10   # komórek w powtórzonym fragmencie: krótszy oszczędza mniej, niż kosztują jego dodatkowe łącza


def find_repeats(tokens, min_len, max_len, usable):
    """[(długość, [starty])]: odcinki min_len..max_len równych tokenów, które występują 2+ razy bez nakładania.

    Najdłuższe pierwsze, token należy do jednego odcinka. Start 0 pomijamy: nic nie odpaliłoby go z łańcucha.
    usable(długość, starty) zwraca starty, które da się złożyć; reszta zostaje wolna dla krótszych odcinków.
    """
    n, ids = len(tokens), {}
    seq = [ids.setdefault(t, len(ids)) + 1 for t in tokens]
    mod, base = (1 << 61) - 1, 1_000_003
    prefix, power = [0], [1]
    for s in seq:
        prefix.append((prefix[-1] * base + s) % mod)
        power.append(power[-1] * base % mod)
    used, found = [False] * n, []
    for length in range(min(n // 2, max_len), min_len - 1, -1):
        by_hash = {}
        for start in range(1, n - length + 1):
            by_hash.setdefault((prefix[start + length] - prefix[start] * power[length]) % mod, []).append(start)
        for candidates in by_hash.values():
            exact = {}
            for start in candidates if len(candidates) > 1 else ():
                exact.setdefault(tuple(seq[start:start + length]), []).append(start)  # hash collisions
            for starts in exact.values():
                picked, end = [], 0
                for start in starts:
                    if start >= end and not any(used[start:start + length]):
                        picked.append(start)
                        end = start + length
                picked = usable(length, picked) if len(picked) > 1 else []
                if len(picked) > 1:
                    for start in picked:
                        used[start:start + length] = [True] * length
                    found.append((length, picked))
    return sorted(found, key=lambda stretch: stretch[1][0])


def fold_repeats(chain, notes_by_tick, min_len=REPEAT_MIN):
    """Powtórzony fragment budujemy raz (nuty łączymy raz), a łańcuch odpala go z każdego miejsca, w którym gra.

    Fragment to "gwiazda": każda jego nuta ma własny delay o czasie od startu fragmentu, a wszystkie odpala jeden delay
    linii głównej tuż przed fragmentem. Nuty w fragmencie mogą więc grać co 0,01 s. Linia główna czeka na fragment na
    JEDNYM delayu o czasie całego fragmentu. Ten delay i delay ostatniej nuty fragmentu mają tę samą wartość i startują
    razem, więc kończą się razem w każdym modelu narzutu gry (ok. 3 ms na delay), a każda nuta dostaje narzut tylko
    jednego delaya: nic nie trzeba dodawać ani mierzyć. Czas każdej nuty jak bez składania (cell_times).
    Powtórek szukamy w kolejności czasu (token = odstęp od poprzedniej chwili i jej nuty), resztę łączy _connect. Gdy
    pierwsza nuta fragmentu gra mniej niż 0,05 s po poprzedniej, odpala go dodatkowy pusty delay 0,05 s przed nią.
    Warunki: fragment trwa najwyżej DELAY_MAX_CS (nuty mają czas od startu w jednym delayu), a kolejne zagranie zaczyna
    się najwcześniej po podwójnym czasie fragmentu (delay jest zajęty przez swoją wartość po odpaleniu, więc wcześniejsze
    zagranie zgubiłoby nuty). Dłuższa powtórka i pętla grana bez przerwy składają się więc z kilku krótszych fragmentów.
    Fragmenty stoją na końcu siatki.
    Chwila, w której startuje jet, nie wchodzi do fragmentu: jet potrzebuje delaya linii głównej.
    """
    ticks, jets = {}, []
    for cell, seconds in zip(chain, cell_times(chain)):
        time = round(seconds * 100)
        if isinstance(cell.tick, tuple):
            jets.append((cell.tick, time, cell.value_cs))
        else:
            ticks.setdefault(time, []).extend([] if cell.tick is None else [cell.tick])
    onsets, jet_starts = sorted(ticks), {time - length for _, time, length in jets}
    gaps = [b - a for a, b in zip([0] + onsets, onsets)]
    tokens = [("jet", i) if t in jet_starts else
              (gaps[i], tuple(tuple(sorted(map(str, notes_by_tick[tick]))) for tick in ticks[t]))
              for i, t in enumerate(onsets)]

    def lead_total(i, length):   # from the delay that starts the fragment to its first and its last note
        lead = max(gaps[i], DELAY_MIN_CS)
        return lead, lead + onsets[i + length - 1] - onsets[i]

    def usable(length, starts):
        lead, total = lead_total(starts[0], length)
        kept = []
        for i in starts if total <= DELAY_MAX_CS else ():
            start = onsets[i] - lead   # a new delay too early would push the whole song later
            if (gaps[i] == lead or start - onsets[0] >= DELAY_MIN_CS or min(start, onsets[0]) >= 2 * DELAY_MIN_CS) \
                    and (not kept or onsets[i] - onsets[kept[-1]] >= 2 * total):
                kept.append(i)
        return kept

    main, fragments, starters = dict(ticks), [], {}   # starters: time of a main delay -> the fragment cells it fires
    added = []   # times at which the main line needs an empty delay: a fragment's start and its end
    max_len = max((bisect.bisect_right(onsets, t + DELAY_MAX_CS) - i for i, t in enumerate(onsets)), default=0)
    for length, kept in find_repeats(tokens, min_len, max_len, usable):
        lead, _ = lead_total(kept[0], length)
        cells = [Cell(t - onsets[kept[0]] + lead, tick, ())
                 for t in onsets[kept[0]:kept[0] + length] for tick in ticks[t]]
        for i in kept:
            starters.setdefault(onsets[i] - lead, []).extend(range(len(fragments), len(fragments) + len(cells)))
            added.append(onsets[i] - lead)
            end = i + length
            if end == len(onsets) or gaps[end] >= DELAY_MIN_CS:  # else no later note could hang off it
                added.append(onsets[end - 1])
            for t in onsets[i:end]:
                del main[t]
        fragments += cells
    if not fragments:
        return chain
    for time in added:
        main.setdefault(time, [])
    main = _connect(main, jets)
    main[-1] = main[-1]._replace(to=main[-1].to or ())
    at = {round(t * 100): i for i, t in enumerate(cell_times(main)) if not isinstance(main[i].tick, tuple)}
    for time, cells in starters.items():
        i = at[time]
        own = main[i].to if main[i].to is not None else (i + 1,)
        main[i] = main[i]._replace(to=(*own, *(len(main) + j for j in cells)))
    return main + fragments


def chain_edges(chain):
    """[(z, do)]: połączenia delay → delay; komórka łączy się z następną, chyba że jej `to` mówi inaczej."""
    return [(i, j) for i, cell in enumerate(chain)
            for j in (cell.to if cell.to is not None else ((i + 1,) if i + 1 < len(chain) else ()))]


def odd_delays(chain, first_cell=0):
    """Delaye, które odpala coś innego niż poprzedni w siatce. Gdy Make Song je odepnie (Unbind block) i zrobi ich łącza od
    nowa (link_groups), łańcuch połączony po kolei jest jak w planie, niezależnie od tego, jak były połączone przedtem:
    znika też złe łącze od poprzedniego. Delaya 1 (przycisk startu) to nigdy nie dotyczy."""
    return sorted({b for a, b in chain_edges(chain) if b != a + 1 and b >= first_cell})


def link_groups(chain, cells):
    """[([z, ...], do)]: łącza dotykające tych delayów. Kilka zaznaczonych (Ctrl) łączy z jednym jeden klik."""
    cells, groups = set(cells), {}
    for a, b in chain_edges(chain):
        if a in cells or b in cells:
            groups.setdefault(b, []).append(a)
    return [(sources, b) for b, sources in sorted(groups.items())]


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
    """Sekunda od startu w grze, w której gra każda komórka (najwcześniejsza, gdy startuje z kilku miejsc)."""
    times, out = [None] * len(chain), {}
    for a, b in chain_edges(chain):
        out.setdefault(a, []).append(b)
    todo = [0] if chain else []
    if chain:
        times[0] = chain[0].value_cs
    while todo:
        i = todo.pop()
        for j in out.get(i, ()):
            t = times[i] + chain[j].value_cs
            if times[j] is None or t < times[j]:
                times[j] = t
                todo.append(j)
    return [None if t is None else t / 100 for t in times]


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


# Kolor każdej komórki palety (rząd 0..12, numer w rzędzie), odczytany ze zrzutu okna 1920 x 1009: tylko do rysowania wyboru.
PALETTE_COLOURS = tuple(tuple("#" + c for c in row.split()) for row in (
    "2a472e 516d53 008e9a 1b2934 2154b9 0010b0 0010b0",
    "32661f 2b7f47 13edd3 5b5d69 527cae 335882 102adc 3d1585",
    "437b18 378e40 5c9a4b 00ffff 74869d 6e99ca 0d69ac 0000ff 592259",
    "2f7f22 50964c 818d64 01fe00 9ff3e9 9fa1ac 0989cf 8c5b9f 6225d1 7b007b",
    "848c7d 819869 8baa84 b9c3b0 afddff 9fadc0 04afec b480ff a75e9b 7b2f7b 6b327c",
    "c5b145 a9b748 96bc80 a9bc98 dfdedd cacbd1 80bbdb b1a7ff ff66cc ff00bf aa00aa 970000",
    "f5a216 faee0b a4be88 b1e3a4 ccfeca e5e4df b4d2e4 98c2db ff98dc ff5959 ff0000 c4281c 750000",
    "ebac3c f4c633 f7d66d fde88c fffecb e7e7ec c7d4e4 e0b2d0 d490bd be6862 a34b4b 562424",
    "d67341 da8341 efe5c4 fdf2ba f8f8f8 f2f3f3 e8bac8 ffc9c9 ff9494 965555 8f4c2a",
    "ae5807 e29a41 d4bd95 e2dbbb edeaea e9dada ffcc99 eab892 da867a 883e3e",
    "6f412a bc9a5d c7ac77 cabfa3 bbb3b2 cdcdcd d7c59a cc8e69 7c5c46",
    "70594c a1834f 957977 958988 aba89e af9483 966766 a05f35",
    "584337 7f683f 635f62 a3a2a5 69665c 5a4c42 6a3909"))


def palette_size(width, height):
    """Bok kwadratowego panelu palety narzędzia 3 (okno gry width x height); zmierzone na 17 rozmiarach okna."""
    return max(266.0, min(0.2 * width + 16.2, 0.4 * height - 7))


def palette_points(width, height, cells):
    """Środki komórek palety (rząd, numer) w px od lewego górnego rogu okna gry.

    Panel stoi przy lewej krawędzi, jego środek pionowy to 0,6 H - 57,5; siatka sześciokątna ma 13 rzędów po 7..13..7
    komórek, wyśrodkowanych poziomo. Wymiary siatki zmierzone przy boku 397 px (okno 1920 x 1009), reszta proporcjonalnie.
    """
    size = palette_size(width, height)
    scale = size / 397
    top = 0.6 * height - 57.5 - (size - 1) / 2
    points = []
    for row, number in cells:
        count = 13 - abs(row - 6)
        points.append((scale * (198 + (number - (count - 1) / 2) * 27.4), top + scale * (48.3 + 20.6 * row)))
    return points


def colour_distance(hex_a, hex_b):
    """Odległość dwóch kolorów '#rrggbb' w CIE Lab (dE76): ok. 2 ledwo widać, 20 i więcej to wyraźnie inny kolor."""
    return math.dist(_lab(hex_a), _lab(hex_b))


def _lab(colour):
    linear = [(c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4)
              for c in (int(colour[i:i + 2], 16) / 255 for i in (1, 3, 5))]
    x = (0.4124 * linear[0] + 0.3576 * linear[1] + 0.1805 * linear[2]) / 0.95047
    y = 0.2126 * linear[0] + 0.7152 * linear[1] + 0.0722 * linear[2]
    z = (0.0193 * linear[0] + 0.1192 * linear[1] + 0.9505 * linear[2]) / 1.08883
    x, y, z = ((t ** (1 / 3) if t > 216 / 24389 else (24389 / 27 * t + 16) / 116) for t in (x, y, z))
    return 116 * y - 16, 500 * (x - y), 200 * (y - z)


def _hue_key(colour):
    """Tęcza: czerwony, pomarańczowy, żółty, zielony, cyjan, niebieski, fiolet, róż; szarości i brązy na końcu."""
    lightness, a, b = _lab(colour)
    if math.hypot(a, b) < 15:
        return 1, lightness
    return 0, (math.atan2(b, a) - 0.6) % (2 * math.pi)


def hue_order(colours):
    return sorted(colours, key=_hue_key)


DARKEST_LIGHTNESS = 35   # CIE L (0 black .. 100 white): darker palette cells are used only when the others run out


def _farthest_first():
    """Komórki palety (rząd, numer) w kolejności: każda następna najdalej od wszystkich dotychczasowych (w oczach).

    Pierwsze m komórek to więc zestaw m kolorów rozstawionych najszerzej, jaki da się wybrać z palety.
    """
    cells = [(row, number) for row, colours in enumerate(PALETTE_COLOURS) for number in range(len(colours))]
    labs = [_lab(PALETTE_COLOURS[row][number]) for row, number in cells]
    chosen = [max(range(len(cells)), key=lambda i: math.hypot(labs[i][1], labs[i][2]))]  # start: the most vivid colour
    nearest = [math.dist(lab, labs[chosen[0]]) for lab in labs]
    while len(chosen) < len(cells):
        left = [i for i in range(len(cells)) if i not in chosen]
        bright = [i for i in left if labs[i][0] >= DARKEST_LIGHTNESS]  # a dark colour hides on a black delay: last
        best = max(bright or left, key=lambda i: nearest[i])
        chosen.append(best)
        nearest = [min(d, math.dist(lab, labs[best])) for d, lab in zip(nearest, labs)]
    return [cells[i] for i in chosen]


COLOUR_ORDER = _farthest_first()


def time_colours(times, chosen=None):
    """Komórka palety (rząd, numer) dla każdego z różnych czasów delayów piosenki (rosnąco): każdy czas swój kolor.

    `chosen` = {czas: komórka} wybrane przez gracza (czasy spoza piosenki nic nie zmieniają). Pozostałym czasom program
    bierze tyle pierwszych komórek z COLOUR_ORDER (najbardziej różne od siebie, bez wybranych przez gracza) i daje je
    od najszybszego do najwolniejszego w kolejności tęczy. Ten sam czas w innej piosence może dostać inny kolor.
    shortcut: powyżej 127 czasów kolory się powtarzają (paleta nie ma więcej), a pewnie nikt nie ma tylu czasów.
    """
    chosen = {t: tuple(cell) for t, cell in (chosen or {}).items() if t in times}
    pool = [cell for cell in COLOUR_ORDER if cell not in chosen.values()] or COLOUR_ORDER
    free = [t for t in times if t not in chosen]
    auto = sorted((pool[i % len(pool)] for i in range(len(free))),
                  key=lambda cell: _hue_key(PALETTE_COLOURS[cell[0]][cell[1]]))
    auto = dict(zip(free, auto))
    return [chosen.get(t) or auto[t] for t in times]

def paint_groups(chain):
    """[(czas w setnych s, [komórki])]: jedna grupa na każdy czas, od najszybszego."""
    groups = {}
    for i, cell in enumerate(chain):
        groups.setdefault(cell.value_cs, []).append(i)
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


def link_seconds(counts, frame_s, base_s, per_cell_s, value_wait_s):
    """Łączenie delayów spoza prostej linii; counts = ile delayów zaznacza każdy krok (jak partia w build_seconds).
    Pierwszy krok to Unbind block: czekanie przed nim i po nim."""
    return 2 * (value_wait_s + counts[0] * per_cell_s) + build_seconds([Batch("", 0, range(n), 0) for n in counts], frame_s, base_s, per_cell_s, 0)


def delay_seconds(groups, frame_s, value_wait_s, per_cell_s):
    """Grupa narzędzia 6: 8 klawiszy po 2 klatki, 4 czekania (dwa dłuższe o zaznaczone delaye), kliki w delaye i pole, Shift."""
    return sum(16 * frame_s + 4 * value_wait_s + 2 * len(cells) * per_cell_s + (len(cells) + 1) * 3 * frame_s
               + (4 * frame_s if len(cells) > 1 else 0) for _, cells in groups)
