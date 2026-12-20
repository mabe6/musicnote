"""MIDI -> NBS (Note Block Studio v5) converter that keeps every note.

Every note becomes a note block; simultaneous notes go to separate layers,
so chords are never collapsed. Pitches are folded by octaves into the
2-octave note-block range (F#3..F#5, NBS keys 33..57).
With --multi, low notes go to double bass and high notes to bell, so every
note keeps its original pitch (each instrument still uses keys 33..57).
With --roll, timing is 20 ticks/s (0.05 s) and chords become quick arpeggios
instead of stacked columns.
With --exact (for Build A Boat), timing is 100 ticks/s = the game's 0.01 s delay step, every tempo change is
followed, chords stay whole, drums are left out and notes closer than the game's shortest delay share a beat.
Usage: python midi2nbs.py in.mid out.nbs [--exact] [--multi] [--roll] [--analyze]
"""
import struct
import sys
from bisect import bisect_right
from collections import Counter, defaultdict
from fractions import Fraction
from math import floor, gcd
from pathlib import Path

LO, HI = 54, 78  # MIDI F#3..F#5 = note block range (2 octaves)


def read_vlq(d, i):
    v = 0
    while True:
        b = d[i]; i += 1
        v = (v << 7) | (b & 0x7F)
        if b < 0x80:
            return v, i


def parse_midi(data):
    assert data[:4] == b"MThd", "not a MIDI file"
    hlen, fmt, ntrk, div = struct.unpack(">IHHH", data[4:14])
    assert not div & 0x8000, "SMPTE timing not supported"
    pos = 8 + hlen
    notes, tempos, names = [], [], []
    # shortcut: one patch state for the whole file, read track by track; right when a patch is set before its notes
    patch = {}  # channel -> the last program change
    for t in range(ntrk):
        while pos + 8 <= len(data) and data[pos:pos + 4] != b"MTrk":  # an unknown chunk is skipped
            pos += 8 + int.from_bytes(data[pos + 4:pos + 8], "big")
        if pos + 8 > len(data):  # fewer tracks than the header says
            break
        (ln,) = struct.unpack(">I", data[pos + 4:pos + 8])
        i, end = pos + 8, pos + 8 + ln
        pos = end
        tick, status, on = 0, 0, {}
        while i < end:
            dt, i = read_vlq(data, i)
            tick += dt
            b = data[i]
            if b >= 0x80:
                status = b; i += 1
            if status == 0xFF:
                typ = data[i]; i += 1
                ln2, i = read_vlq(data, i)
                payload = data[i:i + ln2]; i += ln2
                if typ == 0x51:
                    tempos.append((tick, int.from_bytes(payload, "big")))
                elif typ == 0x03:
                    names.append(payload.decode("latin-1"))
            elif status in (0xF0, 0xF7):
                ln2, i = read_vlq(data, i); i += ln2
            else:
                hi = status & 0xF0
                nargs = 1 if hi in (0xC0, 0xD0) else 2
                args = data[i:i + nargs]; i += nargs
                ch = status & 0x0F
                if hi == 0xC0:
                    patch[ch] = args[0] & 0x7F
                elif hi == 0x90 and args[1] > 0:
                    on.setdefault((ch, args[0]), []).append((tick, args[1], patch.get(ch, 0)))
                elif hi == 0x80 or (hi == 0x90 and args[1] == 0):
                    lst = on.get((ch, args[0]))
                    if lst:
                        st, vel, prog = lst.pop(0)
                        notes.append((st, args[0], vel, tick - st, t, ch, prog))
        for (ch, p), lst in on.items():  # unterminated notes still count
            for st, vel, prog in lst:
                notes.append((st, p, vel, 0, t, ch, prog))
    return div, notes, tempos, names  # note: (tick, pitch, velocity, length, track, channel, patch)


def tick_seconds(div, tempos):
    """A function MIDI tick -> seconds from the start that follows every tempo change."""
    points = [(0, 0.0, 500000)]  # (tick, seconds, microseconds per beat)
    for tick, us in sorted(tempos, key=lambda x: x[0]):
        t0, s0, u0 = points[-1]
        points.append((tick, s0 + (tick - t0) * u0 / div / 1e6, us))
    starts = [x[0] for x in points]

    def seconds(tick):
        t0, s0, u0 = points[bisect_right(starts, tick) - 1]
        return s0 + (tick - t0) * u0 / div / 1e6
    return seconds


def exact_ticks(starts_s):
    """Note starts in seconds -> (NBS ticks of 0.01 s, how many notes moved, the biggest move in ticks).

    The game has no delay under 0.05 s, so a note closer than that to the previous beat joins it.
    The first beat lands on tick 4: the macro's first delay is then 0.05 s and every later gap is the real one.
    """
    wanted = [floor(x * 100 + 0.5) for x in starts_s]
    beat, anchor = {}, None
    for t in sorted(set(wanted)):
        if anchor is None or t - anchor >= 5:
            anchor = t
        beat[t] = anchor
    offset = max(0, 4 - min(beat.values()))
    moved = [t - beat[t] for t in wanted if t != beat[t]]
    return [beat[t] + offset for t in wanted], len(moved), max(moved, default=0)


def fold(p, shift):
    p += shift
    while p < LO:
        p += 12
    while p > HI:
        p -= 12
    return p


# --multi: (NBS instrument id, octave offset of its sample), each covers 2 octaves
INSTRUMENTS = [(0, 0), (1, -24), (7, 24)]  # harp first (wins shared F#3/F#5), double bass F#1-F#3, bell F#5-F#7


def place(p, shift, multi):
    """MIDI pitch -> (instrument, NBS key 33..57)."""
    if multi:
        for inst, off in INSTRUMENTS:
            if LO + off <= p <= HI + off:
                return inst, p - off - 21
        inst, off = INSTRUMENTS[1] if p < LO else INSTRUMENTS[2]
        return inst, fold(p - off, 0) - 21  # beyond F#1..F#7: fold as last resort
    return 0, fold(p, shift) - 21


def best_shift(notes):
    # whole-song octave shift that leaves the most notes untouched by folding
    return max((-36, -24, -12, 0, 12, 24, 36),
               key=lambda s: (sum(LO <= n[1] + s <= HI for n in notes), -abs(s)))


def grid_step(div, notes):
    # largest tick step that hits every note start exactly (if reasonable)
    g = 0
    for n in notes:
        g = gcd(g, n[0])
    if g >= div // 8:
        return g
    # grace notes make gcd tiny: take the coarsest of 1/16, 1/32, 1/64 that
    # puts at least 99% of notes exactly on the grid
    for step in (div // 4, div // 8, div // 16):
        if sum(n[0] % step != 0 for n in notes) <= len(notes) // 100:
            return step
    return div // 16


def write_nbs(path, title, tps, rows, nlayers, custom=()):
    """rows: (tick, layer, instrument, key, volume[, fine pitch]); custom: names of the instruments 16, 17, ...
    The title in cp1252: pynbs, the macro's reader, refuses a file with a byte cp1252 does not have (UTF-8 Ł)."""
    def s(x, encoding="utf-8"):
        b = x.encode(encoding, "replace")
        return struct.pack("<I", len(b)) + b
    length = max(r[0] for r in rows) + 1
    out = bytearray()
    out += struct.pack("<hBBHh", 0, 5, 16, length & 0xFFFF, nlayers)
    out += s(title, "cp1252") + s("") + s("") + s("MIDI conversion")
    out += struct.pack("<hBBBiiiii", int(round(tps * 100)), 0, 10, 4, 0, 0, 0, 0, 0)  # tempo, autosave, autosave min, time sig, 5 stats
    out += s("")  # imported file name
    out += struct.pack("<BBh", 0, 0, 0)  # loop off, max loops, loop start
    by_tick = defaultdict(list)
    for tick, layer, inst, key, vel, *fine in rows:
        by_tick[tick].append((layer, inst, key, vel, fine[0] if fine else 0))
    prev_tick = -1
    for tick in sorted(by_tick):
        if tick - prev_tick > 0xFFFF:
            raise ValueError(f"{tick - prev_tick} columns from one note to the next, at column {tick + 1}: an .nbs "
                             f"allows at most 65535")
        out += struct.pack("<H", tick - prev_tick); prev_tick = tick
        prev_layer = -1
        for layer, inst, key, vel, fine in sorted(by_tick[tick]):
            out += struct.pack("<h", layer - prev_layer); prev_layer = layer
            # panning 100 = centre
            out += struct.pack("<BBBBh", inst, key, vel, 100, fine)
        out += struct.pack("<h", 0)
    out += struct.pack("<h", 0)
    for i in range(nlayers):
        out += s(f"Layer {i + 1}") + struct.pack("<BBB", 0, 100, 100)
    out += struct.pack("<B", len(custom))
    for name in custom:
        out += s(name) + s("") + struct.pack("<BB", 45, 0)  # no sound file, base key, no key press
    Path(path).write_bytes(out)


def roll_ticks(notes, seconds, tps=20, spill=4):
    """Spread each chord into a quick arpeggio on a fixed tps grid: the top
    (melody) note stays on time, the rest follow high->low on the next free
    ticks before the next chord. Stacks only when there is no room."""
    groups = defaultdict(list)
    for i, n in enumerate(notes):
        groups[n[0]].append(i)
    starts = sorted(groups)
    want = [round(seconds(s) * tps) for s in starts]
    load, ticks = defaultdict(int), [0] * len(notes)
    order = [sorted(groups[s], key=lambda i: -notes[i][1]) for s in starts]
    for g, idx in enumerate(order):  # melody of every chord first, exactly on time
        load[want[g]] += 1; ticks[idx[0]] = want[g]
    for g, idx in enumerate(order):
        d = want[g]
        # rest may trail up to `spill` ticks, even past the next chord, into free ticks
        end = max(d, (want[g + 1] if g + 1 < len(starts) else d + len(idx)) - 1, d + spill)
        for i in idx[1:]:
            free = [t for t in range(d, end + 1) if load[t] == 0]
            t = free[0] if free else min(range(d, end + 1), key=lambda t: (load[t], t))
            load[t] += 1; ticks[i] = t
    return ticks


def convert(src, dst, analyze=False, multi=False, roll=False, exact=False):
    div, notes, tempos, names = parse_midi(Path(src).read_bytes())
    if exact:
        drums = sum(n[5] == 9 for n in notes)
        notes = [n for n in notes if n[5] != 9]
        print(f"drum notes left out: {drums}")
    assert notes, "no notes to convert"
    seconds = tick_seconds(div, tempos)
    tempo = tempos[0][1] if tempos else 500000
    bpm = 60_000_000 / tempo
    step = grid_step(div, notes)
    tps = Fraction(div, step) * Fraction(1_000_000, tempo)
    shift = 0 if multi else best_shift(notes)
    pitches = [n[1] for n in notes]
    print(f"PPQ={div} tempos={tempos} BPM={bpm:.2f} tracks={names}")
    print(f"notes={len(notes)} pitch range={min(pitches)}..{max(pitches)}")
    if not exact:
        print(f"grid={step} ticks -> {float(tps):.3f} tps, octave shift={shift}")
        off_grid = sum(n[0] % step != 0 for n in notes)
        print(f"notes off grid (rounded to nearest): {off_grid}")
    if analyze:
        return
    if exact:
        tps = Fraction(100)  # 0.01 s per tick
        ticks, moved, worst = exact_ticks([seconds(n[0]) for n in notes])
        print(f"100 tps, notes moved onto an earlier beat (< 0.05 s apart): {moved}, biggest move {worst * 10} ms")
        if not multi:
            folded = sum(not LO <= p + shift <= HI for p in pitches)
            print(f"notes outside the game's 25, moved by whole octaves: {folded} of {len(pitches)}")
    elif roll:
        tps = Fraction(20)  # 0.05 s per tick
        ticks = roll_ticks(notes, seconds)
    else:
        if len({us for _, us in tempos}) > 1:
            print("warning: this mode ignores tempo changes, use --exact")
        ticks = [int(round(n[0] / step)) for n in notes]
    # place every note: same tick -> next free layer, nothing dropped
    rows, used = [], defaultdict(int)
    for tick, (st, p, vel, *_) in sorted(zip(ticks, notes), key=lambda x: (x[0], -x[1][1])):
        layer = used[tick]; used[tick] += 1
        rows.append((tick, layer, *place(p, shift, multi), max(1, min(100, round(vel * 100 / 127)))))
    print(f"ticks with 1 note: {sum(v == 1 for v in used.values())}, stacked: {sum(v > 1 for v in used.values())}")
    nlayers = max(used.values())
    write_nbs(dst, Path(src).stem, float(tps), rows, nlayers)
    assert len(rows) == len(notes)
    assert all(33 <= r[3] <= 57 for r in rows)
    print("instruments used:", dict(sorted(Counter(r[2] for r in rows).items())))
    print(f"wrote {dst}: {len(rows)} note blocks, {nlayers} layers, length {max(r[0] for r in rows) + 1} ticks")


if __name__ == "__main__":
    convert(sys.argv[1], sys.argv[2], "--analyze" in sys.argv, "--multi" in sys.argv, "--roll" in sys.argv,
            "--exact" in sys.argv)
