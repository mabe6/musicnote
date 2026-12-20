"""Logic of the studio, no window: notes and speed blocks on a grid of columns, MIDI/NBS import, NBS export,
the delay plan.

A note is (column, key, instrument): key 33..57 (F#0..F#24, the game's 25 notes). One column is one tick: 0.01 s at
100 % speed. A speed block {column: percent} changes how long every column from there on takes; it is saved as a
Note Block Studio "Tempo Changer" block, which the macro reads too.
"""
import os
import sys
from bisect import bisect_right, insort
from collections import Counter, namedtuple
from math import ceil, floor, inf
from pathlib import Path

import pynbs

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent / "midi2nbs"), str(HERE.parent / "musicnote"), str(HERE.parent)]  # the last: as a
# folder inside the macro's
import midi2nbs  # MIDI parsing and the NBS writer
import timing    # the macro's note names and NBS tick -> seconds

KEY_MIN, KEY_MAX = timing.NOTE_MIN, timing.NOTE_MAX
T_MIN = GAP_MIN = 5   # the game's shortest delay: 0.05 s (so also the first column a note can be in)
DELAY_MAX = 1000      # and its longest: 10 s
NOTE = "note block"   # the default instrument: the game's note block
TEMPO = "Tempo Changer"
SPEED_MIN, SPEED_MAX = 10, 1000  # percent
DRUMS = {2, 3, 4}     # Note Block Studio's bass drum, snare and click
HELD = {"random jetsound"}  # sounds as long as it is powered: each note has a length, its delay's value (0.01 s)
HOLD = 100            # the length a new one gets: 1 s
# The game cuts sounds when too many ring at once (user, 19.12: a little is fine, in Rush E the music was lost; also a
# Roblox benchmark: past a few hundred sounds, audio drops out). Each note rings RING, the note block's sound. Peaks over
# the 156 songs in musicnote/Music: most under 70, Erika 71, Universal Collapse 68; Rush E 2226, ROUND AND ROUND 855.
MELODY, UNDER = 0.7, 2  # _melody_on_top: a melody track's share of top notes; notes under
SAME = 2  # 0.01 s: the same note again this soon is not heard as a second one (reduced)
RING, VOICES, CHORD = 174, 70, 12  # 0.01 s; sounds ringing at once; notes at one moment (user: 12 is still ok)

# General MIDI names, as Note Block Studio's MIDI import window shows them (its midi_instruments.gml)
GM = ('Acoustic Grand Piano', 'Bright Acoustic Piano', 'Electric Grand Piano', 'Honky-tonk Piano', 'Electric Piano 1',
      'Electric Piano 2', 'Harpsichord', 'Clavinet', 'Celesta', 'Glockenspiel', 'Music Box', 'Vibraphone', 'Marimba',
      'Xylophone', 'Tubular Bells', 'Dulcimer', 'Drawbar Organ', 'Percussive Organ', 'Rock Organ', 'Church Organ',
      'Reed Organ', 'Accordion', 'Harmonica', 'Bandoneon', 'Acoustic Guitar (nylon)', 'Acoustic Guitar (steel)',
      'Electric Guitar (jazz)', 'Electric Guitar (clean)', 'Electric Guitar (muted)', 'Overdriven Guitar',
      'Distortion Guitar', 'Guitar Harmonics', 'Acoustic Bass', 'Electric Bass (finger)', 'Electric Bass (pick)',
      'Fretless Bass', 'Slap Bass 1', 'Slap Bass 2', 'Synth Bass 1', 'Synth Bass 2', 'Violin', 'Viola', 'Cello',
      'Contrabass', 'Tremolo Strings', 'Pizzicato Strings', 'Orchestral Harp', 'Timpani', 'String Ensemble 1',
      'String Ensemble 2', 'Synth Strings 1', 'Synth Strings 2', 'Choir Aahs', 'Voice Oohs', 'Synth Voice',
      'Orchestra Hit', 'Trumpet', 'Trombone', 'Tuba', 'Muted Trumpet', 'French Horn', 'Brass Section', 'Synth Brass 1',
      'Synth Brass 2', 'Soprano Sax', 'Alto Sax', 'Tenor Sax', 'Baritone Sax', 'Oboe', 'English Horn', 'Bassoon',
      'Clarinet', 'Piccolo', 'Flute', 'Recorder', 'Pan Flute', 'Blown Bottle', 'Shakuhachi', 'Whistle', 'Ocarina',
      'Lead 1 (square)', 'Lead 2 (sawtooth)', 'Lead 3 (calliope)', 'Lead 4 (chiff)', 'Lead 5 (charang)',
      'Lead 6 (voice)', 'Lead 7 (fifths)', 'Lead 8 (bass + lead)', 'Pad 1 (new age)', 'Pad 2 (warm)',
      'Pad 3 (polysynth)', 'Pad 4 (choir)', 'Pad 5 (bowed)', 'Pad 6 (metallic)', 'Pad 7 (halo)', 'Pad 8 (sweep)',
      'FX 1 (rain)', 'FX 2 (soundtrack)', 'FX 3 (crystal)', 'FX 4 (atmosphere)', 'FX 5 (brightness)', 'FX 6 (goblins)',
      'FX 7 (echoes)', 'FX 8 (sci-fi)', 'Sitar', 'Banjo', 'Shamisen', 'Koto', 'Kalimba', 'Bag pipe', 'Fiddle',
      'Shanai', 'Tinkle Bell', 'Agogo', 'Steel Drums', 'Woodblock', 'Taiko Drum', 'Melodic Tom', 'Synth Drum',
      'Reverse Cymbal', 'Guitar Fret Noise', 'Breath Noise', 'Seashore', 'Bird Tweet', 'Telephone Ring',
      'Helicopter', 'Applause', 'Gunshot')
DRUM_NAMES = dict(enumerate((
    'Cutting Noise (SFX)', 'Snare Roll', 'Finger Snap', 'High Q', 'Slap', 'Scratch Push', 'Scratch Pull', 'Sticks',
    'Square Click', 'Metronome Click', 'Metronome Bell', 'Bass Drum 2', 'Bass Drum 1', 'Side Stick', 'Snare Drum 1',
    'Hand Clap', 'Snare Drum 2', 'Low Tom 2', 'Closed Hi-hat', 'Low Tom 1', 'Pedal Hi-hat', 'Mid Tom 2', 'Open Hi-hat',
    'Mid Tom 1', 'High Tom 2', 'Crash Cymbal 1', 'High Tom 1', 'Ride Cymbal 1', 'Chinese Cymbal', 'Ride Bell',
    'Tambourine', 'Splash Cymbal', 'Cowbell', 'Crash Cymbal 2', 'Vibraslap', 'Ride Cymbal 2', 'High Bongo',
    'Low Bongo', 'Mute High Conga', 'Open High Conga', 'Low Conga', 'High Timbale', 'Low Timbale', 'High Agogo',
    'Low Agogo', 'Cabasa', 'Maracas', 'Short Whistle', 'Long Whistle', 'Short Guiro', 'Long Guiro', 'Claves',
    'High Wood Block', 'Low Wood Block', 'Mute Cuica', 'Open Cuica', 'Mute Triangle', 'Open Triangle', 'Shaker',
    'Jingle Bell', 'Bell Tree', 'Castanets', 'Mute Surdo', 'Open Surdo'), 24))  # MIDI drum note -> name

# Drums are left out even with game sounds: none is like a drum (17.12, against Windows' GM drums: a bass drum's sound is
# at 60-80 Hz and over in 0.1 s, the lowest game sound is at 150 Hz and rings 0.4-0.9 s; hi-hats are at 8-9 kHz, the
# brightest game sound at 4 kHz). Megalovania with a wooden door and a glue splat for them: "awful", twice.
GAME_PATCHES = {115: "camera shutter switch", 116: "door wooden", 117: "blast magnet close", 118: "splat glueblock",
                119: "pew reverse", 125: "motor loop", 127: "cannon shot"}  # MIDI instruments with no tune to keep

# value and time in 0.01 s; parent = index of the delay that starts this one (None: the start button)
Delay = namedtuple("Delay", "value parent time keys normal", defaults=(False,))  # normal: not Legacy


def time_of(column, speeds):
    """When a note in this column plays, in 0.01 s: the macro's own rounding of the same tempo changes."""
    return floor(timing.song_time(column, 100, speeds) * 100 + 0.5)  # 100 % = 100 ticks/s, so percent = ticks/s


def column_at(seconds, speeds):
    """The inverse of time_of, without the rounding: where the playhead is."""
    start, begins, tps = 0, 0.0, 100
    for column, percent in sorted(speeds.items()):
        t = begins + (column - start) / tps
        if t > seconds:
            break
        start, begins, tps = column, t, percent
    return start + (seconds - begins) * tps


def plan(notes, held=()):
    """The delays to build for (time, key) pairs. Each delay is started by the latest earlier delay at least 0.05 s
    before it, so notes can be 0.01 s apart: two delays started together by one, with values 0.01 s different. Where
    notes are further apart this is the usual straight chain.
    A held sound (time, length, key), the jet, gets a delay of its own in the normal mode: started at time - length,
    it turns on after its value and stays on as long, so value = length. A delay of the chain is there to start it
    (an empty one if no note is)."""
    keys = {}
    for t, key in notes:
        keys.setdefault(t, []).append(key)
    for t, length, _ in held:
        keys.setdefault(t - length, [])
    onsets = sorted(keys)
    delays, by_time = [], []  # by_time: (time, index), sorted

    def add(time, parent, chord):
        delays.append(Delay(time - (0 if parent is None else delays[parent].time), parent, time, chord))
        insort(by_time, (time, len(delays) - 1))

    lead = max(0, GAP_MIN - onsets[0])  # a jet longer than the time before it: the song starts later after the button
    if len(onsets) > 1 and onsets[1] - onsets[0] < GAP_MIN:  # both cannot hang off the start button
        lead = max(lead, 2 * GAP_MIN - onsets[0])
        add(GAP_MIN, None, [])
    at = {}  # onset -> its delay
    for onset in onsets:
        target = onset + lead
        i = bisect_right(by_time, (target - GAP_MIN, inf)) - 1
        parent = by_time[i][1] if i >= 0 else None
        base = 0 if parent is None else delays[parent].time
        parts = ceil((target - base) / DELAY_MAX)  # a pause over 10 s needs several delays
        for n in range(1, parts + 1):
            add(base + (target - base) * n // parts, parent, sorted(keys[onset]) if n == parts else [])
            parent = len(delays) - 1
        at[onset] = parent
    for t, length, key in sorted(held):  # last, so none of them starts another
        delays.append(Delay(length, at[t - length], t + lead, [key], True))
    return delays


class _Parser(pynbs.Parser):
    def read_string(self):
        """Our names are UTF-8; pynbs reads cp1252 and refuses the bytes it does not have."""
        raw = self.fileobj.read(int.from_bytes(self.fileobj.read(4), "little"))
        try:
            return raw.decode("utf-8")
        except UnicodeDecodeError:
            return raw.decode("cp1252", "replace")


def _read_nbs(path, report, instruments=None):
    """([(column, MIDI pitch, instrument)], speeds) of an .nbs. A file at 100 ticks/s (ours, or midi2nbs --exact)
    keeps its ticks as columns and its tempo changers as speed blocks; any other has its timing baked into columns."""
    with open(path, "rb") as f:
        nbs = _Parser(f).read_file()
    first = nbs.header.default_instruments  # the number of the first custom one: 16, in old files 10
    custom = {first + i: getattr(inst, "name", "") for i, inst in enumerate(nbs.instruments)}
    changes = {n.tick: n.pitch / 15.0 for n in nbs.notes if custom.get(n.instrument) == TEMPO}
    notes = [n for n in nbs.notes if custom.get(n.instrument) != TEMPO]
    drums = sum(n.instrument in DRUMS for n in notes)
    if drums:
        report.append(f"drum notes left out: {drums}")
        notes = [n for n in notes if n.instrument not in DRUMS]
    if instruments is not None:
        unknown = {i for i, name in custom.items() if name != TEMPO and name not in instruments}
        lost = sum(n.instrument in unknown for n in notes)
        if lost:
            report.append(f"notes of sounds the game does not have, now note blocks: {lost}")
            custom = {i: name for i, name in custom.items() if i not in unknown}
    tempo = float(nbs.header.tempo)
    ours = (tempo == 100 and all(n.tick + 1 >= T_MIN for n in notes)
            and all(t >= T_MIN and v.is_integer() and SPEED_MIN <= v <= SPEED_MAX for t, v in changes.items()))

    def column(tick):
        return tick + 1 if ours else floor(timing.song_time(tick + 1, tempo, changes) * 100 + 0.5)

    raw = [(column(n.tick), n.key + 21, custom.get(n.instrument) or NOTE) for n in notes]  # +21: MIDI pitch
    held = {r: n.pitch if GAP_MIN <= n.pitch <= DELAY_MAX else HOLD for r, n in zip(raw, notes) if r[2] in HELD}
    return raw, ({t: int(v) for t, v in changes.items()} if ours else {}), held


def midi_parts(path):
    """What the MIDI import window lists: ({(channel, patch): notes}, {drum note: notes}); channel 10 is the drums."""
    events = midi2nbs.parse_midi(Path(path).read_bytes())[1]
    return Counter((n[5], n[6]) for n in events if n[5] != 9), Counter(n[1] for n in events if n[5] == 9)


def suggest(path, instruments, game=False):
    """What the import window starts with, in load's terms: ({(channel, patch): (instrument, octaves)}, {drum note:
    (instrument or None, key)}). Every part is the note block, none moved on its own: load moves the whole song to
    where most notes fit the game's 25 (a part moved alone could go over the melody: Erika, 19.12; over the 156 songs
    in musicnote/Music the top line is right at 90.5 % of onsets this way, 88.6 % with each part moved to fit). With
    game, the tuneless MIDI instruments get the game sound that suits them, when it is among the instruments. Drums
    are left out (a game sound can still be chosen for one by hand)."""
    events = midi2nbs.parse_midi(Path(path).read_bytes())[1]
    parts = {}
    for part in {(n[5], n[6]) for n in events if n[5] != 9}:
        sound = GAME_PATCHES.get(part[1]) if game else None
        parts[part] = (sound if sound in instruments else NOTE, 0)
    return parts, {drum: (None, 45) for drum in {n[1] for n in events if n[5] == 9}}


def _melody_on_top(raw, track_of, shift):
    """(raw, the melody's tracks) with the melody on top: Erika (19.12) had its tune
    under chords and a bass folded up into it, and every note in the game is as loud and rings 1.7 s. The melody is
    the top note of the tracks whose top note is the song's top note at MELODY of their moments. The
    other note-block notes stay under the melody note still ringing (an octave down, or left out), at most UNDER at a
    moment: the lowest and the highest. One block a note: two were louder, but filled the game's limit (user, 19.12)."""
    lo, hi = midi2nbs.LO, midi2nbs.HI
    at, rest_of = {}, []
    for (column, pitch, instrument), track in zip(raw, track_of):
        if instrument == NOTE:
            at.setdefault(column, []).append((pitch + shift, track))
        else:
            rest_of.append((column, pitch, instrument))
    tops, moments = Counter(), Counter()
    for here in at.values():
        top = max(q for q, _ in here)
        tops.update({track for q, track in here if q == top})  # every track with the top note: Erika's chords have it too
        moments.update({track for _, track in here})
    lead = {track for track in moments if tops[track] >= MELODY * moments[track]}
    if not lead:
        return raw, lead

    def fold(q):
        return lo + (q - lo) % 12 if q < lo else hi - (hi - q) % 12 if q > hi else q
    out, last = rest_of, None
    for column in sorted(at):
        mine = [q for q, track in at[column] if track in lead]
        if mine:
            last = column, fold(max(mine))
            out.append((column, last[1] - shift, NOTE))
        ceiling = last[1] - 1 if last and column - last[0] < RING else hi
        under = []
        for q in sorted({q for q, _ in at[column]} - {max(mine, default=None)}):
            q = fold(q)
            while q > ceiling and q - 12 >= lo:
                q -= 12
            if q <= ceiling and q not in under:
                under.append(q)
        under.sort()
        out += [(column, q - shift, NOTE) for q in (under[:1] + under[-1:] if len(under) > 1 else under)[:UNDER]]
    return out, lead


def reduced(notes, speeds):
    """The notes without those that strike again what struck SAME or less before: heard as one, yet each rings on and
    fills the game's limit. A held sound stays, as each has its own length."""
    kept, last = set(), {}
    for n in sorted(notes):
        t = time_of(n[0], speeds)
        if n[2] in HELD or t - last.get(n[1:], -inf) > SAME:
            kept.add(n)
            last[n[1:]] = t
    return kept


def click_places(notes, speeds, counts=None, thin=False):
    """(moments that strike more than CHORD notes or bring more than VOICES sounds ringing at once, notes to leave out
    so none does): each of those keeps the highest, then the lowest, then the next from the top, as many as fit. With
    thin, the count of a double note that fits only in part is lowered in counts."""
    at, counts = {}, {} if counts is None else counts
    for n in notes:
        at.setdefault(n[0], []).append(n)
    rung, places, out = [], 0, set()  # rung: when each kept sound started, in order
    for column in sorted(at):
        t = time_of(column, speeds)
        ringing = len(rung) - bisect_right(rung, t - RING)
        chord = sorted(at[column], key=lambda n: n[1])
        room = min(CHORD, VOICES - ringing)
        if sum(counts.get(n, 1) for n in chord) > room:
            places += 1
            if thin:
                kept = 0
                for n in dict.fromkeys([chord[-1], chord[0]] + chord[-2:0:-1]):  # a lone note is first and last
                    fits = min(counts.get(n, 1), room - kept)
                    if fits <= 0:
                        out.add(n)
                    elif fits == 1:
                        counts.pop(n, None)  # one block: a plain note
                    elif fits < counts.get(n, 1):
                        counts[n] = fits
                    kept += max(fits, 0)
        rung += [t] * sum(counts.get(n, 1) for n in chord if n not in out)
    return places, out


def load(path, parts=None, drums=None, doubles=None, trim=None, clicks=False, melody=False,
         reduce=False, instruments=None):
    """(notes, speed blocks, lines telling what had to change, {held note: length}, {double note: blocks}) from a .mid
    or .nbs file. For a MIDI, what the import window chose: parts {(channel, patch): (instrument or None to leave out,
    octaves up)} and drums {drum note: (instrument or None, key)}; anything not given is the note block, and drums are
    left out. doubles, for a note that lands on another (same time, key and instrument): "merge" (a MIDI's default),
    "spread" (it moves an octave, merging only if none is free) or "keep" (an .nbs's default: it is one more block, as
    the macro builds it). trim (a MIDI's default): the silence before the first note is cut, so the song starts at
    the first moment the game can play a note (the macro would build the silence as delays). clicks: notes are left
    out where too many blocks still ringing would be struck again at once (click_places). melody: the melody on top
    and the rest under it (_melody_on_top). reduce: every note is one block, and one that
    strikes again at once is left out (reduced). instruments: the sounds there are; notes of any other in an .nbs
    become note blocks, as the macro leaves out what is none."""
    path = Path(path)
    report, speeds, fixed, held = [], {}, [], {}  # fixed: drums, each on the one key it was given
    if path.suffix.lower() in (".mid", ".midi"):
        div, events, tempos, _ = midi2nbs.parse_midi(path.read_bytes())
        seconds = midi2nbs.tick_seconds(div, tempos)
        raw, left, track_of = [], 0, []
        for n in events:
            column = floor(seconds(n[0]) * 100 + 0.5)
            instrument, value = (drums or {}).get(n[1], (None, 0)) if n[5] == 9 else \
                (parts or {}).get((n[5], n[6]), (NOTE, 0))
            if instrument is None:
                left += 1
            elif n[5] == 9:
                fixed.append((column, value, instrument))
            else:
                raw.append((column, n[1] + 12 * value, instrument))
                track_of.append((n[4], n[5]))  # with the channel: a one-track MIDI has all its parts in one
        if left:
            report.append(f"notes left out (Ignore): {left}")
    else:
        raw, speeds, held = _read_nbs(path, report, instruments)
    if not raw and not fixed:
        return set(), {}, report + ["no notes in the file"], {}, {}
    shift = midi2nbs.best_shift([(0, pitch) for _, pitch, _ in raw])
    folded = sum(not midi2nbs.LO <= pitch + shift <= midi2nbs.HI for _, pitch, _ in raw)
    first = min(c for c, _, _ in raw + fixed)
    midi = path.suffix.lower() in (".mid", ".midi")
    if midi and melody:
        raw, lead = _melody_on_top(raw, track_of, shift)
        if lead:
            lead = sorted({t for t, _ in lead})
            report.append(f"melody on top: track{'s' * (len(lead) > 1)} {', '.join(str(t + 1) for t in lead)}; "
                          f"under it at most {UNDER} notes")
    offset = T_MIN - first if (midi if trim is None else trim) else max(0, T_MIN - first)
    if offset < 0:
        before = time_of(first, speeds)
        speeds = {max(T_MIN, c + offset): v for c, v in sorted(speeds.items())}  # the last one before it wins
        report.append(f"silence at the start cut: {(before - time_of(T_MIN, speeds)) / 100:.2f} s")
    doubles = doubles or ("merge" if midi else "keep")
    blocks, moved, lo, hi = Counter(), 0, midi2nbs.LO, midi2nbs.HI
    # the ones that fit first, then the folded ones nearest the 25: with spread, one that lands on another goes to the
    # nearest free octave of its row instead of merging with it
    for c, pitch, instrument in sorted(raw, key=lambda r: (max(lo - r[1] - shift, r[1] + shift - hi, 0), r)):
        p = pitch + shift
        octaves = sorted(range(lo + (p - lo) % 12, hi + 1, 12), key=lambda q: abs(q - p))  # the first: fold's
        q = next((q for q in octaves if (c + offset, q - 21, instrument) not in blocks), octaves[0]) \
            if doubles == "spread" else octaves[0]
        moved += q != octaves[0]
        blocks[(c + offset, q - 21, instrument)] += 1
    blocks.update((c + offset, key, instrument) for c, key, instrument in fixed)
    notes = set(blocks)
    counts = {n: v for n, v in blocks.items() if v > 1} if doubles == "keep" else {}
    merged = blocks.total() - len(notes) - sum(counts.values()) + len(counts)
    lengths = {(c + offset, midi2nbs.fold(pitch, shift) - 21, i): v for (c, pitch, i), v in held.items()}
    if reduce:
        blocks_before, notes = len(notes) + sum(counts.values()) - len(counts), reduced(notes, speeds)
        counts = {}
        report.append(f"reduce notes: {blocks_before - len(notes)} fewer")
    if clicks:
        before = sum(counts.get(n, 1) for n in notes)
        places, out = click_places(notes, speeds, counts, thin=True)
        notes -= out
        counts = {n: v for n, v in counts.items() if n not in out}
        lengths = {n: v for n, v in lengths.items() if n not in out}
        left = before - sum(counts.get(n, 1) for n in notes)  # blocks: a double note may keep some of its own
        if left:
            report.append(f"limit notes at once: {left} notes left out at {places} place{'s' * (places != 1)}")
    if shift:
        report.append(f"whole song moved by {shift // 12} octave(s)")
    if folded:
        report.append(f"moved by octaves: {folded} notes (the game has only 25)")
    if moved:
        report.append(f"moved an octave instead of merged: {moved}")
    kept = sum(counts.values()) - len(counts)
    if kept:
        at_once = Counter()  # the macro builds a note on as many blocks as it sounds at once, whatever the instrument
        for n in notes:
            at_once[n[:2]] += counts.get(n, 1)
        report.append(f"double notes kept: {kept} (one more block each; up to {max(at_once.values())} blocks of one "
                      f"note at once)")
    if merged:
        report.append(f"double notes merged: {merged}")
    return notes, speeds, report, lengths, counts


def save(path, notes, speeds, lengths=None, counts=None):
    """Write an .nbs at 100 ticks/s; the macro plays tick k at (k + 1) / 100 s (at 100 %), so column = tick + 1.
    A held sound's length goes in its fine pitch (the macro and the note block do not use it); a double note is there
    as often as its count (the macro builds that many blocks)."""
    if not notes:
        raise ValueError("no notes to save")
    custom = ([TEMPO] if speeds else []) + sorted({i for _, _, i in notes} - {NOTE})
    ids = {NOTE: 0, **{name: 16 + n for n, name in enumerate(custom)}}
    rows, used = [], Counter()
    for column, key, instrument in sorted(notes):
        length = [(lengths or {}).get((column, key, instrument), HOLD)] if instrument in HELD else []
        for _ in range((counts or {}).get((column, key, instrument), 1)):
            # tick, layer, instrument, key, volume
            rows.append((column - 1, used[column - 1], ids[instrument], key, 100, *length))
            used[column - 1] += 1
    for column, percent in sorted(speeds.items()):
        # a tempo changer at this tick: the columns from this one on take the new time
        rows.append((column, used[column], ids[TEMPO], 45, 100, percent * 15))  # NBS: ticks/s = fine pitch / 15
        used[column] += 1
    path = Path(path)
    temp = path.with_name(path.name + ".tmp")
    midi2nbs.write_nbs(temp, path.stem, 100, rows, max(used.values()), custom)
    try:
        os.replace(temp, path)  # a half-written file never replaces a good one
    except OSError:
        temp.unlink(missing_ok=True)
        raise


class Song:
    """The edited notes and speed blocks with undo and redo. Every change goes through change()."""

    def __init__(self, notes=(), speeds=None, lengths=None, counts=None):
        self._state = self._saved = self._freeze(notes, speeds or {}, lengths or {}, counts or {})
        self._past, self._future = [], []

    @staticmethod
    def _freeze(notes, speeds, lengths, counts):
        notes = frozenset(notes)  # a length is kept only for a held note that is there and not of the usual length
        return notes, tuple(sorted(speeds.items())), frozenset(
            (n, v) for n, v in lengths.items() if n in notes and n[2] in HELD and v != HOLD), frozenset(
            (n, v) for n, v in counts.items() if n in notes and v > 1)

    @property
    def notes(self):
        return self._state[0]

    @property
    def speeds(self):
        return dict(self._state[1])

    @property
    def lengths(self):
        """{held note: length in 0.01 s}; one that is not here has the usual HOLD."""
        return dict(self._state[2])

    @property
    def counts(self):
        """{double note: how many blocks it is}; one that is not here is one block."""
        return dict(self._state[3])

    @property
    def dirty(self):
        return self._state != self._saved

    def mark_saved(self):
        self._saved = self._state

    def mark_unsaved(self):
        """For a song that exists only as a copy, such as one recovered after a crash."""
        self._saved = None

    def change(self, notes=None, speeds=None, lengths=None, counts=None):
        state = self._freeze(self.notes if notes is None else notes, self.speeds if speeds is None else speeds,
                             self.lengths if lengths is None else lengths, self.counts if counts is None else counts)
        if state != self._state:
            self._past.append(self._state)
            self._future.clear()
            self._state = state

    def undo(self):
        if self._past:
            self._future.append(self._state)
            self._state = self._past.pop()

    def redo(self):
        if self._future:
            self._past.append(self._state)
            self._state = self._future.pop()

    def move(self, selection, dt, dk):
        """Move the selected notes and return where they are now; nothing moves if one would leave the grid."""
        moved = {(c, k, i): (c + dt, k + dk, i) for c, k, i in selection}
        if any(c < T_MIN or not KEY_MIN <= k <= KEY_MAX for c, k, _ in moved.values()):
            return set(selection)
        self.replace(moved)
        return set(moved.values())

    def replace(self, pairs):
        """Put each note in the place of the one it was made from ({old: new}), its length and count going along."""
        def along(values):  # a moved note's old place may be where another one lands
            return {**{n: v for n, v in values.items() if n not in pairs},
                    **{new: values[old] for old, new in pairs.items() if old in values}}
        self.change((self.notes - pairs.keys()) | set(pairs.values()), lengths=along(self.lengths),
                    counts=along(self.counts))
