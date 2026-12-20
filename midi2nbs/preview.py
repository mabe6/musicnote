"""Render an .nbs to WAV the way the Build A Boat macro will play it, with your own note sounds.

Usage: python preview.py song.nbs [out.wav] [--sounds DIR]

Note times and skipped notes come from the macro's own planner (the macro's timing.py), so a file edited in
Note Block Studio sounds like what the macro would build from it. DIR (default: sounds/ next to this file) holds
recordings named like the macro's notes: F#0.wav, F#12.wav, F#24.wav, ... A note without its own recording is
the nearest recorded one, pitch-shifted. The game's ~3 ms per delay is not simulated.
"""
import shutil
import subprocess
import sys
import wave
from pathlib import Path

import numpy as np
import pynbs

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent / "musicnote"), str(HERE.parent)]  # next to the macro, or a folder inside it
import timing  # the macro's planner: same rounding, same limits

RATE = 44100
NBS_DIR = Path(r"D:\PROGRAMY\Minecraft Note Block Studio")  # yours here: its ffmpeg and stand-in harp
STAND_IN = HERE / "sounds" / "F#12.wav"  # where there is no harp either: the game's own note


def macro_notes(path):
    """([(second, key)] as the built chain plays them, number of notes the macro skips)."""
    song = pynbs.read(str(path))
    changer_ids = {16 + i for i, inst in enumerate(song.instruments) if getattr(inst, "name", "") == "Tempo Changer"}
    changes = {n.tick: n.pitch / 15.0 for n in song.notes if n.instrument in changer_ids}
    by_tick, skipped = {}, 0
    for n in song.notes:
        if n.instrument in changer_ids:
            continue
        if timing.NOTE_MIN <= n.key <= timing.NOTE_MAX:
            by_tick.setdefault(n.tick, []).append(n.key)
        else:
            skipped += 1
    chain = timing.plan_chain(by_tick, float(song.header.tempo), changes)
    events = [(second, key) for cell, second in zip(chain, timing.cell_times(chain)) if cell.tick is not None
              for key in by_tick[cell.tick]]
    return events, skipped


def read_wav(path, any_rate):
    """A 16-bit WAV -> mono samples at RATE; None for anything else (with any_rate False, also at another rate)."""
    try:
        with wave.open(str(path), "rb") as w:
            rate, channels = w.getframerate(), w.getnchannels()
            if w.getsampwidth() != 2 or not (any_rate or rate == RATE):
                return None
            data = np.frombuffer(w.readframes(w.getnframes()), "<i2").reshape(-1, channels).mean(axis=1) / 32768
    except (wave.Error, EOFError):
        return None
    return np.interp(np.arange(0, len(data), rate / RATE), np.arange(len(data)), data).astype(np.float32)


def decode(path):
    """Any audio file -> mono samples at RATE, without the leading silence (it would delay the note). Without ffmpeg
    only a 16-bit WAV."""
    ffmpeg = shutil.which("ffmpeg") or NBS_DIR / "ffmpeg.exe"
    has_ffmpeg = Path(ffmpeg).exists()
    data = read_wav(path, any_rate=not has_ffmpeg)
    if data is None:
        if not has_ffmpeg:
            raise RuntimeError(f"{Path(path).name}: without ffmpeg only a 16-bit .wav can be read")
        raw = subprocess.run([str(ffmpeg), "-v", "error", "-i", str(path), "-f", "f32le", "-ac", "1", "-ar", str(RATE),
                              "-"], capture_output=True, check=True, stdin=subprocess.DEVNULL,
                             creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0)).stdout  # no console flashing
        data = np.frombuffer(raw, np.float32)
    loud = np.flatnonzero(np.abs(data) > 0.02 * np.abs(data).max(initial=0))
    assert loud.size, f"no sound in {path}"
    return data[loud[0]:]


def plain_tone(hz=369.99, seconds=1.74):
    """A note (F#12: 370 Hz) fading out as long as the game's note rings: for a computer with no recordings at all."""
    t = np.arange(round(seconds * RATE)) / RATE
    return 0.5 * np.sin(2 * np.pi * hz * t) * np.exp(-3 * t) * np.minimum(1, t / 0.005)  # 5 ms: no click


def load_samples(folder):
    """{key: samples} for all 25 notes of the game."""
    keys = {name.lower(): key for key, name in enumerate(timing.NOTE_NAMES, timing.NOTE_MIN)}
    recorded = {keys[f.stem.lower()]: decode(f) for f in Path(folder).glob("*") if f.stem.lower() in keys}
    if recorded:
        print(f"game recordings: {', '.join(timing.note_name(k) for k in sorted(recorded))}")
    else:
        harp = NBS_DIR / "Data" / "Sounds" / "harp.ogg"
        stand_in = next((p for p in (harp, STAND_IN) if p and p.exists()), None)
        print(f"NO GAME RECORDINGS in {folder}: using {stand_in or 'a plain tone'} as a stand-in")
        recorded = ({45: decode(stand_in)} if stand_in else  # both are F#12
                    {k: plain_tone(369.99 * 2 ** ((k - 45) / 12)) for k in keys.values()})  # each row as long, as in the game
    samples = {}
    for key in range(timing.NOTE_MIN, timing.NOTE_MAX + 1):
        source = min(recorded, key=lambda k: abs(k - key))
        data = recorded[source]
        samples[key] = np.interp(np.arange(0, len(data), 2 ** ((key - source) / 12)), np.arange(len(data)), data)
    return samples


def render(events, samples):
    starts = [round(second * RATE) for second, _ in events]
    out = np.zeros(max(start + len(samples[key]) for start, (_, key) in zip(starts, events)))
    for start, (_, key) in zip(starts, events):
        out[start:start + len(samples[key])] += samples[key]
    peak = np.abs(out).max()
    return out * (0.9 / peak) if peak > 0.9 else out  # chords must not clip


def write_wav(path, audio):
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(RATE)
        w.writeframes((audio * 32767).astype("<i2").tobytes())


def main(argv):
    argv, folder = list(argv), HERE / "sounds"
    if "--sounds" in argv:
        i = argv.index("--sounds")
        folder = Path(argv[i + 1])
        del argv[i:i + 2]
    src = Path(argv[0])
    dst = Path(argv[1]) if len(argv) > 1 else src.with_suffix(".preview.wav")
    events, skipped = macro_notes(src)
    assert events, "no notes the game can play"
    audio = render(events, load_samples(folder))
    write_wav(dst, audio)
    print(f"wrote {dst}: {len(events)} notes, {len(audio) / RATE:.1f} s, notes the macro skips: {skipped}")


if __name__ == "__main__":
    main(sys.argv[1:])
