"""py -3.13 -m unittest discover"""
import contextlib
import io
import struct
import sys
import tempfile
import unittest
from pathlib import Path

import pynbs

import midi2nbs

sys.path[:0] = [str(Path(__file__).resolve().parent.parent / "musicnote"), str(Path(__file__).resolve().parent.parent)]
import timing  # the macro's own planner


def vlq(n):
    out = [n & 0x7F]
    while n := n >> 7:
        out.append(n & 0x7F | 0x80)
    return bytes(reversed(out))


def midi(*events, div=100):
    """One-track MIDI file from (absolute tick, event bytes)."""
    body, last = b"", 0
    for tick, data in sorted(events, key=lambda e: e[0]):
        body, last = body + vlq(tick - last) + data, tick
    body += b"\x00\xff\x2f\x00"
    return b"MThd" + struct.pack(">IHHH", 6, 0, 1, div) + b"MTrk" + struct.pack(">I", len(body)) + body


def tempo(tick, us_per_beat):
    return tick, b"\xff\x51\x03" + us_per_beat.to_bytes(3, "big")


def note(tick, pitch=66, channel=0):
    return tick, bytes([0x90 | channel, pitch, 100])


class ConvertTest(unittest.TestCase):
    def convert(self, data, **mode):
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
            src, dst = Path(tmp, "a.mid"), Path(tmp, "a.nbs")
            src.write_bytes(data)
            midi2nbs.convert(src, dst, **mode)
            return pynbs.read(str(dst))

    def test_macro_plays_every_note_within_5_ms_of_the_midi(self):
        ticks = (0, 33, 100, 157, 390, 400, 473, 901)  # 0.5 s a beat, from tick 400 it is 0.73 s a beat
        song = self.convert(midi(tempo(0, 500000), tempo(400, 730000), *map(note, ticks)), exact=True)
        chain = timing.plan_chain({n.tick: [n.key] for n in song.notes}, song.header.tempo, {})
        played = [t for cell, t in zip(chain, timing.cell_times(chain)) if cell.tick is not None]
        self.assertEqual(len(played), len(ticks))
        for got, tick in zip(played, ticks):
            want = tick * 0.005 if tick <= 400 else 2.0 + (tick - 400) * 0.0073
            self.assertAlmostEqual(got - played[0], want, delta=0.005 + 1e-9)

    def test_notes_closer_than_the_shortest_delay_become_one_chord(self):
        data = midi(tempo(0, 1_000_000), note(0, 60), note(2, 64), note(6, 67))  # 1 tick = 10 ms
        song = self.convert(data, exact=True)
        self.assertEqual(sorted(n.tick for n in song.notes), [4, 4, 10])

    def test_drum_channel_is_not_turned_into_melody(self):
        song = self.convert(midi(note(0, 66), note(100, 36, channel=9)), exact=True)
        self.assertEqual([n.tick for n in song.notes], [4])

    def test_song_longer_than_five_and_a_half_minutes(self):
        song = self.convert(midi(tempo(0, 1_000_000), *[note(i * 10000) for i in range(5)]), exact=True)
        self.assertEqual([n.tick for n in song.notes], [4, 10004, 20004, 30004, 40004])

    def test_roll_follows_tempo_changes(self):
        data = midi(tempo(0, 500000), tempo(100, 1_000_000), note(0), note(100), note(200))
        song = self.convert(data, roll=True)
        self.assertEqual(sorted(n.tick for n in song.notes), [0, 10, 30])


class DamagedFileTest(unittest.TestCase):
    """Files other programs write a little wrong, and what the macro's reader (pynbs: cp1252 only) can open."""

    def test_an_unknown_chunk_is_skipped_and_a_missing_last_track_is_no_error(self):
        good = midi(tempo(0, 1_000_000), note(0), note(50))
        extra = good[:14] + b"XFIH" + struct.pack(">I", 3) + b"abc" + good[14:]
        one_track_too_many = good[:8] + struct.pack(">HHH", 1, 2, 100) + good[14:]
        for data in (extra, one_track_too_many):
            self.assertEqual(midi2nbs.parse_midi(data)[1], midi2nbs.parse_midi(good)[1])

    def test_a_patch_number_over_127_is_brought_into_range(self):
        notes = midi2nbs.parse_midi(midi(tempo(0, 1_000_000), (0, b"\xc0\xff"), note(0)))[1]
        self.assertEqual([n[6] for n in notes], [127])

    def test_any_title_can_be_read_by_the_macro(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "a.nbs"
            for title in ("\u0141\u00f3dka", "\u3055\u304f\u3089", "it\u2019s \u201cme\u201d", "\U0001f60d"):
                midi2nbs.write_nbs(path, title, 100, [(4, 0, 0, 45, 100)], 1)
                self.assertEqual([n.tick for n in pynbs.read(str(path)).notes], [4])

    def test_a_pause_of_over_five_minutes_fits_and_a_longer_one_than_the_format_has_says_so(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "a.nbs"
            midi2nbs.write_nbs(path, "a", 100, [(4, 0, 0, 45, 100), (40000, 0, 0, 45, 100)], 1)
            self.assertEqual([n.tick for n in pynbs.read(str(path)).notes], [4, 40000])
            with self.assertRaisesRegex(ValueError, "69996 columns from one note to the next, at column 70001"):
                midi2nbs.write_nbs(path, "a", 100, [(4, 0, 0, 45, 100), (70000, 0, 0, 45, 100)], 1)


if __name__ == "__main__":
    unittest.main()
