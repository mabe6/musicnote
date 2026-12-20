"""py -m unittest discover"""
import random
import shutil
import struct
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import pynbs

import song
import midi2nbs  # on the path after song
import preview

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "midi2nbs"))
from test_midi2nbs import midi, note, tempo  # tiny MIDI files


def tracks(*parts, div=100):
    """A MIDI file with one track per list of (absolute tick, event bytes); 1 tick = 10 ms."""
    body = b""
    for i, events in enumerate(parts):
        data = midi(*((tempo(0, 1_000_000),) if i == 0 else ()), *events, div=div)
        body += data[14:]  # the track of a one-track file
    return b"MThd" + struct.pack(">IHHH", 6, 1, len(parts), div) + body

N = song.NOTE  # the game's note block, the default instrument
JET = "random jetsound"  # sounds as long as its delay is on


class PlanTest(unittest.TestCase):
    def check(self, notes):
        """Plan the notes and verify that the game, walking the wiring, plays every note at its time."""
        delays = song.plan(notes)
        for i, d in enumerate(delays):
            self.assertTrue(5 <= d.value <= 1000, d)
            if d.parent is None:
                self.assertEqual(i, 0, "only one delay hangs off the start button")
            else:
                self.assertLess(d.parent, i)
            self.assertEqual(d.time, d.value + (0 if d.parent is None else delays[d.parent].time))
        played = {(d.time, k) for d in delays for k in d.keys}
        lead = min(t for t, _ in played) - min(t for t, _ in notes)
        self.assertEqual(played, {(t + lead, k) for t, k in notes})
        self.assertIn(lead, range(6), "the song may only start a hair later")
        return delays

    def test_two_notes_10_ms_apart_are_started_by_one_delay(self):
        delays = self.check({(50, 45), (55, 46), (56, 47)})
        self.assertEqual([(d.value, d.parent) for d in delays], [(50, None), (5, 0), (6, 0)])

    def test_a_jet_hangs_off_a_delay_in_the_normal_mode_started_its_length_before_it_sounds(self):
        # a delay in the normal mode, started at s, turns on at s + value and stays on for value: the jet sounds then
        self.assertEqual([tuple(d) for d in song.plan({(50, 45)}, [(300, 100, 46)])],
                         [(50, None, 50, [45], False), (150, 0, 200, [], False), (100, 1, 300, [46], True)])
        self.assertEqual([tuple(d) for d in song.plan({(200, 45)}, [(300, 100, 46)])],  # a note's delay starts it
                         [(200, None, 200, [45], False), (100, 0, 300, [46], True)])

    def test_a_jet_longer_than_the_time_before_it_makes_the_song_start_later_after_the_button(self):
        self.assertEqual([tuple(d) for d in song.plan({(80, 45)}, [(80, 100, 46)])],
                         [(5, None, 5, [], False), (100, 0, 105, [45], False), (100, 0, 105, [46], True)])

    def test_sparse_notes_stay_a_straight_chain(self):
        delays = self.check({(t, 45) for t in range(5, 500, 7)})
        self.assertEqual([d.parent for d in delays], [None, *range(len(delays) - 1)])

    def test_dense_random_notes_are_all_exact(self):
        rng = random.Random(1)
        self.check({(t, rng.randint(33, 57)) for t in rng.sample(range(5, 4000), 900)} | {(9000, 45)})

    def test_first_two_notes_close_together_get_a_starting_delay(self):
        delays = self.check({(5, 45), (6, 46)})
        self.assertEqual(delays[0].keys, [])
        self.assertEqual([d.parent for d in delays[1:]], [0, 0])

    def test_pause_longer_than_10_s_is_split(self):
        delays = self.check({(50, 45), (2600, 45)})
        self.assertEqual([d.value for d in delays], [50, 850, 850, 850])


class SpeedTest(unittest.TestCase):
    def test_a_speed_block_changes_how_long_the_following_columns_take(self):
        speeds = {10: 50, 30: 200}
        self.assertEqual([song.time_of(c, speeds) for c in (5, 10, 15, 30, 40)], [5, 10, 20, 50, 55])
        for column in (0, 7, 10, 22, 30, 40):
            self.assertAlmostEqual(song.column_at(song.time_of(column, speeds) / 100, speeds), column, places=6)


class FileTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.tmp = Path(tmp.name)

    def test_the_exe_is_not_built_without_the_games_note_recordings(self):
        import build_exe
        with mock.patch.object(build_exe.preview, "HERE", self.tmp), mock.patch.object(build_exe.subprocess, "run") as run:
            with self.assertRaisesRegex(SystemExit, "No game recordings"):
                build_exe.main()
        run.assert_not_called()

    def test_midi_import_keeps_times_and_reports_what_it_changed(self):
        src = self.tmp / "a.mid"  # 1 tick = 10 ms
        src.write_bytes(midi(tempo(0, 1_000_000), note(0, 66), note(1, 70), note(50, 54), note(100, 36, channel=9),
                             note(200, 78), note(200, 90)))
        notes, speeds, report, _, _ = song.load(src)
        self.assertEqual(notes, {(5, 45, N), (6, 49, N), (55, 33, N), (205, 57, N)})
        self.assertEqual(speeds, {})
        text = " | ".join(report)
        for part in ("octaves: 1", "left out (Ignore): 1", "double notes merged: 1"):
            self.assertIn(part, text)

    def test_silence_at_the_start_of_a_midi_is_cut_unless_asked_to_keep_it(self):
        src = self.tmp / "late.mid"  # the first note 3 s in
        src.write_bytes(midi(tempo(0, 1_000_000), note(300, 66), note(350, 70)))
        notes, _, report, _, _ = song.load(src)
        self.assertEqual(notes, {(5, 45, N), (55, 49, N)})  # the first note where the first delay can be: 0.05 s
        self.assertIn("silence at the start cut: 2.95 s", " | ".join(report))
        notes, *_ = song.load(src, trim=False)
        self.assertEqual(notes, {(300, 45, N), (350, 49, N)})

    def test_silence_cut_from_a_song_with_speed_blocks_takes_the_speed_blocks_along(self):
        src = self.tmp / "late.nbs"
        song.save(src, {(300, 45, N), (400, 46, N)}, {100: 200, 350: 50})
        notes, speeds, *_ = song.load(src, trim=True)
        self.assertEqual(notes, {(5, 45, N), (105, 46, N)})
        self.assertEqual(speeds, {5: 200, 55: 50})  # the one before the first note: at it

    def test_midi_import_gives_each_instrument_and_drum_what_the_import_window_chose(self):
        src = self.tmp / "a.mid"  # 1 tick = 10 ms; channel 2 is set to patch 34, a bass
        src.write_bytes(midi(tempo(0, 1_000_000), (0, b"\xc1\x21"), note(0, 60), note(10, 77), note(20, 56, channel=1),
                             note(30, 36, channel=9), note(40, 38, channel=9), note(50, 66, channel=2)))
        parts, drums = song.midi_parts(src)
        self.assertEqual(parts, {(0, 0): 2, (1, 33): 1, (2, 0): 1})  # (channel, patch): notes
        self.assertEqual(drums, {36: 1, 38: 1})
        self.assertEqual((song.GM[33], song.DRUM_NAMES[36]), ("Electric Bass (finger)", "Bass Drum 1"))
        notes, _, report, _, _ = song.load(src, parts={(0, 0): (N, 0), (1, 33): ("bass", 1), (2, 0): (None, 0)},
                                     drums={36: ("drum", 40)})
        # the bass an octave up; a drum keeps the key it was given; channel 3 and the other drum are left out
        self.assertEqual(notes, {(5, 39, N), (15, 56, N), (25, 47, "bass"), (35, 40, "drum")})
        self.assertIn("left out (Ignore): 2", " | ".join(report))

    def test_the_automatic_choice_keeps_the_parts_where_they_are_to_each_other_and_leaves_drums_out(self):
        src = self.tmp / "a.mid"  # a bass two octaves under the game's notes, a melody in them, drums, a gunshot
        src.write_bytes(midi(tempo(0, 1_000_000), (0, b"\xc1\x21"), (0, b"\xc2\x7f"),
                             *[note(t, 36 + t % 12, channel=1) for t in range(0, 120, 10)], note(0, 66), note(5, 70),
                             note(0, 36, channel=9), note(5, 35, channel=9), note(10, 38, channel=9),
                             note(15, 42, channel=9), note(20, 49, channel=9), note(25, 87, channel=9),
                             note(30, 50, channel=2)))
        have = [N, "door wooden", "splat glueblock", "camera shutter switch", "cannon shot"]
        self.assertEqual(song.suggest(src, have), (
            # no part is moved on its own: Erika's accompaniment, moved up an octave to fit, went over the melody
            {(0, 0): (N, 0), (1, 33): (N, 0), (2, 127): (N, 0)},
            {35: (None, 45), 36: (None, 45), 38: (None, 45), 42: (None, 45), 49: (None, 45), 87: (None, 45)}))
        parts, drums = song.suggest(src, have, game=True)
        self.assertEqual(parts[(2, 127)], ("cannon shot", 0))  # Gunshot: the cannon
        # drums left out: no game sound is like one (measured 17.12; Megalovania with them: "awful")
        self.assertEqual(set(drums.values()), {(None, 45)})

    def test_melody_on_top_keeps_the_rest_under_it_with_at_most_two_notes_and_one_block_a_note(self):
        # Erika (19.12, the user: "where is the main line?"): the melody, 2-5 notes a second, went under 15 a second of
        # chords and of a bass folded up into it; every note in the game is as loud and rings 1.7 s
        melody = (72, 74, 76, 74, 72)
        lead = [note(50 * i, p) for i, p in enumerate(melody)]
        under = [note(50 * i, p, channel=1) for i in range(5) for p in (48, 64, 67)] + [note(0, 79, channel=1)]
        src = self.tmp / "a.mid"
        src.write_bytes(tracks(lead, under))
        notes, _, report, _, counts = song.load(src, melody=True)
        tops = {(5 + 50 * i, p - 21, N) for i, p in enumerate(melody)}
        # the bass folded up to 60, then the highest under the melody: 67; 64 left out; 79 was over the melody
        self.assertEqual(notes, tops | {(5 + 50 * i, k, N) for i in range(5) for k in (39, 46)})
        self.assertEqual(counts, {})  # one block a note (two, louder, filled the game's limit: the user, 19.12)
        self.assertIn("melody on top: track 1; under it at most 2 notes", " | ".join(report))
        self.assertEqual(song.load(src)[4], {})  # not asked: as before

    def test_reduce_notes_leaves_one_block_for_the_same_note_at_once_or_within_20_ms(self):
        src = self.tmp / "a.mid"
        # 72 at 0, again 0.02 s and 0.03 s later (the second is that far from the first, which stays), and at 1 s in both tracks
        src.write_bytes(tracks([note(0, 72), note(2, 72), note(3, 72), note(100, 72)], [note(100, 72, channel=1)]))
        self.assertEqual(sum(song.load(src, doubles="keep")[4].values()), 2)
        notes, _, report, _, counts = song.load(src, doubles="keep", reduce=True)
        self.assertEqual(sorted(c for c, _, _ in notes), [5, 8, 105])
        self.assertEqual(counts, {})
        self.assertIn("reduce notes: 2 fewer", report)

    def test_reduced_measures_in_seconds_and_leaves_jets_and_other_notes_alone(self):
        jet = next(iter(song.HELD))
        notes = {(10, 40, N), (11, 40, N), (11, 41, N), (10, 40, "drum"), (10, 40, jet), (11, 40, jet)}
        self.assertEqual(song.reduced(notes, {}), notes - {(11, 40, N)})
        self.assertEqual(song.reduced(notes, {5: 25}), notes)  # at 25 % speed they are 0.04 s apart

    def test_a_melody_track_counts_its_top_note_also_where_another_track_plays_the_same_note(self):
        # Erika: the chords often have the melody's note on top too; that moment counted only for the chords
        lead = [note(50 * i, 72) for i in range(5)]
        under = [note(50 * i, p, channel=1) for i in range(5) for p in (64, 67)] + [note(50 * i, 72, channel=1)
                                                                                     for i in (1, 3)]
        src = self.tmp / "a.mid"
        src.write_bytes(tracks(lead, under))
        report = " | ".join(song.load(src, melody=True)[2])
        self.assertIn("melody on top: track 1;", report)

    def test_fewer_merged_notes_moves_a_note_that_lands_on_another_by_an_octave(self):
        src = self.tmp / "a.mid"  # at once: 70 twice (a doubled part) and 42, an octave under the game's notes
        src.write_bytes(midi(tempo(0, 1_000_000), note(0, 70), note(0, 70, channel=1), note(0, 42, channel=2)))
        self.assertEqual(song.load(src)[0], {(5, 49, N), (5, 33, N)})  # the second 70 merged
        notes, _, report, _, _ = song.load(src, doubles="spread")
        self.assertEqual(notes, {(5, 49, N), (5, 37, N), (5, 33, N)})  # it went an octave down instead
        self.assertIn("moved an octave instead of merged: 1", report)

    def test_keep_every_note_only_moves_notes_by_octaves_and_a_double_one_is_a_second_block(self):
        src = self.tmp / "a.mid"  # at once: 70 twice (a doubled part) and 42, an octave under the game's notes
        src.write_bytes(midi(tempo(0, 1_000_000), note(0, 70), note(0, 70, channel=1), note(0, 42, channel=2)))
        notes, _, report, _, counts = song.load(src, doubles="keep")
        self.assertEqual((notes, counts), ({(5, 49, N), (5, 33, N)}, {(5, 49, N): 2}))
        self.assertIn("double notes kept: 1 (one more block each; up to 2 blocks of one note at once)", report)
        song.save(self.tmp / "a.nbs", notes, {}, counts=counts)
        self.assertEqual(song.load(self.tmp / "a.nbs")[4], counts)  # the file has it twice, and so does the studio
        events, skipped = preview.macro_notes(self.tmp / "a.nbs")
        self.assertEqual(sorted(k for _, k in events), [33, 49, 49])  # the macro builds it twice too

    def test_a_double_note_takes_its_count_along_when_moved_and_undo_brings_it_back(self):
        s = song.Song({(10, 45, N), (20, 57, N)}, counts={(10, 45, N): 2})
        s.move({(10, 45, N)}, 5, 1)
        self.assertEqual(s.counts, {(15, 46, N): 2})
        s.change(notes=s.notes - {(15, 46, N)})
        self.assertEqual(s.counts, {})
        s.undo()
        s.undo()
        self.assertEqual(s.counts, {(10, 45, N): 2})

    def test_fewer_clicks_keeps_the_sounds_ringing_at_once_and_each_chord_under_a_limit(self):
        # the user (19.12): the game cuts sounds when too many ring at once (each 1.7 s), lightly in most songs, so
        # badly in Rush E that the music is lost; and a huge chord is better made smaller
        chord = range(55, 69)  # 14 notes, keys 34 ... 47
        line = [note(300 + 2 * i, 54 + i % 25) for i in range(song.VOICES + 10)]  # one note each 0.02 s: all in 1.6 s
        src = self.tmp / "a.mid"
        src.write_bytes(midi(tempo(0, 1_000_000), *[note(0, p) for p in chord], *line))
        notes, speeds, *_ = song.load(src)
        self.assertEqual(song.click_places(notes, speeds), (11, set()))  # the chord, and the last 10 of the line
        notes, _, report, _, _ = song.load(src, clicks=True)
        self.assertEqual(sorted(k for t, k, _ in notes if t == 5),  # the top, the bottom, then from the top
                         [34] + list(range(37, 48)))
        self.assertEqual(len([n for n in notes if n[0] >= 305]), song.VOICES)  # the chord rang out 3 s before
        self.assertIn("limit notes at once: 12 notes left out at 11 places", report)

    def test_saved_file_opens_with_the_same_notes_speed_blocks_and_instruments(self):
        notes = {(5, 45, N), (6, 46, "drum"), (6, 57, N), (500, 33, N), (20000, 40, N), (40000, 40, N)}
        speeds = {100: 50, 600: 250}
        song.save(self.tmp / "a.nbs", notes, speeds)
        self.assertEqual(song.load(self.tmp / "a.nbs")[:2], (notes, speeds))

    def test_a_jet_keeps_its_length_in_the_file(self):
        notes = {(50, 45, JET), (60, 46, JET), (70, 45, N)}
        song.save(self.tmp / "a.nbs", notes, {}, {(50, 45, JET): 250})
        loaded = song.load(self.tmp / "a.nbs")
        self.assertEqual(loaded[:2], (notes, {}))
        self.assertEqual(loaded[3], {(50, 45, JET): 250, (60, 46, JET): song.HOLD})

    def test_current_macro_plays_speed_blocks_at_the_times_the_studio_shows(self):
        notes = {(30, 45, N), (55, 46, "drum"), (60, 47, N), (90, 48, N), (1900, 45, N)}
        speeds = {40: 50, 80: 200}
        song.save(self.tmp / "a.nbs", notes, speeds)
        events, skipped = preview.macro_notes(self.tmp / "a.nbs")  # the macro's own reading and planner
        self.assertEqual(skipped, 0)
        self.assertEqual([(round(s * 100), k) for s, k in events],
                         sorted((song.time_of(c, speeds), k) for c, k, _ in notes))

    def test_the_macro_plays_notes_0_01_s_apart_and_game_sounds_at_the_times_the_studio_shows(self):
        notes = {(30, 45, N), (31, 46, N), (33, 45, "drum"), (90, 48, N), (92, 47, N)}
        song.save(self.tmp / "a.nbs", notes, {})
        events, skipped = preview.macro_notes(self.tmp / "a.nbs")  # the macro's own reading and planner
        self.assertEqual(skipped, 0)
        self.assertEqual([(round(s * 100), k) for s, k in events], sorted((c, k) for c, k, _ in notes))

    def test_a_note_block_studio_song_has_its_tempo_changes_baked_into_the_columns(self):
        rows = [(0, 0, 0, 45, 100), (5, 1, 16, 45, 100, 300), (10, 0, 0, 47, 100)]  # 10 t/s, from tick 5 20 t/s
        midi2nbs.write_nbs(self.tmp / "a.nbs", "t", 10, rows, 2, ["Tempo Changer"])
        self.assertEqual(song.load(self.tmp / "a.nbs")[:2], ({(10, 45, N), (80, 47, N)}, {}))

    def test_note_block_studio_drums_are_left_out(self):
        midi2nbs.write_nbs(self.tmp / "a.nbs", "t", 100, [(9, 0, 0, 45, 100), (9, 1, 3, 45, 100)], 2)
        notes, _, report, _, _ = song.load(self.tmp / "a.nbs")
        self.assertEqual(notes, {(10, 45, N)})
        self.assertIn("drum notes left out: 1", " | ".join(report))

    def test_a_song_opens_again_whatever_letters_its_name_and_its_instruments_have(self):
        notes = {(20, 45, N), (30, 40, "dzwon \u0141\u00f3d\u017a")}  # a byte of the L with a stroke is nothing in cp1252
        for name in ("\u0141\u00f3dka", "\u3055\u304f\u3089", "\u017b\u00f3\u0142w"):
            song.save(self.tmp / f"{name}.nbs", notes, {})
            self.assertEqual(song.load(self.tmp / f"{name}.nbs")[0], notes)

    def test_a_save_that_fails_leaves_no_temporary_file_behind(self):
        path = self.tmp / "a.nbs"
        song.save(path, {(20, 45, N)}, {})
        with mock.patch.object(song.os, "replace", side_effect=PermissionError), self.assertRaises(PermissionError):
            song.save(path, {(30, 45, N)}, {})
        self.assertEqual([p.name for p in self.tmp.glob("*.nbs*")], ["a.nbs"])
        self.assertEqual(song.load(path)[0], {(20, 45, N)})

    def test_notes_of_an_instrument_the_studio_does_not_have_become_note_blocks(self):
        path = self.tmp / "a.nbs"
        song.save(path, {(20, 45, "My Piano"), (30, 45, "door wooden"), (40, 45, N)}, {})
        notes, _, report, _, _ = song.load(path, instruments=[N, "door wooden"])
        self.assertEqual(notes, {(20, 45, N), (30, 45, "door wooden"), (40, 45, N)})
        self.assertIn("notes of sounds the game does not have, now note blocks: 1", report)

    def test_an_old_nbs_has_its_own_instruments_after_the_ten_of_its_time(self):
        old = pynbs.new_file(tempo=100)
        old.instruments = [pynbs.Instrument(0, "bell", "", 45, False)]
        old.notes = [pynbs.Note(tick=20, layer=0, instrument=10, key=45)]
        old.save(str(self.tmp / "old.nbs"), version=0)
        self.assertEqual(song.load(self.tmp / "old.nbs")[0], {(21, 45, "bell")})

    def test_melody_on_top_tells_the_channels_of_a_one_track_midi_apart(self):
        tune = [note(t * 20, 76) for t in range(10)]
        chords = [note(t * 20 + at, p, channel=1) for t in range(10) for at, p in ((0, 60), (10, 80))]
        one, two = self.tmp / "one.mid", self.tmp / "two.mid"
        one.write_bytes(midi(tempo(0, 1_000_000), *tune, *chords))
        two.write_bytes(tracks(tune, chords))
        self.assertEqual(song.load(one, melody=True)[0], song.load(two, melody=True)[0])

    def test_a_limited_chord_keeps_as_many_blocks_of_a_double_note_as_fit(self):
        src = self.tmp / "a.mid"
        src.write_bytes(midi(tempo(0, 1_000_000), *[note(0, 66, channel=c) for c in (0, 1, 2, 3, 4, 5, 6, 7, 8)],
                             *[note(0, 66, channel=c) for c in (10, 11, 12, 13)], note(0, 60)))
        notes, _, report, _, counts = song.load(src, doubles="keep", clicks=True)
        self.assertEqual((notes, counts), ({(5, 45, N)}, {(5, 45, N): song.CHORD}))
        self.assertIn("limit notes at once: 2 notes left out at 1 place", report)  # a block of the double one and the low one
        alone = {(5, 45, N): 13}  # a moment of one note only
        self.assertEqual(song.click_places(set(alone), {}, alone, thin=True), (1, set()))
        self.assertEqual(alone, {(5, 45, N): song.CHORD})
        two = {(5, 50, N): song.CHORD - 1, (5, 40, N): 2}  # the low one has room for one block: it is a plain note
        self.assertEqual(song.click_places(set(two), {}, two, thin=True), (1, set()))
        self.assertEqual(two, {(5, 50, N): song.CHORD - 1})

    def test_keep_all_keeps_two_drums_given_the_same_sound(self):
        src = self.tmp / "a.mid"
        src.write_bytes(midi(tempo(0, 1_000_000), note(0, 66), note(20, 36, channel=9), note(20, 38, channel=9)))
        drums = {36: (N, 45), 38: (N, 45)}
        notes, _, _, _, counts = song.load(src, drums=drums, doubles="keep")
        self.assertEqual((len(notes), counts), (2, {(25, 45, N): 2}))
        self.assertEqual(song.load(src, drums=drums)[4], {})  # Merge: one

    def test_the_report_counts_as_merged_or_kept_only_what_was(self):
        src = self.tmp / "a.mid"  # 14 different notes at once: 2 over the limit, none merged
        src.write_bytes(midi(tempo(0, 1_000_000), *[note(0, p) for p in range(55, 69)]))
        report = "\n".join(song.load(src, clicks=True)[2])
        self.assertIn("2 notes left out", report)
        self.assertNotIn("merged", report)
        src.write_bytes(midi(tempo(0, 1_000_000), note(0, 66), note(0, 66, channel=1)))
        report = "\n".join(song.load(src, doubles="keep", reduce=True)[2])
        self.assertIn("1 fewer", report)
        self.assertNotIn("kept", report)

    def test_it_also_runs_as_a_folder_inside_the_macros_folder(self):
        here = Path(song.__file__).resolve().parent
        for folder in ("babft_note_studio", "midi2nbs"):
            (self.tmp / "repo" / folder).mkdir(parents=True)
            for f in (here.parent / folder).glob("*.py"):
                shutil.copy(f, self.tmp / "repo" / folder)
        shutil.copy(song.timing.__file__, self.tmp / "repo")  # the macro's, wherever it is
        out = subprocess.run([sys.executable, "-c", "import song, preview; print(song.timing.__file__)"],
                             cwd=self.tmp / "repo" / "babft_note_studio", capture_output=True, text=True)
        self.assertEqual(out.returncode, 0, out.stderr)

    def test_saving_nothing_is_refused_and_leaves_the_file_alone(self):
        target = self.tmp / "a.nbs"
        target.write_bytes(b"precious")
        with self.assertRaises(ValueError):
            song.save(target, set(), {})
        self.assertEqual(target.read_bytes(), b"precious")


class EditTest(unittest.TestCase):
    def test_move_undo_redo_keeps_instruments_and_covers_speed_blocks(self):
        s = song.Song({(10, 45, "drum"), (20, 57, N)})
        self.assertEqual(s.move({(10, 45, "drum")}, 5, 1), {(15, 46, "drum")})
        s.change(speeds={30: 50})
        s.undo()
        self.assertEqual(s.speeds, {})
        self.assertTrue(s.dirty)
        s.undo()
        self.assertFalse(s.dirty)
        s.redo()
        s.redo()
        self.assertEqual((s.notes, s.speeds), ({(15, 46, "drum"), (20, 57, N)}, {30: 50}))

    def test_a_jet_takes_its_length_along_when_moved_and_undo_brings_it_back(self):
        jet = (10, 45, JET)
        s = song.Song({jet, (20, 57, N)}, lengths={jet: 250})
        s.move({jet}, 5, 1)
        self.assertEqual(s.lengths, {(15, 46, JET): 250})
        s.change(notes=s.notes - {(15, 46, JET)})
        self.assertEqual(s.lengths, {})
        s.undo()
        s.undo()
        self.assertEqual(s.lengths, {jet: 250})
        self.assertFalse(s.dirty)

    def test_move_off_the_grid_does_nothing(self):
        start = {(10, 45, N), (20, 57, N)}
        s = song.Song(start)
        for dt, dk in ((-6, 0), (0, 1), (0, -13)):
            self.assertEqual(s.move(set(s.notes), dt, dk), start)
        self.assertFalse(s.dirty)


if __name__ == "__main__":
    unittest.main()
