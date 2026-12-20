import random
import unittest

import timing


def values(chain):
    return [c.value_cs for c in chain]


class SongTimeTest(unittest.TestCase):
    def test_constant_tempo(self):
        self.assertAlmostEqual(timing.song_time(32, 16.0, {}), 2.0)

    def test_tempo_change_on_empty_tick_splits_the_gap(self):
        # 5 ticks at 10 t/s, then 5 ticks at 20 t/s
        self.assertAlmostEqual(timing.song_time(10, 10.0, {5: 20.0}), 0.75)

    def test_non_positive_tempo_change_is_ignored(self):
        self.assertAlmostEqual(timing.song_time(10, 10.0, {5: 0.0}), 1.0)


class PlanChainTest(unittest.TestCase):
    def test_rounds_from_song_start_so_error_does_not_add_up(self):
        # tick = 0.0625 s; per-delay rounding down would give 0.06 each and drift
        ticks = {t: [40] for t in range(200)}
        chain = timing.plan_chain(ticks, 16.0, {})
        self.assertEqual(set(values(chain)), {6, 7})
        self.assertEqual(sum(values(chain)), round(200 / 16 * 100))

    def test_exact_005_tick_has_no_float_floor_error(self):
        chain = timing.plan_chain({t: [40] for t in range(50)}, 20.0, {})
        self.assertEqual(set(values(chain)), {5})

    def test_gap_over_10_s_is_split_into_filler_delays(self):
        chain = timing.plan_chain({0: [40], 15: [40]}, 1.0, {})
        self.assertEqual([c.tick for c in chain], [0, None, 15])
        self.assertEqual(values(chain), [100, 750, 750])

    def test_ticks_closer_than_005_hang_off_one_earlier_delay_and_keep_their_gap(self):
        # 30 t/s: targets 3, 7, 37 cs; the first two are too close for the start button to start both, so an empty
        # delay (0.05 s) does and the song starts 0.07 s later
        chain = timing.plan_chain({0: [40], 1: [40], 10: [40]}, 30.0, {})
        self.assertEqual([(c.value_cs, c.tick) for c in chain], [(5, None), (5, 0), (9, 1), (30, 10)])
        self.assertEqual(timing.cell_times(chain), [0.05, 0.10, 0.14, 0.44])
        self.assertEqual([c.to for c in chain], [(1, 2), (), None, None])

    def test_every_value_is_in_game_range(self):
        ticks = {0: [40], 1: [40], 2: [40], 400: [40], 401: [40]}
        for tempo in (1.0, 5.93, 16.0, 30.0):
            for v in values(timing.plan_chain(ticks, tempo, {})):
                self.assertTrue(5 <= v <= 1000, (tempo, v))

    def test_zero_tempo_is_rejected(self):
        with self.assertRaises(ValueError):
            timing.plan_chain({0: [40]}, 0.0, {})


def hop_times(chain, hop_cs):
    """Game time (0.01 s) when every cell plays if each delay the signal passes also costs hop_cs (the game's overhead)."""
    times, out = [None] * len(chain), {}
    for a, b in timing.chain_edges(chain):
        out.setdefault(a, []).append(b)
    times[0], todo = chain[0].value_cs + hop_cs, [0]
    while todo:
        i = todo.pop()
        for j in out.get(i, ()):
            t = times[i] + chain[j].value_cs + hop_cs
            if times[j] is None or t < times[j]:
                times[j] = t
                todo.append(j)
    return times


def at(*times):
    """{tick: [key]} at 100 t/s for notes at these times (0.01 s): the note at t is in tick t - 1."""
    return {t - 1: [33 + i % 25] for i, t in enumerate(times)}


JET = "random jetsound F#12"


class BranchTest(unittest.TestCase):
    """Notes closer than the shortest delay (0.05 s) hang off one earlier delay, as the studio's song.plan builds them:
    each delay is started by the latest delay that ends at least 0.05 s before it."""

    def check(self, notes, held=None):
        """Plan at 100 t/s and check that the game, walking the links from delay 1, plays every note at its time."""
        chain = timing.plan_chain(notes, 100.0, {}, held)
        parents = {}
        for a, b in timing.chain_edges(chain):
            parents.setdefault(b, []).append(a)
        self.assertNotIn(0, parents, "delay 1 is started by the start button only")
        self.assertTrue(all(len(parents.get(i, ())) == 1 for i in range(1, len(chain))), "one link into every delay")
        self.assertTrue(all(5 <= c.value_cs <= 1000 for c in chain))
        base = {t: (t if isinstance(t, int) else t[0]) + 1 for t in notes}   # a jet is keyed (tick, n)
        played = {c.tick: round(t * 100) for c, t in zip(chain, timing.cell_times(chain)) if c.tick is not None}
        lead = min(played.values()) - min(base.values())
        self.assertIn(lead, range(6), "the song may only start a hair later after the button")
        self.assertEqual(played, {t: v + lead for t, v in base.items()})
        return chain

    def test_two_notes_10_ms_apart_are_started_together_by_one_earlier_delay(self):
        chain = self.check(at(50, 55, 56))
        self.assertEqual([c.value_cs for c in chain], [50, 5, 6])
        self.assertEqual([c.to for c in chain], [(1, 2), (), None])

    def test_sparse_notes_stay_a_straight_chain(self):
        chain = self.check(at(*range(5, 500, 7)))
        self.assertTrue(all(c.to is None for c in chain))

    def test_dense_random_notes_all_play_at_their_time(self):
        rng = random.Random(1)
        self.check(at(*sorted(rng.sample(range(5, 4000), 900)), 9000))

    def test_notes_at_the_same_time_in_different_ticks_play_together(self):
        # over 100 t/s two ticks can round to the same 0.01 s: neither may hang off the start button with the other
        chain = timing.plan_chain({0: [33], 1: [34], 39: [35]}, 200.0, {})   # 0.01, 0.01 and 0.20 s
        times = dict(zip((c.tick for c in chain), timing.cell_times(chain)))
        self.assertEqual((times[1], round(times[39] - times[0], 2)), (times[0], 0.19))
        self.assertIsNone(chain[0].tick)

    def test_runs_of_delays_that_start_one_another_stay_together_in_the_grid_so_few_links_differ(self):
        # 58 hangs off 50 next to 55, then 61 off 55 and 64 off 58: two runs side by side in time
        chain = self.check(at(50, 55, 58, 61, 64, 67, 75))
        self.assertEqual([c.tick + 1 for c in chain], [50, 58, 64, 55, 61, 67, 75])
        self.assertEqual([(i, c.to) for i, c in enumerate(chain) if c.to is not None], [(0, (1, 3)), (2, ())])

    def test_whatever_the_game_adds_per_delay_a_note_never_plays_before_an_earlier_one_and_siblings_stay_apart(self):
        rng = random.Random(2)
        chain = self.check(at(*sorted(rng.sample(range(5, 3000), 700))))
        planned = [round(t * 100) for t in timing.cell_times(chain)]
        for hop in (1, 3):
            game = hop_times(chain, hop)
            pairs = sorted(zip(planned, game))
            self.assertEqual(pairs, sorted(pairs, key=lambda p: p[1]))
        siblings = timing.plan_chain(at(50, 55, 56), 100.0, {})
        self.assertEqual(hop_times(siblings, 3)[2] - hop_times(siblings, 3)[1], 1)   # still 0.01 s apart

    def test_a_jet_gets_a_delay_of_its_own_in_the_normal_mode_started_its_length_before_it_sounds(self):
        # a normal delay started at s turns on at s + value and stays on as long: the jet sounds from 3 s to 4 s
        chain = self.check({49: [45], (299, 0): [JET]}, {(299, 0): 100})
        self.assertEqual([(c.value_cs, c.tick) for c in chain], [(50, 49), (150, None), (100, (299, 0))])
        self.assertEqual(timing.cell_times(chain), [0.5, 2.0, 3.0])
        self.assertEqual(timing.held_cells(chain), [2])
        chain = self.check({199: [45], (299, 0): [JET]}, {(299, 0): 100})   # the note's delay starts it
        self.assertEqual([(c.value_cs, c.tick) for c in chain], [(200, 199), (100, (299, 0))])

    def test_a_jet_longer_than_the_time_before_it_makes_the_song_start_later_after_the_button(self):
        chain = timing.plan_chain({79: [45], (79, 0): [JET]}, 100.0, {}, {(79, 0): 100})
        self.assertEqual(timing.cell_times(chain), [0.05, 1.05, 1.05])
        self.assertEqual([(c.value_cs, c.tick, c.to) for c in chain],
                         [(5, None, (1, 2)), (100, 79, ()), (100, (79, 0), None)])


class PlanBatchesTest(unittest.TestCase):
    def test_one_batch_per_note_and_slot_biggest_note_first(self):
        notes = {0: [40, 33, 33], 15: [33]}
        chain = timing.plan_chain(notes, 1.0, {})  # cells: tick 0, filler, tick 15
        batches = timing.plan_batches(chain, notes)
        self.assertEqual(
            [(b.note, b.slot, b.cells, b.connections_before) for b in batches],
            [("F#0", 0, [0, 2], 0), ("F#0", 1, [0], 2), ("C#7", 0, [0], 3)],
        )


    def test_from_a_delay_number_only_later_delays_are_connected(self):
        notes = {0: [40, 33, 33], 15: [33]}
        chain = timing.plan_chain(notes, 1.0, {})  # cells: tick 0, filler, tick 15
        batches = timing.plan_batches(chain, notes, 1)
        # the 3 connections of delay 1 are already in the build, so the lag grows from there
        self.assertEqual([(b.note, b.slot, b.cells, b.connections_before) for b in batches],
                         [("F#0", 0, [2], 3)])


class ToolGuiTest(unittest.TestCase):
    # In game, tools 4 and 6, window sizes (client width, height): the button's x1 and y0..y1 (it starts at x = 2)
    # and the "Delay time" field's y0..y1 in pixels from the client's top left corner; the field is 120-176 wide.
    MEASURED = {(800, 599): (121, 112, 152, 326, 345), (984, 661): (149, 118, 164, 339, 358),
                (1284, 761): (194, 128, 182, 359, 378), (1084, 911): (164, 143, 209, 389, 408),
                (1584, 861): (239, 138, 200, 379, 398), (1884, 599): (284, 112, 152, 326, 345),
                (884, 961): (134, 148, 218, 399, 418)}

    def test_both_points_are_inside_what_was_measured_in_game(self):
        for (width, height), (x1, y0, y1, field_y0, field_y1) in self.MEASURED.items():
            unbind, delay_field = timing.tool_gui_points(width, height)
            self.assertTrue(2 <= unbind[0] <= x1 and y0 <= unbind[1] <= y1 + 2, (width, height, unbind))
            self.assertTrue(120 <= delay_field[0] <= 176 and field_y0 <= delay_field[1] <= field_y1,
                            (width, height, delay_field))

    def test_the_maximized_window_matches_the_screenshot(self):
        # 1920 x 1009: button 2..290 x 153..227, field 120..176 x 409..427 (read off a screenshot)
        unbind, delay_field = timing.tool_gui_points(1920, 1009)
        self.assertTrue(2 <= unbind[0] <= 290 and 153 <= unbind[1] <= 229, unbind)
        self.assertTrue(409 <= delay_field[1] <= 427, delay_field)


class PaletteTest(unittest.TestCase):
    # (szerokość, wysokość klienta okna gry, bok panelu palety, jego górna krawędź): pomiar w grze, 17 rozmiarów okna
    MEASURED = [(800, 599, 266, 170), (984, 661, 266, 207), (1284, 761, 273, 263), (1084, 911, 266, 357),
                (1584, 861, 333, 293), (1884, 599, 266, 170), (884, 961, 266, 387), (1920, 1009, 397, 350),
                (984, 961, 266, 387), (1284, 961, 273, 383), (1484, 961, 313, 363), (1684, 911, 353, 313),
                (1904, 761, 297, 251), (1384, 861, 293, 313), (1234, 661, 266, 207), (1584, 961, 333, 353)]

    def test_panel_size_follows_what_was_measured(self):
        for width, height, size, _ in self.MEASURED:
            self.assertAlmostEqual(timing.palette_size(width, height), size, delta=1, msg=(width, height))

    CELLS = [(6, 10), (6, 0), (6, 1), (3, 3), (2, 3), (2, 6), (2, 7), (3, 8), (5, 10)]   # nine cells the palette was measured on

    def test_every_colour_lands_on_its_cell_in_every_measured_window(self):
        # cele odczytane z pomiaru: środek komórki (rząd, numer) = x_ref * bok / 397, górna krawędź + (y_ref - 350) * bok / 397
        for width, height, size, top in self.MEASURED:
            scale = size / 397
            expected = []
            for row, number in self.CELLS:
                count = 13 - abs(row - 6)
                expected.append((scale * (198 + (number - (count - 1) / 2) * 27.4), top + scale * (48.3 + 20.6 * row)))
            for (x, y), (ex, ey) in zip(timing.palette_points(width, height, self.CELLS), expected):
                self.assertAlmostEqual(x, ex, delta=1.5, msg=(width, height))
                self.assertAlmostEqual(y, ey, delta=1.5, msg=(width, height))

    def test_red_cell_in_the_maximized_window_is_where_the_screenshot_shows_it(self):
        x, y = timing.palette_points(1920, 1009, [(6, 10)])[0]  # czerwony, rząd 6 numer 10
        self.assertAlmostEqual(x, 307.6, delta=1.5)
        self.assertAlmostEqual(y, 522.0 - 0, delta=1.5)

    def test_the_picture_of_the_palette_has_a_colour_for_every_cell_and_red_is_red(self):
        for row in range(13):
            self.assertEqual(len(timing.PALETTE_COLOURS[row]), 13 - abs(row - 6))
        self.assertEqual(timing.PALETTE_COLOURS[6][10], "#ff0000")
        self.assertEqual(timing.PALETTE_COLOURS[3][3], "#01fe00")


class PaintColoursTest(unittest.TestCase):
    def test_groups_are_one_per_time_slowest_last_and_hold_every_cell_once(self):
        chain = [timing.Cell(v, None) for v in (50, 8, 30, 50, 8)]
        self.assertEqual(timing.paint_groups(chain), [(8, [1, 4]), (30, [2]), (50, [0, 3])])

    def test_paint_time(self):
        # grupa: klik w paletę i w każdy delay po 3 klatki, plus 2 klatki czekania po kliku w paletę
        self.assertAlmostEqual(timing.paint_seconds([(0, [0, 1])], 0.1), 3 * 0.3 + 0.2)

    def test_every_time_gets_a_palette_cell_of_its_own(self):
        for count in (1, 2, 9, 16, 40, 127):
            cells = timing.time_colours(list(range(count)))
            self.assertEqual(len(set(cells)), count)
            for row, number in cells:
                self.assertTrue(0 <= row <= 12 and 0 <= number < 13 - abs(row - 6), (row, number))

    def test_the_colours_of_up_to_16_times_look_clearly_different(self):
        # the real song has 16 different delay times; CIE Lab distance 20 is "clearly another colour"
        for count in (2, 5, 9, 16):
            hexes = [timing.PALETTE_COLOURS[row][number] for row, number in timing.time_colours(list(range(count)))]
            nearest = min(timing.colour_distance(a, b) for i, a in enumerate(hexes) for b in hexes[i + 1:])
            self.assertGreaterEqual(nearest, 20, (count, nearest))

    def test_the_colours_run_through_the_rainbow_from_the_fastest_time_to_the_slowest(self):
        hexes = [timing.PALETTE_COLOURS[row][number] for row, number in timing.time_colours(list(range(7)))]
        self.assertEqual(timing.hue_order(hexes), hexes)   # already in order: red first, violet or pink last

    def test_the_same_times_always_get_the_same_colours(self):
        self.assertEqual(timing.time_colours([11, 22, 50]), timing.time_colours([11, 22, 50]))

    def test_more_times_than_palette_cells_still_get_a_colour_each(self):
        self.assertEqual(len(timing.time_colours(list(range(200)))), 200)

    def test_a_colour_the_player_chose_is_kept_and_the_other_times_keep_clear_of_it(self):
        mine = (6, 6)
        cells = timing.time_colours([10, 20, 30, 40], {20: mine})
        self.assertEqual(cells[1], mine)
        self.assertEqual(len(set(cells)), 4)
        rest = [timing.PALETTE_COLOURS[r][n] for r, n in cells[:1] + cells[2:]]
        self.assertEqual(timing.hue_order(rest), rest)   # the times left to the program stay in rainbow order

    def test_a_chosen_colour_of_a_time_the_song_does_not_have_changes_nothing(self):
        self.assertEqual(timing.time_colours([10, 20], {99: (6, 6)}), timing.time_colours([10, 20]))
    def test_without_times_there_are_no_colours(self):
        self.assertEqual(timing.time_colours([]), [])

class Tool6GroupsTest(unittest.TestCase):
    def test_groups_by_value_in_order_of_first_cell(self):
        chain = [timing.Cell(7, 0), timing.Cell(6, 1), timing.Cell(7, 2), timing.Cell(6, None)]
        self.assertEqual(timing.tool6_groups(chain), [(7, [0, 2]), (6, [1, 3])])

    def test_from_a_delay_number_only_the_rest_of_the_chain_is_set(self):
        chain = [timing.Cell(7, 0), timing.Cell(6, 1), timing.Cell(7, 2), timing.Cell(6, None)]
        self.assertEqual(timing.tool6_groups(chain, 2), [(7, [2]), (6, [3])])


class CellTimesTest(unittest.TestCase):
    def test_cell_times_are_cumulative_seconds(self):
        self.assertEqual(timing.cell_times([timing.Cell(50, 0), timing.Cell(100, 1)]), [0.5, 1.5])


P = [33, 34, 35, 36, 37]   # a phrase of 5 ticks
Q = [40, 41, 42, 43, 44]
R = [45, 46, 47, 48, 49]
S = [50, 51, 52, 53, 54]


def song(*parts, tempo=10.0):
    """One note per tick from the given key lists; plan_chain gives every tick 10 cs at 10 t/s."""
    keys = [key for part in parts for key in part]
    notes = {tick: [key] for tick, key in enumerate(keys)}
    return notes, timing.plan_chain(notes, tempo, {})


class FoldRepeatsTest(unittest.TestCase):
    """A repeated phrase is built once as a star: every note of it has its own delay, fired by the delay before the phrase,
    with the time from the phrase's start. The main line waits for the phrase on ONE delay of the phrase's whole time."""

    def test_a_song_without_repeats_stays_a_straight_chain(self):
        notes, chain = song([50], P, Q)
        self.assertEqual(timing.fold_repeats(chain, notes, 5), chain)
        self.assertEqual(timing.chain_edges(chain), [(i, i + 1) for i in range(len(chain) - 1)])

    def test_a_repeated_phrase_is_built_once_as_a_star_and_waited_for_on_one_delay(self):
        notes, chain = song([50], P, Q, R, S, P, [51], tempo=2.0)
        folded = timing.fold_repeats(chain, notes, 5)
        main = [(c.value_cs, c.tick) for c in folded[:len(folded) - 5]]
        self.assertEqual(main[:2], [(50, 0), (250, None)])          # start, then ONE delay for the phrase's 2.5 s
        self.assertEqual(sum(c.value_cs for c in folded[:len(folded) - 5]), sum(c.value_cs for c in chain))
        self.assertEqual([(c.value_cs, c.tick) for c in folded[-5:]],
                         [(50 * n, t) for n, t in zip(range(1, 6), range(1, 6))])    # offsets from the phrase's start
        self.assertTrue(all(c.to == () for c in folded[-5:]))
        first = len(folded) - 5
        self.assertEqual(folded[0].to, (1, *range(first, first + 5)))
        self.assertEqual(len(folded), len(chain) - 10 + 2 + 5)

    def test_every_note_of_the_phrase_and_of_the_rest_plays_at_the_straight_chains_second(self):
        notes, chain = song([50], P, Q, R, S, P, [51], tempo=2.0)
        folded = timing.fold_repeats(chain, notes, 5)
        flat = dict(zip((c.tick for c in chain), timing.cell_times(chain)))
        for cell, seconds in zip(folded, timing.cell_times(folded)):
            if cell.tick is not None:
                self.assertAlmostEqual(seconds, flat[cell.tick])
        self.assertAlmostEqual(timing.cell_times(folded)[len(folded) - 5 - 1], flat[max(flat)])   # the last main note

    def test_the_pause_ends_exactly_with_the_last_note_of_the_phrase_whatever_the_game_adds_to_a_delay(self):
        # both are ONE delay of the same value fired at the same moment, so the main line continues with the phrase's end
        notes, chain = song([50], P, Q, R, S, P, [51], tempo=2.0)
        folded = timing.fold_repeats(chain, notes, 5)
        for overhead in (0, 1, 7):
            times = hop_times(folded, overhead)
            self.assertEqual(times[1], times[len(folded) - 1], overhead)   # pause = the phrase's last note delay
            # and the gap after the phrase is the next delay's own value plus its own overhead
            self.assertEqual(times[2] - times[1], folded[2].value_cs + overhead)

    def test_the_notes_of_the_second_play_are_not_connected_again(self):
        notes, chain = song([50], P, Q, R, S, P, [51], tempo=2.0)
        folded = timing.fold_repeats(chain, notes, 5)
        built = sorted(t for b in timing.plan_batches(folded, notes) for c in b.cells for t in [folded[c].tick])
        self.assertEqual(built, sorted(set(built)))
        self.assertFalse(set(range(21, 26)) & set(built))

    def test_a_phrase_played_again_before_its_delays_are_free_again_is_not_folded_there(self):
        # a delay is busy for its value after it fires, so the next play must start 2 x the phrase's time later
        notes, chain = song([50], P, P, P, [51], tempo=2.0)   # 2.5 s phrases back to back
        folded = timing.fold_repeats(chain, notes, 5)
        self.assertEqual(sum(c.tick is None for c in folded), 2)   # the first and third play are far enough apart: 5 s
        self.assertEqual([c.tick for c in folded[2:7]], list(range(6, 11)))   # the middle one stays a plain chain

    def test_a_phrase_longer_than_the_longest_delay_is_built_in_parts_that_fit(self):
        long = [34 + n % 23 for n in range(40)]   # 40 different-enough notes, 0.5 s apart: 20 s
        keys = [50] + long + Q + long + [51]
        times = [50 * (n + 1) for n in range(len(keys))]
        chain, folded = self.check_fast(times, keys)
        self.assertLess(len(folded), len(chain) - 30)

    def test_a_loop_played_over_and_over_without_a_break_is_built_from_shorter_parts(self):
        # the whole loop would start again while its delays are busy, a shorter part of it is free again by then
        keys = [50] + (P + Q) * 6 + [51]
        chain, folded = self.check_fast([50 * (n + 1) for n in range(len(keys))], keys)
        self.assertLess(len(folded), len(chain) * 2 / 3)

    def test_a_phrase_at_the_very_start_has_nothing_to_start_it_and_stays(self):
        notes, chain = song(P, Q, R, S, P, [51], tempo=2.0)
        self.assertEqual(timing.fold_repeats(chain, notes, 5), chain)

    def test_phrases_shorter_than_the_minimum_stay_as_they_are(self):
        notes, chain = song([50], P, Q, R, S, P, [51], tempo=2.0)
        self.assertEqual(timing.fold_repeats(chain, notes, 6), chain)

    def test_a_chain_with_branches_folds_too_and_every_note_keeps_its_second(self):
        # 0.25 s per note, and a note 0.01 s after R's first: both hang off Q's last delay, between the two plays of P
        keys = [50] + P + Q + R + S + P + [51]
        notes = {25 * i: [k] for i, k in enumerate(keys)}
        notes[25 * 11 + 1] = [55]
        chain = timing.plan_chain(notes, 100.0, {})
        folded = timing.fold_repeats(chain, notes, 5)
        self.assertEqual(len(folded), len(chain) - 10 + 2 + 5)   # P is built once
        before = {c.tick: t for c, t in zip(chain, timing.cell_times(chain)) if c.tick is not None}
        after = {c.tick: t for c, t in zip(folded, timing.cell_times(folded)) if c.tick is not None}
        self.assertEqual(after, {t: before[t] for t in after})
        self.assertEqual(sorted(set(before) - set(after)), [25 * i for i in range(21, 26)])   # the second P's
        self.assertEqual(sum(c.to not in (None, ()) for c in folded), 3)   # the branch and the two starters of P

    def plays(self, chain):
        """Every (time in 0.01 s, tick, delays on the way) the game plays, a repeated part once per start."""
        out, todo, played = {}, [(0, chain[0].value_cs, 1)], []
        for a, b in timing.chain_edges(chain):
            out.setdefault(a, []).append(b)
        while todo:
            i, t, hops = todo.pop()
            if chain[i].tick is not None:
                played.append((t, chain[i].tick, hops))
            todo += [(j, t + chain[j].value_cs, hops + 1) for j in out.get(i, ())]
        return played

    def check_fast(self, times, keys, held=None, min_len=5):
        """Plan and fold notes at these times (0.01 s); every note of the song must still play, at its time."""
        notes = {t - 1: [k] for t, k in zip(times, keys)}
        for key in held or {}:
            notes[key] = [JET]
        chain = timing.plan_chain(notes, 100.0, {}, held)
        folded = timing.fold_repeats(chain, notes, min_len)

        def heard(c):
            return sorted((t, str(notes[tick])) for t, tick, _ in self.plays(c))
        self.assertEqual(heard(folded), heard(chain))
        self.assertTrue(all(5 <= c.value_cs <= 1000 for c in folded))
        # the game adds ~3 ms per delay on the way: a later note never has fewer, so none overtakes an earlier one
        hops = [h for _, tick, h in sorted(self.plays(folded), key=lambda p: (p[0], p[2])) if not isinstance(tick, tuple)]
        self.assertEqual(hops, sorted(hops))
        return chain, folded

    def test_a_repeated_part_full_of_notes_10_ms_apart_is_built_once(self):
        run = [0, 1, 2, 3, 4, 30, 31, 60, 61, 62]
        times = [50] + [100 + t for t in run] + [450] + [500 + t for t in run] + [700]
        chain, folded = self.check_fast(times, [50] + P + Q + [51] + P + Q + [52])
        self.assertEqual(len(folded), 3 + 2 + 10)   # the notes of their own, a pause per play, the part once
        self.assertLess(len(folded), len(chain))

    def test_a_repeated_part_that_starts_or_goes_on_within_005_s_of_another_note_keeps_every_time(self):
        run = [0, 2, 4, 20, 21, 40, 60, 61, 80, 82]
        times = [50] + [52 + t for t in run] + [136, 400] + [402 + t for t in run] + [485, 700]
        chain, folded = self.check_fast(times, [50] + P + Q + [51, 50] + P + Q + [52, 53])
        self.assertLess(len(folded), len(chain))

    def test_random_fast_songs_with_repeats_and_jets_keep_every_note_at_its_time(self):
        rng, saved = random.Random(3), 0
        for _ in range(60):
            phrase = [(rng.randint(1, 30), rng.randint(33, 57)) for _ in range(12)]
            times, keys, t = [], [], 5
            for _ in range(5):
                for gap, key in phrase + [(rng.randint(1, 300), rng.randint(33, 57)) for _ in range(rng.randint(1, 8))]:
                    t += gap
                    times.append(t)
                    keys.append(key)
            held = {(rng.choice(times[10:]), n): rng.choice([5, 30, 200]) for n in range(2)}
            chain, folded = self.check_fast(times, keys, held)
            saved += len(chain) - len(folded)
        self.assertGreater(saved, 0)

    def test_the_end_of_the_main_line_links_to_nothing_and_every_delay_is_in_the_game_range(self):
        notes, chain = song([50], P, Q, R, S, P, [51], tempo=2.0)
        folded = timing.fold_repeats(chain, notes, 5)
        self.assertEqual(folded[len(folded) - 6].to, ())
        self.assertTrue(all(timing.DELAY_MIN_CS <= c.value_cs <= timing.DELAY_MAX_CS for c in folded))

class AbsoluteCoordinateTest(unittest.TestCase):
    def test_windows_maps_it_back_to_exactly_the_same_pixel(self):
        # SendInput turns an absolute value back into a pixel as value * size // 65536
        for size, origin in ((1920, 0), (2560, 0), (3840, 0), (4480, -1920)):
            for pixel in range(origin, origin + size):
                value = timing.absolute_coordinate(pixel, origin, size)
                self.assertTrue(0 <= value <= 65535)
                self.assertEqual(origin + value * size // 65536, pixel)


class GridPointsTest(unittest.TestCase):
    def test_cells_are_centred_half_a_cell_inside_the_two_corners(self):
        points = timing.grid_points((0, 0), (100, 50), 4, 2, 7)  # rows left to right, last row partial
        self.assertEqual(len(points), 7)
        self.assertEqual(points[0], (12.5, 12.5))
        self.assertEqual(points[5], (37.5, 37.5))

    def test_skew_stretches_the_grid_around_its_centre_as_in_music_plus_plus_plus(self):
        points = timing.grid_points((100, 200), (200, 250), 4, 2, 8, skew_x=0.1, skew_y=-0.2)
        self.assertAlmostEqual(points[0][0], 150 - 37.5 * 1.1)
        self.assertAlmostEqual(points[0][1], 225 - 12.5 * 0.8)
        self.assertAlmostEqual(points[7][0], 150 + 37.5 * 1.1)

    def test_corners_given_in_any_order(self):
        self.assertEqual(timing.grid_points((100, 50), (0, 0), 4, 2, 1), [(12.5, 12.5)])

    def test_more_cells_than_the_grid_holds_is_rejected(self):
        with self.assertRaises(ValueError):
            timing.grid_points((0, 0), (100, 50), 2, 2, 5)

class EstimateTest(unittest.TestCase):
    def test_build_time_counts_clicks_ctrl_and_waits(self):
        batches = [timing.Batch("F#0", 0, [0, 1, 2], 0), timing.Batch("C#7", 0, [0], 3)]
        # 10 FPS: a click is 3 frames = 0.3 s; Ctrl down + up = 4 frames
        self.assertAlmostEqual(timing.build_seconds(batches, 0.1, 1.0, 0.0, 0.0),
                               (4 * 0.3 + 0.4 + 1.0) + (2 * 0.3 + 1.0))

    def test_delay_tool_time(self):
        # per group: 6,6 + ctrl, v, ctrl up, enter + 6,6 = 8 keys of 2 frames, 4 waits (2 of them longer by 0.01 s for each
        # selected delay), clicks on cells and value, Shift
        self.assertAlmostEqual(timing.delay_seconds([(50, [0, 1])], 0.1, 0.6, 0.01), 1.6 + 4 * 0.6 + 0.04 + 3 * 0.3 + 0.4)


class WaitTest(unittest.TestCase):
    def test_wait_after_note(self):
        self.assertAlmostEqual(timing.wait_after_note(0.5, 0.001, 0.0001, 300, 2000), 1.0)


class StraightChainTest(unittest.TestCase):
    def test_close_notes_are_0_05_s_apart_and_the_next_gap_makes_up_for_it(self):
        notes = {t: [45] for t in (0, 1, 2, 3, 49, 2049)}   # 100 t/s: 0.01, 0.02, 0.03, 0.04, 0.50 and 20.50 s
        chain = timing.plan_chain(notes, 100.0, {}, straight=True)
        self.assertEqual({c.to for c in chain}, {None})
        self.assertEqual([c.value_cs for c in chain], [5, 5, 5, 5, 34, 1000, 1000])   # all 0.04 s later: the start
        self.assertEqual(timing.late_cs(chain, 100.0, {}), [0, 4, 8, 12, 0, 0])

    def test_a_song_without_close_notes_is_the_same_either_way(self):
        notes = {t: [45] for t in range(0, 400, 5)}
        self.assertEqual(timing.plan_chain(notes, 100.0, {5: 90.0}, straight=True), timing.plan_chain(notes, 100.0, {5: 90.0}))


if __name__ == "__main__":
    unittest.main()
