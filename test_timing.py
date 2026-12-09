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

    def test_tick_shorter_than_005_uses_minimum_and_catches_up_later(self):
        # 30 t/s: targets 3.3, 6.7, 36.7 cs
        chain = timing.plan_chain({0: [40], 1: [40], 10: [40]}, 30.0, {})
        self.assertEqual(values(chain), [5, 5, 27])

    def test_every_value_is_in_game_range(self):
        ticks = {0: [40], 1: [40], 2: [40], 400: [40], 401: [40]}
        for tempo in (1.0, 5.93, 16.0, 30.0):
            for v in values(timing.plan_chain(ticks, tempo, {})):
                self.assertTrue(5 <= v <= 1000, (tempo, v))

    def test_zero_tempo_is_rejected(self):
        with self.assertRaises(ValueError):
            timing.plan_chain({0: [40]}, 0.0, {})

    def test_the_overhead_the_game_adds_to_every_delay_is_taken_off_each_delay(self):
        # measured in game: ~3 ms more than the value for every delay the signal passes, so the song ran ~2 s late
        # at its end; 10 t/s with 1 cs of overhead: 9 cs + 1 cs = 10 cs a tick
        chain = timing.plan_chain({t: [40] for t in range(5)}, 10.0, {}, hop_ms=10)
        self.assertEqual(values(chain), [9] * 5)

    def test_with_the_overhead_every_note_plays_within_half_a_cs_of_the_song_time(self):
        for tempo, step in ((7.0, 2), (18.0, 1)):
            notes = {t: [40] for t in range(0, 300, step)}
            game = 0.0
            for cell in timing.plan_chain(notes, tempo, {}, hop_ms=3):
                game += cell.value_cs + 0.3
                self.assertLessEqual(abs(game - timing.song_time(cell.tick + 1, tempo, {}) * 100), 0.5 + 1e-9)

    def test_every_delay_of_a_long_gap_pays_its_own_overhead(self):
        chain = timing.plan_chain({0: [40], 15: [40]}, 1.0, {}, hop_ms=10)   # 3 delays: 100 + 750 + 750 cs
        self.assertEqual(values(chain), [99, 749, 749])
        self.assertEqual(sum(values(chain)) + 3, 1600)

    def test_a_tick_the_game_cannot_play_that_fast_still_gets_the_minimum(self):
        chain = timing.plan_chain({t: [40] for t in range(20)}, 20.0, {}, hop_ms=10)   # 5 cs a tick, 4 cs left
        self.assertEqual(set(values(chain)), {timing.DELAY_MIN_CS})

    def test_without_the_overhead_nothing_changes(self):
        notes = {t: [40] for t in range(40)}
        self.assertEqual(timing.plan_chain(notes, 18.0, {}, hop_ms=0), timing.plan_chain(notes, 18.0, {}))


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

    CELLS = [(row, number) for _, row, number in timing.DEFAULT_COLOURS]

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
    TABLE = ((10, 6, 10), (25, 6, 0), (None, 5, 10))

    def test_a_delay_takes_the_first_row_whose_limit_it_does_not_pass(self):
        self.assertEqual([timing.colour_row(v, self.TABLE) for v in (5, 10, 11, 25, 26, 1000)], [0, 0, 1, 1, 2, 2])

    def test_every_speed_of_the_song_is_listed_with_its_count_and_colour_row_slowest_last(self):
        chain = [timing.Cell(v, None) for v in (50, 8, 30, 50, 8)]
        self.assertEqual(timing.colour_speeds(chain, self.TABLE), [(8, 2, 0), (30, 1, 2), (50, 2, 2)])

    def test_groups_are_in_table_order_and_hold_every_cell_once(self):
        chain = [timing.Cell(v, None) for v in (50, 8, 30, 50, 8)]
        self.assertEqual(timing.paint_groups(chain, self.TABLE), [(0, [1, 4]), (2, [0, 2, 3])])

    def test_the_same_time_has_the_same_colour_in_every_song(self):
        quick = [timing.Cell(v, None) for v in (5, 25)]
        slow = [timing.Cell(v, None) for v in (25, 900)]
        self.assertIn((2, [1]), timing.paint_groups(quick))   # 0,25 s: the third colour
        self.assertIn((2, [0]), timing.paint_groups(slow))

    def test_paint_time(self):
        # grupa: klik w paletę i w każdy delay po 3 klatki, plus 2 klatki czekania po kliku w paletę
        self.assertAlmostEqual(timing.paint_seconds([(0, [0, 1])], 0.1), 3 * 0.3 + 0.2)

    def test_the_default_table_is_valid_and_has_nine_colours(self):
        self.assertTrue(timing.valid_colours(timing.DEFAULT_COLOURS))
        self.assertEqual(len(timing.DEFAULT_COLOURS), 9)

    def test_a_table_must_rise_use_real_palette_cells_and_end_open(self):
        self.assertTrue(timing.valid_colours([[10, 6, 10], [None, 5, 10]]))
        for bad in ([[20, 6, 10], [10, 5, 10], [None, 5, 10]],   # limits do not rise
                    [[10, 0, 7], [None, 5, 10]],                  # row 0 has cells 0..6
                    [[10, 6, 10], [20, 5, 10]],                   # the last row has no limit
                    [[10, 6, 10], [None, 5, 10, 1]], [], "x", None):
            self.assertFalse(timing.valid_colours(bad), bad)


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


def song(*parts, tempo=10.0):
    """One note per tick from the given key lists; plan_chain gives every tick 10 cs at 10 t/s."""
    keys = [key for part in parts for key in part]
    notes = {tick: [key] for tick, key in enumerate(keys)}
    return notes, timing.plan_chain(notes, tempo, {})


class FoldRepeatsTest(unittest.TestCase):
    def test_a_song_without_repeats_stays_a_straight_chain(self):
        notes, chain = song([50], P, Q)
        self.assertEqual(timing.fold_repeats(chain, notes, 5), chain)
        self.assertEqual(timing.chain_edges(chain), [(i, i + 1) for i in range(len(chain) - 1)])

    def test_a_repeated_phrase_is_built_once_and_started_from_both_places(self):
        notes, chain = song([50], P, Q, P, [51])
        folded = timing.fold_repeats(chain, notes, 5)
        # main line: start, pause for the phrase, Q, pause for the phrase, last note; then the phrase itself
        self.assertEqual([(c.value_cs, c.tick) for c in folded],
                         [(10, 0), (50, None)] + [(10, t) for t in range(6, 11)] + [(50, None), (10, 16)]
                         + [(10, t) for t in range(1, 6)])
        self.assertEqual(timing.chain_edges(folded),
                         [(0, 1), (0, 9)] + [(i, i + 1) for i in range(1, 6)] + [(6, 7), (6, 9), (7, 8)]
                         + [(i, i + 1) for i in range(9, 13)])

    def test_the_folded_song_plays_every_note_at_the_same_second_as_the_straight_one(self):
        notes, chain = song([50], P, Q, P, [51])
        folded = timing.fold_repeats(chain, notes, 5)
        flat = dict(zip((c.tick for c in chain), timing.cell_times(chain)))
        for cell, seconds in zip(folded, timing.cell_times(folded)):
            if cell.tick is not None:
                self.assertAlmostEqual(seconds, flat[cell.tick])   # the phrase: its first play
        self.assertAlmostEqual(timing.cell_times(folded)[8], flat[16])  # the last note, after both pauses

    def hop_times(self, chain, hop_cs):
        """Game seconds when every cell plays if each delay the signal passes also costs hop_cs (the game's overhead)."""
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

    def test_the_pause_adds_the_overhead_of_the_delays_it_replaces_so_the_main_line_does_not_get_ahead(self):
        # measured in game: every delay a signal passes takes ~3 ms longer than its value, and the pause is one delay
        # where the phrase is `length` delays: without the extra the main line goes on early, after each phrase
        notes, chain = song([50], P, Q, P, [51])
        folded = timing.fold_repeats(chain, notes, 5, hop_ms=10)   # 1 cs a delay
        self.assertEqual([c.value_cs for c in folded if c.tick is None], [54, 54])   # 50 + (5 - 1) * 1
        flat = dict(zip((c.tick for c in chain), self.hop_times(chain, 1)))
        for cell, t in zip(folded, self.hop_times(folded, 1)):
            if cell.tick is not None:
                self.assertEqual(t, flat[cell.tick])   # every note plays at the straight chain's second, overhead included

    def test_a_phrase_is_found_by_its_plan_without_the_overhead_whose_rounding_differs_in_each_place(self):
        # 12 t/s: a tick is 8,33 cs, the phrase comes again 12 cells = exactly 100 cs later, but taking 0,3 cs off each
        # delay shifts the rounding by 3,6 cs there: the values of the two places no longer match
        notes, plain = song([50], P, Q, Q[:2], P, [51], tempo=12.0)   # the phrase at cells 1-5 and 13-17
        compensated = timing.plan_chain(notes, 12.0, {}, hop_ms=3)
        values = [c.value_cs for c in compensated]
        self.assertNotEqual(values[1:6], values[13:18])
        self.assertEqual(len(timing.fold_repeats(compensated, notes, 5, hop_ms=3)), len(compensated))   # not found
        folded = timing.fold_repeats(compensated, notes, 5, hop_ms=3, same_as=plain)
        self.assertEqual(len(folded), len(compensated) - 3)   # 10 cells become 2 pauses and 5 cells at the end
        self.assertEqual([c.value_cs for c in folded if c.tick is None],   # each pause: its own cells + 4 x 0,3 cs
                         [sum(values[1:6]) + 1, sum(values[13:18]) + 1])

    def test_the_overhead_is_rounded_to_the_game_step_and_is_zero_without_it(self):
        notes, chain = song([50], P, Q, P, [51])
        self.assertEqual([c.value_cs for c in timing.fold_repeats(chain, notes, 5, hop_ms=3) if c.tick is None], [51, 51])
        self.assertEqual([c.value_cs for c in timing.fold_repeats(chain, notes, 5, hop_ms=0) if c.tick is None], [50, 50])

    def test_the_overhead_of_a_split_pause_counts_one_delay_per_part(self):
        notes, chain = song([50], P * 3, Q, P * 3, [51], tempo=1.0)   # 15 cells of 1 s
        folded = timing.fold_repeats(chain, notes, 5, hop_ms=10)
        parts = [c.value_cs for c in folded[1:3]]
        self.assertEqual(sum(parts), 1500 + 13)   # 15 cells replaced by 2 delays: 13 hops fewer
        self.assertTrue(all(value <= timing.DELAY_MAX_CS for value in parts))

    def test_the_extra_never_pushes_a_pause_over_the_game_limit(self):
        notes, chain = song([50], P * 2, Q, P * 2, [51], tempo=1.0)   # 10 cells of 1 s: exactly one full delay of 10 s
        folded = timing.fold_repeats(chain, notes, 5, hop_ms=10)
        pauses = [c.value_cs for c in folded if c.tick is None]
        self.assertEqual(sum(pauses), 2 * (1000 + 10 - 2))   # two pauses of two delays each: 10 cells -> 2 hops
        self.assertTrue(all(value <= timing.DELAY_MAX_CS for value in pauses))

    def test_the_notes_of_the_second_play_are_not_connected_again(self):
        notes, chain = song([50], P, Q, P, [51])
        folded = timing.fold_repeats(chain, notes, 5)
        built = sorted(t for b in timing.plan_batches(folded, notes) for c in b.cells for t in [folded[c].tick])
        self.assertEqual(built, sorted(set(built)))
        self.assertFalse(set(range(11, 16)) & set(built))

    def test_back_to_back_repeats_start_the_phrase_from_each_pause(self):
        notes, chain = song([50], P, P, P, [51])
        folded = timing.fold_repeats(chain, notes, 5)
        self.assertEqual([(c.value_cs, c.tick) for c in folded[:5]], [(10, 0), (50, None), (50, None), (50, None), (10, 16)])
        self.assertEqual(timing.chain_edges(folded)[:8], [(0, 1), (0, 5), (1, 2), (1, 5), (2, 3), (2, 5), (3, 4), (5, 6)])

    def test_a_phrase_at_the_very_start_has_nothing_to_start_it_and_stays(self):
        notes, chain = song(P, Q, P, [51])
        folded = timing.fold_repeats(chain, notes, 5)
        self.assertEqual(len(folded), len(chain))

    def test_a_pause_over_10_s_is_split_into_delays_chained_in_line(self):
        notes, chain = song([50], P * 3, Q, P * 3, [51], tempo=1.0)   # 15 cells of 1 s = 15 s
        folded = timing.fold_repeats(chain, notes, 5)
        self.assertEqual([c.value_cs for c in folded[1:3]], [750, 750])
        self.assertEqual(timing.chain_edges(folded)[:4], [(0, 1), (0, folded.index(timing.Cell(100, 1, None))), (1, 2), (2, 3)])

    def test_a_phrase_whose_pauses_would_take_as_many_delays_as_it_saves_stays(self):
        notes, chain = song([50], P * 2, Q, P * 2, [51], tempo=0.1)   # every cell is 10 s: 10 pause delays each
        self.assertEqual(len(timing.fold_repeats(chain, notes, 5)), len(chain))

    def test_phrases_shorter_than_the_minimum_stay_as_they_are(self):
        notes, chain = song([50], P, Q, P, [51])
        self.assertEqual(len(timing.fold_repeats(chain, notes, 6)), len(chain))

    def test_the_end_of_the_main_line_and_of_the_phrase_link_to_nothing(self):
        notes, chain = song([50], P, Q, P, [51])
        folded = timing.fold_repeats(chain, notes, 5)
        self.assertEqual((folded[8].to, folded[13].to), ((), ()))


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
        # per group: 6,6 + ctrl+v, enter + 6,6 = 6 keys of 2 frames, value wait, clicks on cells and value
        self.assertAlmostEqual(timing.delay_seconds([(50, [0, 1])], 0.1, 0.6), 1.2 + 0.6 + 3 * 0.3 + 0.4)


class WaitTest(unittest.TestCase):
    def test_wait_after_note(self):
        self.assertAlmostEqual(timing.wait_after_note(0.5, 0.001, 0.0001, 300, 2000), 1.0)


if __name__ == "__main__":
    unittest.main()
