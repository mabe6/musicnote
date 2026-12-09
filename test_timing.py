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
