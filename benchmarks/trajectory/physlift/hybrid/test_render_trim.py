import unittest

from render_trim import overlay, stamp


class OverlayTest(unittest.TestCase):
    def test_source_clock_and_cut(self):
        self.assertEqual(stamp(59.999), "0:01:00.00")
        hud = overlay("g2", [(0, 3), (15, 18)], [(2, .86), (15, .4)], .86)
        self.assertIn("SKIPPED  12.0s", hud)
        self.assertIn("CLIP  02 / 02", hud)
        self.assertIn("00:15.0", hud)
        self.assertIn("}HIT", hud)
        self.assertIn("}TRIM PEAK", hud)
        self.assertNotIn("00:08.0", hud)

    def test_peak_flash_stops_before_next_peak(self):
        hud = overlay("b1", [(0, 2)], [(1, .55), (1.3, .93)], .86)
        self.assertIn("0:00:01.00,0:00:01.30", hud)
        self.assertIn("0:00:01.30,0:00:01.85", hud)
