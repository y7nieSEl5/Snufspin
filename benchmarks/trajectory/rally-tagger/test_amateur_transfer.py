import unittest

from amateur_transfer import score


class AmateurTransferTests(unittest.TestCase):
    def test_serve_toss_ignored_side_and_extra(self):
        events = [
            {"label": "H", "frame": 1, "tag": "toss"},
            {"label": "H", "frame": 30, "tag": "serve", "player": "near"},
            {"label": "H", "frame": 60, "tag": "far", "player": "far"},
            {"label": "B", "frame": 90},
        ]

        def result(include):
            return score(
                {"events": events, "frame_offset": 0, "fps": 60},
                [1 / 60, 0.5, 0.53, 1.0, 1.5],
                [0.5, 0.52],
                include,
            )

        primary = result(False)
        self.assertEqual(
            (
                primary["marks"],
                primary["matched"],
                primary["unmatched"],
                primary["ignored"],
            ),
            (1, 1, 3, 1),
        )
        self.assertEqual(primary["near_bounce"], 1)
        self.assertEqual(primary["supported_matched"], 1)
        self.assertEqual(result(True)["sparse_matched"], 1)
