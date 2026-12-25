import argparse
import unittest
from unittest.mock import patch

from snufspin.handedness import add_hand_arguments, assignment, pick_hands, preferences
from snufspin.identity import identity_frames


class PreferencesTest(unittest.TestCase):
    def test_photo_choices_override_flags_and_keep_defaults(self):
        parser = argparse.ArgumentParser()
        add_hand_arguments(parser)
        args = parser.parse_args(['--near-hand', 'left', '--player-hand', 'near-1=right',
                                  '--player-hand', 'far-1=right'])
        with patch('snufspin.handedness.player_cards', return_value=['far-1', 'near-1', 'near-2']), \
                patch('builtins.print'), patch('builtins.input', side_effect=['typo', 'left', '', '']):
            pick_hands(args, None, None, 'players.jpg')
        self.assertEqual(preferences(args), {'near': 'left', ('near', 'near-1'): 'right',
                                             ('far', 'far-1'): 'left'})
        for value in ['near-3=left', 'far-1=auto', 'near=left', 'right']:
            with self.assertRaises(argparse.ArgumentTypeError):
                assignment(value)

    def test_image_overlap_and_reversed_tracklets(self):
        def slot(index, left, shade):
            return dict(track_id=f'near-{index}', x_m=2*index, y_m=4, visible=True,
                        box_xyxy_px=[left, 0, left+30, 100],
                        _appearance={'shorts': (shade,)*3})

        frames = [dict(near=[slot(1, 0, .1), slot(2, 60, .9)]) for _ in range(3)]
        frames.append(dict(near=[slot(1, 20, .1), slot(2, 25, .9)]))
        frames.extend(dict(near=[slot(1, 0, .9), slot(2, 60, .1)]) for _ in range(4))
        times = [i/30 for i in range(len(frames))]
        corrected = identity_frames(times, frames)
        self.assertTrue(corrected[3]['near'][0]['identity_uncertain'])
        self.assertFalse(corrected[4]['near'][0]['identity_uncertain'])
        self.assertEqual(corrected[-1]['near'][0]['track_id'], 'near-1')
        self.assertEqual(corrected[-1]['near'][0]['box_xyxy_px'][0], 60)
        self.assertEqual(corrected, identity_frames(times, corrected))
        for frame in frames:
            for player in frame['near']:
                player.pop('_appearance')
        self.assertTrue(identity_frames(times, frames)[-1]['near'][0]['identity_uncertain'])
