"""Explicit racket-hand assignments for one fixed-end recording."""
from argparse import ArgumentTypeError

SIDES = ('near', 'far')
HANDS = ('right', 'left')
PLAYERS = tuple(f'{side}-{i}' for side in SIDES for i in (1, 2))


def assignment(value):
    player, _, hand = value.partition('=')
    if player not in PLAYERS or hand not in HANDS:
        raise ArgumentTypeError('expected near-1, near-2, far-1 or far-2 followed by =left or =right')
    return player, hand


def add_hand_arguments(parser):
    for side in SIDES:
        parser.add_argument(f'--{side}-hand', choices=HANDS,
                            help=f'racket hand for the {side} court half (default right)')
    parser.add_argument('--player-hand', type=assignment, action='append', default=[],
                        metavar='ID=HAND', help='override a player, e.g. near-2=left (repeatable)')


def preferences(args):
    result = {s: getattr(args, s+'_hand') for s in SIDES if getattr(args, s+'_hand')}
    for player, hand in args.player_hand:
        result[player.split('-')[0], player] = hand
    return result


def player_cards(video, report, output, calibration=None):
    """Show the clearest identified view of each slot, even across different frames."""
    import cv2
    import numpy as np

    best = {}
    for t, frame in zip(report['timestamps_s'], report['frames'], strict=True):
        for side in SIDES:
            for p in frame[side]:
                if not p['visible'] or p.get('identity_uncertain'):
                    continue
                l, top, r, b = p['box_xyxy_px']
                score = (not p['edge_clipped'], (b-top)*p['confidence'])
                key = p['track_id']
                if key not in best or score > best[key][0]:
                    best[key] = score, t, (l, top, r, b)
    if not best:
        return []
    cap = cv2.VideoCapture(str(video))
    lens = None
    cards = []
    try:
        for key in sorted(best):
            _, t, (l, top, r, b) = best[key]
            cap.set(cv2.CAP_PROP_POS_MSEC, 1000*t)
            ok, image = cap.read()
            if not ok:
                raise ValueError(f'Cannot read player preview at {t:.3f}s')
            if calibration is not None:
                from .rally.lens import Lens
                lens = lens or Lens.from_calibration(calibration, image.shape[1::-1])
                image = lens.image(image)
            size = max((b-top)*1.15, (r-l)*1.6, 4)
            patch = cv2.getRectSubPix(image, (int(.75*size), int(size)), ((l+r)/2, (top+b)/2))
            card = np.full((392, 256, 3), (36, 30, 23), np.uint8)
            card[8:328, 8:248] = cv2.resize(patch, (240, 320))
            cv2.putText(card, key, (12, 365), 0, .8, (189, 239, 167), 2, cv2.LINE_AA)
            cv2.putText(card, f'{t:.2f}s', (148, 365), 0, .55, (240, 240, 240), 1, cv2.LINE_AA)
            cards.append(card)
    finally:
        cap.release()
    if not cv2.imwrite(str(output), np.hstack(cards)):
        raise OSError(f'Cannot write {output}')
    return sorted(best)


def pick_hands(args, video, report, output, calibration=None):
    players = player_cards(video, report, output, calibration)
    if not players:
        raise ValueError('No confidently tracked players to select')
    print(f'Open {output} to identify each player. Press Enter to keep the displayed hand.')
    defaults = preferences(args)
    for player in players:
        side = player.split('-')[0]
        default = defaults.get((side, player), defaults.get(side, 'right'))
        while True:
            choice = input(f'{player}  left/right [{default}] ').strip().lower()
            if not choice:
                break
            if choice in HANDS:
                args.player_hand.append((player, choice))
                break
