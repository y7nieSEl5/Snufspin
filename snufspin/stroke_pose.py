"""Contact geometry and racket-hand evidence from COCO player tracks."""
from math import hypot
from statistics import median


WRISTS = {'left': 9, 'right': 10}


def add_hand_arguments(parser):
    for side in ('near', 'far'):
        parser.add_argument(f'--{side}-hand', choices=['auto', 'right', 'left'], default='auto',
                            help=f'racket hand for the tracker {side} court half')


def lateral_ball(camera, detection, torso, height, player_x, direction):
    """Player-right offset in body heights. Court +Y is left when facing +X."""
    rotation = camera['world_to_camera']
    axis = rotation[0][1]
    u, v = detection['pixel']
    t = detection['time_s']
    # Without depth calibration, reduce trust as projected court width shrinks.
    if (player_x is None or len(rotation) < 3
            or not {'focal_px', 'principal_px', 'position_m'} <= camera.keys()):
        if abs(axis) < .35 or t > .12 * abs(axis):
            return None
        return -direction * (u - torso[0]) / (axis * height)

    # Intersect the two viewing rays with vertical planes through the hitter
    # and a range of plausible contact depths. A late ball can already be
    # metres down court. Use it only if the side survives that uncertainty.
    fx, fy = camera['focal_px']
    cx, cy = camera['principal_px']
    camera_x = camera['position_m'][0]

    def ray(pixel):
        x, y = (pixel[0]-cx)/fx, (pixel[1]-cy)/fy
        return [x*a + y*b + c for a, b, c in zip(*rotation)]

    body, ball = ray(torso), ray((u, v))
    if abs(body[0]) < .3 or abs(ball[0]) < .3:
        return None
    depth = (player_x - camera_x) / body[0]
    if depth <= 0:
        return None
    center = depth * body[1]
    offsets = []
    for reach in (-.15, .75 + 40*t):
        z = (player_x + direction*reach - camera_x) / ball[0]
        if z <= 0:
            return None
        offsets.append(direction * (center - z*ball[1]) * fy / (height*depth))
    if offsets[0]*offsets[1] <= 0:
        return None
    if min(map(abs, offsets)) < .08:
        return None
    return median(offsets)


def paired_grip(track):
    """Look for sustained, moving wrists together, not a single crossing."""
    pairs = []
    observed = 0
    for t, player in track:
        points = player['keypoints']
        h = player['box_xyxy_px'][3] - player['box_xyxy_px'][1]
        if h < 25 or abs(t) > .14 or min(points[i][2] for i in (9, 10, 11, 12)) < .45:
            continue
        observed += 1
        left, right = points[9:11]
        if hypot(left[0]-right[0], left[1]-right[1]) <= .13*h:
            x, y = ((left[i]+right[i]-points[11][i]-points[12][i])/(2*h) for i in (0, 1))
            pairs.append((t, x, y))
    return (len(pairs) >= max(3, .75*observed) and pairs[0][0] <= -.04 and pairs[-1][0] >= 0
            and hypot(pairs[-1][1]-pairs[0][1], pairs[-1][2]-pairs[0][2]) >= .09)


def hand_vote(views):
    """Single-contact vote. Both offsets are normalized to each candidate hand."""
    left, right = views['left'], views['right']
    if left.get('paired'):
        return None
    candidates = [('left', left, right), ('right', right, left)]
    for hand, a, b in candidates:
        if a.get('wrist_range', 0) >= .18 and a.get('overhead') and not b.get('overhead'):
            return hand
    for hand, a, b in candidates:
        if (a.get('wrist_range', 0) >= .18 and 'ball' in a and 'contact' in a and 'contact' in b
                and abs(a['ball']-a['contact']) + .13 < abs(b['ball']-b['contact'])):
            return hand
    for hand, a, b in candidates:
        motion = a.get('wrist_range', 0)
        if motion >= .22 and motion > 1.5*b.get('wrist_range', 0) + .04:
            return hand
    return None


def clear_swing(views, hand):
    """One vote suffices when the swinging wrist clearly separates from its partner."""
    active = views[hand]
    other = views['right' if hand == 'left' else 'left']
    motion = active.get('wrist_range', 0)
    if motion < .28:
        return False
    if ('ball' in active and 'contact' in active and 'contact' in other
            and abs(active['ball'] - active['contact']) + .18 < abs(other['ball'] - other['contact'])):
        return True
    if 'wrist_range' in other and motion > 2 * other['wrist_range']:
        return True
    # An occluded second wrist is not evidence that it was stationary.
    return ('prep' in active and 'finish' in active
            and abs(active['prep'] - active['finish']) >= .25)


class RallyHands:
    """Collect votes in contact order. A locked player never changes hands mid-rally."""

    def __init__(self):
        self.pending = {}
        self.locked = {}

    def observe(self, key, views, pose, hit_id):
        if pose.get('hand_source') != 'contact':
            return
        hand = pose['hand']
        if self.pending.get(key) == hand or clear_swing(views, hand):
            self.locked[key] = hand, hit_id
            pose['hand_lock_id'] = hit_id
        else:
            self.pending[key] = hand


def swing_path(motion):
    """Require sustained vertical motion through impact in torso coordinates."""
    levels = []
    for lo, hi in ((-.18, -.055), (-.055, .045), (.045, .161)):
        values = [-y for t, _, y in motion if lo <= t < hi]
        if len(values) < 2:
            return None
        levels.append(median(values))
    before, contact, after = levels
    if (contact-before)*(after-contact) <= 0 or min(abs(contact-before), abs(after-contact)) < .04:
        return None
    return round(after-before, 4)
