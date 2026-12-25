"""Contact geometry and racket-hand evidence from COCO player tracks."""
from dataclasses import dataclass
from math import hypot
from statistics import median


WRISTS = {'left': 9, 'right': 10}


def add_hand_arguments(parser):
    for side in ('near', 'far'):
        parser.add_argument(f'--{side}-hand', choices=['auto', 'right', 'left'], default='auto',
                            help=f'racket hand for the tracker {side} court half')


def _plane(camera, player_x, direction):
    """Intersect camera rays with X = player_x. Coordinates are player-right and up."""
    rotation = camera['world_to_camera']
    if (player_x is None or len(rotation) < 3
            or not {'focal_px', 'principal_px', 'position_m'} <= camera.keys()):
        return None
    fx, fy = camera['focal_px']
    cx, cy = camera['principal_px']
    dx = player_x - camera['position_m'][0]

    def project(point, reach=0.):
        u, v = (point[0]-cx)/fx, (point[1]-cy)/fy
        x, y, z = (u*a + v*b + c for a, b, c in zip(*rotation))
        # Nearly parallel rays amplify a one-pixel error into large offsets.
        if abs(x) < .08:
            return None
        depth = (dx + direction*reach) / x
        if depth <= 0:
            return None
        # The camera origin cancels when subtracting the torso. +Y is left
        # for a player on the low-X half looking toward the net.
        return -direction*depth*y, depth*z
    return project


@dataclass
class _Frame:
    time: float
    wrists: dict  # relative to torso, in metres or (legacy only) pixels
    torso: float | None
    height: float
    metric: bool
    lateral: bool
    ball: float | None


def _torso(joints):
    """Midpoint between shoulder and hip centres, plus shoulder-to-hip height."""
    shoulders = [joints[i] for i in (5, 6) if i in joints]
    hips = [joints[i] for i in (11, 12) if i in joints]
    points = shoulders + hips
    if len(points) < 2:
        return None
    if not shoulders or not hips:
        x, y = map(median, zip(*points))
        return x, y, None
    a, b = map(median, zip(*shoulders))
    c, d = map(median, zip(*hips))
    return (a+c)/2, (b+d)/2, hypot(a-c, b-d)


def _frame(t, player, camera, direction, detection):
    pts = player['keypoints']
    l, top, r, bottom = player['box_xyxy_px']
    if bottom-top < 25:
        return None
    plane = _plane(camera, player.get('x_m'), direction)
    if plane:
        project = plane
        head, foot = project(((l+r)/2, top)), project(((l+r)/2, bottom))
        if not head or not foot:
            return None
        scale = head[1] - foot[1]
        if not .5 <= scale <= 3:
            return None
        lateral = True
    else:
        # Legacy inputs without a camera or player depth cannot supply metres.
        axis = camera['world_to_camera'][0][1]
        scale = bottom-top
        lateral = abs(axis) >= .35

        def project(point):
            return direction * (1 if axis < 0 else -1) * point[0], -point[1]

    joints = {i: project(pts[i]) for i in (5, 6, 9, 10, 11, 12) if pts[i][2] >= .45}
    joints = {i: p for i, p in joints.items() if p is not None}
    center = _torso(joints)
    if not center:
        return None
    x0, z0, length = center
    wrists = {i: (x-x0, z-z0) for i, (x, z) in joints.items() if i in (9, 10)}
    ball = None
    if detection and lateral and abs(t) < .055:
        pixel, delay = detection['pixel'], detection['time_s']
        if plane:
            # Avoid reversing the cue when the first detection is well into flight.
            points = [plane(pixel, reach) for reach in (-.15, 0., .75+40*delay)]
            if all(points):
                low, at_player, high = [p[0]-x0 for p in points]
                if low*high > 0 and min(abs(low), abs(high)) >= .08*scale:
                    ball = at_player
        elif delay <= .12 * abs(axis):
            ball = (project(pixel)[0]-x0)/abs(axis)
    return _Frame(t, wrists, length, scale, plane is not None, lateral, ball)


def grip_features(track):
    """Use local image distances. At the grip the hands share depth with each
    other, but need not share the torso's depth, especially on oblique views.
    """
    samples = []
    for t, player in track:
        if not -.10 <= t <= .08:
            continue
        pts = player['keypoints']
        h = player['box_xyxy_px'][3] - player['box_xyxy_px'][1]
        if h < 25 or min(pts[i][2] for i in (9, 10)) < .45:
            continue
        body = _torso({i: pts[i][:2] for i in (5, 6, 11, 12) if pts[i][2] >= .45})
        if not body or not body[2] or not .15*h <= body[2] <= .65*h:
            continue
        x, y, length = body
        (a, b, _), (u, v, _) = pts[9:11]
        samples.append((t, hypot(a-u, b-v), (a+u)/2-x, (b+v)/2-y, length))
    if len(samples) < 3:
        return dict(paired=False)
    torso = median(row[4] for row in samples)
    gap = median(row[1] for row in samples)/torso
    # Allow small joint jitter, but require close observations on both sides
    # of impact and shared movement to exclude crossings and the ready stance.
    close = [row for row in samples if row[1] <= .30*torso]
    paired = (gap <= .25 and len(close) >= max(3, 2*len(samples)/3)
              and close[0][0] <= -.03 and close[-1][0] >= 0
              and hypot(close[-1][2]-close[0][2], close[-1][3]-close[0][3]) >= .16*torso)
    return dict(paired=paired, wrist_gap_torso=round(gap, 4))


PHASES = (('prep', -.21, -.09), ('contact', -.09, .04), ('finish', .04, .161))


def swing_features(track, camera, side, detection):
    """Measure in court Y and Z. Keep body-height units for the existing hand voter."""
    direction = 1 if side == 'near' else -1
    frames = [_frame(t, p, camera, direction, detection) for t, p in track]
    frames = [f for f in frames if f]
    metric = any(f.metric for f in frames)
    frames = [f for f in frames if f.metric == metric]
    lengths = [f.torso for f in frames if f.torso and .15*f.height <= f.torso <= .65*f.height]
    torso = median(lengths) if len(lengths) >= 3 else None
    grip = grip_features(track)
    if grip['paired'] and torso:
        reach = [(f.wrists[9][0]+f.wrists[10][0])/2 for f in frames
                 if abs(f.time) <= .055 and f.lateral and 9 in f.wrists and 10 in f.wrists]
        if len(reach) >= 2:
            grip['paired_reach_torso'] = round(abs(median(reach))/torso, 4)
    results = {}
    for hand, index in WRISTS.items():
        sign = 1 if hand == 'right' else -1
        result = results[hand] = grip.copy()
        lateral, vertical = {}, {}
        balls = [f for f in frames if f.ball is not None]
        if balls:
            ball = sign * median(f.ball/f.height for f in balls)
            if .18 <= abs(ball) <= .9:
                result['ball'] = round(ball, 4)
                lateral['ball'] = round(sign*median(f.ball for f in balls), 4)
        for name, lo, hi in PHASES:
            samples = [f for f in frames if lo <= f.time < hi and index in f.wrists]
            xs = [f for f in samples if f.lateral]
            if len(xs) >= 2:
                result[name] = round(sign*median(f.wrists[index][0]/f.height for f in xs), 4)
                lateral[name] = round(sign*median(f.wrists[index][0] for f in xs), 4)
            if torso and len(samples) >= 2:
                vertical[name] = round(median(f.wrists[index][1] for f in samples)/torso, 4)
        if metric and lateral:
            result['lateral_m'] = lateral
        if len(vertical) == 3:
            result['vertical_torso'] = vertical
    return results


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


def swing_style(pose):
    """Qualitative fallback only. Wrist trajectory cannot measure ball RPM."""
    path = pose.get('vertical_torso')
    if not path:
        return None
    prep, contact, finish = (path[k] for k in ('prep', 'contact', 'finish'))
    a, b = contact-prep, finish-contact
    if min(a, b) >= .08 and a+b >= .55:
        return 'topspin'
    if max(a, b) <= -.08 and a+b <= -.55 and finish <= .1:
        return 'slice'
    if (max(path.values()) - min(path.values()) <= .16 and
            'prep' in pose and 'finish' in pose and abs(pose['finish']-pose['prep']) >= .25):
        return 'flat'
    return None
