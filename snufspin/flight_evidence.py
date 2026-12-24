"""Evidence that a fitted ball belongs to this court and these players.

Court sides are fixed in world coordinates. All times are relative to the hit.
Missing pose tracks are unknown, never evidence that a player stood still.
"""
from bisect import bisect_left, bisect_right
from collections import defaultdict
from math import dist

import numpy as np

from .court import DOUBLES_WIDTH, LENGTH


def player_window(times, frames, start, duration):
    if not frames:
        return []
    a = bisect_left(times, start - .25)
    b = bisect_right(times, start + duration + .2)
    return [(times[i] - start, frames[i]) for i in range(a, b)]


def _swing(track):
    """Arm movement relative to torso, in body heights per second."""
    rates = []
    j = 0
    for t, p in track:
        while track[j][0] < t - .115:
            j += 1
        s, q = track[j]
        if t-s < .065 or not p.get('keypoints') or not q.get('keypoints'):
            continue
        h = p['box_xyxy_px'][3] - p['box_xyxy_px'][1]
        if h < 25:
            continue
        a, b = np.asarray(p['keypoints']), np.asarray(q['keypoints'])
        visible = np.minimum(a[:, 2], b[:, 2]) >= .4
        torso = [i for i in (5, 6, 11, 12) if visible[i]]
        arm = [i for i in (7, 8, 9, 10) if visible[i]]
        if len(torso) < 2 or not arm:
            continue
        velocity = (a[:, :2] - b[:, :2]) / (h * (t-s))
        relative = velocity[arm] - np.median(velocity[torso], axis=0)
        rates.append(np.linalg.norm(relative, axis=1).max())
    return float(np.percentile(rates, 85)) if len(rates) >= 3 else None


def _players(poses, side, start, end):
    tracks = defaultdict(list)
    for t, frame in poses:
        if start <= t <= end:
            for p in frame[side]:
                if p['visible']:
                    tracks[p['track_id']].append((t, p))
    return list(tracks.values())


def limb_attachment(detections, poses, *, start=.12):
    """Look for a persistent small offset from the same hand or foot."""
    if not poses:
        return 0.
    times = [t for t, _ in poses]
    offsets = defaultdict(list)
    count = 0
    for d in detections:
        t = d['time_s']
        if t < start:
            continue
        i = bisect_left(times, t-.009)
        if i == len(times) or abs(times[i]-t) > .009:
            continue
        count += 1
        frame = poses[i][1]
        for p in frame['near'] + frame['far']:
            if not p['visible'] or not p.get('keypoints'):
                continue
            box = p['box_xyxy_px']
            h = max(25, box[3] - box[1])
            for j in (9, 10, 15, 16):
                x, y, conf = p['keypoints'][j]
                if conf >= .4 and dist(d['pixel'], (x, y)) < .18*h:
                    offsets[p['track_id'], j].append((np.array(d['pixel']) - (x, y)) / h)
    best = 0
    for values in offsets.values():
        if len(values) >= 5:
            residual = np.linalg.norm(values - np.median(values, axis=0), axis=1)
            best = max(best, int((residual < .065).sum()))
    return best / max(1, count)


def interaction(poses, detections, samples, positive):
    hitter, receiver = ('near', 'far') if positive else ('far', 'near')
    swing = [_swing(track) for track in _players(poses, hitter, -.23, .23)]
    # A receiver can move into the flight corridor, or prepare a return.
    # Use one player at a time so a doubles partner cannot supply half a move.
    end = samples[-1]['time_s']
    arrival = samples[-1]['position_m'][1]
    preparation, closing = [], []
    for track in _players(poses, receiver, max(.05, end-1.1), end+.18):
        preparation.append(_swing([(t, p) for t, p in track if t >= end-.38]))
        distances = [(t, abs(p['y_m']-arrival)) for t, p in track if p.get('y_m') is not None]
        if len(distances) >= 6 and distances[-1][0] - distances[0][0] >= .35:
            closing.append(float(np.median([v for _, v in distances[:3]]) -
                                 np.median([v for _, v in distances[-3:]])))

    def best(values):
        return max((v for v in values if v is not None), default=None)

    return dict(hitter=hitter, swing=best(swing), preparation=best(preparation), closing_m=best(closing),
                attached=limb_attachment(detections, poses))


def evidence(fit, detections, votes, poses, target=None):
    samples = fit['samples']
    points = np.asarray([s['position_m'] for s in samples])
    x, y, height = points.T
    progress = float(x[-1] - x[0])
    outside = (y < -2) | (y > DOUBLES_WIDTH+2)
    crossing = bool(min(x) < LENGTH/2 < max(x))
    positive = target == 'far' if target else progress > 0
    return dict(progress_m=abs(progress), crossing=crossing, peak_m=float(max(height)),
                outside=float(outside.mean()), duration=samples[-1]['time_s']-samples[0]['time_s'],
                votes=votes, **interaction(poses, detections, samples, positive))


def explanation(metrics, bad_launch, bounced, window_s):
    """Return a competing explanation only with sustained contradictory evidence.

    Votes measure predictability, which a second ball can also have. A failed
    launch check alone cannot disprove a bounce or a truncated return.
    """
    swing, preparation, closing = (metrics[k] for k in ('swing', 'preparation', 'closing_m'))
    quiet = swing is not None and swing < 1.25
    passive = preparation is not None and preparation < 1.25 and closing is not None and closing < .4
    if metrics['duration'] >= .18 and metrics['peak_m'] < .35:
        return 'ground_motion'
    if metrics['attached'] >= .65 and not metrics['crossing']:
        return 'limb_motion'
    if metrics['outside'] >= .8 or (metrics['outside'] >= .4 and quiet and passive):
        return 'outside_court'
    # A clipped window can end before the second validation frame or
    # before a return develops. Do not infer inactivity from that gap.
    if window_s >= .25 and bad_launch and not bounced:
        if metrics['progress_m'] < 1. or (metrics['votes'] < 2 and not metrics['crossing']):
            return 'unsupported_fragment'
        if quiet and (passive or metrics['votes'] < 2):
            return 'no_player_support'
    return None


def contact_activity(poses):
    """Require clear observations of both sides before inferring inactivity."""
    result = {}
    for side in ('near', 'far'):
        rates = []
        for track in _players(poses, side, -.23, .23):
            if len(track) < 3:
                continue
            wrist = [t for t, p in track if p.get('keypoints')
                     and max(p['keypoints'][j][2] for j in (9, 10)) >= .4]
            rate = _swing(track)
            if rate is None or len(wrist) < 5 or wrist[-1] - wrist[0] < .2:
                # A visible partner with an obscured arm may be the hitter.
                rates = []
                break
            rates.append(rate)
        result[side] = max(rates, default=None)
    return result


def rejection_reason(details, activity, window_s):
    """Require stronger evidence to remove a hit than to withhold its speed."""
    if window_s < .25 or any(m['competing'] is None for m in details.values()):
        return None
    original = details.get('original', {})
    reason = original.get('competing')
    if reason in {'outside_court', 'ground_motion', 'limb_motion', 'no_player_support'}:
        swing = activity[original['hitter']]
        if swing is not None and swing < 1.25:
            return reason
    if all(v is not None and v < .9 for v in (activity['near'], activity['far'])):
        return 'inactive_players'
    return None
