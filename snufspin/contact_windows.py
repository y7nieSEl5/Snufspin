"""Refine sparse hit windows before trajectory selection and 3D reconstruction."""
from math import dist

import numpy as np


def hitter(hit, camera):
    """Return the world player slot and camera-relative swing index."""
    positive = {'incoming_to_far': True, 'incoming_to_near': False}[hit['direction']]
    return ('near' if positive else 'far'), int(positive != (camera['position_m'][0] < 0))


def _clock(values):
    times = np.asarray(values, dtype=float)
    if times.ndim != 1 or not len(times) or not np.isfinite(times).all() or np.any(np.diff(times) <= 0):
        raise ValueError('expected increasing timestamps')
    return times


def _scores(values, shape):
    scores = np.asarray(values, dtype=float)
    if scores.shape != shape or not np.isfinite(scores).all() or np.any((scores < 0) | (scores > 1)):
        raise ValueError('invalid contact scores')
    return scores


class ContactScores:
    """Ball hit probabilities on the source clock and optional 30 Hz swing scores."""

    def __init__(self, signals, video, times, clip_id):
        if signals['video_sha256'] != video or signals['id'] != clip_id:
            raise ValueError('contact recording mismatch')
        frames = signals['frames']
        self.clock = _clock(times)
        if (frames['id'] != clip_id or frames['classes'][0] != 'hit'
                or len(frames['frame_times_s']) != len(times)
                or not np.allclose(frames['frame_times_s'], times, atol=1e-5, rtol=0)):
            raise ValueError('contact frame clock or class mismatch')
        self.ball = _scores([v[0] for v in frames['probabilities']], self.clock.shape)
        self.times = _clock(signals['times_s'])
        if abs(self.times[0]-self.clock[0]) > .05 or abs(self.times[-1]-self.clock[-1]) > .05:
            raise ValueError('swing scores do not cover the recording')
        # Same tracked player, with the ball visible and masked. The weaker
        # pass must agree. Side order is camera-relative near, far.
        self.motion = _scores(signals['motion'], (len(self.times), 2, 2)).min(axis=2)

    def peak(self, start, stop):
        a, b = self.clock.searchsorted([start, stop])
        if a >= b:
            return start, 0.
        i = a + self.ball[a:b].argmax()
        return float(self.clock[i]), float(self.ball[i])

    def swing_peak(self, t, side):
        local = self.motion[abs(self.times-t) < .15, side]
        return float(local.max()) if local.size else None

    def adjust(self, t, side):
        swing = self.motion[:, side]
        a, b = self.times.searchsorted([t-.45, t+.45])
        if a >= b or np.interp(t, self.times, swing) >= .5:
            return None
        i = a + swing[a:b].argmax()
        u = self.times[i]
        if swing[i] < .75 or abs(t-u) < .10:
            return None
        # A nearby swing can lag the ball. Protect calls already centered
        # on a frame peak, or inside the core of a strong one.
        center, strength = self.peak(t-.1, t+.1)
        if abs(t-u) < .15 and (abs(center-t) < .01 or strength >= .7):
            return None
        ball_time, score = self.peak(u-.10, u+.10)
        if score < .4:
            return None
        # Center on the swing with a small correction towards the ball peak.
        candidate = .75*u + .25*ball_time
        new = float(self.clock[np.argmin(abs(self.clock-candidate))])
        return dict(time_s=new, motion=float(swing[i]), ball=score, reason='retime')

    def departures(self, start, samples, side, slot, players):
        """Look inside a decoded flight for a second launch after a tracking gap."""
        if not players:
            return
        times = np.array([start + v['time_s'] for v in samples])
        for j in np.flatnonzero(np.diff(times) > .15) + 1:
            first = times[j]
            if first - start < .45:
                continue
            t, score = self.peak(max(first-.22, times[j-1]), first+.025)
            if score < .5 or t > first + 1e-5:
                continue
            # A long gap can hide the swing. For shorter gaps demand
            # independent arm motion before splitting a continuous shot.
            swing = self.motion[abs(self.times-t) <= .1, side].max(initial=0.)
            if first - times[j-1] < .45 and swing < .35:
                continue
            # Require dense observations on the new flight, relative to fps.
            stop = times.searchsorted(first+.30)
            count = np.count_nonzero((self.clock >= first-1e-5) & (self.clock < first+.30))
            if count < 4 or stop-j < .7*count or times[stop-1]-first < .20:
                continue
            frame = players[np.argmin(abs(self.clock-t))]
            for person in frame[slot]:
                if not person['visible']:
                    continue
                l, top, r, bottom = person['box_xyxy_px']
                center = ((l+r)/2, (top+bottom)/2)
                if dist(samples[j]['pixel'], center) <= bottom-top:
                    yield dict(time_s=t, motion=float(swing), ball=score, reason='restart')
                    break


def _line(t, pixels):
    """Local velocity and position at t=0 with mean image-space residual."""
    v, center = np.polyfit(t, pixels, 1)
    error = np.linalg.norm(center + t[:, None]*v - pixels, axis=1).mean()
    return v, center, error


def _reversal(start, data, scores, players, slot):
    """Look for a lateral reversal above the player's shoulders inside a flight.

    The incoming and outgoing tracklets must independently approach the
    same position. Exclude ascending departures that could be a bounce.
    """
    if not players:
        return None
    points = data['detections']
    times = np.array([start + d['time_s'] for d in points])
    pixels = np.array([d['pixel'] for d in points])
    scale = data['camera']['image_size_px'][0] / 1920
    best, residual = None, float('inf')
    for j in range(4, len(times)-3):
        left, right = times[j-1:j+1]
        if right-left > .15 or left-start < .45:
            continue
        before = slice(times.searchsorted(left-.15), j)
        after = slice(j, times.searchsorted(right+.15, side='right'))
        if any(len(times[ix]) < 4 or np.ptp(times[ix]) < .075 for ix in (before, after)):
            continue
        u = (left+right)/2
        _, score = scores.peak(u-.1, u+.1)
        if score < .4:
            continue
        va, a, ea = _line(times[before]-u, pixels[before])
        vb, b, eb = _line(times[after]-u, pixels[after])
        if max(ea, eb) > 5*scale or min(va[1], vb[1]) <= 0 or va[0]*vb[0] >= 0:
            continue
        if min(abs(va[0]), abs(vb[0])) < 100*scale:
            continue
        # Closest approach must fall between observations, allowing one
        # source frame of uncertainty when the contact itself is visible.
        dv = va-vb
        dt = float((b-a) @ dv / (dv @ dv))
        if not left-.02 <= u+dt <= right+.02:
            continue
        mismatch = dist(a + va*dt, b + vb*dt)
        if mismatch > 15*scale or mismatch + ea + eb >= residual:
            continue
        index = np.argmin(abs(scores.clock-(u+dt)))
        xy = (a+b+(va+vb)*dt)/2
        for player in players[index][slot]:
            if not player['visible']:
                continue
            l, top, r, bottom = player['box_xyxy_px']
            height = bottom-top
            if xy[1] <= top + .25*height and dist(xy, ((l+r)/2, top)) <= height:
                residual = mismatch + ea + eb
                best = dict(time_s=float(scores.clock[index]), ball=score,
                            join_error_px=float(mismatch), reason='reversal')
    return best


def raw_window(data):
    return not any(data.get(k) for k in ('pre_contact', 'score_frames', 'bounce', 'outgoing_detections'))


def _slice(row, start, stop, key):
    """Clip a sparse shot without moving a single source observation in time."""
    data = row['input']
    if not raw_window(data):
        raise ValueError('retiming requires raw tagger inputs before bounce fitting')
    points = [dict(obs, time_s=max(0., obs['time_s'] - start)) for obs in data['detections']
              if start-1e-5 <= obs['time_s'] < stop-1e-5]
    if len(points) < 2 or points[-1]['time_s'] <= points[0]['time_s']:
        return None
    return dict(row, id=key, input=dict(data, duration_s=points[-1]['time_s'], detections=points))


def refine(events, shots, scores, players, *, retime=True, restart=True, reversal=True):
    """Use the original disjoint windows as anchors. Never chain proposed edits."""
    hits = events['hits']
    starts = [h['time_s'] for h in hits]
    if len({h['id'] for h in hits}) != len(hits):
        raise ValueError('duplicate contact ID')
    if len(hits) != len(shots) or any(a >= b for a, b in zip(starts, starts[1:])):
        raise ValueError('expected aligned, ordered shot windows')
    proposals = []
    for i, (hit, row) in enumerate(zip(hits, shots)):
        if hit['id'] != row['id']:
            raise ValueError('shot and event id mismatch')
        data, t = row['input'], starts[i]
        if i+1 < len(starts) and t+data['duration_s'] > starts[i+1]+1e-5:
            raise ValueError('overlapping shot windows')
        slot, side = hitter(hit, data['camera'])
        if retime and (edit := scores.adjust(t, side)):
            proposals.append((i, edit))
        if restart:
            for edit in scores.departures(t, data['detections'], side, slot, players):
                proposals.append((i, edit))
        if reversal and (edit := _reversal(t, data, scores, players, slot)):
            proposals.append((i, edit))

    # Rebuild from immutable source measurements each time. An edit can
    # clip the preceding flight, so validate both sides before accepting.
    changes = []
    parts = [(i, h) for i, h in enumerate(hits)]
    windows = shots
    for i, edit in proposals:
        t = edit['time_s']
        split = edit['reason'] != 'retime'
        source = hits[i]
        key = source['id'] + '-' + edit['reason'] if split else source['id']
        preserved = [(j, h) for j, h in parts if split or h['id'] != key]
        if any(abs(t-h['time_s']) < .45 or key == h['id'] for _, h in preserved):
            continue
        hit = dict(id=key, direction=source['direction'], time_s=t) if split else dict(source, time_s=t)
        candidate = sorted(preserved + [(i, hit)], key=lambda item: item[1]['time_s'])
        if any(a[0] > b[0] for a, b in zip(candidate, candidate[1:])):
            continue
        clipped = []
        for n, (j, part) in enumerate(candidate):
            start = part['time_s']
            stop = candidate[n+1][1]['time_s'] if n+1 < len(candidate) else float('inf')
            row = shots[j]
            if start == starts[j] and start + row['input']['duration_s'] < stop-1e-5:
                clipped.append(row)
            else:
                clipped.append(_slice(row, start-starts[j], stop-starts[j], part['id']))
        if any(row is None for row in clipped):
            continue
        parts, windows = candidate, clipped
        changes.append(dict(edit, id=key, source=source['id'], previous_s=None if split else starts[i]))
    return dict(events, hits=[h for _, h in parts]), windows, changes
