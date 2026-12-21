"""Find rising far-end departures in native video around ball-free swing peaks."""
from math import dist

import numpy as np

from .contact_windows import _line, _scores, _slice, hitter
from .flight_evidence import limb_attachment
from .tracking import file_sha256


def proposals(times, swings, clock, players, slot, hits, *, allow_weak=False):
    for pid, values in swings.items():
        scores = _scores(values, times.shape)
        eligible = scores > 0 if allow_weak else scores >= .30
        for i in np.flatnonzero(eligible):
            t = float(times[i])
            a, b = times.searchsorted([t-.35, t+.35])
            if i != a + scores[a:b].argmax() or any(abs(t-h['time_s']) < .45 for h in hits):
                continue
            frame = players[np.argmin(abs(clock-t))]
            for person in frame[slot]:
                if person['visible'] and person['track_id'] == pid:
                    yield t, float(scores[i]), person


def spots(before, now, after):
    """Bright yellow-green maxima, isolated both in space and across time."""
    import cv2

    def signal(frame):
        b, g, r = cv2.split(frame.astype(np.float32))
        return .9*g + .4*r - .3*b

    a, b, c = map(signal, (before, now, after))
    center = cv2.GaussianBlur(b, (5, 5), 1)
    change = center - cv2.GaussianBlur(np.maximum(a, c), (5, 5), 1)
    contrast = center - cv2.GaussianBlur(b, (17, 17), 4)
    score = np.minimum(change, contrast)
    peaks = cv2.dilate(score, np.ones((7, 7), np.uint8))
    ys, xs = np.where((score > 12) & (score == peaks))
    for i in np.argsort(-score[ys, xs])[:24]:
        yield int(xs[i]), int(ys[i])


def measurements(video, clock, t, center, height, stop):
    import cv2

    x, y = center
    left, top = max(0, x-4*height), max(0, y-3*height)
    right, bottom = x+4*height, y+2*height
    start, end = clock.searchsorted([t+.02, min(t+.56, stop)])
    # The +/-4 reference frames belong to the same fold as the center.
    first, last = max(start-4, 0), min(end+4, len(clock))
    if first >= last or not video.set(cv2.CAP_PROP_POS_FRAMES, int(first)):
        raise ValueError('cannot seek to swing')
    frames = []
    for j in range(first, last):
        ok, frame = video.read()
        if not ok:
            raise ValueError(f'cannot read frame {j}')
        frames.append(frame[top:bottom, left:right].copy())
        if len(frames) < 9:
            continue
        i = j-4
        for dx, dy in spots(frames[0], frames[4], frames[8]):
            yield i, clock[i]-t, left+dx, top+dy
        frames.pop(0)


def _closest(idx, errors, mask):
    """One vote and at most one observation per source frame."""
    candidates = np.flatnonzero(mask)
    order = candidates[np.argsort(errors[candidates])]
    return np.sort(order[np.unique(idx[order], return_index=True)[1]])


def _fit(idx, times, xy, center, height):
    # Seed with short secants. Rank on distinct frames, then refine the
    # strongest lines into short quadratic arcs in image space.
    dt = times[:, None] - times
    i, j = np.where((dt > .12) & (dt < .29))
    velocity = (xy[i]-xy[j]) / dt[i, j, None]
    origin = xy[j] - velocity*times[j, None]
    speed = np.linalg.norm(velocity, axis=1)
    valid = np.flatnonzero((np.linalg.norm(origin-center, axis=1) < 1.7*height)
                           & (speed > 1.8*height) & (speed < 15*height))
    starts = np.flatnonzero(np.r_[True, np.diff(idx) != 0])
    candidates = []
    for batch in range(0, len(valid), 512):
        rows = valid[batch:batch+512]
        delta = times[None, :, None]*velocity[rows, None] + origin[rows, None] - xy
        error = (delta**2).sum(axis=2)
        near = error < (.045*height)**2
        votes = np.logical_or.reduceat(near, starts, axis=1).sum(axis=1)
        for k in np.argsort(-votes)[:8]:
            if votes[k] >= 5:
                candidates.append((votes[k], _closest(idx, error[k], near[k])))
    best = None
    for _, match in sorted(candidates, key=lambda r: -r[0])[:32]:
        for _ in range(3):
            if len(match) < 5:
                break
            coef = np.polyfit(times[match], xy[match], 2)
            error = _error(coef, times, xy)
            match = _closest(idx, error, error < .04*height)
        if len(match) >= 5 and (best is None or len(match) > len(best[1])):
            best = coef, match
    return best


def _error(coef, times, xy):
    a, v, origin = coef
    return np.linalg.norm((a*times[:, None] + v)*times[:, None] + origin - xy, axis=1)


def _inside(points, players):
    return np.array([
        any(l-3 <= x <= r+3 and a-3 <= y <= b+3
            for side in ('near', 'far') for p in players[int(i)][side] if p['visible']
            for l, a, r, b in [p['box_xyxy_px']])
        for i, _, x, y in points
    ], dtype=bool)


def _candidate(train, center, height, wrists, audit):
    if len(train) < 8:
        return None
    result = _fit(train[:, 0], train[:, 1], train[:, 2:], center, height)
    if result is None:
        return None
    coef, match = result
    arc = train[match]
    start, end = arc[0, 1], arc[-1, 1]
    travel = np.linalg.norm(np.ptp(arc[:, 2:], axis=0)) / height
    a, v, origin = coef
    reach = min((dist(origin, (x, y))/height for x, y, p in wrists if p >= .3), default=None)
    audit.update(fit_frames=len(arc), span_s=end-start, travel_heights=travel,
                 wrist_heights=reach, rise_heights_s=-v[1]/height)
    if len(arc) < 8 or start > .15 or end-start < .30 or travel < 1:
        audit['reason'] = 'short_path'
    elif reach is None or reach > .65:
        audit['reason'] = 'outside_reach'
    elif v[1] > -height or a[1] <= 0:
        audit['reason'] = 'no_rising_arc'
    else:
        return coef, arc
    return None


def departure(points, center, height, wrists, audit, players=None):
    """Prefer a free flight. Allow a crossing before consulting the reserved frames."""
    data = np.asarray(points, dtype=float).reshape(-1, 4)
    test = data[:, 0] % 4 == 0
    train, check = data[~test], data[test]
    inside = _inside(train, players) if players else np.zeros(len(train), dtype=bool)
    result = _candidate(train[~inside], center, height, wrists, audit)
    crossing = result is None and inside.any()
    if crossing:
        result = _candidate(train, center, height, wrists, audit)
    if result is None:
        return None
    coef, arc = result
    if players:
        # A hand or shoe can trace a smooth arc. Test its offset from the
        # same joint over time, including the earliest part of the flight.
        poses = [(dt, players[int(j)]) for j, dt, _, _ in arc]
        obs = [dict(time_s=dt, pixel=[x, y]) for _, dt, x, y in arc]
        attached = limb_attachment(obs, poses, start=0.)
        audit['attached'] = attached
        if attached >= .5:
            audit['reason'] = 'limb_motion'
            return None
        if crossing:
            outside = arc[~_inside(arc, players)]
            audit['inside_fit_frames'] = len(arc)-len(outside)
            if (len(outside) < 4 or np.ptp(outside[:, 1]) < .075
                    or np.diff(arc[:, 1]).max() > .12):
                audit['reason'] = 'no_separation'
                return None
        else:
            check = check[~_inside(check, players)]
    errors = _error(coef, check[:, 1], check[:, 2:])
    held = _closest(check[:, 0], errors, (errors < .04*height)
                    & (check[:, 1] >= arc[0, 1]) & (check[:, 1] <= arc[-1, 1]))
    audit['check_frames'] = len(held)
    if (len(held) < 3 or np.ptp(check[held, 1]) < .12
            or (crossing and _inside(check[held], players).all())):
        audit['reason'] = 'no_confirmation'
        return None
    observed = np.vstack((arc, check[held]))
    return observed[np.argsort(observed[:, 0])]


def _follow(video, clock, observed, height, t, stop):
    """Extend a confirmed arc using local measurements only, allowing one rebound."""
    import cv2

    first = int(observed[-1, 0])+1
    end = min(len(clock)-4, clock.searchsorted(min(stop-1e-5, t+2.2)))
    if first >= end:
        return observed
    if not video.set(cv2.CAP_PROP_POS_FRAMES, first-4):
        raise ValueError('cannot seek to departure')
    points = observed.tolist()
    frames = []
    turn = 0
    radius = max(24, round(height*.55))
    for j in range(first-4, end+4):
        ok, frame = video.read()
        if not ok:
            raise ValueError(f'cannot read frame {j}')
        frames.append(frame)
        if len(frames) < 9:
            continue
        i = j-4
        recent = np.array(points[max(turn, len(points)-12):])
        dt = recent[:, 1] - (clock[i]-t)
        if -dt[-1] > .14:
            break
        fit = np.polyfit(dt, recent[:, 2:], 2 if np.ptp(dt) > .17 else 1)
        velocity, predicted = fit[-2:]
        x, y = np.rint(predicted).astype(int)
        l, top = max(0, x-radius), max(0, y-radius)
        if l >= frame.shape[1] or top >= frame.shape[0] or x+radius <= 0 or y+radius <= 0:
            break
        peaks = spots(*(frames[k][top:y+radius, l:x+radius] for k in (0, 4, 8)))
        pixels = [(l+px, top+py) for px, py in peaks]
        frames.pop(0)
        if not pixels:
            continue
        gate = max(.09*height, .45*np.linalg.norm(velocity)*abs(dt[-1]))
        xy = min(pixels, key=lambda p: dist(p, predicted))
        if dist(xy, predicted) > gate:
            # Only restart the local velocity fit at a descending-to-rising
            # turn. The physics fitter still has to confirm any bounce.
            if turn or velocity[1] < height or -dt[-1] > .05:
                continue
            reflected = recent[-1, 2:] - dt[-1]*velocity*[.8, -.6]
            xy = min(pixels, key=lambda p: dist(p, reflected))
            if xy[1] >= recent[-1, 3] or dist(xy, reflected) > gate:
                continue
            turn = len(points)-1
        points.append([i, clock[i]-t, *xy])
    if turn and len(points)-turn < 4:
        points = points[:turn+1]
    return np.array(points)


def _insert(hits, windows, clock, observed, t, slot, key, *, retry=False, camera=None, gap_end=None):
    # Swing onset can precede contact. Allow 50 ms of lag, snap to the source
    # clock and stop before the first separated ball.
    first = int(observed[0, 0])
    start = float(min(clock[first-1], clock[np.argmin(abs(clock-(t+.05)))]))
    if any(abs(start-h['time_s']) < .45 or h['id'] == key for h in hits):
        return None
    i = sum(h['time_s'] < start for h in hits)
    if i < len(hits) and clock[int(observed[-1, 0])] >= hits[i]['time_s']-1e-5:
        return None
    prev = windows[i-1] if i else None
    stop = min(start, gap_end) if gap_end is not None else start
    if prev and hits[i-1]['time_s'] + prev['input']['duration_s'] >= stop-1e-5:
        if retry:  # A retry may fill a gap but must not clip an accepted flight.
            return None
        prev = _slice(prev, 0, stop-hits[i-1]['time_s'], prev['id'])
        if prev is None:
            return None
        windows[i-1] = prev
        if gap_end is not None:
            hits[i-1] = dict(hits[i-1], trimmed_for_return=key)
    direction = 'incoming_to_near' if slot == 'far' else 'incoming_to_far'
    points = [dict(pixel=[x, y], time_s=clock[int(j)]-start) for j, _, x, y in observed]
    data = dict(camera=camera or windows[0]['input']['camera'], detections=points, duration_s=points[-1]['time_s'])
    windows.insert(i, dict(id=key, input=data))
    hits.insert(i, dict(id=key, time_s=start, direction=direction, source='native_swing'))
    return start


def _arrival(t, hits, selected, slot, scores, person):
    """For weak swings, require a measured approach to this wrist from the other end."""
    previous = next((h for h in reversed(hits) if h['time_s'] < t), None)
    if not previous or previous['direction'] != 'incoming_to_' + slot:
        return None
    points = selected[previous['id']]['input']['detections']
    if not points:
        return None
    end = previous['time_s'] + points[-1]['time_s']
    if abs(t-end) > .15 or scores.peak(end-.10, end+.10)[1] < .5:
        return None
    tail = [p for p in points if points[-1]['time_s']-p['time_s'] <= .20]
    xy = np.array([p['pixel'] for p in tail])
    times = np.array([p['time_s']-tail[-1]['time_s'] for p in tail])
    if len(times) < 4 or -times[0] < .08:
        return None
    velocity, origin, error = _line(times, xy)
    _, top, _, bottom = person['box_xyxy_px']
    height = bottom-top
    if error > .06*height or np.linalg.norm(velocity) < 2*height:
        return None
    if not any(q >= .4 and dist(origin, [x, y]) <= .6*height
               for x, y, q in person['keypoints'][9:11]):
        return None
    if end+1e-5 >= scores.clock[-1]:
        return None
    return end, velocity, origin


def _turn(arrival, observed, t, height):
    """Require a close lateral reversal between the last arrival and first departure."""
    end, incoming, origin = arrival
    head = observed[observed[:, 1] <= observed[0, 1]+.15]
    if len(head) < 4 or np.ptp(head[:, 1]) < .07:
        return False
    outgoing, start, error = _line(head[:, 1]+(t-end), head[:, 2:])
    if incoming[0]*outgoing[0] >= 0 or error > .06*height:
        return False
    dv = incoming-outgoing
    dt = float((start-origin) @ dv / (dv @ dv))
    return (-.02 <= dt <= t-end+head[0, 1]+.02
            and dist(origin+dv*dt, start) < .12*height)


def _gap_return(t, person, hits, shots, slot, scores):
    """Return the first post-gap time. The track may briefly follow another ball."""
    if scores.peak(t-.10, t+.10)[1] < .5:
        return None
    i = sum(h['time_s'] < t for h in hits) - 1
    if i < 0 or hits[i]['direction'] != 'incoming_to_' + slot:
        return None
    data = shots[i]['input']
    _, side = hitter(hits[i], data['camera'])
    start = hits[i]['time_s']
    if (scores.swing_peak(start, side) or 0) < .5:
        return None
    points, dt = data['detections'], t-start
    end = next((b['time_s'] for a, b in zip(points, points[1:])
                if b['time_s']-a['time_s'] >= .45 and abs(b['time_s']-dt) < .10), None)
    if end is None:
        return None
    _, top, _, bottom = person['box_xyxy_px']
    # Two measurements at the same wrist only authorize a native search.
    # The rising arc and its reserved frames still have to pass independently.
    for x, y, q in person['keypoints'][9:11]:
        if q >= .4 and sum(0 <= p['time_s']-dt < .15 and dist(p['pixel'], (x, y)) <= .65*(bottom-top)
                           for p in points) >= 2:
            return start + end
    return None


def recover(events, shots, scores, swings, players, source, digest, *, rejected=(), selected=None,
            gap_returns=False):
    """Run once before selection, then only inside newly unblocked gaps."""
    import cv2

    if file_sha256(source) != digest:
        raise ValueError('swing video mismatch')
    if not shots:
        return events, shots, []
    camera = shots[0]['input']['camera']
    slot = 'far' if camera['position_m'][0] < 0 else 'near'
    retry = bool(rejected)
    removed = {h['id'] for h in rejected}
    anchors = [h for h in events['hits'] if h['id'] not in removed]
    windows = [s for s in shots if s['id'] not in removed]
    hits, audit = list(anchors), []
    jobs = proposals(scores.times, swings, scores.clock, players, slot, anchors, allow_weak=retry or gap_returns)
    video = cv2.VideoCapture(str(source))
    try:
        size = (video.get(cv2.CAP_PROP_FRAME_WIDTH), video.get(cv2.CAP_PROP_FRAME_HEIGHT))
        if size != tuple(camera['image_size_px']) or video.get(cv2.CAP_PROP_FRAME_COUNT) != len(scores.clock):
            raise ValueError('swing video geometry or frame count mismatch')
        for t, prob, person in sorted(jobs, key=lambda job: -job[1]):
            info = dict(peak_s=t, score=prob, player=person['track_id'], reason='no_path')
            arrival = gap_end = None
            if retry:
                blocked = [h['id'] for h in rejected if abs(h['time_s']-t) < .45]
                if not blocked:
                    continue
                info['unblocked_by'] = blocked
                if prob < .30:
                    arrival = _arrival(t, anchors, selected, slot, scores, person)
                    if arrival is None:
                        continue
                    # Start looking immediately after the incoming track ends.
                    t = float(scores.clock[scores.clock.searchsorted(arrival[0]+1e-5)])
                    info['arrival_s'] = arrival[0]
            elif prob < .30:
                gap_end = _gap_return(t, person, hits, windows, slot, scores)
                if gap_end is None:
                    continue
                info['gap_end_s'] = gap_end
            audit.append(info)
            if any(abs(t-h['time_s']) < .45 for h in hits):
                info['reason'] = 'window_conflict'
                continue
            l, top, r, bottom = person['box_xyxy_px']
            center, height = (round((l+r)/2), round((top+bottom)/2)), round(bottom-top)
            stop = min((h['time_s'] for h in hits if h['time_s'] > t), default=np.inf)
            points = measurements(video, scores.clock, t, center, height, stop)
            observed = departure(list(points), center, height, person['keypoints'][9:11], info, players)
            if observed is None:
                continue
            if arrival is not None and not _turn(arrival, observed, t, height):
                info['reason'] = 'no_reversal'
                continue
            observed = _follow(video, scores.clock, observed, height, t, stop)
            info['observations'] = len(observed)
            key = f"{events['id']}-swing-{int(scores.clock.searchsorted(t))}"
            if key in removed:
                info['reason'] = 'already_rejected'
                continue
            start = _insert(hits, windows, scores.clock, observed, t, slot, key, retry=retry,
                            camera=camera, gap_end=gap_end)
            if start is None:
                info['reason'] = 'window_conflict'
            else:
                info.update(id=key, reason='recovered', time_s=start)
    finally:
        video.release()
    return dict(events, hits=hits), windows, audit
