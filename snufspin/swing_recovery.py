"""Find rising far-end departures in native video around ball-free swing peaks."""
from math import dist

import numpy as np

from .contact_windows import _scores, _slice
from .tracking import file_sha256


def proposals(times, swings, clock, players, slot, hits):
    for pid, values in swings.items():
        scores = _scores(values, times.shape)
        for i in np.flatnonzero(scores >= .30):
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


def measurements(video, clock, players, t, center, height, stop):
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
        boxes = [p['box_xyxy_px'] for side in ('near', 'far')
                 for p in players[i][side] if p['visible']]
        for dx, dy in spots(frames[0], frames[4], frames[8]):
            px, py = left+dx, top+dy
            if not any(l-3 <= px <= r+3 and a-3 <= py <= b+3 for l, a, r, b in boxes):
                yield i, clock[i]-t, px, py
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


def departure(points, center, height, wrists, audit):
    """Choose one path before examining every fourth frame for confirmation."""
    data = np.asarray(points, dtype=float).reshape(-1, 4)
    test = data[:, 0] % 4 == 0
    train, check = data[~test], data[test]
    if len(train) < 8:
        return None
    result = _fit(train[:, 0], train[:, 1], train[:, 2:], center, height)
    if result is None:
        return None
    coef, match = result
    arc = train[match]
    start, end = arc[0, 1], arc[-1, 1]
    errors = _error(coef, check[:, 1], check[:, 2:])
    held = _closest(check[:, 0], errors, (errors < .04*height)
                    & (check[:, 1] >= start) & (check[:, 1] <= end))
    travel = np.linalg.norm(np.ptp(arc[:, 2:], axis=0)) / height
    a, v, origin = coef
    reach = min((dist(origin, (x, y))/height for x, y, p in wrists if p >= .3), default=None)
    audit.update(fit_frames=len(arc), check_frames=len(held), span_s=end-start,
                 travel_heights=travel, wrist_heights=reach, rise_heights_s=-v[1]/height)
    if len(arc) < 8 or start > .15 or end-start < .30 or travel < 1:
        audit['reason'] = 'short_path'
    elif reach is None or reach > .65:
        audit['reason'] = 'outside_reach'
    elif v[1] > -height or a[1] <= 0:
        audit['reason'] = 'no_rising_arc'
    elif len(held) < 3 or np.ptp(check[held, 1]) < .12:
        audit['reason'] = 'no_confirmation'
    else:
        observed = np.vstack((arc, check[held]))
        return observed[np.argsort(observed[:, 0])]
    return None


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


def _insert(hits, windows, clock, observed, t, slot, key):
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
    if prev and hits[i-1]['time_s'] + prev['input']['duration_s'] >= start-1e-5:
        prev = _slice(prev, 0, start-hits[i-1]['time_s'], prev['id'])
        if prev is None:
            return None
        windows[i-1] = prev
    direction = 'incoming_to_near' if slot == 'far' else 'incoming_to_far'
    points = [dict(pixel=[x, y], time_s=clock[int(j)]-start) for j, _, x, y in observed]
    data = dict(camera=windows[0]['input']['camera'], detections=points, duration_s=points[-1]['time_s'])
    windows.insert(i, dict(id=key, input=data))
    hits.insert(i, dict(id=key, time_s=start, direction=direction, source='native_swing'))
    return start


def recover(events, shots, scores, swings, players, source, digest):
    """Run after contact refinement, before the selector and the fitter."""
    import cv2

    if file_sha256(source) != digest:
        raise ValueError('swing video mismatch')
    if not shots:
        return events, shots, []
    camera = shots[0]['input']['camera']
    slot = 'far' if camera['position_m'][0] < 0 else 'near'
    hits, windows, audit = list(events['hits']), list(shots), []
    jobs = proposals(scores.times, swings, scores.clock, players, slot, events['hits'])
    video = cv2.VideoCapture(str(source))
    try:
        size = (video.get(cv2.CAP_PROP_FRAME_WIDTH), video.get(cv2.CAP_PROP_FRAME_HEIGHT))
        if size != tuple(camera['image_size_px']) or video.get(cv2.CAP_PROP_FRAME_COUNT) != len(scores.clock):
            raise ValueError('swing video geometry or frame count mismatch')
        for t, prob, person in sorted(jobs, key=lambda job: -job[1]):
            info = dict(peak_s=t, score=prob, player=person['track_id'], reason='no_path')
            audit.append(info)
            if any(abs(t-h['time_s']) < .45 for h in hits):
                info['reason'] = 'window_conflict'
                continue
            l, top, r, bottom = person['box_xyxy_px']
            center, height = (round((l+r)/2), round((top+bottom)/2)), round(bottom-top)
            stop = min((h['time_s'] for h in hits if h['time_s'] > t), default=np.inf)
            points = measurements(video, scores.clock, players, t, center, height, stop)
            observed = departure(list(points), center, height, person['keypoints'][9:11], info)
            if observed is None:
                continue
            observed = _follow(video, scores.clock, observed, height, t, stop)
            info['observations'] = len(observed)
            key = f"{events['id']}-swing-{int(scores.clock.searchsorted(t))}"
            start = _insert(hits, windows, scores.clock, observed, t, slot, key)
            if start is None:
                info['reason'] = 'window_conflict'
            else:
                info.update(id=key, reason='recovered', time_s=start)
    finally:
        video.release()
    return dict(events, hits=hits), windows, audit
