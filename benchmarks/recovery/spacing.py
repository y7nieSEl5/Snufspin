"""Offline pilot experiment for rescuing missing ball measurements before hit decoding."""

import argparse
from collections import deque
from contextlib import closing
import json
import math
from pathlib import Path

import numpy as np

from snufspin.select_shots import read_crops
from snufspin.swing_recovery import spots
from snufspin.tracking import read_ball_track
from snufspin.video import decode_bgr_frames, probe_video
from snufspin.wasb import spaced_candidates


def gap_frames(clock, measured):
    """Bound extra work to the first 700 ms of multi-frame interior holes."""
    ids = sorted(measured)
    return {i for a, b in zip(ids, ids[1:]) if b-a >= 3
            for i in range(a+1, b) if clock[i]-clock[a] < .70}


def single(points):
    """Discard competing locations instead of averaging across balls."""
    if points and all(math.dist(a, b) <= 12 for a in points for b in points):
        return tuple(np.median(points, axis=0))
    return None


def forecast(clock, history, i):
    """Fit five actual observations. Refuse jumps, static spots and stale seeds."""
    if len(history) < 5 or i-history[-1][0] > 2:
        return None
    ids, points = zip(*history)
    times = np.array([clock[j]-clock[i] for j in ids])
    velocity, prediction = np.polyfit(times, points, 1)
    residuals = np.linalg.norm(points - (prediction + times[:, None]*velocity), axis=1)
    if residuals.max() <= 6 and np.linalg.norm(velocity) >= 60:
        return prediction
    return None


def follow(video, targets, crops, measured=None):
    """Continue a crop run only with measured peaks, independent of WASB retries."""
    clock = video.timestamps_s
    frames = deque(maxlen=9)
    history = deque(maxlen=5)
    seed = -math.inf
    extra = {}
    with closing(decode_bgr_frames(video)) as stream:
        for j, pixels in enumerate(stream):
            frames.append(np.frombuffer(pixels, np.uint8).reshape(video.height, video.width, 3))
            if len(frames) < 9:
                continue
            i = j-4
            center = forecast(clock, history, i)
            if center is not None and clock[i]-seed > .30:
                center = None
            # Probe a second hypothesis across abrupt switches, without
            # modifying the track that supplied the original observation.
            conflict = (measured is not None and center is not None and
                        all(math.dist(center, q) > 100 for q in crops[i]) and
                        (i not in measured or math.dist(center, measured[i]) > 100))
            if not conflict and (i not in targets or crops[i]):
                p = single(crops[i]) if i in targets else None
                if p is None:
                    history.clear()
                else:
                    if history and i-history[-1][0] > 1:
                        history.clear()
                    history.append((i, p))
                    seed = clock[i]
                continue
            if center is None:
                history.clear()
                continue
            x, y = map(round, center)
            if not (0 <= x < video.width and 0 <= y < video.height):
                history.clear()
                continue
            left, top = max(x-36, 0), max(y-36, 0)
            patches = [frames[k][top:y+36, left:x+36] for k in (0, 4, 8)]
            for u, v in spots(*patches):
                p = (left+u, top+v)
                if math.dist(p, center) <= 15:
                    history.append((i, p))
                    extra[i] = p
                    break
    return extra


def agreement(groups):
    """At most one vote per source. Repeated windows at one spacing share a vote."""
    matches = []
    for group in groups:
        for p in group:
            votes = [single([q for q in other if math.dist(p, q) <= 12]) for other in groups]
            votes = [q for q in votes if q is not None]
            if len(votes) >= 2:
                matches.append((len(votes), p))
    if matches:
        best = max(n for n, _ in matches)
        return single([p for n, p in matches if n == best])
    return None


def moving(points):
    """Require local motion over a run of at least three consecutive frames."""
    result = {}
    for i in sorted(points):
        if i-1 in points and i+1 in points:
            a, b, c = [np.array(points[j]) for j in range(i-1, i+2)]
            if 2 <= np.linalg.norm(c-a) <= 100 and np.linalg.norm(a-2*b+c) <= 12:
                result.update((j, points[j]) for j in range(i-1, i+2))
    return result


def groups_for(frame):
    short = [frame[s] for s in (2, 4)]
    return short if agreement(short) is not None else short + [frame[7]]


def variants(targets, crops, extra, retries):
    """Compare identical missing-frame sets with and without corroboration."""
    crop = {i: p for i in targets if (p := single(crops[i])) is not None}
    extended = crop | extra
    spaced, corroborated = {}, {}
    for i in sorted(targets):
        groups = groups_for(retries[i])
        xy = agreement(groups)
        if xy is not None:
            spaced[i] = xy
        if i in extended:
            p = extended[i]
            if any(math.dist(p, q) <= 12 for group in groups for q in group):
                corroborated[i] = p
    return dict(crop=moving(crop), extended=moving(extended), spaced=moving(spaced),
                corroborated=moving(corroborated), combined=moving(spaced | extended))


def continued_runs(crops, targets, extension):
    """Require a five-frame seed and at least three additional observations."""
    for first in sorted(extension):
        if first-1 in extension:
            continue
        stop = first
        while stop in extension:
            stop += 1
        if stop-first < 3:
            continue
        # Limit the prefix to the immediately preceding coherent seed.
        start = first
        while start-1 in targets and (p := single(crops[start-1])) is not None:
            q = extension[first] if start == first else single(crops[start])
            if math.dist(p, q) > 50:
                break
            start -= 1
        if first-start < 5:
            continue
        run = {j: single(crops[j]) for j in range(start, first)}
        run.update((j, extension[j]) for j in range(first, stop))
        yield run


def supported_runs(runs, targets, retries):
    """Require corroboration on two distinct frames of the run, including its seed."""
    result = {}
    for run in runs:
        supported = 0
        for j, p in run.items():
            if j not in targets:
                continue
            groups = groups_for(retries[j]) if 4 in retries[j] else [retries[j][2]]
            if any(math.dist(p, q) <= 12 for group in groups for q in group):
                supported += 1
        if supported >= 2:
            result.update(run)
    return result


def retry_gaps(targets, detect):
    """Run the widest spacing only if the short passes have no unique consensus."""
    short = detect([(i, s) for i in targets for s in (2, 4)])
    bank = {i: {s: short[i, s] for s in (2, 4)} for i in targets}
    pending = [(i, 7) for i, frame in bank.items() if agreement(frame.values()) is None]
    if pending:
        for (i, step), points in detect(pending).items():
            bank[i][step] = points
    return bank


def replay_rows(base, clock, measured, proposals):
    """Emit independent v3 inputs. Never accumulate corrections across methods."""
    expected = [{'time_s': clock[i], 'pixel': list(measured[i])} for i in sorted(measured)]
    if base['samples'] != expected:
        raise ValueError('rally samples disagree with the source track')
    for method, changes in proposals.items():
        updated = measured | changes
        samples = [dict(time_s=clock[i], pixel=updated[i]) for i in sorted(updated)]
        yield dict(base, id=f"{base['id']}_{method}", samples=samples)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('video', 'track', 'crops', 'rallies', 'output'):
        parser.add_argument('--'+name, type=Path, required=True)
    parser.add_argument('--id', required=True, help='original clip id in the v3 input JSONL')
    parser.add_argument('--upstream', type=Path)
    parser.add_argument('--weights', type=Path)
    parser.add_argument('--device', default='cpu')
    parser.add_argument('--cache', type=Path, help='reuse a candidate bank for this video')
    parser.add_argument('--runs-only', action='store_true',
                        help='query step 2 only on extended crop runs and compare gap fills to baseline')
    args = parser.parse_args()
    if not args.cache and not (args.upstream and args.weights):
        parser.error('provide --upstream and --weights to collect candidates, or --cache')
    video = probe_video(args.video)
    clock = video.timestamps_s
    if video.width != 1920 or abs(np.median(np.diff(clock)) - 1/60) > .001:
        parser.error('pilot settings require a 1920-wide video at approximately 60 fps')
    data = json.loads(args.track.read_text())
    measured = {p.frame: (p.x_px, p.y_px) for p in read_ball_track(video, data)}
    crops = read_crops(data, json.loads(args.crops.read_text()))
    with args.rallies.open() as stream:
        base, = (r for r in map(json.loads, stream) if r['id'] == args.id)
    targets = gap_frames(clock, measured)
    args.output.mkdir(parents=True, exist_ok=False)
    shadow = follow(video, targets, crops, measured)
    runs = list(continued_runs(crops, targets, shadow))
    requested = {i for run in runs for i in run if i in targets} if args.runs_only else targets
    if args.cache:
        bank = json.loads(args.cache.read_text())
        if bank['video_sha256'] != data['video_sha256']:
            raise ValueError('candidate video mismatch')
        if bank.get('runs_only') and not args.runs_only:
            raise ValueError('step-2 cache cannot replay all methods')
        retries = {i: {int(s): v for s, v in bank['candidates'][str(i)].items()
                       if not args.runs_only or s == '2'} for i in requested}
    else:
        def detect(requests):
            return spaced_candidates(video, args.upstream, args.weights, requests, args.device,
                                     batch_size=16)
        if args.runs_only:
            retries = {i: {2: pts} for (i, _), pts in detect([(i, 2) for i in requested]).items()}
        else:
            retries = retry_gaps(targets, detect)
        bank = dict(video_sha256=data['video_sha256'], runs_only=args.runs_only, candidates=retries)
        (args.output/'candidates.json').write_text(json.dumps(bank))
    branch = supported_runs(runs, targets, retries)
    proposals = {'gaps': {i: p for i, p in branch.items() if i in targets}}
    extra = {}
    if not args.runs_only:
        extra = follow(video, targets, crops)
        proposals.update(variants(targets, crops, extra, retries), branch=branch)
    audit = dict(video_sha256=data['video_sha256'], added=extra, alternative=shadow,
                 conflicts=sorted(branch.keys() & measured.keys()), proposals=proposals)
    (args.output/'proposals.json').write_text(json.dumps(audit))
    with (args.output/'tracks.jsonl').open('w') as stream:
        for row in replay_rows(base, clock, measured, {'base': {}, **proposals}):
            print(json.dumps(row), file=stream)


if __name__ == '__main__':
    main()
