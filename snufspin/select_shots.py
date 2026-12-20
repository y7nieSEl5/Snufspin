"""Compare candidate trajectories through the guarded real-physics fitter."""
import argparse
from bisect import bisect_left, bisect_right
from dataclasses import dataclass
import json
from math import ceil, dist, inf, isfinite
from pathlib import Path
import subprocess

import numpy as np

from .court import LENGTH, DOUBLES_WIDTH
from .trajectory_selector import Peak, trajectories


def read_cache(data, players=None):
    """Accept both the pilot candidate audit and the compact WASB export."""
    ts = data['timestamps_s']
    if not ts or not np.isfinite(ts).all() or np.any(np.diff(ts) <= 0):
        raise ValueError('expected increasing frame timestamps')
    if data.get('frame_count', len(ts)) != len(ts):
        raise ValueError('frame count mismatch')
    if 'frames' in data:
        blobs = []
        for i, f in enumerate(data['frames']):
            if i >= len(ts) or f['frame'] != i or abs(f['timestamp_s'] - ts[i]) > 1e-5:
                raise ValueError('candidate frame clock mismatch')
            blobs.append([(p['x_px'], p['y_px'], p['score']) for p in f['candidates']])
    else:
        blobs = data['blobs']
    weak = data.get('weak', [[] for _ in ts])
    if len(blobs) != len(ts) or len(weak) != len(ts):
        raise ValueError('candidate count mismatch')
    if players is not None and (players['video_sha256'] != data['video_sha256']
                                or players['timestamps_s'] != ts or len(players['frames']) != len(ts)):
        raise ValueError('player video or frame clock mismatch')
    size = (data['width'], data['height']) if 'width' in data else None
    return ts, blobs, weak, players['frames'] if players else None, size


@dataclass
class Trial:
    original: dict
    options: dict
    withheld: list
    scores: list
    target: str | None = None


def prepare(row, event, cache):
    """Generate full and validation runs. Never feed held-out frames to validation decoding."""
    ts, blobs, weak, players, size = cache
    if event.get('id', row['id']) != row['id']:
        raise ValueError('shot and event id mismatch')
    start = event['time_s']
    s = row['input']
    camera, duration = s['camera'], s['duration_s']
    width, height = camera['image_size_px']
    if size and size != (width, height):
        raise ValueError('camera and candidate image sizes differ')
    target = event.get('direction', '').removeprefix('incoming_to_') or None
    first, stop = bisect_left(ts, start - 1e-5), bisect_right(ts, start + duration + 1e-5)
    frames, validation, withheld = [], [], []
    for i in range(first, stop):
        time = min(duration, max(0., ts[i] - start))
        peaks = [Peak(i, time, (x, y), w, faint)
                 for group, faint in ((blobs[i], False), (weak[i], True))
                 for x, y, w in group if 0 <= x < width and 0 <= y < height and isfinite(w)]
        frames.append(peaks)
        if i % 5 == 2:
            withheld.append([p for p in peaks if not p.weak])
        else:
            validation.append(peaks)
    base = []
    for d in s['detections']:
        time = start + d['time_s']
        i = bisect_left(ts, time - 1e-5)
        if not first <= i < stop or abs(ts[i] - time) > 1e-5:
            raise ValueError(f"{row['id']}: original detection off candidate clock")
        if i % 5 != 2:
            base.append(d)
    options = {'original': s['detections']}
    if len(base) >= 2:
        options['check_original'] = base
    paths = trajectories(frames, camera, duration, target, players)
    checks = trajectories(validation, camera, duration, target, players) if paths else []

    def measurements(path):
        return [dict(time_s=p.time, pixel=p.xy) for p in path.points]

    for j, path in enumerate(paths):
        name = f'path{j}'
        options[name] = measurements(path)
        # Match by shared measurements, never by the held-out fit score.
        observed = {p for p in path.points if p.frame % 5 != 2}
        for check in checks:
            if len(observed.intersection(check.points)) > .6 * max(len(observed), len(check.points)):
                options['check_' + name] = measurements(check)
                break
    return Trial(row, options, withheld, [p.score for p in paths], target)


def variants(trials):
    for i, trial in enumerate(trials):
        for name, detections in trial.options.items():
            row = trial.original
            yield dict(row, id=f'{i}_{name}', input=dict(row['input'], detections=detections))


def support(fit, camera, frames):
    """Count withheld frames supported by the fitted arc, never extrapolating."""
    samples = fit.get('samples', [])
    if len(samples) < 2:
        return 0
    t = np.array([s['time_s'] for s in samples])
    xyz = np.array([s['position_m'] for s in samples])
    cam = (xyz - camera['position_m']) @ np.array(camera['world_to_camera']).T
    radius = camera['image_size_px'][0] / 160
    hits = 0
    for frame in frames:
        if not frame:
            continue
        time = frame[0].time
        j = bisect_left(t, time)
        if not 0 < j < len(t) or t[j] - t[j-1] > .15:
            continue
        p = cam[j-1] + (cam[j] - cam[j-1]) * ((time - t[j-1]) / (t[j] - t[j-1]))
        if p[2] > 0:
            xy = p[:2] / p[2] * camera['focal_px'] + camera['principal_px']
            hits += int(any(dist(xy, peak.xy) <= radius for peak in frame))
    return hits


def write_rows(path, rows):
    with path.open('x') as stream:
        for row in rows:
            print(json.dumps(row, allow_nan=False), file=stream)


def infer(trials, directory, binary, checkpoint):
    directory.mkdir(parents=True, exist_ok=True)
    inputs, outputs = directory / 'variants.jsonl', directory / 'fits.jsonl'
    write_rows(inputs, variants(trials))
    subprocess.run([binary, 'infer-real-physics', checkpoint, inputs, outputs,
                    '--adaptive-bounce-gaps'], check=True)


def launch_penalty(fit, target):
    """Demand affirmative court evidence before overriding a shot.

    Extrapolate the incoming horizontal secant back to the tagged hit. This
    is a coarse check with runoff and net tolerances, not a second fitter.
    Ignore everything after the bounce, especially spin-induced reversals.
    """
    samples = [s for s in fit['samples'] if s['time_s'] <= fit['incoming_span_s'][1] + 1e-5]
    if len(samples) < 2:
        return inf
    start, end = samples[0]['time_s'], samples[-1]['time_s']
    a, b = np.array(samples[0]['position_m']), np.array(samples[-1]['position_m'])
    # Avoid assigning a later flight to an earlier hit when there is more
    # missing time before the arc than observed time on the arc itself.
    if end <= start or start > end - start:
        return inf
    if abs(b[0] - a[0]) < 2 or max(s['position_m'][2] for s in samples) < .4:
        return inf
    positive = b[0] > a[0]
    if target and positive != (target == 'far'):
        return inf
    x, y, _ = a - (b - a) * (start / (end - start))
    distance = x if positive else LENGTH - x
    if distance > LENGTH/2 + 1 or not -3 <= y <= DOUBLES_WIDTH + 3:
        return inf
    if max(a[1], b[1]) < -3 or min(a[1], b[1]) > DOUBLES_WIDTH + 3:
        return inf
    # A late first sighting makes the extrapolated launch poorly constrained.
    # Demand an extra held-out match for every two metres beyond the runoff.
    return max(0, ceil((-6 - distance) / 2))


def choose(trial, fits):
    """Switch conservatively. Absence of a supported alternative is a valid result."""
    baseline = fits['original']
    resolved = baseline['method'] != 'unresolved'
    votes = {name: support(fits.get('check_' + name, {}), trial.original['input']['camera'],
                           trial.withheld)
             for name in trial.options if not name.startswith('check_')}
    fallback = 'original' if resolved else None
    if not trial.scores:
        return fallback, 'no_motion_support', votes
    # Only a close competitor can displace the primary 2D track. Require a
    # clear validation margin over every plausible alternative including null.
    contenders = [f'path{i}' for i, score in enumerate(trial.scores)
                  if score >= .8 * trial.scores[0]]
    winner = max(contenders, key=votes.get)
    runner = max((votes[k] for k in contenders if k != winner), default=0)
    if votes[winner] < runner + 2:
        return fallback, 'ambiguous_or_sparse', votes
    new = fits[winner]
    if new['method'] == 'unresolved':
        return fallback, 'unresolved_alternative', votes
    needed = max(runner, votes['original'] if resolved else 0) + 2
    if votes[winner] < needed:
        return fallback, 'retain_original', votes
    if votes[winner] < needed + launch_penalty(new, trial.target):
        return fallback, 'incompatible_launch', votes
    if resolved and baseline['refined_bounce_s'] is not None and new['refined_bounce_s'] is None:
        return fallback, 'protect_bounce', votes
    return winner, 'validated_alternative', votes


def select(trials, directory):
    with (directory / 'fits.jsonl').open() as stream:
        results = {r['id']: r for r in map(json.loads, stream)}
    shots, physics, decisions = [], [], []
    for i, trial in enumerate(trials):
        fits = {k: results[f'{i}_{k}'] for k in trial.options}
        choice, reason, votes = choose(trial, fits)
        row = trial.original
        decisions.append(dict(id=row['id'], choice=choice, reason=reason,
                              motion_scores=trial.scores, held_out_matches=votes))
        if choice is None:
            # Preserve the event and unresolved result for the overlay, but
            # don't present a spliced track as a set of selected observations.
            fit = dict(fits['original'], confidence=[], phase_logit=[])
            detections = []
        else:
            fit = fits[choice]
            detections = trial.options[choice]
        shots.append(dict(row, input=dict(row['input'], detections=detections)))
        physics.append(dict(fit, id=row['id']))
    for name, rows in [('shots', shots), ('physics', physics), ('decisions', decisions)]:
        write_rows(directory / f'{name}.jsonl', rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('shots', 'events', 'candidates', 'binary', 'checkpoint', 'output'):
        parser.add_argument('--' + name, type=Path, required=True)
    parser.add_argument('--players', type=Path)
    args = parser.parse_args()
    events = json.loads(args.events.read_text())
    data = json.loads(args.candidates.read_text())
    if events.get('video_sha256', data['video_sha256']) != data['video_sha256']:
        parser.error('events and candidates refer to different videos')
    cache = read_cache(data, json.loads(args.players.read_text()) if args.players else None)
    with args.shots.open() as stream:
        trials = [prepare(r, e, cache) for r, e in zip(map(json.loads, stream), events['hits'], strict=True)]
    infer(trials, args.output, args.binary, args.checkpoint)
    select(trials, args.output)


if __name__ == '__main__':
    main()
