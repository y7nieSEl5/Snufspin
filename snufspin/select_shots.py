"""Compare candidate trajectories through the guarded real-physics fitter."""
import argparse
from bisect import bisect_left, bisect_right
from dataclasses import dataclass, field
import json
from math import ceil, dist, inf, isfinite
from pathlib import Path
import subprocess

import numpy as np

from .court import LENGTH, DOUBLES_WIDTH
from .contact_windows import ContactScores, refine
from .swing_recovery import recover
from .shot_classification import annotate
from .trajectory_selector import Peak, trajectories
from .flight_evidence import contact_activity, evidence, explanation, player_window, rejection_reason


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
    crop_times: list = field(default_factory=list)
    poses: list = field(default_factory=list)


def read_crops(data, crops):
    """Read optional source-pixel proposals. They never serve as validation targets."""
    if crops['video_sha256'] != data['video_sha256'] or crops['timestamps_s'] != data['timestamps_s']:
        raise ValueError('crop video or frame clock mismatch')
    frames = crops['pixels']
    if len(frames) != len(data['timestamps_s']):
        raise ValueError('crop count mismatch')
    return frames


def prepare(row, event, cache, crops=None):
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
    poses = player_window(ts, players, start, duration)
    if event.get('source') == 'native_swing':
        # The old WASB path can belong to another court. For new contacts
        # use WASB only to check the native path, never to replace it.
        return Trial(row, options, withheld, [], target, poses=poses)
    paths = trajectories(frames, camera, duration, target, players)
    checks = trajectories(validation, camera, duration, target, players) if paths else []

    def measurements(path):
        return [dict(time_s=p.time, pixel=p.xy) for p in path.points]

    def paired_path(path, checks):
        # Match by shared measurements, never by the held-out fit score.
        observed = {p for p in path.points if p.frame % 5 != 2}
        for check in checks:
            if len(observed.intersection(check.points)) > .6 * max(len(observed), len(check.points)):
                return check
        return None

    for j, path in enumerate(paths):
        name = f'path{j}'
        options[name] = measurements(path)
        if check := paired_path(path, checks):
            options['check_' + name] = measurements(check)
    trial = Trial(row, options, withheld, [p.score for p in paths], target, poses=poses)
    if crops is None or sum(bool(crops[i]) for i in range(first, stop)) < 4:
        return trial
    # Decode a separate branch. A weak crop cannot bootstrap a flight.
    augmented = []
    for i, frame in enumerate(frames, first):
        time = min(duration, max(0., ts[i] - start))
        extra = [Peak(i, time, (x, y), .5, weak=True, crop=True)
                 for x, y in crops[i] if 0 <= x < width and 0 <= y < height]
        augmented.append(frame + extra)
    paths = trajectories(augmented, camera, duration, target, players)
    if paths:
        times = [p.time for p in paths[0].points if p.crop]
        if len(times) >= 4:
            train = [frame for i, frame in enumerate(augmented, first) if i % 5 != 2]
            checks = trajectories(train, camera, duration, target, players)
            if check := paired_path(paths[0], checks):
                options['crop'] = measurements(paths[0])
                options['check_crop'] = measurements(check)
                trial.crop_times = times
    return trial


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


def _motion_choice(trial, fits, votes, rejected):
    """Switch conservatively. Absence of a supported alternative is a valid result."""
    baseline = fits['original']
    resolved = baseline['method'] != 'unresolved'
    resolved = resolved and 'original' not in rejected
    fallback = 'original' if resolved else None
    if not trial.scores:
        return fallback, 'no_motion_support', votes
    # Only a close competitor can displace the primary 2D track. Require a
    # clear validation margin over every plausible alternative including null.
    contenders = [f'path{i}' for i, score in enumerate(trial.scores)
                  if score >= .8 * trial.scores[0] and f'path{i}' not in rejected]
    if not contenders:
        return fallback, 'no_supported_path', votes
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


def _crop_choice(fits, votes, target, incumbent, rejected):
    """A recovery can add a confirmed bounce but cannot replace an existing one."""
    if 'crop' not in votes or 'crop' in rejected or 'check_crop' not in fits:
        return False
    if incumbent and fits[incumbent]['refined_bounce_s'] is not None:
        return False
    full, reduced = fits['crop'], fits['check_crop']
    if full['method'] == 'unresolved' or reduced['method'] == 'unresolved':
        return False
    bounce, check = full['refined_bounce_s'], reduced['refined_bounce_s']
    if bounce is None or check is None or abs(bounce-check) > .045:
        return False
    # Crop-only validation would let a self-consistent distractor confirm
    # itself. Require independent WASB support and preserve existing coverage.
    budget = max(4, votes.get(incumbent, 0))
    return votes['crop'] >= budget + launch_penalty(full, target)


def choose(trial, fits, audit=None):
    """Evaluate the original and every alternative against the no-shot case."""
    camera = trial.original['input']['camera']
    votes = {name: support(fits.get('check_' + name, {}), camera, trial.withheld)
             for name in trial.options if not name.startswith('check_')}
    rejected, details = {}, {}
    window = trial.original['input'].get('duration_s', inf)
    for name, count in votes.items():
        fit = fits[name]
        if fit['method'] == 'unresolved':
            continue
        if not fit['samples']:
            rejected[name] = 'unsupported_fragment'
            continue
        m = evidence(fit, trial.options[name], count, trial.poses, trial.target)
        bad = not isfinite(launch_penalty(fit, trial.target))
        competing = explanation(m, bad, fit['refined_bounce_s'] is not None, window)
        if competing:
            rejected[name] = competing
        details[name] = dict(m, incompatible_launch=bad, competing=competing)
    choice, reason, _ = _motion_choice(trial, fits, votes, rejected)
    if _crop_choice(fits, votes, trial.target, choice, rejected):
        choice, reason = 'crop', 'validated_rebound'
    if choice is None and 'original' in rejected:
        reason = rejected['original']
    if audit is not None:
        activity = contact_activity(trial.poses)
        veto = rejection_reason(details, activity, window) if choice is None else None
        audit.update(evidence=details, contact_activity=activity, hit_rejection=veto,
                     reject_hit=veto is not None, crop_times_s=trial.crop_times if choice == 'crop' else [])
    return choice, reason, votes


def _empty_fit(fit, reason):
    # A rejected original can have a completely populated metric result.
    # Do not leak any of its speed, contact or spin estimates to the overlay.
    return dict(id=fit['id'], method='unresolved',
                reason=fit.get('reason', reason) if fit['method'] == 'unresolved' else reason,
                confidence=[], phase_logit=[], samples=[], speed_kmh=None,
                detected_bounce=None, refined_bounce_s=None, incoming_span_s=None,
                landing_m=None, spin={'status': 'abstain', 'rpm': None, 'class': None},
                neural_spin_rad_s=None, stroke=None)


@dataclass
class Selection:
    hit: dict | None
    shot: dict
    physics: dict
    decision: dict
    poses: list


def _resolve(trials, directory, events):
    if events is not None and len(events['hits']) != len(trials):
        raise ValueError('expected a hit per trial')
    with (directory / 'fits.jsonl').open() as stream:
        results = {r['id']: r for r in map(json.loads, stream)}
    rows = []
    for i, trial in enumerate(trials):
        fits = {k: results[f'{i}_{k}'] for k in trial.options}
        audit = {}
        choice, reason, votes = choose(trial, fits, audit)
        row = trial.original
        if (events is not None and events['hits'][i].get('source') == 'native_swing'
                and choice == 'original' and votes[choice] < 2 + launch_penalty(fits[choice], trial.target)):
            # Native frames can support the hit without validating depth.
            choice, reason = None, 'unconfirmed_swing_fit'
        decision = dict(id=row['id'], choice=choice, reason=reason,
                        motion_scores=trial.scores, held_out_matches=votes, **audit)
        if choice is None:
            # Keep all rows addressable by their original IDs for review.
            fit = _empty_fit(fits['original'], reason)
            detections = trial.options['original'] if reason == 'unconfirmed_swing_fit' else []
        else:
            fit = fits[choice]
            detections = trial.options[choice]
        shot = dict(row, input=dict(row['input'], detections=detections))
        hit = events['hits'][i] if events is not None else None
        rows.append(Selection(hit, shot, dict(fit, id=row['id']), decision, trial.poses))
    return rows


def _publish(rows, directory, events, hands):
    if events is not None:
        hits = [dict(r.hit, id=r.shot['id']) for r in rows if not r.decision['reject_hit']]
        annotate(hits, {r.shot['id']: r.shot for r in rows}, {r.physics['id']: r.physics for r in rows},
                 {r.shot['id']: r.poses for r in rows}, hands)
        write_rows(directory / 'events.jsonl', [dict(events, hits=hits)])
    for name, field_name in [('shots', 'shot'), ('physics', 'physics'), ('decisions', 'decision')]:
        write_rows(directory / f'{name}.jsonl', (getattr(r, field_name) for r in rows))


def select(trials, directory, events=None, hands=None):
    _publish(_resolve(trials, directory, events), directory, events, hands)


def retry_rejected(events, shots, rows, scores, swings, cache, source, digest, directory, binary, checkpoint):
    """One additional pass. Retain every previous decision and fit only new, disjoint windows."""
    rejected = [r.hit for r in rows if r.decision['reject_hit']]
    if not rejected:
        return []
    selected = {r.shot['id']: r.shot for r in rows if not r.decision['reject_hit']}
    updated, windows, audit = recover(events, shots, scores, swings, cache[3], source, digest,
                                      rejected=rejected, selected=selected)
    additions = [(h, s) for h, s in zip(updated['hits'], windows, strict=True) if h['id'] not in selected]
    if additions:
        extra = dict(events, hits=[h for h, _ in additions])
        trials = [prepare(s, h, cache) for h, s in additions]
        retry = directory / 'retry'
        infer(trials, retry, binary, checkpoint)
        write_rows(retry / 'contact_events.jsonl', [extra])
        write_rows(retry / 'contact_shots.jsonl', [s for _, s in additions])
        rows.extend(_resolve(trials, retry, extra))
        rows.sort(key=lambda row: row.hit['time_s'])
    return audit


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('shots', 'events', 'candidates', 'binary', 'checkpoint', 'output'):
        parser.add_argument('--' + name, type=Path, required=True)
    parser.add_argument('--players', type=Path)
    parser.add_argument('--crops', type=Path, help='optional native crop measurements by frame')
    parser.add_argument('--contacts', type=Path, help='optional frame and swing scores for raw directional shots')
    parser.add_argument('--swing-video', type=Path, help='search for distant departures in the source video')
    for side in ('near', 'far'):
        parser.add_argument(f'--{side}-hand', choices=['right', 'left'], default='right',
                            help=f'racket hand for the tracker {side} court half')
    args = parser.parse_args()
    if args.swing_video and not (args.contacts and args.players):
        parser.error('--swing-video requires --contacts and --players')
    events = json.loads(args.events.read_text())
    data = json.loads(args.candidates.read_text())
    if events.get('video_sha256', data['video_sha256']) != data['video_sha256']:
        parser.error('events and candidates refer to different videos')
    cache = read_cache(data, json.loads(args.players.read_text()) if args.players else None)
    crops = read_crops(data, json.loads(args.crops.read_text())) if args.crops else None
    with args.shots.open() as stream:
        shots = list(map(json.loads, stream))
    if args.contacts:
        signals = json.loads(args.contacts.read_text())
        scores = ContactScores(signals, data['video_sha256'], cache[0], events['id'])
        events, shots, edits = refine(events, shots, scores, cache[3])
        if args.swing_video:
            if 'swings' not in signals:
                parser.error('generate contacts with --swings for --swing-video')
            events, shots, audit = recover(events, shots, scores, signals['swings'], cache[3],
                                           args.swing_video, data['video_sha256'])
    trials = [prepare(r, e, cache, crops) for r, e in zip(shots, events['hits'], strict=True)]
    infer(trials, args.output, args.binary, args.checkpoint)
    rows = _resolve(trials, args.output, events)
    if args.swing_video:
        audit.extend(retry_rejected(events, shots, rows, scores, signals['swings'], cache,
                                    args.swing_video, data['video_sha256'], args.output,
                                    args.binary, args.checkpoint))
        write_rows(args.output / 'swing_audit.jsonl', audit)
    if args.contacts:
        write_rows(args.output / 'contact_edits.jsonl', edits)
        write_rows(args.output / 'contact_events.jsonl', [events])
        write_rows(args.output / 'contact_shots.jsonl', shots)
    _publish(rows, args.output, events, dict(near=args.near_hand, far=args.far_hand))


if __name__ == '__main__':
    main()
