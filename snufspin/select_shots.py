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
from .contact_windows import ContactScores, _slice, hitter, raw_window, refine
from .swing_recovery import recover
from .shot_classification import annotate, classify, service_landing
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


def _supported_times(t, points, camera, frames):
    """Interpolate measured pixels or camera-space positions, never extrapolate."""
    radius = camera['image_size_px'][0] / 160
    for frame in frames:
        if not frame:
            continue
        time = frame[0].time
        j = bisect_left(t, time)
        if not 0 < j < len(t) or t[j] - t[j-1] > .15:
            continue
        p = points[j-1] + (points[j] - points[j-1]) * ((time - t[j-1]) / (t[j] - t[j-1]))
        if len(p) == 3:
            if p[2] <= 0:
                continue
            p = p[:2] / p[2] * camera['focal_px'] + camera['principal_px']
        if any(dist(p, peak.xy) <= radius for peak in frame):
            yield time


def support(fit, camera, frames):
    """Count withheld frames supported by the fitted arc."""
    samples = fit.get('samples', [])
    if len(samples) < 2:
        return 0
    t = np.array([s['time_s'] for s in samples])
    xyz = np.array([s['position_m'] for s in samples])
    cam = (xyz - camera['position_m']) @ np.array(camera['world_to_camera']).T
    return sum(1 for _ in _supported_times(t, cam, camera, frames))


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


def _repeatable_bounce(full, reduced):
    if full['method'] == 'unresolved' or reduced['method'] == 'unresolved':
        return False
    bounce, check = full['refined_bounce_s'], reduced['refined_bounce_s']
    return bounce is not None and check is not None and abs(bounce-check) <= .045


def _crop_choice(fits, votes, target, incumbent, rejected):
    """A recovery can add a confirmed bounce but cannot replace an existing one."""
    if 'crop' not in votes or 'crop' in rejected or 'check_crop' not in fits:
        return False
    if incumbent and fits[incumbent]['refined_bounce_s'] is not None:
        return False
    full, reduced = fits['crop'], fits['check_crop']
    if not _repeatable_bounce(full, reduced):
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


def _serve_proposal(hit, decision, fits, clock):
    """Question an early boundary only for a repeatable high service-box flight."""
    if (decision['reason'] != 'incompatible_launch' or decision['choice'] != 'original'
            or fits['original']['refined_bounce_s'] is not None or hit.get('source') == 'native_swing'):
        return None
    votes = decision['held_out_matches']
    names = [k for k, m in decision['evidence'].items()
             if k.startswith('path') and m['crossing'] and not m['competing']
             and votes[k] >= max(4, votes['original'] + 2)]
    if len(names) != 1:
        return None
    name, = names
    fit = fits[name]
    side = 'near' if hit['direction'] == 'incoming_to_far' else 'far'
    if (fit.get('stroke') != 'serve' or not service_landing(fit, side)
            or 'check_' + name not in fits or not _repeatable_bounce(fit, fits['check_' + name])):
        return None
    first = fit['samples'][0]
    if first['position_m'][2] < 2.1 or first['time_s'] < .20:
        return None
    # The first observed point can already be well away from the racket.
    # Require a source frame immediately before it, then check the arm on refit.
    t = hit['time_s'] + first['time_s']
    i = bisect_left(clock, t - 1e-5)
    if not 0 < i < len(clock) or abs(clock[i]-t) > 1e-5 or t-clock[i-1] > .05:
        return None
    # Stay within the ordinary contact adjustment window. A much later
    # serve could be a new point, even with a convincing flight.
    if clock[i-1] - hit['time_s'] > .45:
        return None
    return dict(path=name, previous_s=hit['time_s'], time_s=float(clock[i-1]),
                bounce_s=hit['time_s'] + fit['refined_bounce_s'], votes=votes[name])


def _resolve(trials, directory, events, *, serve_clock=None):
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
        hit = events['hits'][i] if events is not None else None
        if (hit and hit.get('source') == 'native_swing'
                and choice == 'original' and votes[choice] < 2 + launch_penalty(fits[choice], trial.target)):
            # Native frames can support the hit without validating depth.
            choice, reason = None, 'unconfirmed_swing_fit'
        if (hit and hit.get('trimmed_for_return') and choice and fits[choice]['refined_bounce_s'] is None
                and audit['evidence'][choice]['incompatible_launch']):
            # A short prefix may fit on the wrong half after losing the tail.
            # Keep the contact without publishing an impossible launch.
            choice, reason = None, 'unconfirmed_prefix_fit'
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
        if serve_clock is not None and (proposal := _serve_proposal(hit, decision, fits, serve_clock)):
            decision['serve_proposal'] = proposal
        rows.append(Selection(hit, shot, dict(fit, id=row['id']), decision, trial.poses))
    return rows


def _confirmed_serve(row, proposal, hands):
    fit, decision = row.physics, row.decision
    choice = decision['choice']
    if not choice or decision['reject_hit'] or fit['refined_bounce_s'] is None:
        return False
    target = row.hit['direction'].removeprefix('incoming_to_')
    side, _ = hitter(row.hit, row.shot['input']['camera'])
    if (abs(row.hit['time_s'] + fit['refined_bounce_s'] - proposal['bounce_s']) > .045
            or not service_landing(fit, side) or launch_penalty(fit, target) != 0
            or decision['held_out_matches'][choice] < proposal['votes']):
        return False
    c = classify(row.hit, row.shot['input'], fit, row.poses, hands=hands)
    return c['family'] == 'serve' and bool(c['pose'].get('overhead'))


def retime_serves(rows, shots, cache, crops, directory, binary, checkpoint, hands):
    """Refit the suffix of a disputed window. Never change neighboring windows."""
    raw = {s['id']: s for s in shots}
    jobs = []
    for i, row in enumerate(rows):
        proposal = row.decision.get('serve_proposal')
        if not proposal or row.decision['reject_hit'] or 'continuation' in row.decision:
            continue
        t = proposal['time_s']
        if any(other is not row and not other.decision['reject_hit']
               and abs(other.hit['time_s']-t) < .45 for other in rows):
            continue
        key = row.hit['id']
        shot = _slice(raw[key], t-row.hit['time_s'], inf, key)
        if shot:
            hit = dict(row.hit, time_s=t)
            jobs.append((i, hit, prepare(shot, hit, cache, crops)))
    if not jobs:
        return
    events = dict(hits=[hit for _, hit, _ in jobs])
    trials = [trial for _, _, trial in jobs]
    infer(trials, directory, binary, checkpoint)
    write_rows(directory / 'events.jsonl', [events])
    for (i, _, _), candidate in zip(jobs, _resolve(trials, directory, events), strict=True):
        proposal = rows[i].decision['serve_proposal']
        if _confirmed_serve(candidate, proposal, hands):
            candidate.decision['retimed_serve'] = proposal
            rows[i] = candidate


def _publish(rows, directory, events, hands, *, players=None):
    if events is not None:
        hits = [dict(r.hit, id=r.shot['id']) for r in rows if not r.decision['reject_hit']]
        annotate(hits, {r.shot['id']: r.shot for r in rows}, {r.physics['id']: r.physics for r in rows},
                 {r.shot['id']: r.poses for r in rows}, hands, players=players)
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


def _weak_swing(row, scores):
    """Check the assigned hitter only. Missing wrist observations are inconclusive."""
    slot, side = hitter(row.hit, row.shot['input']['camera'])
    arm = row.decision['contact_activity'][slot]
    swing = scores.swing_peak(row.hit['time_s'], side)
    if arm is not None and swing is not None and swing < .30:
        return dict(arm=arm, swing=swing)
    return None


def review_weak_contacts(rows, scores):
    """Mark doubtful calls for replay review without changing raw hits or fits."""
    for row in rows:
        d = row.decision
        if (d['reject_hit'] or row.hit.get('source') == 'native_swing'
                or row.physics['refined_bounce_s'] is not None):
            continue
        if d['choice'] is None:
            reason = 'weak_unresolved_contact'
        elif (d['reason'] == 'no_supported_path' and not d['evidence'][d['choice']]['crossing']
              and any(m['competing'] == 'outside_court' for m in d['evidence'].values())):
            reason = 'weak_disputed_flight'
        else:
            continue
        # All-zero timing scores can indicate a missing model input.
        weak = _weak_swing(row, scores)
        if weak and weak['swing'] > 0:
            row.physics['contact_review'] = dict(weak, reason=reason)


def _possible_continuation(left, right, scores):
    """Only question a measured quiet contact. Never undo native recoveries."""
    if any(r.decision['reject_hit'] or r.hit.get('source') == 'native_swing'
           for r in (left, right)):
        return False
    choice = right.decision['choice']
    if not choice:
        return False
    # An ordinary change of hitter is positive evidence for a real return.
    if (left.hit['direction'] != right.hit['direction']
            and not right.decision['evidence'][choice]['incompatible_launch']):
        return False
    weak = _weak_swing(right, scores)
    return weak is not None and weak['arm'] < .9


def _anchored(path, camera, cut, before, after):
    """A smooth track on a different court must not join these contacts."""
    radius = camera['image_size_px'][0] / 160
    times = [p['time_s'] for p in path]
    for points, offset in ((before, 0.), (after, cut)):
        count = common = 0
        for point in points:
            u = point['time_s'] + offset
            if abs(u - cut) >= .5:
                continue
            count += 1
            j = bisect_left(times, u - 1e-5)
            if j < len(times) and abs(times[j] - u) <= 1e-5:
                common += dist(point['pixel'], path[j]['pixel']) <= radius
        if common < max(3, .6 * count):
            return False
    return True


def _bridge(trial, cut, before, after):
    """Require one redecoded track anchored to both windows across the disputed hit."""
    camera = trial.original['input']['camera']
    for name in ('path0', 'crop'):
        check = trial.options.get('check_' + name)
        if not check:
            continue
        t = [d['time_s'] for d in check]
        j = bisect_left(t, cut)
        if not 0 < j < len(t) or t[j] - t[j-1] > .20:
            continue
        if not _anchored(trial.options[name], camera, cut, before, after):
            continue
        xy = np.array([d['pixel'] for d in check])
        votes = list(_supported_times(t, xy, camera, trial.withheld))
        a = sum(cut-.5 < u < cut for u in votes)
        b = sum(cut <= u < cut+.5 for u in votes)
        if a and b and a+b >= 4:
            return dict(path=name, before=a, after=b)
    return None


def _accept_join(left, right, joined, cut):
    """Protect the existing launch and any timed landings before replacing the pair."""
    def votes(row):
        return row.decision['held_out_matches'].get(row.decision['choice'], 0)

    choice = joined.decision['choice']
    if not choice or joined.decision['evidence'][choice]['incompatible_launch']:
        return False
    if votes(joined) < max(4, votes(left), votes(right)):
        return False
    first, second, bounce = (r.physics['refined_bounce_s'] for r in (left, right, joined))
    expected = cut + second if first is None and second is not None else first
    if expected is not None and (bounce is None or abs(bounce - expected) > .045):
        return False
    if first is not None and second is not None:
        # The fitter models one bounce. Preserve the second measured landing
        # on the original clock, without importing a second launch or spin.
        if (votes(right) < 4 or not right.physics['landing_m']
                or not bounce < cut < cut + second <= joined.shot['input']['duration_s']):
            return False
        joined.physics['additional_bounces'] = [
            dict(time_s=cut + second, landing_m=right.physics['landing_m'], source=right.hit['id'])]
    return True


def join_continuations(rows, shots, scores, cache, crops, directory, binary, checkpoint):
    """Challenge adjacent windows once, before publication. Keep failed trials isolated."""
    raw = {s['id']: s for s in shots}
    jobs = []
    for i, (left, right) in enumerate(zip(rows, rows[1:])):
        if not _possible_continuation(left, right, scores):
            continue
        source = raw[left.hit['id']]
        a, b = source['input'], raw[right.hit['id']]['input']
        cut = right.hit['time_s'] - left.hit['time_s']
        duration = cut + b['duration_s']
        if (duration > 3.5 or a['camera'] != b['camera'] or a['duration_s'] >= cut
                or not raw_window(a) or not raw_window(b)):
            continue
        points = a['detections'] + [dict(d, time_s=cut+d['time_s']) for d in b['detections']]
        row = dict(source, input=dict(a, duration_s=duration, detections=points))
        trial = prepare(row, left.hit, cache, crops)
        before = left.shot['input']['detections'] or a['detections']
        after = right.shot['input']['detections']
        bridge = _bridge(trial, cut, before, after)
        if bridge:
            jobs.append((i, cut, bridge, before, after, trial))
    if not jobs:
        return
    trials = [trial for *_, trial in jobs]
    events = dict(hits=[rows[i].hit for i, *_ in jobs])
    infer(trials, directory, binary, checkpoint)
    write_rows(directory / 'events.jsonl', [events])
    for (i, cut, bridge, before, after, _), joined in zip(jobs, _resolve(trials, directory, events), strict=True):
        left, right = rows[i:i+2]
        data = joined.shot['input']
        if (left.decision['reject_hit'] or not _anchored(data['detections'], data['camera'], cut, before, after)
                or not _accept_join(left, right, joined, cut)):
            continue
        joined.decision.update(continuation=right.hit['id'], bridge=bridge)
        rows[i] = joined
        right.decision.update(reject_hit=True, hit_rejection='flight_continuation', choice=None,
                              reason='flight_continuation', continued_from=left.hit['id'], crop_times_s=[])
        right.physics = _empty_fit(right.physics, 'flight_continuation')
        right.shot = dict(right.shot, input=dict(right.shot['input'], detections=[]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('shots', 'events', 'candidates', 'binary', 'checkpoint', 'output'):
        parser.add_argument('--' + name, type=Path, required=True)
    parser.add_argument('--players', type=Path)
    parser.add_argument('--crops', type=Path, help='optional native crop measurements by frame')
    parser.add_argument('--contacts', type=Path, help='optional frame and swing scores for raw directional shots')
    parser.add_argument('--swing-video', type=Path, help='search for distant departures in the source video')
    parser.add_argument('--gap-returns', action='store_true', help='check far returns after a long tracking gap')
    parser.add_argument('--continuations', action='store_true', help='refit supported continuations across quiet hits')
    parser.add_argument('--retime-serves', action='store_true', help='refit a high launch after an early serve call')
    parser.add_argument('--review-weak', action='store_true', help='keep weak unsupported calls in review only')
    for side in ('near', 'far'):
        parser.add_argument(f'--{side}-hand', choices=['right', 'left'], default='right',
                            help=f'racket hand for the tracker {side} court half')
    args = parser.parse_args()
    if args.gap_returns and not args.swing_video:
        parser.error('--gap-returns requires --swing-video')
    for option in ('swing_video', 'continuations', 'retime_serves', 'review_weak'):
        if getattr(args, option) and not (args.contacts and args.players):
            parser.error(f"--{option.replace('_', '-')} requires --contacts and --players")
    events = json.loads(args.events.read_text())
    data = json.loads(args.candidates.read_text())
    if events.get('video_sha256', data['video_sha256']) != data['video_sha256']:
        parser.error('events and candidates refer to different videos')
    players = json.loads(args.players.read_text()) if args.players else None
    cache = read_cache(data, players)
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
                                           args.swing_video, data['video_sha256'], gap_returns=args.gap_returns)
    trials = [prepare(r, e, cache, crops) for r, e in zip(shots, events['hits'], strict=True)]
    infer(trials, args.output, args.binary, args.checkpoint)
    hands = dict(near=args.near_hand, far=args.far_hand)
    rows = _resolve(trials, args.output, events, serve_clock=cache[0] if args.retime_serves else None)
    if args.swing_video:
        audit.extend(retry_rejected(events, shots, rows, scores, signals['swings'], cache,
                                    args.swing_video, data['video_sha256'], args.output,
                                    args.binary, args.checkpoint))
        write_rows(args.output / 'swing_audit.jsonl', audit)
    if args.continuations:
        join_continuations(rows, shots, scores, cache, crops, args.output / 'continuations',
                           args.binary, args.checkpoint)
    if args.retime_serves:
        retime_serves(rows, shots, cache, crops, args.output / 'serves', args.binary, args.checkpoint, hands)
    if args.review_weak:
        review_weak_contacts(rows, scores)
    if args.contacts:
        write_rows(args.output / 'contact_edits.jsonl', edits)
        write_rows(args.output / 'contact_events.jsonl', [events])
        write_rows(args.output / 'contact_shots.jsonl', shots)
    _publish(rows, args.output, events, hands, players=players)


if __name__ == '__main__':
    main()
