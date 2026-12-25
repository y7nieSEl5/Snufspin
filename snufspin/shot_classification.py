"""Classify retained contacts independently of hit and flight selection."""
from math import hypot, pi
from statistics import median

from .stroke_pose import RallyHands, WRISTS, hand_vote, swing_features, swing_style
from .court import DOUBLES_WIDTH, LENGTH, SERVICE_DISTANCE, SINGLES_WIDTH


def incoming(previous, hit, pose):
    """Use only the opponent's preceding window, on the clip clock."""
    if previous is None:
        return 'unknown'
    last, duration, fit = previous
    dt = hit['time_s'] - last['time_s']
    if (hit.get('direction') == last.get('direction') or not .18 < dt <= 3.5
            or abs(duration - dt) > .08):
        return 'unknown'
    bounce = fit.get('refined_bounce_s')
    if bounce is not None:
        return 'bounced' if 0 < bounce < dt - .025 else 'unknown'
    # A missing bounce can just mean tracking failed. Require an observed
    # crossing with uninterrupted clearance up to the receiver.
    samples = fit.get('samples', [])
    if (fit.get('reason') != 'no_bounce_detected' or fit.get('detected_bounce')
            or len(samples) < 5 or samples[0]['time_s'] > .15
            or abs(samples[-1]['time_s'] - dt) > .22
            or any(b['time_s'] - a['time_s'] > .13 for a, b in zip(samples, samples[1:]))
            or min(s['position_m'][2] for s in samples) < .25):
        return 'unknown'
    if pose.get('x_m') is not None:
        receiver = pose['x_m']
        if abs(samples[-1]['position_m'][0] - receiver) > 3.5:
            return 'unknown'
    sign = 1 if last['direction'] == 'incoming_to_far' else -1
    start, end = (sign * (s['position_m'][0] - LENGTH/2) for s in (samples[0], samples[-1]))
    return 'airborne' if start < 0 < end else 'unknown'


def contact_player(window, observations):
    """Match a short 2D track on both sides of contact to visible player boxes."""
    distances = {}
    for t, frame in window:
        if not -.12 <= t <= .15 or not observations:
            continue
        ball = min(observations, key=lambda p: abs(p['time_s'] - t))
        if abs(ball['time_s'] - t) > .035:
            continue
        x, y = ball['pixel']
        for side in ('near', 'far'):
            for player in frame.get(side, ()):
                if not player['visible']:
                    continue
                l, top, r, bottom = player['box_xyxy_px']
                if bottom - top < 25:
                    continue
                d = hypot(x - (l+r)/2, y - (top+bottom)/2) / (bottom-top)
                key = side, player['track_id']
                distances.setdefault(key, {})[ball['time_s']] = d
    ranked = sorted((median(d.values()), key) for key, d in distances.items() if len(d) >= 2)
    if ranked and ranked[0][0] <= 1.15 and (len(ranked) == 1 or ranked[1][0] - ranked[0][0] > .2):
        return ranked[0][1]
    return None


def _contact_track(window, side, inputs):
    # Tracker near/far is world X, independent of where the camera stands.
    tracks = {}
    for t, frame in window:
        if -.21 <= t <= .16:
            for p in frame[side]:
                if p['visible'] and p.get('keypoints'):
                    tracks.setdefault(p['track_id'], []).append((t, p))
    candidates = [track for track in tracks.values() if sum(abs(t) <= .08 for t, _ in track) >= 2]
    ball = next((d['pixel'] for d in inputs['detections'] if 0 <= d['time_s'] <= .11), None)
    if inputs.get('contact_track_id') is not None:
        candidates = [track for track in candidates
                      if track[0][1]['track_id'] == inputs['contact_track_id']]
    elif len(candidates) > 1 and ball:
        def distance(track):
            _, p = min(track, key=lambda item: abs(item[0]))
            l, top, r, bottom = p['box_xyxy_px']
            return hypot(ball[0] - (l+r)/2, ball[1] - (top+bottom)/2) / max(1, bottom-top)
        candidates.sort(key=distance)
        best = distance(candidates[0])
        if best <= 1.15 and distance(candidates[1]) > best + .3:
            candidates = candidates[:1]
    if len(candidates) != 1:
        return []
    track, = candidates
    if ball:
        # The only detected doubles partner can be the bystander.
        _, player = min(track, key=lambda item: abs(item[0]))
        l, top, r, bottom = player['box_xyxy_px']
        if hypot(ball[0] - (l+r)/2, ball[1] - (top+bottom)/2) > 1.5 * (bottom-top):
            return []
    return track


def _measure(track, hand, detection):
    ball = detection['pixel'] if detection else None
    positions = [p['x_m'] for t, p in track
                 if abs(t) <= .08 and p.get('x_m') is not None]
    result = dict(track_id=track[0][1]['track_id'], hand=hand,
                  x_m=median(positions) if positions else None)
    wrist = WRISTS[hand]
    raised, motion = [], []
    for t, p in track:
        joints = p['keypoints']
        torso = [joints[i][0] for i in (5, 6, 11, 12) if joints[i][2] >= .45]
        x, y, score = joints[wrist]
        height = p['box_xyxy_px'][3] - p['box_xyxy_px'][1]
        if height < 25 or len(torso) < 2:
            continue
        center_y = median(joints[i][1] for i in (5, 6, 11, 12) if joints[i][2] >= .45)
        if score < .45:
            continue
        motion.append((t, (x - median(torso))/height, (y - center_y)/height))
        if abs(t) <= .09 and joints[wrist-4][2] >= .45:
            raised.append((joints[wrist-4][1] - y) / height)
    if len(motion) >= 5 and motion[0][0] <= -.08 and motion[-1][0] >= .06:
        _, xs, ys = zip(*motion)
        result['wrist_range'] = round(hypot(max(xs)-min(xs), max(ys)-min(ys)), 4)
    if (ball and positions and abs(result['x_m'] - LENGTH/2) <= SERVICE_DISTANCE
            and detection['time_s'] <= .05):
        _, player = min(track, key=lambda item: abs(item[0]))
        left, top, right, bottom = player['box_xyxy_px']
        height = bottom - top
        if height >= 25 and abs(ball[0] - (left+right)/2) < .85*height:
            result['above_head'] = top - .5*height < ball[1] < top
    if len(raised) >= 2:
        elevation = sorted(raised)[-2]
        result['overhead'] = elevation > .115 or (elevation > .035 and result.get('above_head', False))
    return result


def pose_evidence(window, side, hand, inputs):
    """Explicit wrist check used by the point-opening detector."""
    return _views(window, side, inputs).get(hand, {})


def _views(window, side, inputs):
    track = _contact_track(window, side, inputs)
    if not track:
        return {}
    detection = next((d for d in inputs['detections'] if 0 <= d['time_s'] <= .11), None)
    views = swing_features(track, inputs['camera'], side, detection)
    for hand in WRISTS:
        views[hand].update(_measure(track, hand, detection))
    return views


def _combine_paths(result, support):
    for field, sign in [('lateral_m', -1), ('vertical_torso', 1)]:
        if field in support:
            values = result.get(field, {}).copy()
            for name, value in support[field].items():
                other = sign*value
                values[name] = (values.get(name, other) + other)/2
            result[field] = values


def _choose_pose(views, side, hands, lock=None, prior=None):
    if not views:
        return {}
    key = side, views['left']['track_id']
    hand = hands.get(key, hands.get(side, 'auto'))
    source = 'override'
    if hand == 'auto':
        if lock:
            hand, lock_id = lock
            source = 'track'
        else:
            hand = hand_vote(views)
            source = 'contact'
            if not hand and prior:
                hand, lock_id = prior
                source = 'prior'
    if hand is None:
        # Keep position and activity for review even when handedness is unknown.
        result = dict(track_id=key[1], hand=None, hand_source='unknown',
                      x_m=views['left']['x_m'], paired=views['left']['paired'])
        for field in ('wrist_range', 'overhead', 'above_head'):
            values = [v[field] for v in views.values() if field in v]
            if values:
                result[field] = max(values)
        for field in ('wrist_gap_torso', 'paired_reach_torso'):
            if field in views['left']:
                result[field] = views['left'][field]
        if result['paired'] and all('vertical_torso' in v for v in views.values()):
            result['vertical_torso'] = views['left']['vertical_torso']
            _combine_paths(result, {'vertical_torso': views['right']['vertical_torso']})
        return result
    result = dict(views[hand], hand_source=source)
    if source in ('track', 'prior'):
        result['hand_lock_id'] = lock_id
    support = views['left' if hand == 'right' else 'right']
    if (support.get('overhead') and not result.get('overhead')
            and support.get('vertical_torso', {}).get('contact', 0) > 1.2):
        result['free_arm_raised'] = True
    if result['paired']:
        # Both views use their own forehand-positive axis. Convert the
        # support hand into the racket hand's coordinates before combining.
        for field in ('prep', 'contact', 'finish'):
            if field in support:
                other = -support[field]
                result[field] = (result.get(field, other) + other)/2
        _combine_paths(result, support)
    return result


def stroke_side(pose):
    # Metric offsets use the same thresholds at all zooms and azimuths.
    paired = pose.get('paired')
    if pose.get('lateral_m'):
        pose = pose['lateral_m']
        min_ball, min_contact, min_sweep = .30, .15, .34
    else:
        min_ball, min_contact, min_sweep = .18, .09, .20
    contact = pose.get('contact')
    ball = pose.get('ball')
    if (paired and (ball is None or ball < 0)
            and (pose.get('prep', 0) < -min_contact or (contact is not None and contact < -min_contact))):
        return 'backhand'
    if contact is None:
        if ball is None or abs(ball) < min_ball:
            return None
        return 'forehand' if ball > 0 else 'backhand'
    if ball is not None and abs(ball) >= min_ball and abs(contact) >= min_contact and contact * ball > 0:
        return 'forehand' if contact > 0 else 'backhand'
    prep, finish = pose.get('prep'), pose.get('finish')
    if prep is not None and finish is not None:
        sweep = prep - finish
        if abs(sweep) > min_sweep and prep * sweep > 0:
            return 'forehand' if sweep > 0 else 'backhand'
    if abs(contact) < min_contact and ball is not None and abs(ball) >= min_ball:
        return 'forehand' if pose['ball'] > 0 else 'backhand'
    if abs(contact) >= min_contact:
        return 'forehand' if contact > 0 else 'backhand'
    return None


def serve_style(fit):
    # The guarded RPM is topspin only. The second neural component is
    # vertical-axis spin in rad/s, currently without a calibrated uncertainty.
    spin = fit.get('spin') or {}
    if spin.get('status') != 'rpm_and_class':
        return None
    top = spin.get('rpm')
    vector = fit.get('neural_spin_rad_s')
    if top is None or not vector:
        return None
    side = abs(vector[1]) * 30 / pi
    if hypot(top, side) <= 500:
        return 'flat'
    if side >= 700 and side > 1.2 * abs(top):
        return 'slice'
    if top >= 700 and top > 1.2 * side:
        return 'kick'
    return None


def service_landing(fit, side):
    point = fit.get('landing_m')
    if not point or fit.get('refined_bounce_s') is None:
        return False
    depth = (point[0] - LENGTH/2) * (1 if side == 'near' else -1)
    return 0 < depth <= SERVICE_DISTANCE and abs(point[1] - DOUBLES_WIDTH/2) <= SINGLES_WIDTH/2


def classify(hit, inputs, fit, window, previous=None, hands=None):
    side = 'near' if hit['direction'] == 'incoming_to_far' else 'far'
    pose = _choose_pose(_views(window, side, inputs), side, hands or {})
    return _classify(hit, side, fit, pose, previous)


def _classify(hit, side, fit, pose, previous):
    arrival = incoming(previous, hit, pose)
    baseline = 0 if side == 'near' else LENGTH
    raised = pose.get('overhead')
    raw = fit.get('stroke')
    samples = fit.get('samples', [])
    high = bool(samples and samples[0]['time_s'] <= .14 and samples[0]['position_m'][2] >= 2.1)
    family = style = None
    spin = fit.get('spin') or {}
    wing = stroke_side(pose)
    at_baseline = pose.get('x_m') is not None and abs(pose['x_m'] - baseline) <= 2.2
    # Permit an unconventional arm position on an opening high launch
    # corroborated by both the model and a measured service-box bounce.
    opening = previous is None or hit['time_s'] - previous[0]['time_s'] > 3.5
    serve_motion = raised and (high or raw == 'serve')
    serve_flight = high and raw == 'serve' and (raised is None or
                                                (opening and service_landing(fit, side)))
    # A serve into the net has no rebound to fit. Require an early,
    # high launch near the server's end in the single-arc case.
    net_serve = (hit.get('net_terminated') and high and fit.get('reason') == 'no_bounce_detected'
                 and abs(samples[0]['position_m'][0] - baseline) <= 2.2)
    opening_serve = (opening and high and raw == 'serve' and (fit.get('method') == 'two_arc_ode' or net_serve)
                     and (pose.get('x_m') is None or
                          (pose['x_m'] - baseline) * (1 if side == 'near' else -1) <= 2.2))
    # The opener check already validated either wrist and can retain a
    # net fault even when depth and stroke inference abstain.
    checked = opening and hit.get('confirmed_serve', False)
    if arrival == 'unknown' and (checked or opening_serve or (at_baseline and (serve_motion or serve_flight))):
        family, wing = 'serve', None
        style = serve_style(fit)
    elif raised and (high or raw == 'smash' or pose.get('above_head')):
        family = 'overhead'
        if not pose.get('above_head'):
            wing = None
    elif (arrival == 'airborne' or
          (arrival == 'unknown' and raw == 'volley' and pose.get('x_m') is not None
           and 3.5 < pose['x_m'] < LENGTH - 3.5
           and previous is not None and previous[0]['direction'] != hit['direction']
           and hit['time_s'] - previous[0]['time_s'] <= 3.5
           and previous[2].get('reason') == 'no_bounce_detected'
           and not previous[2].get('detected_bounce') and previous[2].get('refined_bounce_s') is None)):
        family = 'volley'
    elif arrival == 'bounced' or raw in ('groundstroke', 'short', 'lob'):
        family = 'groundstroke'
        # A moving two-handed grip extended to one side can identify the
        # stroke without assigning a racket hand to the player.
        if (pose.get('hand') is None and pose.get('paired')
                and pose.get('paired_reach_torso', 0) >= .5):
            wing = 'backhand'
        if spin.get('status') == 'rpm_and_class' and spin.get('rpm') is not None:
            rpm = spin['rpm']
            style = 'topspin' if rpm > 300 else 'slice' if rpm < -300 else 'flat'
        elif spin.get('status') == 'class_only':
            style = spin.get('class')
    # A detector can fire during the toss as the racket starts moving up.
    # Don't infer a groundstroke from that motion or promote it to a serve.
    possible_toss = at_baseline and arrival == 'unknown' and pose.get('free_arm_raised')
    if possible_toss and family == 'groundstroke':
        wing = None
    source = 'flight' if style else None
    if (family == 'groundstroke' and not style and not raised and not possible_toss
            and not hit.get('net_terminated')
            and fit.get('method') != 'unresolved' and spin.get('reason') != 'at_ode_bound'
            and not hit.get('review_reason')):
        style = swing_style(pose)
        if style:
            source = 'pose'
    return dict(family=family, wing=wing, style=style, style_source=source, incoming=arrival, pose=pose)


def display_label(classification):
    family, wing, style = (classification[k] for k in ('family', 'wing', 'style'))
    if family == 'serve':
        return f'{style} serve' if style else 'serve'
    if family == 'overhead' and wing == 'backhand':
        return 'backhand overhead'
    if family == 'volley':
        return f'{wing} volley' if wing else 'volley'
    return wing or family or 'unclassified shot'


def review_reason(hit, fit, previous):
    """Exclude doubtful launches from the replay only. Preserve raw events."""
    c = fit['classification']
    pose = c['pose']
    if hit.get('net_terminated') and fit.get('samples'):
        # A fit extending well beyond the net conflicts with the detected stop.
        sign = 1 if hit['direction'] == 'incoming_to_far' else -1
        if any(sign * (p['position_m'][0] - LENGTH/2) > 1 for p in fit['samples']):
            return 'crossed_net_stop'
    if hit.get('persistent') and fit.get('method') == 'one_arc_spline' and pose.get('x_m') is not None:
        start = fit['samples'][0]
        if abs(start['position_m'][0] - pose['x_m']) > 2.5 + 35*start['time_s']:
            return 'incompatible_spline_launch'
    if c['incoming'] == 'airborne' or c['family'] in ('overhead', 'serve'):
        return None
    if fit.get('contact_review'):
        return fit['contact_review']['reason']
    samples = fit.get('samples', [])
    same_side = previous is not None and previous[0]['direction'] == hit['direction']
    if not samples:
        if (fit.get('method') == 'unresolved' and pose.get('wrist_range', 1) < .15
                and (same_side or fit.get('reason') == 'no_player_support')):
            return 'quiet_unresolved_contact'
        return None
    first = samples[0]
    t, x = first['time_s'], first['position_m'][0]
    sign = 1 if hit['direction'] == 'incoming_to_far' else -1
    if (same_side and previous[2].get('refined_bounce_s') is not None
            and t <= .12 and sign * (x - LENGTH/2) > 5):
        return 'continuing_after_bounce'
    reversed_path = sign * (samples[-1]['position_m'][0] - x) < -2
    if reversed_path and sign * (x - LENGTH/2) > 5 and t > .2:
        return 'incoming_fragment'
    if pose.get('wrist_range', 1) >= .15 or pose.get('x_m') is None:
        return None
    # A short blocking motion can be real. Require incompatible flight
    # evidence too, allowing for travel before the first measurement.
    travel = abs(x - pose['x_m'])
    if travel > 2.5 + 35*t or reversed_path or (t > .3 and travel > 8):
        return 'quiet_incompatible_launch'
    return None


def replay_hits(hits, physics):
    """Use the same history for rendering and replay scoring."""
    return [h for h in hits if h.get('persistent') or not (physics[h['id']].get('classification') or {}).get('review_only')]


def annotate(hits, shots, physics, windows, hands=None):
    rally = RallyHands()
    priors = {}
    previous = last = None
    for hit in hits:
        if last and (last.get('net_terminated') or hit.get('confirmed_serve')
                     or hit['time_s'] - last['time_s'] > 3.5
                     or hit.get('rally_id') != last.get('rally_id')):
            # Across rallies, a continuous track is a fallback only. A
            # fresh swing takes precedence, even when the slot ID persists.
            priors.update(rally.locked)
            rally = RallyHands()
            previous = None
        last = hit
        key = hit['id']
        inputs, fit = shots[key]['input'], physics[key]
        side = {'incoming_to_far': 'near', 'incoming_to_near': 'far'}.get(hit.get('direction'))
        if side:
            pair = _views(windows[key], side, inputs)
            pose = {}
            if pair:
                _, frame = min(windows[key], key=lambda item: abs(item[0]))
                epoch = frame.get('hand_epochs', {}).get(side)
                identity = side, pair['left']['track_id'], epoch
                prior = priors.get(identity) if epoch is not None else None
                pose = _choose_pose(pair, side, hands or {}, rally.locked.get(identity), prior)
            fit['classification'] = _classify(hit, side, fit, pose, previous)
            reason = review_reason(hit, fit, previous)
            if reason:
                if hit.get('persistent'):
                    fit['classification'].update(style=None, style_source=None)
                    hit['review_reason'] = reason
                else:
                    fit['classification']['review_only'] = reason
            if not reason and not hit.get('review_reason') and pair:
                rally.observe(identity, pair, pose, key)
            if hit.get('net_terminated'):
                previous = None
            elif not reason and hit.get('reason') not in ('unsupported_launch', 'insufficient_observations'):
                previous = hit, inputs['duration_s'], fit
        else:
            previous = None
