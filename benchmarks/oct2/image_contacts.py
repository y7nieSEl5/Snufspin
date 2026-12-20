"""Map-only rebound estimates for the fixed, reversed baseline Oct 2 demo.

From the demo directory run
    python frontend/benchmarks/oct2/image_contacts.py SOURCE_VIDEO > contacts.json

Pass the resulting dictionary to RallyOverlay as image_contacts. The camera,
crop, colour filter, motion thresholds and sampling rate are clip-specific.
This offline experiment uses frames after contact. It does not update the
physics predictions, and cannot establish ground truth for their accuracy.
"""
import csv
import json
import sys

import cv2
import numpy as np


FPS = 59.94


def yellow_candidates(video):
    cap = cv2.VideoCapture(video)
    if abs(cap.get(cv2.CAP_PROP_FPS) - FPS) > .01:
        raise ValueError('expected the original 59.94 FPS source')
    previous = None
    frames = []
    for _ in range(5994):
        ok, frame = cap.read()
        if not ok or frame.shape[:2] != (1088, 1920):
            raise ValueError('expected 100 seconds of 1920x1088 video')
        hsv = cv2.cvtColor(frame[220:990, 300:1620], cv2.COLOR_BGR2HSV)
        mask = cv2.inRange(hsv, (22, 43, 85), (52, 255, 255))
        if previous is not None:
            mask &= cv2.bitwise_not(previous)
        previous = cv2.dilate(cv2.inRange(hsv, (20, 32, 70), (55, 255, 255)), None)
        contours, _ = cv2.findContours(cv2.dilate(mask, None), cv2.RETR_EXTERNAL,
                                       cv2.CHAIN_APPROX_SIMPLE)
        points = []
        for contour in contours:
            x, y, w, h = cv2.boundingRect(contour)
            if w > 42 or h > 54 or w*h < 20:
                continue
            if cv2.countNonZero(mask[y:y+h, x:x+w]) >= 4:
                points.append((300+x+(w-1)/2, 220+y+(h-1)/2))
        frames.append(points)
    cap.release()
    return frames


def contact_position(camera, pixel):
    xy = (pixel - camera['principal_px']) / camera['focal_px']
    ray = np.r_[xy, 1.] @ camera['world_to_camera']
    if ray[2] >= 0:
        return None
    origin = np.array(camera['position_m'])
    return origin + ray * ((.033-origin[2]) / ray[2])


def segments(points, sign):
    """Fit short lines to descending (+1) or rising (-1) image tracks."""
    if len(points) < 3:
        return []
    times, _, y, _ = points.T
    xy = points[:, 1:3]
    i, j = np.where((times[None, :] - times[:, None] >= 2)
                    & ((y[None, :] - y[:, None])*sign >= 9))
    if not len(i):
        return []
    velocity = (xy[j] - xy[i]) / (times[j] - times[i])[:, None]
    origin = xy[i] - velocity*times[i, None]
    errors = np.linalg.norm(xy - origin[:, None] - velocity[:, None]*times[None, :, None], axis=2)
    # One vote per frame, even if both detectors see the same ball.
    frames, starts = np.unique(times, return_index=True)
    nearest = np.minimum.reduceat(errors, starts, axis=1)
    merit = np.maximum(0, 1 - (nearest/7)**2).sum(axis=1)
    lines = []
    for k in merit.argsort()[::-1][:12]:
        if merit[k] < 2.7:
            break
        if any(np.linalg.norm(origin[k] - o) < 5 for o, _, _ in lines):
            continue
        indices = [np.argmin(np.where(times == f, errors[k], np.inf)) for f in frames]
        support = points[[idx for idx in indices if errors[k, idx] < 7]]
        slope, intercept = np.polyfit(support[:, 0], support[:, 1:3], 1)
        lines.append((intercept, slope, support))
        if len(lines) == 3:
            break
    return lines


def intersection(left, right, trusted, camera, side):
    p, u, a = left
    q, v, b = right
    if len(a) < 5 or len(b) < 3 or u[1] < 3.5 or v[1] > -2.5:
        return
    if abs(v[0]-u[0]) > max(3, .45*abs(u[0])) or b[0, 0]-a[-1, 0] > 5:
        return
    # Intersect in vertical image coordinates. Check horizontal agreement
    # independently to avoid joining a ball to the racket or a second track.
    offset = (q[1]-p[1]) / (u[1]-v[1])
    if not -.4 <= offset <= 1.4 or abs(p[0]-q[0] + offset*(u[0]-v[0])) > 8:
        return
    pixel = (p+q + offset*(u+v))/2
    contact = contact_position(camera, pixel)
    if contact is None or not -2 < contact[0] < 26 or not -1 < contact[1] < 12:
        return
    if (contact[0]-11.885) * (1 if side == 'far' else -1) < .5:
        return
    matches = np.linalg.norm(trusted[:, 1:3] - p - trusted[:, :1]*u, axis=1) < 9
    if matches.sum() < 3:
        return
    residual = np.vstack([a[:, 1:3] - pixel - (a[:, :1]-offset)*u,
                          b[:, 1:3] - pixel - (b[:, :1]-offset)*v])
    error = np.sqrt(np.mean(np.sum(residual**2, axis=1)))
    if error <= 4.5:
        return dict(offset=float(offset), contact_m=contact.tolist(), pixel=pixel.tolist(),
                    n_pre=len(a), n_post=len(b), rmse_px=float(error), matched=int(matches.sum()))


def candidates(points, frames, before, camera, side):
    for f in range(round(FPS*.3), frames-2):
        window = points[(points[:, 0] >= f-before+1) & (points[:, 0] <= f+8)].copy()
        window[:, 0] -= f
        incoming = window[window[:, 0] <= 0]
        trusted = incoming[incoming[:, 3] > 0]
        if len(trusted) < 3:
            continue
        left = segments(incoming, 1)
        if not left:
            continue
        right = segments(window[window[:, 0] > 0], -1)
        for a in left:
            for b in right:
                mark = intersection(a, b, trusted, camera, side)
                if mark:
                    mark['time_s'] = (f + mark.pop('offset')) / FPS
                    yield mark


def recover(inputs, prediction, side, frames):
    points = [(f, x, y, 0) for f, blobs in enumerate(frames) for x, y in blobs]
    for d, confidence, phase in zip(inputs['detections'], prediction['confidence'],
                                    prediction['phase_logit'], strict=True):
        trusted = int(confidence >= .5 and phase < 0)
        points.append((round(d['time_s']*FPS), *d['pixel'], trusted))
    if not points:
        return
    points = np.array(sorted(points), float)
    for before in (8, 11):
        options = list(candidates(points, len(frames), before, inputs['camera'], side))
        if options:
            if np.ptp([c['time_s'] for c in options]) >= .050:
                return
            return max(options, key=lambda c: min(c['n_pre'], c['n_post'])
                       + .25*(c['n_pre'] + c['n_post']) - c['rmse_px'])


def main(video):
    cv2.setNumThreads(1)
    frames = yellow_candidates(video)
    with open('review/guarded-motion.jsonl') as stream:
        fits = {r['id']: r for r in map(json.loads, stream)}
    contacts = {}
    with open('shots.csv') as hits, open('shots.jsonl') as shots:
        for h, shot in zip(csv.DictReader(hits), map(json.loads, shots), strict=True):
            inputs = shot['input']
            fit = fits[shot['id']]
            if fit['refined_bounce_s'] is not None:
                continue
            f = int(h['frame'])
            window = frames[f:f+int(inputs['duration_s']*FPS)+1]
            mark = recover(inputs, fit, h['side'], window)
            if mark:
                contacts[shot['id']] = mark
    json.dump(contacts, sys.stdout, indent=2)


if __name__ == '__main__':
    main(sys.argv[1])
