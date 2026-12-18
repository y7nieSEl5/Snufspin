"""Optional second pass over phase contacts, using the original clocks and frozen views."""

import itertools

import numpy as np

from contact_timing import MIN_GAP


def refine(clock, times, calls, views, *, recover=True, threshold=0.50):
    """Use opposing swings to support additions. Only original calls can serve as anchors."""
    if not views or not len(times) or not calls:
        return list(calls)
    # Compare the two timing passes for the same player before pooling views.
    sides = np.mean([m[:, :, :2].min(2) for m, x, z in views], axis=0)
    swing = sides.max(1)
    if not swing.any():
        return list(calls)
    ball = np.mean([x[:, 0] for m, x, z in views], axis=0)
    contact, bounce, prep = np.mean([z for m, x, z in views], axis=0).T

    def window(t, w):
        a, b = times.searchsorted([t - w, t + w])
        return slice(a, b)

    def snap(t):
        i = int(clock.searchsorted(t))
        return float(min(clock[max(i - 1, 0) : i + 1], key=lambda x: abs(x - t)))

    def peak(x, t, dt):
        return x[window(t, dt)].max(initial=0)

    def centroid(t, dt):
        w = window(t, dt)
        weight = contact[w] * ball[w]
        return float(np.average(times[w], weights=weight)) if weight.sum() else t

    original = np.array([t for t, p in calls])
    output = list(calls)
    taken = set()
    remove = set()
    # A weak preparation or bounce can survive alongside the actual contact.
    # Recenter the survivor only when both heads agree and spacing is safe.
    for j, (t, u) in enumerate(itertools.pairwise(original)):
        if u - t >= MIN_GAP or j in taken:
            continue
        if (
            peak(contact, t, 0.067) < 0.4
            and peak(bounce, t, 0.067) > 0.6
            and peak(prep, t, 0.067) > 0.75
            and peak(contact, u, 0.067) > 0.75
            and peak(swing, u, 0.067) > 0.65
        ):
            remove.add(j)
            new = snap(centroid(u, 0.15))
            if (
                abs(new - u) > 1e-4
                and (j == 0 or original[j - 1] + MIN_GAP <= new)
                and (j + 2 == len(original) or new + MIN_GAP <= original[j + 2])
            ):
                output[j + 1] = (new, calls[j + 1][1])
            taken.add(j + 1)

    def clear(t, skip=None):
        return all(
            abs(t - u) >= MIN_GAP
            for i, (u, _) in enumerate(output)
            if i != skip and i not in remove
        )

    # Consider strong local maxima first. The time offset between a swing
    # and a ball event can be larger than the width of either peak.
    for i in np.argsort(-swing, kind="stable"):
        if swing[i] < threshold:
            break
        u = times[i]
        if swing[i] < peak(swing, u, 0.25):
            continue
        w = window(u, 0.18)
        hit_peak, phase_peak = ball[w].max(), contact[w].max()
        if phase_peak < 0.4 or hit_peak < 0.15:
            continue
        j = int(np.argmin(abs(original - u)))
        if abs(original[j] - u) > 0.5:
            if (
                not recover
                or phase_peak < 0.45
                or (hit_peak < 0.3 and phase_peak < 0.7)
            ):
                continue
            # Require an existing call with evidence of an opposing swing.
            other = 1 - int(sides[i].argmax())
            if not any(
                0.7 < abs(u - o) < 2.5 and peak(sides[:, other], o, 0.2) >= 0.5
                for n, o in enumerate(original)
                if n not in remove
            ):
                continue
            new = snap(
                (u + times[w][contact[w].argmax()] + times[w][ball[w].argmax()]) / 3
            )
            if clear(new):
                output.append((new, float((swing[i] + phase_peak + hit_peak) / 3)))
            continue
        if j in taken or j in remove or swing[i] < 0.75:
            continue
        old = original[j]
        distance = abs(u - old)
        if not 0.1 <= distance <= MIN_GAP:
            continue
        strength = peak(ball, old, 0.06)
        motion = peak(swing, old, 0.05)
        center = centroid(u, 0.18)
        # Limit small corrections to 50 ms. A bigger move needs weak
        # measured motion at the old call and stronger evidence at the new one.
        if motion <= 0:
            continue
        if distance <= 0.20:
            if (
                strength >= 0.5
                or phase_peak < 0.65
                or abs(center - old) < 0.05
                or swing[i] - motion < 0.2
            ):
                continue
            new = snap(old + np.clip((center + u) / 2 - old, -0.05, 0.05))
        else:
            if motion >= 0.3 or (distance > 0.35 and peak(swing, old, 0.1) >= 0.1):
                continue
            preparation = u > old and peak(prep, old, 0.15) > 0.5
            if (strength >= 0.6 or distance > 0.35) and not preparation:
                continue
            new = snap(0.75 * u + 0.25 * center if preparation else (old + u) / 2)
        if clear(new, j):
            output[j] = (new, calls[j][1])
            taken.add(j)
    return sorted(pair for j, pair in enumerate(output) if j not in remove)
