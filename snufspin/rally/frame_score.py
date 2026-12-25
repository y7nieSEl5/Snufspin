import bisect

NMS_SECONDS = (0.18, 0.09, 0.16)


def peaks(row, k, threshold):
    # Mirrors the local-maximum suppression in the Rust default decoder.
    times = row["frame_times_s"]
    prob = [x[k] for x in row["probabilities"]]
    indices = sorted(
        (
            i
            for i, p in enumerate(prob)
            if p >= threshold
            and (i == 0 or p > prob[i - 1])
            and (i + 1 == len(prob) or p >= prob[i + 1])
        ),
        key=lambda i: (-prob[i], i),
    )
    accepted = []
    for i in indices:
        t = times[i]
        j = bisect.bisect_left(accepted, (t,))
        if all(abs(t - a) >= NMS_SECONDS[k] - 1e-6 for a, _ in accepted[max(0, j - 1) : j + 1]):
            accepted.insert(j, (t, prob[i]))
    return accepted
