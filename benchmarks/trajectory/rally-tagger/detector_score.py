"""Score a frozen replay. Separate visible-ball checks from reviewed hit results."""

import csv
import json
import math
from pathlib import Path
from statistics import median

from score import index, match_pairs, read_rows


def read(path):
    return json.loads(path.read_text())


def visible(root):
    errors = {name: [] for name in ("wasb", "rv", "rv_delayed")}
    files = sorted(root.glob("*.labels.csv"))
    if len(files) != 8:
        raise ValueError("Expected eight broadcast excerpts")
    for file in files:
        key = file.name.removesuffix(".labels.csv")
        w = read(root / (key + ".json"))
        rv = read(Path("cache", key + ".json"))
        if w["video_sha256"] != rv["video_sha256"] or len(rv["blobs"]) != w["frame_count"]:
            raise ValueError("Different ball clips")
        points = {a["frame"]: (a["x_px"], a["y_px"]) for a in w["ball_track"]
                  if a["x_px"] is not None and a["provenance"] == "measured"}
        with file.open() as stream:
            labels = list(csv.DictReader(stream))
        if len(labels) != w["frame_count"]:
            raise ValueError("Missing source frames")
        for i, row in enumerate(labels):
            if int(Path(row["file name"]).stem) != i:
                raise ValueError("Label clock mismatch")
            if row["visibility"].strip() != "1":
                continue
            xy = [float(row[k]) for k in ("x-coordinate", "y-coordinate")]
            best = [frame[0][:2] if frame else None for frame in
                    (rv["blobs"][i], rv["blobs"][max(0, i - 1)])]
            for name, pt in zip(errors, [points.get(i), *best], strict=True):
                errors[name].append(math.dist(xy, pt) if pt else math.inf)
    return {k: dict(visible=len(e), within12=sum(v <= 12 for v in e),
                    absent=e.count(math.inf), median_px=round(median(list(filter(math.isfinite, e))), 2),
                    unique12=sum(a <= 12 < b for a, b in zip(e, errors["rv" if k == "wasb" else "wasb"])))
            for k, e in errors.items()}


def score(row, calls):
    truth = row["hits_s"]
    pred = sorted(t for t in calls if all(abs(t - u) > 0.1 for u in row.get("approx_s", [])))
    paired = dict(match_pairs(truth, pred, 0.1))
    return dict(matches=len(paired), extras=len(pred) - len(paired),
                tight=len(match_pairs(truth, pred, 0.05)),
                missed=[t for i, t in enumerate(truth) if i not in paired],
                unmatched=[t for i, t in enumerate(pred) if i not in paired.values()])


def summarize(labels, keys):
    control = read(Path(__file__).with_name("reacquire-results.json"))["clips"]
    if len(set(keys)) != len(keys) or set(keys) != {k for k in control if k[0] in "bcu"}:
        raise ValueError("Expected the original review set")
    clips = {}
    for key in keys:
        row = labels[key]
        trial = read(Path("calls", key + ".json"))
        stats = {arm: score(row, calls["final"]) for arm, calls in trial.items()}
        for arm in ("wasb", "rv", "pool"):
            for step in ("raw", "refined"):
                stats[arm + "_" + step] = score(row, trial[arm][step])
        old = control[key]["combined"]
        base = stats["wasb"]
        if len(row["hits_s"]) != control[key]["marks"]:
            raise ValueError(f"Different mark count on {key}")
        frozen = set(trial["wasb"]["final"])
        if any(not frozen <= set(r["final"]) for a, r in trial.items() if a.startswith("aux_")):
            raise ValueError(f"Modified prior calls on {key}")
        if any(base[n] != old[m] for n, m in (("matches", "matches"), ("extras", "extras"),
                                             ("tight", "matched50"))):
            raise ValueError(f"Control mismatch on {key}")
        for result in stats.values():
            result["gained"] = sorted(set(base["missed"]) - set(result["missed"]))
            result["lost"] = sorted(set(result["missed"]) - set(base["missed"]))
        clips[key] = dict(marks=len(row["hits_s"]), results=stats)
    return clips


def totals(clips, prefix):
    selected = [c for k, c in clips.items() if k.startswith(prefix)]
    output = {"marks": sum(c["marks"] for c in selected)}
    for arm in selected[0]["results"]:
        rows = [c["results"][arm] for c in selected]
        output[arm] = {k: sum(r[k] for r in rows) for k in ("matches", "extras", "tight")}
        output[arm].update({k: sum(len(r[k]) for r in rows) for k in ("gained", "lost")})
    return output


if __name__ == "__main__":
    reviews = ("C/review-86/hits.jsonl", "B/review-28/primary-marks.jsonl",
               "U/review-29/assisted/marks.jsonl")
    labels = index(r for f in reviews for r in read_rows(Path("..", f)))
    labels["c4"]["hits_s"].remove(51.072856)
    clips = summarize(labels, Path("../keys").read_text().split())
    groups = {"all": "", "c": "c", "c4": "c4", "earlier": ("b", "u")}
    result = dict(visible=visible(Path("grid")),
                  totals={k: totals(clips, v) for k, v in groups.items()}, clips=clips)
    with Path("detector-results.csv").open("w", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(["clip", "variant", "marks", "matches", "extras", "tight", "gained", "lost"])
        for key, data in sorted(clips.items()):
            for arm, vals in data["results"].items():
                writer.writerow([key, arm, data["marks"], vals["matches"], vals["extras"],
                                 vals["tight"], len(vals["gained"]), len(vals["lost"])])
    Path("scores.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
