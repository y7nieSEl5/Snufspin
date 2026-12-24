"""Test late loss of observations without inventing a racket or net contact."""
import json
from pathlib import Path

from .evaluate import run
from .simulated import predict


def generate(root):
    for split in ["validation", "test"]:
        refs = json.loads((root/f"{split}-reference.json").read_text())
        with open(root/f"{split}-inputs.jsonl") as stream:
            for row in map(json.loads, stream):
                uid, inputs = row["id"], row["input"]
                ref = refs[uid[:-2]]
                if "bounce_s" not in ref:
                    continue
                end = ref["bounce_s"]-.1
                for key in ["score_frames", "detections"]:
                    inputs[key] = [d for d in inputs[key] if d["time_s"] <= end]
                inputs["duration_s"] = end
                if len(inputs["detections"]) >= 4:
                    yield uid, inputs, [], ref["time_s"], ref["xyz_m"], split


if __name__ == "__main__":
    import sys
    root, binary, model = sys.argv[1:]
    cases = list(generate(Path(root)))
    fits = predict([(c[0], c[1]) for c in cases], binary, model, "cut")
    run([(k, inp, fits[k], *rest) for k, inp, *rest in cases
         if fits[k]["method"] == "one_arc_spline"], "cut.csv")
