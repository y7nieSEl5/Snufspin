"""Exercise the normal Rust infer command on the same shot with a truncated rebound."""
import argparse
import json
from pathlib import Path
import subprocess
import tempfile

import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("binary", "checkpoint", "heads", "data"):
        parser.add_argument(arg, type=Path)
    args = parser.parse_args()
    model = json.loads(args.heads.read_text())
    # Exercise the full routing chain even if validation selected a simpler policy.
    model["preferred"] = "fitted"
    with (args.data / "test-features.jsonl").open() as features:
        row = next(r for r in map(json.loads, features) if r["features"] and r["features"]["velocities"])
    with (args.data / "test-inputs.jsonl").open() as inputs:
        shot = next(r["input"] for r in map(json.loads, inputs) if r["id"] == row["id"])
    with tempfile.TemporaryDirectory() as temp:
        root = Path(temp)
        weights = root / "weights.json"
        weights.write_text(json.dumps(model))
        def infer(x):
            request, output = root / "input.json", root / "result.json"
            request.write_text(json.dumps(x))
            subprocess.run([args.binary.resolve(), "infer", args.checkpoint, request, output,
                            "--spin-classifier", weights], check=True)
            return json.loads(output.read_text())["spin_class"]
        full = infer(shot)
        assert full["source"] == "fitted"
        f = row["features"]
        x = np.array(f["incoming"] + f["rebound"] + f["velocities"])
        h = model["fitted"]
        logits = h["weights"] @ ((x - h["mean"]) / h["scale"]) + h["bias"]
        prob = np.exp(logits - logits.max())
        # Single-shot versus padded batch floating-point agreement.
        np.testing.assert_allclose(full["probabilities"], prob / prob.sum(), atol=1e-3, rtol=0)
        fallback = infer(dict(shot, outgoing_detections=[], bounce=None))
        assert fallback["source"] == "incoming"
        for n in (0, 1, 2):
            result = infer(dict(shot, outgoing_detections=shot["outgoing_detections"][:n]))
            assert result == fallback, (n, fallback, result)
    print(f"{row['id']}: full fitted head and scorer agree; 0, 1 and 2 points match incoming exactly")


if __name__ == "__main__":
    main()
