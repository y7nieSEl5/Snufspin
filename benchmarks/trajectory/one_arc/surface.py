"""Replay the four B2 boundary hits through the same checkpoint for every arm."""
import csv
import json
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory


def run(binary, checkpoint, shots):
    arms = dict(default=[], weak=["--forward-sigma", "100"], loose=["--forward-sigma", "2.8"],
                grip=["--friction", "0.8"], restitution=["--tangential-restitution", "0.2"],
                combined=["--forward-sigma", "2.8", "--friction", "0.8",
                          "--tangential-restitution", "0.2"])
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(["arm", "id", "method", "neural_top", "rpm", "sigma", "speed_kmh"])
    with TemporaryDirectory() as tmp:
        src = Path(tmp)/"selected.jsonl"
        src.write_text("".join(line for line in Path(shots).read_text().splitlines(True)
                               if json.loads(line)["id"] in {f"b2-{i:04}" for i in (2,4,9,12)}))
        for arm, flags in arms.items():
            dest = Path(tmp)/arm
            subprocess.run([binary, "infer-real-physics", checkpoint, src, dest, *flags], check=True)
            for r in map(json.loads, dest.read_text().splitlines()):
                spin = r["spin"]
                writer.writerow([arm, r["id"], r["method"], r["neural_spin_rad_s"][0],
                                 spin["rpm"], spin.get("sigma_top_rad_s"), r["speed_kmh"]])


if __name__ == "__main__":
    run(*sys.argv[1:])
