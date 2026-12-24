"""Generate and compare fixed 150 ms Python/Rust numerical refiner cases."""

import argparse
import json
from pathlib import Path

import numpy as np

from .benchmark import cohort, config
from .fit import IncomingProblem, fit_tracks, select


def generate(examples, output):
    fixtures = []
    for row, _, _ in cohort(examples, "test", max_shots=12):
        for clock in ("exact", "jitter"):
            mark = row["marks"][clock]
            problem = IncomingProblem(row, mark, config())
            _, chosen = select(row["outgoing"]["clean"], mark["time_s"], "150",
                               row["camera"]["image_size_px"][0])
            fits, _ = fit_tracks(row, problem, problem.hard_contact(), chosen)
            shared = fits["shared"]
            target = None
            if shared.status == "accepted":
                p, v = shared.incoming.at(shared.time)
                target = dict(time_s=float(shared.time), contact_m=p.tolist(),
                              incoming_velocity_m_s=v.tolist(),
                              outgoing_velocity_m_s=shared.rebound.velocity.tolist())
            fixtures.append(dict(camera=row["camera"], span=row["supported"]["span"],
                                 controls=row["supported"]["controls"], detections=row["detections"],
                                 confidence=row["confidence"], selected=chosen, mark=mark,
                                 spin=row["spin_predicted"], clock=clock, expected=target))
    output.write_text(json.dumps(fixtures, allow_nan=False) + "\n")


def compare(fixtures, rust):
    cases, actual = (json.loads(p.read_text()) for p in (fixtures, rust))
    assert len(cases) == len(actual)
    both = [(x["expected"], y["fit"]) for x, y in zip(cases, actual)
            if x["expected"] is not None and "fit" in y]
    metrics = {}
    for field in ("contact_m", "incoming_velocity_m_s", "outgoing_velocity_m_s", "time_s"):
        errors = [np.linalg.norm(np.asarray(a[field])-b[field]) for a, b in both]
        metrics[field] = dict(median=float(np.median(errors)), max=float(np.max(errors))) if errors else {}
    report = dict(cases=len(cases), both=len(both),
                  python_accepted=sum(c["expected"] is not None for c in cases),
                  rust_accepted=sum("fit" in y for y in actual),
                  absolute_difference=metrics,
                  contact_within_5_cm=sum(1 for a, b in both
                                          if np.linalg.norm(np.asarray(a["contact_m"])-b["contact_m"]) < .05))
    print(json.dumps(report, indent=2, allow_nan=False))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    make = sub.add_parser("generate")
    make.add_argument("examples", type=Path)
    make.add_argument("fixture", type=Path)
    score = sub.add_parser("compare")
    score.add_argument("fixture", type=Path)
    score.add_argument("rust", type=Path)
    args = parser.parse_args()
    if args.command == "generate":
        generate(args.examples, args.fixture)
    else:
        compare(args.fixture, args.rust)


if __name__ == "__main__":
    main()
