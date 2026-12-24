"""Paired frozen hit deltas. Run after both full-clip replays."""

import csv
from pathlib import Path
from audit import read


def main():
    fields = [
        "group",
        "arm",
        "matched",
        "extras",
        "gained",
        "lost",
        "new_marks",
        "lost_marks",
    ]
    with open("events.csv", "w", newline="") as f:
        out = csv.DictWriter(f, fields)
        out.writeheader()
        for group, keys, reference in (
            ("D", ("d1", "d2", "d4"), (11, 5)),
            ("E1", ("e1",), (13, 0)),
        ):
            data = {}
            for k in keys:
                roi = read(Path(k + ".events.json"))
                grid = read(Path("field") / (k + ".events.json"))
                assert roi["control"] == grid["control"]
                data[k] = dict(roi, **grid)
            for arm in data[keys[0]]:
                gained = []
                lost = []
                hits = extras = 0
                for k, arms in data.items():
                    r = arms[arm]
                    before = set(arms["control"]["missed"])
                    after = set(r["missed"])
                    gained.extend(f"{k}/{t:.3f}" for t in sorted(before - after))
                    lost.extend(f"{k}/{t:.3f}" for t in sorted(after - before))
                    hits += r["matches"]
                    extras += r["extra"]
                if arm == "control":
                    assert (hits, extras) == reference
                assert hits == reference[0] + len(gained) - len(lost)
                out.writerow(
                    dict(
                        group=group,
                        arm=arm,
                        matched=hits,
                        extras=extras,
                        gained=len(gained),
                        lost=len(lost),
                        new_marks=" ".join(gained),
                        lost_marks=" ".join(lost),
                    )
                )


if __name__ == "__main__":
    main()
