import json
import math


def distinct(blobs, size):
    # Collapse repeated observations of one blob from overlapping detector windows.
    result = []
    for x, y, s in sorted(blobs, key=lambda b: -b[2]):
        if (
            0 <= x < size[0]
            and 0 <= y < size[1]
            and all(math.dist((x, y), p[:2]) >= 8 for p in result)
        ):
            result.append([x, y, s])
    return result


def write(path, rows):
    with path.open("x") as out:
        for row in rows:
            print(json.dumps(row, allow_nan=False), file=out)
