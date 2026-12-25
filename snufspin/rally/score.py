import json


def read_rows(path):
    with path.open() as stream:
        for line in stream:
            yield json.loads(line)
