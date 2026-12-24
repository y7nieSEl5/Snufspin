"""Build a small, reproducible sample from byte ranges of the public AD tar."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from io import BytesIO
from pathlib import Path
import re
import subprocess
import tarfile
from tempfile import TemporaryDirectory

import numpy as np


REVISION = "6a37683d67e812cf50803c13e210a21a7bd024c5"
URL = f"https://huggingface.co/datasets/XSpaceCoderX/AD-Trajectories/resolve/{REVISION}/dataset.tar"
ARCHIVE_BYTES = 17_907_937_280
BLOCK = 512
CHUNK = 1024 * 1024
FIELDS = {"times", "positions", "velocities", "bounces"}


def tar_arrays(data, fields=FIELDS):
    """Read complete, checksum-valid NPY members from a block-aligned tar range."""
    offset = 0
    while offset + BLOCK <= len(data):
        header = data[offset:offset + BLOCK]
        offset += BLOCK
        if header[257:262] != b"ustar":
            continue
        try:
            entry = tarfile.TarInfo.frombuf(header, "utf-8", "strict")
        except tarfile.HeaderError:
            continue
        end = offset + entry.size
        parts = entry.name.split("/")[-5:]
        field = Path(parts[-1]).stem
        if (end <= len(data) and len(parts) == 5 and parts[-2].startswith("trajectory_")
                and entry.isfile() and field in fields and parts[-1] == field + ".npy"):
            shot = "/".join(parts[:-1])
            yield shot, field, np.load(BytesIO(data[offset:end]), allow_pickle=False)
        offset += (entry.size + BLOCK - 1) // BLOCK * BLOCK


def read_range(cache, start):
    last = start + CHUNK - 1
    path = cache / f"{start}.bin"
    if path.exists() and path.stat().st_size == CHUNK:
        return path.read_bytes()
    with TemporaryDirectory(dir=cache) as temporary:
        payload = Path(temporary) / "payload"
        headers = Path(temporary) / "headers"
        subprocess.run([
            "curl", "--fail", "--silent", "--show-error", "--location",
            "--retry", "4", "--retry-all-errors",
            "--max-time", "60", "--range", f"{start}-{last}", "--max-filesize", str(CHUNK),
            "--dump-header", str(headers), "--output", str(payload), f"{URL}?sample_range={start}",
        ], check=True)
        content_ranges = re.findall(rb"(?im)^content-range: bytes ([^\r\n]+)", headers.read_bytes())
        expected = f"{start}-{last}/{ARCHIVE_BYTES}".encode()
        if not content_ranges or content_ranges[-1] != expected or payload.stat().st_size != CHUNK:
            raise ValueError(f"unexpected byte range for archive offset {start}")
        payload.replace(path)
    return path.read_bytes()


def sample(destination, starts, workers, stroke=None):
    cache = destination / "ranges"
    cache.mkdir(parents=True, exist_ok=True)
    shots = {}
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for data in pool.map(lambda start: read_range(cache, start), starts):
            for shot, field, array in tar_arrays(data):
                if stroke is None or shot.split("/", 1)[0] == stroke:
                    shots.setdefault(shot, {})[field] = array
    complete = {shot: fields for shot, fields in shots.items() if fields.keys() == FIELDS}
    output = destination / "flights"
    output.mkdir(exist_ok=True)
    for shot, arrays in complete.items():
        file = output / f"{shot.replace('/', '__')}.npz"
        np.savez(file, shot=shot, **arrays)
    manifest = destination / "sample.txt"
    manifest.write_text(f"{REVISION}\n" + "\n".join(sorted(complete)) + "\n", encoding="utf-8")
    print(f"{len(complete)} complete trajectories from {len(starts)} one-MiB ranges")
    print(f"Sample manifest SHA-256 {sha256(manifest.read_bytes()).hexdigest()}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("destination", type=Path)
    parser.add_argument("--chunks", type=int, default=112)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--offsets", type=Path, help="File of explicit block-aligned byte offsets, one per line")
    parser.add_argument("--stroke", help="Keep only trajectories from this stroke")
    args = parser.parse_args()
    if args.offsets is not None:
        starts = [int(line) for line in args.offsets.read_text().splitlines()]
    else:
        starts = [(2 * i + 1) * ARCHIVE_BYTES // (2 * args.chunks * BLOCK) * BLOCK for i in range(args.chunks)]
        starts = [min(start, ARCHIVE_BYTES - CHUNK) for start in starts]
    if not starts or len(set(starts)) != len(starts) or any(
        start % BLOCK != 0 or not 0 <= start <= ARCHIVE_BYTES - CHUNK for start in starts
    ):
        parser.error("expected distinct block-aligned offsets within the archive")
    sample(args.destination, starts, args.workers, args.stroke)
