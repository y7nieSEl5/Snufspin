"""A100 triplet inference microbenchmark including fixed-size batch upload and top-k."""

import time
from pathlib import Path
import numpy as np
import torch
from rescan import infer, load

if __name__ == "__main__":
    net = (
        load(Path.home() / "Projects/snufspin-tracker-benchmark/upstream")
        .half()
        .to(memory_format=torch.channels_last)
    )
    print(torch.cuda.get_device_name())
    rng = np.random.default_rng(517)
    for n in [24, 1, 3, 4, 9, 13, 26]:
        inputs = rng.integers(0, 256, size=(n * 3, 288, 512, 3), dtype=np.uint8)
        for _ in range(3):
            infer(net, inputs)
        timings = []
        for _ in range(12):
            t = time.perf_counter()
            infer(net, inputs)
            timings.append((time.perf_counter() - t) * 1000)
        print(
            n,
            round(float(np.median(timings)), 2),
            round(float(np.median(timings)) / n, 2),
            flush=True,
        )
