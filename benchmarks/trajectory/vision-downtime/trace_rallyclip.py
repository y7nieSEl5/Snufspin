"""Optional RallyClip rerun. Observe player slots and scores without altering decoding."""

from functools import wraps
import sys
from unittest.mock import patch

import numpy as np
from cli import main
from preprocessing.data_preprocessor import DataPreprocessor
from rallyclip_engine.models import HeatmapHybridModel

slots = []
original_slots = DataPreprocessor.iter_slot_players
original_post = HeatmapHybridModel.postprocess


@wraps(original_slots)
def trace_slots(*args, **kwargs):
    for status, players in original_slots(*args, **kwargs):
        if status >= 0:
            slots.append([players.get(k) is not None for k in ("near", "far")])
        yield status, players


@wraps(original_post)
def trace_output(self, tracks):
    score = np.asarray(tracks[0]).reshape(-1)
    if len(slots) != len(score) or not np.all(np.isfinite(score)):
        raise ValueError("Invalid activity trace")
    np.savez(trace_file, slots=slots, activity=score, fps=self.request.fps)
    return original_post(self, tracks)


if __name__ == "__main__":
    trace_file = sys.argv.pop(1)
    with patch.object(DataPreprocessor, "iter_slot_players", trace_slots), \
            patch.object(HeatmapHybridModel, "postprocess", trace_output):
        raise SystemExit(main())
