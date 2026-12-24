"""Regression checks for the four reviewed clips, using v1 frozen detector exports."""

import json
import sys
from pathlib import Path


def rows(path):
    with path.open() as stream:
        return {r["id"]: r for r in map(json.loads, stream)}


def check(reference, current, *, openers=False):
    fits, calls = {}, {}
    for key in ("g1", "g2", "b1", "b2"):
        old, new = reference / key, current / key
        baseline = json.loads((old / "events.jsonl").read_text())
        replay = json.loads((new / "events.jsonl").read_text())
        assert replay["video_sha256"] == baseline["video_sha256"], key
        assert replay["keep_s"] == baseline["keep_s"], key
        detector = [(e["id"], e["time_s"]) for e in baseline["detector_hits"]]
        assert detector == [(e["id"], e["time_s"]) for e in replay["detector_hits"]], key
        events = replay["hits"]
        assert detector == [(e["id"], e.get("opening_check", {}).get("toss_s", e["time_s"]))
                            for e in events if not e.get("recovered")], key
        physics = rows(new / "physics.jsonl")
        assert set(physics) == set(rows(new / "shots.jsonl")) == {e["id"] for e in events}
        for e in events:
            uid = e["id"]
            f = physics[uid]
            if f["method"] == "unresolved":
                assert not f["samples"] and f["speed_kmh"] is None, uid
            if e.get("net_terminated") or f["method"] == "unresolved":
                assert f["landing_m"] is None and f["spin"]["rpm"] is None, uid
            if f["method"] == "one_arc_spline":
                assert f["reason"] == "no_bounce_detected", uid
            if f["samples"]:
                assert 0 <= f["samples"][0]["position_m"][2] <= 4, uid
            calls[uid], fits[uid] = e, f

    for uid in ("b1-0001", "b1-0004", "b1-0007", "b1-0012", "b2-0008", "b2-0011"):
        assert fits[uid]["classification"]["family"] == "serve", uid
    assert fits["b1-0005"]["classification"]["wing"] == "forehand"
    assert fits["g1-0013"]["classification"]["family"] == "volley"
    assert calls["g1-0016"]["net_terminated"]
    assert fits["g1-0016"]["classification"]["family"] == "volley"
    for uid in ("g1-0024", "g1-0025"):
        assert fits[uid]["classification"]["wing"] == "backhand", uid
    assert fits["g2-0002"]["method"] == "unresolved"
    assert calls["b2-0017"]["direction"] == "incoming_to_far"
    assert any(e.get("recovered") and e["id"].startswith("b2-") and abs(e["time_s"]-71.85) < .01
               for e in calls.values())
    if openers:
        changed = [uid for uid, e in calls.items() if e.get("confirmed_serve")]
        assert len(changed) == 2, changed
        first, second = sorted(changed, key=lambda uid: calls[uid]["time_s"])
        assert first.startswith("b2-") and abs(calls[first]["time_s"]-.85) < .01
        assert calls[first]["net_terminated"] and fits[first]["speed_kmh"] is None
        assert second == "b2-0001" and abs(calls[second]["time_s"]-15.733) < .01
        assert abs(calls[second]["opening_check"]["toss_s"]-14.65) < .01
        assert fits[second]["method"] == "two_arc_ode"
        assert fits[second]["speed_kmh"] >= 60
        assert all(fits[uid]["classification"]["family"] == "serve" for uid in changed)
    print(len(calls), "contacts checked")


if __name__ == "__main__":
    check(Path(sys.argv[1]), Path(sys.argv[2]), openers="--openers" in sys.argv[3:])
