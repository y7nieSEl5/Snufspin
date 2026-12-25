"""Run stages in separate processes to release GPU memory between models."""

import os
import subprocess
import sys
from pathlib import Path

from ..handedness import add_hand_arguments, pick_hands
from ..tracking import file_sha256

PACKAGE = Path(__file__).resolve().parent
ROOT = PACKAGE.parents[1]


def add_command(commands):
    p = commands.add_parser("analyze-rally", help="analyze and render one fixed-camera recording")
    p.add_argument("video", type=Path)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--radial", action="store_true", help="estimate mild radial distortion and rectify before tracking")
    p.add_argument("--geocalib", type=Path, default=os.getenv("RALLY_GEOCALIB") or None,
                   help="override RALLY_GEOCALIB (defaults to pinhole.tar or distorted.tar with --radial)")
    add_hand_arguments(p)
    p.add_argument("--pick-hands", action="store_true",
                   help="show player photos and prompt for racket hands after tracking")
    for option, env, default in [
        ("upstream", "RALLY_UPSTREAM", "data/upstream"),
        ("pose", "RALLY_POSE", "data/yolo11m-pose.pt"),
        ("impact", "RALLY_IMPACT", "data/impact"),
        ("binary", "RALLY_BINARY", "rust/shot-model/target/release/snufspin-shot"),
        ("events", "HAND_TOSS_MODEL", "outputs/hand-toss-net-01/frozen-model"),
        ("stage2", "STAGE2_MODEL", "data/stage2"),
    ]:
        p.add_argument(
            "--" + option,
            type=Path,
            default=os.getenv(env) or ROOT / default,
            help=f"override {env} (default {default})",
        )


def verify(folder, manifest):
    for line in manifest.read_text().splitlines():
        digest, name = line.split(maxsplit=1)
        if file_sha256(folder / name) != digest:
            raise ValueError(f"Checkpoint digest mismatch: {folder / name}")


def run(args):
    video = args.video.resolve(strict=True)
    work = args.output.resolve()
    if work.exists():
        raise FileExistsError(f"Run directory already exists: {work}")
    checkpoint = "distorted.tar" if args.radial else "pinhole.tar"
    upstream, pose, impact, binary, events, stage2, geo = [
        path.resolve(strict=True)
        for path in (
            args.upstream,
            args.pose,
            args.impact,
            args.binary,
            args.events,
            args.stage2,
            args.geocalib or ROOT / "data/calibration-models/hub/geocalib" / checkpoint,
        )
    ]
    for path in (
        impact / "native/rank.pt",
        impact / "rank/rank.pt",
        upstream / "wasb/src",
        upstream / "fpfilter/pretrained_weights/wasb_tennis_best.pth.tar",
        ROOT / "data/tennis-court/texflip/LETR/src",
        ROOT / "data/tennis-court/letr_best_checkpoint.pth",
    ):
        path.resolve(strict=True)
    verify(events, PACKAGE / "hand_toss.sha256")
    verify(stage2, PACKAGE / "stage2.sha256")
    env = dict(
        os.environ, PYTHONDONTWRITEBYTECODE="1", OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="2"
    )
    env["PYTHONPATH"] = os.pathsep.join(
        filter(
            None, [str(ROOT), str(ROOT / "data/calibration-models/GeoCalib"), env.get("PYTHONPATH")]
        )
    )

    def invoke(*argv, cwd=ROOT, stdout=None):
        subprocess.run([sys.executable, "-m", *argv], env=env, cwd=cwd, stdout=stdout, check=True)

    work.mkdir()
    raw = work / "raw/match"
    raw.mkdir(parents=True)
    clip = raw / ("distorted.mp4" if args.radial else "clip.mp4")
    report = raw / ("distorted.json" if args.radial else "camera.json")
    invoke("snufspin.rally.runner", "encode", video, clip)
    with report.open("x") as camera:
        invoke(
            "snufspin",
            "calibrate-court",
            clip,
            "--device",
            "cuda",
            *(["--radial"] if args.radial else []),
            "--geocalib-weights",
            geo,
            "--review-dir",
            work / "review",
            stdout=camera,
        )
    if args.radial:
        invoke("snufspin.rally.rectify_rally", raw)
    invoke("snufspin.rally.runner", "capture", raw, upstream, pose, impact)
    if args.pick_hands:
        import json
        pick_hands(args, raw / "clip.mp4", json.loads((raw / "match-30.jsonl").read_text()),
                   work / "players.jpg", json.loads((raw / "cal.json").read_text()))
    flags = []
    for side, hand in (("near", args.near_hand), ("far", args.far_hand)):
        if hand:
            flags.extend([f"--{side}-hand", hand])
    for player, hand in args.player_hand:
        flags.extend(["--player-hand", f"{player}={hand}"])
    cache = work / "hit-cache"
    cache.mkdir()
    invoke("snufspin.rally.runner", "events", work, events, upstream, cwd=cache)
    invoke(
        "snufspin.rally_pipeline",
        work,
        "match",
        work / "analysis",
        binary,
        stage2,
        *flags,
    )


if __name__ == "__main__":
    paths = list(map(Path, sys.argv[2:]))
    if sys.argv[1] == "encode":
        from .encode import convert

        convert(["-xerror", "-i", str(paths[0])], paths[1], 1920, 1088, 17)
    elif sys.argv[1] == "capture":
        from .capture_rally import capture

        capture(*paths)
    elif sys.argv[1] == "events":
        from .hybrid_infer import infer

        infer(*paths, keys=["match"])
    else:
        raise SystemExit("Unknown rally stage")
