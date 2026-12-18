"""Local, prediction-blind annotation of full clips and optional WASB onset verification."""
import argparse
import hashlib
import json
import mimetypes
import os
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import re
import subprocess
import tempfile
from threading import Lock
from urllib.parse import urlsplit
from urllib.request import urlopen
import webbrowser

from pilot import reviewed_labels

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
CLIPS = {"mar4": "Mar 4", "oct2": "Oct 2", "mar9": "Mar 9"}
PHASES = {"live", "dead"}
EVENTS = {"hit", "bounce", "net", "note"}
STROKES = {"", "Serve", "Forehand", "Backhand", "Volley", "Overhead", "Other"}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def atomic_write(path, data):
    with tempfile.NamedTemporaryFile("w", dir=path.parent, delete=False) as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())
    os.replace(f.name, path)


def pilot_directory():
    candidates = [ROOT]
    # A worktree can reuse the main checkout's existing multi-GB pilot cache.
    if (ROOT / ".git").is_file():
        common = subprocess.check_output(
            ["git", "-C", str(ROOT), "rev-parse", "--path-format=absolute", "--git-common-dir"],
            text=True).strip()
        candidates.append(Path(common).parent)
    for root in candidates:
        pilot = root / "outputs/caltennis-pilot"
        if all((pilot / name / "clean.mp4").is_file() for name in CLIPS):
            return pilot
    raise ValueError("Supply --pilot pointing to the directory containing mar4, oct2 and mar9")


def make_video(source, video, times):
    # The lossless source uses High 4:4:4 Predictive, unsupported by some browsers.
    # Short keyframe intervals and no B frames make scrubbing cheap and verifiable.
    temp = video.with_suffix(".tmp.mp4")
    print(f"Preparing {source.parent.name} for playback…", flush=True)
    subprocess.run([
        "ffmpeg", "-v", "error", "-nostdin", "-y", "-i", str(source), "-map", "0:v:0",
        "-an", "-c:v", "libx264", "-profile:v", "high", "-pix_fmt", "yuv420p",
        "-preset", "veryfast", "-crf", "16", "-threads", "8", "-bf", "0", "-g", "15",
        "-fps_mode", "passthrough", "-movflags", "+faststart", str(temp)
    ], check=True)
    pts = subprocess.check_output([
        "ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "packet=pts_time",
        "-of", "csv=p=0", str(temp)
    ], text=True).splitlines()
    require(len(pts) == len(times) and all(abs(float(p) - t) < 0.0001 for p, t in zip(pts, times)),
            f"Playback timestamps differ from track for {source.parent.name}")
    temp.replace(video)


def prepare(pilot, directory):
    manifest = json.loads((HERE.parent / "pilot-flights.json").read_text())
    cache = directory / "video"
    cache.mkdir(exist_ok=True, parents=True)
    clips, videos = {}, {}
    for name, title in CLIPS.items():
        data = (pilot / name / "track.json").read_bytes()
        require(hashlib.sha256(data).hexdigest() == manifest[name]["track_sha256"],
                f"Wrong track for {name}")
        track = json.loads(data)
        times = track["timestamps_s"]
        digest = track["video_sha256"]
        video = cache / f"{name}-{digest[:16]}.mp4"
        if not video.exists():
            source = pilot / name / "clean.mp4"
            sha = hashlib.sha256()
            with source.open("rb") as f:
                for block in iter(lambda: f.read(1024 * 1024), b""):
                    sha.update(block)
            require(sha.hexdigest() == digest, f"Wrong source video for {name}")
            make_video(source, video, times)
        clips[name] = dict(title=title, times=times, video_sha256=digest)
        videos[name] = video
    return clips, videos


def load_batch(directory):
    clips, videos = {}, {}
    for key in ("train1", "train2", "train3", "train4", "val1", "test1", "test2"):
        clip = json.loads((directory / f"{key}.json").read_text())
        path = directory / f"{key}.mp4"
        digest = hashlib.sha256()
        with path.open("rb") as stream:
            for chunk in iter(lambda: stream.read(1 << 20), b""):
                digest.update(chunk)
        require(digest.hexdigest() == clip["proxy_sha256"], f"Review video mismatch for {key}")
        clip["title"] = key[:-1].title() + " " + key[-1]
        if key.startswith("test"):
            clip.pop("points")
        clips[key], videos[key] = clip, path
    return clips, videos


def blind_batch(directory):
    """Load only the expected proxies, never detections, labels or predictions."""
    keys = {'validation': ['v1','v2','v3','v4','v5'], 'test': ['t1','t2','t3'],
            'tripod': ['p1','p2','p3']}[directory.name]
    clips, videos = {}, {}
    for key in keys:
        info = json.loads((directory/f'{key}.json').read_text())
        path = directory/f'{key}.mp4'
        digest = hashlib.sha256()
        with path.open('rb') as stream:
            for block in iter(lambda: stream.read(1<<20), b''):
                digest.update(block)
        require(info['id']==key and digest.hexdigest()==info['proxy_sha256'],f'Proxy mismatch for {key}')
        times = info['times']
        require(len(times)>1 and times[0]==0 and all(a<b for a,b in zip(times,times[1:])), 'Invalid clock')
        clips[key] = dict(times=times,video_sha256=info['video_sha256'],title=key.upper(),independent=True)
        videos[key] = path
    return clips,videos


def review(name, draft, clip):
    """Validate drafts without treating a partial pass as ground truth."""
    require(isinstance(draft, dict) and type(draft.get("done")) is bool
            and isinstance(draft.get("marks"), list), f"Invalid draft for {name}")
    n = len(clip["times"])
    states = PHASES | ({"unknown"} if clip.get("independent") else set())
    seen, boundaries, events = set(), [], []
    for mark in draft["marks"]:
        require(isinstance(mark, dict), "Invalid annotation")
        frame, kind = mark.get("frame"), mark.get("kind")
        require(type(frame) is int and 0 <= frame < n and kind in states | EVENTS, "Invalid frame or kind")
        if clip.get("hits_only"):
            require(kind in ("hit", "note"), "Only hits and notes are in scope")
        key = (frame, "phase" if kind in states else kind)
        require(key not in seen, f"Duplicate {key[1]} on frame {frame}")
        seen.add(key)
        require(mark.get("side", "") in ("", "Near", "Far") and mark.get("stroke", "") in STROKES
                and type(mark.get("uncertain", False)) is bool
                and isinstance(mark.get("note", ""), str) and len(mark.get("note", "")) <= 1000,
                "Invalid annotation details")
        if kind in states:
            require(not clip.get("independent") or not mark.get("automatic"), "Set each state by hand")
            boundaries.append((frame, kind))
        else:
            events.append(mark)
    for event in events:
        if "onset" in event:
            onset = event["onset"]
            require(event["kind"] == "hit" and type(onset) is int
                    and event["frame"] <= onset < n and str(onset) in clip.get("points", {}),
                    "Choose a measured frame at or after contact")
            require(not any(e["kind"] == "hit" and event["frame"] < e["frame"] <= onset
                            for e in events), "Verified observation crosses another hit")
    if not draft["done"]:
        return None
    boundaries.sort()
    require(clip.get("hits_only") or (boundaries and boundaries[0][0] == 0), f"Set live play or downtime on frame 0 of {name}")
    events.sort(key=lambda e: e["frame"])
    hits = [e["frame"] for e in events if e["kind"] == "hit"]
    dead = [[f, end - 1] for (f, k), (end, _) in zip(boundaries, boundaries[1:] + [(n, None)])
            if k == "dead"]
    for f in hits:
        require(not any(a <= f <= b for a, b in dead), f"Hit on frame {f} is in downtime")
    ranges = {}
    if clip.get("independent"):
        for label in ("live", "unknown"):
            ranges[label+"_frames"] = [[f,end-1] for (f,k),(end,_) in
                                      zip(boundaries,boundaries[1:]+[(n,None)]) if k==label]
    return dict(**ranges, frames=[0, n - 1], hit_frames=hits, downtime_frames=dead,
                events=events, video_sha256=clip["video_sha256"])


class Session:
    def __init__(self, directory, clips):
        self.directory, self.clips = directory, clips
        self.path = directory / "session.json"
        self.lock = Lock()
        self.videos = {k: c["video_sha256"] for k, c in clips.items()}
        self.state = (json.loads(self.path.read_text()) if self.path.exists() else
                      dict(revision=0, videos=self.videos,
                           clips={k: dict(done=False, marks=[]) for k in clips}))
        if not self.path.exists() and self.assistance:
            self.state["assisted"] = self.assistance
        self.reviews(self.state)

    @property
    def assistance(self):
        return {k: c["assisted"] for k, c in self.clips.items() if c.get("assisted")}

    def reviews(self, state):
        require(state.get("assisted", {}) == self.assistance, "Wrong review mode or prediction file")
        require(state["videos"] == self.videos and state["clips"].keys() == self.clips.keys(),
                "Session does not match these videos")
        return {k: review(k, state["clips"][k], c) for k, c in self.clips.items()}

    def save(self, state, export=False):
        with self.lock:
            if state["revision"] != self.state["revision"]:
                raise FileExistsError("Another tab saved changes. Download your draft before reloading.")
            reviews = self.reviews(state)
            if export:
                require(all(reviews.values()), "Finish all clips to export")
                rows = [reviewed_labels(k, r, self.clips[k]["times"]) for k, r in reviews.items()]
                for row in rows:
                    k = row["id"]
                    if k in self.assistance:
                        reviews[k]["assisted"] = row["assisted"] = self.assistance[k]
                        scope = ["hits"] if self.clips[k].get("hits_only") else ["hits", "play_states"]
                        reviews[k]["scope"] = row["scope"] = scope
                    if self.clips[k].get("independent"):
                        times = self.clips[k]["times"]
                        for phase in ("live","unknown"):
                            row[phase+"_s"] = [[times[a], times[b+1] if b+1<len(times) else row["interval_s"][1]]
                                                for a,b in reviews[k][phase+"_frames"]]
                        row["video_sha256"] = reviews[k]["video_sha256"]
                        row["events"] = reviews[k]["events"]
                        row["approx_s"] = [times[e["frame"]] for e in row["events"]
                                           if e["kind"]=="hit" and e.get("uncertain")]
                atomic_write(self.directory / "reviewed.json", json.dumps(reviews, indent=2) + "\n")
                atomic_write(self.directory / "marks.jsonl", "".join(json.dumps(r) + "\n" for r in rows))
            else:
                state = dict(state, revision=state["revision"] + 1)
                atomic_write(self.path, json.dumps(state, indent=2) + "\n")
                self.state = state
            return dict(revision=self.state["revision"], reviews=reviews if export else None)


def byte_range(header, length):
    if not header:
        return 0, length
    match = re.fullmatch(r"bytes=(\d*)-(\d*)", header)
    require(match and any(match.groups()), "Invalid range")
    a, b = match.groups()
    start = int(a) if a else max(0, length - int(b))
    end = min(length, int(b) + 1) if a and b else length
    require(start < end, "Unsatisfiable range")
    return start, end


class Handler(BaseHTTPRequestHandler):
    def reply(self, data, status=200, content="application/json"):
        if not isinstance(data, bytes):
            data = json.dumps(data).encode()
        self.send_response(status)
        self.send_header("Content-Type", content)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(data)

    def video(self, path):
        length = path.stat().st_size
        header = self.headers.get("Range")
        try:
            start, end = byte_range(header, length)
        except ValueError:
            self.send_response(416)
            self.send_header("Content-Range", f"bytes */{length}")
            self.end_headers()
            return
        self.send_response(206 if header else 200)
        self.send_header("Content-Type", "video/mp4")
        self.send_header("Accept-Ranges", "bytes")
        self.send_header("Content-Length", str(end - start))
        if header:
            self.send_header("Content-Range", f"bytes {start}-{end - 1}/{length}")
        self.end_headers()
        if self.command == "HEAD":
            return
        try:
            with path.open("rb") as f:
                f.seek(start)
                while start < end:
                    chunk = f.read(min(end - start, 256 * 1024))
                    if not chunk:
                        break
                    self.wfile.write(chunk)
                    start += len(chunk)
        except (BrokenPipeError, ConnectionResetError):
            pass  # Scrubbing cancels the previous range request.

    def local(self):
        host = f"127.0.0.1:{self.server.server_port}"
        return self.headers.get("Host") == host and self.headers.get("Origin", "http://" + host) == "http://" + host

    def do_GET(self):
        if not self.local():
            return self.send_error(403)
        path = urlsplit(self.path).path
        if path == "/api/session":
            session = self.server.session
            return self.reply(dict(clips=session.clips, state=session.state))
        if path in ("/", "/app.js", "/style.css"):
            asset = HERE / "annotator" / (path[1:] or "index.html")
            return self.reply(asset.read_bytes(), content=mimetypes.guess_type(asset.name)[0])
        for name, video in self.server.videos.items():
            if path == f"/video/{name}.mp4":
                return self.video(video)
        self.send_error(404)

    do_HEAD = do_GET

    def do_POST(self):
        if not self.local() or self.headers.get_content_type() != "application/json":
            return self.send_error(403)
        if self.path not in ("/api/save", "/api/export"):
            return self.send_error(404)
        try:
            size = int(self.headers.get("Content-Length", "0"))
            require(0 < size <= 4_000_000, "Invalid session size")
            state = json.loads(self.rfile.read(size))
            self.reply(self.server.session.save(state, self.path == "/api/export"))
        except FileExistsError as exc:
            self.reply(dict(error=str(exc)), 409)
        except (ValueError, KeyError, AttributeError, TypeError) as exc:
            self.reply(dict(error=str(exc)), 400)
        except OSError as exc:
            self.reply(dict(error=f"Could not write labels: {exc}"), 500)


class PlayerHandler(Handler):
    """Keep tracker overlays separate from prediction-blind rally annotation."""

    def do_GET(self):
        if not self.local():
            return self.send_error(403)
        path = urlsplit(self.path).path
        if path == "/api/clips":
            return self.reply(self.server.metadata)
        assets = {"/": "players.html", "/players.js": "players.js",
                  "/players.css": "players.css", "/style.css": "style.css"}
        if path in assets:
            asset = HERE / "annotator" / assets[path]
            return self.reply(asset.read_bytes(), content=mimetypes.guess_type(asset.name)[0])
        for name, video in self.server.videos.items():
            if path == f"/video/{name}.mp4":
                return self.video(video)
            if path == f"/players/{name}.json":
                return self.reply(self.server.tracks[name])
        return self.send_error(404)

    do_HEAD = do_GET

    def do_POST(self):
        return self.send_error(405)


def serve_players(manifest, port, open_browser, prepare_only):
    from player_session import prepare_player_session

    metadata, videos, tracks = prepare_player_session(manifest)
    if prepare_only:
        print(f"Verified {len(videos)} player review clips")
        return
    with ThreadingHTTPServer(("127.0.0.1", port), PlayerHandler) as server:
        server.videos, server.tracks, server.metadata = videos, tracks, metadata
        url = f"http://127.0.0.1:{server.server_port}/"
        print(f"Player review at {url}", flush=True)
        if open_browser:
            webbrowser.open(url)
        server.serve_forever()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--september", type=Path, help="frozen September hit and play correction folder")
    source.add_argument("--blind",type=Path,help="independent states and contacts in validation, tripod or test")
    source.add_argument("--batch", type=Path)
    source.add_argument("--pilot", type=Path)
    source.add_argument("--player-manifest", type=Path, help="read-only player review")
    parser.add_argument("--output", type=Path, default=ROOT / "outputs/rally-tagger/annotations")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--open", action="store_true")
    parser.add_argument("--prepare-only", action="store_true")
    args = parser.parse_args()
    if args.player_manifest:
        serve_players(args.player_manifest, args.port, args.open, args.prepare_only)
        return
    session = None
    if args.september:
        from september import prepare as prepare_september
        session, videos, _ = prepare_september(args.september)
        clips, args.output = session.clips, session.directory
    elif args.blind:
        args.output.mkdir(parents=True, exist_ok=True)
        clips, videos = blind_batch(args.blind)
    elif args.batch:
        args.output.mkdir(parents=True, exist_ok=True)
        clips, videos = load_batch(args.batch)
    else:
        clips, videos = prepare(args.pilot or pilot_directory(), args.output)
    if args.prepare_only:
        return
    if args.open and args.port:
        url = f"http://127.0.0.1:{args.port}/"
        try:
            with urlopen(url + "api/session", timeout=1) as response:
                running = json.load(response)
        except (OSError, ValueError):
            pass
        else:
            if running.get("clips") == clips:
                webbrowser.open(url)
                return
    with ThreadingHTTPServer(("127.0.0.1", args.port), Handler) as server:
        server.videos = videos
        server.session = session or Session(args.output, clips)
        url = f"http://127.0.0.1:{server.server_port}/"
        print(f"Rally review at {url}\nSaving to {args.output}", flush=True)
        if args.open:
            webbrowser.open(url)
        server.serve_forever()


if __name__ == "__main__":
    main()
