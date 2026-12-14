"""Run locally to review on-demand frames from the private sc4 correction batch."""

import argparse
import http.server
import re
import secrets
import shlex
import subprocess
import sys
import webbrowser
from pathlib import Path

REMOTE = "Projects/snufspin-frame-tagger.CFaAGH/activity-v6"
SCRIPT = "benchmarks/trajectory/rally-tagger/open_corrections.py"


def asset(name):
    return (
        name in ("review.json", "motion.json")
        or re.fullmatch(r"images/[a-z0-9]+-[0-9]+\.jpg", name) is not None
    )


def transmit():
    root = Path("wasb-adapt/corrections")
    for line in sys.stdin:
        name = line.strip()
        if not asset(name):
            raise ValueError("Invalid asset")
        payload = (root / name).read_bytes()
        sys.stdout.buffer.write(len(payload).to_bytes(8, "big") + payload)
        sys.stdout.buffer.flush()


def get_asset(connection, name):
    if not asset(name):
        raise ValueError("Invalid asset")
    connection.stdin.write((name + "\n").encode())
    connection.stdin.flush()
    n = int.from_bytes(connection.stdout.read(8), "big")
    if not 0 < n <= 16 * 1024 * 1024:
        raise ValueError("Could not load private review data")
    body = connection.stdout.read(n)
    if len(body) != n:
        raise EOFError("Incomplete image")
    return body


def serve(port, motion=False):
    prefix = "/" + secrets.token_urlsafe(24) + "/"
    url = f"http://127.0.0.1:{port}{prefix}"
    html = Path(__file__).with_name("correction_review.html").read_bytes()
    manifest = "motion.json" if motion else "review.json"

    class Viewer(http.server.BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_GET(self):
            if self.headers.get("Host") != f"127.0.0.1:{port}" or not self.path.startswith(prefix):
                self.send_error(404)
                return
            name = self.path[len(prefix) :]
            if name == "":
                data, kind = html, "text/html"
            elif asset(name):
                data = get_asset(connection, manifest if name == "review.json" else name)
                kind = "application/json" if name.endswith(".json") else "image/jpeg"
            else:
                self.send_error(404)
                return
            self.send_response(200)
            self.send_header("Content-Type", kind)
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Referrer-Policy", "no-referrer")
            self.end_headers()
            try:
                self.wfile.write(data)
            except (BrokenPipeError, ConnectionResetError):
                pass

    # One local server thread keeps the binary SSH stream ordered.
    command = f"cd {shlex.quote(REMOTE)} && python3 -u {shlex.quote(SCRIPT)} --transmit"
    with (
        http.server.HTTPServer(("127.0.0.1", port), Viewer) as server,
        subprocess.Popen(
            ["ssh", "-T", "sc4", command], stdin=subprocess.PIPE, stdout=subprocess.PIPE
        ) as connection,
    ):
        get_asset(connection, manifest)
        print("Private review available at", url, flush=True)
        webbrowser.open(url)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--transmit", action="store_true", help=argparse.SUPPRESS)
    p.add_argument("--port", type=int, default=8774)
    p.add_argument("--motion", action="store_true", help="Use motion proposals in a separate draft")
    args = p.parse_args()
    if args.transmit:
        transmit()
    else:
        serve(args.port, args.motion)
