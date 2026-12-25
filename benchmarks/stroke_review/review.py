"""Local stroke review. Run from the repository root."""
import argparse
import json
import re
import sqlite3
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Timer
from urllib.parse import urlsplit

ROOT = Path('outputs/stroke-review')


def resolve(label):
    """Keep the observed swing separate from the point-level interpretation."""
    family, wing, style, start = (label[k] for k in ('family', 'wing', 'style', 'start'))
    if family not in (None, 'serve', 'volley', 'groundstroke', 'overhead'):
        raise ValueError
    if wing not in (None, 'forehand', 'backhand') or (family == 'serve' and wing):
        raise ValueError
    if start is not None and type(start) is not bool:
        raise ValueError
    if family == 'serve' and start is not True:
        raise ValueError
    if start and family not in ('groundstroke', 'serve', None):
        raise ValueError
    allowed = {'serve': ('flat', 'slice', 'kick'), 'groundstroke': ('flat', 'slice', 'topspin')}
    if style is not None and style not in allowed.get(family, ()):
        raise ValueError
    if family == 'groundstroke' and start:
        if style is not None:
            raise ValueError
        return dict(family='serve', wing=None, style='underarm')
    return dict(family=family, wing=wing, style=style)


def records():
    with sqlite3.connect(ROOT / 'labels.sqlite') as db:
        return {k: json.loads(v) for k, v in db.execute('SELECT id, record FROM labels')}


class Review(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def send(self, payload, mime='application/json'):
        self.send_response(200)
        self.send_header('Content-Type', mime)
        self.send_header('Cache-Control', 'no-store')
        self.send_header('Content-Length', str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)

    def video(self, path):
        size = path.stat().st_size
        start, end = 0, size - 1
        if 'Range' in self.headers:
            m = re.fullmatch(r'bytes=(\d+)-(\d*)', self.headers['Range'])
            if not m or int(m[1]) >= size:
                return self.send_error(416)
            start, end = int(m[1]), min(end, int(m[2] or end))
            if end < start:
                return self.send_error(416)
            self.send_response(206)
            self.send_header('Content-Range', f'bytes {start}-{end}/{size}')
        else:
            self.send_response(200)
        self.send_header('Content-Type', 'video/mp4')
        self.send_header('Accept-Ranges', 'bytes')
        self.send_header('Content-Length', str(end - start + 1))
        self.end_headers()
        try:
            with path.open('rb') as f:
                f.seek(start)
                while f.tell() <= end:
                    block = f.read(min(262144, end - f.tell() + 1))
                    if not block:
                        break
                    self.wfile.write(block)
        except (BrokenPipeError, ConnectionResetError):
            pass

    def do_GET(self):
        path = urlsplit(self.path).path
        clip = path.split('/')[-1]
        if path == '/':
            return self.send(Path(__file__).with_name('index.html').read_bytes(), 'text/html; charset=utf-8')
        if path == '/queue':
            return self.send(json.dumps(dict(rows=queue['rows'], pilot=queue['pilot'],
                                             saved=records())).encode())
        if path == '/export':
            self.send_header_download()
            return
        if clip in queue['videos']:
            if path == '/video/' + clip:
                return self.video(Path(queue['videos'][clip]))
            if path == '/frames/' + clip:
                return self.send((ROOT / (clip + '.json')).read_bytes())
        self.send_error(404)

    def send_header_download(self):
        data = ''.join(json.dumps(r) + '\n' for r in records().values()).encode()
        self.send_response(200)
        self.send_header('Content-Disposition', 'attachment; filename=strokes.jsonl')
        self.send_header('Content-Length', str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_POST(self):
        if (self.path != '/save' or self.headers.get('Content-Type') != 'application/json'
                or self.headers.get('Origin') != address):
            return self.send_error(403)
        try:
            data = json.loads(self.rfile.read(int(self.headers['Content-Length'])))
            row = index[data['id']]
            status = data['status']
            if status not in ('valid', 'invalid', 'uncertain', 'skip'):
                raise ValueError
            label = data['label'] if status == 'valid' else None
            result = resolve(label) if status == 'valid' else None
            if label and not any(label.values()):
                raise ValueError
            record = dict(row, status=status, label=label, result=result)
        except (ValueError, TypeError, KeyError):
            return self.send_error(400)
        with sqlite3.connect(ROOT / 'labels.sqlite') as db:
            db.execute('INSERT OR REPLACE INTO labels VALUES (?, ?)', (row['id'], json.dumps(record)))
        self.send(json.dumps(record).encode())


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--port', type=int, default=8764)
    parser.add_argument('--open', action='store_true')
    parser.add_argument('--root', type=Path, default=ROOT)
    args = parser.parse_args()
    ROOT = args.root
    queue = json.loads((ROOT / 'queue.json').read_text())
    index = {r['id']: r for r in queue['rows']}
    with sqlite3.connect(ROOT / 'labels.sqlite') as db:
        db.execute('CREATE TABLE IF NOT EXISTS labels (id TEXT PRIMARY KEY, record TEXT)')
    address = f'http://127.0.0.1:{args.port}'
    with ThreadingHTTPServer(('127.0.0.1', args.port), Review) as server:
        print(address, flush=True)
        if args.open:
            Timer(.25, webbrowser.open, [address]).start()
        server.serve_forever()
