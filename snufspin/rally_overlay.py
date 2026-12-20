"""Replay v3 calls with persistent shot statistics and a cumulative court inset.

Time is clip-relative. The display is a function of playback time, so a seek
never carries future predictions or history over from the previous frame.
"""
from bisect import bisect_right
from dataclasses import dataclass
from functools import lru_cache
import math
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from . import court
from .analysis_overlay import OUTGOING, ShotView, pixel, project


# BGR, including the three-channel text tiles.
INK = (33, 28, 15)
SURFACE = (44, 37, 21)
RULE = (78, 69, 50)
TEXT = (250, 249, 244)
MUTED = (193, 187, 165)
NEAR = (238, 230, 80)
FAR = (159, 140, 255)
ROWS = 4
ROW_H = 25
COLUMN = 224
WIDTH = COLUMN * 2
TOP = 88
HISTORY_Y = TOP + 28
HEIGHT = HISTORY_Y + ROW_H * ROWS + 5
MAP_W = 396
MAP_H = HEIGHT + 6
BAR = 33
MARGIN = 14
MAP_CENTER = (MAP_W // 2, MAP_H // 2)
ZOOM = 13


def faces_positive_x(camera):
    x, y, _ = camera['world_to_camera'][2]
    return x > 0 or (x == 0 and y > 0)


def hitter_side(direction, camera):
    """The tagger calls positive court X 'to_far' even for reversed views."""
    moving_positive = {'incoming_to_far': True, 'incoming_to_near': False}[direction]
    return 'near' if moving_positive == faces_positive_x(camera) else 'far'


@dataclass
class Call:
    number: int
    start: float
    end: float
    side: str
    view: ShotView
    spin: dict

    @property
    def color(self):
        return NEAR if self.side == 'near' else FAR

    @property
    def bounce(self):
        return None if self.view.bounce_time is None else self.start + self.view.bounce_time

    @classmethod
    def from_model(cls, number, event, inputs, prediction):
        t = prediction['refined_bounce_s']
        xy = prediction['landing_m']
        samples = prediction['samples']
        before = [dict(time_s=s['time_s'], x_m=s['position_m'][0],
                       y_m=s['position_m'][1], z_m=s['position_m'][2])
                  for s in samples if t is None or s['time_s'] <= t]
        bounce = None if t is None else dict(
            time_s=t, contact_m=xy, estimate_used='shared',
            outgoing_path=[s for s in samples if s['time_s'] > t])
        result = dict(metric_track=dict(samples=before), bounce=bounce,
                      speed=dict(average_speed_kmh=prediction['speed_kmh']),
                      stroke=dict(category=prediction['stroke']))
        detections = inputs['detections']
        split = len(detections) if t is None else bisect_right([d['time_s'] for d in detections], t)
        view = ShotView(dict(camera=inputs['camera'], detections=detections[:split],
                             outgoing_detections=detections[split:]), result)
        start = event['time_s']
        return cls(number, start, start + inputs['duration_s'],
                   hitter_side(event['direction'], view.camera), view,
                   prediction['spin'])


@lru_cache(maxsize=32)
def font(size, condensed=False, bold=False):
    family = 'Avenir Next Condensed' if condensed else 'Avenir Next'
    path = Path('/System/Library/Fonts') / (family + '.ttc')
    if path.is_file():
        return ImageFont.truetype(str(path), size, index=0 if bold else 2)
    for base in ('DejaVuSansCondensed' if condensed else 'DejaVuSans', 'DejaVuSans'):
        try:
            return ImageFont.truetype(base + ('-Bold' if bold else '') + '.ttf', size)
        except OSError:
            pass
    return ImageFont.load_default(size)


def label(draw, pos, value, size, color=TEXT, *, anchor='lm', width=None,
          condensed=False, bold=False):
    face = font(size, condensed, bold)
    while width and size > 10 and face.getlength(value) > width:
        size -= 1
        face = font(size, condensed, bold)
    draw.text(pos, value, font=face, fill=color, anchor=anchor)


def meter(call):
    tile = Image.new('RGB', (WIDTH, HEIGHT), INK)
    d = ImageDraw.Draw(tile)
    d.rectangle((0, TOP, WIDTH, HEIGHT), fill=SURFACE)
    d.line((0, TOP, WIDTH, TOP), RULE, 2)
    d.line((COLUMN, TOP + 10, COLUMN, HEIGHT - 10), RULE, 1)
    for i, (title, color) in enumerate((('NEAR', NEAR), ('FAR', FAR))):
        x = i * COLUMN
        d.ellipse((x+15, TOP+9, x+25, TOP+19), fill=color)
        label(d, (x+34, TOP+15), title, 18, color, bold=True)
        label(d, (x+COLUMN-14, TOP+15), 'km/h', 17, MUTED, anchor='rm')
    color = call.color if call else MUTED
    d.rounded_rectangle((15, 7, 92, 33), radius=6, fill=color)
    label(d, (53, 21), call.side.upper() if call else 'READY', 18, INK,
          anchor='mm', bold=True, width=68)
    label(d, (105, 21), call.view.stroke if call else 'BALL SPEED', 23,
          width=212, condensed=True, bold=True)
    label(d, (WIDTH-15, 21), f'#{call.number:02d}' if call else '—', 22,
          MUTED, anchor='rm', bold=True)
    value = call.view.speed if call and call.view.speed != '--' else '—'
    label(d, (153, 62), value, 56, anchor='rm', bold=True, condensed=True, width=150)
    label(d, (164, 51), 'AVG', 16, MUTED, bold=True)
    label(d, (164, 72), 'km/h', 21)
    d.line((232, 42, 232, 79), RULE, 2)
    spin = call.spin if call else {}
    rpm = spin.get('rpm')
    spin_text = (spin.get('class') or 'Spin —').capitalize()
    if rpm is not None:
        spin_text += f'  {rpm:+.0f} rpm'
    label(d, (251, 48), spin_text, 22, width=176, condensed=True)
    net = call.view.net if call and call.view.net != '--' else '—'
    label(d, (251, 72), 'Net  ' + net, 21, MUTED, condensed=True)
    return np.array(tile)


def history_row(call):
    tile = Image.new('RGB', (COLUMN - 2, ROW_H), SURFACE)
    d = ImageDraw.Draw(tile)
    label(d, (13, 13), f'{call.number:02d}', 18, MUTED, condensed=True)
    label(d, (40, 13), call.view.stroke.capitalize(), 22, condensed=True, width=113)
    speed = call.view.speed if call.view.speed != '--' else '—'
    label(d, (COLUMN - 15, 13), speed, 22, call.color, condensed=True, bold=True,
          anchor='rm', width=52)
    return np.array(tile)


def mini(point, positive):
    sign = 1 if positive else -1
    return (round(MAP_CENTER[0] + sign * (point[0] - court.LENGTH / 2) * ZOOM),
            round(MAP_CENTER[1] - sign * (point[1] - court.DOUBLES_WIDTH / 2) * ZOOM))


def board_base():
    tile = np.full((MAP_H, MAP_W, 3), INK, np.uint8)
    a = mini((0, court.DOUBLES_WIDTH), True)
    b = mini((court.LENGTH, 0), True)
    cv2.rectangle(tile, (0, BAR), (MAP_W, MAP_H-BAR-1), (60, 56, 29), -1)
    cv2.rectangle(tile, a, b, (95, 90, 40), -1)
    for start, end in court.LINES.values():
        cv2.line(tile, mini(court.LANDMARKS[start], True), mini(court.LANDMARKS[end], True),
                 (168, 183, 147), 1, cv2.LINE_AA)
    cv2.line(tile, (MAP_CENTER[0], a[1]-5), (MAP_CENTER[0], b[1]+5), TEXT, 2, cv2.LINE_AA)
    return tile


def map_tile(background, call, count, landed, image_count=None, estimate=None):
    tile = Image.fromarray(background)
    d = ImageDraw.Draw(tile)
    if image_count is None:
        label(d, (16, 17), 'BOUNCES', 18, MUTED, bold=True)
        label(d, (120, 17), str(count), 22, bold=True)
    else:
        d.ellipse((13, 12, 23, 22), fill=TEXT)
        label(d, (30, 17), f'FIT {count}', 18, bold=True)
        d.ellipse((109, 11, 121, 23), outline=TEXT, width=2)
        label(d, (129, 17), f'IMAGE {image_count}', 18, bold=True)
    if call is None:
        mode = 'Waiting'
    elif estimate is not None:
        mode = 'Rebound'
    elif call.bounce is not None:
        mode = 'Two-arc fit'
    else:
        mode = 'Unresolved' if call.view.speed == '--' else 'One arc'
    label(d, (MAP_W-16, 17), mode, 20, anchor='rm', width=140)
    where = call.view.contact if landed else estimate
    caption = 'IMAGE EST.' if estimate is not None else 'LANDING'
    label(d, (16, MAP_H-16), caption, 18, MUTED, bold=True)
    digits = 1 if estimate is not None else 2
    text = f'({where[0]:.{digits}f}, {where[1]:.{digits}f}) m' if where is not None else '—'
    color = OUTGOING if where is not None else MUTED
    label(d, (MAP_W-16, MAP_H-16), text, 23, color, anchor='rm', bold=True)
    return np.array(tile)


def visible_ball(view, now, step):
    """Keep the fitted ball visible if it passes behind either panel."""
    for arc in view.projected:
        for time_s, point in arc:
            if point is not None and abs(time_s - now) < step / 2:
                return pixel(point)
    return None


def active_trace(frame, call, now, landed, debug_detections):
    view = call.view
    view.draw_trails(frame, now, debug_detections)
    if landed:
        x, y = view.contact[:2]
        ring = [project(view.camera, [x + .28*math.cos(a), y + .28*math.sin(a), 0])
                for a in np.linspace(0, 2*math.pi, 40)]
        if all(p is not None for p in ring):
            cv2.polylines(frame, [np.array([pixel(p) for p in ring], np.int32)],
                          True, OUTGOING, 3, cv2.LINE_AA)


class RallyOverlay:
    """Draw in place on BGR frames. Model inputs and results are indexed by call ID."""

    def __init__(self, hits, shots, physics, fps, *, debug_detections=False,
                 image_contacts=None):
        """Optional image contacts are map-only estimates keyed by shot ID.

        Each has shot-relative time_s and court contact_m. A fitted bounce
        always takes precedence. Untimed forecasts remain hidden.
        """
        self.debug_detections = debug_detections
        self.step = 1 / fps
        self.calls = [Call.from_model(i, h, shots[h['id']]['input'], physics[h['id']])
                      for i, h in enumerate(hits, 1)]
        self.starts = [c.start for c in self.calls]
        if any(a.end > b.start + 1e-5 for a, b in zip(self.calls, self.calls[1:])):
            raise ValueError('shot windows must be ordered and disjoint')
        self.positive = not self.calls or faces_positive_x(self.calls[0].view.camera)
        self.history = []
        recent = {'near': [], 'far': []}
        self.dots = []
        self.image_dots = []
        self.estimates = {}
        for i, c in enumerate(self.calls):
            self.history.append((tuple(recent['near']), tuple(recent['far'])))
            recent[c.side] = [c.number-1, *recent[c.side][:ROWS]]
            if c.bounce is not None:
                self.dots.append((c.bounce, mini(c.view.contact, self.positive), c.color))
            elif image_contacts and hits[i]['id'] in image_contacts:
                mark = image_contacts[hits[i]['id']]
                time = c.start + mark['time_s']
                point = tuple(mark['contact_m'][:2])
                if not (c.start < time <= c.end and len(point) == 2 and np.isfinite(point).all()):
                    raise ValueError('invalid image contact')
                self.estimates[i] = (time, point)
                self.image_dots.append((time, mini(point, self.positive), c.color))
        self.bounce_times = [t for t, _, _ in self.dots]
        self.image_times = [t for t, _, _ in self.image_dots]
        self.board = board_base()
        self.tiles = [history_row(c) for c in self.calls]
        self._meter = lru_cache(maxsize=3)(lambda index: meter(
            self.calls[index] if index >= 0 else None))
        self._board = lru_cache(maxsize=4)(lambda index, n, landed, m, point: map_tile(
            self.board, self.calls[index] if index >= 0 else None, n, landed, m, point))

    def _left(self, index, now):
        tile = self._meter(index).copy()
        if index < 1:
            return tile
        # Slide only the column receiving a new entry. Evaluate from the
        # transition time so seeking and frame stepping give the same result.
        age = max(0, now - self.starts[index])
        shift = round(ROW_H * (1 - min(age / .14, 1))**3)
        for col, recent in enumerate(self.history[index]):
            x = COLUMN * col + 1
            area = tile[HISTORY_Y:HISTORY_Y + ROWS*ROW_H, x:x+COLUMN-2]
            for rank, j in enumerate(recent):
                y = rank*ROW_H - (shift if recent[0] == index-1 else 0)
                a, b = max(0, y), min(len(area), y+ROW_H)
                if b > a:
                    area[a:b] = self.tiles[j][a-y:b-y]
        return tile

    def _right(self, index, now, landed):
        # The live ring and the permanent history use the same, unrounded clock.
        count = bisect_right(self.bounce_times, now)
        image_count = bisect_right(self.image_times, now)
        time, point = self.estimates.get(index, (math.inf, None))
        estimate = point if time <= now else None
        tile = self._board(index, count, landed,
                           image_count if self.image_times else None, estimate).copy()
        top = BAR
        surface = tile[top:-top]
        # A single-arc depth estimate can disagree with the image contact
        # by metres. Keep its projected trail on the video only.
        if index >= 0 and index not in self.estimates:
            call = self.calls[index]
            for path, color in zip(call.view.paths, (call.color, TEXT)):
                points = [mini(p, self.positive) for t, p in path
                          if t <= now - call.start]
                if len(points) > 1:
                    line = np.array(points, np.int32) - np.array([0, top], np.int32)
                    cv2.polylines(surface, [line], False, color, 3, cv2.LINE_AA)
        for _, (x, y), color in self.image_dots[:image_count]:
            cv2.circle(surface, (x, y-top), 8, INK, 4, cv2.LINE_AA)
            cv2.circle(surface, (x, y-top), 8, color, 2, cv2.LINE_AA)
        for _, point, color in self.dots[:count]:
            x, y = point
            cv2.circle(surface, (x, y-top), 7, INK, -1, cv2.LINE_AA)
            cv2.circle(surface, (x, y-top), 5, color, -1, cv2.LINE_AA)
        if landed:
            x, y = mini(self.calls[index].view.contact, self.positive)
            cv2.circle(surface, (x, y-top), 10, OUTGOING, 3, cv2.LINE_AA)
        elif estimate is not None:
            x, y = mini(estimate, self.positive)
            cv2.circle(surface, (x, y-top), 13, OUTGOING, 2, cv2.LINE_AA)
        return tile

    def draw(self, frame, timestamp):
        index = bisect_right(self.starts, timestamp + 1e-6) - 1
        call = self.calls[index] if index >= 0 else None
        active = call is not None and timestamp <= call.end + 1e-5
        landed = bool(call and call.bounce is not None and timestamp >= call.bounce)
        if active:
            active_trace(frame, call, timestamp-call.start, landed, self.debug_detections)
        scale = min(frame.shape[1] / 1920, frame.shape[0] / 1080)
        ball = visible_ball(call.view, timestamp-call.start, self.step) if active else None
        y = round(MARGIN * scale)
        for right, tile in enumerate((self._left(index, timestamp), self._right(index, timestamp, landed))):
            if scale != 1:
                tile = cv2.resize(tile, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
            h, w = tile.shape[:2]
            x = frame.shape[1] - y - w if right else y
            dest = frame[y:y+h, x:x+w]
            reveal = None
            if ball is not None:
                bx, by = ball[0] - x, ball[1] - y
                radius = max(1, round(21 * scale))
                if -radius < bx < w+radius and -radius < by < h+radius:
                    xs = slice(max(0, bx-radius), min(w, bx+radius+1))
                    ys = slice(max(0, by-radius), min(h, by+radius+1))
                    reveal = dest[ys, xs].copy()
            if right:
                cv2.addWeighted(dest, .07, tile, .93, 0, dst=dest)
            else:
                split = round(TOP * scale)
                cv2.addWeighted(dest[:split], .07, tile[:split], .93, 0, dst=dest[:split])
                cv2.addWeighted(dest[split:], .18, tile[split:], .82, 0, dst=dest[split:])
            if reveal is not None:
                yy, xx = np.ogrid[ys, xs]
                amount = np.clip(2 - 2*np.hypot(xx-bx, yy-by)/radius, 0, 1)[..., None]
                patch = dest[ys, xs]
                patch[:] = amount*reveal + (1-amount)*patch
        return call, active


def render_rally(video, calls_dir, clip_id, output, *, debug_detections=False):
    """Render one constant-rate source clip from a matched tagger/physics run."""
    import json
    from subprocess import PIPE, Popen
    from tempfile import TemporaryDirectory

    def read_index(name):
        with (calls_dir / (name + '.jsonl')).open(encoding='utf-8') as stream:
            return {r['id']: r for r in map(json.loads, stream)}

    if output.resolve() == video.path or output.suffix.lower() != '.mp4':
        raise ValueError('rally output must be a separate .mp4 file')
    times = np.asarray(video.timestamps_s)
    if len(times) < 2:
        raise ValueError('rally rendering needs at least two frames')
    step = times[-1] / (len(times)-1)
    if np.max(abs(times - np.arange(len(times))*step)) > step / 2:
        raise ValueError('source video must have a constant frame rate')
    hits = read_index('events')[clip_id]['hits']
    overlay = RallyOverlay(hits, read_index('shots'), read_index('physics'), 1 / step,
                           debug_detections=debug_detections)
    if any(c.view.camera['image_size_px'] != [video.width, video.height]
           or c.start < 0 or c.end > times[-1] + step/2 for c in overlay.calls):
        raise ValueError('camera dimensions or shot times do not match the source clip')
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as folder:
        tmp = Path(folder) / 'review.mp4'
        command = ['ffmpeg', '-nostdin', '-v', 'error', '-f', 'rawvideo',
                   '-pix_fmt', 'bgr24', '-s', f'{video.width}x{video.height}',
                   '-r', str(1 / step), '-i', '-', '-an', '-c:v', 'libx264',
                   '-preset', 'veryfast', '-crf', '18', '-threads', '5', '-g', '40',
                   '-pix_fmt', 'yuv420p', '-movflags', '+faststart', str(tmp)]
        source = cv2.VideoCapture(str(video.path))
        source.set(cv2.CAP_PROP_ORIENTATION_AUTO, 0)
        try:
            with Popen(command, stdin=PIPE) as encoder:
                for i, timestamp in enumerate(times):
                    ok, frame = source.read()
                    if not ok or frame.shape != (video.height, video.width, 3):
                        raise ValueError(f'could not decode frame {i}')
                    overlay.draw(frame, timestamp)
                    encoder.stdin.write(memoryview(frame))
                encoder.stdin.close()
                if encoder.wait():
                    raise RuntimeError('rally video encoding failed')
        finally:
            source.release()
        tmp.replace(output)


if __name__ == '__main__':
    import argparse
    from .video import probe_video

    parser = argparse.ArgumentParser(description='Overlay predicted rallies on a source clip (requires Pillow and FFmpeg).')
    parser.add_argument('video', type=Path)
    parser.add_argument('--calls', type=Path, required=True,
                        help='directory with events.jsonl, shots.jsonl and physics.jsonl')
    parser.add_argument('--clip', required=True, help='clip ID from events.jsonl')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--debug-detections', action='store_true',
                        help='show raw ball detections as unconnected white dots')
    args = parser.parse_args()
    render_rally(probe_video(args.video), args.calls, args.clip, args.output,
                 debug_detections=args.debug_detections)
