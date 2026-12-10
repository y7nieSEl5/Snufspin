"""Render a shot-model input/prediction pair against its source footage."""
import math

import cv2
import numpy as np

from . import court

INCOMING = (255, 209, 65)
OUTGOING = (65, 156, 255)
WHITE = (244, 244, 244)


def project(camera, xyz):
    local = np.array(camera["world_to_camera"]) @ (np.array(xyz) - camera["position_m"])
    if local[2] <= 0:
        return None
    return local[:2] / local[2] * camera["focal_px"] + camera["principal_px"]


def pixel(p):
    return tuple(np.rint(p).clip(-1000000, 1000000).astype(int))


def trail(image, points, now, color, dashed, step, window=0.55):
    phase = 0.
    previous = None
    for time, point in points:
        if time > now + 1e-5:
            break
        if time < now - window or point is None:
            previous = None
            continue
        tint = tuple(int(c * max(.18, 1 - (now-time)/window)) for c in color)
        if previous is not None and time - previous[0] <= (0.16 if dashed else step*1.55):
            a = np.asarray(previous[1])
            delta = np.asarray(point) - a
            length = np.linalg.norm(delta)
            if dashed and length > 0:
                start = -phase
                while start < length:
                    end = min(length, start + 6)
                    if end > 0:
                        cv2.line(image, pixel(a + delta*max(0,start)/length),
                                 pixel(a + delta*end/length), tint, 2, cv2.LINE_AA)
                    start += 12
                phase = (phase + length) % 12
            elif not dashed:
                cv2.line(image, pixel(a), pixel(point), tint, 2, cv2.LINE_AA)
        if not dashed:
            cv2.circle(image, pixel(point), 2, tint, -1, cv2.LINE_AA)
        previous = time, point


def clearance(path):
    for (_, a), (_, b) in zip(path, path[1:]):
        dx = b[0] - a[0]
        if dx:
            u = (court.LENGTH/2 - a[0])/dx
            if 0 <= u <= 1:
                return a[2] + u*(b[2]-a[2]) - .914


class ShotView:
    def __init__(self, inputs, result):
        self.camera = inputs["camera"]
        bounce = result.get("bounce") or {}
        self.contact = bounce.get("contact_m")
        self.bounce_time = bounce.get("time_s")
        samples = result["metric_track"]["samples"]
        incoming = [(s["time_s"], [s["x_m"], s["y_m"], s["z_m"]]) for s in samples]
        outgoing = [(s["time_s"], s["position_m"]) for s in bounce.get("outgoing_path") or []]
        self.paths = [incoming, outgoing]
        if self.contact is not None and bounce.get("estimate_used") == "shared":
            incoming[:] = [p for p in incoming if p[0] < self.bounce_time]
            incoming.append((self.bounce_time, self.contact))
            outgoing.insert(0, (self.bounce_time, self.contact))
        self.projected = [[(t, project(self.camera,p)) for t,p in path] for path in self.paths]
        self.measured = [[(p["time_s"], p["pixel"]) for p in inputs.get(key, [])]
                         for key in ("detections", "outgoing_detections")]
        speed = (result.get("speed") or {}).get("average_speed_kmh")
        spin = result.get("spin")
        net = clearance(incoming)
        mode = {"shared":"2-arc shared", "incoming_only":"1-arc fallback"}.get(bounce.get("estimate_used"), "unresolved")
        self.rows = [
            (result.get("stroke") or {}).get("category") or "Unclassified shot",
            f"Avg speed  {speed:.1f} km/h" if speed is not None else "Avg speed  --",
            f"Spin top / left  {spin['topspin_rad_s']:.0f} / {spin['left_sidespin_rad_s']:.0f} rad/s" if spin else "Spin  --",
            "Bounce  " + mode,
            f"Net (center height)  {net:+.2f} m" if net is not None else "Net clearance  --",
        ]

    def draw(self, image, now, step):
        h,w = image.shape[:2]
        scale = min(w/960, h/540)
        def label(text, x, y, color=WHITE):
            cv2.putText(image,text,(round(x*scale),round(y*scale)),cv2.FONT_HERSHEY_SIMPLEX,
                        .50*scale,color,max(1,round(scale)),cv2.LINE_AA)
        for i,color in enumerate((INCOMING,OUTGOING)):
            trail(image,self.measured[i],now,color,False,step)
            trail(image,self.projected[i],now,color,True,step)
        landed = self.contact is not None and now + step/2 >= self.bounce_time
        if landed:
            ring = [project(self.camera,[self.contact[0]+.28*math.cos(a),
                                         self.contact[1]+.28*math.sin(a),0]) for a in np.linspace(0,2*math.pi,40)]
            if all(p is not None for p in ring):
                cv2.polylines(image,[np.array([pixel(p) for p in ring],np.int32)],True,OUTGOING,3,cv2.LINE_AA)
        def panel(x,y,width,height):
            roi = image[y:y+height,x:x+width]
            cv2.addWeighted(roi,.25,np.full_like(roi,(29,29,24)),.75,0,dst=roi)
        panel(0,0,round(320*scale),round(114*scale))
        for i,row in enumerate(self.rows):
            label(row,10,19+21*i)
        left = w/scale-222
        panel(round(left*scale),0,w-round(left*scale),round(150*scale))
        def mini(p):
            return pixel(((left+17+p[0]*7.8)*scale,(110-p[1]*7.8)*scale))
        for a,b in court.LINES.values():
            cv2.line(image,mini(court.LANDMARKS[a]),mini(court.LANDMARKS[b]),WHITE,1,cv2.LINE_AA)
        cv2.line(image,mini((court.LENGTH/2,0)),mini((court.LENGTH/2,court.DOUBLES_WIDTH)),WHITE,2)
        for path,color in zip(self.paths,(INCOMING,OUTGOING)):
            pts = [mini(p) for t,p in path if t <= now+1e-5]
            if len(pts)>1:
                cv2.polylines(image,[np.array(pts,np.int32)],False,color,2,cv2.LINE_AA)
        if landed:
            cv2.circle(image,mini(self.contact),round(4*scale),OUTGOING,2)
            label(f"Landing  ({self.contact[0]:.2f}, {self.contact[1]:.2f}) m",left+10,139)


def render_analysis(video, inputs, result, output, html=False):
    from bisect import bisect_right
    from html import escape
    from pathlib import Path
    from subprocess import PIPE, Popen
    from tempfile import TemporaryDirectory
    from urllib.parse import quote

    if output.resolve() == video.path or output.suffix.lower() != ".mp4":
        raise ValueError("analysis output must be a separate .mp4 file")
    w,h = inputs["camera"]["image_size_px"]
    if (w,h) != (video.width,video.height):
        raise ValueError("source dimensions differ from the shot camera")
    frames = inputs["score_frames"]
    first = frames[0]["frame"]
    origin = video.time_at(first) - frames[0]["time_s"]
    times = video.timestamps_s
    step = float(np.median(np.diff(times)))
    if any(abs(video.time_at(f["frame"])-origin-f["time_s"]) > step/2 for f in frames):
        raise ValueError("score frames do not match the source video timestamps")
    view = ShotView(inputs,result)
    end = max([inputs["duration_s"], view.bounce_time or 0] +
              [t for path in view.measured for t,_ in path]) + .55
    output.parent.mkdir(parents=True,exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as directory:
        staged = Path(directory,"review.mp4")
        capture = cv2.VideoCapture(str(video.path))
        capture.set(cv2.CAP_PROP_ORIENTATION_AUTO,0)
        capture.set(cv2.CAP_PROP_POS_FRAMES,first)
        index = first-1
        try:
            with Popen(["ffmpeg","-loglevel","error","-y","-f","rawvideo","-pix_fmt","bgr24",
                        "-s",f"{w}x{h}","-r",str(1/step),"-i","-","-vf","pad=ceil(iw/2)*2:ceil(ih/2)*2",
                        "-c:v","libx264","-threads","4","-pix_fmt","yuv420p","-movflags","+faststart",str(staged)],stdin=PIPE) as encoder:
                for timestamp in np.arange(times[first],min(times[-1],origin+end)+step/2,step):
                    target = bisect_right(times,timestamp+1e-6)-1
                    while index < target:
                        ok, image = capture.read()
                        if not ok:
                            raise ValueError(f"could not decode frame {index+1}")
                        index += 1
                    annotated = image.copy()
                    view.draw(annotated,times[target]-origin,step)
                    encoder.stdin.write(annotated.tobytes())
                encoder.stdin.close()
                if encoder.wait():
                    raise RuntimeError("analysis video encoding failed")
        finally:
            capture.release()
        staged.replace(output)
    if html:
        title = escape(output.stem)
        output.with_suffix(".html").write_text(
            f'<!doctype html><meta charset="utf-8"><title>{title}</title>'
            '<style>body{max-width:1100px;margin:3em auto;background:#171b1e;color:white;'
            'font:16px system-ui}video{width:100%}</style>'
            f'<h1>{title}</h1><video controls preload="metadata" src="{quote(output.name)}"></video>'
            '<p>Cyan = incoming · Orange = post-bounce · Solid = detections · Dashed = 3D fit</p>',
            encoding="utf-8")
