"""Build a local review page beside the trace and frame strips."""

import base64
import json
from pathlib import Path


def table(record):
    t = record["t"]
    rows = []
    for key, result in record["cross"].items():
        name = {
            "old": "Archive",
            "base": "Primary",
            "far": "Far",
            "restart": "Restart",
        }[key]
        track = record["tracks"]["archive" if key == "old" else key]
        counts = [sum(20 < sign * dt <= 160 for dt, x, y in track) for sign in (-1, 1)]
        if key != "old":
            counts = record["views"][key]["samples"]
        offsets = ", ".join(f"{1000 * (u - t):+.1f}" for u in result["v3_s"]) or "—"
        scores = ", ".join(f"{p:.3f}" for _, p in result["context"]) or "—"
        rows.append(
            f"<tr><th>{name}</th><td>{counts[0]} / {counts[1]}</td>"
            f"<td>{offsets}</td><td>{result['hit']:.3f}</td><td>{scores}</td></tr>"
        )
    return (
        "<table><tr><th>Path</th><th>Before / after</th><th>v3 offset (ms)</th>"
        "<th>v5b hit max</th><th>Context score</th></tr>" + "".join(rows) + "</table>"
    )


def review(records):
    yield """<!doctype html><html lang=en><meta charset=utf-8>
    <meta name=viewport content="width=device-width, initial-scale=1">
    <title>Snufspin contact review</title>
    <style>body{margin:auto;padding:18px;max-width:1200px;color:#16263b;background:#f4f6fa;font:16px/1.5 system-ui}
    h2{margin-top:2em;color:#005c58}a{color:#065f79}article{background:white;padding:18px;margin:18px 0;border-radius:12px}
    h3{margin:0 0 12px}img,table{width:100%}table{border-collapse:collapse}th,td{padding:5px;text-align:right;border-bottom:1px solid #ddd}
    th:first-child{text-align:left}div{overflow:auto}p{max-width:95ch}summary{cursor:pointer}pre{font-size:13px}</style>
    <h1>Snufspin contact review</h1>
    <a href="#archive">7 archived matches</a> · <a href="#miss">16 other misses</a> · <a href="#extra">7 unmatched calls</a>
    <p>Times refer to reviewed marks for misses and detector times for extras. The strips show the nearest frame at −120, 0 and +120 ms, clipped to the video. Before and after count measurements 20–160 ms from the center. v3 offsets cover ±250 ms. Hit maxima and context scores cover ±100 ms. A dash means no eligible peak or call.</p>
    <p>Context scores apply before player support. Intermediate outputs include parallel variants. Frame labels and proximity alone cannot verify ball identity.</p>"""
    for group, title in [
        ("archive", "Archived matches"),
        ("miss", "Other misses"),
        ("extra", "Unmatched calls"),
    ]:
        yield f'<h2 id="{group}">{title}</h2>'
        for r in records:
            if r["group"] != group:
                continue
            key = f"{r['clip']}-{r['t']:.3f}"
            image = base64.b64encode(Path("frames", key + ".jpg").read_bytes()).decode()
            stages = " · ".join(
                f"{k} {', '.join(f'{t:.3f}' for t in times)}"
                for k, times in r["stage"].items()
                if times
            )
            details = {
                k: r[k]
                for k in ("archived", "legs", "turns", "proposals", "compact", "tracks")
            }
            yield f"""<article id="{key}"><h3>{r["clip"].upper()} &nbsp; {r["t"]:.3f} s</h3>
            <img alt="Three frames around {key}" src="data:image/jpeg;base64,{image}">
            <div>{table(r)}</div><p>{stages or "No recorded stage call within 250 ms."}</p>
            <details><summary>Flight tests and tracks in [offset ms, x, y]</summary>
            <div><pre>{json.dumps(details, indent=2)}</pre></div></details></article>"""
    yield "</html>"


if __name__ == "__main__":
    records = json.loads(Path("cross-report.json").read_text())["records"]
    Path("review.html").write_text("\n".join(review(records)))
