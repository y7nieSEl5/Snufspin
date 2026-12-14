"""Export read-only September shot predictions next to the local review videos."""

import argparse
import csv
import json
import os
from pathlib import Path
from urllib.parse import quote

from score import match_pairs, read_rows
from shot_attributes import single

PAGE = """<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1"><title>September · Shot explorer</title>
<style>
*{box-sizing:border-box}body{margin:0;background:#101d21;color:#fafcf6;font:16px/1.45 system-ui}
main{max-width:1260px;margin:auto;padding:2vw}header,.row{display:flex;align-items:center;gap:10px;flex-wrap:wrap}
header{justify-content:space-between}h1{font-size:26px;letter-spacing:-.6px;margin:0}p{color:#b4c8c9;font-size:14px}
a,b,#count{color:#d4fb89}button,select,a{font:inherit;border-radius:9px;padding:.48em .8em;border:1px solid #435558;background:#213337;color:inherit;text-decoration:none}
button,a{cursor:pointer}button:hover,a:hover{border-color:#c9f87c}#loop{color:#142325;background:#d4fb89;font-weight:600}
video{display:block;width:100%;background:#000;border-radius:12px;max-height:58vh}
.grid{display:grid;grid-template-columns:minmax(0,1fr) 295px;gap:20px;margin-top:16px}
#list{overflow:auto;height:72vh;padding-right:5px}#list button{width:100%;text-align:left;font-variant-numeric:tabular-nums;margin-bottom:6px}
button small{display:block;color:#b4c8c9}#list button[aria-current=true]{background:#35534b;border-color:#cef582}
#desc{font-size:19px;margin:12px 0}#note{min-height:2em}button:disabled{opacity:.45}
@media(max-width:820px){.grid{grid-template-columns:1fr}#list{height:36vh}.row,select,button{font-size:14px}}
</style><main><header><h1>September / Shot explorer</h1><a href="shots.csv" download>Download CSV ↓</a></header>
<p>Spin estimates use 3D fits. Possible topspin uses wrist motion and a trajectory model. Hit matches use a 100 ms tolerance. Stroke and spin are unverified.</p>
<div class="row" id="filters"><span id="count"></span></div>
<div class="grid"><section><video controls muted playsinline></video><div id="desc"></div>
<div class="row"><button id="prev">← Previous</button><button id="loop">Loop at ½ speed</button><button id="seek">Contact</button><button id="next">Next →</button></div>
<p id="note"></p><p id="detail"></p></section><aside id="list"></aside></div></main>
<script>
const shots=__SHOTS__, files=__VIDEOS__, $=s=>document.querySelector(s), video=$('video');
let rows=[],idx=0,clip=null,looping=false;
const nice=x=>x?x.replaceAll('_',' '):'unknown';
const spinLabel=r=>r.spin_hint?'possible '+r.spin_hint:r.spin||'unknown';
for(const r of shots){
 r.spin=spinLabel(r);
 r.change=r.previous_stroke===undefined||r.previous_stroke===r.stroke?'unchanged':!r.stroke?'withheld':!r.previous_stroke?'added':'swapped';
}
const fields={clip:'Clip',camera_side:'Player',stroke:'Stroke',spin:'Outgoing spin',change:'Stroke change',review:'Hit review'};
for(const [key,name] of Object.entries(fields)){
 const s=document.createElement('select');s.id=key;s.setAttribute('aria-label',name);s.add(new Option(name,''));
 for(const v of [...new Set(shots.map(r=>nice(r[key])))].sort())s.add(new Option(nice(v),v));
 s.onchange=refresh;$('#filters').insertBefore(s,$('#count'));
}
function stamp(r){return r.clip.toUpperCase()+' · '+r.time_s.toFixed(3)+' s'}
function choose(i){
 stopLoop();idx=i;const r=rows[i];video.pause();
 $('#prev').disabled=i<=0;$('#next').disabled=i>=rows.length-1;
 for(const id of ['#loop','#seek'])$(id).disabled=!r;
 if(!r){$('#desc').textContent='No matching shots';$('#note').textContent='';$('#detail').textContent='';video.hidden=true;video.style.display='none';return}
 video.hidden=false;video.style.display='block';
 $('#desc').textContent=stamp(r)+'   /   '+nice(r.camera_side)+' player · '+nice(r.stroke)+' · '+nice(r.spin);
 const why={no_bounce_detected:'no bounce located',reprojection_support:'poor track alignment',no_finite_fit:'fit failed',insufficient_rebound_support:'short rebound'};
 const reason=r.spin_source||why[r.fit_reason]||'insufficient trajectory evidence';
 $('#note').textContent='Spin evidence — '+reason+'   /   Racket hand — '+nice(r.racket_hand)+'   /   '+r.review;
 const before=r.change==='unchanged'?'':'Previous stroke — '+nice(r.previous_stroke)+'   /   ';
 const lift=r.wrist_lift==null?'':('   /   Wrist lift '+Math.round(r.wrist_lift*100)+'% of body height');
 const approach='hitter_score' in r?'Temporal model · ':'';
 $('#detail').textContent=approach+before+'Incoming ball — '+nice(r.receive)+lift;
 if(r.clip!==clip){clip=r.clip;video.src=files[clip]}
 video.onloadedmetadata=()=>{if(rows[idx])video.currentTime=rows[idx].time_s};
 if(video.readyState>=1)video.currentTime=r.time_s;
 const buttons=$('#list').children;
 for(let j=0;j<buttons.length;j++)buttons[j].setAttribute('aria-current',j===i);
 buttons[i].scrollIntoView({block:'nearest'});
}
function refresh(){
 rows=shots.filter(r=>Object.keys(fields).every(k=>!$('#'+k).value||$('#'+k).value===nice(r[k])));
 $('#count').textContent=rows.length+' / '+shots.length;
 $('#list').replaceChildren(...rows.map((r,i)=>{
 const button=document.createElement('button'),sub=document.createElement('small');
 button.textContent=stamp(r)+' · '+nice(r.stroke);
 sub.textContent=nice(r.camera_side)+' player / '+nice(r.spin);button.append(sub);button.onclick=()=>choose(i);return button
 }));choose(0);
}
function stopLoop(){looping=false;video.playbackRate=1;$('#loop').textContent='Loop at ½ speed'}
$('#prev').onclick=()=>choose(idx-1);$('#next').onclick=()=>choose(idx+1);$('#seek').onclick=()=>choose(idx);
$('#loop').onclick=()=>{
 if(looping){choose(idx);return}
 looping=true;$('#loop').textContent='Stop loop';video.playbackRate=.5;video.currentTime=Math.max(0,rows[idx].time_s-.7);video.play().catch(error=>{
 if(error.name!=='AbortError'){stopLoop();$('#note').textContent='Playback failed. Check the local video path.'}
 });
};
video.ontimeupdate=()=>{if(looping && video.currentTime>=Math.min(video.duration-.04,rows[idx].time_s+.7))video.currentTime=Math.max(0,rows[idx].time_s-.7)};
refresh();
const swap=rows.findIndex(r=>r.change==='swapped');
if(swap>=0)choose(swap);
</script></html>"""


def export(review, dest, baseline=None):
    rows = []
    files = {}
    for ref in sorted(read_rows(review / "assisted/marks.jsonl"), key=lambda r: r["id"]):
        k = ref["id"]
        if k not in ("t1", "t2", "t3"):
            raise ValueError("Unknown clip")
        report = single(dest / (k + ".jsonl"))
        if report["id"] != k or report["video_sha256"] != ref["video_sha256"]:
            raise ValueError("Different clip")
        shots = report["shots"]
        if baseline:
            before = single(baseline / (k + ".jsonl"))
            if (
                before["video_sha256"] != report["video_sha256"]
                or before["id"] != k
                or [s["time_s"] for s in before["shots"]] != [s["time_s"] for s in shots]
            ):
                raise ValueError("Replay comparison requires identical contacts")
            for s, prior in zip(shots, before["shots"], strict=True):
                s["previous_stroke"] = prior["stroke"]
        matched = {j for _, j in match_pairs(ref["hits_s"], [s["time_s"] for s in shots], 0.1)}
        files[k] = quote(os.path.relpath(review / "test" / (k + ".mp4"), dest))
        for i, s in enumerate(shots):
            attrs = {key: v for key, v in s.items() if key != "evidence"}
            rows.append(
                dict(
                    clip=k,
                    review="matched" if i in matched else "unmatched",
                    **attrs,
                    **s["evidence"],
                )
            )
    with (dest / "shots.csv").open("x", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    with (dest / "shots.html").open("x") as f:
        f.write(
            PAGE.replace("__VIDEOS__", json.dumps(files)).replace(
                "__SHOTS__", json.dumps(rows, allow_nan=False).replace("<", "\\u003c")
            )
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("review", type=Path)
    parser.add_argument("predictions", type=Path)
    parser.add_argument("--baseline", type=Path)
    args = parser.parse_args()
    export(args.review, args.predictions, args.baseline)
